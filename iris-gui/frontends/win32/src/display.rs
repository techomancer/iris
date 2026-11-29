//! The guest display: one child window that keeps the picture of each head,
//! draws it at the size the display controller's rule gives, and turns the
//! keyboard and mouse over it into display actions.
//!
//! **Pictures.** The frame sink publishes damaged bands of RGBA; each band is
//! turned into BGRA in a buffer kept here and copied into a Direct2D bitmap,
//! so a small change costs a small upload.
//!
//! **Sizes** are in physical pixels here (the render target runs at 96 DPI
//! whatever the monitor's scale), so Actual Size is one guest pixel to one
//! screen pixel and a whole-number scale is exactly that on the glass.
//!
//! **Pointer.** Capture mode locks the cursor into the window, hides it and
//! reads raw mouse motion, so the guest gets movement and not positions.
//! Follow mode leaves the cursor free and tells the guest where it is.

use std::cell::RefCell;

use iris_gui_core::controller::display::{picture_size, DisplayAction, DisplayFilter, FrameSink, Sizing};
use windows::core::{w, PCWSTR};
use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
use windows::Win32::Graphics::Direct2D::Common::D2D_RECT_U;
use windows::Win32::Graphics::Direct2D::ID2D1Bitmap;
use windows::Win32::Graphics::Gdi::{BeginPaint, ClientToScreen, EndPaint, InvalidateRect, PAINTSTRUCT};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::Input::KeyboardAndMouse::{GetFocus, SetFocus};
use windows::Win32::UI::Input::{
    GetRawInputData, RegisterRawInputDevices, HRAWINPUT, RAWINPUT, RAWINPUTDEVICE, RAWINPUTDEVICE_FLAGS, RAWINPUTHEADER, RIDEV_REMOVE, RID_INPUT,
};
use windows::Win32::UI::WindowsAndMessaging::*;

use crate::gfx::{make_bitmap, Align, Font, Rect, Rgba, Target};

const CLASS: PCWSTR = w!("IrisDisplay");
/// The space between two heads, in pixels.
const HEAD_GAP: f32 = 8.0;

#[derive(Default)]
struct Head {
    bgra: Vec<u8>,
    size: (usize, usize),
    bmp: Option<ID2D1Bitmap>,
    /// The target generation `bmp` was made for.
    made_for: u32,
    /// Where the picture was last drawn, in window pixels.
    rect: Rect,
}

struct State {
    hwnd: HWND,
    target: Target,
    heads: [Head; 2],
    dual: bool,
    head1_live: bool,
    sizing: Sizing,
    filter: DisplayFilter,
    overlay: Option<String>,
    captured: bool,
    follow: bool,
    /// The mouse buttons held, as the guest counts them.
    buttons: u8,
    /// The last absolute raw position, in screen pixels, for input that
    /// reports positions instead of motion.
    last_abs: Option<(f32, f32)>,
    /// The last guest pixel the pointer was over (Follow mode).
    last_at: (i32, i32),
    /// How far the picture is scrolled, at Actual Size when it is larger than
    /// the window.
    pan: (i32, i32),
    /// The scroll bars the last paint asked for: content and view sizes. Set
    /// after the paint, when nothing is borrowed, because showing or hiding a
    /// bar resizes the window.
    scroll: Option<(i32, i32, i32, i32)>,
    /// The picture's and the view's sizes as last drawn, which stay after
    /// the scroll bars are set.
    content: (i32, i32, i32, i32),
    /// The scroll bars as last set, so a paint that changes nothing about
    /// them does not set them again: each setting redraws the window's frame.
    applied: Option<((i32, i32, i32, i32), (i32, i32))>,
    stats: Stats,
}

/// How fast the picture reaches the screen, for the test script.
struct Stats {
    since: std::time::Instant,
    frames: u32,
    paints: u32,
    painting: std::time::Duration,
}

impl Default for Stats {
    fn default() -> Self {
        Stats { since: std::time::Instant::now(), frames: 0, paints: 0, painting: Default::default() }
    }
}

thread_local! {
    static STATE: RefCell<Option<State>> = const { RefCell::new(None) };
}

fn with<R>(f: impl FnOnce(&mut State) -> R) -> Option<R> {
    STATE.with(|s| s.try_borrow_mut().ok().and_then(|mut g| g.as_mut().map(f)))
}

pub fn register() {
    unsafe {
        let wc = WNDCLASSEXW {
            cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(wndproc),
            hInstance: GetModuleHandleW(None).unwrap_or_default().into(),
            hCursor: LoadCursorW(None, IDC_ARROW).unwrap_or_default(),
            lpszClassName: CLASS,
            ..Default::default()
        };
        RegisterClassExW(&wc);
    }
}

/// Make the display, hidden, as a child of `parent`.
pub fn create(parent: HWND) -> HWND {
    let hwnd = unsafe { CreateWindowExW(WINDOW_EX_STYLE(0), CLASS, w!(""), WS_CHILD | WS_CLIPSIBLINGS | WS_HSCROLL | WS_VSCROLL, 0, 0, 10, 10, Some(parent), None, None, None) }.unwrap_or_default();
    STATE.with(|s| {
        *s.borrow_mut() = Some(State {
            hwnd,
            target: Target::new(hwnd, 96),
            heads: Default::default(),
            dual: false,
            head1_live: false,
            sizing: Sizing::Fit { integer_only: false },
            filter: DisplayFilter::Auto,
            overlay: None,
            captured: false,
            follow: false,
            buttons: 0,
            last_abs: None,
            last_at: (0, 0),
            pan: (0, 0),
            scroll: None,
            content: (0, 0, 0, 0),
            applied: None,
            stats: Stats::default(),
        })
    });
    unsafe {
        // The picture sits on black in both appearances, so its scroll bars
        // are always the dark ones.
        let _ = windows::Win32::UI::Controls::SetWindowTheme(hwnd, w!("DarkMode_Explorer"), PCWSTR::null());
    }
    hwnd
}

/// Forget the pictures (a machine stopped or started).
pub fn clear() {
    with(|s| {
        s.heads = Default::default();
        redraw(s.hwnd);
    });
}

fn redraw(hwnd: HWND) {
    unsafe {
        let _ = InvalidateRect(Some(hwnd), None, false);
    }
}

/// Take whatever the sink has published for `head`. `true` when the picture
/// changed.
pub fn take(head: usize, sink: &FrameSink) -> bool {
    let Some(frame) = sink.take() else { return false };
    let (w, h) = (frame.width, frame.height);
    let changed = with(|s| {
        if w == 0 || h == 0 || frame.rgba.len() < w * h * 4 {
            return false;
        }
        let hd = &mut s.heads[head];
        let full = hd.size != (w, h);
        if full {
            hd.bgra = vec![0; w * h * 4];
            hd.size = (w, h);
            hd.bmp = None;
        }
        let (y, rows) = if full || frame.dirty_h == 0 || frame.dirty_h as usize >= h { (0usize, h) } else { (frame.dirty_y as usize, frame.dirty_h as usize) };
        let (y, rows) = (y.min(h), rows.min(h - y.min(h)));
        let (start, len) = (y * w * 4, rows * w * 4);
        for (d, p) in hd.bgra[start..start + len].chunks_exact_mut(4).zip(frame.rgba[start..start + len].chunks_exact(4)) {
            d[0] = p[2];
            d[1] = p[1];
            d[2] = p[0];
            d[3] = 255;
        }
        // The bitmap, when the device still has it, takes just the band.
        if hd.made_for != s.target.generation {
            hd.bmp = None;
        }
        if let Some(bmp) = &hd.bmp {
            let band = D2D_RECT_U { left: 0, top: y as u32, right: w as u32, bottom: (y + rows) as u32 };
            if unsafe { bmp.CopyFromMemory(Some(&band), hd.bgra[start..].as_ptr() as *const _, (w * 4) as u32) }.is_err() {
                hd.bmp = None;
            }
        }
        s.stats.frames += 1;
        redraw(s.hwnd);
        true
    })
    .unwrap_or(false);
    sink.recycle(frame);
    changed
}

/// How the pictures are sized, sampled and arranged now.
#[allow(clippy::too_many_arguments)]
pub fn set_look(sizing: Sizing, filter: DisplayFilter, overlay: Option<String>, dual: bool, head1_live: bool, follow: bool) {
    with(|s| {
        if s.sizing != sizing || s.filter != filter || s.overlay != overlay || s.dual != dual || s.head1_live != head1_live {
            redraw(s.hwnd);
        }
        s.sizing = sizing;
        s.filter = filter;
        s.overlay = overlay;
        s.dual = dual;
        s.head1_live = head1_live;
        s.follow = follow;
    });
}

/// The size of head 0's picture in guest pixels, once there is one.
pub fn guest_size() -> Option<(i32, i32)> {
    with(|s| {
        let (w, h) = s.heads[0].size;
        (w > 0 && h > 0).then_some((if s.dual { w as i32 * 2 + HEAD_GAP as i32 } else { w as i32 }, h as i32))
    })
    .flatten()
}

/// Whether the display takes the keyboard for the guest now: shortcuts must
/// leave the keys alone.
pub fn wants_keys() -> bool {
    with(|s| (s.captured || s.follow) && unsafe { GetFocus() } == s.hwnd && unsafe { IsWindowVisible(s.hwnd) }.as_bool()).unwrap_or(false)
}

/// Follow the controller's capture state: lock and hide the cursor and read
/// raw motion while captured, give everything back when released.
pub fn set_captured(on: bool) {
    with(|s| {
        if s.captured == on {
            return;
        }
        s.captured = on;
        s.buttons = 0;
        s.last_abs = None;
        unsafe {
            let dev = RAWINPUTDEVICE {
                usUsagePage: 1,
                usUsage: 2,
                dwFlags: if on { RAWINPUTDEVICE_FLAGS(0) } else { RIDEV_REMOVE },
                hwndTarget: if on { s.hwnd } else { HWND::default() },
            };
            let _ = RegisterRawInputDevices(&[dev], std::mem::size_of::<RAWINPUTDEVICE>() as u32);
            if on {
                let mut rc = RECT::default();
                let _ = GetClientRect(s.hwnd, &mut rc);
                let mut a = POINT { x: rc.left, y: rc.top };
                let mut b = POINT { x: rc.right, y: rc.bottom };
                let _ = ClientToScreen(s.hwnd, &mut a);
                let _ = ClientToScreen(s.hwnd, &mut b);
                let clip = RECT { left: a.x, top: a.y, right: b.x, bottom: b.y };
                let _ = ClipCursor(Some(&clip));
                let _ = SetFocus(Some(s.hwnd));
                SetCursor(None);
            } else {
                let _ = ClipCursor(None);
                SetCursor(LoadCursorW(None, IDC_ARROW).ok());
            }
        }
    });
}

/// A key pressed and released on the display, as the keyboard would deliver
/// it (the test script).
/// `down`: `Some(true)` only presses it, `Some(false)` only lets it go.
pub fn script_key(scan: u32, ext: bool, down: Option<bool>) {
    let Some(hwnd) = with(|s| s.hwnd) else { return };
    let base = (1isize) | ((scan as isize & 0xff) << 16) | if ext { 1 << 24 } else { 0 };
    unsafe {
        let _ = SetFocus(Some(hwnd));
        if down != Some(false) {
            let _ = PostMessageW(Some(hwnd), WM_KEYDOWN, WPARAM(0), LPARAM(base));
        }
        if down != Some(true) {
            let _ = PostMessageW(Some(hwnd), WM_KEYUP, WPARAM(0), LPARAM(base | (0b11 << 30)));
        }
    }
}

/// The wheel turned over the display (the test script).
pub fn script_wheel(notches: i32) {
    let Some(hwnd) = with(|s| s.hwnd) else { return };
    unsafe {
        let _ = PostMessageW(Some(hwnd), WM_MOUSEWHEEL, WPARAM((((notches * 120) as u16 as usize) << 16) as usize), LPARAM(0));
    }
}

/// The display's state, for the test script.
pub fn describe() -> String {
    with(|s| {
        let mut clip = RECT::default();
        unsafe {
            let _ = GetClipCursor(&mut clip);
        }
        let mut client = RECT::default();
        unsafe {
            let _ = GetClientRect(s.hwnd, &mut client);
        }
        let (w, h) = s.heads[0].size;
        let r = s.heads[0].rect;
        // Since the last dump: frames taken from the guest, paints, and the
        // time a paint took.
        let st = std::mem::take(&mut s.stats);
        let secs = st.since.elapsed().as_secs_f32().max(0.001);
        let ms = if st.paints > 0 { st.painting.as_secs_f32() * 1000.0 / st.paints as f32 } else { 0.0 };
        format!(
            "captured={} follow={} guest={w}x{h} view={}x{} drawn={},{} {}x{} pan={:?} scrollable={} cursor-clip={},{}-{},{} focus={} \
             frames/s={:.1} paints/s={:.1} paint-ms={ms:.2} gpu={:?}",
            s.captured, s.follow, client.right, client.bottom, r.x, r.y, r.w, r.h, s.pan, scrollable(s), clip.left, clip.top, clip.right, clip.bottom,
            unsafe { GetFocus() } == s.hwnd,
            st.frames as f32 / secs,
            st.paints as f32 / secs,
            s.target.hardware(),
        )
    })
    .unwrap_or_default()
}

/// Paint the display `n` times as a new whole frame would, one after the
/// other, and say how long each took (the test script). The guest's picture
/// is uploaded whole each time, the worst a frame can cost.
pub fn bench_paint(n: u32) -> String {
    with(|s| {
        let start = std::time::Instant::now();
        let mut uploads = std::time::Duration::ZERO;
        for _ in 0..n {
            let t = std::time::Instant::now();
            let hd = &mut s.heads[0];
            if let Some(bmp) = &hd.bmp {
                let (w, h) = hd.size;
                let all = D2D_RECT_U { left: 0, top: 0, right: w as u32, bottom: h as u32 };
                let _ = unsafe { bmp.CopyFromMemory(Some(&all), hd.bgra.as_ptr() as *const _, (w * 4) as u32) };
            }
            uploads += t.elapsed();
            s.paint();
        }
        let per = start.elapsed().as_secs_f32() * 1000.0 / n.max(1) as f32;
        format!(
            "paints={n} ms-per-frame={per:.2} upload-ms={:.2} fps={:.0} gpu={:?} guest={}x{}",
            uploads.as_secs_f32() * 1000.0 / n.max(1) as f32,
            1000.0 / per.max(0.001),
            s.target.hardware(),
            s.heads[0].size.0,
            s.heads[0].size.1
        )
    })
    .unwrap_or_default()
}

/// The guest has the pointer now.
pub fn captured() -> bool {
    with(|s| s.captured).unwrap_or(false)
}

/// Give the display the keyboard.
pub fn focus() {
    if let Some(hwnd) = with(|s| s.hwnd) {
        unsafe {
            let _ = SetFocus(Some(hwnd));
        }
    }
}

impl State {
    fn paint(&mut self) {
        let started = std::time::Instant::now();
        self.draw();
        self.stats.paints += 1;
        self.stats.painting += started.elapsed();
    }

    fn draw(&mut self) {
        let mut rc = RECT::default();
        unsafe {
            let _ = GetClientRect(self.hwnd, &mut rc);
        }
        let (vw, vh) = (rc.right as f32, rc.bottom as f32);
        let heads = if self.dual { 2 } else { 1 };
        // Each head has an equal column; a head with no picture yet takes
        // the other's size, so the first does not jump when it arrives.
        let col_w = if self.dual { ((vw - HEAD_GAP) / 2.0).max(1.0) } else { vw };
        let generation = self.target.generation;
        if let Some(rt) = self.target.device() {
            for hd in self.heads.iter_mut() {
                if hd.made_for != generation {
                    hd.bmp = None;
                }
                if hd.bmp.is_none() && hd.size.0 > 0 {
                    hd.bmp = make_bitmap(&rt, hd.size.0 as u32, hd.size.1 as u32, &hd.bgra);
                    hd.made_for = generation;
                }
            }
        }
        let fallback = self.heads[0].size;
        let mut rects = [Rect::default(); 2];
        if self.sizing == Sizing::Actual && fallback.0 > 0 {
            // One guest pixel to one screen pixel: the heads side by side at
            // their own size, centred when they fit and scrolled when not.
            let sizes: Vec<(f32, f32)> = (0..heads)
                .map(|i| if self.heads[i].size.0 > 0 { self.heads[i].size } else { fallback })
                .map(|(w, h)| (w as f32, h as f32))
                .collect();
            let cw: f32 = sizes.iter().map(|s| s.0).sum::<f32>() + if heads > 1 { HEAD_GAP } else { 0.0 };
            let ch = sizes.iter().map(|s| s.1).fold(0.0, f32::max);
            self.pan.0 = self.pan.0.clamp(0, (cw - vw).max(0.0) as i32);
            self.pan.1 = self.pan.1.clamp(0, (ch - vh).max(0.0) as i32);
            let x0 = if cw <= vw { ((vw - cw) / 2.0).round() } else { -self.pan.0 as f32 };
            let y0 = if ch <= vh { ((vh - ch) / 2.0).round() } else { -self.pan.1 as f32 };
            let mut x = x0;
            for (i, r) in rects.iter_mut().enumerate().take(heads) {
                let (w, h) = sizes[i];
                *r = Rect::new(x, y0 + ((ch - h) / 2.0).round(), w, h);
                x += w + HEAD_GAP;
            }
            self.scroll = Some((cw as i32, ch as i32, vw as i32, vh as i32));
            self.content = (cw as i32, ch as i32, vw as i32, vh as i32);
        } else {
            self.pan = (0, 0);
            self.scroll = Some((0, 0, vw as i32, vh as i32));
            self.content = (0, 0, vw as i32, vh as i32);
            for (i, r) in rects.iter_mut().enumerate().take(heads) {
                let size = if self.heads[i].size.0 > 0 { self.heads[i].size } else { fallback };
                if size.0 == 0 {
                    continue;
                }
                let px = (size.0 as f32, size.1 as f32);
                let ((w, h), _) = picture_size(self.sizing, (col_w, vh), px, 1.0);
                let x0 = i as f32 * (col_w + HEAD_GAP);
                *r = Rect::new((x0 + ((col_w - w) / 2.0).max(0.0)).round(), ((vh - h) / 2.0).max(0.0).round(), w.round(), h.round());
            }
        }
        let (sizing, filter, overlay, live1, dual) = (self.sizing, self.filter, self.overlay.clone(), self.head1_live, self.dual);
        let bmps: Vec<Option<ID2D1Bitmap>> = self.heads.iter().map(|h| h.bmp.clone()).collect();
        let sizes: Vec<(usize, usize)> = self.heads.iter().map(|h| h.size).collect();
        self.target.draw(Rgba::hex(0x0c0c0c), |c| {
            for i in 0..heads {
                let r = rects[i];
                if let Some(bmp) = &bmps[i] {
                    let px = (sizes[i].0 as f32, sizes[i].1 as f32);
                    let (_, whole) = picture_size(sizing, (col_w, vh), px, 1.0);
                    let nearest = match filter {
                        DisplayFilter::Auto => whole,
                        DisplayFilter::Nearest => true,
                        DisplayFilter::Linear => false,
                    };
                    c.bitmap(bmp, r, nearest, 1.0);
                } else if i == 1 && dual && !live1 {
                    let col = Rect::new(col_w + HEAD_GAP, 0.0, col_w, vh);
                    c.text(&t!("fb-head-waiting"), col, Font::Body, Rgba::hex(0xffffff).a(0.6), Align::Center, false);
                }
            }
            if let Some(text) = &overlay {
                if bmps[0].is_none() {
                    c.text(text, Rect::new(16.0, 0.0, vw - 32.0, vh), Font::Subtitle, Rgba::hex(0xffffff).a(0.7), Align::Center, false);
                }
            }
        });
        for (hd, r) in self.heads.iter_mut().zip(rects) {
            hd.rect = r;
        }
    }

    /// The guest pixel of head 0 under window pixel (x, y), when the pointer
    /// is over its picture.
    fn guest_pixel(&self, x: i32, y: i32) -> Option<(i32, i32)> {
        let r = self.heads[0].rect;
        let (pw, ph) = self.heads[0].size;
        if r.w <= 0.0 || r.h <= 0.0 || pw == 0 {
            return None;
        }
        let u = (x as f32 - r.x) / r.w;
        let v = (y as f32 - r.y) / r.h;
        if !(0.0..=1.0).contains(&u) || !(0.0..=1.0).contains(&v) {
            return None;
        }
        Some(((u * pw as f32) as i32, (v * ph as f32) as i32))
    }
}

/// `RAWMOUSE::usFlags`: the position is absolute, normalized to 0..=65535.
const MOUSE_MOVE_ABSOLUTE: u16 = 0x0001;
/// With it: across the whole virtual desktop, not the primary monitor.
const MOUSE_VIRTUAL_DESKTOP: u16 = 0x0002;

/// The area an absolute raw position is measured across, in pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
struct AbsSpan {
    x: i32,
    y: i32,
    w: i32,
    h: i32,
}

impl AbsSpan {
    /// The virtual desktop (every monitor) or the primary monitor. The
    /// process is per-monitor DPI aware, so these are physical pixels.
    fn current(virtual_desktop: bool) -> AbsSpan {
        unsafe {
            if virtual_desktop {
                AbsSpan {
                    x: GetSystemMetrics(SM_XVIRTUALSCREEN),
                    y: GetSystemMetrics(SM_YVIRTUALSCREEN),
                    w: GetSystemMetrics(SM_CXVIRTUALSCREEN),
                    h: GetSystemMetrics(SM_CYVIRTUALSCREEN),
                }
            } else {
                AbsSpan { x: 0, y: 0, w: GetSystemMetrics(SM_CXSCREEN), h: GetSystemMetrics(SM_CYSCREEN) }
            }
        }
    }

    /// A normalized position (0 is the first pixel, 65535 the last) in
    /// pixels.
    fn to_px(self, nx: i32, ny: i32) -> (f32, f32) {
        let scale = |v: i32, origin: i32, size: i32| origin as f32 + v.clamp(0, 65535) as f32 * (size - 1).max(0) as f32 / 65535.0;
        (scale(nx, self.x, self.w), scale(ny, self.y, self.h))
    }
}

/// The motion between two absolute positions. The first position, and a jump
/// of more than a quarter of the area at once, give none: that is the remote
/// side placing its pointer (a reconnect, the pointer entering the window),
/// not the user moving it, and passing it on would throw the guest's pointer
/// across its screen.
fn absolute_motion(last: Option<(f32, f32)>, now: (f32, f32), span: AbsSpan) -> (f32, f32) {
    let Some(last) = last else { return (0.0, 0.0) };
    let (dx, dy) = (now.0 - last.0, now.1 - last.1);
    if dx.abs() > span.w as f32 / 4.0 || dy.abs() > span.h as f32 / 4.0 {
        return (0.0, 0.0);
    }
    (dx, dy)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SCREEN: AbsSpan = AbsSpan { x: 0, y: 0, w: 3840, h: 2160 };

    #[test]
    fn normalized_positions_cover_the_screen_to_its_last_pixel() {
        assert_eq!(SCREEN.to_px(0, 0), (0.0, 0.0));
        assert_eq!(SCREEN.to_px(65535, 65535), (3839.0, 2159.0));
        let (x, y) = SCREEN.to_px(32768, 32768);
        assert!((x - 1919.5).abs() < 0.1 && (y - 1079.5).abs() < 0.1, "{x},{y}");
    }

    #[test]
    fn a_virtual_desktop_starts_where_its_left_monitor_does() {
        // A second monitor to the left of the primary one.
        let desk = AbsSpan { x: -1920, y: 0, w: 5760, h: 2160 };
        assert_eq!(desk.to_px(0, 0), (-1920.0, 0.0));
        assert_eq!(desk.to_px(65535, 0).0, 3839.0);
    }

    #[test]
    fn motion_is_in_screen_pixels() {
        // Ten pixels to the right on a 3840-pixel screen is 10 * 65535 / 3839
        // normalized units; the guest must see ten, not a fraction of them.
        let a = SCREEN.to_px(30000, 30000);
        let b = SCREEN.to_px(30000 + 10 * 65535 / 3839, 30000);
        let (dx, dy) = absolute_motion(Some(a), b, SCREEN);
        assert!((dx - 10.0).abs() < 0.1, "{dx}");
        assert_eq!(dy, 0.0);
    }

    #[test]
    fn the_first_position_and_large_jumps_are_not_motion() {
        assert_eq!(absolute_motion(None, (100.0, 100.0), SCREEN), (0.0, 0.0));
        assert_eq!(absolute_motion(Some((100.0, 100.0)), (3000.0, 100.0), SCREEN), (0.0, 0.0));
        assert_eq!(absolute_motion(Some((100.0, 100.0)), (100.0, 900.0), SCREEN), (0.0, 0.0));
        assert_eq!(absolute_motion(Some((100.0, 100.0)), (140.0, 70.0), SCREEN), (40.0, -30.0));
    }
}

/// Show the scroll bars a paint asked for. A page as large as the range
/// hides a bar, so they come and go with the picture's size.
fn apply_scroll(hwnd: HWND, want: (i32, i32, i32, i32), pan: (i32, i32)) {
    let (cw, ch, vw, vh) = want;
    unsafe {
        for (bar, total, page, pos) in [(SB_HORZ, cw, vw, pan.0), (SB_VERT, ch, vh, pan.1)] {
            let info = SCROLLINFO {
                cbSize: std::mem::size_of::<SCROLLINFO>() as u32,
                fMask: SIF_RANGE | SIF_PAGE | SIF_POS,
                nMin: 0,
                nMax: (total - 1).max(0),
                nPage: page.max(0) as u32,
                nPos: pos,
                nTrackPos: 0,
            };
            windows::Win32::UI::Controls::SetScrollInfo(hwnd, bar, &info, true);
        }
    }
}

/// Whether the picture is larger than the window, so the wheel scrolls it.
fn scrollable(s: &State) -> bool {
    let (cw, ch, vw, vh) = s.content;
    cw > vw || ch > vh
}

/// Where a scroll bar message moves `pos` to, for content `total` in `page`.
fn scrolled(code: u32, pos: i32, track: i32, total: i32, page: i32) -> i32 {
    let line = 40;
    let to = match SCROLLBAR_COMMAND(code as i32) {
        SB_LINEUP => pos - line,
        SB_LINEDOWN => pos + line,
        SB_PAGEUP => pos - page,
        SB_PAGEDOWN => pos + page,
        SB_THUMBTRACK | SB_THUMBPOSITION => track,
        SB_TOP => 0,
        SB_BOTTOM => total,
        _ => pos,
    };
    to.clamp(0, (total - page).max(0))
}

/// The buttons a mouse message's flags say are held (bit 0 left, 1 right,
/// 2 middle, 3 and 4 the side buttons).
fn buttons_of(wp: WPARAM) -> u8 {
    let f = wp.0 as u32;
    let mut b = 0;
    if f & 0x0001 != 0 {
        b |= 1;
    }
    if f & 0x0002 != 0 {
        b |= 2;
    }
    if f & 0x0010 != 0 {
        b |= 4;
    }
    if f & 0x0020 != 0 {
        b |= 8;
    }
    if f & 0x0040 != 0 {
        b |= 16;
    }
    b
}

fn point(l: LPARAM) -> (i32, i32) {
    ((l.0 & 0xffff) as i16 as i32, ((l.0 >> 16) & 0xffff) as i16 as i32)
}

unsafe extern "system" fn wndproc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    // What the message means for the controller is worked out with the state
    // borrowed and sent once it is not: the controller's answer comes back
    // into this module (`set_captured`, `set_look`).
    let mut actions: Vec<DisplayAction> = Vec::new();
    let mut handled = false;
    with(|s| match msg {
        WM_PAINT => {
            let mut ps = PAINTSTRUCT::default();
            BeginPaint(hwnd, &mut ps);
            s.paint();
            let _ = EndPaint(hwnd, &ps);
            handled = true;
        }
        WM_ERASEBKGND => handled = true,
        WM_SIZE => {
            s.target.resized();
            redraw(hwnd);
        }
        WM_SETFOCUS => actions.push(DisplayAction::Focus(true)),
        WM_KILLFOCUS => actions.push(DisplayAction::Focus(false)),
        WM_SETCURSOR => {
            // No host cursor while the guest has the pointer, or where the
            // guest draws its own.
            let over = {
                let mut p = POINT::default();
                let _ = GetCursorPos(&mut p);
                let _ = windows::Win32::Graphics::Gdi::ScreenToClient(hwnd, &mut p);
                s.guest_pixel(p.x, p.y).is_some()
            };
            if s.captured || (s.follow && over) {
                SetCursor(None);
                handled = true;
            }
        }
        WM_LBUTTONDOWN | WM_RBUTTONDOWN | WM_MBUTTONDOWN | WM_XBUTTONDOWN | WM_LBUTTONUP | WM_RBUTTONUP | WM_MBUTTONUP | WM_XBUTTONUP | WM_MOUSEMOVE => {
            let down = matches!(msg, WM_LBUTTONDOWN | WM_RBUTTONDOWN | WM_MBUTTONDOWN | WM_XBUTTONDOWN);
            if down && GetFocus() != hwnd {
                let _ = SetFocus(Some(hwnd));
            }
            if s.follow {
                let (x, y) = point(lp);
                if let Some((gx, gy)) = s.guest_pixel(x, y) {
                    s.last_at = (gx, gy);
                    actions.push(DisplayAction::PointerAt { x: gx, y: gy, buttons: buttons_of(wp), wheel_lines: 0.0, wheel_points: 0.0 });
                }
                // Keep getting the releases of a drag that leaves the window.
                if down {
                    windows::Win32::UI::Input::KeyboardAndMouse::SetCapture(hwnd);
                } else if msg != WM_MOUSEMOVE && buttons_of(wp) == 0 {
                    let _ = windows::Win32::UI::Input::KeyboardAndMouse::ReleaseCapture();
                }
            } else if !s.captured && msg == WM_LBUTTONDOWN {
                // The click that takes the pointer is not passed on.
                actions.push(DisplayAction::Capture);
            }
            handled = true;
        }
        WM_HSCROLL | WM_VSCROLL => {
            let bar = if msg == WM_HSCROLL { SB_HORZ } else { SB_VERT };
            let mut info = SCROLLINFO { cbSize: std::mem::size_of::<SCROLLINFO>() as u32, fMask: SIF_ALL, ..Default::default() };
            if GetScrollInfo(hwnd, bar, &mut info).is_ok() {
                let to = scrolled((wp.0 & 0xffff) as u32, info.nPos, info.nTrackPos, info.nMax + 1, info.nPage as i32);
                if msg == WM_HSCROLL {
                    s.pan.0 = to;
                } else {
                    s.pan.1 = to;
                }
                redraw(hwnd);
            }
            handled = true;
        }
        WM_MOUSEWHEEL | WM_MOUSEHWHEEL if !s.captured && scrollable(s) => {
            // A picture larger than the window scrolls; the wheel reaches the
            // guest only when there is nothing to scroll, as on the Mac.
            let notches = ((wp.0 >> 16) & 0xffff) as i16 as i32;
            let shift = (wp.0 & 0x0004) != 0;
            if msg == WM_MOUSEHWHEEL {
                s.pan.0 += notches * 40 / 120;
            } else if shift {
                s.pan.0 -= notches * 40 / 120;
            } else {
                s.pan.1 -= notches * 40 / 120;
            }
            redraw(hwnd);
            handled = true;
        }
        WM_MOUSEWHEEL => {
            let lines = ((wp.0 >> 16) & 0xffff) as i16 as f32 / 120.0;
            if s.follow {
                actions.push(DisplayAction::PointerAt { x: s.last_at.0, y: s.last_at.1, buttons: s.buttons, wheel_lines: lines, wheel_points: lines * 16.0 });
                handled = true;
            }
        }
        WM_INPUT if s.captured => {
            let mut raw = RAWINPUT::default();
            let mut size = std::mem::size_of::<RAWINPUT>() as u32;
            let got = GetRawInputData(HRAWINPUT(lp.0 as *mut _), RID_INPUT, Some(&mut raw as *mut _ as *mut _), &mut size, std::mem::size_of::<RAWINPUTHEADER>() as u32);
            if got != u32::MAX && raw.header.dwType == 0 {
                let m = raw.data.mouse;
                let flags = m.Anonymous.Anonymous.usButtonFlags;
                let data = m.Anonymous.Anonymous.usButtonData as i16;
                for (down, up, bit) in [(0x0001u16, 0x0002u16, 1u8), (0x0004, 0x0008, 2), (0x0010, 0x0020, 4), (0x0040, 0x0080, 8), (0x0100, 0x0200, 16)] {
                    if flags & down != 0 {
                        s.buttons |= bit;
                    }
                    if flags & up != 0 {
                        s.buttons &= !bit;
                    }
                }
                let lines = if flags & 0x0400 != 0 { data as f32 / 120.0 } else { 0.0 };
                // Remote desktops (RustDesk, RDP), VMware's mouse and tablets
                // report positions, not motion: turn them into motion in
                // screen pixels.
                let (dx, dy) = if m.usFlags.0 & MOUSE_MOVE_ABSOLUTE != 0 {
                    let span = AbsSpan::current(m.usFlags.0 & MOUSE_VIRTUAL_DESKTOP != 0);
                    let now = span.to_px(m.lLastX, m.lLastY);
                    let d = absolute_motion(s.last_abs, now, span);
                    s.last_abs = Some(now);
                    d
                } else {
                    // A relative device: forget the last position, so the
                    // next absolute one does not count as a jump.
                    s.last_abs = None;
                    (m.lLastX as f32, m.lLastY as f32)
                };
                actions.push(DisplayAction::Pointer { dx, dy, buttons: s.buttons, wheel_lines: lines, wheel_points: lines * 16.0 });
            }
        }
        WM_KEYDOWN | WM_SYSKEYDOWN | WM_KEYUP | WM_SYSKEYUP if s.captured || s.follow => {
            let scan = ((lp.0 >> 16) & 0xff) as u32;
            let ext = (lp.0 >> 24) & 1 != 0;
            let down = matches!(msg, WM_KEYDOWN | WM_SYSKEYDOWN);
            let repeat = down && (lp.0 >> 30) & 1 != 0;
            if let Some(key) = crate::keys::guest_key(scan, ext) {
                actions.push(DisplayAction::Key { key, down, repeat });
            }
            // Handled even when unmapped: Alt must not open the menu bar and
            // F10 must not either, while the guest has the keyboard.
            handled = true;
        }
        WM_SYSCHAR | WM_CHAR if s.captured || s.follow => handled = true,
        _ => {}
    });
    // Scroll bars change the window's size, which comes back here as a
    // message: set them with nothing borrowed.
    if msg == WM_PAINT {
        let changed = with(|s| {
            let want = s.scroll.take().map(|w| (w, s.pan))?;
            (s.applied != Some(want)).then(|| {
                s.applied = Some(want);
                want
            })
        })
        .flatten();
        if let Some((want, pan)) = changed {
            apply_scroll(hwnd, want, pan);
        }
    }
    for a in actions {
        crate::app::display(a);
    }
    if handled {
        return LRESULT(if msg == WM_SETCURSOR || msg == WM_ERASEBKGND { 1 } else { 0 });
    }
    DefWindowProcW(hwnd, msg, wp, lp)
}
