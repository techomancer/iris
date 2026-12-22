//! The guest display (D4): where each head's picture goes in the view, at the
//! size the display controller's `draw_size` rule gives, and the keyboard and
//! mouse while the controller says input is captured.
//!
//! The pictures themselves are drawn by wgpu, on the board's own device, each
//! into a child view the size of its picture ([`HeadView`], through the
//! core's `DirectHead`): a frame a board made on the GPU never leaves it. The
//! display view only moves and sizes those children.

use std::cell::{Cell, RefCell};
use std::sync::Arc;

use objc2::rc::Retained;
use objc2::runtime::NSObjectProtocol;
use objc2::{define_class, msg_send, DefinedClass, MainThreadMarker, MainThreadOnly};
use objc2_app_kit::{NSCursor, NSEvent, NSEventModifierFlags, NSView};
use objc2_foundation::{NSPoint, NSRect, NSSize};
use raw_window_handle as rwh;
use iris_gui_core::controller::display::{DirectHead, DisplayAction, HostWindow};
use iris_gui_core::controller::keys::Mods;

use crate::keys;

extern "C" {
    /// CoreGraphics: decouple the cursor from the mouse while captured, so
    /// motion arrives as deltas and the (hidden) cursor stays put.
    fn CGAssociateMouseAndMouseCursorPosition(connected: u32) -> i32;
}

/// A head's view as wgpu takes a window: it makes its surface on a layer of
/// the view's.
struct Handle(std::ptr::NonNull<std::ffi::c_void>);

// SAFETY: the pointer is only handed to wgpu, which reads the view's layer
// from it on the main thread (`DirectHead::attach`, `set_window`); the view
// lives as long as the display view, which the shell keeps for its life.
unsafe impl Send for Handle {}
unsafe impl Sync for Handle {}

impl rwh::HasWindowHandle for Handle {
    fn window_handle(&self) -> Result<rwh::WindowHandle<'_>, rwh::HandleError> {
        let h = rwh::AppKitWindowHandle::new(self.0);
        // SAFETY: the view outlives the handle (see above).
        Ok(unsafe { rwh::WindowHandle::borrow_raw(rwh::RawWindowHandle::AppKit(h)) })
    }
}

impl rwh::HasDisplayHandle for Handle {
    fn display_handle(&self) -> Result<rwh::DisplayHandle<'_>, rwh::HandleError> {
        Ok(rwh::DisplayHandle::appkit())
    }
}

define_class!(
    /// One head's picture: a view exactly the picture's size, hosting a
    /// `CAMetalLayer` of its own, which takes no events (the display view
    /// under it does). The layer is the view's own so that wgpu draws on it
    /// every time: given a plain layer it adds a new Metal sublayer for each
    /// surface and never takes one away.
    #[unsafe(super(NSView))]
    #[thread_kind = MainThreadOnly]
    #[name = "IRISHeadView"]
    pub struct HeadView;

    unsafe impl NSObjectProtocol for HeadView {}

    impl HeadView {
        #[unsafe(method(hitTest:))]
        fn hit_test(&self, _p: NSPoint) -> *mut NSView {
            std::ptr::null_mut()
        }
    }
);

/// What wgpu knows of a head's view.
#[derive(Clone, Copy, PartialEq)]
struct Shown {
    /// The view's size in pixels.
    size: (u32, u32),
    nearest: bool,
}

/// What a display view keeps between frames.
pub struct State {
    /// Where wgpu draws each head: head 0, and head 1 with a second Newport.
    direct: [Arc<DirectHead>; 2],
    /// Each head's view, placed over its picture's rectangle.
    views: [Retained<HeadView>; 2],
    /// Each head's picture size in guest pixels, once it has drawn.
    sizes: [Cell<Option<(usize, usize)>>; 2],
    /// What each head's view was last given to wgpu as; `None` while it has
    /// no window (no picture yet).
    shown: [Cell<Option<Shown>>; 2],
    /// How many heads to draw: two while the session has a second Newport
    /// (`SessionController::dual_head`).
    heads: Cell<usize>,
    /// Over head 1 until it has drawn anything (`head1_live`).
    head1_label: RefCell<Option<Retained<objc2_app_kit::NSTextField>>>,
    /// The scale cap (points per guest pixel), integer-only and filter, from
    /// the app-wide display preferences.
    /// How the picture is sized, and a forced filter (`None`: sharp at
    /// whole multiples, smooth between).
    sizing: Cell<(iris_gui_core::controller::display::Sizing, Option<bool>)>,
    /// The guest's resolution changed since the window last looked
    /// (`take_resized`).
    resized: Cell<bool>,
    captured: Cell<bool>,
    /// Follow mode: the guest pointer follows the host's, with no capture.
    follow: Cell<bool>,
    buttons: Cell<u8>,
    /// Text shown when there is no picture (powered off, starting).
    overlay: RefCell<Option<Retained<objc2_app_kit::NSTextField>>>,
}

define_class!(
    #[unsafe(super(NSView))]
    #[thread_kind = MainThreadOnly]
    #[name = "IRISDisplayView"]
    #[ivars = State]
    pub struct DisplayView;

    unsafe impl NSObjectProtocol for DisplayView {}

    impl DisplayView {
        #[unsafe(method(acceptsFirstResponder))]
        fn accepts_first_responder(&self) -> bool {
            true
        }

        /// The black around the pictures is the scroll view's.
        #[unsafe(method(isOpaque))]
        fn is_opaque(&self) -> bool {
            false
        }

        /// Its y grows down, as a page's: a picture larger than the window
        /// stays at its top-left while the window is resized.
        #[unsafe(method(isFlipped))]
        fn is_flipped(&self) -> bool {
            true
        }

        #[unsafe(method(setFrameSize:))]
        fn set_frame_size(&self, size: NSSize) {
            // SAFETY: NSView's own setter.
            let _: () = unsafe { msg_send![super(self), setFrameSize: size] };
            self.place_head1_label();
            self.draw();
        }

        #[unsafe(method(viewDidChangeBackingProperties))]
        fn backing_changed(&self) {
            self.draw();
        }

        #[unsafe(method(mouseDown:))]
        fn mouse_down(&self, e: &NSEvent) {
            if self.ivars().follow.get() {
                // Follow mode: a click is a click, and the display takes the keyboard.
                if let Some(w) = self.window() {
                    w.makeFirstResponder(Some(self));
                }
                self.button(e, 0x01, true);
            } else if self.ivars().captured.get() {
                self.button(e, 0x01, true);
            } else {
                crate::app::display(DisplayAction::Capture);
            }
        }

        #[unsafe(method(mouseUp:))]
        fn mouse_up(&self, e: &NSEvent) {
            self.button(e, 0x01, false);
        }

        #[unsafe(method(rightMouseDown:))]
        fn right_down(&self, e: &NSEvent) {
            self.button(e, 0x02, true);
        }

        #[unsafe(method(rightMouseUp:))]
        fn right_up(&self, e: &NSEvent) {
            self.button(e, 0x02, false);
        }

        #[unsafe(method(otherMouseDown:))]
        fn other_down(&self, e: &NSEvent) {
            self.button(e, other_bit(e), true);
        }

        #[unsafe(method(otherMouseUp:))]
        fn other_up(&self, e: &NSEvent) {
            self.button(e, other_bit(e), false);
        }

        #[unsafe(method(mouseMoved:))]
        fn mouse_moved(&self, e: &NSEvent) {
            self.motion(e);
        }

        #[unsafe(method(mouseDragged:))]
        fn mouse_dragged(&self, e: &NSEvent) {
            self.motion(e);
        }

        #[unsafe(method(rightMouseDragged:))]
        fn right_dragged(&self, e: &NSEvent) {
            self.motion(e);
        }

        #[unsafe(method(otherMouseDragged:))]
        fn other_dragged(&self, e: &NSEvent) {
            self.motion(e);
        }

        #[unsafe(method(scrollWheel:))]
        fn scroll_wheel(&self, e: &NSEvent) {
            let dy = e.scrollingDeltaY() as f32;
            let (lines, points) = if e.hasPreciseScrollingDeltas() { (0.0, -dy) } else { (-dy, 0.0) };
            // Not captured: the wheel scrolls a picture larger than the
            // window (and shows the scroll bars); in Follow mode it goes to
            // the guest only when there is nothing to scroll.
            if !self.ivars().captured.get() {
                if self.ivars().follow.get() && !self.scrolls() {
                    self.follow_at(e, lines, points);
                } else {
                    // SAFETY: NSResponder's own handler, with the event it got.
                    let _: () = unsafe { msg_send![super(self), scrollWheel: e] };
                }
                return;
            }
            crate::app::display(DisplayAction::Pointer {
                dx: 0.0,
                dy: 0.0,
                buttons: self.ivars().buttons.get(),
                wheel_lines: lines,
                wheel_points: points,
            });
        }

        #[unsafe(method(keyDown:))]
        fn key_down(&self, e: &NSEvent) {
            self.key(e, true);
        }

        #[unsafe(method(keyUp:))]
        fn key_up(&self, e: &NSEvent) {
            self.key(e, false);
        }

        #[unsafe(method(flagsChanged:))]
        fn flags_changed(&self, e: &NSEvent) {
            let follow = self.ivars().follow.get();
            if !self.ivars().captured.get() && !follow {
                return;
            }
            let code = e.keyCode();
            // Follow mode keeps Command for the Mac's own shortcuts.
            if follow && !self.ivars().captured.get() && matches!(code, 0x36 | 0x37) {
                return;
            }
            let Some(k) = keys::guest_key(code) else { return };
            // Down when the modifier's own flag is now set.
            let flags = e.modifierFlags();
            let down = match code {
                0x36 | 0x37 => flags.contains(NSEventModifierFlags::Command),
                0x38 | 0x3C => flags.contains(NSEventModifierFlags::Shift),
                0x3A | 0x3D => flags.contains(NSEventModifierFlags::Option),
                0x3B | 0x3E => flags.contains(NSEventModifierFlags::Control),
                0x39 => flags.contains(NSEventModifierFlags::CapsLock),
                _ => return,
            };
            // A Mac reports Caps Lock as one press: tap it.
            if code == 0x39 {
                crate::app::display(DisplayAction::Key { key: k, down: true, repeat: false });
                crate::app::display(DisplayAction::Key { key: k, down: false, repeat: false });
                return;
            }
            crate::app::display(DisplayAction::Key { key: k, down, repeat: false });
        }

        /// While captured, Cmd chords belong to the guest, not the menus.
        #[unsafe(method(performKeyEquivalent:))]
        fn perform_key_equivalent(&self, e: &NSEvent) -> objc2::runtime::Bool {
            if self.ivars().captured.get() {
                self.key(e, true);
                // AppKit does not deliver keyUp: for a key released while
                // Command is held, so a chord's key would stay down (and
                // repeat) in the guest: release it at once, as a tap. Without
                // Command the key's own keyUp: comes as usual.
                if e.modifierFlags().contains(NSEventModifierFlags::Command) {
                    self.key(e, false);
                }
                return objc2::runtime::Bool::YES;
            }
            objc2::runtime::Bool::NO
        }
    }
);

fn other_bit(e: &NSEvent) -> u8 {
    match e.buttonNumber() {
        2 => 0x04,
        3 => 0x08,
        4 => 0x10,
        _ => 0,
    }
}

/// The gap between two heads, in points.
const HEAD_GAP: f32 = 8.0;

/// Where each head is drawn in a view of `avail` points, as (origin, size)
/// from the top left: one head fills the view; two sit side by side in equal
/// columns, [`HEAD_GAP`] apart, as egui's `framebuffer_panel_dual` lays them
/// out. Each picture is then sized and centred in its area. Only head 0
/// takes the pointer.
fn head_areas(avail: (f32, f32), heads: usize) -> Vec<((f32, f32), (f32, f32))> {
    if heads < 2 {
        return vec![((0.0, 0.0), avail)];
    }
    let w = ((avail.0 - HEAD_GAP) / 2.0).max(0.0);
    vec![((0.0, 0.0), (w, avail.1)), ((w + HEAD_GAP, 0.0), (w, avail.1))]
}

/// The view size Actual Size wants for heads of these pixel sizes: side by
/// side, [`HEAD_GAP`] apart, as tall as the taller.
fn actual_size(heads: &[(f32, f32)]) -> (f32, f32) {
    let w: f32 = heads.iter().map(|h| h.0).sum::<f32>() + HEAD_GAP * heads.len().saturating_sub(1) as f32;
    (w, heads.iter().map(|h| h.1).fold(0.0, f32::max))
}

fn mods(e: &NSEvent) -> Mods {
    let f = e.modifierFlags();
    Mods {
        ctrl: f.contains(NSEventModifierFlags::Control),
        alt: f.contains(NSEventModifierFlags::Option),
        shift: f.contains(NSEventModifierFlags::Shift),
        cmd: f.contains(NSEventModifierFlags::Command),
    }
}

impl DisplayView {
    /// `direct`: where each head's frames are drawn
    /// (`FrameSink::present_directly`).
    pub fn new(mtm: MainThreadMarker, direct: [Arc<DirectHead>; 2]) -> Retained<Self> {
        let head = || {
            let this = mtm.alloc::<HeadView>().set_ivars(());
            // SAFETY: NSView's designated initialiser.
            let v: Retained<HeadView> = unsafe { msg_send![super(this), initWithFrame: NSRect::ZERO] };
            // A layer-hosting view: the layer is set before the view wants one.
            let layer = objc2_quartz_core::CAMetalLayer::new();
            v.setLayer(Some(&layer));
            v.setWantsLayer(true);
            v.setHidden(true);
            v
        };
        let state = State {
            direct,
            views: [head(), head()],
            sizes: [Cell::new(None), Cell::new(None)],
            shown: [Cell::new(None), Cell::new(None)],
            heads: Cell::new(1),
            head1_label: RefCell::new(None),
            sizing: Cell::new((iris_gui_core::controller::display::Sizing::Actual, None)),
            resized: Cell::new(false),
            captured: Cell::new(false),
            follow: Cell::new(false),
            buttons: Cell::new(0),
            overlay: RefCell::new(None),
        };
        let this = mtm.alloc::<DisplayView>().set_ivars(state);
        // SAFETY: NSView's designated initialiser.
        let v: Retained<DisplayView> =
            unsafe { msg_send![super(this), initWithFrame: NSRect::new(NSPoint::new(0.0, 0.0), NSSize::new(640.0, 512.0))] };
        v.setWantsLayer(true);
        for h in &v.ivars().views {
            v.addSubview(h);
        }
        // Cursor moves over the view arrive without capture (Follow mode),
        // whichever view has the keyboard; the area follows the view's size.
        // SAFETY: a tracking area owned by the view it reports to.
        unsafe {
            use objc2_app_kit::{NSTrackingArea, NSTrackingAreaOptions as T};
            let area = NSTrackingArea::initWithRect_options_owner_userInfo(
                mtm.alloc(),
                NSRect::ZERO,
                T::MouseMoved | T::ActiveInKeyWindow | T::InVisibleRect,
                Some(&v),
                None,
            );
            v.addTrackingArea(&area);
        }
        crate::ui::set_id(&v, "display");
        v
    }

    /// Device pixels per point where the view is shown.
    fn scale(&self) -> f32 {
        self.window().map(|w| w.backingScaleFactor()).unwrap_or(2.0) as f32
    }

    /// How many heads to draw, side by side ([`head_areas`]).
    pub fn set_heads(&self, n: usize) {
        let n = n.clamp(1, 2);
        if self.ivars().heads.replace(n) != n {
            if n == 1 {
                self.ivars().sizes[1].set(None);
            }
            self.fit();
            self.place_head1_label();
            self.draw();
        }
    }

    /// Say over head 1 that it has drawn nothing yet, or take that away.
    pub fn set_head1_waiting(&self, mtm: MainThreadMarker, waiting: bool) {
        let mut slot = self.ivars().head1_label.borrow_mut();
        match (waiting, slot.as_ref()) {
            (true, None) => {
                let l = crate::ui::label(mtm, &t!("fb-head-waiting"));
                l.setTextColor(Some(&objc2_app_kit::NSColor::lightGrayColor()));
                l.setFont(Some(&objc2_app_kit::NSFont::systemFontOfSize(15.0)));
                crate::ui::set_id(&l, "display.head1-waiting");
                self.addSubview(&l);
                *slot = Some(l);
            }
            (false, Some(l)) => {
                l.removeFromSuperview();
                *slot = None;
            }
            _ => {}
        }
        drop(slot);
        self.place_head1_label();
    }

    /// Centre the head-1 label in head 1's area.
    fn place_head1_label(&self) {
        let st = self.ivars();
        let slot = st.head1_label.borrow();
        let Some(l) = slot.as_ref() else { return };
        let b = self.bounds().size;
        let areas = head_areas((b.width as f32, b.height as f32), st.heads.get());
        l.setHidden(areas.len() < 2);
        let Some(&((ax, ay), (aw, ah))) = areas.get(1) else { return };
        l.sizeToFit();
        let s = l.frame().size;
        let x = ax as f64 + (aw as f64 - s.width) / 2.0;
        let y = ay as f64 + (ah as f64 - s.height) / 2.0;
        l.setFrameOrigin(NSPoint::new(x.round(), y.round()));
    }

    /// Follow the running machine: give it its views (a surface is the main
    /// thread's to make), and take up each head's picture size. Call on
    /// every tick while a machine runs; the frames themselves never come
    /// here.
    ///
    /// An error is a head's surface that could not be made, to tell the
    /// user: that head stays black.
    pub fn poll(&self) -> Result<(), String> {
        let st = self.ivars();
        let mut changed = false;
        let mut result = Ok(());
        for head in 0..st.heads.get() {
            if let Err(e) = st.direct[head].attach() {
                result = Err(e);
            }
            let size = st.direct[head].size().map(|(w, h)| (w as usize, h as usize));
            if size.is_some() && st.sizes[head].replace(size) != size {
                changed = true;
            }
        }
        if changed {
            // A new guest resolution: Actual Size changes the view's size,
            // and the window follows (`MainWindow::fit_window`).
            st.resized.set(true);
            self.fit();
            self.draw();
        }
        result
    }

    /// The window is back on screen: show what the heads hold now. Frames
    /// that came while it was hidden were kept and not drawn (wgpu draws
    /// into no hidden window), and a still guest sends no new one.
    pub fn reshow(&self) {
        self.draw();
        let st = self.ivars();
        for head in 0..st.heads.get() {
            if st.shown[head].get().is_some() {
                st.direct[head].redraw();
            }
        }
    }

    /// Forget the picture (a new run starts with the placeholder).
    pub fn clear(&self) {
        for s in &self.ivars().sizes {
            s.set(None);
        }
        self.draw();
    }

    /// What the view draws, for the `dump:display` script step: the head
    /// count, then each head's picture size and its rectangle in the view.
    pub fn describe(&self) -> String {
        let st = self.ivars();
        let b = self.bounds().size;
        let mut out = format!("display: {} head(s) in {:.0}x{:.0} pt", st.heads.get(), b.width, b.height);
        // SAFETY: a plain getter; the view is on the main thread.
        if let Some(clip) = unsafe { self.superview() } {
            let c = clip.bounds();
            out.push_str(&format!(", {:.0}x{:.0} pt visible at ({:.0},{:.0})", c.size.width, c.size.height, c.origin.x, c.origin.y));
        }
        for head in 0..st.heads.get() {
            match st.sizes[head].get() {
                Some((w, h)) => {
                    let ((x, y), (dw, dh), _) = self.picture_rect(head, w as f32, h as f32);
                    out.push_str(&format!("\n  head {head}: {w}x{h} px at ({x:.0},{y:.0}) {dw:.0}x{dh:.0} pt"));
                }
                None => out.push_str(&format!("\n  head {head}: no picture yet")),
            }
        }
        if let Some(l) = st.head1_label.borrow().as_ref() {
            out.push_str(&format!("\n  head 1 label: {:?}", l.stringValue().to_string()));
        }
        out
    }

    /// The guest screens side by side in pixels, and the gap between them in
    /// points. `None` before the first frame.
    pub fn guest_extent(&self) -> Option<((f64, f64), f64)> {
        let mut sizes = self.head_sizes();
        let first = *sizes.first()?;
        sizes.resize(self.ivars().heads.get(), first);
        let gap = HEAD_GAP * (sizes.len() - 1) as f32;
        let (w, h) = actual_size(&sizes);
        Some((((w - gap) as f64, h as f64), gap as f64))
    }

    /// Whether the guest's resolution changed since this was last asked; the
    /// first frame of a run counts.
    pub fn take_resized(&self) -> bool {
        self.ivars().resized.replace(false)
    }

    /// The sizing in force.
    pub fn sizing(&self) -> iris_gui_core::controller::display::Sizing {
        self.ivars().sizing.get().0
    }

    /// The pixel size of each head that has a picture, in head order.
    fn head_sizes(&self) -> Vec<(f32, f32)> {
        let st = self.ivars();
        st.sizes[..st.heads.get()].iter().filter_map(|s| s.get().map(|(w, h)| (w as f32, h as f32))).collect()
    }

    pub fn set_sizing(&self, sizing: iris_gui_core::controller::display::Sizing, nearest: Option<bool>) {
        if self.ivars().sizing.get() != (sizing, nearest) {
            self.ivars().sizing.set((sizing, nearest));
            self.fit();
            // Fit and Stretch share the view's size, so fit() does not
            // redraw; a still guest screen sends no new frame either.
            self.draw();
        }
    }

    /// Size the view in its scroll view: at Actual Size at least the guest's
    /// size (one pixel to a point; the scroll view scrolls the rest), else
    /// the visible area.
    pub fn fit(&self) {
        // SAFETY: a plain getter; the view is on the main thread.
        let Some(clip) = (unsafe { self.superview() }) else { return };
        let c = clip.bounds().size;
        let mut sizes = self.head_sizes();
        // A head with no picture yet is given the other's size, so the one
        // drawn already keeps its whole column.
        while !sizes.is_empty() && sizes.len() < self.ivars().heads.get() {
            sizes.push(sizes[0]);
        }
        let want = match self.ivars().sizing.get().0 {
            iris_gui_core::controller::display::Sizing::Actual if !sizes.is_empty() => {
                let (w, h) = actual_size(&sizes);
                NSSize::new(c.width.max(w as f64), c.height.max(h as f64))
            }
            _ => c,
        };
        let now = self.frame().size;
        if (now.width - want.width).abs() > 0.5 || (now.height - want.height).abs() > 0.5 {
            // The view is flipped: a picture larger than the window starts at
            // its top-left, as a page does, and stays there.
            self.setFrameSize(want);
            self.draw();
        }
    }

    /// The picture is larger than the visible area (there is something to
    /// scroll).
    fn scrolls(&self) -> bool {
        // SAFETY: a plain getter; the view is on the main thread.
        let Some(clip) = (unsafe { self.superview() }) else { return false };
        let (c, f) = (clip.bounds().size, self.frame().size);
        f.width > c.width + 0.5 || f.height > c.height + 0.5
    }

    /// The size, in points, of the picture as it is sized in a view of
    /// `avail` points, with nothing around it: every head and the gap between
    /// them. Stretch counts as the largest that fits keeping the aspect
    /// ratio. `None` before the first frame.
    pub fn picture_extent(&self, avail: NSSize) -> Option<(f64, f64)> {
        use iris_gui_core::controller::display::Sizing;
        let st = self.ivars();
        let areas = head_areas((avail.width as f32, avail.height as f32), st.heads.get());
        let scale = self.scale();
        let sizing = match st.sizing.get().0 {
            Sizing::Stretch => Sizing::Fit { integer_only: false },
            s => s,
        };
        let mut sizes = Vec::new();
        for (head, ((_, _), avail)) in areas.iter().enumerate() {
            if let Some((w, h)) = st.sizes[head].get() {
                let ((dw, dh), _) = iris_gui_core::controller::display::picture_size(sizing, *avail, (w as f32, h as f32), scale);
                sizes.push((dw, dh));
            }
        }
        if sizes.is_empty() {
            return None;
        }
        // A head with no picture yet keeps the room of the one drawn.
        while sizes.len() < st.heads.get() {
            sizes.push(sizes[0]);
        }
        let (w, h) = actual_size(&sizes);
        Some((w.round() as f64, h.round() as f64))
    }

    /// Head `head`'s picture rectangle in the view, in points from the top
    /// left: origin and size, centred in the head's area.
    fn picture_rect(&self, head: usize, w: f32, h: f32) -> ((f32, f32), (f32, f32), bool) {
        let b = self.bounds().size;
        let areas = head_areas((b.width as f32, b.height as f32), self.ivars().heads.get());
        let ((ax, ay), (aw, ah)) = areas.get(head).copied().unwrap_or(areas[0]);
        let scale = self.scale();
        let (sizing, _) = self.ivars().sizing.get();
        let ((dw, dh), integer) = iris_gui_core::controller::display::picture_size(sizing, (aw, ah), (w, h), scale);
        ((ax + (aw - dw) / 2.0, ay + (ah - dh) / 2.0), (dw, dh), integer)
    }

    /// Put each head's view over its picture's rectangle and tell wgpu of
    /// its size and filter; the picture is redrawn there at once. A head
    /// with no picture has no view on screen.
    pub fn draw(&self) {
        let st = self.ivars();
        // A window off screen (minimized, covered) needs nothing here: wgpu
        // skips the frames of a window that is not visible.
        let scale = self.scale();
        for head in 0..2 {
            let view = &st.views[head];
            let rect = (head < st.heads.get()).then(|| st.sizes[head].get()).flatten().map(|(w, h)| self.picture_rect(head, w as f32, h as f32));
            let Some(((x, y), (dw, dh), integer)) = rect.filter(|(_, (dw, dh), _)| *dw >= 1.0 && *dh >= 1.0) else {
                if st.shown[head].take().is_some() {
                    st.direct[head].set_window(None);
                }
                view.setHidden(true);
                continue;
            };
            // On the device-pixel grid.
            let px = |v: f32| (v * scale).round();
            let frame = NSRect::new(
                NSPoint::new((px(x) / scale) as f64, (px(y) / scale) as f64),
                NSSize::new((px(dw) / scale) as f64, (px(dh) / scale) as f64),
            );
            if view.frame() != frame {
                view.setFrame(frame);
            }
            view.setHidden(false);
            // The layer is the view's own, so its scale is ours to set.
            if let Some(layer) = view.layer() {
                if layer.contentsScale() != scale as f64 {
                    layer.setContentsScale(scale as f64);
                }
            }
            let want = Shown { size: (px(dw).max(1.0) as u32, px(dh).max(1.0) as u32), nearest: st.sizing.get().1.unwrap_or(integer) };
            let was = st.shown[head].replace(Some(want));
            if was == Some(want) {
                continue;
            }
            // The picture fills its view: the view is the picture's rectangle.
            if was.map(|s| s.nearest) != Some(want.nearest) {
                let nearest = want.nearest;
                st.direct[head].set_placer(Arc::new(move |_, win: (f32, f32)| ([0.0, 0.0, win.0, win.1], nearest)));
            }
            match was {
                None => {
                    let handle = Handle(std::ptr::NonNull::from(&***view).cast());
                    st.direct[head].set_window(Some((Arc::new(handle) as HostWindow, want.size.0, want.size.1)));
                }
                Some(s) if s.size != want.size => st.direct[head].resize(want.size.0, want.size.1),
                _ => {}
            }
        }
    }

    /// Follow the controller's capture state: hide and lock the cursor while
    /// captured, give it back otherwise.
    pub fn set_captured(&self, on: bool) {
        let st = self.ivars();
        if st.captured.get() == on {
            return;
        }
        st.captured.set(on);
        st.buttons.set(0);
        // SAFETY: plain CoreGraphics calls with no pointers.
        unsafe { CGAssociateMouseAndMouseCursorPosition(if on { 0 } else { 1 }) };
        if on {
            NSCursor::hide();
            if let Some(w) = self.window() {
                w.makeFirstResponder(Some(self));
            }
        } else {
            NSCursor::unhide();
        }
    }

    /// The message over a display with no picture.
    pub fn set_overlay(&self, mtm: MainThreadMarker, text: Option<&str>) {
        let st = self.ivars();
        let mut o = st.overlay.borrow_mut();
        match (text, o.as_ref()) {
            (None, Some(l)) => {
                l.removeFromSuperview();
                *o = None;
            }
            (Some(t), Some(l)) => l.setStringValue(&crate::ui::ns(t)),
            (Some(t), None) => {
                let l = crate::ui::label(mtm, t);
                l.setTextColor(Some(&objc2_app_kit::NSColor::lightGrayColor()));
                l.setFont(Some(&objc2_app_kit::NSFont::systemFontOfSize(18.0)));
                l.setTranslatesAutoresizingMaskIntoConstraints(false);
                self.addSubview(&l);
                l.centerXAnchor().constraintEqualToAnchor(&self.centerXAnchor()).setActive(true);
                l.centerYAnchor().constraintEqualToAnchor(&self.centerYAnchor()).setActive(true);
                *o = Some(l);
            }
            (None, None) => {}
        }
    }

    /// Follow the controller's pointer mode (Follow: no capture, steering).
    pub fn set_follow(&self, on: bool) {
        let st = self.ivars();
        if st.follow.get() != on {
            st.follow.set(on);
            st.buttons.set(0);
        }
    }

    /// The guest pixel under the event's location, clamped to the picture.
    fn guest_point(&self, e: &NSEvent) -> Option<(i32, i32)> {
        let st = self.ivars();
        // Only head 0 takes the pointer.
        let (w, h) = st.sizes[0].get()?;
        let (w, h) = (w as f32, h as f32);
        let p = self.convertPoint_fromView(e.locationInWindow(), None);
        let ((ox, oy), (dw, dh), _) = self.picture_rect(0, w, h);
        if dw <= 0.0 || dh <= 0.0 {
            return None;
        }
        // The view is flipped: its y grows down, as the guest's does.
        let gx = ((p.x as f32 - ox) * w / dw).floor().clamp(0.0, w - 1.0);
        let gy = ((p.y as f32 - oy) * h / dh).floor().clamp(0.0, h - 1.0);
        Some((gx as i32, gy as i32))
    }

    /// Follow mode: tell the controller where the host pointer is.
    fn follow_at(&self, e: &NSEvent, wheel_lines: f32, wheel_points: f32) {
        let Some((x, y)) = self.guest_point(e) else { return };
        crate::app::display(DisplayAction::PointerAt { x, y, buttons: self.ivars().buttons.get(), wheel_lines, wheel_points });
    }

    fn button(&self, e: &NSEvent, bit: u8, down: bool) {
        let st = self.ivars();
        if st.follow.get() {
            let b = if down { st.buttons.get() | bit } else { st.buttons.get() & !bit };
            st.buttons.set(b);
            self.follow_at(e, 0.0, 0.0);
            return;
        }
        if !st.captured.get() {
            return;
        }
        let b = if down { st.buttons.get() | bit } else { st.buttons.get() & !bit };
        st.buttons.set(b);
        let _ = e;
        crate::app::display(DisplayAction::Pointer { dx: 0.0, dy: 0.0, buttons: b, wheel_lines: 0.0, wheel_points: 0.0 });
    }

    fn motion(&self, e: &NSEvent) {
        let st = self.ivars();
        if st.follow.get() {
            self.follow_at(e, 0.0, 0.0);
            return;
        }
        if !st.captured.get() {
            return;
        }
        crate::app::display(DisplayAction::Pointer {
            dx: e.deltaX() as f32,
            dy: e.deltaY() as f32,
            buttons: st.buttons.get(),
            wheel_lines: 0.0,
            wheel_points: 0.0,
        });
    }

    fn key(&self, e: &NSEvent, down: bool) {
        let code = e.keyCode();
        // Follow mode: keys go to the guest while the display has the
        // keyboard, except Command chords, which stay the Mac's.
        let command = e.modifierFlags().contains(NSEventModifierFlags::Command);
        if self.ivars().follow.get() && !self.ivars().captured.get() && !command {
            if keys::is_modifier(code) {
                return;
            }
            if let Some(k) = keys::guest_key(code) {
                crate::app::display(DisplayAction::Key { key: k, down, repeat: down && e.isARepeat() });
            }
            return;
        }
        if !self.ivars().captured.get() {
            // Not captured: a shortcut the key map knows (F11); anything else
            // goes on to the window as usual (Tab moves the focus on, an
            // unused key beeps).
            let chars = e.charactersIgnoringModifiers().map(|s| s.to_string()).unwrap_or_default();
            match keys::shortcut_key(code, &chars) {
                Some(k) if down => crate::app::shortcut(k, mods(e)),
                Some(_) => {}
                // SAFETY: NSResponder's own handlers, with the event they got.
                None if down => unsafe { objc2::msg_send![super(self), keyDown: e] },
                None => unsafe { objc2::msg_send![super(self), keyUp: e] },
            }
            return;
        }
        if keys::is_modifier(code) {
            return;
        }
        if let Some(k) = keys::guest_key(code) {
            crate::app::display(DisplayAction::Key { key: k, down, repeat: down && e.isARepeat() });
        }
    }
}

define_class!(
    /// The display's clip view: it refits the display whenever it changes
    /// size, from whatever changed it (the window resized from an edge or a
    /// corner, the sidebar sliding, a scroll bar coming or going).
    #[unsafe(super(objc2_app_kit::NSClipView))]
    #[thread_kind = MainThreadOnly]
    #[name = "IRISDisplayClip"]
    pub struct DisplayClip;

    unsafe impl NSObjectProtocol for DisplayClip {}

    impl DisplayClip {
        #[unsafe(method(setFrameSize:))]
        fn set_frame_size(&self, size: NSSize) {
            // SAFETY: NSView's own setter.
            let _: () = unsafe { msg_send![super(self), setFrameSize: size] };
            if let Some(doc) = self.documentView() {
                if let Some(d) = doc.downcast_ref::<DisplayView>() {
                    d.fit();
                }
            }
        }
    }
);

/// A clip view for the display's scroll view.
pub fn clip(mtm: MainThreadMarker) -> Retained<objc2_app_kit::NSClipView> {
    let this = mtm.alloc::<DisplayClip>().set_ivars(());
    // SAFETY: NSView's designated initialiser.
    let v: Retained<DisplayClip> = unsafe { msg_send![super(this), initWithFrame: NSRect::ZERO] };
    Retained::into_super(v)
}
