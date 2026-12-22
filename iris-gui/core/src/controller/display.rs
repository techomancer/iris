//! The guest display: input capture and its chords, full screen, the detached
//! window, and how the picture is scaled.
//!
//! The shell turns its native key events into physical [`GuestKey`]s (never
//! layout-translated: clanker/gui/keyboard-layout-send-physical-keys-not-logical.md)
//! and its pointer into deltas, and sends them here only while
//! [`DisplayController::captured`]. The rules for what a key does while
//! captured (the release chord, Ctrl+Alt+Esc, F11) live here, once.

use std::time::{Duration, Instant};

pub use winit::keyboard::KeyCode as GuestKey;
/// The guest's frames as the shell's presenter takes them.
pub use crate::model::framebuffer::{Frame, FrameSink};
#[cfg(feature = "wgpu")]
pub use crate::model::direct::DirectHead;
/// A window for [`FrameSink::present_directly`].
#[cfg(feature = "wgpu")]
pub use iris::wgpu::Window as HostWindow;

use super::keys::{CaptureChords, ModKey};
use super::Effect;
pub use crate::model::settings::{DisplayFilter, DisplayMode, PointerMode};
use crate::model::settings::GuiSettings;

/// How long the window must stay unfocused before a capture is released. Long
/// enough to ride out macOS's focus flicker around cursor grabs, short enough
/// that a real app switch frees the cursor promptly.
pub const FOCUS_LOSS_GRACE: Duration = Duration::from_millis(300);

/// Display intents. Key and pointer input arrive only while captured.
#[derive(Debug, Clone, PartialEq)]
pub enum DisplayAction {
    /// Route the keyboard and mouse to the guest (a click on the display).
    Capture,
    Release,
    /// The window gained or lost focus.
    Focus(bool),
    /// A physical key went down or up.
    Key { key: GuestKey, down: bool, repeat: bool },
    /// Relative motion in points, the buttons held (bit 0 left, 1 right,
    /// 2 middle, 3 and 4 the side buttons), and the wheel in lines and points.
    Pointer { dx: f32, dy: f32, buttons: u8, wheel_lines: f32, wheel_points: f32 },
    /// Follow mode: the host pointer is over guest pixel (x, y), with these
    /// buttons held and this much wheel. Sent without capture.
    PointerAt { x: i32, y: i32, buttons: u8, wheel_lines: f32, wheel_points: f32 },
    /// Capture the mouse, or follow the host pointer (app-wide).
    SetPointerMode(PointerMode),
    ToggleFullScreen,
    /// The window left full screen by itself (the green button, Esc in AppKit).
    FullScreenChanged(bool),
    ToggleDetached,
    SetMode(DisplayMode),
    /// The magnification in Scale mode, guest pixels to points.
    SetScale(f32),
    SetIntegerOnly(bool),
    SetFilter(DisplayFilter),
    /// Send a key chord the host would otherwise keep (View > Send Key).
    Send(GuestChord),
}

/// Chords the Send Key menu offers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuestChord {
    F11,
    CtrlAltDel,
    Escape,
}

/// Capture, full screen and the detached window.
#[derive(Debug)]
pub struct DisplayController {
    captured: bool,
    fullscreen: bool,
    detached: bool,
    chords: CaptureChords,
    held_mods: Vec<GuestKey>,
    chord_consumed: bool,
    last_buttons: u8,
    unfocused_since: Option<Instant>,
    /// Sub-unit motion and wheel carried to the next event.
    carry: (f32, f32, f32),
}

impl Default for DisplayController {
    fn default() -> Self {
        Self {
            captured: false,
            fullscreen: false,
            detached: false,
            chords: CaptureChords::default(),
            held_mods: Vec::new(),
            chord_consumed: false,
            last_buttons: 0,
            unfocused_since: None,
            carry: (0.0, 0.0, 0.0),
        }
    }
}

fn mod_key(k: ModKey) -> GuestKey {
    match k {
        ModKey::ControlLeft => GuestKey::ControlLeft,
        ModKey::ControlRight => GuestKey::ControlRight,
        ModKey::AltLeft => GuestKey::AltLeft,
        ModKey::AltRight => GuestKey::AltRight,
        ModKey::ShiftLeft => GuestKey::ShiftLeft,
        ModKey::ShiftRight => GuestKey::ShiftRight,
        ModKey::SuperLeft => GuestKey::SuperLeft,
        ModKey::SuperRight => GuestKey::SuperRight,
    }
}

fn is_modifier(k: GuestKey) -> bool {
    matches!(
        k,
        GuestKey::ShiftLeft
            | GuestKey::ShiftRight
            | GuestKey::ControlLeft
            | GuestKey::ControlRight
            | GuestKey::AltLeft
            | GuestKey::AltRight
            | GuestKey::SuperLeft
            | GuestKey::SuperRight
    )
}

/// Where the guest's input goes: the live PS/2 controller, or nowhere.
pub trait GuestInput {
    fn key(&self, key: GuestKey, down: bool);
    fn mouse(&self, buttons: u8, dx: i32, dy: i32, dz: i32);
}

/// Where Follow mode's pointer goes: the steering thread of the running machine.
pub trait GuestPointer {
    fn move_to(&self, x: i32, y: i32);
    fn buttons(&self, held: u8);
    fn wheel(&self, dz: i32);
}

impl GuestPointer for crate::model::pointer_follow::PointerFollower {
    fn move_to(&self, x: i32, y: i32) {
        crate::model::pointer_follow::PointerFollower::move_to(self, x, y)
    }
    fn buttons(&self, held: u8) {
        crate::model::pointer_follow::PointerFollower::buttons(self, held)
    }
    fn wheel(&self, dz: i32) {
        crate::model::pointer_follow::PointerFollower::wheel(self, dz)
    }
}

/// Whether the shell should follow the host pointer instead of capturing.
pub fn follows_pointer(prefs: &GuiSettings) -> bool {
    prefs.pointer_mode == PointerMode::Follow
}

impl GuestInput for iris::dev::ps2::Ps2Controller {
    fn key(&self, key: GuestKey, down: bool) {
        self.push_kb(key, down);
    }
    fn mouse(&self, buttons: u8, dx: i32, dy: i32, dz: i32) {
        self.push_mouse_input(buttons, dx, dy, dz);
    }
}

impl DisplayController {
    pub fn with_chords(chords: CaptureChords) -> Self {
        Self { chords, ..Self::default() }
    }

    /// Input goes to the guest: the shell hides and locks the host cursor.
    pub fn captured(&self) -> bool {
        self.captured
    }

    /// How long until a capture the window lost focus with is released (its
    /// grace runs out): the shell needs a tick then, or the pointer would
    /// stay frozen in the other app until some unrelated event.
    pub fn release_due_in(&self) -> Option<std::time::Duration> {
        let since = self.unfocused_since.filter(|_| self.captured)?;
        Some(FOCUS_LOSS_GRACE.saturating_sub(since.elapsed()))
    }

    pub fn fullscreen(&self) -> bool {
        self.fullscreen
    }

    pub fn detached(&self) -> bool {
        self.detached
    }

    /// The hint shown while captured: how to get the mouse back.
    pub fn release_hint(&self) -> String {
        t!("main-capture-release", keys = CaptureChords::release_text(cfg!(target_os = "macos")))
    }

    fn release_keys(&self) -> [GuestKey; 2] {
        [mod_key(self.chords.release[0]), mod_key(self.chords.release[1])]
    }

    fn chord_held(&self) -> bool {
        self.release_keys().iter().all(|k| self.held_mods.contains(k))
    }

    fn ctrl_alt_held(&self) -> bool {
        let ctrl = self.held_mods.iter().any(|k| matches!(k, GuestKey::ControlLeft | GuestKey::ControlRight));
        let alt = self.held_mods.iter().any(|k| matches!(k, GuestKey::AltLeft | GuestKey::AltRight));
        ctrl && alt
    }

    fn engage(&mut self) {
        if self.captured {
            return;
        }
        self.captured = true;
        self.held_mods.clear();
        self.chord_consumed = false;
        self.last_buttons = 0;
        self.unfocused_since = None;
        self.carry = (0.0, 0.0, 0.0);
    }

    /// Release, lifting every modifier the guest still thinks is held.
    fn release(&mut self, guest: Option<&dyn GuestInput>) {
        if !self.captured {
            return;
        }
        for k in self.held_mods.drain(..) {
            if let Some(g) = guest {
                g.key(k, false);
            }
        }
        self.captured = false;
        self.chord_consumed = false;
        self.last_buttons = 0;
        self.unfocused_since = None;
    }

    /// The machine stopped or halted: let go of the cursor without touching
    /// the guest (it may be gone).
    pub(crate) fn force_release(&mut self) {
        self.held_mods.clear();
        self.release(None);
    }

    /// Handle one action. `guest` is the running machine's input, when there
    /// is one; `prefs` holds the app-wide display settings (D22);
    /// `wheel_px_per_line` is the machine's `mouse_scroll_pixels_per_line`.
    pub fn apply(
        &mut self,
        action: DisplayAction,
        guest: Option<&dyn GuestInput>,
        prefs: &mut GuiSettings,
        wheel_px_per_line: f64,
    ) -> Vec<Effect> {
        self.apply_with(action, guest, None, prefs, wheel_px_per_line)
    }

    /// [`DisplayController::apply`], with Follow mode's pointer.
    pub fn apply_with(
        &mut self,
        action: DisplayAction,
        guest: Option<&dyn GuestInput>,
        pointer: Option<&dyn GuestPointer>,
        prefs: &mut GuiSettings,
        wheel_px_per_line: f64,
    ) -> Vec<Effect> {
        let mut fx = Vec::new();
        let follow = follows_pointer(prefs);
        match action {
            DisplayAction::Capture => {
                // Follow mode never captures: the pointer is shared.
                if guest.is_some() && !follow {
                    self.engage();
                }
            }
            DisplayAction::Release => self.release(guest),
            DisplayAction::Focus(true) => self.unfocused_since = None,
            DisplayAction::Focus(false) => {
                if self.captured {
                    self.unfocused_since.get_or_insert_with(Instant::now);
                }
                if follow {
                    // Keys typed elsewhere never reach the guest: lift what it holds.
                    for k in self.held_mods.drain(..) {
                        if let Some(g) = guest {
                            g.key(k, false);
                        }
                    }
                }
            }
            DisplayAction::Key { key, down, repeat } => {
                if !self.captured && !follow {
                    return fx;
                }
                let Some(g) = guest else { return fx };
                self.key(g, key, down, repeat);
            }
            DisplayAction::Pointer { dx, dy, buttons, wheel_lines, wheel_points } => {
                if !self.captured {
                    return fx;
                }
                let Some(g) = guest else { return fx };
                let per_line = if wheel_px_per_line > 0.0 { wheel_px_per_line as f32 } else { 1.0 };
                self.carry.0 += dx;
                self.carry.1 += dy;
                self.carry.2 += wheel_lines + wheel_points / per_line;
                let (mx, my, mz) = (self.carry.0.trunc(), self.carry.1.trunc(), self.carry.2.trunc());
                self.carry = (self.carry.0 - mx, self.carry.1 - my, self.carry.2 - mz);
                if buttons != self.last_buttons || mx != 0.0 || my != 0.0 || mz != 0.0 {
                    g.mouse(buttons, mx as i32, my as i32, mz as i32);
                    self.last_buttons = buttons;
                }
            }
            DisplayAction::PointerAt { x, y, buttons, wheel_lines, wheel_points } => {
                let (true, Some(p)) = (follow, pointer) else { return fx };
                p.move_to(x, y);
                if buttons != self.last_buttons {
                    p.buttons(buttons);
                    self.last_buttons = buttons;
                }
                let per_line = if wheel_px_per_line > 0.0 { wheel_px_per_line as f32 } else { 1.0 };
                self.carry.2 += wheel_lines + wheel_points / per_line;
                let mz = self.carry.2.trunc();
                self.carry.2 -= mz;
                p.wheel(mz as i32);
            }
            DisplayAction::SetPointerMode(m) => {
                if m == PointerMode::Follow {
                    self.release(guest);
                }
                prefs.pointer_mode = m;
                save(prefs, &mut fx);
            }
            DisplayAction::ToggleFullScreen => self.fullscreen = !self.fullscreen,
            DisplayAction::FullScreenChanged(on) => self.fullscreen = on,
            DisplayAction::ToggleDetached => self.detached = !self.detached,
            DisplayAction::SetMode(m) => {
                prefs.display_mode = m;
                save(prefs, &mut fx);
            }
            DisplayAction::SetScale(s) => {
                // egui's window scale; the Mac app sizes by `sizing`.
                prefs.vm_scale = s.clamp(0.25, 4.0);
                save(prefs, &mut fx);
            }
            DisplayAction::SetIntegerOnly(on) => {
                prefs.integer_only = on;
                save(prefs, &mut fx);
            }
            DisplayAction::SetFilter(f) => {
                prefs.display_filter = f;
                save(prefs, &mut fx);
            }
            DisplayAction::Send(chord) => {
                let Some(g) = guest else { return fx };
                // Lift what the guest holds so the chord arrives clean, then
                // put it back.
                let held = self.held_mods.clone();
                for k in &held {
                    g.key(*k, false);
                }
                let keys: &[GuestKey] = match chord {
                    GuestChord::F11 => &[GuestKey::F11],
                    GuestChord::Escape => &[GuestKey::Escape],
                    GuestChord::CtrlAltDel => &[GuestKey::ControlLeft, GuestKey::AltLeft, GuestKey::Delete],
                };
                for k in keys {
                    g.key(*k, true);
                }
                for k in keys.iter().rev() {
                    g.key(*k, false);
                }
                for k in &held {
                    g.key(*k, true);
                }
            }
        }
        fx
    }

    fn key(&mut self, g: &dyn GuestInput, key: GuestKey, down: bool, repeat: bool) {
        // Ctrl+Alt+Esc releases at once, the explicit fallback for the chord.
        if key == GuestKey::Escape && down && self.ctrl_alt_held() {
            self.release(Some(g));
            return;
        }
        if key == GuestKey::F11 {
            // Plain F11 toggles full screen (the shell's key map); Ctrl+Alt+F11
            // is the only way to send F11 to the guest, and it arrives bare.
            if down && !repeat && self.ctrl_alt_held() {
                self.chord_consumed = true;
                let held = self.held_mods.clone();
                for k in &held {
                    g.key(*k, false);
                }
                g.key(GuestKey::F11, true);
                g.key(GuestKey::F11, false);
                for k in &held {
                    g.key(*k, true);
                }
            } else if down && !repeat {
                self.fullscreen = !self.fullscreen;
            }
            return;
        }
        let was_chord = self.chord_held();
        if is_modifier(key) {
            if down {
                if !self.held_mods.contains(&key) {
                    self.held_mods.push(key);
                }
            } else {
                self.held_mods.retain(|k| *k != key);
            }
        } else if down && was_chord {
            self.chord_consumed = true;
        }
        let now_chord = self.chord_held();
        if now_chord && !was_chord {
            self.chord_consumed = false;
        }
        g.key(key, down);
        // The release chord fires on key-up, and only when nothing else was
        // pressed while it was held (so Ctrl+Alt+F11 still reaches the guest).
        if was_chord && !now_chord && !self.chord_consumed {
            self.release(Some(g));
        }
    }

    /// Release after a real focus loss; the grace rides out macOS's flicker.
    pub(crate) fn tick(&mut self, guest: Option<&dyn GuestInput>) {
        if self.captured && self.unfocused_since.is_some_and(|t| t.elapsed() >= FOCUS_LOSS_GRACE) {
            self.release(guest);
        }
    }
}

fn save(prefs: &mut GuiSettings, fx: &mut Vec<Effect>) {
    if let Err(e) = prefs.save() {
        fx.push(Effect::Toast(t!("toast-settings-save-failed", error = e)));
    }
}

/// How large to draw a guest picture of `px` pixels in `avail` points on a
/// screen of `ppp` device pixels per point, and whether to sample it nearest
/// (crisp) rather than linear.
///
/// `max_scale` (points per guest pixel) caps the picture: a window with room
/// for more centres the display at that scale instead of a fractional blow-up;
/// 0 means fit the window. A size within `INTEGER_SNAP` above a whole number of
/// device pixels per guest pixel snaps down to it, never up (overhanging the
/// view would clip rows). `integer_only` always snaps down to a whole multiple
/// when one fits.
pub fn draw_size(avail: (f32, f32), px: (f32, f32), ppp: f32, max_scale: f32, integer_only: bool) -> ((f32, f32), bool) {
    let aspect = px.0 / px.1;
    let mut fit = if avail.0 / avail.1 > aspect { (avail.1 * aspect, avail.1) } else { (avail.0, avail.0 / aspect) };
    if px.0 < 1.0 || px.1 < 1.0 || ppp <= 0.0 {
        return (fit, true);
    }
    if max_scale > 0.0 && fit.1 > px.1 * max_scale {
        fit = (px.0 * max_scale, px.1 * max_scale);
    }
    let dev = fit.1 * ppp / px.1;
    let n = (dev + 1e-3).floor();
    if n >= 1.0 && (integer_only || dev - n <= INTEGER_SNAP) {
        ((px.0 * n / ppp, px.1 * n / ppp), true)
    } else {
        (fit, false)
    }
}

/// How far above a whole device-pixel scale a fit may be and still be drawn at
/// it: makes an integer scale sticky when the window is a little too big.
pub const INTEGER_SNAP: f32 = 0.02;

/// How the guest picture is sized in its view.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Sizing {
    /// One guest pixel to a point: the view is at least that big (a shell
    /// scrolls it), and the picture sits in its middle.
    Actual,
    /// The largest that fits, keeping the aspect ratio; whole multiples only
    /// when asked.
    Fit { integer_only: bool },
    /// The whole view.
    Stretch,
}

/// The sizing the preferences ask for.
pub fn sizing(prefs: &GuiSettings) -> Sizing {
    match prefs.display_mode {
        DisplayMode::Actual => Sizing::Actual,
        DisplayMode::Fit => Sizing::Fit { integer_only: prefs.integer_only },
        DisplayMode::Stretch => Sizing::Stretch,
    }
}

/// The sizing for a display that is full screen or in a window. Actual Size is
/// a window's: full screen, the picture is as large as fits instead, so no
/// guest screen needs scrolling there.
pub fn sizing_in(prefs: &GuiSettings, fullscreen: bool) -> Sizing {
    match sizing(prefs) {
        Sizing::Actual if fullscreen => Sizing::Fit { integer_only: prefs.integer_only },
        s => s,
    }
}

/// The size for the window around a display, so it closes up around the
/// picture: no black at its sides, nothing to scroll unless the window would
/// outgrow `max`.
///
/// `window` and `view` are the window's and the display area's sizes now (the
/// rest of the window keeps its size), `picture` the size to show, and
/// `scroller` the thickness of a scroll bar that takes room of its own. When
/// one direction has to scroll, its bar gets room beside the picture, or the
/// bar would hide an edge and make the other direction scroll too. With
/// `grow` false the window only gets smaller.
pub fn window_around(
    window: (f64, f64),
    view: (f64, f64),
    picture: (f64, f64),
    min: (f64, f64),
    max: (f64, f64),
    scroller: f64,
    grow: bool,
) -> (f64, f64) {
    let rest = (window.0 - view.0, window.1 - view.1);
    let want = (picture.0 + rest.0, picture.1 + rest.1);
    let limit = if grow { max } else { (max.0.min(window.0), max.1.min(window.1)) };
    let wide = want.0 > limit.0 + 0.5;
    let tall = want.1 > limit.1 + 0.5;
    let w = if tall { want.0 + scroller } else { want.0 };
    let h = if wide { want.1 + scroller } else { want.1 };
    (w.min(limit.0).max(min.0), h.min(limit.1).max(min.1))
}

/// The window size to allow while the user drags an edge or a corner of a
/// window whose picture is scaled to fit: the picture's shape kept, so no
/// black can be dragged open.
///
/// `start` is the window's size when the drag began, `now` its size before
/// this step and `proposed` what the pointer asks for. `rest` is the part of
/// the window that is not picture and `px` the guest's size. The direction
/// dragged furthest sets the scale and the other follows.
pub fn drag_in_shape(
    start: (f64, f64),
    now: (f64, f64),
    proposed: (f64, f64),
    rest: (f64, f64),
    px: (f64, f64),
    min: (f64, f64),
    max: (f64, f64),
) -> (f64, f64) {
    if px.0 < 1.0 || px.1 < 1.0 {
        return proposed;
    }
    let scale = |size: (f64, f64)| ((size.0 - rest.0).max(1.0) / px.0, (size.1 - rest.1).max(1.0) / px.1);
    let (s, p) = (scale(start), scale(proposed));
    let far = |to: f64, from: f64| (to / from).ln().abs();
    let same = |a: f64, b: f64| (a - b).abs() < 0.5;
    // Dragging one edge proposes the other direction unchanged: it follows.
    let by_width = match (same(proposed.0, now.0), same(proposed.1, now.1)) {
        (false, true) => true,
        (true, false) => false,
        _ => far(p.0, s.0) >= far(p.1, s.1),
    };
    let (least, most) = (scale(min), scale(max));
    let k = if by_width { p.0 } else { p.1 };
    let k = k.min(most.0.min(most.1)).max(least.0.max(least.1));
    ((px.0 * k + rest.0).round(), (px.1 * k + rest.1).round())
}

/// The picture's size in points in a view of `avail` points, for a guest of
/// `px` pixels on a screen of `ppp` device pixels per point, and whether it
/// is a whole number of device pixels per guest pixel (drawn sharp then).
pub fn picture_size(sizing: Sizing, avail: (f32, f32), px: (f32, f32), ppp: f32) -> ((f32, f32), bool) {
    match sizing {
        Sizing::Actual => (px, true),
        Sizing::Fit { integer_only } => draw_size(avail, px, ppp, 0.0, integer_only),
        Sizing::Stretch => {
            let whole = |a: f32, p: f32| p >= 1.0 && ((a * ppp / p) - (a * ppp / p).round()).abs() < 1e-3;
            (avail, whole(avail.0, px.0) && whole(avail.1, px.1))
        }
    }
}

/// How a shell that gives its window for the frames
/// ([`FrameSink::present_directly`]) wants the picture: the preferences, the
/// screen's density, and a part of it magnified.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Layout {
    pub sizing: Sizing,
    pub filter: DisplayFilter,
    /// Device pixels per point.
    pub ppp: f32,
    /// How much larger than `sizing` asks for, at least 1.
    pub zoom: f32,
    /// The part of the picture in the window's middle when it is larger than
    /// the window: 0 to 1 across and down.
    pub centre: (f32, f32),
}

impl Layout {
    pub fn new(prefs: &GuiSettings, ppp: f32) -> Self {
        Self { sizing: sizing(prefs), filter: prefs.display_filter, ppp, zoom: 1.0, centre: (0.5, 0.5) }
    }

    /// Where a picture of `px` pixels goes in a window of `win` pixels (x0,
    /// y0, x1, y1), and whether to sample it nearest.
    ///
    /// Actual Size is one guest pixel to a point; where that does not fit it
    /// is one to a device pixel, and where that does not fit either, the
    /// picture is fitted: these windows have no scroll bars.
    pub fn place(&self, px: (f32, f32), win: (f32, f32)) -> ([f32; 4], bool) {
        let ppp = if self.ppp > 0.0 { self.ppp } else { 1.0 };
        let avail = (win.0 / ppp, win.1 / ppp);
        let fits = |(w, h): (f32, f32)| w <= avail.0 + 0.5 && h <= avail.1 + 0.5;
        let ((mut w, mut h), mut whole) = picture_size(self.sizing, avail, px, ppp);
        if !fits((w, h)) {
            let exact = (px.0 / ppp, px.1 / ppp);
            ((w, h), whole) = if self.sizing == Sizing::Actual && fits(exact) {
                (exact, true)
            } else {
                picture_size(Sizing::Fit { integer_only: false }, avail, px, ppp)
            };
        }
        let zoom = self.zoom.max(1.0);
        let (w, h) = ((w * ppp * zoom).round(), (h * ppp * zoom).round());
        let start = |size: f32, room: f32, centre: f32| {
            if size <= room {
                ((room - size) / 2.0).floor()
            } else {
                (room / 2.0 - centre * size).clamp(room - size, 0.0).round()
            }
        };
        let (x, y) = (start(w, win.0, self.centre.0), start(h, win.1, self.centre.1));
        let nearest = match self.filter {
            DisplayFilter::Auto => whole && zoom.fract() == 0.0,
            DisplayFilter::Nearest => true,
            DisplayFilter::Linear => false,
        };
        ([x, y, x + w, y + h], nearest)
    }

    /// The guest pixel under window pixel `at`, the nearest one when that is
    /// beside the picture.
    pub fn guest_at(&self, px: (f32, f32), win: (f32, f32), at: (f32, f32)) -> Option<(i32, i32)> {
        let ([x0, y0, x1, y1], _) = self.place(px, win);
        if px.0 < 1.0 || px.1 < 1.0 || x1 <= x0 || y1 <= y0 {
            return None;
        }
        let along = |p: f32, a: f32, b: f32, n: f32| ((p - a) / (b - a) * n).clamp(0.0, n - 1.0) as i32;
        Some((along(at.0, x0, x1, px.0), along(at.1, y0, y1, px.1)))
    }

    /// Zoom by `factor`, up to `max`, keeping what is under window pixel
    /// `focus` there (a pinch).
    pub fn zoom_at(&mut self, px: (f32, f32), win: (f32, f32), focus: (f32, f32), factor: f32, max: f32) {
        let ([x0, y0, x1, y1], _) = self.place(px, win);
        if x1 <= x0 || y1 <= y0 {
            return;
        }
        let was = self.zoom.max(1.0);
        self.zoom = (was * factor).clamp(1.0, max.max(1.0));
        let grown = self.zoom / was;
        let along = |a: f32, b: f32, focus: f32, room: f32| {
            let size = (b - a) * grown;
            centre_within((focus - a) / (b - a) + (room / 2.0 - focus) / size, size, room)
        };
        self.centre = (along(x0, x1, focus.0, win.0), along(y0, y1, focus.1, win.1));
    }

    /// Move a picture larger than the window by window pixels `by`; whether
    /// it could move at all.
    pub fn pan(&mut self, px: (f32, f32), win: (f32, f32), by: (f32, f32)) -> bool {
        let ([x0, y0, x1, y1], _) = self.place(px, win);
        let (w, h) = (x1 - x0, y1 - y0);
        if w <= win.0 && h <= win.1 {
            return false;
        }
        self.centre =
            (centre_within(self.centre.0 - by.0 / w, w, win.0), centre_within(self.centre.1 - by.1 / h, h, win.1));
        true
    }

    /// This layout as the presenter asks for it.
    #[cfg(feature = "wgpu")]
    pub fn placer(self) -> iris::wgpu::Placer {
        std::sync::Arc::new(move |px, win| self.place(px, win))
    }
}

/// `centre` no further out than where the picture's edge meets the window's.
fn centre_within(centre: f32, size: f32, room: f32) -> f32 {
    if size <= room {
        return 0.5;
    }
    let half = room / 2.0 / size;
    centre.clamp(half, 1.0 - half)
}

/// Whether to sample nearest, given the filter preference and whether the
/// size is a whole number of device pixels per guest pixel.
pub fn nearest(prefs: &GuiSettings, integer: bool) -> bool {
    match prefs.display_filter {
        DisplayFilter::Auto => integer,
        DisplayFilter::Nearest => true,
        DisplayFilter::Linear => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    fn layout(sizing: Sizing) -> Layout {
        Layout { sizing, filter: DisplayFilter::Auto, ppp: 2.0, zoom: 1.0, centre: (0.5, 0.5) }
    }

    #[test]
    fn a_pinch_keeps_what_is_under_it_and_a_drag_stops_at_the_edge() {
        let mut l = Layout::new(&GuiSettings::default(), 1.0);
        l.sizing = Sizing::Fit { integer_only: false };
        let (px, win) = ((1280.0, 1024.0), (1000.0, 800.0));
        assert!(!l.pan(px, win, (50.0, 0.0)), "a fitted picture has nowhere to go");
        let at = (600.0, 350.0);
        let before = l.guest_at(px, win, at).unwrap();
        l.zoom_at(px, win, at, 2.0, 8.0);
        let after = l.guest_at(px, win, at).unwrap();
        assert!((before.0 - after.0).abs() <= 2 && (before.1 - after.1).abs() <= 2, "{before:?} {after:?}");
        assert!(l.pan(px, win, (10_000.0, 10_000.0)));
        assert_eq!(l.guest_at(px, win, (0.0, 0.0)), Some((0, 0)));
        l.zoom_at(px, win, at, 0.01, 8.0);
        assert_eq!((l.zoom, l.centre), (1.0, (0.5, 0.5)));
    }

    #[test]
    fn actual_size_shrinks_to_device_pixels_then_to_the_window() {
        let l = layout(Sizing::Actual);
        let indy = (1280.0, 1024.0);
        assert_eq!(l.place(indy, (2560.0, 2048.0)), ([0.0, 0.0, 2560.0, 2048.0], true));
        assert_eq!(l.place(indy, (2560.0, 1600.0)), ([640.0, 288.0, 1920.0, 1312.0], true));
        assert_eq!(l.place(indy, (640.0, 1024.0)), ([0.0, 256.0, 640.0, 768.0], false));
    }

    #[test]
    fn a_magnified_picture_never_leaves_a_gap_at_an_edge() {
        let mut l = layout(Sizing::Fit { integer_only: false });
        l.zoom = 3.0;
        for centre in [(0.0, 0.0), (0.5, 0.5), (1.0, 1.0)] {
            l.centre = centre;
            let ([x0, y0, x1, y1], _) = l.place((1280.0, 1024.0), (1280.0, 1024.0));
            assert!(x0 <= 0.0 && y0 <= 0.0 && x1 >= 1280.0 && y1 >= 1024.0, "{centre:?}: {x0} {y0} {x1} {y1}");
        }
    }

    #[test]
    fn a_touch_finds_the_guest_pixel_under_it() {
        let mut l = layout(Sizing::Fit { integer_only: false });
        let (px, win) = ((1280.0, 1024.0), (2560.0, 1024.0));
        assert_eq!(l.guest_at(px, win, (640.0, 0.0)), Some((0, 0)));
        assert_eq!(l.guest_at(px, win, (0.0, 5000.0)), Some((0, 1023)), "beside the picture: its edge");
        l.zoom = 2.0;
        l.centre = (1.0, 1.0);
        assert_eq!(l.guest_at(px, win, (2559.0, 1023.0)), Some((1279, 1023)));
    }

    #[derive(Default)]
    struct Rec(RefCell<Vec<(GuestKey, bool)>>);
    impl GuestInput for Rec {
        fn key(&self, key: GuestKey, down: bool) {
            self.0.borrow_mut().push((key, down));
        }
        fn mouse(&self, _: u8, _: i32, _: i32, _: i32) {}
    }

    fn pc() -> DisplayController {
        DisplayController::with_chords(CaptureChords::for_platform(false))
    }

    fn key(d: &mut DisplayController, g: &Rec, k: GuestKey, down: bool) {
        let mut prefs = GuiSettings::default();
        d.apply(DisplayAction::Key { key: k, down, repeat: false }, Some(g), &mut prefs, 1.0);
    }

    #[derive(Default)]
    struct Steer(std::sync::Mutex<Vec<String>>);
    impl GuestPointer for Steer {
        fn move_to(&self, x: i32, y: i32) {
            self.0.lock().unwrap().push(format!("move {x},{y}"));
        }
        fn buttons(&self, held: u8) {
            self.0.lock().unwrap().push(format!("buttons {held}"));
        }
        fn wheel(&self, dz: i32) {
            if dz != 0 {
                self.0.lock().unwrap().push(format!("wheel {dz}"));
            }
        }
    }

    #[test]
    fn actual_size_is_for_a_window_and_full_screen_fits() {
        let mut p = GuiSettings::default();
        p.display_mode = DisplayMode::Actual;
        assert_eq!(sizing_in(&p, false), Sizing::Actual);
        assert_eq!(sizing_in(&p, true), Sizing::Fit { integer_only: p.integer_only });
        p.display_mode = DisplayMode::Stretch;
        assert_eq!(sizing_in(&p, true), Sizing::Stretch);
    }

    #[test]
    fn the_window_closes_up_around_the_picture() {
        let (min, max) = ((600.0, 400.0), (1512.0, 944.0));
        let around = |window, view, picture, grow| window_around(window, view, picture, min, max, 15.0, grow);
        // Black at the sides goes; the sidebar, toolbar and status bar stay.
        assert_eq!(around((1180.0, 760.0), (960.0, 680.0), (850.0, 680.0), true), (1070.0, 760.0));
        // Room for all of it: the window grows to it.
        assert_eq!(around((800.0, 600.0), (580.0, 520.0), (640.0, 480.0), true), (860.0, 560.0));
        // Too tall for the screen: as tall as goes, and room for the bar.
        assert_eq!(around((1180.0, 760.0), (960.0, 680.0), (1282.0, 1024.0), true), (1512.0, 944.0));
        assert_eq!(around((1180.0, 760.0), (1180.0, 680.0), (1282.0, 1024.0), true), (1297.0, 944.0));
        // After a drag the window only gives up black, and never grows.
        assert_eq!(around((1000.0, 700.0), (1000.0, 620.0), (1282.0, 1024.0), false), (1000.0, 700.0));
        assert_eq!(around((1400.0, 700.0), (1400.0, 620.0), (1282.0, 1024.0), false), (1297.0, 700.0));
    }

    #[test]
    fn dragging_a_scaled_window_keeps_the_pictures_shape() {
        let (rest, px) = ((220.0, 80.0), (1280.0, 1024.0));
        let (min, max) = ((600.0, 400.0), (1512.0, 944.0));
        let start = (860.0, 592.0); // half size
        let drag = |now, to| drag_in_shape(start, now, to, rest, px, min, max);
        let in_shape = |(w, h): (f64, f64)| ((w - rest.0) / (h - rest.1) - 1.25).abs() < 0.01;
        // The right edge out: the height follows, whether the system proposes
        // the height the drag began with or the one it has now.
        assert_eq!(drag(start, (988.0, 592.0)), (988.0, 694.0));
        assert_eq!(drag((988.0, 694.0), (924.0, 592.0)), (924.0, 643.0));
        assert_eq!(drag((988.0, 694.0), (924.0, 694.0)), (924.0, 643.0));
        // The bottom edge: the width follows.
        assert_eq!(drag(start, (860.0, 694.0)).1, 694.0);
        // A corner, in and out.
        for to in [(1000.0, 600.0), (700.0, 580.0), (870.0, 800.0)] {
            assert!(in_shape(drag(start, to)), "{to:?}");
        }
        // Never past the screen or under the window's least size.
        let big = drag(start, (3000.0, 2000.0));
        assert!(big.0 <= max.0 && big.1 <= max.1 && in_shape(big), "{big:?}");
        let small = drag(start, (300.0, 300.0));
        assert!(small.0 >= min.0 && small.1 >= min.1 && in_shape(small), "{small:?}");
    }

    #[test]
    fn follow_mode_steers_and_types_without_capture() {
        let mut d = DisplayController::default();
        let g = Rec::default();
        let p = Steer::default();
        let mut prefs = GuiSettings::default();
        let at = |x, y, buttons| DisplayAction::PointerAt { x, y, buttons, wheel_lines: 0.0, wheel_points: 0.0 };
        // Capture mode ignores positions.
        d.apply_with(at(5, 5, 0), Some(&g), Some(&p), &mut prefs, 1.0);
        assert!(p.0.lock().unwrap().is_empty());
        d.apply_with(DisplayAction::SetPointerMode(PointerMode::Follow), Some(&g), Some(&p), &mut prefs, 1.0);
        d.apply_with(DisplayAction::Capture, Some(&g), Some(&p), &mut prefs, 1.0);
        assert!(!d.captured(), "Follow never captures");
        d.apply_with(at(10, 20, 0), Some(&g), Some(&p), &mut prefs, 1.0);
        d.apply_with(at(10, 20, 1), Some(&g), Some(&p), &mut prefs, 1.0);
        assert_eq!(*p.0.lock().unwrap(), ["move 10,20", "move 10,20", "buttons 1"]);
        // Keys reach the guest without capture.
        d.apply_with(DisplayAction::Key { key: GuestKey::KeyA, down: true, repeat: false }, Some(&g), Some(&p), &mut prefs, 1.0);
        assert_eq!(*g.0.borrow(), [(GuestKey::KeyA, true)]);
    }

    #[test]
    fn the_release_chord_fires_on_key_up_when_nothing_else_was_pressed() {
        let g = Rec::default();
        let mut d = pc();
        let mut prefs = GuiSettings::default();
        d.apply(DisplayAction::Capture, Some(&g), &mut prefs, 1.0);
        key(&mut d, &g, GuestKey::ControlLeft, true);
        key(&mut d, &g, GuestKey::AltLeft, true);
        assert!(d.captured());
        key(&mut d, &g, GuestKey::AltLeft, false);
        assert!(!d.captured(), "chord released");
        // Ctrl was still held in the guest: the release lifted it.
        assert_eq!(g.0.borrow().last(), Some(&(GuestKey::ControlLeft, false)));
    }

    #[test]
    fn ctrl_alt_f11_sends_a_bare_f11_and_keeps_capture() {
        let g = Rec::default();
        let mut d = pc();
        let mut prefs = GuiSettings::default();
        d.apply(DisplayAction::Capture, Some(&g), &mut prefs, 1.0);
        key(&mut d, &g, GuestKey::ControlLeft, true);
        key(&mut d, &g, GuestKey::AltLeft, true);
        g.0.borrow_mut().clear();
        key(&mut d, &g, GuestKey::F11, true);
        let sent = g.0.borrow().clone();
        assert_eq!(
            sent,
            [
                (GuestKey::ControlLeft, false),
                (GuestKey::AltLeft, false),
                (GuestKey::F11, true),
                (GuestKey::F11, false),
                (GuestKey::ControlLeft, true),
                (GuestKey::AltLeft, true),
            ]
        );
        key(&mut d, &g, GuestKey::AltLeft, false);
        key(&mut d, &g, GuestKey::ControlLeft, false);
        assert!(d.captured(), "a used chord does not release");
        assert!(!d.fullscreen());
    }

    #[test]
    fn plain_f11_toggles_full_screen_and_ctrl_alt_esc_releases() {
        let g = Rec::default();
        let mut d = pc();
        let mut prefs = GuiSettings::default();
        d.apply(DisplayAction::Capture, Some(&g), &mut prefs, 1.0);
        key(&mut d, &g, GuestKey::F11, true);
        assert!(d.fullscreen());
        assert!(g.0.borrow().is_empty(), "plain F11 never reaches the guest");
        key(&mut d, &g, GuestKey::ControlRight, true);
        key(&mut d, &g, GuestKey::AltRight, true);
        key(&mut d, &g, GuestKey::Escape, true);
        assert!(!d.captured());
    }

    #[test]
    fn focus_loss_releases_after_the_grace() {
        let g = Rec::default();
        let mut d = pc();
        let mut prefs = GuiSettings::default();
        d.apply(DisplayAction::Capture, Some(&g), &mut prefs, 1.0);
        d.apply(DisplayAction::Focus(false), Some(&g), &mut prefs, 1.0);
        d.tick(Some(&g));
        assert!(d.captured(), "a flicker does not release");
        d.unfocused_since = Some(Instant::now() - FOCUS_LOSS_GRACE);
        d.tick(Some(&g));
        assert!(!d.captured());
    }

    #[test]
    fn no_guest_no_capture() {
        let mut d = pc();
        let mut prefs = GuiSettings::default();
        d.apply(DisplayAction::Capture, None, &mut prefs, 1.0);
        assert!(!d.captured());
    }

    const FB: (f32, f32) = (1280.0, 1024.0);

    #[test]
    fn exact_fit_is_integer_and_nearest() {
        assert_eq!(draw_size(FB, FB, 1.0, 0.0, false), (FB, true));
        assert_eq!(draw_size(FB, FB, 2.0, 0.0, false), (FB, true));
        assert_eq!(draw_size((2560.0, 2048.0), FB, 1.0, 0.0, false), ((2560.0, 2048.0), true));
    }

    #[test]
    fn slightly_large_window_snaps_down_never_up() {
        assert_eq!(draw_size((1290.0, 1034.0), FB, 1.0, 0.0, false), (FB, true));
        let (size, nearest) = draw_size((1280.0, 1020.0), FB, 1.0, 0.0, false);
        assert!(!nearest);
        assert!(size.1 <= 1020.0);
    }

    #[test]
    fn fractional_fit_is_filtered_unless_integer_only() {
        assert_eq!(draw_size((1600.0, 1280.0), FB, 1.0, 0.0, false), ((1600.0, 1280.0), false));
        assert_eq!(draw_size((1600.0, 1280.0), FB, 1.0, 0.0, true), (FB, true));
    }

    #[test]
    fn larger_window_is_capped_at_the_scale() {
        assert_eq!(draw_size((1734.0, 1080.0), FB, 1.0, 1.0, false), (FB, true));
        assert_eq!(draw_size((3000.0, 2000.0), FB, 2.0, 1.0, false), (FB, true));
        assert_eq!(draw_size((3000.0, 2000.0), FB, 2.0, 0.5, false), ((640.0, 512.0), true));
        let (size, nearest) = draw_size((1000.0, 800.0), FB, 1.0, 1.0, false);
        assert!(!nearest);
        assert!(size.1 <= 800.0);
    }
}
