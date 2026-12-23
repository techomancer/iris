//! The main window: the menu bar, the command bar under it, the library on
//! the left, the machine on the right (its page when stopped, the guest
//! display when running) and the status bar along the bottom.
//!
//! The parts are child windows placed by [`layout`] from a small record of
//! what is shown, kept apart from the shell's own state: Windows asks for a
//! layout from inside calls the shell makes (showing, resizing), when the
//! shell itself is busy.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;
use std::time::{Duration, Instant};

use iris_gui_core::controller::app::AppController;
use iris_gui_core::controller::display::{follows_pointer, sizing, DisplayAction};
use windows::core::{w, PCWSTR};
use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
use windows::Win32::Graphics::Gdi::{GetMonitorInfoW, MonitorFromWindow, ScreenToClient, HDC, MONITORINFO, MONITOR_DEFAULTTONEAREST};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::HiDpi::GetDpiForWindow;
use windows::Win32::UI::WindowsAndMessaging::*;

use crate::gfx::wide;
use crate::ui::{Fill, Surface, Val};
use crate::win::{px, WM_APP_LATER, WM_APP_WAKE};
use crate::{display, menu, views};

const CLASS: PCWSTR = w!("IrisMain");
const TOOLBAR_H: f32 = 48.0;
const STATUS_H: f32 = 30.0;
const LIBRARY_W: f32 = 260.0;
/// How long a toast stays in the status bar.
const TOAST_FOR: Duration = Duration::from_secs(4);

/// What [`layout`] needs to know.
#[derive(Clone, Copy)]
struct Parts {
    toolbar: Surface,
    library: Surface,
    page: Surface,
    status: Surface,
    display: HWND,
    library_shown: bool,
    /// Full screen shows the library beside the guest, asked for by the
    /// toggle. Full screen starts without it; the left edge still slides
    /// the floating one in.
    full_library: bool,
    /// The display is in the pane (running, and not in a window of its own).
    display_shown: bool,
    fullscreen: bool,
}

/// What floats over the display in full screen, as on the Mac: the status bar
/// when the pointer nears the bottom edge (and for a moment on entering), the
/// library when it reaches the left edge.
#[derive(Clone, Copy, Default)]
struct Chrome {
    status: bool,
    library: bool,
    /// The status bar stays up until then (entering full screen).
    show_until: Option<Instant>,
    /// When the pointer left the floating library; it goes after a pause.
    left_at: Option<Instant>,
}

/// How long the status bar shows on entering full screen.
const STATUS_FIRST: Duration = Duration::from_millis(1500);
/// How near the bottom the pointer brings the status bar back, in DIPs:
/// before it reaches the edge, where the taskbar comes up.
const STATUS_REACH: f32 = 18.0;
/// How near the left edge brings the library in.
const LIBRARY_EDGE: f32 = 6.0;
/// How long the library waits after the pointer leaves it.
const LIBRARY_LINGER: Duration = Duration::from_millis(400);
/// The timer that watches the pointer while in full screen.
pub const TIMER_CHROME: usize = 3;

thread_local! {
    static PARTS: Cell<Option<Parts>> = const { Cell::new(None) };
    static CHROME: Cell<Chrome> = Cell::new(Chrome::default());
    /// A window's style and place from before it went full screen.
    static RESTORE: RefCell<HashMap<isize, (isize, WINDOWPLACEMENT)>> = RefCell::default();
}

pub struct MainWindow {
    pub hwnd: HWND,
    pub toolbar: Surface,
    pub library: Surface,
    pub page: Surface,
    pub status: Surface,
    pub display: HWND,
    menu: HMENU,
    library_shown: bool,
    /// The library docked beside the guest in full screen.
    full_library: bool,
    /// The guest's display is in the pane, as last laid out.
    display_in_pane: bool,
    tab: String,
    toast: Option<(String, Instant)>,
    fullscreen: bool,
    /// The display's own window, while it is detached.
    detached: Option<HWND>,
    /// The machine the display was last sized for, so a new one refits.
    was_running: bool,
    /// It was maximized when it last closed.
    pub start_maximized: bool,
}

pub fn register() {
    unsafe {
        let wc = WNDCLASSEXW {
            cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(wndproc),
            hInstance: GetModuleHandleW(None).unwrap_or_default().into(),
            hCursor: LoadCursorW(None, IDC_ARROW).unwrap_or_default(),
            // The icon the resource script embeds, for Alt+Tab and the taskbar.
            hIcon: LoadIconW(Some(GetModuleHandleW(None).unwrap_or_default().into()), PCWSTR(1 as *const u16)).unwrap_or_default(),
            lpszClassName: CLASS,
            ..Default::default()
        };
        RegisterClassExW(&wc);
    }
}

impl MainWindow {
    pub fn new() -> MainWindow {
        let menu = menu::bar();
        let hwnd = unsafe {
            CreateWindowExW(
                WINDOW_EX_STYLE(0),
                CLASS,
                PCWSTR(wide(&t!("app-name")).as_ptr()),
                WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN,
                CW_USEDEFAULT,
                CW_USEDEFAULT,
                CW_USEDEFAULT,
                CW_USEDEFAULT,
                None,
                Some(menu),
                None,
                None,
            )
        }
        .unwrap_or_default();
        crate::win::style_frame(hwnd);
        // Where it was when it last closed; the first time, 1180 by 760 as
        // the other shells open.
        let maximized = crate::win::restore_place(hwnd, "main");
        if maximized.is_none() {
            unsafe {
                let _ = SetWindowPos(hwnd, None, 0, 0, px(hwnd, 1180.0), px(hwnd, 760.0), SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE);
            }
        }
        let handler: crate::ui::Handler = Rc::new(|id: &str, v: Val| crate::app::view_event(id, v));
        let toolbar = Surface::new(hwnd, Fill::Window, handler.clone()).fixed();
        let library = Surface::new(hwnd, Fill::Window, handler.clone());
        let page = Surface::new(hwnd, Fill::Layer, handler.clone());
        let status = Surface::new(hwnd, Fill::Window, handler).fixed();
        let display = display::create(hwnd);
        let me = MainWindow {
            hwnd,
            toolbar,
            library,
            page,
            status,
            display,
            menu,
            library_shown: true,
            full_library: false,
            display_in_pane: false,
            tab: views::TAB_DETAILS.to_string(),
            toast: None,
            fullscreen: false,
            detached: None,
            was_running: false,
            start_maximized: maximized == Some(true),
        };
        me.publish(false);
        me
    }

    fn publish(&self, display_shown: bool) {
        PARTS.with(|p| {
            p.set(Some(Parts {
                toolbar: self.toolbar,
                library: self.library,
                page: self.page,
                status: self.status,
                display: self.display,
                library_shown: self.library_shown,
                full_library: self.full_library && self.fullscreen && self.detached.is_none(),
                display_shown,
                // Full screen in a window of its own leaves this one as it is.
                fullscreen: self.fullscreen && self.detached.is_none(),
            }))
        });
        layout(self.hwnd);
    }

    /// Show or hide the library. In full screen it docks beside the guest,
    /// as the real sidebar does in a window, and the floating one steps
    /// aside; in a window it is the pane on the left.
    pub fn toggle_library(&mut self) {
        if self.fullscreen && self.detached.is_none() {
            self.full_library = !self.full_library;
            if self.full_library {
                CHROME.with(|c| c.set(Chrome { library: false, left_at: None, ..c.get() }));
            }
            self.publish(self.display_in_pane);
            return;
        }
        self.library_shown = !self.library_shown;
    }

    pub fn set_tab(&mut self, tab: &str) {
        self.tab = tab.to_string();
    }

    pub fn toast(&mut self, text: &str) {
        self.toast = Some((text.to_string(), Instant::now()));
    }

    /// How long until the toast should go, when one is up.
    pub fn toast_due_in(&self) -> Option<Duration> {
        self.toast.as_ref().map(|(_, at)| TOAST_FOR.saturating_sub(at.elapsed()))
    }

    /// The window that holds the display now.
    pub fn display_window(&self) -> HWND {
        self.detached.unwrap_or(self.hwnd)
    }

    /// Redraw everything from the controller.
    pub fn refresh(&mut self, app: &AppController) {
        if self.toast.as_ref().is_some_and(|(_, at)| at.elapsed() >= TOAST_FOR) {
            self.toast = None;
        }
        let running = app.session().is_running();
        let title = match app.selected() {
            Some(name) => format!("{name} - {}", t!("app-name")),
            None => t!("app-name"),
        };
        if window_text(self.hwnd) != title {
            crate::win::set_title(self.hwnd, &title);
        }
        self.sync_display(app);
        self.toolbar.set(views::toolbar(app, self.library_shown));
        self.library.set(views::library(&app.library()));
        self.status.set(views::status(app, self.toast.as_ref().map(|(t, _)| t.as_str())));
        if running && self.detached.is_some() {
            self.page.set(views::detached_note());
        } else if !running {
            self.page.set(views::summary(app, &self.tab));
        }
        display::set_look(
            sizing(app.prefs()),
            app.prefs().display_filter,
            app.display_overlay(),
            app.session().dual_head(),
            app.session().head1_live(),
            follows_pointer(app.prefs()),
        );
        self.display_in_pane = running && self.detached.is_none();
        self.publish(self.display_in_pane);
        unsafe {
            let show = |h: HWND, on: bool| {
                if IsWindowVisible(h).as_bool() != on {
                    let _ = ShowWindow(h, if on { SW_SHOWNA } else { SW_HIDE });
                }
            };
            show(self.display, running);
            if running && !self.was_running {
                // A machine that starts takes the keyboard's attention.
                display::focus();
            }
        }
        self.was_running = running;
    }

    /// Follow the display controller: capture, full screen, the detached
    /// window. Called on every refresh and after every display action, so
    /// a change made from a menu shows as one made from the keyboard does.
    pub fn sync_display(&mut self, app: &AppController) {
        let d = app.display();
        let running = app.session().is_running();
        display::set_captured(d.captured() && running);
        let detach = d.detached() && running;
        if detach != self.detached.is_some() {
            if detach {
                let name = app.selected().unwrap_or_default().to_string();
                let display = self.display;
                let hwnd = crate::win::panel(
                    Some(self.hwnd),
                    &name,
                    1024,
                    768,
                    true,
                    move |_, w, h| unsafe {
                        let _ = SetWindowPos(display, None, 0, 0, w, h, SWP_NOZORDER | SWP_NOACTIVATE);
                    },
                    || crate::app::later(|| crate::app::display(DisplayAction::ToggleDetached)),
                );
                crate::win::remember(hwnd, "display");
                unsafe {
                    let _ = SetParent(self.display, Some(hwnd));
                }
                crate::win::relayout(hwnd);
                crate::win::show(hwnd);
                self.detached = Some(hwnd);
                display::focus();
            } else if let Some(panel) = self.detached.take() {
                set_fullscreen(panel, false, None);
                unsafe {
                    let _ = SetParent(self.display, Some(self.hwnd));
                }
                crate::win::destroy(panel);
            }
        }
        let want = d.fullscreen() && running;
        if want != self.fullscreen {
            self.fullscreen = want;
            // Full screen starts with the whole screen to the guest; the
            // toggle docks the library again, as on the Mac.
            self.full_library = false;
            match self.detached {
                Some(panel) => set_fullscreen(panel, want, None),
                None => {
                    set_fullscreen(self.hwnd, want, Some(self.menu));
                    let chrome = Chrome { status: want, show_until: want.then(|| Instant::now() + STATUS_FIRST), ..Chrome::default() };
                    CHROME.with(|c| c.set(chrome));
                    unsafe {
                        if want {
                            SetTimer(Some(self.hwnd), TIMER_CHROME, 100, None);
                        } else {
                            let _ = KillTimer(Some(self.hwnd), TIMER_CHROME);
                        }
                    }
                }
            }
            if want {
                display::focus();
            }
        }
    }

    /// Size the window that shows the display so the picture fits it
    /// exactly, at the whole-number scale it is nearest now.
    pub fn fit_window(&self) {
        let Some((gw, gh)) = display::guest_size() else { return };
        if self.fullscreen {
            return;
        }
        let top = self.display_window();
        unsafe {
            let (mut win, mut disp) = (RECT::default(), RECT::default());
            let _ = GetWindowRect(top, &mut win);
            let _ = GetClientRect(self.display, &mut disp);
            let scale = (disp.bottom / gh.max(1)).max(1);
            // What is around the display stays as it is.
            let (cw, ch) = ((win.right - win.left) - disp.right, (win.bottom - win.top) - disp.bottom);
            let mut info = MONITORINFO { cbSize: std::mem::size_of::<MONITORINFO>() as u32, ..Default::default() };
            let _ = GetMonitorInfoW(MonitorFromWindow(top, MONITOR_DEFAULTTONEAREST), &mut info);
            let work = info.rcWork;
            let mut scale = scale;
            while scale > 1 && (gw * scale + cw > work.right - work.left || gh * scale + ch > work.bottom - work.top) {
                scale -= 1;
            }
            let (w, h) = ((gw * scale + cw).min(work.right - work.left), (gh * scale + ch).min(work.bottom - work.top));
            let x = win.left.min(work.right - w).max(work.left);
            let y = win.top.min(work.bottom - h).max(work.top);
            if IsZoomed(top).as_bool() {
                let _ = ShowWindow(top, SW_RESTORE);
            }
            let _ = SetWindowPos(top, None, x, y, w, h, SWP_NOZORDER | SWP_NOACTIVATE);
        }
    }

    /// The screen rectangle of a command bar item or a status light.
    pub fn anchor(&self, id: &str) -> Option<RECT> {
        self.toolbar.screen_rect(id).or_else(|| self.status.screen_rect(id)).or_else(|| self.library.screen_rect(id))
    }
}

fn window_text(hwnd: HWND) -> String {
    let mut buf = [0u16; 256];
    let n = unsafe { GetWindowTextW(hwnd, &mut buf) }.max(0) as usize;
    String::from_utf16_lossy(&buf[..n])
}

/// Borderless over the whole monitor, or back to how it was.
fn set_fullscreen(hwnd: HWND, on: bool, menu: Option<HMENU>) {
    unsafe {
        if on {
            let style = GetWindowLongPtrW(hwnd, GWL_STYLE);
            let mut place = WINDOWPLACEMENT { length: std::mem::size_of::<WINDOWPLACEMENT>() as u32, ..Default::default() };
            let _ = GetWindowPlacement(hwnd, &mut place);
            RESTORE.with(|r| r.borrow_mut().insert(hwnd.0 as isize, (style, place)));
            let mut info = MONITORINFO { cbSize: std::mem::size_of::<MONITORINFO>() as u32, ..Default::default() };
            let _ = GetMonitorInfoW(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST), &mut info);
            let m = info.rcMonitor;
            if menu.is_some() {
                let _ = SetMenu(hwnd, None);
            }
            SetWindowLongPtrW(hwnd, GWL_STYLE, style & !(WS_OVERLAPPEDWINDOW.0 as isize));
            let _ = SetWindowPos(hwnd, Some(HWND_TOP), m.left, m.top, m.right - m.left, m.bottom - m.top, SWP_FRAMECHANGED | SWP_NOOWNERZORDER);
        } else if let Some((style, place)) = RESTORE.with(|r| r.borrow_mut().remove(&(hwnd.0 as isize))) {
            SetWindowLongPtrW(hwnd, GWL_STYLE, style);
            if let Some(m) = menu {
                let _ = SetMenu(hwnd, Some(m));
            }
            let _ = SetWindowPlacement(hwnd, &place);
            let _ = SetWindowPos(hwnd, None, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_FRAMECHANGED | SWP_NOOWNERZORDER);
        }
    }
}

thread_local! {
    /// A pointer position the test script gives, in DIPs, in place of the
    /// real one.
    static FAKE_POINTER: Cell<Option<(f32, f32)>> = const { Cell::new(None) };
}

pub fn fake_pointer(at: Option<(f32, f32)>) {
    FAKE_POINTER.with(|f| f.set(at));
}

/// What floats over the full-screen display now, for the test script.
pub fn describe_chrome() -> String {
    let c = CHROME.with(|c| c.get());
    let p = PARTS.with(|p| p.get());
    let full = p.is_some_and(|p| p.fullscreen);
    let docked = p.is_some_and(|p| p.full_library);
    format!("fullscreen={full} status={} library={} docked={docked}", c.status, c.library)
}

/// The pointer moved, or time passed, in full screen: show or hide what
/// floats over the display.
fn chrome_tick(hwnd: HWND) {
    let Some(p) = PARTS.with(|p| p.get()) else { return };
    if !p.fullscreen {
        return;
    }
    let mut c = CHROME.with(|c| c.get());
    let before = (c.status, c.library);
    let (w, h) = crate::win::client(hwnd);
    let mut at = POINT::default();
    match FAKE_POINTER.with(|f| f.get()) {
        Some((x, y)) => at = POINT { x: px(hwnd, x), y: px(hwnd, y) },
        None => unsafe {
            let _ = GetCursorPos(&mut at);
            let _ = ScreenToClient(hwnd, &mut at);
        },
    }
    let inside = at.x >= 0 && at.y >= 0 && at.x < w && at.y < h;
    let now = Instant::now();
    if display::captured() {
        // The guest has the pointer: nothing comes up over its screen.
        c = Chrome::default();
    } else {
        let bar = px(hwnd, STATUS_H);
        let near_bottom = inside && at.y >= h - px(hwnd, STATUS_REACH);
        let on_bar = c.status && inside && at.y >= h - bar;
        c.status = c.show_until.is_some_and(|t| now < t) || near_bottom || on_bar;
        if c.show_until.is_some_and(|t| now >= t) {
            c.show_until = None;
        }
        let lib_w = px(hwnd, LIBRARY_W).min(w / 2);
        if p.full_library {
            // It is already there, in the room the guest gave it.
            c.library = false;
            c.left_at = None;
        } else if inside && at.x <= px(hwnd, LIBRARY_EDGE) && !near_bottom {
            c.library = true;
            c.left_at = None;
        } else if c.library {
            if inside && at.x <= lib_w + px(hwnd, 8.0) {
                c.left_at = None;
            } else {
                let since = *c.left_at.get_or_insert(now);
                if now.duration_since(since) >= LIBRARY_LINGER {
                    c.library = false;
                    c.left_at = None;
                }
            }
        }
    }
    CHROME.with(|cell| cell.set(c));
    if before != (c.status, c.library) {
        layout(hwnd);
    }
}

/// Place the parts for the window's size now.
fn layout(hwnd: HWND) {
    let Some(p) = PARTS.with(|p| p.get()) else { return };
    let (w, h) = crate::win::client(hwnd);
    let in_main = |child: HWND| unsafe { GetParent(child).ok() == Some(hwnd) };
    if p.fullscreen {
        // The guest's screen, and what the pointer has brought up over it.
        let c = CHROME.with(|c| c.get());
        for s in [p.toolbar, p.page] {
            s.show(false);
        }
        let float = |s: Surface, x: i32, y: i32, cw: i32, ch: i32, on: bool| {
            if on {
                unsafe {
                    let _ = SetWindowPos(s.hwnd, Some(HWND_TOP), x, y, cw, ch, SWP_NOACTIVATE | SWP_SHOWWINDOW);
                }
            } else {
                s.show(false);
            }
        };
        let bar = px(hwnd, STATUS_H);
        // The library asked for by the toggle is docked beside the guest, as
        // the pane holds it in a window; the guest's screen gives it the room.
        let docked = if p.full_library { px(hwnd, LIBRARY_W).min(w / 2) } else { 0 };
        if in_main(p.display) {
            unsafe {
                let _ = SetWindowPos(p.display, None, docked, 0, (w - docked).max(0), h, SWP_NOZORDER | SWP_NOACTIVATE);
            }
        }
        float(p.status, 0, h - bar, w, bar, c.status);
        if p.full_library {
            p.library.place(0, 0, docked, h);
            p.library.show(true);
        } else {
            let lib_h = if c.status { h - bar } else { h };
            float(p.library, 0, 0, px(hwnd, LIBRARY_W).min(w / 2), lib_h, c.library);
        }
        return;
    }
    let (top, bottom) = (px(hwnd, TOOLBAR_H), px(hwnd, STATUS_H));
    let side = if p.library_shown { px(hwnd, LIBRARY_W).min(w / 2) } else { 0 };
    p.toolbar.place(0, 0, w, top);
    p.toolbar.show(true);
    p.status.place(0, h - bottom, w, bottom);
    p.status.show(true);
    p.library.place(0, top, side, (h - top - bottom).max(0));
    p.library.show(p.library_shown);
    let (cx, cy, cw, ch) = (side, top, (w - side).max(0), (h - top - bottom).max(0));
    p.page.place(cx, cy, cw, ch);
    p.page.show(!p.display_shown);
    if in_main(p.display) {
        unsafe {
            let _ = SetWindowPos(p.display, None, cx, cy, cw, ch, SWP_NOZORDER | SWP_NOACTIVATE);
        }
    }
}

unsafe extern "system" fn wndproc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    if let Some(r) = menu::bar_message(hwnd, msg, wp, lp) {
        return r;
    }
    match msg {
        WM_SIZE => {
            layout(hwnd);
            LRESULT(0)
        }
        WM_ERASEBKGND => {
            crate::win::fill_background(hwnd, HDC(wp.0 as *mut _));
            LRESULT(1)
        }
        WM_APP_WAKE => {
            crate::app::tick();
            LRESULT(0)
        }
        WM_APP_LATER => {
            crate::app::run_later();
            LRESULT(0)
        }
        WM_TIMER if wp.0 == TIMER_CHROME => {
            chrome_tick(hwnd);
            LRESULT(0)
        }
        WM_TIMER => {
            crate::app::timer(wp.0);
            LRESULT(0)
        }
        WM_COMMAND if lp.0 == 0 => {
            // A menu item, or a shortcut: both name a command.
            if let Some(id) = menu::command_of(wp.0 & 0xffff) {
                crate::app::later(move || crate::app::command(&id));
            }
            LRESULT(0)
        }
        WM_INITMENUPOPUP => {
            menu::opening(HMENU(wp.0 as *mut _), crate::app::start_label, crate::app::enabled, crate::app::checked, crate::app::devices_menu);
            LRESULT(0)
        }
        WM_SYSCOMMAND if (wp.0 & 0xfff0) == SC_KEYMENU as usize && display::wants_keys() => LRESULT(0),
        WM_SETFOCUS => {
            // Coming back to the window gives the keyboard back to the
            // guest's screen when that is what the window shows.
            if PARTS.with(|p| p.get()).is_some_and(|p| p.display_shown) {
                display::focus();
            }
            LRESULT(0)
        }
        WM_GETMINMAXINFO => {
            // Room for a 640 by 480 guest with the window's own furniture.
            let info = &mut *(lp.0 as *mut MINMAXINFO);
            let dpi = GetDpiForWindow(hwnd).max(96) as i32;
            info.ptMinTrackSize.x = 600 * dpi / 96;
            info.ptMinTrackSize.y = 400 * dpi / 96;
            LRESULT(0)
        }
        WM_DPICHANGED => {
            let rc = &*(lp.0 as *const RECT);
            let _ = SetWindowPos(hwnd, None, rc.left, rc.top, rc.right - rc.left, rc.bottom - rc.top, SWP_NOZORDER | SWP_NOACTIVATE);
            LRESULT(0)
        }
        WM_SETTINGCHANGE | WM_THEMECHANGED => {
            if crate::ui::theme_changed() {
                menu::allow_dark_menus();
                crate::win::restyle_frames();
                let _ = DrawMenuBar(hwnd);
            }
            DefWindowProcW(hwnd, msg, wp, lp)
        }
        WM_CLOSE => {
            crate::app::close_requested();
            LRESULT(0)
        }
        // Signing out or shutting down: the machine's settings and NVRAM are
        // saved by the controller's shutdown, which must run before Windows
        // ends the process.
        WM_ENDSESSION if wp.0 != 0 => {
            crate::app::shutdown();
            LRESULT(0)
        }
        WM_DESTROY => {
            // A full-screen window is remembered as it was before.
            let before = RESTORE.with(|r| r.borrow().get(&(hwnd.0 as isize)).map(|(_, p)| *p));
            crate::win::save_place(hwnd, "main", before);
            PostQuitMessage(0);
            LRESULT(0)
        }
        _ => DefWindowProcW(hwnd, msg, wp, lp),
    }
}
