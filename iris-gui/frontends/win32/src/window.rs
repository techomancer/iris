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
use windows::Win32::Foundation::{HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows::Win32::Graphics::Gdi::{GetMonitorInfoW, MonitorFromWindow, HDC, MONITORINFO, MONITOR_DEFAULTTONEAREST};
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
    /// The display is in the pane (running, and not in a window of its own).
    display_shown: bool,
    fullscreen: bool,
}

thread_local! {
    static PARTS: Cell<Option<Parts>> = const { Cell::new(None) };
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
    tab: String,
    toast: Option<(String, Instant)>,
    fullscreen: bool,
    /// The display's own window, while it is detached.
    detached: Option<HWND>,
    /// The machine the display was last sized for, so a new one refits.
    was_running: bool,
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
        // 1180 by 760, as the other shells open.
        unsafe {
            let _ = SetWindowPos(hwnd, None, 0, 0, px(hwnd, 1180.0), px(hwnd, 760.0), SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE);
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
            tab: views::TAB_DETAILS.to_string(),
            toast: None,
            fullscreen: false,
            detached: None,
            was_running: false,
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
                display_shown,
                fullscreen: self.fullscreen,
            }))
        });
        layout(self.hwnd);
    }

    pub fn toggle_library(&mut self) {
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
        self.publish(running && self.detached.is_none());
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
            match self.detached {
                Some(panel) => set_fullscreen(panel, want, None),
                None => set_fullscreen(self.hwnd, want, Some(self.menu)),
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

/// Place the parts for the window's size now.
fn layout(hwnd: HWND) {
    let Some(p) = PARTS.with(|p| p.get()) else { return };
    let (w, h) = crate::win::client(hwnd);
    let in_main = |child: HWND| unsafe { GetParent(child).ok() == Some(hwnd) };
    if p.fullscreen {
        // Nothing but the guest's screen.
        for s in [p.toolbar, p.library, p.page, p.status] {
            s.show(false);
        }
        if in_main(p.display) {
            unsafe {
                let _ = SetWindowPos(p.display, None, 0, 0, w, h, SWP_NOZORDER | SWP_NOACTIVATE);
            }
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
            menu::opening(HMENU(wp.0 as *mut _), crate::app::enabled, crate::app::checked, crate::app::devices_menu);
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
            PostQuitMessage(0);
            LRESULT(0)
        }
        _ => DefWindowProcW(hwnd, msg, wp, lp),
    }
}
