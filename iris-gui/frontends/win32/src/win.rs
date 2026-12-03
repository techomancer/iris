//! Top-level windows other than the main one: a [`Panel`] is a framed window
//! whose content is laid out by a closure of its owner's (usually one or two
//! surfaces), and that asks its owner before it closes. Also what every frame
//! shares: the dark title bar, the icon, sizes in device-independent pixels.

use std::cell::RefCell;

use windows::core::{w, PCWSTR};
use windows::Win32::Foundation::{COLORREF, HWND, LPARAM, LRESULT, RECT, WPARAM};
use windows::Win32::Graphics::Dwm::{DwmSetWindowAttribute, DWMWA_CAPTION_COLOR, DWMWA_USE_IMMERSIVE_DARK_MODE};
use windows::Win32::Graphics::Gdi::{CreateSolidBrush, DeleteObject, FillRect, RedrawWindow, HDC, RDW_ALLCHILDREN, RDW_ERASE, RDW_FRAME, RDW_INVALIDATE};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::HiDpi::{GetDpiForSystem, GetDpiForWindow};
use windows::Win32::UI::Input::KeyboardAndMouse::EnableWindow;
use windows::Win32::UI::WindowsAndMessaging::*;

use crate::gfx::wide;

/// A wake from another thread: tick the controllers.
pub const WM_APP_WAKE: u32 = WM_APP + 1;
/// Run what `app::later` queued.
pub const WM_APP_LATER: u32 = WM_APP + 2;

const CLASS: PCWSTR = w!("IrisPanel");

struct State {
    /// Place the content: the window, then the client size in pixels.
    layout: Box<dyn Fn(HWND, i32, i32)>,
    /// The close button, Esc or Alt+F4. The owner destroys the window.
    on_close: Box<dyn Fn()>,
    /// The smallest client size, in device-independent pixels.
    min: (i32, i32),
    /// Messages the owner wants first (a native child's notifications,
    /// dropped files); `Some` when it dealt with one.
    hook: Option<Box<dyn Fn(u32, WPARAM, LPARAM) -> Option<LRESULT>>>,
    /// The name its place is remembered under, when it is.
    place: Option<&'static str>,
    /// It was maximized when it last closed.
    maximized: bool,
}

thread_local! {
    /// Every frame of ours, to restyle when the system's appearance changes.
    static FRAMES: RefCell<Vec<HWND>> = const { RefCell::new(Vec::new()) };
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

/// Pixels for `dip` device-independent pixels in `hwnd`.
pub fn px(hwnd: HWND, dip: f32) -> i32 {
    (dip * unsafe { GetDpiForWindow(hwnd) }.max(96) as f32 / 96.0).round() as i32
}

/// The frame's colours and icon: a dark title bar when the system is dark.
pub fn style_frame(hwnd: HWND) {
    let th = crate::ui::theme();
    unsafe {
        let dark: i32 = th.dark as i32;
        let _ = DwmSetWindowAttribute(hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE, &dark as *const _ as *const _, 4);
        // Windows 11 paints the caption this colour; older systems refuse
        // the attribute and keep their own.
        let caption = COLORREF(th.window.colorref());
        let _ = DwmSetWindowAttribute(hwnd, DWMWA_CAPTION_COLOR, &caption as *const _ as *const _, 4);
        if let Some(icon) = crate::icons::app_icon(GetSystemMetrics(SM_CXSMICON) as u32) {
            SendMessageW(hwnd, WM_SETICON, Some(WPARAM(0)), Some(LPARAM(icon.0 as isize)));
        }
        if let Some(icon) = crate::icons::app_icon(GetSystemMetrics(SM_CXICON) as u32) {
            SendMessageW(hwnd, WM_SETICON, Some(WPARAM(1)), Some(LPARAM(icon.0 as isize)));
        }
    }
    FRAMES.with(|f| {
        let mut f = f.borrow_mut();
        if !f.contains(&hwnd) {
            f.push(hwnd);
        }
    });
}

pub fn forget_frame(hwnd: HWND) {
    FRAMES.with(|f| f.borrow_mut().retain(|h| *h != hwnd));
}

/// The system's appearance changed: every frame takes the new colours.
pub fn restyle_frames() {
    let all = FRAMES.with(|f| f.borrow().clone());
    for hwnd in all {
        style_frame(hwnd);
        unsafe {
            let _ = RedrawWindow(Some(hwnd), None, None, RDW_INVALIDATE | RDW_ERASE | RDW_FRAME | RDW_ALLCHILDREN);
        }
    }
}

pub fn fill_background(hwnd: HWND, hdc: HDC) {
    unsafe {
        let mut rc = RECT::default();
        let _ = GetClientRect(hwnd, &mut rc);
        let brush = CreateSolidBrush(COLORREF(crate::ui::theme().window.colorref()));
        FillRect(hdc, &rc, brush);
        let _ = DeleteObject(brush.into());
    }
}

/// A framed window owned by `owner` (it stays above it and has no taskbar
/// button of its own), `w` by `h` device-independent pixels of content,
/// centred on its owner. Hidden until [`show`].
pub fn panel(owner: Option<HWND>, title: &str, w: i32, h: i32, resizable: bool, layout: impl Fn(HWND, i32, i32) + 'static, on_close: impl Fn() + 'static) -> HWND {
    unsafe {
        let dpi = owner.map(|o| GetDpiForWindow(o)).filter(|d| *d > 0).unwrap_or_else(|| GetDpiForSystem()) as i32;
        let style = if resizable { WS_OVERLAPPEDWINDOW } else { WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU };
        let mut rc = RECT { left: 0, top: 0, right: w * dpi / 96, bottom: h * dpi / 96 };
        let _ = windows::Win32::UI::HiDpi::AdjustWindowRectExForDpi(&mut rc, style, false, WINDOW_EX_STYLE(0), dpi as u32);
        let (ww, wh) = (rc.right - rc.left, rc.bottom - rc.top);
        let (mut x, mut y) = (CW_USEDEFAULT, CW_USEDEFAULT);
        if let Some(o) = owner {
            let mut orc = RECT::default();
            if GetWindowRect(o, &mut orc).is_ok() {
                x = orc.left + ((orc.right - orc.left) - ww) / 2;
                y = (orc.top + ((orc.bottom - orc.top) - wh) / 2).max(orc.top + 24);
                // Keep the title bar on the screen.
                x = x.max(0);
                y = y.max(0);
            }
        }
        let hwnd = CreateWindowExW(WS_EX_CONTROLPARENT, CLASS, PCWSTR(wide(title).as_ptr()), style | WS_CLIPCHILDREN, x, y, ww, wh, owner, None, None, None).unwrap_or_default();
        let st = Box::new(State { layout: Box::new(layout), on_close: Box::new(on_close), min: (w.min(360), h.min(200)), hook: None, place: None, maximized: false });
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, Box::into_raw(st) as isize);
        style_frame(hwnd);
        relayout(hwnd);
        hwnd
    }
}

/// Give a panel this content size, in the same device-independent pixels
/// [`panel`] takes, keeping it where it is.
pub fn resize_client(hwnd: HWND, w: i32, h: i32) {
    unsafe {
        let dpi = GetDpiForWindow(hwnd).max(96) as i32;
        let style = GetWindowLongPtrW(hwnd, GWL_STYLE) as u32;
        let mut rc = RECT { left: 0, top: 0, right: w * dpi / 96, bottom: h * dpi / 96 };
        let _ = windows::Win32::UI::HiDpi::AdjustWindowRectExForDpi(&mut rc, WINDOW_STYLE(style), false, WINDOW_EX_STYLE(0), dpi as u32);
        let _ = SetWindowPos(hwnd, None, 0, 0, rc.right - rc.left, rc.bottom - rc.top, SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE);
    }
    relayout(hwnd);
}

/// The smallest content size the user can drag it to.
pub fn set_min(hwnd: HWND, w: i32, h: i32) {
    if let Some(s) = state(hwnd) {
        s.min = (w, h);
    }
}

/// Give the panel's owner first sight of its messages.
pub fn set_hook(hwnd: HWND, hook: impl Fn(u32, WPARAM, LPARAM) -> Option<LRESULT> + 'static) {
    if let Some(s) = state(hwnd) {
        s.hook = Some(Box::new(hook));
    }
}

/// Where the windows' places are kept: the registry, per user. gui.json is
/// the core's and shared with the other shells, whose window places mean
/// nothing here.
const PLACES: PCWSTR = windows::core::w!("Software\\IRIS\\win32\\Windows");

/// Remember where `hwnd` is, under `name`. A full-screen window is saved as
/// it was before it went full screen (`before`).
pub fn save_place(hwnd: HWND, name: &str, before: Option<WINDOWPLACEMENT>) {
    use windows::Win32::System::Registry::{RegSetKeyValueW, HKEY_CURRENT_USER, REG_BINARY};
    let place = before.unwrap_or_else(|| {
        let mut p = WINDOWPLACEMENT { length: std::mem::size_of::<WINDOWPLACEMENT>() as u32, ..Default::default() };
        unsafe {
            let _ = GetWindowPlacement(hwnd, &mut p);
        }
        p
    });
    unsafe {
        let _ = RegSetKeyValueW(
            HKEY_CURRENT_USER,
            PLACES,
            PCWSTR(wide(name).as_ptr()),
            REG_BINARY.0,
            Some(&place as *const _ as *const _),
            std::mem::size_of::<WINDOWPLACEMENT>() as u32,
        );
    }
}

/// Put `hwnd` where it was when it last closed, hidden. `Some(maximized)`
/// when there was a place to go back to. Windows moves a window that would
/// land off every screen (a monitor since unplugged) back onto one.
pub fn restore_place(hwnd: HWND, name: &str) -> Option<bool> {
    use windows::Win32::System::Registry::{RegGetValueW, HKEY_CURRENT_USER, RRF_RT_REG_BINARY};
    let mut place = WINDOWPLACEMENT::default();
    let mut size = std::mem::size_of::<WINDOWPLACEMENT>() as u32;
    unsafe {
        RegGetValueW(HKEY_CURRENT_USER, PLACES, PCWSTR(wide(name).as_ptr()), RRF_RT_REG_BINARY, None, Some(&mut place as *mut _ as *mut _), Some(&mut size))
            .ok()
            .ok()?;
        if size != std::mem::size_of::<WINDOWPLACEMENT>() as u32 {
            return None;
        }
        let maximized = place.showCmd == SW_SHOWMAXIMIZED.0 as u32;
        place.length = std::mem::size_of::<WINDOWPLACEMENT>() as u32;
        place.showCmd = SW_HIDE.0 as u32;
        place.flags = WINDOWPLACEMENT_FLAGS(0);
        SetWindowPlacement(hwnd, &place).ok()?;
        Some(maximized)
    }
}

/// Keep this panel's place between runs, under `name`, and put it there now.
pub fn remember(hwnd: HWND, name: &'static str) {
    let maximized = restore_place(hwnd, name);
    if let Some(s) = state(hwnd) {
        s.place = Some(name);
        s.maximized = maximized.unwrap_or(false);
    }
}

fn state(hwnd: HWND) -> Option<&'static mut State> {
    unsafe { (GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *mut State).as_mut() }
}

/// Run the panel's layout for its size now.
pub fn relayout(hwnd: HWND) {
    let mut rc = RECT::default();
    unsafe {
        let _ = GetClientRect(hwnd, &mut rc);
    }
    if let Some(s) = state(hwnd) {
        (s.layout)(hwnd, rc.right, rc.bottom);
    }
}

pub fn show(hwnd: HWND) {
    let maximized = state(hwnd).is_some_and(|s| s.maximized);
    unsafe {
        let _ = ShowWindow(hwnd, if maximized { SW_SHOWMAXIMIZED } else { SW_SHOW });
        let _ = SetForegroundWindow(hwnd);
    }
}

pub fn set_title(hwnd: HWND, title: &str) {
    unsafe {
        let _ = SetWindowTextW(hwnd, PCWSTR(wide(title).as_ptr()));
    }
}

pub fn destroy(hwnd: HWND) {
    if hwnd.is_invalid() {
        return;
    }
    unsafe {
        // Give the keyboard back to the owner before the window goes, or
        // Windows activates whatever is behind the application.
        if let Ok(owner) = GetWindow(hwnd, GW_OWNER) {
            if GetForegroundWindow() == hwnd && !owner.is_invalid() {
                let _ = SetForegroundWindow(owner);
            }
        }
        let _ = DestroyWindow(hwnd);
    }
}

/// The client size in pixels.
pub fn client(hwnd: HWND) -> (i32, i32) {
    let mut rc = RECT::default();
    unsafe {
        let _ = GetClientRect(hwnd, &mut rc);
    }
    (rc.right, rc.bottom)
}

/// Whether `hwnd` is one of this module's panels.
pub fn is_panel(hwnd: HWND) -> bool {
    let mut name = [0u16; 16];
    let n = unsafe { GetClassNameW(hwnd, &mut name) } as usize;
    String::from_utf16_lossy(&name[..n]) == "IrisPanel"
}

unsafe extern "system" fn wndproc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    if matches!(msg, WM_NOTIFY | WM_DROPFILES) {
        if let Some(r) = state(hwnd).and_then(|s| s.hook.as_ref()).and_then(|h| h(msg, wp, lp)) {
            return r;
        }
    }
    match msg {
        WM_SIZE => {
            relayout(hwnd);
            LRESULT(0)
        }
        WM_ERASEBKGND => {
            fill_background(hwnd, HDC(wp.0 as *mut _));
            LRESULT(1)
        }
        WM_CLOSE => {
            if let Some(s) = state(hwnd) {
                (s.on_close)();
            }
            LRESULT(0)
        }
        WM_GETMINMAXINFO => {
            if let Some(s) = state(hwnd) {
                let info = &mut *(lp.0 as *mut MINMAXINFO);
                let dpi = GetDpiForWindow(hwnd).max(96);
                let style = WINDOW_STYLE(GetWindowLongPtrW(hwnd, GWL_STYLE) as u32);
                let mut rc = RECT { left: 0, top: 0, right: s.min.0 * dpi as i32 / 96, bottom: s.min.1 * dpi as i32 / 96 };
                let _ = windows::Win32::UI::HiDpi::AdjustWindowRectExForDpi(&mut rc, style, false, WINDOW_EX_STYLE(0), dpi);
                info.ptMinTrackSize.x = rc.right - rc.left;
                info.ptMinTrackSize.y = rc.bottom - rc.top;
            }
            LRESULT(0)
        }
        WM_DPICHANGED => {
            let rc = &*(lp.0 as *const RECT);
            let _ = SetWindowPos(hwnd, None, rc.left, rc.top, rc.right - rc.left, rc.bottom - rc.top, SWP_NOZORDER | SWP_NOACTIVATE);
            LRESULT(0)
        }
        WM_DESTROY => {
            if let Some(name) = state(hwnd).and_then(|s| s.place) {
                save_place(hwnd, name, None);
            }
            DefWindowProcW(hwnd, msg, wp, lp)
        }
        WM_NCDESTROY => {
            forget_frame(hwnd);
            let p = SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0) as *mut State;
            if !p.is_null() {
                drop(Box::from_raw(p));
            }
            DefWindowProcW(hwnd, msg, wp, lp)
        }
        _ => DefWindowProcW(hwnd, msg, wp, lp),
    }
}

/// Run a message loop until `done` says so, with `owner` unable to take
/// input meanwhile: how a window of ours is modal.
pub fn modal(owner: Option<HWND>, done: impl Fn() -> bool) {
    unsafe {
        if let Some(o) = owner {
            let _ = EnableWindow(o, false);
        }
        let mut msg = MSG::default();
        while !done() {
            let r = GetMessageW(&mut msg, None, 0, 0);
            if r.0 <= 0 {
                // The application is quitting: pass it on to the outer loop.
                if r.0 == 0 {
                    PostQuitMessage(msg.wParam.0 as i32);
                }
                break;
            }
            if !crate::app::pretranslate(&msg) {
                let _ = TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
        if let Some(o) = owner {
            let _ = EnableWindow(o, true);
            let _ = SetForegroundWindow(o);
        }
    }
}

/// Seconds since 1970 as the user's short date and time.
pub fn local_time(secs: u64) -> String {
    use windows::Win32::Foundation::{FILETIME, SYSTEMTIME};
    use windows::Win32::Globalization::{GetDateFormatEx, GetTimeFormatEx, DATE_SHORTDATE, TIME_NOSECONDS};
    use windows::Win32::System::Time::{FileTimeToSystemTime, SystemTimeToTzSpecificLocalTime};
    // A file time counts 100 ns from 1601.
    let ticks = (secs + 11_644_473_600) * 10_000_000;
    let ft = FILETIME { dwLowDateTime: ticks as u32, dwHighDateTime: (ticks >> 32) as u32 };
    let (mut utc, mut local) = (SYSTEMTIME::default(), SYSTEMTIME::default());
    unsafe {
        if FileTimeToSystemTime(&ft, &mut utc).is_err() || SystemTimeToTzSpecificLocalTime(None, &utc, &mut local).is_err() {
            return String::new();
        }
        let mut date = [0u16; 64];
        let mut time = [0u16; 64];
        let d = GetDateFormatEx(PCWSTR::null(), DATE_SHORTDATE, Some(&local), PCWSTR::null(), Some(&mut date), PCWSTR::null());
        let t = GetTimeFormatEx(PCWSTR::null(), TIME_NOSECONDS, Some(&local), PCWSTR::null(), Some(&mut time));
        format!("{} {}", String::from_utf16_lossy(&date[..(d - 1).max(0) as usize]), String::from_utf16_lossy(&time[..(t - 1).max(0) as usize]))
    }
}
