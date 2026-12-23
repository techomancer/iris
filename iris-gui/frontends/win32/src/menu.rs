//! Menus: the window's menu bar over the controllers' command ids, the pop-up
//! menus the views open, and what it takes for both to follow the system's
//! dark appearance.
//!
//! The bar is an ordinary Windows menu bar, so Alt, the arrow keys and the
//! screen readers work as they do everywhere. Each item carries a command id;
//! whether it can run, and whether it is ticked, is asked of the controller
//! when its menu opens (`WM_INITMENUPOPUP`), never kept here.

use std::cell::RefCell;

use iris_gui_core::controller::commands::{id_of, menu as m};
use iris_gui_core::controller::help::HelpPage;
use iris_gui_core::controller::ids::toolbar as tb;
use iris_gui_core::controller::keys::{Command, KeyMap};
use windows::core::{w, PCSTR, PCWSTR};
use windows::Win32::Foundation::{COLORREF, HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
use windows::Win32::Graphics::Gdi::{
    CreateSolidBrush, DeleteObject, DrawTextW, FillRect, GetWindowDC, MapWindowPoints, OffsetRect, ReleaseDC, SetBkMode, SetTextColor,
    DT_CENTER, DT_HIDEPREFIX, DT_SINGLELINE, DT_VCENTER, HDC, TRANSPARENT,
};
use windows::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
use windows::Win32::UI::Controls::{DRAWITEMSTRUCT, ODS_DISABLED, ODS_GRAYED, ODS_HOTLIGHT, ODS_NOACCEL, ODS_SELECTED};
use windows::Win32::UI::WindowsAndMessaging::*;

use crate::gfx::wide;

/// One entry of a pop-up menu.
#[derive(Debug, Clone, Default)]
pub struct Item {
    /// What choosing it returns; empty for what cannot be chosen.
    pub id: String,
    pub label: String,
    pub enabled: bool,
    pub checked: bool,
    pub separator: bool,
    pub sub: Vec<Item>,
}

impl Item {
    pub fn new(id: impl Into<String>, label: impl Into<String>) -> Item {
        Item { id: id.into(), label: label.into(), enabled: true, ..Default::default() }
    }
    pub fn separator() -> Item {
        Item { separator: true, ..Default::default() }
    }
    /// A line that only names what follows.
    pub fn heading(label: impl Into<String>) -> Item {
        Item { label: label.into(), enabled: false, ..Default::default() }
    }
    pub fn submenu(label: impl Into<String>, sub: Vec<Item>) -> Item {
        Item { label: label.into(), enabled: true, sub, ..Default::default() }
    }
    pub fn checked(mut self, on: bool) -> Item {
        self.checked = on;
        self
    }
    pub fn enabled(mut self, on: bool) -> Item {
        self.enabled = on;
        self
    }
}

fn fill(menu: HMENU, items: &[Item], ids: &mut Vec<String>) {
    for it in items {
        unsafe {
            if it.separator {
                let _ = AppendMenuW(menu, MF_SEPARATOR, 0, PCWSTR::null());
                continue;
            }
            let label = wide(&it.label.replace('&', "&&"));
            let mut flags = MF_STRING;
            if !it.enabled {
                flags |= MF_GRAYED;
            }
            if it.checked {
                flags |= MF_CHECKED;
            }
            if !it.sub.is_empty() {
                if let Ok(sub) = CreatePopupMenu() {
                    fill(sub, &it.sub, ids);
                    let _ = AppendMenuW(menu, flags | MF_POPUP, sub.0 as usize, PCWSTR(label.as_ptr()));
                }
                continue;
            }
            ids.push(it.id.clone());
            let _ = AppendMenuW(menu, flags, ids.len(), PCWSTR(label.as_ptr()));
        }
    }
}

/// Show `items` at the screen point and wait for a choice: the chosen
/// entry's id, or `None` when the menu was dismissed. Nothing of the shell's
/// may be borrowed while this runs: the menu has a message loop of its own.
pub fn popup(owner: HWND, items: &[Item], x: i32, y: i32) -> Option<String> {
    if items.is_empty() {
        return None;
    }
    unsafe {
        let menu = CreatePopupMenu().ok()?;
        let mut ids = Vec::new();
        fill(menu, items, &mut ids);
        let top = GetAncestor(owner, GA_ROOT);
        let _ = SetForegroundWindow(top);
        let picked = TrackPopupMenu(menu, TPM_RETURNCMD | TPM_RIGHTBUTTON | TPM_NONOTIFY, x, y, None, top, None);
        let _ = DestroyMenu(menu);
        let n = picked.0 as usize;
        (n > 0).then(|| ids.get(n - 1).cloned()).flatten().filter(|id| !id.is_empty())
    }
}

/// [`popup`] at the pointer.
pub fn popup_at_cursor(owner: HWND, items: &[Item]) -> Option<String> {
    let mut p = POINT::default();
    unsafe {
        let _ = GetCursorPos(&mut p);
    }
    popup(owner, items, p.x, p.y)
}

/// Let the system draw this process's menus dark when the system is dark.
/// The two calls are how Windows' own programs ask for it; they are found by
/// ordinal and skipped where they are missing.
pub fn allow_dark_menus() {
    unsafe {
        let Ok(ux) = LoadLibraryW(w!("uxtheme.dll")) else { return };
        // SetPreferredAppMode(AllowDark)
        if let Some(f) = GetProcAddress(ux, PCSTR(135 as *const u8)) {
            let f: unsafe extern "system" fn(i32) -> i32 = std::mem::transmute(f);
            // AllowDark follows the system; ForceDark and ForceLight follow
            // IRIS_WIN32_THEME when it is set.
            f(match crate::gfx::forced_dark() {
                Some(true) => 2,
                Some(false) => 3,
                None => 1,
            });
        }
        // FlushMenuThemes()
        if let Some(f) = GetProcAddress(ux, PCSTR(136 as *const u8)) {
            let f: unsafe extern "system" fn() = std::mem::transmute(f);
            f();
        }
    }
}

thread_local! {
    /// The bar's command ids; an item's number is its index here plus `BASE`.
    static IDS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    /// The Devices menu, filled again each time it opens.
    static DEVICES: RefCell<Option<HMENU>> = const { RefCell::new(None) };
}

const BASE: usize = 1000;
/// Numbers for the Devices menu's items, which come and go.
const DEVICE_BASE: usize = 20000;

thread_local! {
    static DEVICE_IDS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
}

fn number(id: &str) -> usize {
    IDS.with(|ids| {
        let mut ids = ids.borrow_mut();
        ids.push(id.to_string());
        BASE + ids.len() - 1
    })
}

/// The command id of a menu item's number.
pub fn command_of(n: usize) -> Option<String> {
    if n >= DEVICE_BASE {
        return DEVICE_IDS.with(|ids| ids.borrow().get(n - DEVICE_BASE).cloned());
    }
    IDS.with(|ids| n.checked_sub(BASE).and_then(|i| ids.borrow().get(i).cloned()))
}

/// A menu item's text: its label, then its shortcut.
fn item_text(label: &str, id: &str) -> Vec<u16> {
    let keys = KeyMap::default();
    let chord = Command::ALL.iter().copied().find(|c| id_of(*c) == id).and_then(|c| keys.chord(c)).map(|c| c.display(false));
    let text = match chord {
        Some(c) => format!("{}\t{c}", label.replace('&', "&&")),
        None => label.replace('&', "&&"),
    };
    wide(&text)
}

fn add(menu: HMENU, label: String, id: &str) {
    let text = item_text(&label, id);
    unsafe {
        let _ = AppendMenuW(menu, MF_STRING, number(id), PCWSTR(text.as_ptr()));
    }
}

fn line(menu: HMENU) {
    unsafe {
        let _ = AppendMenuW(menu, MF_SEPARATOR, 0, PCWSTR::null());
    }
}

fn top(bar: HMENU, title: String, build: impl FnOnce(HMENU)) -> HMENU {
    unsafe {
        let menu = CreatePopupMenu().unwrap_or_default();
        build(menu);
        let _ = AppendMenuW(bar, MF_POPUP, menu.0 as usize, PCWSTR(wide(&title).as_ptr()));
        menu
    }
}

/// The menu bar: every command the shell has, where a Windows program keeps
/// it (Settings and Exit under File, About under Help).
pub fn bar() -> HMENU {
    IDS.with(|ids| ids.borrow_mut().clear());
    let bar = unsafe { CreateMenu() }.unwrap_or_default();
    top(bar, t!("mb-file"), |f| {
        add(f, t!("mb-new-machine"), m::NEW_MACHINE);
        add(f, t!("mb-new-folder"), m::NEW_FOLDER);
        line(f);
        add(f, t!("mb-duplicate"), m::DUPLICATE);
        add(f, t!("mb-rename"), m::RENAME);
        add(f, t!("mb-delete"), m::DELETE);
        line(f);
        add(f, t!("mb-show-in-explorer"), m::SHOW_IN_FINDER);
        add(f, t!("mb-open-config"), m::OPEN_CONFIG);
        line(f);
        add(f, t!("mb-app-settings"), m::APP_SETTINGS);
        line(f);
        add(f, t!("mb-close"), m::CLOSE);
        add(f, t!("mb-exit"), m::QUIT);
    });
    top(bar, t!("mb-view"), |v| {
        add(v, t!("tb-show-library"), tb::SHOW_LIBRARY);
        line(v);
        add(v, t!("prefs-display-actual"), m::VIEW_ACTUAL);
        add(v, t!("mb-view-fit"), m::VIEW_FIT);
        add(v, t!("mb-view-stretch"), m::VIEW_STRETCH);
        add(v, t!("mb-view-fit-window"), m::VIEW_FIT_WINDOW);
        line(v);
        add(v, t!("tb-full-screen"), tb::FULL_SCREEN);
        add(v, t!("tb-detach"), tb::DETACH_DISPLAY);
        line(v);
        add(v, t!("tb-serial-console"), tb::SERIAL_CONSOLE);
    });
    top(bar, t!("mb-machine"), |mm| {
        add(mm, t!("tb-power-on"), tb::POWER_ON);
        add(mm, t!("tb-shut-down"), tb::SHUT_DOWN_GUEST);
        add(mm, t!("tb-power-off"), tb::POWER_OFF);
        add(mm, t!("tb-restart"), tb::RESTART);
        add(mm, t!("tb-reset"), tb::RESET);
        line(mm);
        add(mm, t!("tb-save-state"), tb::SAVE_STATE);
        add(mm, t!("tb-saved-states"), tb::SAVED_STATES);
        add(mm, t!("tb-screenshot"), tb::SCREENSHOT);
        line(mm);
        add(mm, t!("mb-capture"), m::CAPTURE);
        unsafe {
            let send = CreatePopupMenu().unwrap_or_default();
            add(send, "F11".into(), m::SEND_F11);
            add(send, "Ctrl+Alt+Del".into(), m::SEND_CAD);
            add(send, "Esc".into(), m::SEND_ESC);
            let _ = AppendMenuW(mm, MF_POPUP, send.0 as usize, PCWSTR(wide(&t!("mb-send-key")).as_ptr()));
        }
        line(mm);
        add(mm, t!("tb-settings"), tb::MACHINE_SETTINGS);
    });
    let devices = top(bar, t!("mb-devices"), |_| {});
    DEVICES.with(|d| *d.borrow_mut() = Some(devices));
    top(bar, t!("mb-tools"), |tl| {
        add(tl, t!("mb-benchmark"), m::BENCHMARK);
        add(tl, t!("mb-camera-test"), m::CAMERA_TEST);
        add(tl, t!("mb-diagnostics"), m::DIAGNOSTICS);
        line(tl);
        add(tl, t!("mb-reset-nvram"), m::RESET_NVRAM);
        add(tl, t!("mb-set-mac"), m::SET_MAC);
    });
    top(bar, t!("mb-help"), |h| {
        add(h, t!("mb-guide"), m::GUIDE);
        line(h);
        for p in HelpPage::all() {
            if p != HelpPage::About {
                add(h, p.menu_title(), p.id());
            }
        }
        line(h);
        add(h, t!("mb-report-issue"), m::REPORT_ISSUE);
        line(h);
        let name = t!("app-name");
        add(h, t!("mb-about", name = name.as_str()), m::ABOUT);
    });
    bar
}

/// A menu is about to open: grey out and tick its items as the controller
/// says, name the start of a suspended machine for what it does (`start`),
/// and fill the Devices menu with the machine's disks as they are now.
pub fn opening(menu: HMENU, start: impl Fn() -> String, enabled: impl Fn(&str) -> bool, checked: impl Fn(&str) -> bool, devices: impl FnOnce() -> Vec<Item>) {
    unsafe {
        if DEVICES.with(|d| *d.borrow() == Some(menu)) {
            while GetMenuItemCount(Some(menu)) > 0 {
                let _ = DeleteMenu(menu, 0, MF_BYPOSITION);
            }
            let mut ids = Vec::new();
            fill_devices(menu, &devices(), &mut ids);
            DEVICE_IDS.with(|d| *d.borrow_mut() = ids);
            return;
        }
        for i in 0..GetMenuItemCount(Some(menu)).max(0) {
            let n = GetMenuItemID(menu, i);
            if n == u32::MAX {
                continue;
            }
            let Some(id) = command_of(n as usize) else { continue };
            if id == tb::POWER_ON {
                let text = item_text(&start(), &id);
                let _ = ModifyMenuW(menu, i as u32, MF_BYPOSITION | MF_STRING, n as usize, PCWSTR(text.as_ptr()));
            }
            let _ = EnableMenuItem(menu, i as u32, MF_BYPOSITION | if enabled(&id) { MF_ENABLED } else { MF_GRAYED });
            CheckMenuItem(menu, i as u32, (MF_BYPOSITION | if checked(&id) { MF_CHECKED } else { MF_UNCHECKED }).0);
        }
    }
}

fn fill_devices(menu: HMENU, items: &[Item], ids: &mut Vec<String>) {
    for it in items {
        unsafe {
            if it.separator {
                let _ = AppendMenuW(menu, MF_SEPARATOR, 0, PCWSTR::null());
                continue;
            }
            let label = wide(&it.label.replace('&', "&&"));
            let flags = if it.enabled { MF_STRING } else { MF_STRING | MF_GRAYED };
            if !it.sub.is_empty() {
                if let Ok(sub) = CreatePopupMenu() {
                    fill_devices(sub, &it.sub, ids);
                    let _ = AppendMenuW(menu, flags | MF_POPUP, sub.0 as usize, PCWSTR(label.as_ptr()));
                }
                continue;
            }
            ids.push(it.id.clone());
            let _ = AppendMenuW(menu, flags, DEVICE_BASE + ids.len() - 1, PCWSTR(label.as_ptr()));
        }
    }
}

// --- the bar in the dark ------------------------------------------------------
//
// Windows draws pop-up menus dark once asked (`allow_dark_menus`) but keeps
// drawing the bar itself light. It does, though, offer the bar's drawing to
// the window first, in three messages that are not in the headers; answering
// them is how Explorer-style programs get a dark bar without giving up the
// real menu.

const WM_UAHDRAWMENU: u32 = 0x0091;
const WM_UAHDRAWMENUITEM: u32 = 0x0092;

#[repr(C)]
struct UahMenu {
    hmenu: HMENU,
    hdc: HDC,
    flags: u32,
}

#[repr(C)]
struct UahDrawMenuItem {
    dis: DRAWITEMSTRUCT,
    um: UahMenu,
    position: i32,
}

/// The bar's part of the window procedure. `Some` when the message was the
/// bar's and has been dealt with.
pub fn bar_message(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> Option<LRESULT> {
    let th = crate::ui::theme();
    if !th.dark {
        return None;
    }
    let ground = th.window;
    unsafe {
        match msg {
            WM_UAHDRAWMENU => {
                let um = &*(lp.0 as *const UahMenu);
                let mut info = MENUBARINFO { cbSize: std::mem::size_of::<MENUBARINFO>() as u32, ..Default::default() };
                if GetMenuBarInfo(hwnd, OBJID_MENU, 0, &mut info).is_ok() {
                    let mut win = RECT::default();
                    let _ = GetWindowRect(hwnd, &mut win);
                    let mut rc = info.rcBar;
                    let _ = OffsetRect(&mut rc, -win.left, -win.top);
                    let brush = CreateSolidBrush(COLORREF(ground.colorref()));
                    FillRect(um.hdc, &rc, brush);
                    let _ = DeleteObject(brush.into());
                }
                Some(LRESULT(0))
            }
            WM_UAHDRAWMENUITEM => {
                let it = &mut *(lp.0 as *mut UahDrawMenuItem);
                let mut text = [0u16; 128];
                let mut mii = MENUITEMINFOW {
                    cbSize: std::mem::size_of::<MENUITEMINFOW>() as u32,
                    fMask: MIIM_STRING,
                    dwTypeData: windows::core::PWSTR(text.as_mut_ptr()),
                    cch: text.len() as u32 - 1,
                    ..Default::default()
                };
                let _ = GetMenuItemInfoW(it.um.hmenu, it.position as u32, true, &mut mii);
                let state = it.dis.itemState;
                let hot = (state.0 & (ODS_HOTLIGHT.0 | ODS_SELECTED.0)) != 0;
                let off = (state.0 & (ODS_DISABLED.0 | ODS_GRAYED.0)) != 0;
                let back = if hot { th.subtle_hover.a(0.12).over(ground) } else { ground };
                let brush = CreateSolidBrush(COLORREF(back.colorref()));
                FillRect(it.um.hdc, &it.dis.rcItem, brush);
                let _ = DeleteObject(brush.into());
                SetBkMode(it.um.hdc, TRANSPARENT);
                SetTextColor(it.um.hdc, COLORREF(if off { th.text_disabled.over(ground) } else { th.text.over(ground) }.colorref()));
                let mut flags = DT_CENTER | DT_SINGLELINE | DT_VCENTER;
                if (state.0 & ODS_NOACCEL.0) != 0 {
                    flags |= DT_HIDEPREFIX;
                }
                let len = mii.cch as usize;
                DrawTextW(it.um.hdc, &mut text[..len], &mut it.dis.rcItem, flags);
                Some(LRESULT(0))
            }
            WM_NCPAINT | WM_NCACTIVATE => {
                // The bar's own bottom edge is a light line; paint over it
                // once the system has drawn the frame.
                let r = DefWindowProcW(hwnd, msg, wp, lp);
                let mut info = MENUBARINFO { cbSize: std::mem::size_of::<MENUBARINFO>() as u32, ..Default::default() };
                if GetMenuBarInfo(hwnd, OBJID_MENU, 0, &mut info).is_ok() {
                    let mut client = RECT::default();
                    let _ = GetClientRect(hwnd, &mut client);
                    let mut pts = [POINT { x: client.left, y: client.top }, POINT { x: client.right, y: client.bottom }];
                    MapWindowPoints(Some(hwnd), None, &mut pts);
                    let mut win = RECT::default();
                    let _ = GetWindowRect(hwnd, &mut win);
                    let edge = RECT { left: pts[0].x - win.left, top: pts[0].y - win.top - 1, right: pts[1].x - win.left, bottom: pts[0].y - win.top };
                    let hdc = GetWindowDC(Some(hwnd));
                    let brush = CreateSolidBrush(COLORREF(ground.colorref()));
                    FillRect(hdc, &edge, brush);
                    let _ = DeleteObject(brush.into());
                    ReleaseDC(Some(hwnd), hdc);
                }
                Some(r)
            }
            _ => None,
        }
    }
}
