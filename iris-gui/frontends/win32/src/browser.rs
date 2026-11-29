//! The disk browser: a window of its own over `DiskBrowserController`. The
//! partitions down the left; on the right the tools, the path, the files and
//! whatever job is running. The file list is the system's list view, so
//! columns, the keyboard, Ctrl and Shift selection work as they do in File
//! Explorer; files dragged from Explorer onto the window are imported.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::path::PathBuf;
use std::rc::Rc;

use iris_gui_core::controller::disk_browser::{columns, ids, tools, BrowserAction, DiskBrowserController, Row};
use iris_gui_core::controller::icons::Icon;
use windows::Win32::Foundation::POINT;
use windows::Win32::Graphics::Gdi::{CreateDIBSection, DeleteObject, MapWindowPoints, BITMAPINFO, BITMAPINFOHEADER, DIB_RGB_COLORS};
use windows::Win32::UI::Controls::{ImageList_Add, ImageList_Create, ImageList_Destroy, HIMAGELIST, ILC_COLOR32, LVHITTESTINFO, LVIF_IMAGE, LVM_HITTEST, LVM_SETIMAGELIST, LVSIL_SMALL};
use windows::Win32::UI::Shell::DragQueryPoint;
use windows::core::{w, PCWSTR, PWSTR};
use windows::Win32::Foundation::{COLORREF, HWND, LPARAM, LRESULT, WPARAM};
use windows::Win32::UI::Controls::{
    SetWindowTheme, LVCFMT_LEFT, LVCFMT_RIGHT, LVCF_FMT, LVCF_TEXT, LVCF_WIDTH, LVCOLUMNW, LVIF_TEXT, LVIS_SELECTED, LVITEMW, LVM_DELETEALLITEMS,
    LVM_GETNEXTITEM, LVM_INSERTCOLUMNW, LVM_INSERTITEMW, LVM_SETBKCOLOR, LVM_SETEXTENDEDLISTVIEWSTYLE, LVM_SETITEMSTATE, LVM_SETITEMTEXTW,
    LVM_SETTEXTBKCOLOR, LVM_SETTEXTCOLOR, LVNI_SELECTED, LVN_ITEMACTIVATE, LVN_ITEMCHANGED, LVS_EX_DOUBLEBUFFER, LVS_EX_FULLROWSELECT, LVS_REPORT,
    LVS_SHOWSELALWAYS, NMHDR, NMITEMACTIVATE, WC_LISTVIEWW,
};
use windows::Win32::UI::Shell::{DragAcceptFiles, DragFinish, DragQueryFileW, HDROP};
use windows::Win32::UI::WindowsAndMessaging::*;

use crate::gfx::{wide, Art, Font};
use crate::ui::{self, Fill, Handler, Node, Surface, Tone, Val};
use crate::win::px;

pub struct BrowserWindow {
    pub hwnd: HWND,
    nav: Surface,
    head: Surface,
    foot: Surface,
    editor: Surface,
    list: HWND,
    /// The rows the list shows now.
    shown: Rc<RefCell<Vec<Row>>>,
    /// The list's icons, made from the shared art in the text colour, and
    /// which meaning is at which index.
    icons: RefCell<(HIMAGELIST, HashMap<Icon, i32>)>,
    /// While the window writes the list's selection itself.
    syncing: Rc<Cell<bool>>,
    /// The editor is up, in the list's place.
    editing: Rc<Cell<bool>>,
    dark: Cell<Option<bool>>,
}

impl BrowserWindow {
    pub fn new() -> Rc<Self> {
        struct Parts {
            nav: Surface,
            head: Surface,
            foot: Surface,
            editor: Surface,
            list: HWND,
        }
        let parts: Rc<RefCell<Option<Parts>>> = Rc::default();
        let editing = Rc::new(Cell::new(false));
        let hwnd = {
            let (parts, editing) = (parts.clone(), editing.clone());
            crate::win::panel(
                Some(crate::app::main_window()),
                &t!("tb-browse-files"),
                1020,
                660,
                true,
                move |hwnd, w, h| {
                    let parts = parts.borrow();
                    let Some(p) = parts.as_ref() else { return };
                    let side = px(hwnd, 230.0).min(w / 2);
                    let top = p.head.wanted_height().clamp(px(hwnd, 48.0), h / 2);
                    let bottom = px(hwnd, 40.0);
                    p.nav.place(0, 0, side, h);
                    p.head.place(side, 0, w - side, top);
                    p.foot.place(side, h - bottom, w - side, bottom);
                    let (x, y, cw, ch) = (side, top, w - side, (h - top - bottom).max(0));
                    p.editor.place(x, y, cw, ch);
                    p.editor.show(editing.get());
                    unsafe {
                        let _ = SetWindowPos(p.list, None, x, y, cw, ch, SWP_NOZORDER | SWP_NOACTIVATE);
                        let _ = ShowWindow(p.list, if editing.get() { SW_HIDE } else { SW_SHOWNA });
                    }
                },
                crate::app::close_browser,
            )
        };
        crate::win::set_min(hwnd, 720, 400);
        crate::win::remember(hwnd, "browser");
        let handler: Handler = Rc::new(|id: &str, v: Val| match v {
            Val::Click => crate::app::browser_control(id, false),
            Val::Bool(b) => crate::app::browser_control(id, b),
            _ => {}
        });
        let nav = Surface::new(hwnd, Fill::Window, handler.clone());
        let head = Surface::new(hwnd, Fill::Layer, handler.clone()).fixed();
        let foot = Surface::new(hwnd, Fill::Layer, handler.clone()).fixed();
        let editor = Surface::new(hwnd, Fill::Layer, handler);
        let list = unsafe {
            CreateWindowExW(
                WINDOW_EX_STYLE(0),
                WC_LISTVIEWW,
                w!(""),
                WS_CHILD | WS_VISIBLE | WS_TABSTOP | WINDOW_STYLE(LVS_REPORT | LVS_SHOWSELALWAYS),
                0,
                0,
                10,
                10,
                Some(hwnd),
                None,
                None,
                None,
            )
        }
        .unwrap_or_default();
        unsafe {
            SendMessageW(list, LVM_SETEXTENDEDLISTVIEWSTYLE, Some(WPARAM(0)), Some(LPARAM((LVS_EX_FULLROWSELECT | LVS_EX_DOUBLEBUFFER) as isize)));
            for (i, (key, title)) in columns().into_iter().enumerate() {
                let mut text = wide(&title);
                let width = match key {
                    "name" => 300.0,
                    "date" => 160.0,
                    "mode" => 110.0,
                    _ => 90.0,
                };
                let col = LVCOLUMNW {
                    mask: LVCF_TEXT | LVCF_WIDTH | LVCF_FMT,
                    fmt: if key == "size" { LVCFMT_RIGHT } else { LVCFMT_LEFT },
                    cx: px(hwnd, width),
                    pszText: PWSTR(text.as_mut_ptr()),
                    ..Default::default()
                };
                SendMessageW(list, LVM_INSERTCOLUMNW, Some(WPARAM(i)), Some(LPARAM(&col as *const _ as isize)));
            }
            DragAcceptFiles(hwnd, true);
        }
        let syncing = Rc::new(Cell::new(false));
        let shown: Rc<RefCell<Vec<Row>>> = Rc::default();
        {
            let syncing = syncing.clone();
            let shown = shown.clone();
            crate::win::set_hook(hwnd, move |msg, wp, lp| unsafe {
                match msg {
                    WM_NOTIFY => {
                        let hdr = &*(lp.0 as *const NMHDR);
                        if hdr.hwndFrom != list {
                            return None;
                        }
                        if hdr.code == LVN_ITEMCHANGED && !syncing.get() {
                            // Many of these arrive for one click: report the
                            // selection once they have all come.
                            crate::app::later(move || {
                                crate::app::browser(BrowserAction::Select(selected(list)));
                            });
                        } else if hdr.code == LVN_ITEMACTIVATE {
                            let it = &*(lp.0 as *const NMITEMACTIVATE);
                            if it.iItem >= 0 {
                                let row = it.iItem as usize;
                                crate::app::later(move || crate::app::browser(BrowserAction::Activate(row)));
                            }
                        }
                        Some(LRESULT(0))
                    }
                    WM_DROPFILES => {
                        let drop = HDROP(wp.0 as *mut _);
                        let n = DragQueryFileW(drop, u32::MAX, None);
                        let mut paths = Vec::new();
                        for i in 0..n {
                            let mut buf = vec![0u16; DragQueryFileW(drop, i, None) as usize + 1];
                            let len = DragQueryFileW(drop, i, Some(&mut buf)) as usize;
                            paths.push(PathBuf::from(String::from_utf16_lossy(&buf[..len])));
                        }
                        // Dropped on a folder's row: into that folder. Anywhere
                        // else: into the folder that is open.
                        let mut at = POINT::default();
                        let _ = DragQueryPoint(drop, &mut at);
                        DragFinish(drop);
                        let mut pts = [at];
                        MapWindowPoints(Some(hwnd), Some(list), &mut pts);
                        let mut hit = LVHITTESTINFO { pt: pts[0], ..Default::default() };
                        let row = SendMessageW(list, LVM_HITTEST, Some(WPARAM(0)), Some(LPARAM(&mut hit as *mut _ as isize))).0;
                        let into = (row >= 0).then_some(row as usize).filter(|r| shown.borrow().get(*r).is_some_and(|r| r.is_dir));
                        if !paths.is_empty() {
                            crate::app::later(move || crate::app::browser(BrowserAction::Drop { paths, into }));
                        }
                        Some(LRESULT(0))
                    }
                    _ => None,
                }
            });
        }
        *parts.borrow_mut() = Some(Parts { nav, head, foot, editor, list });
        crate::win::relayout(hwnd);
        Rc::new(Self { hwnd, nav, head, foot, editor, list, shown, icons: RefCell::new((HIMAGELIST::default(), HashMap::new())), syncing, editing, dark: Cell::new(None) })
    }

    /// Replace the editor's text, as typing would (the test script).
    pub fn set_editor_text(&self, text: &str) {
        self.editor.set_edit_text(ids::EDITOR_TEXT, text);
    }

    /// The text in the editor now, when it is open.
    pub fn editor_text(&self) -> Option<String> {
        self.editing.get().then(|| self.editor.edit_text(ids::EDITOR_TEXT)).flatten()
    }

    fn colors(&self) {
        let th = ui::theme();
        if self.dark.replace(Some(th.dark)) == Some(th.dark) {
            return;
        }
        unsafe {
            let _ = SetWindowTheme(self.list, if th.dark { w!("DarkMode_Explorer") } else { w!("Explorer") }, PCWSTR::null());
            // The column header has a theme of its own; ItemsView is the one
            // File Explorer's own header uses in the dark.
            let header = HWND(SendMessageW(self.list, windows::Win32::UI::Controls::LVM_GETHEADER, Some(WPARAM(0)), Some(LPARAM(0))).0 as *mut _);
            if !header.is_invalid() {
                let _ = SetWindowTheme(header, if th.dark { w!("DarkMode_ItemsView") } else { w!("ItemsView") }, PCWSTR::null());
            }
            let back = COLORREF(th.layer.colorref());
            SendMessageW(self.list, LVM_SETBKCOLOR, Some(WPARAM(0)), Some(LPARAM(back.0 as isize)));
            SendMessageW(self.list, LVM_SETTEXTBKCOLOR, Some(WPARAM(0)), Some(LPARAM(back.0 as isize)));
            SendMessageW(self.list, LVM_SETTEXTCOLOR, Some(WPARAM(0)), Some(LPARAM(th.text.over(th.layer).colorref() as isize)));
        }
        // The icons are drawn in the text colour: make them again, and the
        // rows with them.
        let old = std::mem::replace(&mut *self.icons.borrow_mut(), (HIMAGELIST::default(), HashMap::new()));
        if !old.0.is_invalid() {
            unsafe {
                let _ = ImageList_Destroy(Some(old.0));
            }
        }
        self.shown.borrow_mut().clear();
    }

    /// The list's index for `icon`, drawing it the first time.
    fn icon_index(&self, icon: Icon) -> i32 {
        let mut icons = self.icons.borrow_mut();
        let size = crate::win::px(self.list, 16.0);
        if icons.0.is_invalid() {
            icons.0 = unsafe { ImageList_Create(size, size, ILC_COLOR32, 8, 8) };
            unsafe {
                SendMessageW(self.list, LVM_SETIMAGELIST, Some(WPARAM(LVSIL_SMALL as usize)), Some(LPARAM(icons.0 .0 as isize)));
            }
        }
        if let Some(i) = icons.1.get(&icon) {
            return *i;
        }
        let th = ui::theme();
        let ink = th.text.over(th.layer);
        let mask = crate::gfx::with(|g| g.mask(Art::Ui(icon), size as u32));
        let index = unsafe { add_icon(icons.0, size, &mask, ink) };
        icons.1.insert(icon, index);
        index
    }

    pub fn refresh(&self, b: &DiskBrowserController) {
        self.colors();
        crate::win::set_title(self.hwnd, &format!("{} - {}", b.title(), b.target().machine));

        // The partitions.
        let selected_part = b.selected_partition();
        let mut parts: Vec<Node> = b
            .partitions()
            .iter()
            .map(|p| {
                ui::list_row(format!("{}{}", ids::PART, p.index), selected_part == Some(p.index), vec![ui::col(vec![ui::label(p.name.clone()), ui::dim(p.detail.clone())])])
                    .pad4(12.0, 7.0, 8.0, 7.0)
                    .off((!p.browsable).then_some(""))
            })
            .collect();
        if let Some(e) = b.error() {
            parts.push(ui::para(Font::Caption, Tone::Error, e.to_string()).pad4(12.0, 8.0, 8.0, 8.0));
        }
        self.nav.set(ui::col(parts).pad(6.0).gap(2.0));

        // The tools, the path and the notice.
        let mut bar = Vec::new();
        for tool in tools() {
            match tool {
                Some(t) => {
                    let on = b.enabled(&t.action);
                    let tip = on.reason().map(str::to_string).unwrap_or_else(|| t.label.clone());
                    bar.push(Node { tip, ..ui::icon_button(t.id, Art::Ui(t.icon), String::new()).off(on.reason()) }.w(36.0).h(32.0));
                }
                None => bar.push(ui::space(8.0, 0.0)),
            }
        }
        let mut path = Vec::new();
        for (depth, name) in b.path().iter().enumerate() {
            if depth > 0 {
                path.push(ui::text(Font::Body, Tone::Dim, "›"));
            }
            path.push(ui::button(format!("{}{depth}", ids::PATH), name.clone()).look(ui::Look::Subtle).h(26.0));
        }
        path.push(ui::spring());
        path.push(ui::check(ids::UNIX_LINE_ENDINGS, b.unix_line_endings(), t!("browser-unix-line-endings")));
        let mut head = vec![ui::row(bar).gap(2.0), ui::row(path).gap(2.0)];
        if let Some(why) = b.read_only_reason() {
            let mut notice = vec![ui::art(Art::Ui(iris_gui_core::controller::icons::Icon::Info), 16.0, Tone::Accent), ui::para(Font::Caption, Tone::Dim, why).grow()];
            for (id, label, action) in [
                (ids::EDIT_ANYWAY, t!("browser-edit-anyway"), BrowserAction::EditAnyway),
                (ids::REPLAY_LOG, t!("browser-replay-log"), BrowserAction::ReplayLog),
            ] {
                if b.enabled(&action).is_yes() {
                    notice.push(ui::button(id, label).h(26.0));
                }
            }
            head.push(ui::row(notice).gap(8.0));
        }
        self.head.set(ui::col(head).gap(6.0).pad4(10.0, 8.0, 10.0, 8.0));

        // The files.
        let rows = b.rows();
        if *self.shown.borrow() != rows {
            self.syncing.set(true);
            unsafe {
                SendMessageW(self.list, WM_SETREDRAW, Some(WPARAM(0)), Some(LPARAM(0)));
                SendMessageW(self.list, LVM_DELETEALLITEMS, Some(WPARAM(0)), Some(LPARAM(0)));
                for (i, r) in rows.iter().enumerate() {
                    let mut text = wide(&r.name);
                    let image = self.icon_index(r.icon);
                    let item = LVITEMW { mask: LVIF_TEXT | LVIF_IMAGE, iItem: i as i32, iImage: image, pszText: PWSTR(text.as_mut_ptr()), ..Default::default() };
                    SendMessageW(self.list, LVM_INSERTITEMW, Some(WPARAM(0)), Some(LPARAM(&item as *const _ as isize)));
                    for (c, value) in [&r.size, &r.mode, &r.owner, &r.group, &r.date].into_iter().enumerate() {
                        let mut text = wide(value);
                        let sub = LVITEMW { iSubItem: c as i32 + 1, pszText: PWSTR(text.as_mut_ptr()), ..Default::default() };
                        SendMessageW(self.list, LVM_SETITEMTEXTW, Some(WPARAM(i)), Some(LPARAM(&sub as *const _ as isize)));
                    }
                }
                SendMessageW(self.list, WM_SETREDRAW, Some(WPARAM(1)), Some(LPARAM(0)));
            }
            self.syncing.set(false);
            *self.shown.borrow_mut() = rows;
        }
        // The controller's selection, written only when it differs, so a
        // tick cannot undo a click.
        let want = b.selection().to_vec();
        if selected(self.list) != want {
            self.syncing.set(true);
            unsafe {
                let state = |on: bool| LVITEMW { stateMask: LVIS_SELECTED, state: if on { LVIS_SELECTED } else { Default::default() }, ..Default::default() };
                let off = state(false);
                SendMessageW(self.list, LVM_SETITEMSTATE, Some(WPARAM(usize::MAX)), Some(LPARAM(&off as *const _ as isize)));
                let on = state(true);
                for i in &want {
                    SendMessageW(self.list, LVM_SETITEMSTATE, Some(WPARAM(*i)), Some(LPARAM(&on as *const _ as isize)));
                }
            }
            self.syncing.set(false);
        }

        // The job, or how much is here.
        let foot = match b.job() {
            Some(job) => ui::row(vec![
                ui::dim(format!("{} {}", job.label, job.phase)),
                ui::progress(job.progress.fraction()).grow(),
                ui::button(ids::CANCEL, t!("common-cancel")).h(26.0).off((!job.can_cancel).then_some("")),
            ]),
            None if self.shown.borrow().is_empty() => ui::row(vec![ui::dim(t!("browser-empty"))]),
            None => ui::row(vec![ui::dim(t!("browser-items", count = self.shown.borrow().len()))]),
        };
        self.foot.set(foot.gap(10.0).pad4(12.0, 0.0, 12.0, 0.0).h(40.0));

        // The editor takes the list's place while a file is open.
        let was = self.editing.get();
        match b.editor() {
            Some(e) => {
                let endings = if e.read_only { t!("browser-editor-read-only") } else { e.line_endings.to_string() };
                let mark = if e.dirty { " •" } else { "" };
                self.editor.set(
                    ui::col(vec![
                        ui::row(vec![
                            ui::text(Font::Strong, Tone::Text, format!("{}{mark}", e.name)),
                            ui::dim(endings),
                            ui::spring(),
                            ui::accent_button(ids::EDITOR_SAVE, t!("browser-editor-save")).off(e.read_only.then_some("")),
                            ui::button(ids::EDITOR_CLOSE, t!("browser-editor-close")),
                        ])
                        .gap(10.0),
                        Node { off: None, ..ui::text_box(ids::EDITOR_TEXT, e.text.clone(), e.read_only).grow() },
                    ])
                    .gap(8.0)
                    .pad(10.0),
                );
                self.editing.set(true);
            }
            None => self.editing.set(false),
        }
        if was != self.editing.get() {
            if !self.editing.get() {
                self.editor.set(ui::col(vec![]));
            }
        }
        // The header's height follows its content (the notice comes and goes).
        crate::win::relayout(self.hwnd);
    }
}

/// Add one icon to the list's images: the art's coverage in `ink`, as the
/// premultiplied 32-bit bitmap an image list takes. The index it went in at.
unsafe fn add_icon(list: HIMAGELIST, size: i32, mask: &[u8], ink: crate::gfx::Rgba) -> i32 {
    let info = BITMAPINFO {
        bmiHeader: BITMAPINFOHEADER {
            biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
            biWidth: size,
            biHeight: -size,
            biPlanes: 1,
            biBitCount: 32,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut bits: *mut std::ffi::c_void = std::ptr::null_mut();
    let Ok(bmp) = CreateDIBSection(None, &info, DIB_RGB_COLORS, &mut bits, None, 0) else { return -1 };
    if !bits.is_null() {
        let px = std::slice::from_raw_parts_mut(bits as *mut u8, (size * size * 4) as usize);
        let c = |v: f32| (v.clamp(0.0, 1.0) * 255.0) as u32;
        for (p, a) in px.chunks_exact_mut(4).zip(mask) {
            let a = *a as u32;
            p[0] = (c(ink.2) * a / 255) as u8;
            p[1] = (c(ink.1) * a / 255) as u8;
            p[2] = (c(ink.0) * a / 255) as u8;
            p[3] = a as u8;
        }
    }
    let index = ImageList_Add(list, bmp, None);
    let _ = DeleteObject(bmp.into());
    index
}

/// The rows the list has selected, in order.
fn selected(list: HWND) -> Vec<usize> {
    let mut rows = Vec::new();
    let mut at = -1isize;
    loop {
        let next = unsafe { SendMessageW(list, LVM_GETNEXTITEM, Some(WPARAM(at as usize)), Some(LPARAM(LVNI_SELECTED as isize))) }.0;
        if next < 0 {
            return rows;
        }
        rows.push(next as usize);
        at = next;
    }
}
