//! Carrying out the controllers' [`Effect`]s with what Windows has for each:
//! task dialogs for alerts and questions, the common item dialog for files
//! and folders, the shell for links and paths, the clipboard.
//!
//! These dialogs are modal and answer before they return, so [`run`] hands
//! back the answers with everything else the shell must do afterwards. They
//! pump messages while they are up, so nothing of the shell's may be borrowed
//! around a call to it: a wake that arrives meanwhile ticks the controllers
//! as usual.

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::rc::Rc;

use iris_gui_core::controller::{Answer, ChoiceSpec, ConfirmSpec, Effect, PickSpec, Severity, TextSpec};
use windows::core::{w, PCWSTR};
use windows::Win32::Foundation::{HANDLE, HWND};
use windows::Win32::System::Com::{CoCreateInstance, CoTaskMemFree, CLSCTX_INPROC_SERVER};
use windows::Win32::System::DataExchange::{CloseClipboard, EmptyClipboard, OpenClipboard, SetClipboardData};
use windows::Win32::System::Memory::{GlobalAlloc, GlobalLock, GlobalUnlock, GMEM_MOVEABLE};
use windows::Win32::UI::Controls::{
    TaskDialogIndirect, TASKDIALOGCONFIG, TASKDIALOGCONFIG_0, TASKDIALOG_BUTTON, TDF_ALLOW_DIALOG_CANCELLATION, TDF_POSITION_RELATIVE_TO_WINDOW,
    TDF_SIZE_TO_CONTENT, TD_ERROR_ICON, TD_INFORMATION_ICON, TD_WARNING_ICON,
};
use windows::Win32::UI::Shell::Common::COMDLG_FILTERSPEC;
use windows::Win32::UI::Shell::{
    FileOpenDialog, FileSaveDialog, IFileDialog, IFileOpenDialog, IFileSaveDialog, IShellItem, SHCreateItemFromParsingName, ShellExecuteW,
    FOS_ALLOWMULTISELECT, FOS_FORCEFILESYSTEM, FOS_PICKFOLDERS, SIGDN_FILESYSPATH,
};
use windows::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;

use crate::gfx::{wide, Font};
use crate::ui::{self, Fill, Surface, Tone, Val};

/// What the shell itself must do once the effects have run.
#[derive(Default)]
pub struct Outcome {
    pub answers: Vec<Answer>,
    pub toasts: Vec<String>,
    /// Every guard passed: leave the application.
    pub quit: bool,
    /// Show the machine settings at this page (`ids::settings`).
    pub open_settings: Option<&'static str>,
}

thread_local! {
    /// The question on screen, for the script's `answer:` step: presses the
    /// named response (`ok`, `yes`, `cancel`, `no`, or a choice's index).
    static ANSWER: RefCell<Option<Box<dyn Fn(&str)>>> = const { RefCell::new(None) };
    /// The text prompt on screen, for the script's `type:` step.
    static TYPE: RefCell<Option<Box<dyn Fn(&str)>>> = const { RefCell::new(None) };
}

/// Press a response on the question on screen. `false` when none is open.
pub fn script_answer(response: &str) -> bool {
    ANSWER.with(|a| match a.borrow().as_ref() {
        Some(f) => {
            f(response);
            true
        }
        None => false,
    })
}

/// Type into the text prompt on screen. `false` when none is open.
pub fn script_type(text: &str) -> bool {
    TYPE.with(|t| match t.borrow().as_ref() {
        Some(f) => {
            f(text);
            true
        }
        None => false,
    })
}

/// The button a scripted response stands for: OK and Yes are the first
/// button (100), Cancel and No dismiss (2), a number is that choice.
fn response_button(r: &str) -> i32 {
    match r {
        "ok" | "yes" => 100,
        "cancel" | "no" => 2,
        n => n.parse::<i32>().map(|i| 100 + i).unwrap_or(2),
    }
}

/// A task dialog came up: let the script press its buttons.
unsafe extern "system" fn task_callback(hwnd: HWND, msg: windows::Win32::UI::Controls::TASKDIALOG_NOTIFICATIONS, _: windows::Win32::Foundation::WPARAM, _: windows::Win32::Foundation::LPARAM, _: isize) -> windows::core::HRESULT {
    if msg == windows::Win32::UI::Controls::TDN_CREATED {
        ANSWER.with(|a| {
            *a.borrow_mut() = Some(Box::new(move |r: &str| {
                // TDM_CLICK_BUTTON
                let _ = windows::Win32::UI::WindowsAndMessaging::PostMessageW(Some(hwnd), 0x0400 + 102, windows::Win32::Foundation::WPARAM(response_button(r) as usize), windows::Win32::Foundation::LPARAM(0));
            }))
        });
    }
    windows::core::HRESULT(0)
}

thread_local! {
    /// Answers for the next prompts, from `IRIS_WIN32_ANSWERS` (a test hook
    /// beside `IRIS_WIN32_SCRIPT`): `yes`, `no`, `cancel`, `text:VALUE`,
    /// `choose:N`, `pick:PATH`, separated by `;`. Prompts past the list show
    /// their real dialogs.
    static ANSWERS: RefCell<Option<VecDeque<String>>> = const { RefCell::new(None) };
}

fn scripted() -> Option<String> {
    ANSWERS.with(|a| {
        let mut a = a.borrow_mut();
        let q = a.get_or_insert_with(|| {
            std::env::var("IRIS_WIN32_ANSWERS").map(|s| s.split(';').map(str::to_string).filter(|x| !x.is_empty()).collect()).unwrap_or_default()
        });
        let next = q.pop_front();
        if let Some(n) = &next {
            eprintln!("iris-win32 answer: {n}");
        }
        next
    })
}

fn scripted_answer(e: &Effect) -> Option<Answer> {
    if !matches!(e, Effect::Confirm(_) | Effect::AskText(_) | Effect::Choose(_) | Effect::PickFile(_) | Effect::PickFolder(_)) {
        return None;
    }
    let a = scripted()?;
    Some(match e {
        Effect::Confirm(s) => Answer::Confirmed { purpose: s.purpose, yes: a == "yes" },
        Effect::AskText(s) => Answer::Text { purpose: s.purpose, text: a.strip_prefix("text:").map(str::to_string) },
        Effect::Choose(s) => Answer::Chose { purpose: s.purpose, index: a.strip_prefix("choose:").and_then(|n| n.parse().ok()).unwrap_or(s.dismiss) },
        Effect::PickFile(s) | Effect::PickFolder(s) => {
            Answer::Picked { purpose: s.purpose, paths: a.strip_prefix("pick:").map(|p| p.split(',').map(PathBuf::from).collect()).unwrap_or_default() }
        }
        _ => return None,
    })
}

pub fn run(owner: HWND, fx: Vec<Effect>) -> Outcome {
    let mut out = Outcome::default();
    for e in fx {
        if let Some(a) = scripted_answer(&e) {
            out.answers.push(a);
            continue;
        }
        match e {
            Effect::PickFile(spec) => out.answers.push(pick(owner, &spec, false)),
            Effect::PickFolder(spec) => out.answers.push(pick(owner, &spec, true)),
            Effect::Confirm(spec) => out.answers.push(confirm(owner, &spec)),
            Effect::Choose(spec) => out.answers.push(choose(owner, &spec)),
            Effect::AskText(spec) => out.answers.push(ask_text(owner, &spec)),
            Effect::Alert { severity, title, message } => {
                task_dialog(owner, &title, &message, Some(severity), &[(100, t!("common-ok"))], 100);
            }
            Effect::Toast(text) => out.toasts.push(text),
            Effect::OpenUrl(url) => shell_open(&url, None),
            Effect::OpenPath(path) => shell_open(&path.to_string_lossy(), None),
            Effect::RevealPath(path) => {
                // Explorer opens the folder with the item selected.
                let arg = format!("/select,\"{}\"", path.to_string_lossy());
                shell_open("explorer.exe", Some(&arg));
            }
            Effect::CopyToClipboard(text) => copy(owner, &text),
            Effect::OpenSettings(page) => out.open_settings = Some(page),
            Effect::Quit => out.quit = true,
        }
    }
    out
}

fn shell_open(what: &str, args: Option<&str>) {
    let (what, args) = (wide(what), args.map(wide));
    unsafe {
        let r = ShellExecuteW(None, w!("open"), PCWSTR(what.as_ptr()), args.as_ref().map_or(PCWSTR::null(), |a| PCWSTR(a.as_ptr())), PCWSTR::null(), SW_SHOWNORMAL);
        if r.0 as isize <= 32 {
            eprintln!("iris-win32: the shell could not open it ({})", r.0 as isize);
        }
    }
}

fn copy(owner: HWND, text: &str) {
    let data = wide(text);
    unsafe {
        if OpenClipboard(Some(owner)).is_err() {
            return;
        }
        let _ = EmptyClipboard();
        if let Ok(mem) = GlobalAlloc(GMEM_MOVEABLE, data.len() * 2) {
            let p = GlobalLock(mem) as *mut u16;
            if !p.is_null() {
                std::ptr::copy_nonoverlapping(data.as_ptr(), p, data.len());
                let _ = GlobalUnlock(mem);
                // CF_UNICODETEXT; the clipboard owns the memory from here.
                let _ = SetClipboardData(13, Some(HANDLE(mem.0)));
            }
        }
        let _ = CloseClipboard();
    }
}

/// A task dialog with these buttons (number, label); the number of the one
/// pressed, or 2 when it was dismissed (Esc, the close button).
fn task_dialog(owner: HWND, title: &str, message: &str, severity: Option<Severity>, buttons: &[(i32, String)], default: i32) -> i32 {
    let (app, title, message) = (wide(&t!("app-name")), wide(title), wide(message));
    let labels: Vec<Vec<u16>> = buttons.iter().map(|(_, l)| wide(l)).collect();
    let specs: Vec<TASKDIALOG_BUTTON> = buttons.iter().zip(&labels).map(|((id, _), l)| TASKDIALOG_BUTTON { nButtonID: *id, pszButtonText: PCWSTR(l.as_ptr()) }).collect();
    let icon = match severity {
        Some(Severity::Info) => TD_INFORMATION_ICON,
        Some(Severity::Warning) => TD_WARNING_ICON,
        Some(Severity::Error) => TD_ERROR_ICON,
        None => PCWSTR::null(),
    };
    let config = TASKDIALOGCONFIG {
        cbSize: std::mem::size_of::<TASKDIALOGCONFIG>() as u32,
        hwndParent: owner,
        dwFlags: TDF_ALLOW_DIALOG_CANCELLATION | TDF_POSITION_RELATIVE_TO_WINDOW | TDF_SIZE_TO_CONTENT,
        pszWindowTitle: PCWSTR(app.as_ptr()),
        Anonymous1: TASKDIALOGCONFIG_0 { pszMainIcon: icon },
        pszMainInstruction: PCWSTR(title.as_ptr()),
        pszContent: PCWSTR(message.as_ptr()),
        cButtons: specs.len() as u32,
        pButtons: specs.as_ptr(),
        nDefaultButton: default,
        pfCallback: Some(task_callback),
        ..Default::default()
    };
    let mut pressed = 0i32;
    let shown = unsafe { TaskDialogIndirect(&config, Some(&mut pressed), None, None) };
    ANSWER.with(|a| *a.borrow_mut() = None);
    if let Err(e) = shown {
        eprintln!("iris-win32: the dialog failed: {e}");
        return 2;
    }
    pressed
}

fn confirm(owner: HWND, spec: &ConfirmSpec) -> Answer {
    // A destructive action is not the default button.
    let default = if spec.destructive { 2 } else { 100 };
    let buttons = [(100, spec.confirm_label.clone()), (2, t!("common-cancel"))];
    let severity = spec.destructive.then_some(Severity::Warning);
    let pressed = task_dialog(owner, &spec.title, &spec.message, severity, &buttons, default);
    Answer::Confirmed { purpose: spec.purpose, yes: pressed == 100 }
}

fn choose(owner: HWND, spec: &ChoiceSpec) -> Answer {
    // Buttons in the spec's order, numbered from 100; Esc gives `dismiss`.
    let buttons: Vec<(i32, String)> = spec.choices.iter().enumerate().map(|(i, l)| (100 + i as i32, l.clone())).collect();
    let default = spec.default.map(|d| 100 + d as i32).unwrap_or(100 + spec.dismiss as i32);
    let severity = (!spec.destructive.is_empty()).then_some(Severity::Warning);
    let pressed = task_dialog(owner, &spec.title, &spec.message, severity, &buttons, default);
    let index = if pressed >= 100 { (pressed - 100) as usize } else { spec.dismiss };
    Answer::Chose { purpose: spec.purpose, index }
}

/// A one-line prompt in a small window of its own. The controller's rule
/// runs as the user types and keeps OK off until it passes.
fn ask_text(owner: HWND, spec: &TextSpec) -> Answer {
    struct Ask {
        text: RefCell<String>,
        result: Cell<Option<bool>>,
    }
    let ask = Rc::new(Ask { text: RefCell::new(spec.initial.clone()), result: Cell::new(None) });
    let surface: Rc<Cell<Option<Surface>>> = Rc::new(Cell::new(None));
    let build = {
        let spec = spec.clone();
        move |typed: &str| {
            let verdict = spec.validate(typed);
            let mut rows = vec![ui::para(Font::Body, Tone::Text, spec.prompt.clone())];
            let mut field = ui::edit("ask.text", typed.to_string()).grow();
            if let ui::Kind::Edit { live, .. } = &mut field.kind {
                *live = true;
            }
            rows.push(ui::row(vec![field]));
            let complaint = spec.error.clone().filter(|_| typed == spec.initial).or_else(|| verdict.clone().err().filter(|e| !e.is_empty()));
            rows.push(ui::para(Font::Caption, Tone::Error, complaint.unwrap_or_default()).h(32.0));
            rows.push(ui::row(vec![
                ui::spring(),
                ui::accent_button("ask.ok", spec.ok_label.clone()).w(96.0).off(verdict.is_err().then_some("")),
                ui::button("ask.cancel", t!("common-cancel")).w(96.0),
            ]).gap(8.0));
            ui::col(rows).gap(10.0).pad(20.0)
        }
    };
    let build = Rc::new(build);
    let hwnd = {
        let (surface, ask2) = (surface.clone(), ask.clone());
        crate::win::panel(
            Some(owner),
            &spec.title,
            420,
            190,
            false,
            move |_, w, h| {
                if let Some(s) = surface.get() {
                    s.place(0, 0, w, h);
                }
            },
            move || ask2.result.set(Some(false)),
        )
    };
    let handler: ui::Handler = {
        let (ask, build, surface, spec) = (ask.clone(), build.clone(), surface.clone(), spec.clone());
        Rc::new(move |id: &str, v: Val| match (id, v) {
            ("ask.text", Val::Typing(t)) | ("ask.text", Val::Text(t)) => {
                *ask.text.borrow_mut() = t.clone();
                if let Some(s) = surface.get() {
                    s.set(build(&t));
                }
            }
            ("ask.text", Val::Submit) | ("ask.ok", Val::Click) => {
                if spec.validate(ask.text.borrow().trim()).is_ok() {
                    ask.result.set(Some(true));
                }
            }
            ("ask.text", Val::Cancel) | ("ask.cancel", Val::Click) => ask.result.set(Some(false)),
            _ => {}
        })
    };
    let s = Surface::new(hwnd, Fill::Window, handler);
    surface.set(Some(s));
    s.set(build(&spec.initial));
    crate::win::relayout(hwnd);
    crate::win::show(hwnd);
    s.focus_edit("ask.text");
    {
        let (ask, spec) = (ask.clone(), spec.clone());
        ANSWER.with(|a| {
            *a.borrow_mut() = Some(Box::new(move |r: &str| match response_button(r) {
                100 if spec.validate(ask.text.borrow().trim()).is_ok() => ask.result.set(Some(true)),
                100 => eprintln!("iris-win32 script: the prompt will not take that text"),
                _ => ask.result.set(Some(false)),
            }))
        });
        TYPE.with(|t| *t.borrow_mut() = Some(Box::new(move |text: &str| s.set_edit_text("ask.text", text))));
    }
    {
        let ask = ask.clone();
        crate::win::modal(Some(owner), move || ask.result.get().is_some());
    }
    ANSWER.with(|a| *a.borrow_mut() = None);
    TYPE.with(|t| *t.borrow_mut() = None);
    let ok = ask.result.get() == Some(true);
    crate::win::destroy(hwnd);
    let text = ok.then(|| ask.text.borrow().trim().to_string());
    Answer::Text { purpose: spec.purpose, text }
}

/// A file or folder chooser: the common item dialog.
fn pick(owner: HWND, spec: &PickSpec, folder: bool) -> Answer {
    let paths = unsafe { pick_paths(owner, spec, folder) }.unwrap_or_default();
    Answer::Picked { purpose: spec.purpose, paths }
}

unsafe fn pick_paths(owner: HWND, spec: &PickSpec, folder: bool) -> windows::core::Result<Vec<PathBuf>> {
    let save = spec.save && !folder;
    let dialog: IFileDialog = if save {
        CoCreateInstance::<_, IFileSaveDialog>(&FileSaveDialog, None, CLSCTX_INPROC_SERVER)?.into()
    } else {
        CoCreateInstance::<_, IFileOpenDialog>(&FileOpenDialog, None, CLSCTX_INPROC_SERVER)?.into()
    };
    let mut options = dialog.GetOptions()? | FOS_FORCEFILESYSTEM;
    if folder {
        options |= FOS_PICKFOLDERS;
    }
    if spec.multiple && !save {
        options |= FOS_ALLOWMULTISELECT;
    }
    dialog.SetOptions(options)?;
    dialog.SetTitle(PCWSTR(wide(&spec.title).as_ptr()))?;
    if !spec.file_name.is_empty() {
        dialog.SetFileName(PCWSTR(wide(&spec.file_name).as_ptr()))?;
    }
    if let Some(dir) = &spec.start_dir {
        let dir = wide(&dir.to_string_lossy());
        if let Ok(item) = SHCreateItemFromParsingName::<_, _, IShellItem>(PCWSTR(dir.as_ptr()), None) {
            let _ = dialog.SetFolder(&item);
        }
    }
    // The strings must outlive the call that takes pointers to them.
    let names: Vec<(Vec<u16>, Vec<u16>)> = spec
        .filters
        .iter()
        .map(|(name, exts)| {
            let pattern = exts.iter().map(|e| format!("*.{}", e.trim_start_matches('.'))).collect::<Vec<_>>().join(";");
            (wide(&format!("{name} ({pattern})")), wide(&pattern))
        })
        .collect();
    if !folder && !names.is_empty() {
        let mut specs: Vec<COMDLG_FILTERSPEC> = names.iter().map(|(n, p)| COMDLG_FILTERSPEC { pszName: PCWSTR(n.as_ptr()), pszSpec: PCWSTR(p.as_ptr()) }).collect();
        let all = (wide("*.*"), wide("*.*"));
        specs.push(COMDLG_FILTERSPEC { pszName: PCWSTR(all.0.as_ptr()), pszSpec: PCWSTR(all.1.as_ptr()) });
        dialog.SetFileTypes(&specs)?;
        if save {
            // A name typed without an extension gets the first filter's.
            if let Some(ext) = spec.filters.first().and_then(|(_, e)| e.first()) {
                let _ = dialog.SetDefaultExtension(PCWSTR(wide(ext.trim_start_matches('.')).as_ptr()));
            }
        }
    }
    // A cancelled dialog is an answer (no paths), not a fault.
    if dialog.Show(Some(owner)).is_err() {
        return Ok(Vec::new());
    }
    let path_of = |item: &IShellItem| -> Option<PathBuf> {
        let name = item.GetDisplayName(SIGDN_FILESYSPATH).ok()?;
        let s = name.to_string().ok();
        CoTaskMemFree(Some(name.0 as *const _));
        s.map(PathBuf::from)
    };
    if save || folder || !spec.multiple {
        return Ok(dialog.GetResult().ok().and_then(|i| path_of(&i)).into_iter().collect());
    }
    let open: IFileOpenDialog = windows::core::Interface::cast(&dialog)?;
    let items = open.GetResults()?;
    let mut out = Vec::new();
    for i in 0..items.GetCount()? {
        if let Some(p) = items.GetItemAt(i).ok().and_then(|it| path_of(&it)) {
            out.push(p);
        }
    }
    Ok(out)
}
