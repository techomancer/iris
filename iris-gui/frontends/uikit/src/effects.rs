//! Carry out the controllers' effects with UIKit: alerts, file pickers, the
//! pasteboard, opening links.
//!
//! UIKit's alerts and pickers do not block, unlike AppKit's modal panels: a
//! question is shown, and its [`Answer`] reaches the controller later
//! through `app::answer`, as the GTK shell does it. One question shows at a
//! time; the rest wait their turn.
//!
//! Files come from the Files app's picker. A file outside the app's own
//! folder is reachable only while the app holds access to it, so access is
//! taken as soon as it is picked and kept for the session; the controller
//! makes a bookmark of it when the machine is saved, and takes access again
//! on the next launch (`model::macos_sandbox`). A save picks a folder, and
//! the file goes in it under the name the controller suggests.

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::ptr::NonNull;

use block2::RcBlock;
use objc2::rc::{Retained, Weak};
use objc2::runtime::{NSObject, NSObjectProtocol, ProtocolObject};
use objc2::{define_class, msg_send, DefinedClass, MainThreadMarker, MainThreadOnly};
use objc2_foundation::{NSArray, NSDictionary, NSString, NSURL};
use objc2_ui_kit::{
    UIAlertAction, UIAlertActionStyle, UIAlertController, UIAlertControllerStyle, UIApplication, UIDocumentPickerDelegate,
    UIDocumentPickerViewController, UIPasteboard, UITextField,
};
use objc2_uniform_type_identifiers::UTType;
use iris_gui_core::controller::{Answer, Effect, PickSpec, TextSpec};

thread_local! {
    /// Questions waiting for the one on screen to close.
    static WAITING: RefCell<VecDeque<Effect>> = const { RefCell::new(VecDeque::new()) };
    static SHOWING: Cell<bool> = const { Cell::new(false) };
    /// The picker on screen keeps its delegate here.
    static PICKER: RefCell<Option<Retained<PickerDelegate>>> = const { RefCell::new(None) };
}

/// What the shell must do after the effects ran.
#[derive(Default)]
pub struct Outcome {
    /// Answers already known.
    pub answers: Vec<Answer>,
    pub toasts: Vec<String>,
    pub open_settings: Option<&'static str>,
}

fn ns(s: &str) -> Retained<NSString> {
    NSString::from_str(&s.replace('\0', ""))
}

pub fn run(mtm: MainThreadMarker, effects: Vec<Effect>) -> Outcome {
    let mut out = Outcome::default();
    for e in effects {
        match e {
            Effect::Confirm(_) | Effect::AskText(_) | Effect::Choose(_) | Effect::Alert { .. } | Effect::PickFile(_) | Effect::PickFolder(_) => {
                WAITING.with(|w| w.borrow_mut().push_back(e));
            }
            Effect::Toast(t) => out.toasts.push(t),
            Effect::OpenUrl(url) => {
                if let Some(u) = NSURL::URLWithString(&ns(&url)) {
                    let options = NSDictionary::new();
                    // SAFETY: an empty options dictionary and no completion handler.
                    unsafe { UIApplication::sharedApplication(mtm).openURL_options_completionHandler(&u, &options, None) };
                }
            }
            Effect::OpenPath(_) | Effect::RevealPath(_) => out.toasts.push(t!("ipad-no-files-view")),
            Effect::CopyToClipboard(text) => {
                // SAFETY: a plain string for the general pasteboard.
                unsafe { UIPasteboard::generalPasteboard().setString(Some(&ns(&text))) };
            }
            Effect::OpenSettings(page) => out.open_settings = Some(page),
            // An iPad app is never quit by itself; the system ends it.
            Effect::Quit => {}
        }
    }
    show_next(mtm);
    out
}

/// The New Machine sheet's picker: its answer goes back to the sheet.
pub fn pick_for_wizard(mtm: MainThreadMarker, e: Effect) {
    match e {
        Effect::PickFile(spec) => present_picker(mtm, &spec, false, true),
        Effect::PickFolder(spec) => present_picker(mtm, &spec, true, true),
        other => {
            run(mtm, vec![other]);
        }
    }
}

thread_local! {
    /// Answers for the next questions, from `IRIS_UIKIT_ANSWERS` (a test hook
    /// beside `IRIS_UIKIT_SCRIPT`): `yes`, `no`, `text:VALUE`, `cancel`,
    /// `choose:N`, `pick:PATH`, separated by `;`. Questions past the list show.
    static ANSWERS: RefCell<Option<VecDeque<String>>> = const { RefCell::new(None) };
}

/// A question's scripted answer, when the hook has one left.
fn scripted_answer(e: &Effect) -> Option<Answer> {
    if !matches!(e, Effect::Confirm(_) | Effect::AskText(_) | Effect::Choose(_) | Effect::PickFile(_) | Effect::PickFolder(_)) {
        return None;
    }
    let a = ANSWERS.with(|a| {
        let mut a = a.borrow_mut();
        let q = a.get_or_insert_with(|| {
            std::env::var("IRIS_UIKIT_ANSWERS").map(|s| s.split(';').map(str::to_string).filter(|x| !x.is_empty()).collect()).unwrap_or_default()
        });
        q.pop_front()
    })?;
    eprintln!("iris-uikit answer: {a}");
    match e {
        Effect::Confirm(s) => Some(Answer::Confirmed { purpose: s.purpose, yes: a == "yes" }),
        Effect::AskText(s) => Some(Answer::Text { purpose: s.purpose, text: a.strip_prefix("text:").map(str::to_string) }),
        Effect::Choose(s) => {
            Some(Answer::Chose { purpose: s.purpose, index: a.strip_prefix("choose:").and_then(|n| n.parse().ok()).unwrap_or(s.dismiss) })
        }
        Effect::PickFile(s) | Effect::PickFolder(s) => {
            Some(Answer::Picked { purpose: s.purpose, paths: a.strip_prefix("pick:").map(|p| vec![PathBuf::from(p)]).unwrap_or_default() })
        }
        _ => None,
    }
}

/// Show the next waiting question, unless one is on screen.
fn show_next(mtm: MainThreadMarker) {
    if SHOWING.with(|s| s.get()) {
        return;
    }
    let Some(e) = WAITING.with(|w| w.borrow_mut().pop_front()) else { return };
    if crate::app::presenter().is_none() {
        // No window yet: try again once there is one.
        WAITING.with(|w| w.borrow_mut().push_front(e));
        return;
    }
    if let Some(a) = scripted_answer(&e) {
        crate::app::answer(a);
        return show_next(mtm);
    }
    match e {
        Effect::PickFile(spec) => return present_picker(mtm, &spec, false, false),
        Effect::PickFolder(spec) => return present_picker(mtm, &spec, true, false),
        _ => {}
    }
    let (title, message) = match &e {
        Effect::Confirm(s) => (s.title.clone(), s.message.clone()),
        Effect::Choose(s) => (s.title.clone(), s.message.clone()),
        Effect::AskText(s) => (
            s.title.clone(),
            match &s.error {
                Some(err) if !err.is_empty() => format!("{}\n\n{err}", s.prompt),
                _ => s.prompt.clone(),
            },
        ),
        Effect::Alert { title, message, .. } => (title.clone(), message.clone()),
        _ => return,
    };
    let alert = UIAlertController::alertControllerWithTitle_message_preferredStyle(
        Some(&ns(&title)),
        Some(&ns(&message)),
        UIAlertControllerStyle::Alert,
        mtm,
    );
    let weak = Weak::from_retained(&alert);
    let add = |label: &str, style: UIAlertActionStyle, answer: Box<dyn Fn() -> Option<Answer>>| {
        let handler = RcBlock::new(move |_: NonNull<UIAlertAction>| {
            SHOWING.with(|s| s.set(false));
            if let Some(a) = answer() {
                crate::app::answer(a);
            }
            if let Some(m) = MainThreadMarker::new() {
                show_next(m);
            }
        });
        let action = UIAlertAction::actionWithTitle_style_handler(Some(&ns(label)), style, Some(&handler), mtm);
        alert.addAction(&action);
        action
    };
    match e {
        Effect::Alert { .. } => {
            add(&t!("common-ok"), UIAlertActionStyle::Default, Box::new(|| None));
        }
        Effect::Confirm(s) => {
            let purpose = s.purpose;
            let style = if s.destructive { UIAlertActionStyle::Destructive } else { UIAlertActionStyle::Default };
            let yes = add(&s.confirm_label, style, Box::new(move || Some(Answer::Confirmed { purpose, yes: true })));
            add(&t!("common-cancel"), UIAlertActionStyle::Cancel, Box::new(move || Some(Answer::Confirmed { purpose, yes: false })));
            alert.setPreferredAction(Some(&yes));
        }
        Effect::Choose(s) => {
            let purpose = s.purpose;
            for (i, label) in s.choices.iter().enumerate() {
                let style = if s.destructive.contains(&i) { UIAlertActionStyle::Destructive } else { UIAlertActionStyle::Default };
                let a = add(label, style, Box::new(move || Some(Answer::Chose { purpose, index: i })));
                if s.default == Some(i) {
                    alert.setPreferredAction(Some(&a));
                }
            }
        }
        Effect::AskText(s) => {
            let initial = ns(&s.initial);
            let configure = RcBlock::new(move |field: NonNull<UITextField>| {
                // SAFETY: UIKit hands over the field it just made.
                unsafe { field.as_ref() }.setText(Some(&initial));
            });
            alert.addTextFieldWithConfigurationHandler(Some(&configure));
            let purpose = s.purpose;
            let spec = s.clone();
            let field_text = {
                let weak = weak.clone();
                move || -> String {
                    let fields = weak.load().and_then(|a| a.textFields());
                    fields.and_then(|f| f.firstObject()).and_then(|f| f.text()).map(|t| t.to_string()).unwrap_or_default()
                }
            };
            let ok = add(
                &s.ok_label,
                UIAlertActionStyle::Default,
                Box::new(move || {
                    let text = field_text();
                    match spec.validate(&text) {
                        Ok(()) => Some(Answer::Text { purpose, text: Some(text.trim().to_string()) }),
                        // Refused: ask again, saying why, with what was typed.
                        Err(e) => {
                            let again = TextSpec { initial: text, error: Some(e), ..spec.clone() };
                            WAITING.with(|w| w.borrow_mut().push_front(Effect::AskText(again)));
                            None
                        }
                    }
                }),
            );
            add(&t!("common-cancel"), UIAlertActionStyle::Cancel, Box::new(move || Some(Answer::Text { purpose, text: None })));
            alert.setPreferredAction(Some(&ok));
        }
        _ => {}
    }
    SHOWING.with(|s| s.set(true));
    crate::ui::present(&alert);
}

pub struct PickerIvars {
    purpose: &'static str,
    /// A save: the folder picked, the file the name in it.
    save_name: Option<String>,
    /// The answer is the New Machine sheet's.
    wizard: bool,
}

define_class!(
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "IRISPickerDelegate"]
    #[ivars = PickerIvars]
    pub struct PickerDelegate;

    unsafe impl NSObjectProtocol for PickerDelegate {}

    unsafe impl UIDocumentPickerDelegate for PickerDelegate {
        #[unsafe(method(documentPicker:didPickDocumentsAtURLs:))]
        fn picked(&self, _p: &UIDocumentPickerViewController, urls: &NSArray<NSURL>) {
            let mut paths = Vec::new();
            for url in urls.iter() {
                // Access for the session: the URL is kept so it is not let go.
                // SAFETY: a URL the picker handed over.
                if unsafe { url.startAccessingSecurityScopedResource() } {
                    std::mem::forget(url.clone());
                }
                if let Some(p) = url.path() {
                    let mut path = PathBuf::from(p.to_string());
                    if let Some(name) = &self.ivars().save_name {
                        path.push(name);
                    }
                    paths.push(path);
                }
            }
            self.answer(paths);
        }

        #[unsafe(method(documentPickerWasCancelled:))]
        fn cancelled(&self, _p: &UIDocumentPickerViewController) {
            self.answer(Vec::new());
        }
    }
);

impl PickerDelegate {
    fn answer(&self, paths: Vec<PathBuf>) {
        let a = Answer::Picked { purpose: self.ivars().purpose, paths };
        if self.ivars().wizard {
            crate::app::wizard_picked(a);
        } else {
            crate::app::answer(a);
        }
        SHOWING.with(|s| s.set(false));
        crate::app::later(|| {
            PICKER.with(|p| p.borrow_mut().take());
            if let Some(m) = MainThreadMarker::new() {
                show_next(m);
            }
        });
    }
}

/// The Files app's picker for `spec`: files, or a folder (a save picks the
/// folder the file goes in).
fn present_picker(mtm: MainThreadMarker, spec: &PickSpec, folder: bool, wizard: bool) {
    let save = spec.save && !folder;
    // SAFETY: UTType's own class constants.
    let types: Retained<NSArray<UTType>> = unsafe {
        let t: &UTType = if folder || save { objc2_uniform_type_identifiers::UTTypeFolder } else { objc2_uniform_type_identifiers::UTTypeItem };
        NSArray::from_slice(&[t])
    };
    let picker = UIDocumentPickerViewController::initForOpeningContentTypes_asCopy(mtm.alloc(), &types, false);
    picker.setAllowsMultipleSelection(spec.multiple && !save);
    if let Some(dir) = &spec.start_dir {
        picker.setDirectoryURL(Some(&NSURL::fileURLWithPath(&ns(&dir.to_string_lossy()))));
    }
    let delegate: Retained<PickerDelegate> = {
        let ivars = PickerIvars { purpose: spec.purpose, save_name: save.then(|| spec.file_name.clone()), wizard };
        let this = mtm.alloc::<PickerDelegate>().set_ivars(ivars);
        // SAFETY: NSObject's plain init.
        unsafe { msg_send![super(this), init] }
    };
    // The delegate is kept in PICKER until the picker answers.
    picker.setDelegate(Some(ProtocolObject::from_ref(&*delegate)));
    PICKER.with(|p| *p.borrow_mut() = Some(delegate));
    SHOWING.with(|s| s.set(true));
    crate::app::toast(&spec.title);
    crate::ui::present(&picker);
}
