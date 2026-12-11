//! Carry out the controllers' effects with UIKit: alerts, the pasteboard,
//! opening links.
//!
//! UIKit's alerts do not block, unlike AppKit's modal panels: a question is
//! shown, and its [`Answer`] reaches the controller later through
//! `app::answer`, as the GTK shell does it. One question shows at a time;
//! the rest wait their turn.

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::ptr::NonNull;

use block2::RcBlock;
use objc2::rc::{Retained, Weak};
use objc2::MainThreadMarker;
use objc2_foundation::{NSDictionary, NSString, NSURL};
use objc2_ui_kit::{
    UIAlertAction, UIAlertActionStyle, UIAlertController, UIAlertControllerStyle, UIApplication, UIPasteboard, UITextField,
};
use iris_gui_core::controller::{Answer, Effect, TextSpec};

thread_local! {
    /// Questions and messages waiting for the one on screen to close.
    static WAITING: RefCell<VecDeque<Effect>> = const { RefCell::new(VecDeque::new()) };
    static SHOWING: Cell<bool> = const { Cell::new(false) };
}

/// What the shell must do after the effects ran.
#[derive(Default)]
pub struct Outcome {
    /// Answers already known (a file picker the app does not have yet).
    pub answers: Vec<Answer>,
    pub toasts: Vec<String>,
}

fn ns(s: &str) -> Retained<NSString> {
    NSString::from_str(&s.replace('\0', ""))
}

pub fn run(mtm: MainThreadMarker, effects: Vec<Effect>) -> Outcome {
    let mut out = Outcome::default();
    for e in effects {
        match e {
            Effect::Confirm(_) | Effect::AskText(_) | Effect::Choose(_) | Effect::Alert { .. } => {
                WAITING.with(|w| w.borrow_mut().push_back(e));
            }
            Effect::PickFile(spec) | Effect::PickFolder(spec) => {
                out.toasts.push(t!("ipad-no-pickers"));
                out.answers.push(Answer::Picked { purpose: spec.purpose, paths: Vec::new() });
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
            Effect::OpenSettings(_) => out.toasts.push(t!("ipad-no-settings")),
            // An iPad app is never quit by itself; the system ends it.
            Effect::Quit => {}
        }
    }
    show_next(mtm);
    out
}

thread_local! {
    /// Answers for the next questions, from `IRIS_UIKIT_ANSWERS` (a test hook
    /// beside `IRIS_UIKIT_SCRIPT`): `yes`, `no`, `text:VALUE`, `cancel`,
    /// `choose:N`, `ok`, separated by `;`. Questions past the list show.
    static ANSWERS: RefCell<Option<VecDeque<String>>> = const { RefCell::new(None) };
}

/// A question's scripted answer, when the hook has one left.
fn scripted_answer(e: &Effect) -> Option<Answer> {
    if !matches!(e, Effect::Confirm(_) | Effect::AskText(_) | Effect::Choose(_)) {
        return None;
    }
    let a = ANSWERS.with(|a| {
        let mut a = a.borrow_mut();
        let q = a.get_or_insert_with(|| {
            std::env::var("IRIS_UIKIT_ANSWERS").map(|s| s.split(';').map(str::to_string).filter(|x| !x.is_empty()).collect()).unwrap_or_default()
        });
        q.pop_front()
    })?;
    eprintln!("iris-uikit answer: {a} to {e:?}");
    match e {
        Effect::Confirm(s) => Some(Answer::Confirmed { purpose: s.purpose, yes: a == "yes" }),
        Effect::AskText(s) => Some(Answer::Text { purpose: s.purpose, text: a.strip_prefix("text:").map(str::to_string) }),
        Effect::Choose(s) => {
            Some(Answer::Chose { purpose: s.purpose, index: a.strip_prefix("choose:").and_then(|n| n.parse().ok()).unwrap_or(s.dismiss) })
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
    if let Some(a) = scripted_answer(&e) {
        crate::app::answer(a);
        return show_next(mtm);
    }
    let Some(presenter) = crate::app::presenter() else {
        // No window yet: try again once there is one.
        WAITING.with(|w| w.borrow_mut().push_front(e));
        return;
    };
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
                let style = if s.destructive.contains(&i) {
                    UIAlertActionStyle::Destructive
                } else {
                    UIAlertActionStyle::Default
                };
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
                    let alert = weak.load();
                    let fields = alert.and_then(|a| a.textFields());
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
    presenter.presentViewController_animated_completion(&alert, true, None);
}
