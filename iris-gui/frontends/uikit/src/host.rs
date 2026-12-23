//! What iPadOS asks of an app that runs a machine: its sound's place among
//! other apps', and what happens when it goes to the background.
//!
//! iPadOS stops an app in the background within seconds and may end it
//! later, with no further word. A machine left running then would be lost
//! as a power cut loses it, disks half written. So when IRIS goes to the
//! background with a machine running it suspends it: the state is saved
//! under `SUSPENDED` and the machine stops, with the guest kept still in
//! between, so the state and the disks agree. A note in the app's folder
//! says which machine; when IRIS comes back (or starts again after iPadOS
//! ended it) it offers to resume that machine from the state. Not now is not
//! never: the machine still resumes when it is started.

use std::path::PathBuf;

use objc2_foundation::NSString;
use objc2_ui_kit::{UIApplication, UIBackgroundTaskIdentifier, UIBackgroundTaskInvalid};
use iris_gui_core::controller::app::AppAction;
use iris_gui_core::controller::session::SessionAction;
use iris_gui_core::controller::suspend::SUSPENDED;
use iris_gui_core::controller::{Answer, ChoiceSpec, Effect};

/// The resume question's purpose.
pub const RESUME: &str = "shell.resume";

thread_local! {
    static TASK: std::cell::Cell<UIBackgroundTaskIdentifier> = const { std::cell::Cell::new(0) };
    // The resume question is up or queued. A launch both connects the scene
    // and brings it to the foreground, and each would ask it.
    static ASKING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The note naming the suspended machine, in the app's Documents folder.
fn note() -> Option<PathBuf> {
    dirs_home().map(|h| h.join("Documents").join(".suspended"))
}

fn dirs_home() -> Option<PathBuf> {
    std::env::var_os("HOME").map(PathBuf::from)
}

/// Sound plays even with the ringer off, and mixes with other apps' (a
/// guest's chime should not stop someone's music).
pub fn audio_session() {
    // SAFETY: AVAudioSession's documented class methods; the category and
    // option constants are AVFoundation's.
    unsafe {
        use objc2_avf_audio::{AVAudioSession, AVAudioSessionCategoryOptions, AVAudioSessionCategoryPlayback};
        let session = AVAudioSession::sharedInstance();
        let Some(category) = AVAudioSessionCategoryPlayback else { return };
        if let Err(e) = session.setCategory_withOptions_error(category, AVAudioSessionCategoryOptions::MixWithOthers) {
            eprintln!("iris-uikit: audio session: {}", e.localizedDescription());
        }
        let _ = session.setActive_error(true);
    }
}

/// The app is going to the background: suspend a running machine.
pub fn entered_background() {
    let Some(name) = crate::app::with_app(|app| {
        let running = app.session().is_running();
        running.then(|| app.selected().map(str::to_string)).flatten()
    })
    .flatten() else {
        return;
    };
    // Time to finish the save and the stop before iPadOS freezes the app.
    let app = UIApplication::sharedApplication(crate::ui::mtm());
    let task = app.beginBackgroundTaskWithName_expirationHandler(Some(&NSString::from_str("IRIS suspend")), None);
    TASK.with(|t| t.set(task));
    if let Some(path) = note() {
        let _ = std::fs::write(path, &name);
    }
    crate::app::dispatch(AppAction::Session(SessionAction::Suspend(SUSPENDED.to_string())));
}

/// A tick: let the background time go once the machine has stopped.
pub fn tick(running: bool) {
    let task = TASK.with(|t| t.get());
    // SAFETY: UIKit's constant.
    if task != 0 && task != unsafe { UIBackgroundTaskInvalid } && !running {
        TASK.with(|t| t.set(0));
        UIApplication::sharedApplication(crate::ui::mtm()).endBackgroundTask(task);
    }
}

/// The app is back (or started again): offer to resume a suspended machine.
pub fn entering_foreground() {
    let Some(path) = note() else { return };
    let Ok(name) = std::fs::read_to_string(&path) else { return };
    let busy = crate::app::with_app(|app| app.session().is_running()).unwrap_or(true);
    if busy {
        return;
    }
    // Not one whose state could not be saved, or was used or discarded since.
    if !crate::app::with_app(|app| app.is_suspended(name.trim())).unwrap_or(false) {
        let _ = std::fs::remove_file(&path);
        return;
    }
    if ASKING.with(|a| a.replace(true)) {
        return;
    }
    crate::app::run_effects(vec![Effect::Choose(ChoiceSpec {
        purpose: RESUME,
        title: t!("ipad-resume-title"),
        message: t!("ipad-resume-body", name = name.trim()),
        choices: vec![t!("ipad-resume"), t!("ipad-resume-later")],
        dismiss: 1,
        default: Some(0),
        destructive: Vec::new(),
    })]);
}

/// The resume question's answer.
pub fn answered(a: &Answer) {
    ASKING.with(|q| q.set(false));
    let Some(path) = note() else { return };
    let name = std::fs::read_to_string(&path).unwrap_or_default();
    let _ = std::fs::remove_file(&path);
    if let Answer::Chose { index: 0, .. } = a {
        let name = name.trim().to_string();
        crate::app::dispatch(AppAction::Select(name));
        crate::app::dispatch(AppAction::Session(SessionAction::PowerOn));
    }
}
