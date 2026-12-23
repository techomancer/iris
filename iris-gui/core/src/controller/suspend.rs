//! A suspended machine: one whose app left the screen while it ran, so its
//! state was saved and it was stopped (`SessionAction::Suspend`). Starting
//! it resumes it. A cold start would find its disks as a power cut leaves
//! them, so that has to be asked for, and it discards the state.

use super::app::AppController;
use super::session::{self, Pending};
use super::{commands, ids, keys::KeyMap, labels::Tip, ChoiceSpec, Effect};
pub use crate::model::state_disks::{note, SUSPENDED};
pub use crate::model::summary::picked_name;
use crate::model::state_disks;

/// What a list of saved states calls `name`: the suspended one is IRIS's own.
pub fn state_title(name: &str) -> String {
    if name == SUSPENDED { t!("session-suspended") } else { name.to_string() }
}

/// The question about a state that can not simply be used.
pub const DISCARD: &str = "session.discard-suspended";
pub const RESTORE_CHANGED: &str = "session.restore-changed";

impl AppController {
    /// Whether `machine` was suspended, and so resumes at its next start.
    pub fn is_suspended(&self, machine: &str) -> bool {
        self.prefs().machine_dir(machine).is_ok_and(|d| state_disks::suspended(&d))
    }

    /// Whether the selected machine is stopped and will resume.
    pub fn suspended(&self) -> bool {
        !self.session().is_running() && self.selected().is_some_and(|m| self.is_suspended(m))
    }

    /// What the button that starts the selected machine says.
    pub fn power_on_label(&self) -> String {
        if self.suspended() { t!("tb-resume") } else { t!("tb-power-on") }
    }

    /// [`commands::tip`], with what the start button does to this machine.
    pub fn tip(&self, id: &str, keys: &KeyMap) -> Option<Tip> {
        let mut tip = commands::tip(id, keys)?;
        if id == ids::toolbar::POWER_ON {
            tip.tooltip = self.power_on_label();
        }
        Some(tip)
    }

    /// Whether a saved state of the selected machine can be gone back to
    /// after it has run on: only if the state holds every disk.
    pub fn states_hold_disks(&self) -> bool {
        state_disks::all_held(self.config())
    }

    /// Restore `name`, after asking if the disks are no longer the state's.
    pub(crate) fn restore_checked(&mut self, name: String, fx: &mut Vec<Effect>) {
        if name == SUSPENDED && self.machine_dir().is_some_and(|d| state_disks::cut(&d)) {
            fx.push(discard_question(t!("session-resume-changed-title"), t!("session-resume-cut-body")));
            self.session_mut().pending = Pending::Discard;
            return;
        }
        let changed = self.machine_dir().map(|d| state_disks::changed(&d, &name, self.config())).unwrap_or_default();
        if changed.is_empty() {
            self.restore(name, fx);
            return;
        }
        let disks = changed.join(", ");
        if name == SUSPENDED {
            fx.push(discard_question(t!("session-resume-changed-title"), t!("session-resume-changed-body", disks = disks)));
            self.session_mut().pending = Pending::Discard;
            return;
        }
        fx.push(Effect::Choose(ChoiceSpec {
            purpose: RESTORE_CHANGED,
            title: t!("session-restore-changed-title", name = name.as_str()),
            message: t!("session-restore-changed-body", disks = disks),
            choices: vec![t!("common-cancel"), t!("session-restore-anyway")],
            dismiss: 0,
            default: Some(0),
            destructive: vec![1],
        }));
        self.session_mut().pending = Pending::RestoreChanged(name);
    }

    /// A start from a state failed, and the machine was stopped again.
    pub(crate) fn resume_failed(&mut self, name: &str, error: &str, fx: &mut Vec<Effect>) {
        if name == SUSPENDED {
            fx.push(discard_question(t!("session-resume-failed-title"), t!("session-resume-failed-body", error = error)));
            self.session_mut().pending = Pending::Discard;
        } else {
            fx.push(Effect::Toast(t!("toast-error", error = t!("emu-restore-failed", name = name, error = error))));
        }
    }

    /// Give up the suspended state and start as after a power cut.
    pub(crate) fn discard_and_start(&mut self, fx: &mut Vec<Effect>) {
        let Some(dir) = self.machine_dir() else { return };
        // The note first: without it, what is left is no suspended machine.
        state_disks::forget(&dir, SUSPENDED);
        if let Err(e) = std::fs::remove_dir_all(dir.join("saves").join(SUSPENDED)) {
            if e.kind() != std::io::ErrorKind::NotFound {
                fx.push(Effect::Toast(t!("session-state-delete-failed", error = e.to_string())));
            }
        }
        self.restore_at_start = None;
        self.power_on(false, fx);
    }
}

fn discard_question(title: String, message: String) -> Effect {
    Effect::Choose(ChoiceSpec {
        purpose: DISCARD,
        title,
        message: format!("{message}\n\n{}", t!("session-discard-body")),
        choices: vec![t!("common-cancel"), t!("session-discard-start")],
        dismiss: 0,
        default: Some(0),
        destructive: vec![1],
    })
}

/// The confirmation before a suspended state is deleted from the list.
pub(crate) fn delete_question() -> Effect {
    Effect::Confirm(super::ConfirmSpec {
        purpose: session::DELETE_STATE,
        title: t!("session-discard-title"),
        message: t!("session-discard-body"),
        confirm_label: t!("session-discard-ok"),
        destructive: true,
    })
}
