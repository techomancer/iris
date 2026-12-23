//! The shell: the one app controller, the sheets that are open, the question
//! being asked, and the loop of action -> effects -> what Compose shows.
//!
//! All of it lives on Android's main thread. Every method that changes
//! something asks for a tick; [`Shell::tick`] then returns, as one JSON
//! object, the sections of the screen that differ from what it returned
//! last. Compose redraws those and nothing else.
//!
//! Unlike the other shells this one never touches a toolkit, so it can be
//! driven and tested on any host.

use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use iris_gui_core::controller::app::{AppAction, AppController, GroupKey, RowDot};
use iris_gui_core::controller::camera::{host as camera, CameraAction};
use iris_gui_core::controller::bench::{BenchAction, BenchController, ResultRow};
use iris_gui_core::controller::commands::{self, menu as m, MenuEntry, ShellCommand};
use iris_gui_core::controller::create_disk::{self, CreateDiskAction};
use iris_gui_core::controller::disk_browser::{self, BrowserAction, DiskBrowserController};
use iris_gui_core::controller::display::{follows_pointer, DisplayAction, GuestKey, PointerMode};
use iris_gui_core::controller::help::{HelpDoc, HelpPage, Line};
use iris_gui_core::controller::icons::Icon;
use iris_gui_core::controller::suspend::{state_title, SUSPENDED};
use iris_gui_core::controller::ids::{item, settings as pages, toolbar as tb};
use iris_gui_core::controller::keys::KeyMap;
use iris_gui_core::controller::network::{CheckLine, NetworkAction};
use iris_gui_core::controller::new_machine::{self, field as wizard, NewMachineSpec};
use iris_gui_core::controller::preferences;
use iris_gui_core::controller::serial::SerialAction;
use iris_gui_core::controller::session::{LightState, LightTarget, Picture, RunState, SessionAction};
use iris_gui_core::controller::settings::{self, control_id, field as fid, is_blank_disk, part, DiskEdit, Field, FieldKind, ForwardRow, ScsiKind, Section, SettingsAction, Value};
use iris_gui_core::controller::{Answer, ChoiceSpec, Controller, Effect, Enabled, Notify, PickSpec, TextSpec};
use serde_json::{json, Map, Value as J};

use crate::incoming::{self, Medium, Offer};
use crate::json::{self, entry, field, fields, icon, machine_icon, rule, severity, submenu, with_enabled};

/// Ids of the panels' controls, reported like any setting.
mod id {
    pub const NET_ADOPT: &str = "panel.net-adopt";
    pub const SERIAL_INPUT: &str = "panel.serial-input";
    pub const SERIAL_CLEAR: &str = "panel.serial-clear";
    pub const SERIAL_CTRL_C: &str = "panel.serial-ctrl-c";
    pub const BENCH_CPU: &str = "panel.bench-cpu";
    pub const BENCH_QUICK: &str = "panel.bench-quick";
    pub const BENCH_START: &str = "panel.bench-start";
    pub const BENCH_SAVE: &str = "panel.bench-save";
    pub const CREATE_DISK_CREATE: &str = "panel.create-disk-create";
    pub const CREATE_DISK_CANCEL: &str = "panel.create-disk-cancel";
    pub const CAMERA_FLIP: &str = "panel.camera-flip";
    pub const WIZARD_BACK: &str = "new-machine.back";
    pub const WIZARD_NEXT: &str = "new-machine.next";
}

/// The resume question's purpose, and the Diagnostics alert's.
const RESUME: &str = "shell.resume";
const DIAGNOSTICS: &str = "shell.diagnostics";
const OFFER_MEDIUM: &str = "shell.offer-medium";
const OFFER_MACHINE: &str = "shell.offer-machine";

/// The folders in the library's own where files that come from or go to the
/// rest of the device are kept: Android gives an app no paths outside it.
/// The Files app shows them (`IrisDocuments.kt`).
const EXPORTS: &str = "exports";
const IMAGES: &str = "images";
const SHARED: &str = "shared";

/// The serial console's text sent to Compose: its last part, since the whole
/// goes over at every change.
const CONSOLE_TAIL: usize = 40_000;

/// The New Machine wizard while it is open.
#[derive(Default)]
struct Wizard {
    spec: NewMachineSpec,
    step: usize,
}

/// The machine settings while they are open: the section to show, counted so
/// that asking for the same one again still goes there.
struct Settings {
    page: &'static str,
    asked: u64,
}

pub struct Shell {
    pub app: AppController,
    notify: Arc<dyn Notify>,
    /// The library's folder, which holds the app's other folders too.
    data: PathBuf,
    version: (String, String),
    settings: Option<Settings>,
    wizard: Option<Wizard>,
    prefs: bool,
    help: Option<HelpDoc>,
    bench: Option<BenchController>,
    /// The modifiers the keys bar holds down in the guest.
    latched: Vec<GuestKey>,
    /// Questions, the front one on screen, each with its number.
    questions: VecDeque<(u64, Effect)>,
    asked: u64,
    /// Things for Compose to do once: toasts, links, the clipboard.
    events: Vec<J>,
    /// Each section as it was last sent.
    sent: BTreeMap<&'static str, String>,
    /// The app is on screen; a suspended machine is offered then.
    foreground: bool,
    /// A mouse or trackpad is attached: there is something to capture.
    mouse: bool,
    asking_resume: bool,
    /// An image another app gave, while its questions are asked.
    offer: Option<Offer>,
    /// The camera test's picture last given to Compose.
    camera_seq: u64,
}

fn enabled(app: &AppController, id: &str, label: String) -> J {
    entry(&MenuEntry { id: id.to_string(), label, tooltip: None, enabled: app.command_enabled(id) })
}

fn picture(p: Option<&Picture>) -> J {
    p.map_or(J::Null, |p| json!({ "path": p.path, "modified": p.modified }))
}

fn human(n: u64) -> String {
    if n >= 1 << 30 {
        format!("{:.1} GB", n as f64 / (1u64 << 30) as f64)
    } else if n >= 1 << 20 {
        format!("{:.1} MB", n as f64 / (1u64 << 20) as f64)
    } else {
        format!("{} KB", n >> 10)
    }
}

fn line(kind: &str, text: &str) -> J {
    json!({ "kind": kind, "text": text })
}

/// The controller's id among those a form's field can have.
fn known(id: &str, all: &[&'static str]) -> Option<&'static str> {
    all.iter().copied().find(|x| *x == id)
}

impl Shell {
    /// Start over the library in `data`. Call once.
    pub fn new(data: &Path, notify: Arc<dyn Notify>, version: (&str, &str)) -> Self {
        AppController::set_data_dir(data.to_path_buf());
        // A camera that is wanted, or no longer: the app asks the user for
        // it and follows how the device is held (`tick`, `main`).
        let wake = notify.clone();
        camera::set_waker(Arc::new(move || wake.wake()));
        let mut s = Self::over(AppController::launch(notify.clone()), data, notify, version);
        // The first run: offer to make a machine.
        if s.app.is_empty() {
            s.wizard = Some(Wizard::default());
        }
        s
    }

    fn over(app: AppController, data: &Path, notify: Arc<dyn Notify>, version: (&str, &str)) -> Self {
        let mut s = Self {
            app,
            notify,
            data: data.to_path_buf(),
            version: (version.0.into(), version.1.into()),
            settings: None,
            wizard: None,
            prefs: false,
            help: None,
            bench: None,
            latched: Vec::new(),
            questions: VecDeque::new(),
            asked: 0,
            events: Vec::new(),
            sent: BTreeMap::new(),
            foreground: false,
            mouse: false,
            asking_resume: false,
            offer: None,
            camera_seq: 0,
        };
        s.follow();
        s
    }

    /// Follow mode unless the guest has the pointer: a finger cannot be
    /// captured, so capture is a moment the keys bar's button begins.
    fn follow(&mut self) {
        if !self.app.display().captured() && !follows_pointer(self.app.prefs()) {
            let _ = self.app.apply(AppAction::Display(DisplayAction::SetPointerMode(PointerMode::Follow)));
        }
    }

    // ---- What Compose reports ------------------------------------------------

    pub fn dispatch(&mut self, action: AppAction) {
        let fx = self.app.apply(action);
        self.run(fx);
        self.notify.wake();
    }

    /// Input for the guest's screen: applied at once, with no tick of its own
    /// (motion arrives many times a second).
    pub fn display(&mut self, action: DisplayAction) {
        let was = (self.app.display().captured(), self.app.display().fullscreen());
        let fx = self.app.apply(AppAction::Display(action));
        if !fx.is_empty() || was != (self.app.display().captured(), self.app.display().fullscreen()) {
            self.run(fx);
            self.notify.wake();
        }
    }

    /// Something the shell itself does, by name.
    pub fn act(&mut self, what: &str, arg: &str) {
        match what {
            "select" => self.dispatch(AppAction::Select(arg.into())),
            "toggle-folder" => self.dispatch(AppAction::ToggleFolder { folder: arg.into() }),
            "rename-folder" => self.dispatch(AppAction::RenameFolder { folder: arg.into() }),
            "delete-folder" => self.dispatch(AppAction::DeleteFolder { folder: arg.into() }),
            "close" => self.close(arg),
            "latch" => self.toggle_latch(arg),
            "capture" => self.toggle_capture(),
            "release" => self.display(DisplayAction::Release),
            "full-screen" => self.display(DisplayAction::FullScreenChanged(arg == "true")),
            "focus" => self.display(DisplayAction::Focus(arg == "true")),
            "mouse" => self.mouse = arg == "true",
            "function-key" => {
                if let Some(k) = arg.parse().ok().and_then(crate::keys::function_key) {
                    self.tap(k);
                }
            }
            "type" => self.type_text(arg),
            "browser-select" => {
                let rows = arg.split(',').filter_map(|n| n.parse().ok()).collect();
                self.dispatch(AppAction::Browser(BrowserAction::Select(rows)));
            }
            "browser-activate" => {
                if let Ok(row) = arg.parse() {
                    self.dispatch(AppAction::Browser(BrowserAction::Activate(row)));
                }
            }
            "editor" => {
                if self.app.browser().and_then(|b| b.editor()).is_some_and(|e| e.text != arg) {
                    self.dispatch(AppAction::Browser(BrowserAction::EditorChanged(arg.into())));
                }
            }
            "copy-failed" => self.toast(t!("android-copy-failed", error = arg)),
            "offer-image" => self.offer_image(arg),
            "not-an-image" => self.toast(t!("android-not-an-image", file = arg)),
            "background" => self.background(),
            "foreground" => self.foreground = true,
            "visible" => camera::set_off_screen(arg != "true"),
            "turned" => {
                if let Ok(degrees) = arg.parse() {
                    camera::set_turn(degrees);
                }
                // Nothing on screen shows it, and it comes at every tilt.
                return;
            }
            "camera-allowed" => {
                camera::set_permission(arg == "true");
                if arg != "true" {
                    self.toast(t!("android-camera-refused"));
                }
            }
            "toast" => self.events.push(json!({ "do": "toast", "text": arg })),
            _ => {}
        }
        self.notify.wake();
    }

    /// Close a sheet. What a controller shows, the controller closes.
    fn close(&mut self, sheet: &str) {
        match sheet {
            "settings" => self.settings = None,
            "new-machine" => self.wizard = None,
            "prefs" => self.prefs = false,
            "help" => self.help = None,
            "bench" => {
                // A run keeps going until stopped; the sheet waits for it.
                if self.bench.as_ref().is_some_and(|b| b.is_running()) {
                    self.toast(t!("bench-running"));
                } else {
                    self.bench = None;
                }
            }
            "net" => self.dispatch(AppAction::Network(NetworkAction::CloseCheck)),
            "serial" => self.dispatch(AppAction::Serial(SerialAction::Close)),
            "camera" => self.dispatch(AppAction::Camera(CameraAction::Close)),
            "create-disk" => self.dispatch(AppAction::CreateDisk(CreateDiskAction::Close)),
            "browser" => self.dispatch(AppAction::CloseBrowser),
            _ => {}
        }
    }

    /// A button or menu item with this command id was used.
    pub fn command(&mut self, id: &str) {
        self.notify.wake();
        if let Some(page) = HelpPage::from_id(id) {
            self.help = Some(self.doc(page));
            return;
        }
        if id.starts_with("browser.") {
            return self.set(id, Value::Bool(false));
        }
        if id == m::CAPTURE || id == tb::CAPTURE {
            return self.toggle_capture();
        }
        let routed = self.app.command(id);
        self.run(routed.effects);
        match routed.shell {
            None => {}
            // The library's own button, the menus and the window are Compose's.
            Some(
                ShellCommand::ToggleLibrary
                | ShellCommand::FitWindow
                | ShellCommand::CloseWindow
                | ShellCommand::DiscMenu
                | ShellCommand::SavedStates,
            ) => {}
            Some(ShellCommand::About) => self.help = Some(self.doc(HelpPage::About)),
            Some(ShellCommand::Settings) => self.open_settings(None),
            Some(ShellCommand::NewMachine) => self.wizard = Some(Wizard::default()),
            Some(ShellCommand::AppSettings) => self.prefs = true,
            Some(ShellCommand::Benchmark) => {
                let notify = self.notify.clone();
                self.bench.get_or_insert_with(|| BenchController::new(notify));
            }
            Some(ShellCommand::Diagnostics) => self.ask(Effect::Choose(ChoiceSpec {
                purpose: DIAGNOSTICS,
                title: t!("app-name"),
                message: iris_gui_core::controller::debug::diagnostics_text(),
                choices: vec![t!("common-ok"), t!("common-copy")],
                dismiss: 0,
                default: Some(0),
                destructive: Vec::new(),
            })),
        }
    }

    fn doc(&self, page: HelpPage) -> HelpDoc {
        self.app.help(page, &self.version.0, &self.version.1)
    }

    fn open_settings(&mut self, page: Option<&'static str>) {
        let asked = self.settings.as_ref().map_or(0, |s| s.asked) + 1;
        self.settings = Some(Settings { page: page.unwrap_or(pages::GENERAL), asked });
    }

    /// A control reported a new value; the id's prefix says whose it is.
    pub fn set(&mut self, id: &str, value: Value) {
        self.notify.wake();
        if id.starts_with("panel.") {
            self.panel(id, value);
        } else if id.starts_with("prefs.") {
            if let Some(a) = preferences::action_for(id, value) {
                self.dispatch(a);
            }
        } else if id.starts_with("new-machine.") {
            self.wizard_control(id, value);
        } else if id.starts_with("create-disk.") {
            use create_disk::field as f;
            if id == control_id(f::FILE, None, Some(part::BROWSE)) {
                self.dispatch(AppAction::CreateDisk(CreateDiskAction::Pick));
            } else if let Some(field) = known(id, &[f::FORMAT, f::SIZE, f::FILE]) {
                self.dispatch(AppAction::CreateDisk(CreateDiskAction::Set { field, value }));
            }
        } else if id.starts_with("browser.") {
            if let Some(a) = disk_browser::action_for(id, value == Value::Bool(true)) {
                self.dispatch(AppAction::Browser(a));
            }
        } else if self.app.selected().is_some() {
            if let Some(a) = settings_action(&self.app.settings_sections(), id, value) {
                self.dispatch(AppAction::Settings(a));
            }
        }
    }

    fn panel(&mut self, id: &str, value: Value) {
        match (id, value) {
            (id::NET_ADOPT, _) => {
                if let Some(cidr) = self.app.net_check().adopt {
                    self.dispatch(AppAction::Network(NetworkAction::AdoptSubnet(cidr)));
                }
            }
            (id::CAMERA_FLIP, _) => self.dispatch(AppAction::Camera(CameraAction::Flip)),
            (id::SERIAL_INPUT, Value::Text(line)) => self.dispatch(AppAction::Serial(SerialAction::SendLine(line))),
            (id::SERIAL_CLEAR, _) => self.dispatch(AppAction::Serial(SerialAction::Clear)),
            (id::SERIAL_CTRL_C, _) => self.dispatch(AppAction::Serial(SerialAction::SendBytes(vec![3]))),
            (id::CREATE_DISK_CREATE, _) => self.dispatch(AppAction::CreateDisk(CreateDiskAction::Create)),
            (id::CREATE_DISK_CANCEL, _) => self.dispatch(AppAction::CreateDisk(CreateDiskAction::Cancel)),
            (id::BENCH_CPU, Value::Index(i)) => self.bench_action(BenchAction::SetCpu(i)),
            (id::BENCH_QUICK, Value::Bool(b)) => self.bench_action(BenchAction::SetQuick(b)),
            (id::BENCH_START, _) => {
                let running = self.bench.as_ref().is_some_and(|b| b.is_running());
                self.bench_action(if running { BenchAction::Stop } else { BenchAction::Start });
            }
            (id::BENCH_SAVE, _) => self.bench_action(BenchAction::SaveReport),
            _ => {}
        }
    }

    fn bench_action(&mut self, a: BenchAction) {
        let running = self.app.session().is_running();
        if let Some(b) = &mut self.bench {
            let fx = b.apply(a, running);
            self.run(fx);
        }
    }

    fn wizard_control(&mut self, id: &str, value: Value) {
        let Some(w) = &mut self.wizard else { return };
        match id {
            id::WIZARD_BACK => w.step = w.step.saturating_sub(1),
            id::WIZARD_NEXT => {
                if w.spec.can_continue(w.step).is_yes() {
                    w.step += 1;
                }
            }
            wizard::CREATE => {
                if w.spec.can_create().is_yes() {
                    let action = w.spec.create();
                    self.wizard = None;
                    self.dispatch(action);
                }
            }
            _ => {
                let pick = [wizard::DISK, wizard::CDROM].into_iter().find(|f| id == control_id(f, None, Some(part::BROWSE)));
                match pick {
                    Some(f) => {
                        if let Some(e) = w.spec.pick(f) {
                            self.ask(e);
                        }
                    }
                    None => {
                        w.spec.apply(id, value);
                    }
                }
            }
        }
    }

    // ---- Input ---------------------------------------------------------------

    pub fn key(&mut self, key: GuestKey, down: bool, repeat: bool) {
        self.display(DisplayAction::Key { key, down, repeat });
    }

    fn tap(&mut self, key: GuestKey) {
        self.key(key, true, false);
        self.key(key, false, false);
    }

    /// Type `text` as the US keys that make it.
    pub fn type_text(&mut self, text: &str) {
        for c in text.chars() {
            let Some((key, shift)) = crate::keys::for_char(c) else { continue };
            if shift {
                self.key(GuestKey::ShiftLeft, true, false);
            }
            self.tap(key);
            if shift {
                self.key(GuestKey::ShiftLeft, false, false);
            }
        }
    }

    /// The keys bar's modifier: down in the guest until tapped again.
    fn toggle_latch(&mut self, name: &str) {
        let Some((_, key)) = LATCHES.iter().find(|(n, _)| *n == name) else { return };
        let on = !self.latched.contains(key);
        self.latched.retain(|k| k != key);
        if on {
            self.latched.push(*key);
        }
        self.key(*key, on, false);
    }

    /// Give the mouse to the guest, or take it back. The controller captures
    /// only in Capture mode, so the mode goes there for the moment and back
    /// to Follow when the guest lets go (`tick`).
    fn toggle_capture(&mut self) {
        if self.app.display().captured() {
            self.display(DisplayAction::Release);
        } else if self.app.session().is_running() {
            self.display(DisplayAction::SetPointerMode(PointerMode::Capture));
            self.display(DisplayAction::Capture);
            if self.app.display().captured() {
                self.toast(self.app.display().release_hint());
            }
        }
    }

    // ---- Going away and coming back --------------------------------------------

    fn note(&self) -> PathBuf {
        self.data.join(".suspended")
    }

    /// The app left the screen. Android may end it from now on, with no
    /// further word, and a machine left running then would be lost as a
    /// power cut loses it. So it is suspended: its state is saved, it stops,
    /// and a note says which machine, for [`Shell::offer_resume`].
    fn background(&mut self) {
        self.foreground = false;
        if !self.app.session().is_running() {
            return;
        }
        let Some(name) = self.app.selected().map(str::to_string) else { return };
        let _ = std::fs::write(self.note(), name);
        self.dispatch(AppAction::Session(SessionAction::Suspend(SUSPENDED.into())));
    }

    /// Offer to resume a machine that was suspended, once it has stopped.
    fn offer_resume(&mut self) {
        if !self.foreground || self.asking_resume || self.app.session().is_running() || self.app.session().syncing().is_some() {
            return;
        }
        let Ok(name) = std::fs::read_to_string(self.note()) else { return };
        // Not one whose state could not be saved, or was used or discarded since.
        if !self.app.is_suspended(name.trim()) {
            let _ = std::fs::remove_file(self.note());
            return;
        }
        self.asking_resume = true;
        self.ask(Effect::Choose(ChoiceSpec {
            purpose: RESUME,
            title: t!("android-resume-title"),
            message: t!("android-resume-body", name = name.trim()),
            choices: vec![t!("android-resume"), t!("android-resume-later")],
            dismiss: 1,
            default: Some(0),
            destructive: Vec::new(),
        }));
    }

    /// Not now is not never: the machine still resumes when it is started.
    fn resume_answered(&mut self, yes: bool) {
        self.asking_resume = false;
        let name = std::fs::read_to_string(self.note()).unwrap_or_default();
        let _ = std::fs::remove_file(self.note());
        if yes {
            self.dispatch(AppAction::Select(name.trim().to_string()));
            self.dispatch(AppAction::Session(SessionAction::PowerOn));
        }
    }

    // ---- An image from another app ----------------------------------------------

    fn offer_image(&mut self, arg: &str) {
        let Ok(v) = serde_json::from_str::<J>(arg) else { return };
        let Some(path) = v["path"].as_str().map(PathBuf::from) else { return };
        // The latest one shared is the one meant.
        self.questions.retain(|(_, e)| !matches!(e, Effect::Choose(c) if c.purpose == OFFER_MEDIUM || c.purpose == OFFER_MACHINE));
        self.decline_offer();
        let offer = Offer { medium: incoming::medium(&path), path, fresh: v["fresh"] == json!(true), machines: Vec::new(), new_first: false };
        let (known, name) = (offer.medium.is_some(), offer.name());
        self.offer = Some(offer);
        if known {
            return self.offer_machines();
        }
        self.ask(Effect::Choose(ChoiceSpec {
            purpose: OFFER_MEDIUM,
            title: name,
            message: t!("android-image-medium"),
            choices: vec![t!("android-image-hard-disk"), t!("android-image-disc"), t!("common-cancel")],
            dismiss: 2,
            default: None,
            destructive: Vec::new(),
        }));
    }

    /// Ask which machine gets it. While one runs only its CD-ROM drive can
    /// take anything; an image that has nowhere to go now is kept for later.
    fn offer_machines(&mut self) {
        let idle = self.app.can_change_machine().is_yes();
        let drive = self.app.session().is_running() && self.first_cdrom().is_some();
        let Some(o) = &mut self.offer else { return };
        o.machines = if idle {
            self.app.prefs().machines.keys().cloned().collect()
        } else if drive && o.medium == Some(Medium::Disc) {
            self.app.selected().map(str::to_string).into_iter().collect()
        } else {
            let name = o.name();
            self.offer = None;
            return self.toast(t!("android-image-kept", file = name));
        };
        let mut choices = o.machines.clone();
        if idle {
            choices.insert(0, t!("tb-new-machine"));
            o.new_first = true;
        }
        choices.push(t!("common-cancel"));
        let spec = ChoiceSpec {
            purpose: OFFER_MACHINE,
            title: o.name(),
            message: if o.medium == Some(Medium::Disc) { t!("android-image-which-disc") } else { t!("android-image-which-disk") },
            dismiss: choices.len() - 1,
            choices,
            default: None,
            destructive: Vec::new(),
        };
        self.ask(Effect::Choose(spec));
    }

    /// A machine may have been started, or stopped, since the question was put.
    fn offer_answered(&mut self, purpose: &str, index: usize) {
        if purpose == OFFER_MEDIUM {
            let Some(o) = &mut self.offer else { return };
            o.medium = match index {
                0 => Some(Medium::HardDisk),
                1 => Some(Medium::Disc),
                _ => return self.decline_offer(),
            };
            return self.offer_machines();
        }
        let Some(o) = &self.offer else { return };
        let machine = if o.new_first { index.checked_sub(1) } else { Some(index) };
        let new = o.new_first && index == 0;
        let name = machine.and_then(|i| o.machines.get(i)).cloned();
        if !new && name.is_none() {
            return self.decline_offer();
        }
        let Some(o) = self.offer.take() else { return };
        let running_here = self.app.session().is_running() && self.app.selected() == name.as_deref() && o.medium == Some(Medium::Disc);
        if !running_here && !self.app.can_change_machine().is_yes() {
            return self.toast(t!("android-image-kept", file = o.name()));
        }
        match name {
            None => self.offer_to_wizard(&o),
            Some(name) => self.offer_to_machine(&o, name),
        }
    }

    fn offer_to_wizard(&mut self, o: &Offer) {
        let path = Value::Text(o.path.to_string_lossy().into_owned());
        let w = self.wizard.get_or_insert_with(Wizard::default);
        if o.medium == Some(Medium::Disc) {
            w.spec.apply(wizard::ATTACH_CDROM, Value::Bool(true));
            w.spec.apply(wizard::CDROM, path);
        } else {
            w.spec.apply(wizard::DISK, path);
        }
    }

    fn offer_to_machine(&mut self, o: &Offer, name: String) {
        if self.app.selected() != Some(name.as_str()) {
            self.dispatch(AppAction::Select(name.clone()));
            if self.app.selected() != Some(name.as_str()) {
                return;
            }
        }
        let path = o.path.to_string_lossy().into_owned();
        let disc = o.medium == Some(Medium::Disc);
        if let Some(key) = self.first_cdrom().filter(|_| disc) {
            self.dispatch(AppAction::Session(SessionAction::LoadDisc { key, path }));
            return self.toast(t!("android-image-added", file = o.name(), name = name));
        }
        let key = match self.unwritten_disk().filter(|_| !disc) {
            Some(key) => key,
            None => {
                let before = self.disk_keys();
                let kind = if disc { ScsiKind::Cdrom } else { ScsiKind::Disk };
                self.dispatch(AppAction::Settings(SettingsAction::Disk(DiskEdit::Add(kind))));
                // No free place: the controller has said so.
                let Some(key) = self.disk_keys().into_iter().find(|k| !before.contains(k)) else { return };
                key
            }
        };
        self.dispatch(AppAction::Settings(SettingsAction::Disk(DiskEdit::SetPath { key, path })));
        self.toast(t!("android-image-added", file = o.name(), name = name));
        self.open_settings(Some(pages::DISKS));
    }

    fn disk_keys(&self) -> Vec<u8> {
        self.app.config().disks().into_iter().map(|(key, _)| key).collect()
    }

    fn first_cdrom(&self) -> Option<u8> {
        let cfg = self.app.config();
        self.disk_keys().into_iter().filter(|k| cfg.disk(*k).is_some_and(|d| d.is_cdrom())).min()
    }

    /// The blank disk a machine was made with, while nothing is on it: an
    /// image takes its place, so that it is what boots. Its file stays.
    fn unwritten_disk(&self) -> Option<u8> {
        let (cfg, dir) = (self.app.config(), self.app.machine_dir()?);
        let key = self.disk_keys().into_iter().min()?;
        let d = cfg.disk(key)?;
        let given = is_blank_disk(key, d);
        let file = dir.join(&d.path);
        let overlay = dir.join(format!("{}.overlay", d.path));
        (given && !overlay.exists() && incoming::blank(&file)).then_some(key)
    }

    /// Forget the image, and the copy made of it.
    fn decline_offer(&mut self) {
        if let Some(o) = self.offer.take().filter(|o| o.fresh && o.path.starts_with(self.data.join(IMAGES))) {
            let _ = std::fs::remove_file(o.path);
        }
    }

    // ---- Effects and questions -------------------------------------------------

    fn toast(&mut self, text: String) {
        self.events.push(json!({ "do": "toast", "text": text }));
    }

    fn ask(&mut self, e: Effect) {
        self.asked += 1;
        self.questions.push_back((self.asked, e));
    }

    /// Carry out effects: what asks something waits its turn, the rest goes
    /// to Compose as events.
    fn run(&mut self, fx: Vec<Effect>) {
        for e in fx {
            match e {
                Effect::PickFolder(spec) => self.pick_folder(spec),
                Effect::Confirm(_) | Effect::AskText(_) | Effect::Choose(_) | Effect::Alert { .. } | Effect::PickFile(_) => self.ask(e),
                Effect::Toast(t) => self.toast(t),
                Effect::OpenUrl(url) => self.events.push(json!({ "do": "url", "text": url })),
                Effect::OpenPath(p) => self.events.push(json!({ "do": "open", "text": p })),
                Effect::RevealPath(p) => self.events.push(json!({ "do": "reveal", "text": p })),
                Effect::CopyToClipboard(text) => self.events.push(json!({ "do": "copy", "text": text })),
                Effect::OpenSettings(page) => self.open_settings(Some(page)),
                // An Android app is never quit by itself; the system ends it.
                Effect::Quit => {}
            }
        }
    }

    /// Only a folder to copy into a disk is worth picking: anything else
    /// needs a folder with a path, and those are the app's own.
    fn pick_folder(&mut self, spec: PickSpec) {
        if spec.purpose == "browser.import-folder" {
            return self.ask(Effect::PickFolder(spec));
        }
        let folder = if spec.purpose.starts_with("browser.") { EXPORTS } else { SHARED };
        let dir = self.data.join(folder);
        match std::fs::create_dir_all(&dir) {
            Ok(()) => self.toast(t!("android-saves-to", folder = folder)),
            Err(e) => return self.toast(e.to_string()),
        }
        self.route(Answer::Picked { purpose: spec.purpose, paths: vec![dir] });
    }

    /// The folder a file being saved goes in.
    fn save_dir(&self, spec: &PickSpec) -> PathBuf {
        let export = ["browser.", "bench.", "session.screenshot"].iter().any(|p| spec.purpose.starts_with(p));
        match &spec.start_dir {
            Some(d) if !export && d.starts_with(&self.data) => d.clone(),
            _ => self.data.join(if export { EXPORTS } else { IMAGES }),
        }
    }

    /// The question on screen, for Compose.
    fn question(&self) -> J {
        let Some((n, e)) = self.questions.front() else { return J::Null };
        let mut v = match e {
            Effect::Confirm(s) => json!({
                "kind": "choose", "title": s.title, "message": s.message, "choices": [s.confirm_label, t!("common-cancel")],
                "dismiss": 1, "default": 0, "destructive": if s.destructive { vec![0] } else { vec![] },
            }),
            Effect::Choose(s) => json!({
                "kind": "choose", "title": s.title, "message": s.message, "choices": s.choices,
                "dismiss": s.dismiss, "default": s.default, "destructive": s.destructive,
            }),
            Effect::Alert { severity: sev, title, message } => json!({
                "kind": "choose", "title": title, "message": message, "choices": [t!("common-ok")],
                "dismiss": 0, "default": 0, "destructive": [], "severity": severity(sev),
            }),
            Effect::AskText(s) => json!({
                "kind": "text", "title": s.title, "message": s.prompt, "initial": s.initial, "ok": s.ok_label, "error": s.error,
            }),
            Effect::PickFile(s) if s.save => {
                let dir = self.save_dir(s);
                let name = dir.strip_prefix(&self.data).unwrap_or(&dir).to_string_lossy().into_owned();
                json!({
                    "kind": "text", "title": s.title, "message": t!("android-saves-to", folder = name), "initial": s.file_name,
                    "ok": t!("common-save"),
                })
            }
            Effect::PickFile(s) => json!({
                "kind": "files", "title": s.title, "multiple": s.multiple,
                // What goes into a guest's disk is not kept once it is there.
                "keep": !s.purpose.starts_with("browser."),
            }),
            Effect::PickFolder(s) => json!({ "kind": "folder", "title": s.title }),
            _ => return J::Null,
        };
        v["n"] = json!(n);
        v
    }

    /// The question `n` was answered: a choice's index, a text, or the paths
    /// of the files picked; nothing when it was dismissed.
    pub fn answer(&mut self, n: u64, given: Option<&str>) {
        self.notify.wake();
        // An answer to a question no longer on screen (a double tap).
        if self.questions.front().is_none_or(|(at, _)| *at != n) {
            return;
        }
        let Some((_, e)) = self.questions.pop_front() else { return };
        let index = given.and_then(|g| g.parse::<usize>().ok());
        let answer = match e {
            Effect::Confirm(s) => Answer::Confirmed { purpose: s.purpose, yes: index == Some(0) },
            Effect::Choose(s) => Answer::Chose { purpose: s.purpose, index: index.filter(|i| *i < s.choices.len()).unwrap_or(s.dismiss) },
            Effect::AskText(s) => match given.map(|text| (text, s.validate(text))) {
                None => Answer::Text { purpose: s.purpose, text: None },
                Some((text, Ok(()))) => Answer::Text { purpose: s.purpose, text: Some(text.trim().into()) },
                // Refused: ask again, saying why, with what was typed.
                Some((text, Err(why))) => {
                    self.asked += 1;
                    let again = TextSpec { initial: text.into(), error: Some(why), ..s };
                    return self.questions.push_front((self.asked, Effect::AskText(again)));
                }
            },
            Effect::PickFile(s) if s.save => match given.map(|name| self.save_path(&s, name)) {
                None => Answer::Picked { purpose: s.purpose, paths: Vec::new() },
                Some(Ok(path)) => Answer::Picked { purpose: s.purpose, paths: vec![path] },
                Some(Err(why)) => {
                    self.toast(why);
                    self.asked += 1;
                    return self.questions.push_front((self.asked, Effect::PickFile(s)));
                }
            },
            Effect::PickFile(s) | Effect::PickFolder(s) => {
                let paths = given.and_then(|g| serde_json::from_str::<Vec<PathBuf>>(g).ok()).unwrap_or_default();
                Answer::Picked { purpose: s.purpose, paths }
            }
            _ => return,
        };
        self.route(answer);
    }

    fn save_path(&self, spec: &PickSpec, name: &str) -> Result<PathBuf, String> {
        let name = name.trim();
        if name.is_empty() || name.contains('/') || name.starts_with("..") {
            return Err(t!("android-file-name-bad"));
        }
        let dir = self.save_dir(spec);
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let path = dir.join(name);
        if path.exists() {
            return Err(t!("android-file-exists"));
        }
        Ok(path)
    }

    /// Hand an answer to the controller that asked.
    fn route(&mut self, a: Answer) {
        let purpose = a.purpose();
        if purpose == RESUME {
            self.resume_answered(matches!(a, Answer::Chose { index: 0, .. }));
        } else if purpose == OFFER_MEDIUM || purpose == OFFER_MACHINE {
            if let Answer::Chose { index, .. } = a {
                self.offer_answered(purpose, index);
            }
        } else if purpose == DIAGNOSTICS {
            if let Answer::Chose { index: 1, .. } = a {
                self.run(vec![Effect::CopyToClipboard(iris_gui_core::controller::debug::diagnostics_text())]);
            }
        } else if purpose == new_machine::PICK_DISK || purpose == new_machine::PICK_CDROM {
            if let Some(w) = &mut self.wizard {
                w.spec.picked(&a);
            }
        } else if purpose == create_disk::PICK {
            self.dispatch(AppAction::CreateDisk(CreateDiskAction::Answer(a)));
        } else if purpose.starts_with("bench.") {
            self.bench_action(BenchAction::Answer(a));
        } else {
            self.dispatch(AppAction::Answer(a));
        }
    }

    // ---- What Compose shows ----------------------------------------------------

    /// Let the controllers work, then return the sections that changed. The
    /// object also has `due`, the milliseconds until another tick is wanted.
    pub fn tick(&mut self) -> String {
        let fx = self.app.tick();
        self.run(fx);
        self.follow();
        let _ = self.app.take_session_events();
        if let Some(b) = &mut self.bench {
            b.tick();
        }
        self.offer_resume();
        if camera::take_permission_wanted() {
            self.events.push(json!({ "do": "camera", "text": "" }));
        }

        let mut out = Vec::new();
        self.send(&mut out, "strings", strings());
        let v = self.main();
        self.send(&mut out, "main", v);
        let v = self.library();
        self.send(&mut out, "library", v);
        let v = self.status();
        self.send(&mut out, "status", v);
        let v = if self.busy() { J::Null } else { self.overview() };
        self.send(&mut out, "overview", v);
        let v = self.settings_sheet();
        self.send(&mut out, "settings", v);
        let v = self.wizard_sheet();
        self.send(&mut out, "new-machine", v);
        let v = self.prefs_sheet();
        self.send(&mut out, "prefs", v);
        let v = self.create_disk_sheet();
        self.send(&mut out, "create-disk", v);
        let v = self.net_sheet();
        self.send(&mut out, "net", v);
        let v = self.serial_sheet();
        self.send(&mut out, "serial", v);
        let v = self.camera_sheet();
        self.send(&mut out, "camera", v);
        let v = self.bench_sheet();
        self.send(&mut out, "bench", v);
        let v = self.help.as_ref().map_or(J::Null, help_doc);
        self.send(&mut out, "help", v);
        let v = self.app.browser().map_or(J::Null, browser);
        self.send(&mut out, "browser", v);
        let v = self.question();
        self.send(&mut out, "question", v);
        if !self.events.is_empty() {
            out.push(format!("\"events\":{}", J::from(std::mem::take(&mut self.events))));
        }
        let bench = self.bench.as_ref().is_some_and(|b| b.is_running()).then(|| Duration::from_secs(1));
        // The preview's status; its picture is asked for by the frame.
        let camera = self.app.camera().is_open().then(|| Duration::from_millis(250));
        if let Some(d) = [self.app.wake_due_in(), bench, camera].into_iter().flatten().min() {
            out.push(format!("\"due\":{}", d.as_millis() + 50));
        }
        format!("{{{}}}", out.join(","))
    }

    /// The camera test's next picture: its width, its height, then its pixels
    /// as Android's colours. `None` when there is no new one.
    pub fn camera_picture(&mut self) -> Option<Vec<i32>> {
        let (w, h, rgba) = self.app.camera().take_new_frame(&mut self.camera_seq)?;
        let pixels = rgba.chunks_exact(4).map(|p| i32::from_be_bytes([0xff, p[0], p[1], p[2]]));
        Some([w as i32, h as i32].into_iter().chain(pixels).collect())
    }

    /// Send everything again: Compose was started afresh.
    pub fn forget_sent(&mut self) {
        self.sent.clear();
        self.notify.wake();
    }

    fn send(&mut self, out: &mut Vec<String>, name: &'static str, v: J) {
        let text = v.to_string();
        if self.sent.get(name) != Some(&text) {
            out.push(format!("\"{name}\":{text}"));
            self.sent.insert(name, text);
        }
    }

    /// Running, or about to: the guest's screen shows, not the summary.
    fn busy(&self) -> bool {
        self.app.session().is_running() || self.app.session().run_state() == RunState::Starting
    }

    fn main(&self) -> J {
        let app = &self.app;
        let running = self.busy();
        let keys = KeyMap::default();
        let bar: Vec<J> = app
            .toolbar_layout()
            .into_iter()
            .filter(|id| !matches!(*id, tb::SHOW_LIBRARY | tb::TITLE | tb::GAP))
            // A state is no use later unless it holds the disks too.
            .filter(|id| *id != tb::SAVE_STATE || app.states_hold_disks())
            .filter_map(|id| {
                let mut tip = commands::tip(id, &keys)?;
                if id == tb::POWER_ON {
                    tip.tooltip = app.power_on_label();
                }
                let mut v = with_enabled(json!({ "id": id, "label": tip.tooltip, "icon": icon(tip.icon) }), &app.command_enabled(id));
                let mut menu: Vec<J> = commands::toolbar_menu(id).iter().map(|e| enabled(app, &e.id, e.label.clone())).collect();
                if let Some(held) = commands::held(id) {
                    // A tap runs it and a long press the forced version, so it needs no menu.
                    v["held"] = json!(held);
                } else if !menu.is_empty() {
                    // A tap opens the menu, so the button's own action is in it too.
                    if id == tb::RESTART {
                        menu.insert(0, v.clone());
                    }
                    v["menu"] = json!(menu);
                }
                Some(v)
            })
            .collect();
        let latched: Vec<&str> = LATCHES.iter().filter(|(_, k)| self.latched.contains(k)).map(|(n, _)| *n).collect();
        json!({
            "title": app.selected().map(str::to_string).unwrap_or_else(|| t!("app-name")),
            "running": running,
            "fullScreen": running && app.display().fullscreen(),
            "captured": running && app.display().captured(),
            "canCapture": self.mouse,
            "camera": camera::in_use(),
            "dual": running && app.session().dual_head(),
            "overlay": app.display_overlay(),
            "latches": LATCHES.iter().map(|(n, _)| *n).collect::<Vec<_>>(),
            "latched": latched,
            "toolbar": bar,
        })
    }

    fn library(&self) -> J {
        self.app
            .library()
            .into_iter()
            .map(|g| {
                let rows: Vec<J> = g
                    .rows
                    .iter()
                    .map(|r| {
                        json!({
                            "name": r.name, "subtitle": r.subtitle, "icon": machine_icon(r.icon), "selected": r.selected,
                            "running": r.dot == Some(RowDot::Running),
                            "problem": match &r.dot { Some(RowDot::Problem(p)) => Some(p), _ => None },
                        })
                    })
                    .collect();
                let folder = match &g.key {
                    GroupKey::Folder(f) => Some(f),
                    GroupKey::Family(_) => None,
                };
                json!({ "title": g.title, "folder": folder, "collapsed": g.collapsed, "rows": rows })
            })
            .collect()
    }

    fn status(&self) -> J {
        let bar = self.app.status_bar();
        let mut parts: Vec<String> = Vec::new();
        // Running with nothing to add goes without saying.
        if bar.run_state != RunState::Running || bar.run_label != t!("status-running") {
            parts.push(bar.run_label.clone());
        }
        parts.extend(bar.cpu_pending.clone());
        if bar.unsaved {
            parts.push("\u{2022}".into());
        }
        parts.extend(bar.mips.clone());
        let lights: Vec<J> = bar
            .lights
            .iter()
            .map(|l| {
                let state = match l.state {
                    LightState::Off => "off",
                    LightState::Idle => "idle",
                    LightState::Reading | LightState::Active => "active",
                    LightState::Writing => "writing",
                    LightState::Fault => "fault",
                };
                let menu = matches!(l.target, LightTarget::Disk { .. } | LightTarget::CdRom { .. });
                json!({ "id": l.id, "icon": icon(l.icon), "state": state, "label": l.tooltip, "badge": l.badge, "menu": menu })
            })
            .collect();
        // A disk conversion, or the disks syncing after a stop.
        let job = if let Some(j) = self.app.conversion() {
            let f = j.progress.fraction().unwrap_or(0.0);
            json!({
                "text": format!("{}  {:.0}%", j.label, f * 100.0), "fraction": f,
                "cancel": (j.can_cancel && !j.cancel_requested).then_some(iris_gui_core::controller::convert::CANCEL_ID),
            })
        } else if let Some(p) = self.app.session().syncing() {
            let mut text = format!("{:.0}%", p.overall() * 100.0);
            if p.total > 1 {
                text = format!("{text}  {}", t!("modal-sync-disk", disk = (p.disk + 1).min(p.total), total = p.total));
            }
            json!({ "text": text, "fraction": p.overall() })
        } else {
            J::Null
        };
        json!({ "text": parts.join("   "), "lights": lights, "job": job })
    }

    fn overview(&self) -> J {
        let Some(o) = self.app.overview() else { return J::Null };
        let rows: Vec<J> = o
            .rows
            .iter()
            .map(|r| {
                let key = match &r.target {
                    Some(LightTarget::Disk { key } | LightTarget::CdRom { key }) => Some(*key),
                    _ => None,
                };
                let mut buttons = Vec::new();
                if let Some(key) = key.filter(|_| r.browsable) {
                    buttons.push(enabled(&self.app, &item::id(item::BROWSE_DISK, key), t!("ov-browse")));
                }
                if let Some(key) = key.filter(|_| r.convertible) {
                    buttons.push(enabled(&self.app, &item::id(item::CONVERT_DISK, key), t!("ov-convert")));
                    buttons.push(enabled(&self.app, &item::id(item::DECLINE_CONVERT, key), t!("convert-keep")));
                }
                json!({ "icon": icon(r.icon), "label": r.label, "value": r.value, "note": r.note, "buttons": buttons })
            })
            .collect();
        let states: Vec<J> = o
            .states
            .iter()
            .map(|s| {
                json!({
                    "name": state_title(&s.name), "saved": s.saved, "size": human(s.bytes), "picture": picture(s.picture.as_ref()),
                    "buttons": state_buttons(&self.app, &s.name),
                })
            })
            .collect();
        json!({
            "name": o.name, "icon": machine_icon(o.icon), "spec": o.spec, "state": o.state,
            "warnings": o.warnings.iter().map(|(s, t)| json!({ "level": severity(s), "text": t })).collect::<Vec<_>>(),
            "rows": rows, "states": states, "preview": picture(o.preview.as_ref()),
            "start": enabled(&self.app, tb::POWER_ON, self.app.power_on_label()),
            // Shown for what there is, and where a new one is of use.
            "showStates": !o.states.is_empty() || self.app.states_hold_disks(),
            "settings": enabled(&self.app, tb::MACHINE_SETTINGS, t!("ov-edit-settings")),
        })
    }

    fn settings_sheet(&self) -> J {
        let Some(s) = &self.settings else { return J::Null };
        let name = self.app.selected();
        let sections: Vec<J> = match name {
            Some(_) => self.app.settings_sections().iter().map(section).collect(),
            None => Vec::new(),
        };
        json!({
            "title": name.map_or_else(|| t!("tb-settings"), |n| t!("settings-window-title", name = n)),
            "empty": t!("settings-no-machine"), "page": s.page, "asked": s.asked, "sections": sections,
        })
    }

    fn wizard_sheet(&mut self) -> J {
        let Some(w) = &mut self.wizard else { return J::Null };
        let steps = w.spec.steps();
        let last = steps.len().saturating_sub(1);
        w.step = w.step.min(last);
        let Some((title, list)) = steps.get(w.step) else { return J::Null };
        let (next, label, allowed) = if w.step == last {
            (wizard::CREATE, t!("dialog-new-machine-create"), w.spec.can_create())
        } else {
            (id::WIZARD_NEXT, t!("wizard-continue"), w.spec.can_continue(w.step))
        };
        json!({
            "title": t!("dialog-new-machine-title"), "step": w.step,
            "heading": format!("{} \u{2014} {title}", t!("wizard-step-of", n = w.step + 1, total = steps.len())),
            "icon": (w.step == 0).then(|| machine_icon(iris_gui_core::controller::profile::traits(w.spec.profile).icon)),
            "fields": if w.step == last { json!([]) } else { fields(list) },
            "summary": if w.step == last { json!(w.spec.summary()) } else { json!([]) },
            "back": (w.step > 0).then(|| json!({ "id": id::WIZARD_BACK, "label": t!("wizard-back") })),
            "next": with_enabled(json!({ "id": next, "label": label }), &allowed),
        })
    }

    fn prefs_sheet(&self) -> J {
        if !self.prefs {
            return J::Null;
        }
        let groups: Vec<J> = preferences::tabs(self.app.prefs())
            .iter()
            .map(|t| json!({ "title": t.title, "fields": fields(&t.fields) }))
            .collect();
        json!({ "title": t!("prefs-window-title"), "groups": groups })
    }

    fn camera_sheet(&self) -> J {
        let Some((text, error)) = self.app.camera().status() else { return J::Null };
        json!({
            "title": t!("window-camera-title"), "status": text, "error": error,
            "flip": { "id": id::CAMERA_FLIP, "label": t!("window-camera-flip"), "enabled": true },
        })
    }

    fn create_disk_sheet(&self) -> J {
        let Some(c) = self.app.create_disk() else { return J::Null };
        let job = c.job().map(|j| json!({ "text": j.label, "fraction": j.progress.fraction() }));
        json!({
            "title": format!("{} \u{2014} {}", t!("create-disk-title"), c.name), "fields": fields(&c.fields()), "job": job,
            "create": with_enabled(json!({ "id": id::CREATE_DISK_CREATE, "label": t!("create-disk-create") }), &c.can_create()),
            "cancel": id::CREATE_DISK_CANCEL,
        })
    }

    fn net_sheet(&self) -> J {
        if !self.app.network().check_open() {
            return J::Null;
        }
        let check = self.app.net_check();
        let lines: Vec<J> = check
            .lines
            .iter()
            .map(|l| match l {
                CheckLine::Good(t) => line("good", t),
                CheckLine::Bad(t) => line("bad", t),
                CheckLine::Text(t) => line("text", t),
                CheckLine::Weak(t) => line("weak", t),
                CheckLine::Strong(t) => line("strong", t),
                CheckLine::Code(t) => line("code", t),
            })
            .collect();
        let adopt = check
            .adopt
            .as_ref()
            .map(|c| json!({ "id": id::NET_ADOPT, "label": t!("window-net-use-guest-subnet", network = c.as_str()) }));
        json!({ "title": t!("window-net-title"), "lines": lines, "adopt": adopt })
    }

    fn serial_sheet(&self) -> J {
        let Some(v) = self.app.serial().is_open().then(|| self.app.serial().view()).flatten() else { return J::Null };
        let mut from = v.text.len().saturating_sub(CONSOLE_TAIL);
        while !v.text.is_char_boundary(from) {
            from += 1;
        }
        json!({
            "title": t!("window-serial-title"), "text": &v.text[from..], "status": v.status, "error": v.error,
            "hint": t!("window-serial-input-hint"), "input": id::SERIAL_INPUT, "clear": id::SERIAL_CLEAR,
            "clearLabel": t!("window-serial-clear"), "interrupt": id::SERIAL_CTRL_C,
        })
    }

    fn bench_sheet(&mut self) -> J {
        let machine_running = self.app.session().is_running();
        let Some(b) = &mut self.bench else { return J::Null };
        let running = b.is_running();
        let can = b.can_start(machine_running);
        let (cpus, cpu) = b.cpus();
        let words = match (b.progress(), b.last(), &can) {
            (Some(p), _, _) => format!("{}   {}", p.line, p.time),
            // Why Start is greyed out.
            (None, _, Enabled::No(why)) if !running => why.clone(),
            (None, Some(Ok(_)), _) => String::new(),
            (None, Some(Err(e)), _) => t!("bench-failed", error = e.as_str()),
            (None, None, _) => t!("bench-run-tip", secs = if b.quick() { 35 } else { 60 }),
        };
        let progress = b.progress().map(|p| p.fraction);
        let saved = !running && matches!(b.last(), Some(Ok(_)));
        let results = if running { None } else { b.results() };
        let results = results.map(|r| {
            let table = |rows: &[ResultRow]| -> Vec<J> {
                rows.iter().map(|r| json!({ "label": r.label, "value": r.value, "note": r.note })).collect()
            };
            json!({
                "headline": table(&r.headline), "categories": table(&r.categories), "caveats": r.caveats, "machine": table(&r.machine),
                "categoriesTitle": t!("bench-results"), "machineTitle": t!("bench-machine"),
            })
        });
        let start = if running { t!("bench-stop") } else { t!("android-bench-run") };
        json!({
            "title": t!("bench-heading"),
            "fields": [
                field(&Field { id: id::BENCH_CPU, label: t!("config-processor"), help: Some(t!("bench-cpu-tip")),
                    kind: FieldKind::Choice { options: cpus, selected: cpu }, enabled: Enabled::when(!running, String::new) }),
                field(&Field { id: id::BENCH_QUICK, label: t!("bench-quick"), help: Some(t!("bench-quick-tip")),
                    kind: FieldKind::Toggle(b.quick()), enabled: Enabled::when(!running, String::new) }),
            ],
            "start": { "id": id::BENCH_START, "label": start, "enabled": running || can.is_yes() },
            "save": { "id": id::BENCH_SAVE, "label": t!("bench-save-report"), "enabled": saved },
            "words": words, "progress": progress, "results": results,
            "detailsTitle": t!("bench-details"), "text": b.lines().join("\n"),
        })
    }

    // ---- Menus, asked for when they open ---------------------------------------

    /// The entries of menu `which` as they are now.
    pub fn menu(&self, which: &str) -> String {
        let (kind, arg) = which.split_once(':').unwrap_or((which, ""));
        let list = match kind {
            "more" => self.more(),
            "disc" => self.app.disk_menu().iter().filter(|g| g.icon == Icon::CdRom).map(json::group).collect(),
            "light" => self.app.light_menu(arg).map(|g| g.entries.iter().map(entry).collect()).unwrap_or_default(),
            "machine" => self.machine_menu(arg),
            _ => Vec::new(),
        };
        J::from(list).to_string()
    }

    fn machine_menu(&self, name: &str) -> Vec<J> {
        let mut out = Vec::new();
        for part in self.app.machine_menu(name) {
            if !out.is_empty() {
                out.push(rule());
            }
            for mut e in part {
                if e.id == item::on_machine(name, m::SHOW_IN_FINDER) {
                    e.label = t!("android-show-in-files");
                }
                out.push(entry(&e));
            }
        }
        out
    }

    /// Everything the Mac's menu bar has that a tablet can do, by menu.
    fn more(&self) -> Vec<J> {
        let e = |id: &str, label: String| enabled(&self.app, id, label);
        let states: Vec<J> = self
            .app
            .saved_states()
            .iter()
            .filter(|s| s.name != SUSPENDED)
            .map(|s| submenu(&s.name, state_buttons(&self.app, &s.name)))
            .collect();
        let mut entries = vec![
            e(tb::POWER_ON, self.app.power_on_label()),
            e(tb::SHUT_DOWN_GUEST, t!("tb-shut-down")),
            e(tb::POWER_OFF, t!("tb-power-off")),
            e(tb::RESTART, t!("tb-restart")),
            e(tb::RESET, t!("tb-reset")),
            rule(),
        ];
        if self.app.states_hold_disks() {
            entries.push(e(tb::SAVE_STATE, t!("tb-save-state")));
        }
        if !states.is_empty() {
            entries.push(submenu(&t!("tb-saved-states"), states));
        }
        entries.extend([
            e(tb::SCREENSHOT, t!("tb-screenshot")),
            rule(),
            submenu(
                &t!("mb-send-key"),
                vec![e(m::SEND_F11, "F11".into()), e(m::SEND_CAD, "Ctrl+Alt+Del".into()), e(m::SEND_ESC, "Esc".into())],
            ),
            e(tb::MACHINE_SETTINGS, t!("tb-settings")),
        ]);
        let machine = submenu(&t!("mb-machine"), entries);
        let devices = submenu(&t!("mb-devices"), self.app.disk_menu().iter().map(json::group).collect());
        let size = self.app.display_size_item();
        let mut view: Vec<J> =
            [(m::VIEW_ACTUAL, t!("prefs-display-actual")), (m::VIEW_FIT, t!("mb-view-fit")), (m::VIEW_STRETCH, t!("mb-view-stretch"))]
                .into_iter()
                .map(|(id, label)| {
                    let mut v = e(id, label);
                    v["checked"] = json!(size == id);
                    v
                })
                .collect();
        view.extend([rule(), e(tb::FULL_SCREEN, t!("tb-full-screen")), e(tb::SERIAL_CONSOLE, t!("tb-serial-console"))]);
        let file = submenu(
            &t!("mb-file"),
            vec![
                e(m::NEW_MACHINE, t!("mb-new-machine")),
                e(m::NEW_FOLDER, t!("mb-new-folder")),
                rule(),
                e(m::DUPLICATE, t!("mb-duplicate")),
                e(m::RENAME, t!("mb-rename")),
                e(m::DELETE, t!("mb-delete")),
                rule(),
                e(m::SHOW_IN_FINDER, t!("android-show-in-files")),
                e(m::SYNC_DISKS, t!("mb-sync-disks")),
            ],
        );
        let tools = submenu(
            &t!("mb-tools"),
            vec![
                e(m::CHECK_NETWORK, t!("mb-check-network")),
                e(m::CAMERA_TEST, t!("mb-camera-test")),
                e(m::BENCHMARK, t!("mb-benchmark")),
                e(m::DIAGNOSTICS, t!("mb-diagnostics")),
                rule(),
                e(m::RESET_NVRAM, t!("mb-reset-nvram")),
                e(m::SET_MAC, t!("mb-set-mac")),
            ],
        );
        let mut help = vec![e(m::GUIDE, t!("mb-guide"))];
        help.extend(HelpPage::all().into_iter().map(|p| e(p.id(), p.menu_title())));
        help.push(e(m::REPORT_ISSUE, t!("mb-report-issue")));
        vec![
            machine,
            devices,
            submenu(&t!("mb-view"), view),
            file,
            tools,
            rule(),
            e(m::APP_SETTINGS, t!("mb-app-settings")),
            e(m::ABOUT, t!("mb-about", name = t!("app-name"))),
            submenu(&t!("mb-help"), help),
        ]
    }
}

/// The modifiers the keys bar latches: held down in the guest from one tap
/// to the next.
const LATCHES: [(&str, GuestKey); 3] = [
    ("Ctrl", GuestKey::ControlLeft),
    ("Alt", GuestKey::AltLeft),
    ("Shift", GuestKey::ShiftLeft),
];

/// The settings action a control's report means, given the forms it is on.
fn settings_action(sections: &[Section], id: &str, value: Value) -> Option<settings::SettingsAction> {
    let mut disk_keys: Vec<u8> = Vec::new();
    let mut forwards: Vec<ForwardRow> = Vec::new();
    let mut sizes: Vec<u32> = Vec::new();
    for f in sections.iter().flat_map(|s| s.fields.iter()) {
        match &f.kind {
            FieldKind::DiskTable(rows) => disk_keys = rows.iter().map(|r| r.key).collect(),
            FieldKind::PortForwardTable(rows) => forwards = rows.clone(),
            FieldKind::BankGrid { sizes: s, .. } => sizes = s.clone(),
            _ => {}
        }
    }
    if let Some(slot) = id.strip_suffix(json::CLEAR_DISC) {
        return settings::action_for(slot, Value::Text(String::new()), &disk_keys, &forwards);
    }
    let value = match value {
        // A bank's choice lists the sizes; the action takes megabytes.
        Value::Index(i) if id.starts_with(&format!("{}/", fid::BANKS)) => Value::Number(*sizes.get(i)? as f64),
        v => v,
    };
    settings::action_for(id, value, &disk_keys, &forwards)
}

fn section(s: &Section) -> J {
    json!({ "id": s.id, "title": s.title, "summary": s.summary, "icon": icon(s.icon), "fields": fields(&s.fields) })
}

fn help_doc(d: &HelpDoc) -> J {
    let lines: Vec<J> = d
        .lines
        .iter()
        .map(|l| match l {
            Line::Heading(t) => line("heading", t),
            Line::Strong(t) => line("strong", t),
            Line::Text(t) => line("text", t),
            Line::Weak(t) => line("weak", t),
            Line::Warn(t) => line("warning", t),
            Line::Error(t) => line("bad", t),
            Line::Code(t) => line("code", t),
            Line::Link { label, url } => json!({ "kind": "link", "text": label, "url": url }),
            Line::Rule => line("rule", ""),
        })
        .collect();
    json!({ "title": d.title, "lines": lines })
}

fn browser(b: &DiskBrowserController) -> J {
    use disk_browser::ids;
    let tools: Vec<J> = disk_browser::tools()
        .into_iter()
        .map(|t| match t {
            Some(t) => with_enabled(json!({ "id": t.id, "label": t.label, "icon": icon(t.icon) }), &b.enabled(&t.action)),
            None => rule(),
        })
        .collect();
    let chosen = b.selected_partition();
    let parts = b.partitions();
    let part_title = chosen.and_then(|i| parts.get(i)).map_or_else(|| t!("android-browser-choose-partition"), |p| p.name.clone());
    let parts: Vec<J> = parts
        .iter()
        .enumerate()
        .map(|(i, p)| {
            json!({
                "id": format!("{}{i}", ids::PART), "label": p.name, "detail": p.detail, "enabled": p.browsable, "checked": chosen == Some(i),
            })
        })
        .collect();
    let path: Vec<J> = b
        .path()
        .iter()
        .enumerate()
        .filter(|(_, n)| !n.is_empty())
        .map(|(depth, n)| json!({ "id": format!("{}{depth}", ids::PATH), "label": n }))
        .collect();
    let rows: Vec<J> = b
        .rows()
        .iter()
        .map(|r| {
            let owner = if r.owner.is_empty() || r.group.is_empty() {
                format!("{}{}", r.owner, r.group)
            } else {
                format!("{}:{}", r.owner, r.group)
            };
            let words = [r.size.as_str(), r.mode.as_str(), owner.as_str(), r.date.as_str()];
            let detail = words.iter().filter(|s| !s.is_empty()).copied().collect::<Vec<_>>().join("   ");
            json!({ "name": r.name, "icon": icon(r.icon), "folder": r.is_dir, "detail": detail })
        })
        .collect();
    let job = b.job().filter(|j| j.is_running()).map(|j| {
        json!({
            "text": if j.phase.is_empty() { j.label.clone() } else { format!("{}: {}", j.label, j.phase) },
            "fraction": j.progress.fraction(), "cancel": (j.can_cancel && !j.cancel_requested).then_some(ids::CANCEL),
        })
    });
    let offer = |a: BrowserAction, id: &str, label: String| b.enabled(&a).is_yes().then(|| json!({ "id": id, "label": label }));
    let offers: Vec<J> = [
        offer(BrowserAction::EditAnyway, ids::EDIT_ANYWAY, t!("browser-edit-anyway")),
        offer(BrowserAction::ReplayLog, ids::REPLAY_LOG, t!("browser-replay")),
    ]
    .into_iter()
    .flatten()
    .collect();
    let editor = b.editor().map(|e| {
        let mut info = e.line_endings.to_string();
        if e.read_only {
            info = format!("{info}   {}", t!("browser-editor-read-only"));
        }
        json!({
            "name": e.name, "text": e.text, "info": info, "readOnly": e.read_only,
            "save": { "id": ids::EDITOR_SAVE, "label": t!("browser-editor-save"), "enabled": !e.read_only },
            "close": { "id": ids::EDITOR_CLOSE, "label": t!("browser-editor-close") },
        })
    });
    json!({
        "title": b.title(), "error": b.error(), "partitions": parts, "partition": part_title, "path": path, "tools": tools,
        "endings": { "id": ids::UNIX_LINE_ENDINGS, "label": t!("browser-unix-line-endings"), "on": b.unix_line_endings() },
        "notice": b.read_only_reason(), "offers": offers, "rows": rows, "selection": b.selection(),
        "empty": chosen.is_some().then(|| t!("browser-empty")), "job": job, "editor": editor,
    })
}

/// What can be done with a saved state. A suspended machine resumes with the
/// button that starts it, so that state can only be discarded here.
fn state_buttons(app: &AppController, name: &str) -> Vec<J> {
    let discard = enabled(app, &item::id(item::DELETE_STATE, name), t!("session-discard-ok"));
    if name == SUSPENDED {
        return vec![discard];
    }
    vec![
        enabled(app, &item::id(item::RESTORE_STATE, name), t!("ov-restore")),
        enabled(app, &item::id(item::RENAME_STATE, name), t!("ov-rename")),
        enabled(app, &item::id(item::DELETE_STATE, name), t!("ov-delete")),
    ]
}

/// The words Compose draws on its own account, by id.
fn strings() -> J {
    // Not all in one `json!`: the macro would recurse too deep.
    let words = [
        ("android-actual-size", t!("android-actual-size")),
        ("android-exit-full-screen", t!("android-exit-full-screen")),
        ("android-keyboard", t!("android-keyboard")),
        ("android-library", t!("android-library")),
        ("android-more", t!("android-more")),
        ("android-no-app", t!("android-no-app")),
        ("android-no-machine", t!("android-no-machine")),
        ("android-suspending", t!("android-suspending")),
        ("android-copying", t!("android-copying")),
        ("android-remove-disk", t!("android-remove-disk")),
        ("common-apply", t!("common-apply")),
        ("common-cancel", t!("common-cancel")),
        ("common-close", t!("common-close")),
        ("config-remove", t!("config-remove")),
        ("mb-delete", t!("mb-delete")),
        ("mb-new-folder", t!("mb-new-folder")),
        ("mb-rename", t!("mb-rename")),
        ("ov-details", t!("ov-details")),
        ("ov-no-states", t!("ov-no-states")),
        ("ov-saved-states", t!("ov-saved-states")),
        ("tb-capture", t!("tb-capture")),
        ("tb-new-machine", t!("tb-new-machine")),
    ];
    J::Object(words.into_iter().map(|(id, text)| (id.to_string(), J::from(text))).collect::<Map<_, _>>())
}

/// A value as Compose reports it: a letter for its kind, then its text.
pub fn value(kind: &str, text: &str) -> Option<Value> {
    Some(match kind {
        "i" => Value::Index(text.parse().ok()?),
        "b" => Value::Bool(text == "true"),
        "n" => Value::Number(text.trim().replace(',', ".").parse().ok()?),
        "t" => Value::Text(text.to_string()),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use iris_gui_core::controller::NoWake;

    /// One shell over a library of its own. The library's folder is the
    /// whole process's, so everything is tried in one test.
    fn sections(s: &mut Shell) -> J {
        serde_json::from_str(&s.tick()).expect("a tick is JSON")
    }

    fn question(v: &J) -> u64 {
        v["question"]["n"].as_u64().unwrap_or_else(|| panic!("a question in {v}"))
    }

    #[test]
    fn a_tick_sends_what_changed_and_reports_come_back_by_id() {
        let dir = std::env::temp_dir().join(format!("iris-android-shell-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut s = Shell::new(&dir, Arc::new(NoWake), ("1.0", "abc"));

        // Everything at first, the first run's wizard too, then nothing until
        // something changes. A wizard closed does not come back when the
        // window is made anew.
        let first = sections(&mut s);
        assert_eq!(first["new-machine"]["step"], json!(0), "{first}");
        s.act("close", "new-machine");
        s.forget_sent();
        assert_eq!(sections(&mut s)["new-machine"], J::Null);
        assert_eq!(first["main"]["running"], json!(false));
        assert!(first["strings"]["common-cancel"].is_string());
        let still = sections(&mut s);
        assert!(still.get("main").is_none() && still.get("library").is_none(), "{still}");
        s.forget_sent();
        assert!(sections(&mut s).get("main").is_some());

        // The wizard makes a machine.
        s.command(m::NEW_MACHINE);
        let v = sections(&mut s);
        assert_eq!(v["new-machine"]["step"], json!(0), "{v}");
        for _ in 0..10 {
            s.set(wizard::NAME, Value::Text("Tablet".into()));
            s.set(id::WIZARD_NEXT, Value::Bool(true));
        }
        let v = sections(&mut s);
        assert_eq!(v["new-machine"]["next"]["id"], json!(wizard::CREATE));
        s.set(wizard::CREATE, Value::Bool(true));
        let v = sections(&mut s);
        assert_eq!(v["new-machine"], J::Null);
        assert_eq!(v["main"]["title"], json!("Tablet"), "{v}");
        assert!(v["library"].to_string().contains("Tablet"));
        assert_eq!(v["overview"]["name"], json!("Tablet"));

        // Its settings: every field drawn, and a report changes the machine.
        s.command(tb::MACHINE_SETTINGS);
        let v = sections(&mut s);
        let shown = v["settings"]["sections"].as_array().unwrap();
        assert!(shown.len() > 3);
        for f in shown.iter().flat_map(|x| x["fields"].as_array().unwrap()) {
            assert!(f["kind"].is_string() && f["enabled"].is_boolean(), "{f}");
        }
        let disks = |v: &J| {
            let all = v["settings"]["sections"].as_array().unwrap().clone();
            let page = all.into_iter().find(|x| x["id"] == json!(pages::DISKS)).unwrap();
            page["fields"].as_array().unwrap().iter().find(|f| f["kind"] == json!("cards")).unwrap().clone()
        };
        let table = disks(&v);
        let before = table["cards"].as_array().unwrap().len();
        s.set(table["add"][1]["id"].as_str().unwrap(), Value::Bool(true));
        let table = disks(&sections(&mut s));
        assert_eq!(table["cards"].as_array().unwrap().len(), before + 1);
        s.act("close", "settings");
        assert_eq!(sections(&mut s)["settings"], J::Null);

        // A refused text is asked for again, saying why; a stale answer is not heard.
        s.command(m::RENAME);
        let n = question(&sections(&mut s));
        s.answer(n + 7, Some("Else"));
        s.answer(n, Some("a/b"));
        let v = sections(&mut s);
        assert!(v["question"]["error"].is_string(), "{v}");
        s.answer(question(&v), Some("Renamed"));
        let v = sections(&mut s);
        assert_eq!(v["question"], J::Null);
        assert_eq!(v["main"]["title"], json!("Renamed"));

        // An image from another app: asked about, then put where the user says.
        let images = dir.join(IMAGES);
        std::fs::create_dir_all(&images).unwrap();
        let give = |s: &mut Shell, name: &str| {
            let p = images.join(name);
            std::fs::write(&p, "x").unwrap();
            s.act("offer-image", &json!({ "path": p, "fresh": true }).to_string());
            p.to_string_lossy().into_owned()
        };
        let reply = |s: &mut Shell, given: Option<&str>| {
            let n = question(&sections(s));
            s.answer(n, given);
        };
        let paths = |s: &Shell| -> Vec<(bool, String)> {
            let cfg = s.app.config();
            cfg.disks().iter().filter_map(|(k, _)| cfg.disk(*k)).map(|d| (d.is_cdrom(), d.path.clone())).collect()
        };
        // Declined, at either question: the copy goes.
        let p = give(&mut s, "no.img");
        let v = sections(&mut s);
        assert_eq!(v["question"]["choices"].as_array().map(Vec::len), Some(3), "{v}");
        s.answer(question(&v), None);
        assert!(!Path::new(&p).exists());
        let p = give(&mut s, "no.iso");
        let v = sections(&mut s);
        assert_eq!(v["question"]["choices"], json!([t!("tb-new-machine"), "Renamed", t!("common-cancel")]));
        s.answer(question(&v), Some("2"));
        assert!(!Path::new(&p).exists());
        // One that was in the app's folder already is not ours to delete.
        let own = images.join("own.iso");
        std::fs::write(&own, "x").unwrap();
        s.act("offer-image", &json!({ "path": own, "fresh": false }).to_string());
        reply(&mut s, None);
        assert!(own.exists());
        // The first hard disk takes the place of the blank one, the next is
        // added, and a disc gets a drive, then goes in the one there is.
        if let Some(key) = s.first_cdrom() {
            s.dispatch(AppAction::Settings(SettingsAction::Disk(DiskEdit::Remove(key))));
        }
        let before = paths(&s).len();
        for (name, medium, more) in [("one.img", Some("0"), 0), ("two.hda", None, 1), ("three.iso", None, 2), ("four.img", Some("1"), 2)] {
            let p = give(&mut s, name);
            if let Some(m) = medium {
                reply(&mut s, Some(m));
            }
            reply(&mut s, Some("1"));
            let now = paths(&s);
            let disc = name == "three.iso" || name == "four.img";
            assert!(now.contains(&(disc, p)), "{name}: {now:?}");
            assert_eq!(now.len(), before + more, "{name}: {now:?}");
        }
        assert_eq!(sections(&mut s)["settings"]["page"], json!(pages::DISKS));
        s.act("close", "settings");
        // A second one shared before the first is answered replaces it.
        let first = give(&mut s, "first.iso");
        let second = give(&mut s, "second.iso");
        assert!(!Path::new(&first).exists());
        reply(&mut s, Some("0"));
        assert_eq!(s.wizard.as_ref().map(|w| (w.spec.attach_cdrom, w.spec.cdrom_path.clone())), Some((true, second)));
        s.act("close", "new-machine");
        assert_eq!(sections(&mut s)["question"], J::Null);

        // The camera: the user is asked once per wish, and hears of a refusal.
        assert_eq!(s.app.command_enabled(m::CAMERA_TEST).is_yes(), s.app.session().is_running());
        s.act("camera-allowed", "false");
        assert!(sections(&mut s)["events"].to_string().contains(&t!("android-camera-refused")));

        // Menus list commands the controller knows.
        let more: J = serde_json::from_str(&s.menu("more")).unwrap();
        assert!(more.as_array().unwrap().len() > 6);
        assert!(s.menu("machine:Renamed").contains(m::DELETE));

        // A machine suspended by an app that was ended is offered on return.
        std::fs::write(dir.join(".suspended"), "Renamed").unwrap();
        assert!(sections(&mut s).get("question").is_none());
        // But not one whose state never got finished.
        s.act("foreground", "");
        assert!(sections(&mut s).get("question").is_none());
        assert!(!dir.join(".suspended").exists());
        std::fs::write(dir.join(".suspended"), "Renamed").unwrap();
        let machine = s.app.prefs().machine_dir("Renamed").unwrap();
        std::fs::create_dir_all(machine.join("saves").join(SUSPENDED)).unwrap();
        iris_gui_core::controller::suspend::note(&machine, SUSPENDED, s.app.config(), true).unwrap();
        let v = sections(&mut s);
        assert_eq!(v["question"]["choices"].as_array().map(Vec::len), Some(2));
        s.answer(question(&v), None);
        assert!(!dir.join(".suspended").exists());
        // Not Now keeps it: the button that starts the machine resumes it.
        s.act("select", "Renamed");
        let v: J = serde_json::from_str(&s.menu("more")).unwrap();
        assert!(v.to_string().contains(&t!("tb-resume")), "{v}");
        assert_eq!(s.overview()["start"]["label"], json!(t!("tb-resume")));
        assert_eq!(s.overview()["states"][0]["buttons"].as_array().map(Vec::len), Some(1));

        // A saved file goes to a folder of the app's, under a name of its own.
        let spec = PickSpec::save("bench.save-report", "Save", "report.txt");
        assert_eq!(s.save_path(&spec, "a.txt"), Ok(dir.join(EXPORTS).join("a.txt")));
        std::fs::write(dir.join(EXPORTS).join("a.txt"), "x").unwrap();
        assert!(s.save_path(&spec, "a.txt").is_err());
        assert!(s.save_path(&spec, "../a").is_err());

        s.app.shutdown();
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn every_word_compose_asks_for_is_sent() {
        let words = strings();
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/app/src/main/java/io/github/danifunker/iris");
        let mut seen = 0;
        for f in std::fs::read_dir(dir).unwrap() {
            let text = std::fs::read_to_string(f.unwrap().path()).unwrap();
            for part in text.split("Iris.word(\"").skip(1) {
                let id = part.split('"').next().unwrap();
                seen += 1;
                // One is put together from its button's name.
                assert!(id.contains('$') || words[id].is_string(), "{id} is not sent");
            }
        }
        assert!(seen > 10);
    }

    #[test]
    fn values_come_as_a_kind_and_a_text() {
        assert_eq!(value("i", "3"), Some(Value::Index(3)));
        assert_eq!(value("n", "1,5"), Some(Value::Number(1.5)));
        assert_eq!(value("b", "false"), Some(Value::Bool(false)));
        assert_eq!(value("n", "x"), None);
    }
}
