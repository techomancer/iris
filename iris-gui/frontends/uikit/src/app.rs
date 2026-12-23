//! The application: its delegate and its one scene's, the one app
//! controller, and the loop of action -> effects -> refresh, as the AppKit
//! shell's `app.rs` has it.
//!
//! The controller lives in a thread-local cell. It is borrowed only to apply
//! an action or tick and to refresh views; effects run with no borrow held.
//! What the Mac shows in windows, the iPad shows in sheets: each is open
//! exactly while its controller says so.

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::sync::Arc;
use std::time::{Duration, Instant};

use objc2::rc::Retained;
use objc2::runtime::{AnyObject, NSObjectProtocol};
use objc2::{define_class, ClassType, MainThreadMarker, MainThreadOnly};
use objc2_foundation::NSString;
use objc2_ui_kit::{
    UIApplication, UIApplicationDelegate, UIResponder, UIScene, UISceneConnectionOptions, UISceneDelegate, UISceneSession,
    UIViewController, UIWindowScene, UIWindowSceneDelegate,
};
use iris_gui_core::controller::app::{AppAction, AppController};
use iris_gui_core::controller::commands::{MenuEntry, MenuGroup, ShellCommand};
use iris_gui_core::controller::display::{DisplayAction, GuestKey, PointerMode};
use iris_gui_core::controller::session::{SavedState, SessionEvent};
use iris_gui_core::controller::settings::Value;
use iris_gui_core::controller::{Answer, Controller, Effect, Enabled};

use crate::wake::UiWake;
use crate::window::MainWindow;

struct Shell {
    app: AppController,
    wake: Arc<UiWake>,
    win: Option<MainWindow>,
    settings: Option<crate::settings::SettingsSheet>,
    new_machine: Option<crate::new_machine::NewMachineSheet>,
    browser: Option<crate::browser::BrowserSheet>,
    create_disk: Option<crate::panels::CreateDiskSheet>,
    prefs: Option<crate::panels::PrefsSheet>,
    net: Option<crate::panels::NetSheet>,
    serial: Option<crate::panels::SerialSheet>,
    bench: Option<crate::panels::BenchSheet>,
    camera: Option<crate::panels::CameraSheet>,
    help: Option<crate::panels::HelpSheet>,
    /// The modifiers the keys bar holds down in the guest.
    latched: Vec<GuestKey>,
}

thread_local! {
    static SHELL: RefCell<Option<Shell>> = const { RefCell::new(None) };
    /// When the one pending timed tick fires.
    static NEXT_TICK: Cell<Option<Instant>> = const { Cell::new(None) };
    static SCRIPT: RefCell<VecDeque<String>> = RefCell::default();
}

fn mtm() -> MainThreadMarker {
    MainThreadMarker::new().expect("the shell runs on the main thread")
}

fn ns(s: &str) -> Retained<NSString> {
    NSString::from_str(&s.replace('\0', ""))
}

/// Run `f` with the shell borrowed; `None` when it is busy or not built yet.
fn with<R>(f: impl FnOnce(&mut Shell) -> R) -> Option<R> {
    SHELL.with(|s| s.try_borrow_mut().ok().and_then(|mut g| g.as_mut().map(f)))
}

/// A closure that may only run on the main thread, carried through
/// dispatch (which wants `Send`): it is only ever run on the main queue.
struct MainOnly(Box<dyn FnOnce()>);
// SAFETY: built on the main thread and run only on the main queue.
unsafe impl Send for MainOnly {}

/// Run `f` from a main-queue block of its own, once the handler on the
/// stack returned.
pub fn later(f: impl FnOnce() + 'static) {
    let f = MainOnly(Box::new(f));
    dispatch2::DispatchQueue::main().exec_async(move || {
        let f = f;
        (f.0)()
    });
}

/// Run `f` on the main queue after `d`.
pub fn after(d: Duration, f: impl FnOnce() + 'static) {
    let f = MainOnly(Box::new(f));
    let when = dispatch2::DispatchTime::try_from(d).unwrap_or(dispatch2::DispatchTime::NOW);
    let _ = dispatch2::DispatchQueue::main().after(when, move || {
        let f = f;
        (f.0)()
    });
}

define_class!(
    #[unsafe(super(UIResponder))]
    #[thread_kind = MainThreadOnly]
    #[name = "IRISAppDelegate"]
    struct AppDelegate;

    unsafe impl NSObjectProtocol for AppDelegate {}

    unsafe impl UIApplicationDelegate for AppDelegate {
        #[unsafe(method(application:didFinishLaunchingWithOptions:))]
        fn did_finish_launching(&self, _app: &UIApplication, _options: Option<&AnyObject>) -> bool {
            crate::host::audio_session();
            start();
            true
        }

        #[unsafe(method(applicationWillTerminate:))]
        fn will_terminate(&self, _app: &UIApplication) {
            with(|s| s.app.shutdown());
        }
    }
);

define_class!(
    #[unsafe(super(UIResponder))]
    #[thread_kind = MainThreadOnly]
    #[name = "IRISSceneDelegate"]
    struct SceneDelegate;

    unsafe impl NSObjectProtocol for SceneDelegate {}

    unsafe impl UISceneDelegate for SceneDelegate {
        #[unsafe(method(scene:willConnectToSession:options:))]
        fn will_connect(&self, scene: &UIScene, _session: &UISceneSession, _options: &UISceneConnectionOptions) {
            if let Some(ws) = scene.downcast_ref::<UIWindowScene>() {
                // Each head's frames are drawn straight into its view.
                let Some(heads) = with(|s| {
                    let (a, b) = s.app.session().frame_sinks();
                    [a.present_directly(), b.present_directly()]
                }) else {
                    return;
                };
                let win = MainWindow::new(self.mtm(), ws, heads);
                with(|s| s.win = Some(win));
                refresh();
                run_effects(Vec::new());
                // Back after iPadOS ended the app with a machine suspended.
                crate::host::entering_foreground();
                // The first run: offer to make a machine.
                let first = with(|s| s.app.is_empty() && s.new_machine.is_none()) == Some(true);
                if first && std::env::var_os("IRIS_UIKIT_SCRIPT").is_none() {
                    later(open_new_machine);
                }
            }
        }

        #[unsafe(method(sceneDidBecomeActive:))]
        fn did_become_active(&self, _scene: &UIScene) {
            with(|s| {
                if let Some(w) = &s.win {
                    if !w.keyboard.isFirstResponder() {
                        w.display.becomeFirstResponder();
                    }
                }
            });
            display(DisplayAction::Focus(true));
        }

        #[unsafe(method(sceneWillResignActive:))]
        fn will_resign_active(&self, _scene: &UIScene) {
            display(DisplayAction::Focus(false));
        }

        #[unsafe(method(sceneDidEnterBackground:))]
        fn did_enter_background(&self, _scene: &UIScene) {
            crate::host::entered_background();
        }

        #[unsafe(method(sceneWillEnterForeground:))]
        fn will_enter_foreground(&self, _scene: &UIScene) {
            crate::host::entering_foreground();
        }
    }

    unsafe impl UIWindowSceneDelegate for SceneDelegate {}
);

pub fn run() -> ! {
    let mtm = mtm();
    // UIKit finds both delegates by name (the scene's in Info.plist), so
    // their classes must be registered first.
    let _ = (AppDelegate::class(), SceneDelegate::class());
    UIApplication::main(None, Some(&ns("IRISAppDelegate")), mtm)
}

fn start() {
    let wake = Arc::new(UiWake::default());
    let mut app = AppController::launch(wake.clone());
    let (head0, head1) = app.session().frame_sinks();
    head0.set_wake(wake.clone());
    head1.set_wake(wake.clone());
    // A touch screen has no pointer to capture: the guest's pointer follows
    // the finger, as Follow mode does on a Mac.
    if !iris_gui_core::controller::display::follows_pointer(app.prefs()) {
        let _ = app.apply(AppAction::Display(DisplayAction::SetPointerMode(PointerMode::Follow)));
    }
    SHELL.with(|s| {
        *s.borrow_mut() = Some(Shell {
            app,
            wake,
            win: None,
            settings: None,
            new_machine: None,
            browser: None,
            create_disk: None,
            prefs: None,
            net: None,
            serial: None,
            bench: None,
            camera: None,
            help: None,
            latched: Vec::new(),
        })
    });
    crate::capture::start();
    tick();
    if let Ok(script) = std::env::var("IRIS_UIKIT_SCRIPT") {
        SCRIPT.with(|q| q.borrow_mut().extend(script.split(';').map(|s| s.trim().to_string()).filter(|s| !s.is_empty())));
        schedule_script_step();
    }
}

/// The view controller that presents sheets and alerts.
pub fn presenter() -> Option<Retained<UIViewController>> {
    with(|s| s.win.as_ref().map(|w| w.presenter())).flatten()
}

pub fn tick() {
    let fx = with(|s| {
        s.wake.ticked();
        let fx = s.app.tick();
        crate::host::tick(s.app.session().is_running());
        // Follow mode unless the guest has the pointer: capture is a moment
        // the keys bar's button begins (`toggle_capture`), not a standing
        // choice, since a finger cannot be captured.
        if !s.app.display().captured() && !iris_gui_core::controller::display::follows_pointer(s.app.prefs()) {
            let _ = s.app.apply(AppAction::Display(DisplayAction::SetPointerMode(PointerMode::Follow)));
        }
        let Some(w) = &s.win else { return fx };
        for e in s.app.take_session_events() {
            if e == SessionEvent::Started {
                w.display.clear();
                w.display1.clear();
            }
        }
        // The frames go from the machine straight into the views; all there
        // is to do here is give a machine that has started its views.
        if s.app.session().is_running() {
            for d in [&w.display, &w.display1] {
                if let Err(e) = d.attach() {
                    w.toast(&e);
                }
            }
        } else {
            // Nothing of one machine's screen is left for the next to start under.
            w.display.clear();
            w.display1.clear();
        }
        fx
    });
    match fx {
        Some(fx) => {
            run_effects(fx);
            refresh();
        }
        None => later(tick),
    }
}

/// The controller asked to be woken by then: queue one timed tick.
fn tick_in(d: Duration) {
    let at = Instant::now() + d + Duration::from_millis(50);
    if NEXT_TICK.with(|n| n.get()).is_some_and(|p| p <= at) {
        return;
    }
    NEXT_TICK.with(|n| n.set(Some(at)));
    after(at - Instant::now(), || {
        if NEXT_TICK.with(|n| n.get()).is_some_and(|t| t <= Instant::now()) {
            NEXT_TICK.with(|n| n.set(None));
            tick();
        }
    });
}

pub fn refresh() {
    let m = mtm();
    let due = with(|s| {
        let running = s.app.session().is_running();
        // A running machine keeps the screen on; it would stop when the iPad sleeps.
        UIApplication::sharedApplication(m).setIdleTimerDisabled(running);
        if let Some(w) = &s.win {
            w.refresh(m, &s.app);
        }
        if let Some(w) = &mut s.settings {
            w.refresh(m, &s.app);
        }
        // The browser sheet shows exactly while the controller has a browser.
        match (s.app.browser().is_some(), s.browser.is_some()) {
            (true, false) => {
                let b = crate::browser::BrowserSheet::new(m);
                crate::ui::present(&b.vc);
                s.browser = Some(b);
            }
            (false, true) => {
                if let Some(mut b) = s.browser.take() {
                    b.close();
                }
            }
            _ => {}
        }
        if let (Some(w), Some(b)) = (&mut s.browser, s.app.browser()) {
            w.refresh(m, b);
        }
        refresh_panels(m, s);
        let bench = s.bench.as_ref().is_some_and(|b| b.is_running()).then(|| Duration::from_secs(1));
        // The camera test shows a picture, so it ticks at its frame rate.
        let bench = s.app.camera().is_open().then(|| Duration::from_millis(66)).or(bench);
        match (s.app.wake_due_in(), bench) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        }
    })
    .flatten();
    if let Some(d) = due {
        tick_in(d);
    }
}

/// Open or close a sheet as its controller says: `open` is whether it
/// should show.
fn mirror<W>(slot: &mut Option<W>, open: bool, make: impl FnOnce() -> W, vc: impl Fn(&W) -> Retained<UIViewController>) -> bool {
    match (open, slot.is_some()) {
        (true, false) => {
            let w = make();
            crate::ui::present(&vc(&w));
            *slot = Some(w);
            true
        }
        (false, true) => {
            if let Some(w) = slot.take() {
                crate::ui::dismiss(&vc(&w));
            }
            false
        }
        (open, _) => open,
    }
}

/// The sheets follow their controllers: shown while open, closed after.
fn refresh_panels(m: MainThreadMarker, s: &mut Shell) {
    use crate::panels::*;
    if mirror(&mut s.net, s.app.network().check_open(), || NetSheet::new(m), |w| w.vc.clone()) {
        let check = s.app.net_check();
        if let Some(w) = &mut s.net {
            w.refresh(m, check);
        }
    }
    if mirror(&mut s.serial, s.app.serial().is_open(), || SerialSheet::new(m), |w| w.vc.clone()) {
        if let Some(w) = &mut s.serial {
            w.refresh(&s.app);
        }
    }
    if mirror(&mut s.camera, s.app.camera().is_open(), || CameraSheet::new(m), |w| w.vc.clone()) {
        if let Some(w) = &mut s.camera {
            w.refresh(&s.app);
        }
    }
    if let Some(w) = &mut s.prefs {
        w.refresh(m, &s.app);
    }
    let running = s.app.session().is_running();
    if let Some(w) = &mut s.bench {
        w.refresh(running);
    }
    let name = s.app.create_disk().map(|c| c.name.clone()).unwrap_or_default();
    mirror(&mut s.create_disk, s.app.create_disk().is_some(), || CreateDiskSheet::new(m, &name), |w| w.vc.clone());
    if let (Some(w), Some(c)) = (&mut s.create_disk, s.app.create_disk()) {
        w.refresh(m, c);
    }
}

/// A sheet's Close button.
pub fn panel_closed(which: crate::panels::Which) {
    use crate::panels::Which;
    use iris_gui_core::controller::create_disk::CreateDiskAction;
    use iris_gui_core::controller::{network::NetworkAction, serial::SerialAction};
    match which {
        Which::Prefs => {
            if let Some(w) = with(|s| s.prefs.take()).flatten() {
                crate::ui::dismiss(&w.vc);
            }
        }
        Which::Help => {
            if let Some(w) = with(|s| s.help.take()).flatten() {
                crate::ui::dismiss(&w.vc);
            }
        }
        Which::Network => dispatch(AppAction::Network(NetworkAction::CloseCheck)),
        Which::Serial => dispatch(AppAction::Serial(SerialAction::Close)),
        Which::Camera => dispatch(AppAction::Camera(iris_gui_core::controller::camera::CameraAction::Close)),
        Which::CreateDisk => dispatch(AppAction::CreateDisk(CreateDiskAction::Close)),
        Which::Bench => {
            // A run keeps going until stopped; the sheet waits for it.
            let busy = with(|s| s.bench.as_ref().is_some_and(|b| b.is_running())).unwrap_or(false);
            if busy {
                toast(&t!("bench-running"));
            } else if let Some(w) = with(|s| s.bench.take()).flatten() {
                crate::ui::dismiss(&w.vc);
            }
        }
        Which::Settings => {
            if let Some(w) = with(|s| s.settings.take()).flatten() {
                crate::ui::dismiss(&w.vc);
            }
        }
        Which::NewMachine => {
            if let Some(w) = with(|s| s.new_machine.take()).flatten() {
                crate::ui::dismiss(&w.vc);
            }
        }
        Which::Browser => dispatch(AppAction::CloseBrowser),
    }
}

/// A control in one of the panels.
fn panel_control(id: &str, value: Value) {
    use crate::panels::id as p;
    use iris_gui_core::controller::create_disk::CreateDiskAction;
    use iris_gui_core::controller::{network::NetworkAction, serial::SerialAction};
    match id {
        p::NET_ADOPT => {
            if let Some(cidr) = with(|s| s.net.as_ref().and_then(|w| w.adopt())).flatten() {
                dispatch(AppAction::Network(NetworkAction::AdoptSubnet(cidr)));
            }
        }
        p::NET_CLOSE => dispatch(AppAction::Network(NetworkAction::CloseCheck)),
        p::SERIAL_INPUT => {
            if let Value::Text(line) = value {
                with(|s| s.serial.as_ref().map(|w| w.clear_input()));
                dispatch(AppAction::Serial(SerialAction::SendLine(line)));
            }
        }
        p::SERIAL_CLEAR => dispatch(AppAction::Serial(SerialAction::Clear)),
        p::SERIAL_CTRL_C => dispatch(AppAction::Serial(SerialAction::SendBytes(vec![3]))),
        p::CREATE_DISK_CREATE => dispatch(AppAction::CreateDisk(CreateDiskAction::Create)),
        p::CREATE_DISK_CANCEL => dispatch(AppAction::CreateDisk(CreateDiskAction::Cancel)),
        _ => {
            let fx = with(|s| {
                let running = s.app.session().is_running();
                let w = s.bench.as_mut()?;
                let a = w.action(id, value)?;
                Some(w.ctl.apply(a, running))
            })
            .flatten();
            if let Some(fx) = fx {
                run_effects(fx);
                refresh();
            }
        }
    }
}

/// A settings-style control reported a new value: the machine settings, the
/// New Machine wizard, the blank-image form, Preferences, a panel or the
/// browser, routed by the id's prefix as on the Mac.
pub fn setting(id: String, value: Value) {
    if SHELL.with(|s| s.try_borrow_mut().is_err()) {
        return later(move || setting(id, value));
    }
    if id.starts_with("panel.") {
        return panel_control(&id, value);
    }
    if id.starts_with("prefs.") {
        if let Some(a) = iris_gui_core::controller::preferences::action_for(&id, value) {
            dispatch(a);
        }
        return;
    }
    if id.starts_with("new-machine.") {
        return new_machine_control(id, value);
    }
    if id.starts_with("create-disk.") {
        return create_disk_control(&id, value);
    }
    if id.starts_with("browser.") {
        let on = matches!(value, Value::Bool(true));
        return browser_control(&id, on);
    }
    enum Then {
        Page,
        Act(iris_gui_core::controller::settings::SettingsAction),
    }
    let then = with(|s| {
        let w = s.settings.as_mut()?;
        if let Some(page) = w.page_for(&id) {
            w.show_page(page);
            return Some(Then::Page);
        }
        w.action(&id, value).map(Then::Act)
    })
    .flatten();
    match then {
        Some(Then::Page) => refresh(),
        Some(Then::Act(a)) => dispatch(AppAction::Settings(a)),
        None => {}
    }
}

/// A control on the blank-image form: a field's value, or its File row's
/// Browse.
fn create_disk_control(id: &str, value: Value) {
    use iris_gui_core::controller::create_disk::{field as f, CreateDiskAction as C};
    use iris_gui_core::controller::settings::{control_id, part};
    if id == control_id(f::FILE, None, Some(part::BROWSE)) {
        return dispatch(AppAction::CreateDisk(C::Pick));
    }
    if let Some(field) = [f::FORMAT, f::SIZE, f::FILE].into_iter().find(|x| *x == id) {
        dispatch(AppAction::CreateDisk(C::Set { field, value }));
    }
}

fn open_new_machine() {
    let m = mtm();
    let vc = with(|s| {
        if let Some(old) = s.new_machine.take() {
            crate::ui::dismiss(&old.vc);
        }
        let w = crate::new_machine::NewMachineSheet::new(m);
        let vc = w.vc.clone();
        s.new_machine = Some(w);
        vc
    });
    if let Some(vc) = vc {
        crate::ui::present(&vc);
    }
}

/// A control in the New Machine sheet reported a value.
fn new_machine_control(id: String, value: Value) {
    use crate::new_machine::Next;
    let m = mtm();
    let Some(next) = with(|s| s.new_machine.as_mut().map(|w| w.control(&id, value))).flatten() else { return };
    match next {
        Next::Nothing => {}
        Next::Redraw => {
            with(|s| s.new_machine.as_mut().map(|w| w.redraw(m)));
        }
        // The picker answers later; its answer is the sheet's.
        Next::Pick(e) => crate::effects::pick_for_wizard(m, e),
        Next::Close => panel_closed(crate::panels::Which::NewMachine),
        Next::Create(action) => {
            panel_closed(crate::panels::Which::NewMachine);
            dispatch(action);
        }
    }
}

/// The New Machine sheet's picker answered.
pub fn wizard_picked(a: Answer) {
    let m = mtm();
    with(|s| {
        if let Some(w) = s.new_machine.as_mut() {
            if w.spec.picked(&a) {
                w.redraw(m);
            }
        }
    });
}

/// Open the settings sheet at `page` (a section id), or show that page.
fn open_settings(page: Option<&'static str>) {
    let m = mtm();
    let fresh = with(|s| {
        if let Some(w) = &mut s.settings {
            if let Some(p) = page {
                w.show_page(p);
            }
            // Held but neither on screen nor waiting (UIKit refused it): show
            // it again rather than leave Settings dead until a relaunch.
            return (!crate::ui::shown_or_pending(&w.vc)).then(|| w.vc.clone());
        }
        let w = crate::settings::SettingsSheet::new(m, page);
        let vc = w.vc.clone();
        s.settings = Some(w);
        Some(vc)
    })
    .flatten();
    refresh();
    if let Some(vc) = fresh {
        crate::ui::present(&vc);
    }
}

/// A browser control: its action, with the editor's text first for Save and Close.
fn browser_control(id: &str, value: bool) {
    use iris_gui_core::controller::disk_browser::{action_for, BrowserAction};
    let Some(action) = action_for(id, value) else { return };
    if matches!(action, BrowserAction::EditorSave | BrowserAction::EditorClose) {
        if let Some(text) = with(|s| s.browser.as_ref().and_then(|w| w.editor_text())).flatten() {
            let changed = with(|s| s.app.browser().and_then(|b| b.editor()).is_some_and(|e| e.text != text)).unwrap_or(false);
            if changed {
                dispatch(AppAction::Browser(BrowserAction::EditorChanged(text)));
            }
        }
    }
    dispatch(AppAction::Browser(action));
}

pub fn browser_select(rows: Vec<usize>) {
    dispatch(AppAction::Browser(iris_gui_core::controller::disk_browser::BrowserAction::Select(rows)));
}

pub fn browser_drop(paths: Vec<std::path::PathBuf>, into: Option<usize>) {
    dispatch(AppAction::Browser(iris_gui_core::controller::disk_browser::BrowserAction::Drop { paths, into }));
}

pub fn browser_activate(row: usize) {
    dispatch(AppAction::Browser(iris_gui_core::controller::disk_browser::BrowserAction::Activate(row)));
}

/// The Diagnostics alert's purpose (its Copy button).
const DIAGNOSTICS: &str = "shell.diagnostics";

fn show_help(page: iris_gui_core::controller::help::HelpPage) {
    let m = mtm();
    let vc = with(|s| {
        if let Some(old) = s.help.take() {
            crate::ui::dismiss(&old.vc);
        }
        let doc = s.app.help(page, env!("APP_VERSION"), env!("APP_COMMIT"));
        let w = crate::panels::HelpSheet::new(m, &doc);
        let vc = w.vc.clone();
        s.help = Some(w);
        vc
    });
    if let Some(vc) = vc {
        crate::ui::present(&vc);
    }
}

/// A button, menu item or bar item with this command id was used.
pub fn command(id: &str) {
    if SHELL.with(|s| s.try_borrow_mut().is_err()) {
        let id = id.to_string();
        return later(move || command(&id));
    }
    if let Some(url) = id.strip_prefix(crate::panels::LINK) {
        return run_effects(vec![Effect::OpenUrl(url.to_string())]);
    }
    if let Some(page) = iris_gui_core::controller::help::HelpPage::from_id(id) {
        return show_help(page);
    }
    if id.starts_with("browser.") {
        return browser_control(id, false);
    }
    if id.starts_with("panel.") {
        return panel_control(id, Value::Bool(false));
    }
    if id == iris_gui_core::controller::commands::menu::CAPTURE || id == iris_gui_core::controller::ids::toolbar::CAPTURE {
        return toggle_capture();
    }
    let Some(routed) = with(|s| s.app.command(id)) else { return };
    run_effects(routed.effects);
    if let Some(c) = routed.shell {
        shell_command(c);
    }
    refresh();
}

/// The commands that only change the shell's own views.
fn shell_command(c: ShellCommand) {
    let m = mtm();
    match c {
        // The split view's own button shows and hides the library, and an
        // iPad window has no size of its own to fit or window to close.
        ShellCommand::ToggleLibrary | ShellCommand::FitWindow | ShellCommand::CloseWindow => {}
        // Both are menus in the navigation bar on the iPad.
        ShellCommand::DiscMenu | ShellCommand::SavedStates => {}
        ShellCommand::About => {
            let doc = with(|s| s.app.help(iris_gui_core::controller::help::HelpPage::About, env!("APP_VERSION"), env!("APP_COMMIT")));
            if let Some(doc) = doc {
                crate::panels::show_about(m, &doc);
            }
        }
        ShellCommand::Settings => open_settings(None),
        ShellCommand::NewMachine => open_new_machine(),
        ShellCommand::AppSettings => {
            let vc = with(|s| {
                if s.prefs.is_some() {
                    return None;
                }
                let w = crate::panels::PrefsSheet::new(m);
                let vc = w.vc.clone();
                s.prefs = Some(w);
                Some(vc)
            })
            .flatten();
            refresh();
            if let Some(vc) = vc {
                crate::ui::present(&vc);
            }
        }
        ShellCommand::Benchmark => {
            let vc = with(|s| {
                if s.bench.is_some() {
                    return None;
                }
                let notify: Arc<dyn iris_gui_core::controller::Notify> = s.wake.clone();
                let w = crate::panels::BenchSheet::new(m, notify);
                let vc = w.vc.clone();
                s.bench = Some(w);
                Some(vc)
            })
            .flatten();
            refresh();
            if let Some(vc) = vc {
                crate::ui::present(&vc);
            }
        }
        ShellCommand::Diagnostics => {
            run_effects(vec![Effect::Choose(iris_gui_core::controller::ChoiceSpec {
                purpose: DIAGNOSTICS,
                title: t!("app-name"),
                message: iris_gui_core::controller::debug::diagnostics_text(),
                choices: vec![t!("common-ok"), t!("common-copy")],
                dismiss: 0,
                default: Some(0),
                destructive: Vec::new(),
            })]);
        }
    }
}

/// Apply an app action, then carry out its effects with no borrow held.
pub fn dispatch(action: AppAction) {
    let mut slot = Some(action);
    let Some(fx) = with(|s| s.app.apply(slot.take().expect("taken once"))) else {
        // Busy (UIKit called in while the shell was changing): after, not never.
        let action = slot.take().expect("not applied");
        return later(move || dispatch(action));
    };
    run_effects(fx);
    refresh();
}

/// The user answered a question.
pub fn answer(a: Answer) {
    later(move || route_answer(a));
}

fn route_answer(a: Answer) {
    use iris_gui_core::controller::create_disk::{CreateDiskAction, PICK};
    if a.purpose() == crate::host::RESUME {
        crate::host::answered(&a);
    } else if a.purpose() == PICK {
        dispatch(AppAction::CreateDisk(CreateDiskAction::Answer(a)));
    } else if a.purpose().starts_with("bench.") {
        let fx = with(|s| {
            let running = s.app.session().is_running();
            s.bench.as_mut().map(|w| w.ctl.apply(iris_gui_core::controller::bench::BenchAction::Answer(a), running))
        })
        .flatten();
        if let Some(fx) = fx {
            run_effects(fx);
            refresh();
        }
    } else if a.purpose() == DIAGNOSTICS {
        if let Answer::Chose { index: 1, .. } = a {
            run_effects(vec![Effect::CopyToClipboard(iris_gui_core::controller::debug::diagnostics_text())]);
        }
    } else {
        dispatch(AppAction::Answer(a));
    }
}

pub fn run_effects(fx: Vec<Effect>) {
    if fx.is_empty() {
        return;
    }
    let out = crate::effects::run(mtm(), fx);
    for t in &out.toasts {
        eprintln!("iris-uikit toast: {t}");
    }
    if let Some(t) = out.toasts.last() {
        toast(t);
    }
    if let Some(page) = out.open_settings {
        open_settings(Some(page));
    }
    for a in out.answers {
        route_answer(a);
    }
}

pub fn toast(text: &str) {
    with(|s| s.win.as_ref().map(|w| w.toast(text)));
}

pub fn toast_expired(seq: u64) {
    with(|s| s.win.as_ref().map(|w| w.clear_toast(seq)));
}

/// A machine was picked in the library.
pub fn chose_machine() {
    with(|s| s.win.as_ref().map(|w| w.chose_machine()));
}

pub fn set_summary_tab(tab: usize) {
    with(|s| s.win.as_ref().map(|w| w.set_summary_tab(tab)));
    refresh();
}

/// Input for the guest's screen: applied at once, without a full refresh
/// (motion arrives many times a second).
pub fn display(action: DisplayAction) {
    if SHELL.with(|s| s.try_borrow_mut().is_err()) {
        return later(move || display(action));
    }
    if let Some(fx) = with(|s| s.app.apply(AppAction::Display(action))) {
        run_effects(fx);
    }
}

/// Press and release `key` in the guest, as a tap.
pub fn tap_key(key: GuestKey) {
    display(DisplayAction::Key { key, down: true, repeat: false });
    display(DisplayAction::Key { key, down: false, repeat: false });
}

/// The keys bar's modifier: down in the guest until tapped again.
pub fn toggle_latch(key: GuestKey) {
    let on = with(|s| {
        let on = !s.latched.contains(&key);
        if on {
            s.latched.push(key);
        } else {
            s.latched.retain(|k| *k != key);
        }
        on
    })
    .unwrap_or(false);
    display(DisplayAction::Key { key, down: on, repeat: false });
    with(|s| s.win.as_ref().map(|w| w.set_latch(key, on)));
}

/// Give the trackpad or mouse to the guest, or take it back. The controller
/// captures only in Capture mode, so the mode goes there for the moment and
/// back to Follow when the guest lets go (`tick`).
pub fn toggle_capture() {
    let fx = with(|s| {
        let mut fx = Vec::new();
        if s.app.display().captured() {
            fx.extend(s.app.apply(AppAction::Display(DisplayAction::Release)));
            fx.extend(s.app.apply(AppAction::Display(DisplayAction::SetPointerMode(PointerMode::Follow))));
        } else if s.app.session().is_running() {
            fx.extend(s.app.apply(AppAction::Display(DisplayAction::SetPointerMode(PointerMode::Capture))));
            fx.extend(s.app.apply(AppAction::Display(DisplayAction::Capture)));
            if s.app.display().captured() {
                fx.push(Effect::Toast(s.app.display().release_hint()));
            }
        }
        fx
    });
    if let Some(fx) = fx {
        run_effects(fx);
    }
    refresh();
}

/// Show the on-screen keyboard, or give the keys back to the screen.
pub fn toggle_keyboard() {
    with(|s| {
        if let Some(w) = &s.win {
            if w.keyboard.isFirstResponder() {
                w.display.becomeFirstResponder();
            } else {
                w.keyboard.becomeFirstResponder();
            }
        }
    });
}

/// Whether command `id` can run now, and if not why.
pub fn enabled_reason(id: &str) -> Enabled {
    with(|s| s.app.command_enabled(id)).unwrap_or(Enabled::Yes)
}

pub fn disk_menu() -> Option<Vec<MenuGroup>> {
    with(|s| s.app.disk_menu())
}

pub fn light_menu(id: &str) -> Option<MenuGroup> {
    with(|s| s.app.light_menu(id)).flatten()
}

pub fn machine_menu(name: &str) -> Option<Vec<Vec<MenuEntry>>> {
    with(|s| s.app.machine_menu(name))
}

pub fn saved_states() -> Vec<SavedState> {
    with(|s| s.app.saved_states()).unwrap_or_default()
}

/// The toolbar's buttons the navigation bar had no room for.
pub fn toolbar_overflow() -> Vec<&'static str> {
    with(|s| s.win.as_ref().map(|w| w.overflow())).flatten().unwrap_or_default()
}

pub fn display_size_item() -> &'static str {
    with(|s| s.app.display_size_item()).unwrap_or("")
}

/// Run `f` on the app controller (for the host lifecycle in `host.rs`).
pub fn with_app<R>(f: impl FnOnce(&mut AppController) -> R) -> Option<R> {
    with(|s| f(&mut s.app))
}

/// The script hook: steps separated by `;`, one every few seconds
/// (`IRIS_UIKIT_SCRIPT_DELAY`, default 3). `select:NAME`, `click:X,Y`,
/// `type:TEXT` (\n for Enter), `set:ID=i:N|b:0/1|t:TEXT|n:NUMBER`,
/// `orient:portrait|landscape`, `library:show|hide`, `zoom:FACTOR` (the screen's pinch zoom), `close:SHEET` (settings, new-machine, prefs, help, net, serial, camera, bench,
/// browser, create-disk), `bg`/`fg` (the app going to and from the
/// background), `log`, and
/// anything else is a command id. `IRIS_UIKIT_ANSWERS` answers questions.
fn schedule_script_step() {
    let secs = std::env::var("IRIS_UIKIT_SCRIPT_DELAY").ok().and_then(|v| v.parse().ok()).unwrap_or(3.0f64);
    after(Duration::from_secs_f64(secs), script_step);
}

fn script_step() {
    let Some(step) = SCRIPT.with(|q| q.borrow_mut().pop_front()) else { return };
    eprintln!("iris-uikit script: {step}");
    let (verb, arg) = step.split_once(':').unwrap_or((step.as_str(), ""));
    match verb {
        "select" => dispatch(AppAction::Select(arg.to_string())),
        "click" => {
            if let Some((x, y)) = arg.split_once(',').and_then(|(x, y)| Some((x.trim().parse().ok()?, y.trim().parse().ok()?))) {
                for b in [0, 1, 0] {
                    display(DisplayAction::PointerAt { x, y, buttons: b, wheel_lines: 0.0, wheel_points: 0.0 });
                }
            }
        }
        "type" => crate::display::type_text(&arg.replace("\\n", "\n")),
        "set" => {
            if let Some((id, v)) = arg.split_once('=') {
                let value = match v.split_once(':') {
                    Some(("i", n)) => n.parse().ok().map(Value::Index),
                    Some(("b", b)) => Some(Value::Bool(b == "1")),
                    Some(("t", t)) => Some(Value::Text(t.to_string())),
                    Some(("n", n)) => n.parse().ok().map(Value::Number),
                    _ => None,
                };
                if let Some(value) = value {
                    setting(id.to_string(), value);
                }
            }
        }
        "close" => {
            use crate::panels::Which;
            let which = match arg {
                "settings" => Some(Which::Settings),
                "new-machine" => Some(Which::NewMachine),
                "prefs" => Some(Which::Prefs),
                "help" => Some(Which::Help),
                "net" => Some(Which::Network),
                "serial" => Some(Which::Serial),
                "camera" => Some(Which::Camera),
                "bench" => Some(Which::Bench),
                "browser" => Some(Which::Browser),
                "create-disk" => Some(Which::CreateDisk),
                _ => None,
            };
            if let Some(w) = which {
                panel_closed(w);
            }
        }
        "orient" => {
            // Turn the window, as rotating the iPad would (for layout tests).
            use objc2_ui_kit::{UIInterfaceOrientationMask as O, UIWindowSceneGeometryPreferencesIOS};
            let mask = if arg == "portrait" { O::Portrait } else { O::LandscapeLeft };
            if let Some(scene) = with(|s| s.win.as_ref().and_then(|w| w.window.windowScene())).flatten() {
                let prefs = UIWindowSceneGeometryPreferencesIOS::initWithInterfaceOrientations(mtm().alloc(), mask);
                scene.requestGeometryUpdateWithPreferences_errorHandler(&prefs, None);
            }
        }
        "library" => {
            with(|s| s.win.as_ref().map(|w| w.show_library(arg != "hide")));
        }
        "zoom" => {
            if let Ok(z) = arg.parse::<f32>() {
                with(|s| s.win.as_ref().map(|w| w.display.zoom_to(z)));
            }
        }
        "bg" => crate::host::entered_background(),
        "fg" => crate::host::entering_foreground(),
        "log" => {
            let state = with(|s| {
                let rows: Vec<String> = s.app.library().into_iter().flat_map(|g| g.rows).map(|r| r.name).collect();
                let shown = s.win.as_ref().map(|w| w.display.describe()).unwrap_or_default();
                let sheets = [
                    ("settings", s.settings.is_some()),
                    ("new-machine", s.new_machine.is_some()),
                    ("browser", s.browser.is_some()),
                    ("prefs", s.prefs.is_some()),
                    ("net", s.net.is_some()),
                    ("serial", s.serial.is_some()),
                    ("camera", s.camera.is_some()),
                    ("bench", s.bench.is_some()),
                    ("help", s.help.is_some()),
                    ("create-disk", s.create_disk.is_some()),
                ]
                .iter()
                .filter(|(_, open)| *open)
                .map(|(n, _)| *n)
                .collect::<Vec<_>>();
                format!(
                    "selected {:?}, running {}, machines {rows:?}, sheets {sheets:?}, states {:?}; {shown}",
                    s.app.selected(),
                    s.app.session().is_running(),
                    s.app.saved_states().iter().map(|x| x.name.clone()).collect::<Vec<_>>()
                )
            });
            eprintln!("iris-uikit script: {}", state.unwrap_or_default());
        }
        _ => command(&step),
    }
    schedule_script_step();
}
