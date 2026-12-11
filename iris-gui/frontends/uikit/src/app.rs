//! The application: its delegate and its one scene's, the one app
//! controller, and the loop of action -> effects -> refresh.
//!
//! The controller lives in a thread-local cell. It is borrowed only to apply
//! an action or tick and to refresh views; effects run with no borrow held.
//!
//! The window is a navigation bar over the guest's screen. The bar holds the
//! machine menu (the library, a new Indy, where files go), Power, and the
//! on-screen keyboard's switch.

use std::cell::{Cell, RefCell};
use std::ptr::NonNull;
use std::sync::Arc;
use std::time::{Duration, Instant};

use block2::RcBlock;
use objc2::rc::Retained;
use objc2::runtime::{AnyObject, NSObject, NSObjectProtocol};
use objc2::{define_class, msg_send, sel, ClassType, MainThreadMarker, MainThreadOnly};
use objc2_foundation::{NSArray, NSString};
use objc2_ui_kit::{
    UIAction, UIApplication, UIApplicationDelegate, UIBarButtonItem, UIBarButtonItemStyle, UIColor, UIImage,
    UIMenu, UIMenuElement, UIMenuElementAttributes, UIMenuElementState, UINavigationController, UIRectEdge, UIResponder,
    UIScene, UISceneConnectionOptions, UISceneDelegate, UISceneSession, UIViewAutoresizing, UIViewController,
    UIWindow, UIWindowScene, UIWindowSceneDelegate,
};
use iris_gui_core::controller::app::{AppAction, AppController};
use iris_gui_core::controller::display::{DisplayAction, PointerMode};
use iris_gui_core::controller::new_machine::NewMachineSpec;
use iris_gui_core::controller::session::{SessionAction, SessionEvent};
use iris_gui_core::controller::{Answer, Controller, Effect, Severity};

use crate::display::{DisplayView, KeyInputView};
use crate::wake::UiWake;

/// The disk a new Indy expects, in its folder.
const NEW_DISK: &str = "disks/scsi1.raw";
/// How long a toast stays in the navigation bar.
const TOAST: Duration = Duration::from_secs(5);

struct Ui {
    window: Retained<UIWindow>,
    root: Retained<UIViewController>,
    display: Retained<DisplayView>,
    keyboard: Retained<KeyInputView>,
    machines: Retained<UIBarButtonItem>,
    power: Retained<UIBarButtonItem>,
    /// What the machine menu was built from, to rebuild it only on a change.
    menu_key: String,
    _target: Retained<Target>,
}

struct Shell {
    app: AppController,
    wake: Arc<UiWake>,
    ui: Option<Ui>,
}

thread_local! {
    static SHELL: RefCell<Option<Shell>> = const { RefCell::new(None) };
    /// When the one pending timed tick fires.
    static NEXT_TICK: Cell<Option<Instant>> = const { Cell::new(None) };
    static TOAST_SEQ: Cell<u64> = const { Cell::new(0) };
    static SCRIPT: RefCell<std::collections::VecDeque<String>> = RefCell::default();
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

/// Run `f` from a block of its own on the main queue, with no borrow held.
pub fn later(f: impl FnOnce() + Send + 'static) {
    dispatch2::DispatchQueue::main().exec_async(f);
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
                let ui = build(self.mtm(), ws);
                with(|s| s.ui = Some(ui));
                refresh();
                crate::effects::run(self.mtm(), Vec::new());
            }
        }

        #[unsafe(method(sceneDidBecomeActive:))]
        fn did_become_active(&self, _scene: &UIScene) {
            with(|s| {
                if let Some(ui) = &s.ui {
                    ui.display.becomeFirstResponder();
                }
            });
            display(DisplayAction::Focus(true));
        }

        #[unsafe(method(sceneWillResignActive:))]
        fn will_resign_active(&self, _scene: &UIScene) {
            display(DisplayAction::Focus(false));
        }
    }

    unsafe impl UIWindowSceneDelegate for SceneDelegate {}
);

define_class!(
    /// The target of the bar's buttons.
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[name = "IRISTarget"]
    struct Target;

    unsafe impl NSObjectProtocol for Target {}

    impl Target {
        #[unsafe(method(power:))]
        fn power(&self, _sender: Option<&AnyObject>) {
            let running = with(|s| s.app.session().is_running()).unwrap_or(false);
            dispatch(AppAction::Session(if running { SessionAction::PowerOff } else { SessionAction::PowerOn }));
        }

        #[unsafe(method(keyboard:))]
        fn keyboard(&self, _sender: Option<&AnyObject>) {
            with(|s| {
                if let Some(ui) = &s.ui {
                    if ui.keyboard.isFirstResponder() {
                        ui.display.becomeFirstResponder();
                    } else {
                        ui.keyboard.becomeFirstResponder();
                    }
                }
            });
        }
    }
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
    SHELL.with(|s| *s.borrow_mut() = Some(Shell { app, wake, ui: None }));
    tick();
    // A test script, as the AppKit shell has: steps separated by `;`, one
    // every few seconds (`IRIS_UIKIT_SCRIPT_DELAY`, default 3). `new` makes
    // an Indy, `select:NAME` selects a machine, `power` presses Power,
    // `click:X,Y` clicks a guest pixel, `type:TEXT` types (\n for Enter),
    // `log` prints what the shell shows. `IRIS_UIKIT_ANSWERS` answers the
    // questions they raise (see effects.rs).
    if let Ok(script) = std::env::var("IRIS_UIKIT_SCRIPT") {
        SCRIPT.with(|q| q.borrow_mut().extend(script.split(';').map(|s| s.trim().to_string()).filter(|s| !s.is_empty())));
        schedule_script_step();
    }
}

fn schedule_script_step() {
    let secs = std::env::var("IRIS_UIKIT_SCRIPT_DELAY").ok().and_then(|v| v.parse().ok()).unwrap_or(3.0f64);
    let when = dispatch2::DispatchTime::try_from(Duration::from_secs_f64(secs)).unwrap_or(dispatch2::DispatchTime::NOW);
    let _ = dispatch2::DispatchQueue::main().after(when, script_step);
}

fn script_step() {
    let Some(step) = SCRIPT.with(|q| q.borrow_mut().pop_front()) else { return };
    eprintln!("iris-uikit script: {step}");
    let (verb, arg) = step.split_once(':').unwrap_or((step.as_str(), ""));
    match verb {
        "new" => {
            let taken = with(|s| s.app.library().into_iter().flat_map(|g| g.rows).map(|r| r.name).collect::<Vec<_>>());
            new_indy(&taken.unwrap_or_default());
        }
        "select" => dispatch(AppAction::Select(arg.to_string())),
        "power" => {
            let running = with(|s| s.app.session().is_running()).unwrap_or(false);
            dispatch(AppAction::Session(if running { SessionAction::PowerOff } else { SessionAction::PowerOn }));
        }
        "click" => {
            if let Some((x, y)) = arg.split_once(',').and_then(|(x, y)| Some((x.trim().parse().ok()?, y.trim().parse().ok()?))) {
                for b in [0, 1, 0] {
                    display(DisplayAction::PointerAt { x, y, buttons: b, wheel_lines: 0.0, wheel_points: 0.0 });
                }
            }
        }
        "type" => crate::display::type_text(&arg.replace("\\n", "\n")),
        "log" => {
            let state = with(|s| {
                let rows: Vec<String> = s.app.library().into_iter().flat_map(|g| g.rows).map(|r| r.name).collect();
                let shown = s.ui.as_ref().map(|ui| ui.display.describe()).unwrap_or_default();
                format!("selected {:?}, running {}, machines {rows:?}; {shown}", s.app.selected(), s.app.session().is_running())
            });
            eprintln!("iris-uikit script: {}", state.unwrap_or_default());
        }
        _ => eprintln!("iris-uikit script: unknown step {step}"),
    }
    schedule_script_step();
}

/// The window: a navigation bar over the guest's screen.
fn build(mtm: MainThreadMarker, scene: &UIWindowScene) -> Ui {
    let window = UIWindow::initWithWindowScene(mtm.alloc(), scene);
    let root = UIViewController::new(mtm);
    // The screen starts below the bar rather than under it.
    root.setEdgesForExtendedLayout(UIRectEdge::None);
    let view = root.view().expect("a view controller's view");
    view.setBackgroundColor(Some(&UIColor::blackColor()));

    let display = DisplayView::new(mtm);
    display.setFrame(view.bounds());
    display.setAutoresizingMask(UIViewAutoresizing::FlexibleWidth | UIViewAutoresizing::FlexibleHeight);
    view.addSubview(&display);
    // Invisible: it is there only to be the first responder for typing.
    let keyboard = KeyInputView::new(mtm);
    keyboard.setAlpha(0.0);
    view.addSubview(&keyboard);

    let target: Retained<Target> = {
        let this = mtm.alloc::<Target>().set_ivars(());
        // SAFETY: NSObject's plain init.
        unsafe { msg_send![super(this), init] }
    };
    let image = |name: &str| UIImage::systemImageNamed(&ns(name));
    // SAFETY: each button reports to the target, which the shell keeps.
    let (machines, power, keys) = unsafe {
        (
            UIBarButtonItem::initWithImage_style_target_action(
                mtm.alloc(),
                image("desktopcomputer").as_deref(),
                UIBarButtonItemStyle::Plain,
                None,
                None,
            ),
            UIBarButtonItem::initWithImage_style_target_action(
                mtm.alloc(),
                image("power").as_deref(),
                UIBarButtonItemStyle::Plain,
                Some(&target),
                Some(sel!(power:)),
            ),
            UIBarButtonItem::initWithImage_style_target_action(
                mtm.alloc(),
                image("keyboard").as_deref(),
                UIBarButtonItemStyle::Plain,
                Some(&target),
                Some(sel!(keyboard:)),
            ),
        )
    };
    machines.setTitle(Some(&ns(&t!("ipad-machines"))));
    power.setTitle(Some(&ns(&t!("tb-power-on"))));
    keys.setTitle(Some(&ns(&t!("ipad-keyboard"))));
    let item = root.navigationItem();
    item.setLeftBarButtonItems(Some(&NSArray::from_retained_slice(&[machines.clone()])));
    item.setRightBarButtonItems(Some(&NSArray::from_retained_slice(&[keys, power.clone()])));

    let nav = UINavigationController::initWithRootViewController(mtm.alloc(), &root);
    window.setRootViewController(Some(&nav));
    window.makeKeyAndVisible();
    display.becomeFirstResponder();
    Ui { window, root, display, keyboard, machines, power, menu_key: String::new(), _target: target }
}

/// The view controller that presents alerts.
pub fn presenter() -> Option<Retained<UIViewController>> {
    with(|s| s.ui.as_ref().and_then(|ui| ui.window.rootViewController())).flatten()
}

pub fn tick() {
    let fx = with(|s| {
        s.wake.ticked();
        let fx = s.app.tick();
        let ui = s.ui.as_ref();
        for e in s.app.take_session_events() {
            if e == SessionEvent::Started {
                if let Some(ui) = ui {
                    ui.display.clear();
                }
            }
        }
        if let (Some(ui), true) = (ui, s.app.session().is_running()) {
            let (sink, _) = s.app.session().frame_sinks();
            if ui.display.take(sink) {
                ui.display.draw();
            }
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
    let when = dispatch2::DispatchTime::try_from(at - Instant::now()).unwrap_or(dispatch2::DispatchTime::NOW);
    let _ = dispatch2::DispatchQueue::main().after(when, || {
        // A later request replaced this one: it fires on its own.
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
        if let Some(ui) = &mut s.ui {
            ui.root.navigationItem().setTitle(Some(&ns(s.app.selected().unwrap_or("IRIS"))));
            let (icon, label) = if running { ("power.circle.fill", t!("tb-power-off")) } else { ("power", t!("tb-power-on")) };
            ui.power.setImage(UIImage::systemImageNamed(&ns(icon)).as_deref());
            ui.power.setTitle(Some(&ns(&label)));
            ui.power.setEnabled(s.app.selected().is_some());
            refresh_menu(m, ui, &s.app);
        }
        s.app.wake_due_in()
    })
    .flatten();
    if let Some(d) = due {
        tick_in(d);
    }
}

/// Rebuild the machine menu when what it shows has changed.
fn refresh_menu(mtm: MainThreadMarker, ui: &mut Ui, app: &AppController) {
    let rows: Vec<_> = app.library().into_iter().flat_map(|g| g.rows).collect();
    let can_change = app.can_change_machine().is_yes();
    let key = format!("{can_change} {rows:?}");
    if key == ui.menu_key {
        return;
    }
    ui.menu_key = key;
    let action = |title: &str, image: Option<&str>, f: Box<dyn Fn()>| -> Retained<UIAction> {
        let handler = RcBlock::new(move |_: NonNull<UIAction>| f());
        let image = image.and_then(|n| UIImage::systemImageNamed(&ns(n)));
        // SAFETY: a plain handler block; UIKit keeps it with the action.
        unsafe { UIAction::actionWithTitle_image_identifier_handler(&ns(title), image.as_deref(), None, RcBlock::as_ptr(&handler), mtm) }
    };
    let mut items: Vec<Retained<UIMenuElement>> = Vec::new();
    for r in &rows {
        let name = r.name.clone();
        let a = action(&r.name, None, Box::new(move || dispatch(AppAction::Select(name.clone()))));
        a.setSubtitle(Some(&ns(&r.subtitle)));
        if r.selected {
            a.setState(UIMenuElementState::On);
        }
        if !can_change && !r.selected {
            a.setAttributes(UIMenuElementAttributes::Disabled);
        }
        items.push(Retained::into_super(a));
    }
    let taken: Vec<String> = rows.iter().map(|r| r.name.clone()).collect();
    items.push(Retained::into_super(action(&t!("ipad-new-indy"), Some("plus"), Box::new(move || new_indy(&taken)))));
    items.push(Retained::into_super(action(&t!("ipad-where-files"), Some("folder"), Box::new(where_files))));
    let menu = UIMenu::menuWithTitle_children(&ns(""), &NSArray::from_retained_slice(&items), mtm);
    ui.machines.setMenu(Some(&menu));
}

/// Make an Indy with the usual hardware, under the first free name.
fn new_indy(taken: &[String]) {
    let mut spec = NewMachineSpec::default();
    let base = spec.effective_name().to_string();
    spec.name = (1..).map(|n| if n == 1 { base.clone() } else { format!("{base} {n}") }).find(|n| !taken.contains(n)).unwrap_or(base);
    spec.disk_path = NEW_DISK.into();
    dispatch(spec.create());
}

fn where_files() {
    run_effects(vec![Effect::Alert {
        severity: Severity::Info,
        title: t!("ipad-where-files-title"),
        message: t!("ipad-where-files-body", disk = NEW_DISK),
    }]);
}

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
    later(move || dispatch(AppAction::Answer(a)));
}

fn run_effects(fx: Vec<Effect>) {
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
    for a in out.answers {
        dispatch(AppAction::Answer(a));
    }
}

/// Show `text` in the navigation bar for a while.
fn toast(text: &str) {
    let seq = TOAST_SEQ.with(|n| n.get() + 1);
    TOAST_SEQ.with(|n| n.set(seq));
    let set = |t: Option<&str>| {
        with(|s| {
            if let Some(ui) = &s.ui {
                ui.root.navigationItem().setPrompt(t.map(ns).as_deref());
            }
        });
    };
    set(Some(text));
    let when = dispatch2::DispatchTime::try_from(TOAST).unwrap_or(dispatch2::DispatchTime::NOW);
    let _ = dispatch2::DispatchQueue::main().after(when, move || {
        if TOAST_SEQ.with(|n| n.get()) == seq {
            set(None);
        }
    });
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
