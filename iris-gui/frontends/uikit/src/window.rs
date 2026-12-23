//! The main window: a split view with the library in the sidebar and the
//! selected machine beside it.
//!
//! The machine side shows the summary page while the machine is stopped and
//! the guest's screen while it runs, with the keys bar (Esc, the modifiers
//! as latches, Ctrl+Alt+Del, F1-F12) above the status bar (the run state,
//! speed and device lights, as on the Mac). Its navigation bar carries the
//! toolbar of `AppController::toolbar_layout` and a More menu with what the
//! Mac's menu bar has.

use std::cell::{Cell, RefCell};

use objc2::rc::Retained;
use objc2::runtime::{AnyObject, NSObjectProtocol};
use objc2::{define_class, msg_send, sel, DefinedClass, MainThreadMarker, MainThreadOnly};
use objc2_foundation::NSArray;
use objc2_ui_kit::{
    NSObjectUIAccessibility, UIAccessibilityIdentification, UIBarButtonItem, UIButton, UIColor, UIFont, UILabel, UIMenuElement, UINavigationController,
    UIProgressView, UIScrollView, UISplitViewController, UISplitViewControllerColumn, UISplitViewControllerDelegate, UISplitViewControllerDisplayMode,
    UISplitViewControllerStyle, UIStackView, UIView, UIViewController, UIWindow, UIWindowScene,
};
use iris_gui_core::controller::app::AppController;
use iris_gui_core::controller::commands::{self, menu as m, MenuEntry};
use iris_gui_core::controller::display::{DisplayAction, GuestChord, GuestKey};
use iris_gui_core::controller::help::HelpPage;
use iris_gui_core::controller::ids::{item, toolbar as tb};
use iris_gui_core::controller::keys::KeyMap;
use iris_gui_core::controller::suspend::SUSPENDED;
use iris_gui_core::controller::session::{DeviceLight, LightState, RunState};
use iris_gui_core::controller::icons::Icon;
use iris_gui_core::controller::Enabled;

use crate::display::{DisplayView, KeyInputView};
use crate::library::Library;
use crate::ui::{self, ns, view};

pub struct MachineIvars {
    /// The guest's screen fills the window: no status bar, no home indicator.
    full: Cell<bool>,
    /// The view's width at the last layout.
    width: Cell<f64>,
}

define_class!(
    /// The machine side's view controller. Its own class only to hide the
    /// status bar and the home indicator in full screen.
    #[unsafe(super(UIViewController))]
    #[thread_kind = MainThreadOnly]
    #[name = "IRISMachineController"]
    #[ivars = MachineIvars]
    pub struct MachineController;

    unsafe impl NSObjectProtocol for MachineController {}

    impl MachineController {
        #[unsafe(method(prefersStatusBarHidden))]
        fn prefers_status_bar_hidden(&self) -> bool {
            self.ivars().full.get()
        }

        #[unsafe(method(prefersHomeIndicatorAutoHidden))]
        fn prefers_home_indicator_hidden(&self) -> bool {
            self.ivars().full.get()
        }

        /// The machine side changed size (the library came or went, the
        /// window was resized or turned): the summary page may want the
        /// other layout. A stopped machine has no tick to notice it.
        #[unsafe(method(viewDidLayoutSubviews))]
        fn did_layout(&self) {
            // SAFETY: UIViewController's own method.
            let _: () = unsafe { msg_send![super(self), viewDidLayoutSubviews] };
            // The safe area's width: on iPadOS 26 the library floats over
            // this view, which keeps the window's width, and only its safe
            // area gives way.
            let width = self.view().map_or(0.0, |v| {
                let i = v.safeAreaInsets();
                v.bounds().size.width - i.left - i.right
            });
            if self.ivars().width.replace(width) != width {
                crate::app::later(crate::app::refresh);
            }
        }
    }
);

define_class!(
    /// The window's root: a split view whose only addition is answering
    /// iPadOS's question whether to lock the pointer, which is asked of the
    /// root view controller.
    #[unsafe(super(UISplitViewController, UIViewController))]
    #[thread_kind = MainThreadOnly]
    #[name = "IRISSplitController"]
    pub struct SplitController;

    unsafe impl NSObjectProtocol for SplitController {}

    impl SplitController {
        #[unsafe(method(prefersPointerLocked))]
        fn prefers_pointer_locked(&self) -> bool {
            crate::capture::captured()
        }
    }

    /// Its own delegate, to say which page is in front the first time it is
    /// one column (an iPhone at launch): the library, unless a machine
    /// runs. UIKit would put the machine's there, and an iPhone would open
    /// on a machine nobody picked. After that UIKit's choice stands, so an
    /// iPad window narrowed over a machine's page stays on it.
    unsafe impl UISplitViewControllerDelegate for SplitController {
        #[unsafe(method(splitViewController:topColumnForCollapsingToProposedTopColumn:))]
        fn top_column(&self, _s: &UISplitViewController, proposed: UISplitViewControllerColumn) -> UISplitViewControllerColumn {
            if OPENED.replace(true) || RUNNING.get() {
                proposed
            } else {
                UISplitViewControllerColumn::Primary
            }
        }
    }
);

thread_local! {
    /// Whether a machine runs, for the split view's delegate.
    static RUNNING: Cell<bool> = const { Cell::new(false) };
    /// Whether the split view has been one column before.
    static OPENED: Cell<bool> = const { Cell::new(false) };
}

impl MachineController {
    fn new(mtm: MainThreadMarker) -> Retained<Self> {
        let this = mtm.alloc::<MachineController>().set_ivars(MachineIvars { full: Cell::new(false), width: Cell::new(0.0) });
        // SAFETY: UIViewController's designated initialiser with no nib.
        unsafe { msg_send![super(this), initWithNibName: std::ptr::null::<AnyObject>(), bundle: std::ptr::null::<AnyObject>()] }
    }
}

/// The window's width from which the library comes back beside a machine
/// that stopped (an iPad in landscape).
const LIBRARY_BESIDE: f64 = 1000.0;
/// The machine side's width below which the navigation bar has room for two
/// buttons and More (an iPhone, an iPad's narrowest Split View).
const SMALL_BAR: f64 = 600.0;
/// What a small bar keeps, of a stopped and of a running machine's toolbar;
/// the rest goes to the top of the More menu.
const SMALL_BAR_KEEPS: [&str; 4] = [tb::MACHINE_SETTINGS, tb::POWER_ON, tb::DISC, tb::SHUT_DOWN_GUEST];

/// The modifiers the keys bar latches: held down in the guest from one tap
/// to the next. As an SGI keyboard has them on its caps, which has no
/// Command or Windows key.
const LATCHES: [(&str, GuestKey); 3] =
    [("Ctrl", GuestKey::ControlLeft), ("Alt", GuestKey::AltLeft), ("Shift", GuestKey::ShiftLeft)];

pub struct MainWindow {
    /// Held for the shell's life: the scene keeps only a weak hold on it.
    pub window: Retained<UIWindow>,
    split: Retained<UISplitViewController>,
    pub machine: Retained<MachineController>,
    machine_nav: Retained<UINavigationController>,
    library: Library,
    pub display: Retained<DisplayView>,
    /// Head 1, beside it while a second board is fitted.
    pub display1: Retained<DisplayView>,
    screens: Retained<UIStackView>,
    pub keyboard: Retained<KeyInputView>,
    summary: Retained<UIScrollView>,
    summary_page: RefCell<Option<Retained<UIStackView>>>,
    last_overview: RefCell<Option<Option<iris_gui_core::controller::overview::Overview>>>,
    summary_tab: Cell<usize>,
    /// The width the summary page was built for.
    summary_width: Cell<crate::summary::Width>,
    /// Whether the machine was running at the last refresh, to move the
    /// library aside when it starts and back when it stops.
    was_running: Cell<bool>,
    /// The window was narrow at the last refresh (`fit_library`).
    narrow: Cell<Option<bool>>,
    keys_bar: Retained<UIView>,
    latches: Vec<(GuestKey, Retained<UIButton>)>,
    status: Retained<UIStackView>,
    status_label: Retained<UILabel>,
    lights: Retained<UIStackView>,
    light_buttons: RefCell<Vec<(DeviceLight, Retained<UIButton>)>>,
    progress: Retained<UIProgressView>,
    progress_label: Retained<UILabel>,
    progress_cancel: Retained<UIButton>,
    toast: Retained<UILabel>,
    toast_seq: Cell<u64>,
    exit_full: Retained<UIButton>,
    capture: Retained<UIButton>,
    /// The display's top and bottom: below the navigation bar and above the
    /// keys bar, or the whole view in full screen.
    edges: [Retained<objc2_ui_kit::NSLayoutConstraint>; 4],
    /// The toolbar layout the bar was built for, and whether as a small bar.
    layout: RefCell<(Vec<&'static str>, bool)>,
    /// The toolbar's buttons a small bar left out, for the More menu.
    overflow: RefCell<Vec<&'static str>>,
    bar_items: RefCell<Vec<(&'static str, Retained<UIBarButtonItem>)>>,
}

/// Pin `v`'s sides to `to`'s safe area: on iPadOS 26 the sidebar floats
/// over the machine side, which only the safe area leaves out.
fn pin_edges(v: &UIView, to: &UIView) {
    v.setTranslatesAutoresizingMaskIntoConstraints(false);
    let safe = to.safeAreaLayoutGuide();
    v.leadingAnchor().constraintEqualToAnchor(&safe.leadingAnchor()).setActive(true);
    v.trailingAnchor().constraintEqualToAnchor(&safe.trailingAnchor()).setActive(true);
}

impl MainWindow {
    /// `heads`: where each head's frames are drawn (`FrameSink::present_directly`).
    pub fn new(mtm: MainThreadMarker, scene: &UIWindowScene, heads: [std::sync::Arc<iris_gui_core::controller::display::DirectHead>; 2]) -> Self {
        let window = UIWindow::initWithWindowScene(mtm.alloc(), scene);

        // The library, in the sidebar, with New Machine and New Folder.
        let library = Library::new(mtm);
        let lib_vc = UIViewController::new(mtm);
        lib_vc.setView(Some(&library.table));
        lib_vc.navigationItem().setTitle(Some(&ns(&t!("app-name"))));
        let new_machine = ui::command_action(&t!("tb-new-machine"), ui::icon(Icon::NewMachine), m::NEW_MACHINE);
        let new_folder = ui::command_action(&t!("mb-new-folder"), ui::icon(Icon::NewFolder), m::NEW_FOLDER);
        lib_vc.navigationItem().setRightBarButtonItems(Some(&NSArray::from_retained_slice(&[
            UIBarButtonItem::initWithPrimaryAction(mtm.alloc(), Some(&new_machine)),
            UIBarButtonItem::initWithPrimaryAction(mtm.alloc(), Some(&new_folder)),
        ])));
        let lib_nav = UINavigationController::initWithRootViewController(mtm.alloc(), &lib_vc);

        // The machine side.
        let machine = MachineController::new(mtm);
        let root = machine.view().expect("a view controller's view");
        root.setBackgroundColor(Some(&UIColor::systemBackgroundColor()));
        let safe = root.safeAreaLayoutGuide();

        // The status bar, at the foot.
        let status_label = ui::secondary("");
        status_label.setNumberOfLines(1);
        let lights = ui::stack(&[], false, 4.0);
        let progress = UIProgressView::new(mtm);
        progress.setHidden(true);
        progress.setTranslatesAutoresizingMaskIntoConstraints(false);
        progress.widthAnchor().constraintEqualToConstant(120.0).setActive(true);
        let progress_label = ui::secondary("");
        progress_label.setHidden(true);
        let progress_cancel = ui::command_button(&t!("convert-cancel"), None, iris_gui_core::controller::convert::CANCEL_ID);
        progress_cancel.setHidden(true);
        let spacer = UIView::new(mtm);
        spacer.setContentHuggingPriority_forAxis(1.0, objc2_ui_kit::UILayoutConstraintAxis::Horizontal);
        let status = ui::stack(
            &[view(&status_label), spacer, view(&progress), view(&progress_label), view(&progress_cancel), view(&lights)],
            false,
            10.0,
        );
        status.setLayoutMarginsRelativeArrangement(true);
        status.setDirectionalLayoutMargins(objc2_ui_kit::NSDirectionalEdgeInsets { top: 4.0, leading: 16.0, bottom: 4.0, trailing: 12.0 });
        status.setBackgroundColor(Some(&UIColor::secondarySystemBackgroundColor()));
        root.addSubview(&status);
        pin_edges(&status, &root);
        // Above the on-screen keyboard when it is up (the guide is the safe
        // area's foot otherwise), so the screen and the keys bar stay in view.
        status.bottomAnchor().constraintEqualToAnchor(&root.keyboardLayoutGuide().topAnchor()).setActive(true);
        status.heightAnchor().constraintEqualToConstant(36.0).setActive(true);

        // The keys bar, above it while the machine runs.
        let mut latches = Vec::new();
        let mut keys: Vec<Retained<UIView>> = Vec::new();
        keys.push(view(&ui::command_button("Esc", None, m::SEND_ESC)));
        for (title, key) in LATCHES {
            let b = ui::plain_button(title, None, move || crate::app::toggle_latch(key));
            ui::set_id(&b, &format!("keys.latch:{title}"));
            keys.push(view(&b));
            latches.push((key, b));
        }
        keys.push(view(&ui::command_button("Ctrl+Alt+Del", None, m::SEND_CAD)));
        let fkeys = ui::plain_button("F1\u{2013}F12", None, || {});
        let items: Vec<Retained<UIMenuElement>> = (1..=12)
            .map(|n| ui::element(ui::action(&format!("F{n}"), None, move || crate::app::tap_key(function_key(n)))))
            .collect();
        fkeys.setMenu(Some(&ui::menu("", None, items)));
        fkeys.setShowsMenuAsPrimaryAction(true);
        keys.push(view(&fkeys));
        // Capture and the keyboard stay in sight at the far end; the keys
        // scroll beside them.
        let mut ends: Vec<Retained<UIView>> = Vec::new();
        // Capture: the trackpad or mouse to the guest outright (capture.rs).
        let capture = ui::plain_button("", ui::symbol("cursorarrow.rays"), crate::app::toggle_capture);
        capture.setAccessibilityLabel(Some(&ns(&t!("tb-capture"))), mtm);
        ui::set_id(&capture, "keys.capture");
        ends.push(view(&capture));
        let kb = ui::plain_button("", ui::symbol("keyboard"), crate::app::toggle_keyboard);
        kb.setAccessibilityLabel(Some(&ns(&t!("ipad-keyboard"))), mtm);
        ends.push(view(&kb));
        let keys_row = ui::stack(&keys, false, 2.0);
        keys_row.setLayoutMarginsRelativeArrangement(true);
        keys_row.setDirectionalLayoutMargins(objc2_ui_kit::NSDirectionalEdgeInsets { top: 2.0, leading: 8.0, bottom: 2.0, trailing: 8.0 });
        // The row scrolls sideways where there is less room than keys (an
        // iPhone held upright).
        let scroll = UIScrollView::new(mtm);
        scroll.setShowsHorizontalScrollIndicator(false);
        scroll.setTranslatesAutoresizingMaskIntoConstraints(false);
        keys_row.setTranslatesAutoresizingMaskIntoConstraints(false);
        scroll.addSubview(&keys_row);
        {
            let (content, frame) = (scroll.contentLayoutGuide(), scroll.frameLayoutGuide());
            keys_row.leadingAnchor().constraintEqualToAnchor(&content.leadingAnchor()).setActive(true);
            keys_row.trailingAnchor().constraintEqualToAnchor(&content.trailingAnchor()).setActive(true);
            keys_row.topAnchor().constraintEqualToAnchor(&content.topAnchor()).setActive(true);
            keys_row.bottomAnchor().constraintEqualToAnchor(&content.bottomAnchor()).setActive(true);
            keys_row.heightAnchor().constraintEqualToAnchor(&frame.heightAnchor()).setActive(true);
        }
        for k in keys.iter().chain(&ends) {
            k.setContentHuggingPriority_forAxis(999.0, objc2_ui_kit::UILayoutConstraintAxis::Horizontal);
            k.setContentCompressionResistancePriority_forAxis(1000.0, objc2_ui_kit::UILayoutConstraintAxis::Horizontal);
        }
        let ends = ui::stack(&ends, false, 2.0);
        ends.setTranslatesAutoresizingMaskIntoConstraints(false);
        let keys_bar = UIView::new(mtm);
        keys_bar.setBackgroundColor(Some(&UIColor::secondarySystemBackgroundColor()));
        keys_bar.addSubview(&scroll);
        keys_bar.addSubview(&ends);
        for v in [view(&scroll), view(&ends)] {
            v.topAnchor().constraintEqualToAnchor(&keys_bar.topAnchor()).setActive(true);
            v.bottomAnchor().constraintEqualToAnchor(&keys_bar.bottomAnchor()).setActive(true);
        }
        scroll.leadingAnchor().constraintEqualToAnchor(&keys_bar.leadingAnchor()).setActive(true);
        scroll.trailingAnchor().constraintEqualToAnchor(&ends.leadingAnchor()).setActive(true);
        ends.trailingAnchor().constraintEqualToAnchor_constant(&keys_bar.trailingAnchor(), -8.0).setActive(true);
        root.addSubview(&keys_bar);
        pin_edges(&keys_bar, &root);
        keys_bar.bottomAnchor().constraintEqualToAnchor(&status.topAnchor()).setActive(true);
        keys_bar.heightAnchor().constraintEqualToConstant(40.0).setActive(true);

        // The guest's screens, between the top and the keys bar: head 0,
        // and head 1 beside it while a second board is fitted.
        let [head0, head1] = heads;
        let display = DisplayView::new(mtm, 0, head0);
        let display1 = DisplayView::new(mtm, 1, head1);
        display1.setHidden(true);
        let screens = ui::stack(&[view(&display), view(&display1)], false, 8.0);
        screens.setDistribution(objc2_ui_kit::UIStackViewDistribution::FillEqually);
        screens.setAlignment(objc2_ui_kit::UIStackViewAlignment::Fill);
        root.addSubview(&screens);
        pin_edges(&screens, &root);
        let below_bar = screens.topAnchor().constraintEqualToAnchor(&safe.topAnchor());
        below_bar.setActive(true);
        let to_top = screens.topAnchor().constraintEqualToAnchor(&root.topAnchor());
        // Above the keys bar, or to the very bottom in full screen.
        let above_keys = screens.bottomAnchor().constraintEqualToAnchor(&keys_bar.topAnchor());
        above_keys.setActive(true);
        let to_bottom = screens.bottomAnchor().constraintEqualToAnchor(&root.bottomAnchor());
        let keyboard = KeyInputView::new(mtm);
        keyboard.setAlpha(0.0);
        root.addSubview(&keyboard);

        // The summary page, between the top and the status bar.
        let summary = UIScrollView::new(mtm);
        summary.setAlwaysBounceVertical(true);
        root.addSubview(&summary);
        pin_edges(&summary, &root);
        summary.topAnchor().constraintEqualToAnchor(&safe.topAnchor()).setActive(true);
        summary.bottomAnchor().constraintEqualToAnchor(&status.topAnchor()).setActive(true);

        // Toasts, over the top of the machine side.
        let toast = UILabel::new(mtm);
        // SAFETY: plain setters with system fonts and colours.
        unsafe {
            toast.setFont(Some(&UIFont::systemFontOfSize(14.0)));
            toast.setTextColor(Some(&UIColor::whiteColor()));
        }
        toast.setBackgroundColor(Some(&UIColor::colorWithWhite_alpha(0.1, 0.85)));
        toast.setTextAlignment(objc2_ui_kit::NSTextAlignment::Center);
        toast.setNumberOfLines(0);
        toast.layer().setCornerRadius(12.0);
        toast.setClipsToBounds(true);
        toast.setAlpha(0.0);
        toast.setTranslatesAutoresizingMaskIntoConstraints(false);
        root.addSubview(&toast);
        toast.centerXAnchor().constraintEqualToAnchor(&root.centerXAnchor()).setActive(true);
        toast.topAnchor().constraintEqualToAnchor_constant(&safe.topAnchor(), 12.0).setActive(true);
        toast.widthAnchor().constraintLessThanOrEqualToConstant(520.0).setActive(true);
        // Centred, so this keeps both ends on a phone's screen.
        toast.leadingAnchor().constraintGreaterThanOrEqualToAnchor_constant(&safe.leadingAnchor(), 12.0).setActive(true);
        toast.heightAnchor().constraintGreaterThanOrEqualToConstant(36.0).setActive(true);

        // In full screen, a small button in the corner brings the bars back.
        // In the safe area's corner, not the screen's: an open iPhone Duo keeps
        // its strip with the clock, hidden status bar or not, and takes the
        // touches there.
        let exit_full = ui::command_button("", ui::symbol("arrow.down.right.and.arrow.up.left"), tb::FULL_SCREEN);
        exit_full.setAlpha(0.6);
        exit_full.setHidden(true);
        exit_full.setTranslatesAutoresizingMaskIntoConstraints(false);
        root.addSubview(&exit_full);
        exit_full.topAnchor().constraintEqualToAnchor_constant(&safe.topAnchor(), 8.0).setActive(true);
        exit_full.trailingAnchor().constraintEqualToAnchor_constant(&safe.trailingAnchor(), -8.0).setActive(true);

        let machine_nav = UINavigationController::initWithRootViewController(mtm.alloc(), &machine);
        let split: Retained<UISplitViewController> = {
            let this = mtm.alloc::<SplitController>().set_ivars(());
            // SAFETY: UISplitViewController's designated initialiser.
            let s: Retained<SplitController> = unsafe { msg_send![super(this), initWithStyle: UISplitViewControllerStyle::DoubleColumn] };
            // Held weakly, and it is the controller itself.
            s.setDelegate(Some(objc2::runtime::ProtocolObject::from_ref(&*s)));
            Retained::into_super(s)
        };
        split.setViewController_forColumn(Some(&lib_nav), UISplitViewControllerColumn::Primary);
        split.setViewController_forColumn(Some(&machine_nav), UISplitViewControllerColumn::Secondary);
        split.setPreferredDisplayMode(UISplitViewControllerDisplayMode::OneBesideSecondary);
        // Beside the machine or over it: `fit_library` decides by width.
        split.setPreferredPrimaryColumnWidth(300.0);
        window.setRootViewController(Some(&split));
        window.makeKeyAndVisible();

        Self {
            window,
            split,
            machine,
            machine_nav,
            library,
            display,
            display1,
            screens,
            keyboard,
            summary,
            summary_page: RefCell::new(None),
            last_overview: RefCell::new(None),
            summary_tab: Cell::new(0),
            summary_width: Cell::default(),
            was_running: Cell::new(false),
            narrow: Cell::new(None),
            keys_bar,
            latches,
            status,
            status_label,
            lights,
            light_buttons: RefCell::new(Vec::new()),
            progress,
            progress_label,
            progress_cancel,
            toast,
            toast_seq: Cell::new(0),
            exit_full,
            capture,
            edges: [below_bar, above_keys, to_top, to_bottom],
            layout: RefCell::new((Vec::new(), false)),
            overflow: RefCell::new(Vec::new()),
            bar_items: RefCell::new(Vec::new()),
        }
    }

    pub fn presenter(&self) -> Retained<UIViewController> {
        Retained::into_super(self.split.clone())
    }

    pub fn set_summary_tab(&self, tab: usize) {
        self.summary_tab.set(tab);
        *self.last_overview.borrow_mut() = None;
    }

    /// Show `text` over the top of the machine side for a few seconds.
    pub fn toast(&self, text: &str) {
        let seq = self.toast_seq.get() + 1;
        self.toast_seq.set(seq);
        self.toast.setText(Some(&ns(&format!("   {text}   "))));
        self.toast.setAlpha(1.0);
        crate::app::after(std::time::Duration::from_secs(4), move || crate::app::toast_expired(seq));
    }

    pub fn clear_toast(&self, seq: u64) {
        if self.toast_seq.get() == seq {
            self.toast.setAlpha(0.0);
        }
    }

    pub fn set_latch(&self, key: GuestKey, on: bool) {
        for (k, b) in &self.latches {
            if *k == key {
                b.setSelected(on);
                b.setBackgroundColor(Some(&*if on { UIColor::systemFillColor() } else { UIColor::clearColor() }));
            }
        }
    }

    pub fn refresh(&self, mtm: MainThreadMarker, app: &AppController) {
        let running = app.session().is_running() || app.session().run_state() == RunState::Starting;
        let full = running && app.display().fullscreen();

        self.fit_library();
        self.library.refresh(app.library());

        // Title and toolbar.
        let item = self.machine.navigationItem();
        let title = app.selected().map(str::to_string).unwrap_or_else(|| t!("app-name"));
        item.setTitle(Some(&ns(&title)));
        let width = self.machine.ivars().width.get();
        // Before the machine's page has been laid out (its first push on an
        // iPhone) its width is unknown: one column is a narrow window.
        let small = if width > 0.0 { width < SMALL_BAR } else { self.split.isCollapsed() };
        let mut buttons = app.toolbar_layout();
        // A state that lacks a disk could not be gone back to safely.
        buttons.retain(|id| *id != tb::SAVE_STATE || app.states_hold_disks());
        let layout = (buttons, small);
        if *self.layout.borrow() != layout {
            self.build_bar(mtm, &layout.0, layout.1);
            *self.layout.borrow_mut() = layout;
        }
        for (id, b) in self.bar_items.borrow().iter() {
            let on = app.command_enabled(id) == Enabled::Yes;
            b.setEnabled(on);
            if let Some(control) = b.customView().and_then(|v| v.downcast::<objc2_ui_kit::UIControl>().ok()) {
                control.setEnabled(on);
            }
            if *id == tb::POWER_ON {
                b.setAccessibilityLabel(Some(&ns(&app.power_on_label())), mtm);
            }
        }

        // Stopped: the summary page; running: the screen and its bars.
        self.summary.setHidden(running);
        self.screens.setHidden(!running);
        self.keys_bar.setHidden(!running || full);
        self.status.setHidden(full);
        if !running {
            // The page's shape follows its width (two columns once the
            // machine side has room for them); it is rebuilt when the
            // width crosses into another shape.
            let width = crate::summary::Width::of(self.summary.bounds().size.width);
            let o = app.overview();
            if self.last_overview.borrow().as_ref() != Some(&o) || self.summary_width.get() != width {
                self.summary_width.set(width);
                self.show_summary(o.as_ref());
                *self.last_overview.borrow_mut() = Some(o);
            }
        }
        RUNNING.set(running);
        // A machine starting takes the whole width for its screen; one
        // stopping gives the library back where the window is wide enough to
        // show it beside. In between the sidebar button decides.
        if self.was_running.replace(running) != running {
            if running {
                self.to_machine();
            } else if self.window.bounds().size.width >= LIBRARY_BESIDE {
                self.split.showColumn(UISplitViewControllerColumn::Primary);
            }
        }
        self.display.set_overlay(app.display_overlay().as_deref());
        for d in [&self.display, &self.display1] {
            d.set_sizing(iris_gui_core::controller::display::sizing(app.prefs()), app.prefs().display_filter);
        }
        // Capture: the button shows whether the guest has the pointer, and
        // is there to use only with a mouse or trackpad attached.
        let captured = running && app.display().captured();
        if crate::capture::set_captured(captured) {
            self.split.setNeedsUpdateOfPrefersPointerLocked();
        }
        self.capture.setSelected(captured);
        self.capture.setEnabled(captured || crate::capture::mouse_present());
        let dual = running && app.session().dual_head();
        if self.display1.isHidden() == dual {
            self.display1.setHidden(!dual);
        }

        // Full screen: no bars at all, and a way back in the corner.
        if self.machine.ivars().full.replace(full) != full {
            self.machine_nav.setNavigationBarHidden_animated(full, true);
            if full {
                self.to_machine();
            }
            let [below_bar, above_keys, to_top, to_bottom] = &self.edges;
            for c in [below_bar, above_keys] {
                c.setActive(!full);
            }
            for c in [to_top, to_bottom] {
                c.setActive(full);
            }
            // Black around the picture, where the bars were.
            if let Some(v) = self.machine.view() {
                v.setBackgroundColor(Some(&*if full { UIColor::blackColor() } else { UIColor::systemBackgroundColor() }));
            }
            self.machine.setNeedsStatusBarAppearanceUpdate();
            self.machine.setNeedsUpdateOfHomeIndicatorAutoHidden();
        }
        // The split view shows the bar again when it expands (an iPhone Duo
        // unfolding), so full screen hides it whenever it is back.
        if full && !self.machine_nav.isNavigationBarHidden() {
            self.machine_nav.setNavigationBarHidden_animated(true, false);
        }
        self.exit_full.setHidden(!full);

        self.refresh_status(mtm, app);
    }

    /// The library beside the machine in a wide window; in a narrow one
    /// (portrait, Split View) it slides over on demand and the machine has
    /// the whole width, as in Files and Mail. Set when the width class
    /// changes, so the sidebar button's choice holds in between.
    fn fit_library(&self) {
        use objc2_ui_kit::UISplitViewControllerSplitBehavior as B;
        let width = self.window.bounds().size.width;
        if width <= 0.0 {
            return;
        }
        let narrow = width < LIBRARY_BESIDE;
        if self.narrow.replace(Some(narrow)) == Some(narrow) {
            return;
        }
        if narrow {
            self.split.setPreferredSplitBehavior(B::Overlay);
            self.split.setPreferredDisplayMode(UISplitViewControllerDisplayMode::SecondaryOnly);
        } else {
            self.split.setPreferredSplitBehavior(B::Tile);
            self.split.setPreferredDisplayMode(UISplitViewControllerDisplayMode::OneBesideSecondary);
        }
    }

    /// Give the machine the window: the library steps aside, or as one
    /// column (where hiding the first page does nothing) the machine's page
    /// is pushed.
    fn to_machine(&self) {
        if self.split.isCollapsed() {
            self.split.showColumn(UISplitViewControllerColumn::Secondary);
        } else {
            self.split.hideColumn(UISplitViewControllerColumn::Primary);
        }
    }

    /// Show or hide the library, as its button does.
    pub fn show_library(&self, show: bool) {
        if show {
            self.split.showColumn(UISplitViewControllerColumn::Primary);
        } else {
            self.to_machine();
        }
    }

    /// A machine was picked in the library: over the machine, it gets out
    /// of the way; as one column, the machine's page comes.
    pub fn chose_machine(&self) {
        if self.narrow.get() == Some(true) || self.split.isCollapsed() {
            self.to_machine();
        }
    }

    fn show_summary(&self, o: Option<&iris_gui_core::controller::overview::Overview>) {
        if let Some(old) = self.summary_page.borrow_mut().take() {
            old.removeFromSuperview();
        }
        let wide = self.summary_width.get() == crate::summary::Width::Wide;
        let page = crate::summary::build(o, self.summary_tab.get(), self.summary_width.get());
        page.setTranslatesAutoresizingMaskIntoConstraints(false);
        self.summary.addSubview(&page);
        let guide = self.summary.contentLayoutGuide();
        let frame = self.summary.frameLayoutGuide();
        if o.is_some() {
            page.topAnchor().constraintEqualToAnchor_constant(&guide.topAnchor(), 24.0).setActive(true);
            page.bottomAnchor().constraintEqualToAnchor_constant(&guide.bottomAnchor(), -24.0).setActive(true);
        } else {
            // No machine: its message and button, in the middle.
            guide.heightAnchor().constraintEqualToAnchor(&frame.heightAnchor()).setActive(true);
            page.centerYAnchor().constraintEqualToAnchor(&frame.centerYAnchor()).setActive(true);
        }
        page.centerXAnchor().constraintEqualToAnchor(&frame.centerXAnchor()).setActive(true);
        page.widthAnchor().constraintLessThanOrEqualToConstant(if wide { 1100.0 } else { 700.0 }).setActive(true);
        page.widthAnchor().constraintLessThanOrEqualToAnchor_constant(&frame.widthAnchor(), -48.0).setActive(true);
        // As wide as there is room for, up to the cap: above the stack's own
        // wish to hug its content.
        let wide = page.widthAnchor().constraintEqualToAnchor_constant(&frame.widthAnchor(), -48.0);
        wide.setPriority(999.0);
        wide.setActive(true);
        *self.summary_page.borrow_mut() = Some(page);
    }

    /// The toolbar's buttons a small bar has no room for.
    pub fn overflow(&self) -> Vec<&'static str> {
        self.overflow.borrow().clone()
    }

    /// The navigation bar's buttons for `layout`, then More. A `small` bar
    /// keeps `SMALL_BAR_KEEPS` and leaves the rest to the More menu.
    fn build_bar(&self, mtm: MainThreadMarker, layout: &[&'static str], small: bool) {
        let keys = KeyMap::default();
        let mut items: Vec<Retained<UIBarButtonItem>> = Vec::new();
        let mut kept = Vec::new();
        let mut overflow = Vec::new();
        for &id in layout.iter().rev() {
            if matches!(id, tb::SHOW_LIBRARY | tb::TITLE | tb::GAP) {
                continue;
            }
            if small && !SMALL_BAR_KEEPS.contains(&id) {
                overflow.insert(0, id);
                continue;
            }
            let Some(tip) = commands::tip(id, &keys) else { continue };
            let primary = ui::command_action(&tip.tooltip, ui::icon(tip.icon), id);
            let b = match id {
                // The disc button opens the disc menu, as on the Mac.
                tb::DISC => {
                    let b = UIBarButtonItem::initWithImage_menu(mtm.alloc(), ui::icon(tip.icon).as_deref(), Some(&ui::menu("", None, vec![ui::deferred(disc_menu)])));
                    b.setTitle(Some(&ns(&tip.tooltip)));
                    b
                }
                _ => {
                    let extra = commands::toolbar_menu(id);
                    if let Some(held) = commands::held(id) {
                        let button = ui::held_button(mtm, ui::icon(tip.icon), &tip.tooltip, id, held);
                        let b = UIBarButtonItem::initWithCustomView(mtm.alloc(), &button);
                        b.setTitle(Some(&ns(&tip.tooltip)));
                        b
                    } else if extra.is_empty() {
                        UIBarButtonItem::initWithPrimaryAction(mtm.alloc(), Some(&primary))
                    } else {
                        // A long press shows the forced version (Reset).
                        let menu = ui::menu("", None, vec![ui::deferred(move || enabled_entries(&extra))]);
                        UIBarButtonItem::initWithPrimaryAction_menu(mtm.alloc(), Some(&primary), Some(&menu))
                    }
                }
            };
            b.setAccessibilityIdentifier(Some(&ns(id)));
            kept.push((id, b.clone()));
            items.push(b);
        }
        let more = UIBarButtonItem::initWithImage_menu(mtm.alloc(), ui::symbol("ellipsis.circle").as_deref(), Some(&ui::menu("", None, vec![ui::deferred(more_menu)])));
        more.setAccessibilityIdentifier(Some(&ns("toolbar.more")));
        items.insert(0, more);
        self.machine.navigationItem().setRightBarButtonItems(Some(&NSArray::from_retained_slice(&items)));
        *self.bar_items.borrow_mut() = kept;
        *self.overflow.borrow_mut() = overflow;
    }

    fn refresh_status(&self, mtm: MainThreadMarker, app: &AppController) {
        let bar = app.status_bar();
        let mut parts: Vec<String> = Vec::new();
        let plain_running = bar.run_state == RunState::Running && bar.run_label == t!("status-running");
        if !plain_running {
            parts.push(bar.run_label.clone());
        }
        if let Some(p) = &bar.cpu_pending {
            parts.push(p.clone());
        }
        if bar.unsaved {
            parts.push("\u{2022}".into());
        }
        if let Some(m) = &bar.mips {
            parts.push(m.clone());
        }
        let text = parts.join("   ");
        if self.status_label.text().map(|t| t.to_string()).unwrap_or_default() != text {
            self.status_label.setText(Some(&ns(&text)));
        }

        // A disk conversion or the disks syncing after a stop.
        if let Some(job) = app.conversion() {
            let f = job.progress.fraction().unwrap_or(0.0);
            self.progress.setHidden(false);
            self.progress.setProgress(f as f32);
            self.progress_label.setText(Some(&ns(&format!("{}  {:.0}%", job.label, f * 100.0))));
            self.progress_label.setHidden(false);
            self.progress_cancel.setHidden(!job.can_cancel || job.cancel_requested);
        } else if let Some(p) = app.session().syncing() {
            self.progress.setHidden(false);
            self.progress.setProgress(p.overall());
            let mut t = format!("{:.0}%", p.overall() * 100.0);
            if p.total > 1 {
                t = format!("{t}  {}", t!("modal-sync-disk", disk = (p.disk + 1).min(p.total), total = p.total));
            }
            self.progress_label.setText(Some(&ns(&t)));
            self.progress_label.setHidden(false);
            self.progress_cancel.setHidden(true);
        } else {
            self.progress.setHidden(true);
            self.progress_label.setHidden(true);
            self.progress_cancel.setHidden(true);
        }

        // The lights: a button each. A device's opens its menu; the others
        // run the command they stand for.
        let mut buttons = self.light_buttons.borrow_mut();
        let same = buttons.len() == bar.lights.len() && buttons.iter().zip(&bar.lights).all(|((a, _), b)| a.id == b.id);
        if !same {
            for (_, b) in buttons.drain(..) {
                b.removeFromSuperview();
            }
            for l in &bar.lights {
                let b = ui::command_button("", ui::icon(l.icon), &l.id);
                if let Some(group) = app.light_menu(&l.id) {
                    let id = l.id.clone();
                    let _ = group;
                    b.setMenu(Some(&ui::menu("", None, vec![ui::deferred(move || {
                        crate::app::light_menu(&id).map(|g| g.entries.iter().map(|e| ui::element(ui::entry_action(e))).collect()).unwrap_or_default()
                    })])));
                    b.setShowsMenuAsPrimaryAction(true);
                }
                self.lights.addArrangedSubview(&b);
                buttons.push((l.clone(), b));
            }
        }
        for ((old, b), l) in buttons.iter_mut().zip(&bar.lights) {
            if *old == *l && b.tag() == 1 {
                continue;
            }
            b.setTag(1);
            let color = match l.state {
                LightState::Off => UIColor::tertiaryLabelColor(),
                LightState::Idle => UIColor::secondaryLabelColor(),
                LightState::Reading | LightState::Active => UIColor::systemGreenColor(),
                LightState::Writing => UIColor::systemOrangeColor(),
                LightState::Fault => UIColor::systemRedColor(),
            };
            // SAFETY: a plain setter.
            unsafe { b.setTintColor(Some(&color)) };
            b.setAccessibilityLabel(Some(&ns(&l.tooltip)), mtm);
            if let Some(c) = b.configuration() {
                c.setTitle(l.badge.as_deref().map(ns).as_deref());
                c.setBaseForegroundColor(Some(&color));
                b.setConfiguration(Some(&c));
            }
            *old = l.clone();
        }
        let _ = mtm;
    }
}

/// The function key `n` (1 to 12).
fn function_key(n: u8) -> GuestKey {
    const F: [GuestKey; 12] = [
        GuestKey::F1, GuestKey::F2, GuestKey::F3, GuestKey::F4, GuestKey::F5, GuestKey::F6,
        GuestKey::F7, GuestKey::F8, GuestKey::F9, GuestKey::F10, GuestKey::F11, GuestKey::F12,
    ];
    F[(n.clamp(1, 12) - 1) as usize]
}

/// Entries the controller makes, greyed out where it says they cannot run.
fn enabled_entries(entries: &[MenuEntry]) -> Vec<Retained<UIMenuElement>> {
    entries
        .iter()
        .map(|e| {
            let mut e = e.clone();
            e.enabled = crate::app::enabled_reason(&e.id);
            ui::element(ui::entry_action(&e))
        })
        .collect()
}

/// A command as a menu entry, enabled as the controller says now.
fn entry(id: &str, label: String) -> Retained<UIMenuElement> {
    enabled_entries(&[MenuEntry { id: id.to_string(), label, tooltip: None, enabled: Enabled::Yes }]).remove(0)
}

fn disc_menu() -> Vec<Retained<UIMenuElement>> {
    crate::app::disk_menu()
        .unwrap_or_default()
        .iter()
        .filter(|g| g.icon == Icon::CdRom)
        .map(ui::group_menu)
        .collect()
}

fn saved_states_menu() -> Vec<Retained<UIMenuElement>> {
    let mut states = crate::app::saved_states();
    states.retain(|s| s.name != SUSPENDED);
    if states.is_empty() {
        let none = ui::action(&t!("ov-no-states"), None, || {});
        none.setAttributes(objc2_ui_kit::UIMenuElementAttributes::Disabled);
        return vec![ui::element(none)];
    }
    states
        .iter()
        .map(|s| {
            let items = vec![
                entry(&item::id(item::RESTORE_STATE, &s.name), t!("ov-restore")),
                entry(&item::id(item::RENAME_STATE, &s.name), t!("ov-rename")),
                entry(&item::id(item::DELETE_STATE, &s.name), t!("ov-delete")),
            ];
            Retained::into_super(ui::menu(&s.name, None, items))
        })
        .collect()
}

/// Everything the Mac's menu bar has that an iPad can do, by menu.
fn more_menu() -> Vec<Retained<UIMenuElement>> {
    let sub = |title: String, icon: &str, items: Vec<Retained<UIMenuElement>>| -> Retained<UIMenuElement> {
        Retained::into_super(ui::menu(&title, ui::symbol(icon), items))
    };
    let send = sub(
        t!("mb-send-key"),
        "keyboard",
        vec![entry(m::SEND_F11, "F11".into()), entry(m::SEND_CAD, "Ctrl+Alt+Del".into()), entry(m::SEND_ESC, "Esc".into())],
    );
    let (start, can_save) =
        crate::app::with_app(|app| (app.power_on_label(), app.states_hold_disks())).unwrap_or((t!("tb-power-on"), true));
    let mut states: Vec<Retained<UIMenuElement>> = Vec::new();
    if can_save {
        states.push(entry(tb::SAVE_STATE, t!("tb-save-state")));
    }
    states.push(Retained::into_super(ui::menu(&t!("tb-saved-states"), ui::symbol("square.stack.3d.up"), vec![ui::deferred(saved_states_menu)])));
    states.push(entry(tb::SCREENSHOT, t!("tb-screenshot")));
    let machine = sub(
        t!("mb-machine"),
        "desktopcomputer",
        vec![
            ui::section(vec![
                entry(tb::POWER_ON, start),
                entry(tb::SHUT_DOWN_GUEST, t!("tb-shut-down")),
                entry(tb::POWER_OFF, t!("tb-power-off")),
                entry(tb::RESTART, t!("tb-restart")),
                entry(tb::RESET, t!("tb-reset")),
            ]),
            ui::section(states),
            ui::section(vec![send, entry(tb::MACHINE_SETTINGS, t!("tb-settings"))]),
        ],
    );
    let devices = sub(t!("mb-devices"), "internaldrive", {
        let groups: Vec<_> = crate::app::disk_menu().unwrap_or_default().iter().map(ui::group_menu).collect();
        if groups.is_empty() {
            let none = ui::action(&t!("mb-devices"), None, || {});
            none.setAttributes(objc2_ui_kit::UIMenuElementAttributes::Disabled);
            vec![ui::element(none)]
        } else {
            groups
        }
    });
    let size = crate::app::display_size_item();
    let view_items = [(m::VIEW_ACTUAL, t!("prefs-display-actual")), (m::VIEW_FIT, t!("mb-view-fit")), (m::VIEW_STRETCH, t!("mb-view-stretch"))]
        .into_iter()
        .map(|(id, label)| {
            let a = ui::command_action(&label, None, id);
            ui::checked(&a, size == id);
            ui::element(a)
        })
        .collect::<Vec<_>>();
    let view_menu = sub(
        t!("mb-view"),
        "display",
        vec![ui::section(view_items), ui::section(vec![entry(tb::FULL_SCREEN, t!("tb-full-screen")), entry(tb::SERIAL_CONSOLE, t!("tb-serial-console"))])],
    );
    let file = sub(
        t!("mb-file"),
        "folder",
        vec![
            ui::section(vec![entry(m::NEW_MACHINE, t!("mb-new-machine")), entry(m::NEW_FOLDER, t!("mb-new-folder"))]),
            ui::section(vec![entry(m::DUPLICATE, t!("mb-duplicate")), entry(m::RENAME, t!("mb-rename")), entry(m::DELETE, t!("mb-delete"))]),
            ui::section(vec![entry(m::GRANT_FOLDER, t!("menu-file-grant-folder")), entry(m::SYNC_DISKS, t!("mb-sync-disks"))]),
        ],
    );
    let tools = sub(
        t!("mb-tools"),
        "wrench.and.screwdriver",
        vec![
            entry(m::CHECK_NETWORK, t!("mb-check-network")),
            entry(m::CAMERA_TEST, t!("mb-camera-test")),
            entry(m::BENCHMARK, t!("mb-benchmark")),
            entry(m::DIAGNOSTICS, t!("mb-diagnostics")),
            ui::section(vec![entry(m::RESET_NVRAM, t!("mb-reset-nvram")), entry(m::SET_MAC, t!("mb-set-mac"))]),
        ],
    );
    let mut help_items = vec![entry(m::GUIDE, t!("mb-guide"))];
    help_items.push(ui::section(HelpPage::all().into_iter().map(|p| entry(p.id(), p.menu_title())).collect()));
    help_items.push(entry(m::REPORT_ISSUE, t!("mb-report-issue")));
    let help = sub(t!("mb-help"), "questionmark.circle", help_items);
    // What a small bar left out and no menu below has (the others are in
    // Machine, View and File).
    let keys = KeyMap::default();
    let left_out: Vec<Retained<UIMenuElement>> = crate::app::toolbar_overflow()
        .into_iter()
        .filter(|id| *id == tb::BROWSE_FILES)
        .filter_map(|id| commands::tip(id, &keys).map(|tip| entry(id, tip.tooltip)))
        .collect();
    vec![
        ui::section(left_out),
        machine,
        devices,
        view_menu,
        file,
        tools,
        ui::section(vec![
            entry(m::APP_SETTINGS, t!("mb-app-settings")),
            entry(m::ABOUT, t!("mb-about", name = t!("app-name"))),
            help,
        ]),
    ]
}

#[allow(dead_code)]
fn unused(_: &UIView) {
    let _ = sel!(description);
    let _ = (GuestChord::F11, DisplayAction::Focus(true));
}
