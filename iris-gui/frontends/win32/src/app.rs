//! The application: its one app controller, the message loop, and the loop
//! of action -> effects -> refresh.
//!
//! The controller lives in a thread-local cell, borrowed only to apply an
//! action or tick and to refresh views. Effects run with no borrow held: a
//! dialog has a message loop of its own, and a wake that arrives while it is
//! up ticks the controllers as usual. Anything that finds the shell busy
//! queues itself with [`later`] instead of being dropped.

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};

use iris_gui_core::controller::app::{AppAction, AppController};
use iris_gui_core::controller::bench::BenchAction;
use iris_gui_core::controller::commands::{self, id_of, menu as m, ShellCommand};
use iris_gui_core::controller::create_disk::CreateDiskAction;
use iris_gui_core::controller::disk_browser::BrowserAction;
use iris_gui_core::controller::display::DisplayAction;
use iris_gui_core::controller::help::HelpPage;
use iris_gui_core::controller::ids::{item, toolbar as tb};
use iris_gui_core::controller::keys::KeyMap;
use iris_gui_core::controller::session::SessionEvent;
use iris_gui_core::controller::settings::Value;
use iris_gui_core::controller::{Answer, ChoiceSpec, Controller, Effect, Enabled, Notify};
use windows::Win32::Foundation::{HWND, LPARAM, WPARAM};
use windows::Win32::System::Com::{CoInitializeEx, COINIT_APARTMENTTHREADED};
use windows::Win32::UI::Controls::{InitCommonControlsEx, ICC_LISTVIEW_CLASSES, ICC_STANDARD_CLASSES, ICC_WIN95_CLASSES, INITCOMMONCONTROLSEX};
use windows::Win32::UI::WindowsAndMessaging::*;

use crate::menu::Item;
use crate::ui::Val;
use crate::views;
use crate::wake::WinWake;
use crate::window::MainWindow;

struct Shell {
    app: AppController,
    win: MainWindow,
    wake: Arc<WinWake>,
    /// The controller agreed to quit: the next close goes through.
    may_quit: bool,
    settings: Option<Rc<crate::forms::SettingsWindow>>,
    prefs: Option<Rc<crate::forms::PrefsWindow>>,
    new_machine: Option<Rc<crate::forms::NewMachineWindow>>,
    /// The blank-image form, shown while the controller has one.
    create_disk: Option<Rc<crate::forms::CreateDiskWindow>>,
    /// The disk browser, shown while the controller has one.
    browser: Option<Rc<crate::browser::BrowserWindow>>,
    /// The benchmark window; the shell owns its controller.
    bench: Option<Rc<crate::panels::BenchWindow>>,
    /// The windows that follow a controller of their own.
    serial: Option<Rc<crate::panels::SerialWindow>>,
    net: Option<Rc<crate::panels::NetWindow>>,
    camera: Option<Rc<crate::panels::CameraWindow>>,
    help: Vec<Rc<crate::panels::HelpWindow>>,
}

thread_local! {
    static SHELL: RefCell<Option<Shell>> = const { RefCell::new(None) };
    static MAIN: Cell<HWND> = const { Cell::new(HWND(std::ptr::null_mut())) };
    static LATER: RefCell<VecDeque<Box<dyn FnOnce()>>> = RefCell::default();
    /// `IRIS_WIN32_SCRIPT`, one step at a time (see `script_step`).
    static SCRIPT: RefCell<VecDeque<String>> = RefCell::default();
    /// When the one pending timed tick fires.
    static NEXT_TICK: Cell<Option<Instant>> = const { Cell::new(None) };
}

const TIMER_TICK: usize = 1;
const TIMER_SCRIPT: usize = 2;

/// Run `f` with the shell borrowed; `None` when it is busy (a handler that
/// ticks the app underneath) or not built yet.
fn with<R>(f: impl FnOnce(&mut Shell) -> R) -> Option<R> {
    SHELL.with(|s| s.try_borrow_mut().ok().and_then(|mut g| g.as_mut().map(f)))
}

fn busy() -> bool {
    SHELL.with(|s| s.try_borrow_mut().is_err())
}

/// The main window, the owner of dialogs and panels.
pub fn main_window() -> HWND {
    MAIN.with(|m| m.get())
}

/// Run `f` from a message of its own, once the handler on the stack returned.
pub fn later(f: impl FnOnce() + 'static) {
    LATER.with(|q| q.borrow_mut().push_back(Box::new(f)));
    unsafe {
        let _ = PostMessageW(Some(main_window()), crate::win::WM_APP_LATER, WPARAM(0), LPARAM(0));
    }
}

/// Run everything [`later`] queued before this call.
pub fn run_later() {
    let n = LATER.with(|q| q.borrow().len());
    for _ in 0..n {
        let Some(f) = LATER.with(|q| q.borrow_mut().pop_front()) else { break };
        f();
    }
}

/// What the item that starts the selected machine says.
pub fn start_label() -> String {
    with(|s| s.app.power_on_label()).unwrap_or_else(|| t!("tb-power-on"))
}

/// Whether a command can run now (menus ask as they open).
pub fn enabled(id: &str) -> bool {
    if HelpPage::from_id(id).is_some() {
        return true;
    }
    with(|s| s.app.command_enabled(id) == Enabled::Yes).unwrap_or(false)
}

/// Whether a menu item is ticked: the display size in use.
pub fn checked(id: &str) -> bool {
    [m::VIEW_ACTUAL, m::VIEW_FIT, m::VIEW_STRETCH].contains(&id) && with(|s| s.app.display_size_item() == id).unwrap_or(false)
}

/// The Devices menu: a submenu for each disk and CD-ROM, then what applies
/// to them all.
pub fn devices_menu() -> Vec<Item> {
    with(|s| {
        let mut items: Vec<Item> = s
            .app
            .disk_menu()
            .into_iter()
            .map(|g| Item::submenu(g.title, g.entries.into_iter().map(|e| Item::new(e.id, e.label).enabled(e.enabled.is_yes())).collect()))
            .collect();
        if !items.is_empty() {
            items.push(Item::separator());
        }
        for (label, id) in [
            (t!("tb-insert-disc"), tb::INSERT_DISC),
            (t!("tb-browse-files"), tb::BROWSE_FILES),
            (t!("mb-sync-disks"), m::SYNC_DISKS),
            (t!("mb-check-network"), m::CHECK_NETWORK),
        ] {
            items.push(Item::new(id, label).enabled(s.app.command_enabled(id) == Enabled::Yes));
        }
        items
    })
    .unwrap_or_default()
}

/// Select `name` and show it.
pub fn select_machine(name: String) {
    dispatch(AppAction::Select(name));
}

/// Something in the main window's views was used.
pub fn view_event(id: &str, v: Val) {
    if busy() {
        let id = id.to_string();
        return later(move || view_event(&id, v));
    }
    let owner = main_window();
    if let Some(name) = id.strip_prefix(views::SELECT) {
        match v {
            Val::Click => select_machine(name.to_string()),
            Val::Double => command(&item::id(item::START_MACHINE, name)),
            Val::Context => {
                let sections = with(|s| s.app.machine_menu(name)).unwrap_or_default();
                let mut items = Vec::new();
                for (i, section) in sections.into_iter().enumerate() {
                    if i > 0 {
                        items.push(Item::separator());
                    }
                    items.extend(section.into_iter().map(|e| Item::new(e.id, e.label).enabled(e.enabled.is_yes())));
                }
                if let Some(picked) = crate::menu::popup_at_cursor(owner, &items) {
                    command(&picked);
                }
            }
            _ => {}
        }
        return;
    }
    if let Some(folder) = id.strip_prefix(views::GROUP) {
        match v {
            Val::Click => dispatch(AppAction::ToggleFolder { folder: folder.to_string() }),
            Val::Context => {
                let items = [Item::new("rename", t!("mb-rename")), Item::new("delete", t!("mb-delete"))];
                match crate::menu::popup_at_cursor(owner, &items).as_deref() {
                    Some("rename") => dispatch(AppAction::RenameFolder { folder: folder.to_string() }),
                    Some("delete") => dispatch(AppAction::DeleteFolder { folder: folder.to_string() }),
                    _ => {}
                }
            }
            _ => {}
        }
        return;
    }
    if v != Val::Click {
        return;
    }
    if let Some(tab) = id.strip_prefix(views::TAB) {
        with(|s| s.win.set_tab(tab));
        return refresh();
    }
    if id == views::TITLE_MENU {
        return machines_menu();
    }
    if id == views::ADD_MENU {
        let items = [Item::new(m::NEW_MACHINE, t!("mb-new-machine")), Item::new(m::NEW_FOLDER, t!("mb-new-folder"))];
        return popup_under(views::ADD_MENU, &items);
    }
    if let Some(of) = id.strip_prefix(views::DROP) {
        let items: Vec<Item> = commands::toolbar_menu(of).into_iter().map(|e| Item::new(e.id.clone(), e.label).enabled(enabled(&e.id))).collect();
        return popup_under(of, &items);
    }
    if let Some(light) = id.strip_prefix(views::LIGHT) {
        // A disk's or CD-ROM's light opens its menu, above the light as a
        // tray's does; the others run what they stand for.
        let group = with(|s| s.app.light_menu(light)).flatten();
        return match group {
            Some(g) => {
                let mut items = vec![Item::heading(g.title), Item::separator()];
                items.extend(g.entries.into_iter().map(|e| Item::new(e.id, e.label).enabled(e.enabled.is_yes())));
                let at = with(|s| s.win.anchor(id)).flatten();
                let picked = match at {
                    // Rough height of the menu, so it opens upwards.
                    Some(r) => crate::menu::popup(owner, &items, r.left, r.top - 26 * items.len() as i32),
                    None => crate::menu::popup_at_cursor(owner, &items),
                };
                if let Some(p) = picked {
                    command(&p);
                }
            }
            None => command(light),
        };
    }
    command(id);
}

/// A pop-up menu under the main window's widget `anchor`; what is chosen runs
/// as a command.
fn popup_under(anchor: &str, items: &[Item]) {
    let at = with(|s| s.win.anchor(anchor)).flatten();
    let picked = match at {
        Some(r) => crate::menu::popup(main_window(), items, r.left, r.bottom + 2),
        None => crate::menu::popup_at_cursor(main_window(), items),
    };
    if let Some(p) = picked {
        command(&p);
    }
}

/// The title's menu: every machine, to switch to it.
fn machines_menu() {
    let groups = with(|s| s.app.library()).unwrap_or_default();
    let mut items = Vec::new();
    for g in groups.iter().filter(|g| !g.rows.is_empty()) {
        if !items.is_empty() {
            items.push(Item::separator());
        }
        items.push(Item::heading(g.title.clone()));
        items.extend(g.rows.iter().map(|r| Item::new(format!("{}{}", views::SELECT, r.name), r.name.clone()).checked(r.selected)));
    }
    items.push(Item::separator());
    items.push(Item::new(m::NEW_MACHINE, t!("mb-new-machine")));
    let at = with(|s| s.win.anchor(views::TITLE_MENU)).flatten();
    let picked = match at {
        Some(r) => crate::menu::popup(main_window(), &items, r.left, r.bottom + 2),
        None => crate::menu::popup_at_cursor(main_window(), &items),
    };
    match picked {
        Some(p) => match p.strip_prefix(views::SELECT) {
            Some(name) => select_machine(name.to_string()),
            None => command(&p),
        },
        None => {}
    }
}

/// Open the machine settings, at `page` when one is named.
fn open_settings(page: Option<&str>) {
    let w = with(|s| {
        let w = s.settings.get_or_insert_with(crate::forms::SettingsWindow::new).clone();
        if let Some(page) = page {
            w.show_page(page);
        }
        w.refresh(&s.app);
        w
    });
    match w {
        Some(w) => crate::win::show(w.hwnd),
        None => {
            let page = page.map(str::to_string);
            later(move || open_settings(page.as_deref()))
        }
    }
}

/// The settings window's close button.
pub fn close_settings() {
    later(|| {
        if let Some(w) = with(|s| s.settings.take()).flatten() {
            crate::win::destroy(w.hwnd);
        }
    });
}

/// A control of the machine settings reported; the window says what it means.
pub fn setting(id: String, v: Val) {
    if busy() {
        return later(move || setting(id, v));
    }
    let Some(w) = with(|s| s.settings.clone()).flatten() else { return };
    // With nothing borrowed: a control may open a menu of its own.
    if let Some(action) = w.event(&id, v) {
        dispatch(AppAction::Settings(action));
    } else {
        refresh();
    }
}

fn open_prefs() {
    let w = with(|s| {
        let w = s.prefs.get_or_insert_with(crate::forms::PrefsWindow::new).clone();
        w.refresh(&s.app);
        w
    });
    match w {
        Some(w) => crate::win::show(w.hwnd),
        None => later(open_prefs),
    }
}

pub fn close_prefs() {
    later(|| {
        if let Some(w) = with(|s| s.prefs.take()).flatten() {
            crate::win::destroy(w.hwnd);
        }
    });
}

/// A preferences control reported a new value.
pub fn prefs_control(id: String, v: Val) {
    if busy() {
        return later(move || prefs_control(id, v));
    }
    let Some(w) = with(|s| s.prefs.clone()).flatten() else { return };
    match w.event(&id, v) {
        Some(a) => dispatch(a),
        None => refresh(),
    }
}

/// Open a fresh New Machine wizard.
fn open_new_machine() {
    let w = with(|s| {
        if let Some(old) = s.new_machine.take() {
            crate::win::destroy(old.hwnd);
        }
        let w = crate::forms::NewMachineWindow::new();
        s.new_machine = Some(w.clone());
        w
    });
    match w {
        Some(w) => crate::win::show(w.hwnd),
        None => later(open_new_machine),
    }
}

pub fn close_new_machine() {
    later(|| {
        if let Some(w) = with(|s| s.new_machine.take()).flatten() {
            crate::win::destroy(w.hwnd);
        }
    });
}

/// A control in the New Machine wizard reported.
pub fn new_machine_control(id: String, v: Val) {
    if busy() {
        return later(move || new_machine_control(id, v));
    }
    let Some(w) = with(|s| s.new_machine.clone()).flatten() else { return };
    match w.event(&id, v) {
        crate::forms::Wizard::Nothing => {}
        crate::forms::Wizard::Effect(e) => run_effects(vec![e]),
        crate::forms::Wizard::Close => close_new_machine(),
        crate::forms::Wizard::Create(action) => {
            close_new_machine();
            later(move || dispatch(action));
        }
    }
}

/// An action on the blank-image form.
pub fn create_disk(action: CreateDiskAction) {
    later(move || dispatch(AppAction::CreateDisk(action)));
}

/// A control on the blank-image form reported.
pub fn create_disk_control(id: String, v: Val) {
    if busy() {
        return later(move || create_disk_control(id, v));
    }
    let Some(w) = with(|s| s.create_disk.clone()).flatten() else { return };
    if let Some(a) = w.event(&id, v) {
        create_disk(a);
    }
}

/// The form is shown exactly while the controller has one.
fn refresh_create_disk(s: &mut Shell) {
    match (s.app.create_disk(), s.create_disk.clone()) {
        (Some(c), Some(w)) => w.refresh(c),
        (Some(c), None) => {
            let w = crate::forms::CreateDiskWindow::new(&c.name);
            w.refresh(c);
            crate::win::show(w.hwnd);
            s.create_disk = Some(w);
        }
        (None, Some(w)) => {
            crate::win::destroy(w.hwnd);
            s.create_disk = None;
        }
        (None, None) => {}
    }
}

/// A disk-browser action.
pub fn browser(action: BrowserAction) {
    if busy() {
        return later(move || browser(action));
    }
    dispatch(AppAction::Browser(action));
}

/// A browser control by its id; Save and Close carry the editor's text first.
pub fn browser_control(id: &str, value: bool) {
    if busy() {
        let id = id.to_string();
        return later(move || browser_control(&id, value));
    }
    let Some(action) = iris_gui_core::controller::disk_browser::action_for(id, value) else { return };
    if matches!(action, BrowserAction::EditorSave | BrowserAction::EditorClose) {
        let text = with(|s| s.browser.as_ref().and_then(|w| w.editor_text())).flatten();
        if let Some(text) = text {
            let changed = with(|s| s.app.browser().and_then(|b| b.editor()).is_some_and(|e| e.text != text)).unwrap_or(false);
            if changed {
                dispatch(AppAction::Browser(BrowserAction::EditorChanged(text)));
            }
        }
    }
    browser(action);
}

/// The browser window's close button.
pub fn close_browser() {
    later(|| dispatch(AppAction::CloseBrowser));
}

/// The browser window is shown exactly while the controller has a browser.
fn refresh_browser(s: &mut Shell) {
    match (s.app.browser(), s.browser.clone()) {
        (Some(b), Some(w)) => w.refresh(b),
        (Some(b), None) => {
            let w = crate::browser::BrowserWindow::new();
            w.refresh(b);
            crate::win::show(w.hwnd);
            s.browser = Some(w);
        }
        (None, Some(w)) => {
            crate::win::destroy(w.hwnd);
            s.browser = None;
        }
        (None, None) => {}
    }
}

/// A serial console action.
pub fn dispatch_serial(action: iris_gui_core::controller::serial::SerialAction) {
    later(move || dispatch(AppAction::Serial(action)));
}

/// A networking action.
pub fn dispatch_network(action: iris_gui_core::controller::network::NetworkAction) {
    later(move || dispatch(AppAction::Network(action)));
}

/// The camera test window closed.
pub fn dispatch_camera() {
    later(|| dispatch(AppAction::Camera(iris_gui_core::controller::camera::CameraAction::Close)));
}

/// The panels follow their controllers: shown while open, gone after.
fn refresh_panels(s: &mut Shell) {
    match (s.app.serial().is_open(), s.serial.is_some()) {
        (true, false) => {
            let w = crate::panels::SerialWindow::new();
            crate::win::show(w.hwnd);
            w.focus_input();
            s.serial = Some(w);
        }
        (false, true) => {
            if let Some(w) = s.serial.take() {
                crate::win::destroy(w.hwnd);
            }
        }
        _ => {}
    }
    match (s.app.network().check_open(), s.net.is_some()) {
        (true, false) => {
            let w = crate::panels::NetWindow::new();
            crate::win::show(w.hwnd);
            s.net = Some(w);
        }
        (false, true) => {
            if let Some(w) = s.net.take() {
                crate::win::destroy(w.hwnd);
            }
        }
        _ => {}
    }
    match (s.app.camera().is_open(), s.camera.is_some()) {
        (true, false) => {
            let w = crate::panels::CameraWindow::new();
            crate::win::show(w.hwnd);
            s.camera = Some(w);
        }
        (false, true) => {
            if let Some(w) = s.camera.take() {
                crate::win::destroy(w.hwnd);
            }
        }
        _ => {}
    }
    if let Some(w) = &s.serial {
        w.refresh(&s.app);
    }
    if let Some(w) = &s.net {
        w.refresh(s.app.net_check());
    }
    if let Some(w) = &s.camera {
        w.refresh(&s.app);
    }
    if let Some(w) = &s.bench {
        w.refresh(s.app.session().is_running());
    }
}

/// A benchmark action; the shell owns the controller, so it applies here.
pub fn bench(action: BenchAction) {
    if busy() {
        return later(move || bench(action));
    }
    let fx = with(|s| {
        let running = s.app.session().is_running();
        s.bench.as_ref().map(|w| w.ctl.borrow_mut().apply(action, running))
    })
    .flatten();
    if let Some(fx) = fx {
        run_effects(fx);
        refresh();
    }
}

fn open_bench() {
    let w = with(|s| {
        let notify: Arc<dyn Notify> = s.wake.clone();
        let w = s.bench.get_or_insert_with(|| crate::panels::BenchWindow::new(notify)).clone();
        w.refresh(s.app.session().is_running());
        w
    });
    match w {
        Some(w) => crate::win::show(w.hwnd),
        None => later(open_bench),
    }
}

/// The benchmark window's close button: not while a run is going.
pub fn close_bench() {
    later(|| {
        let running = with(|s| s.bench.as_ref().is_some_and(|b| b.ctl.borrow().is_running())).unwrap_or(false);
        if running {
            with(|s| s.win.toast(&t!("bench-running")));
            return refresh();
        }
        if let Some(w) = with(|s| s.bench.take()).flatten() {
            crate::win::destroy(w.hwnd);
        }
    });
}

/// Show a help page, built now from the selected machine (it carries live
/// values); an open window for the page is rebuilt and brought forward.
fn show_help(page: HelpPage) {
    let w = with(|s| {
        if let Some(i) = s.help.iter().position(|h| h.page == page) {
            crate::win::destroy(s.help.remove(i).hwnd);
        }
        let doc = s.app.help(page, env!("APP_VERSION"), env!("APP_COMMIT"));
        let w = crate::panels::HelpWindow::new(page, &doc);
        s.help.push(w.clone());
        w
    });
    match w {
        Some(w) => crate::win::show(w.hwnd),
        None => later(move || show_help(page)),
    }
}

pub fn close_help(page: HelpPage) {
    later(move || {
        let w = with(|s| s.help.iter().position(|h| h.page == page).map(|i| s.help.remove(i))).flatten();
        if let Some(w) = w {
            crate::win::destroy(w.hwnd);
        }
    });
}

/// The toolbar's Saved States: restore, rename or delete one.
fn saved_states_menu() {
    let mut states = with(|s| s.app.saved_states()).unwrap_or_default();
    states.retain(|s| s.name != iris_gui_core::controller::suspend::SUSPENDED);
    let mut items = Vec::new();
    if states.is_empty() {
        items.push(Item::heading(t!("ov-no-states")));
    }
    for state in &states {
        items.push(Item::submenu(
            state.name.clone(),
            vec![
                Item::new(item::id(item::RESTORE_STATE, &state.name), t!("ov-restore")),
                Item::new(item::id(item::RENAME_STATE, &state.name), t!("ov-rename")),
                Item::new(item::id(item::DELETE_STATE, &state.name), t!("ov-delete")),
            ],
        ));
    }
    popup_under(tb::SAVED_STATES, &items);
}

/// The toolbar's Discs: what can be done with each CD-ROM now.
fn disc_menu() {
    let groups = with(|s| s.app.disk_menu()).unwrap_or_default();
    let mut items = Vec::new();
    for g in groups.into_iter().filter(|g| g.icon == iris_gui_core::controller::icons::Icon::CdRom) {
        if !items.is_empty() {
            items.push(Item::separator());
        }
        items.push(Item::heading(g.title));
        items.extend(g.entries.into_iter().map(|e| Item::new(e.id, e.label).enabled(e.enabled.is_yes())));
    }
    popup_under(tb::DISC, &items);
}

/// Input and capture for the display: applied at once, without a full
/// redraw (motion arrives many times a second).
pub fn display(action: DisplayAction) {
    if busy() {
        return later(move || display(action));
    }
    let lost_focus = matches!(action, DisplayAction::Focus(false));
    let fx = with(|s| {
        let d = s.app.display();
        let before = (d.captured(), d.fullscreen(), d.detached());
        let fx = s.app.apply(AppAction::Display(action));
        let d = s.app.display();
        let changed = before != (d.captured(), d.fullscreen(), d.detached());
        (fx, changed)
    });
    if let Some((fx, changed)) = fx {
        run_effects(fx);
        // Losing focus starts the release grace: refresh, so a tick is due
        // when it runs out (nothing else may wake the shell).
        if changed || lost_focus {
            refresh();
        }
    }
}

pub fn toast(text: &str) {
    with(|s| s.win.toast(text));
}

/// A wake: drain the controller, carry out what it asks, redraw.
pub fn tick() {
    let fx = with(|s| {
        s.wake.ticked();
        let fx = s.app.tick();
        for e in s.app.take_session_events() {
            if e == SessionEvent::Started {
                crate::display::clear();
            }
        }
        if s.app.session().is_running() {
            let (sink, head1) = s.app.session().frame_sinks();
            crate::display::take(0, sink);
            if s.app.session().dual_head() {
                crate::display::take(1, head1);
            }
        }
        fx
    });
    match fx {
        Some(fx) => {
            run_effects(fx);
            refresh();
        }
        // Busy: try again from a message of its own.
        None => later(tick),
    }
}

/// A timer fired.
pub fn timer(id: usize) {
    unsafe {
        let _ = KillTimer(Some(main_window()), id);
    }
    match id {
        TIMER_TICK => {
            NEXT_TICK.with(|n| n.set(None));
            tick();
        }
        TIMER_SCRIPT => script_step(),
        _ => {}
    }
}

pub fn refresh() {
    let due = with(|s| {
        s.win.refresh(&s.app);
        if let Some(w) = s.settings.clone() {
            w.refresh(&s.app);
        }
        if let Some(w) = s.prefs.clone() {
            w.refresh(&s.app);
        }
        refresh_create_disk(s);
        refresh_browser(s);
        refresh_panels(s);
        // Work that must not be put to sleep or slowed down.
        let busy = s.app.session().is_running()
            || s.app.session().syncing().is_some()
            || s.app.conversion().is_some()
            || s.app.browser().is_some_and(|b| b.writing());
        crate::power::hold(busy);
        // The camera preview has no wake of its own: poll it while it runs.
        let bench = s.bench.as_ref().is_some_and(|b| b.ctl.borrow().is_running()).then(|| Duration::from_secs(1));
        let camera = s.app.camera().is_open().then(|| Duration::from_millis(66));
        [s.app.wake_due_in(), camera, bench, s.win.toast_due_in()].into_iter().flatten().min()
    })
    .flatten();
    // Nothing wakes a quiet shell, so the autosave pause, the stop after IRIX
    // powers off and a toast's end need a tick of their own. One at a time:
    // a refresh asks again on every event, and a fresh timer each time would
    // start another self-renewing chain. Keep the pending one if it comes as
    // soon; else replace it.
    let Some(d) = due else { return };
    let at = Instant::now() + d + Duration::from_millis(50);
    if NEXT_TICK.with(|n| n.get()).is_some_and(|p| p <= at) {
        return;
    }
    NEXT_TICK.with(|n| n.set(Some(at)));
    unsafe {
        SetTimer(Some(main_window()), TIMER_TICK, (d.as_millis() as u32).saturating_add(50), None);
    }
}

/// Apply an app action, then carry out its effects with no borrow held.
pub fn dispatch(action: AppAction) {
    let Some(fx) = with(|s| s.app.apply(action)) else {
        return;
    };
    run_effects(fx);
    refresh();
}

/// The Diagnostics question's purpose: the shell asked it, so the shell takes
/// the answer (its Copy button).
const DIAGNOSTICS: &str = "shell.diagnostics";

pub fn run_effects(fx: Vec<Effect>) {
    if fx.is_empty() {
        return;
    }
    // The dialog belongs to the window in front, when it is one of ours.
    let owner = unsafe { GetForegroundWindow() };
    let owner = if crate::win::is_panel(owner) { owner } else { main_window() };
    let out = crate::effects::run(owner, fx);
    if let Some(text) = out.toasts.last() {
        toast(text);
    }
    if let Some(page) = out.open_settings {
        open_settings(Some(page));
    }
    for a in out.answers {
        answer(a);
    }
    if out.quit {
        quit();
    }
}

/// A question's answer, back to whoever asked.
fn answer(a: Answer) {
    if let Some(w) = with(|s| s.new_machine.clone()).flatten() {
        if w.picked(&a) {
            return;
        }
    }
    if a.purpose() == iris_gui_core::controller::create_disk::PICK {
        return dispatch(AppAction::CreateDisk(CreateDiskAction::Answer(a)));
    }
    if a.purpose().starts_with("bench.") {
        return bench(BenchAction::Answer(a));
    }
    if a.purpose() == DIAGNOSTICS {
        if let Answer::Chose { index: 1, .. } = a {
            run_effects(vec![Effect::CopyToClipboard(iris_gui_core::controller::debug::diagnostics_text())]);
        }
        return;
    }
    dispatch(AppAction::Answer(a));
}

fn quit() {
    with(|s| s.may_quit = true);
    unsafe {
        let _ = DestroyWindow(main_window());
    }
}

/// Save what there is to save; the process is about to end.
pub fn shutdown() {
    crate::power::hold(false);
    with(|s| s.app.shutdown());
    AppController::release_instance();
}

/// A menu item, toolbar button, shortcut or script step with this command id.
pub fn command(id: &str) {
    if busy() {
        let id = id.to_string();
        return later(move || command(&id));
    }
    if let Some(name) = id.strip_prefix(views::SELECT) {
        return select_machine(name.to_string());
    }
    if let Some(page) = HelpPage::from_id(id) {
        return show_help(page);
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
    match c {
        ShellCommand::CloseWindow => unsafe {
            // The window in front: a panel closes, the main window asks the
            // controller whether the application may go.
            let front = GetForegroundWindow();
            let _ = PostMessageW(Some(if crate::win::is_panel(front) { front } else { main_window() }), WM_CLOSE, WPARAM(0), LPARAM(0));
        },
        ShellCommand::Diagnostics => {
            run_effects(vec![Effect::Choose(ChoiceSpec {
                purpose: DIAGNOSTICS,
                title: t!("app-name"),
                message: iris_gui_core::controller::debug::diagnostics_text(),
                choices: vec![t!("common-ok"), t!("common-copy")],
                dismiss: 0,
                default: Some(0),
                destructive: Vec::new(),
            })]);
        }
        ShellCommand::ToggleLibrary => {
            with(|s| s.win.toggle_library());
        }
        ShellCommand::Settings => open_settings(None),
        ShellCommand::AppSettings => open_prefs(),
        ShellCommand::NewMachine => open_new_machine(),
        ShellCommand::SavedStates => saved_states_menu(),
        ShellCommand::DiscMenu => disc_menu(),
        ShellCommand::About => show_help(HelpPage::About),
        ShellCommand::Benchmark => open_bench(),
        ShellCommand::FitWindow => {
            with(|s| s.win.fit_window());
        }
    }
}

/// The window's close button: the controller decides, and may have disks to
/// synchronize before it answers with `Effect::Quit`.
pub fn close_requested() {
    if with(|s| s.may_quit).unwrap_or(true) {
        unsafe {
            let _ = DestroyWindow(main_window());
        }
        return;
    }
    later(|| dispatch(AppAction::RequestQuit));
}

/// A message before it is dispatched: a shortcut becomes its command, and
/// Esc closes the panel in front. `true` when the message is used up.
pub fn pretranslate(msg: &MSG) -> bool {
    if msg.message != WM_KEYDOWN && msg.message != WM_SYSKEYDOWN {
        return false;
    }
    // The guest has the keyboard: every key is its own.
    if crate::display::wants_keys() {
        return false;
    }
    let vk = msg.wParam.0 as u16;
    let Some(key) = crate::keys::shortcut_key(vk) else { return false };
    let mods = crate::keys::mods();
    unsafe {
        let front = GetForegroundWindow();
        if vk == 0x1b && !mods.ctrl && !mods.alt && crate::win::is_panel(front) && !crate::ui::typing() {
            let _ = PostMessageW(Some(front), WM_CLOSE, WPARAM(0), LPARAM(0));
            return true;
        }
    }
    // A plain key in a text field is typing; a chord with Ctrl is still a
    // shortcut unless it is one of the field's own (copy, paste, undo).
    if crate::ui::typing() && (!mods.ctrl || mods.alt || matches!(vk as u8, b'A' | b'C' | b'V' | b'X' | b'Z' | b'Y')) {
        return false;
    }
    let Some(cmd) = KeyMap::default().lookup(key, mods) else { return false };
    let id = id_of(cmd);
    later(move || command(id));
    true
}

/// Run the application until it quits.
pub fn run() -> i32 {
    unsafe {
        // The manifest asks for this already; asking again in code keeps the
        // windows sharp if the manifest is ever missing or ignored. It fails,
        // harmlessly, when the manifest has set it.
        let _ = windows::Win32::UI::HiDpi::SetProcessDpiAwarenessContext(windows::Win32::UI::HiDpi::DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        let _ = CoInitializeEx(None, COINIT_APARTMENTTHREADED);
        let icc = INITCOMMONCONTROLSEX { dwSize: std::mem::size_of::<INITCOMMONCONTROLSEX>() as u32, dwICC: ICC_STANDARD_CLASSES | ICC_WIN95_CLASSES | ICC_LISTVIEW_CLASSES };
        let _ = InitCommonControlsEx(&icc);
    }
    // Another IRIS front end holds the library: bring its window forward
    // rather than start a second one over the same machines and ports.
    if let Some(pid) = AppController::other_instance() {
        if !raise_other(pid as u32) {
            eprintln!("iris-win32: IRIS is already running (pid {pid}); bring that window forward");
        }
        return 0;
    }
    crate::menu::allow_dark_menus();
    crate::ui::register();
    crate::win::register();
    crate::display::register();
    crate::window::register();

    let wake = Arc::new(WinWake::default());
    let ctl = AppController::launch(wake.clone());
    // Frames wake the shell like any event: the sink calls the same wake.
    let (head0, head1) = ctl.session().frame_sinks();
    head0.set_wake(wake.clone());
    head1.set_wake(wake.clone());
    let first_run = ctl.is_empty();
    let win = MainWindow::new();
    MAIN.with(|m| m.set(win.hwnd));
    wake.attach(win.hwnd);
    unsafe {
        let _ = ShowWindow(win.hwnd, if win.start_maximized { SW_SHOWMAXIMIZED } else { SW_SHOWNORMAL });
        let _ = windows::Win32::Graphics::Gdi::UpdateWindow(win.hwnd);
    }
    SHELL.with(|s| {
        *s.borrow_mut() = Some(Shell {
            app: ctl,
            win,
            wake,
            may_quit: false,
            settings: None,
            prefs: None,
            new_machine: None,
            create_disk: None,
            browser: None,
            bench: None,
            serial: None,
            net: None,
            camera: None,
            help: Vec::new(),
        })
    });
    refresh();
    tick();
    // An empty library has one thing to do.
    if first_run && std::env::var_os("IRIS_WIN32_SCRIPT").is_none() {
        later(open_new_machine);
    }
    // A test script: steps separated by `;`, one every few seconds
    // (`IRIS_WIN32_SCRIPT_DELAY`, default 2), so a session can drive the
    // shell by its command ids and look at it unattended.
    if let Ok(script) = std::env::var("IRIS_WIN32_SCRIPT") {
        SCRIPT.with(|q| q.borrow_mut().extend(script.split(';').map(|s| s.trim().to_string()).filter(|s| !s.is_empty())));
        schedule_script_step();
    }

    let mut msg = MSG::default();
    unsafe {
        while GetMessageW(&mut msg, None, 0, 0).0 > 0 {
            if !pretranslate(&msg) {
                let _ = TranslateMessage(&msg);
                DispatchMessageW(&msg);
            }
        }
    }
    shutdown();
    SHELL.with(|s| drop(s.borrow_mut().take()));
    msg.wParam.0 as i32
}

/// Bring the main window of process `pid` forward. `false` when it has none
/// to show.
fn raise_other(pid: u32) -> bool {
    unsafe extern "system" fn each(hwnd: HWND, lp: LPARAM) -> windows::core::BOOL {
        let find = &mut *(lp.0 as *mut (u32, HWND));
        let mut owner = 0u32;
        GetWindowThreadProcessId(hwnd, Some(&mut owner));
        if owner == find.0 && IsWindowVisible(hwnd).as_bool() && GetWindow(hwnd, GW_OWNER).map(|o| o.is_invalid()).unwrap_or(true) {
            find.1 = hwnd;
            return false.into();
        }
        true.into()
    }
    let mut find = (pid, HWND::default());
    unsafe {
        let _ = EnumWindows(Some(each), LPARAM(&mut find as *mut _ as isize));
        if find.1.is_invalid() {
            return false;
        }
        if IsIconic(find.1).as_bool() {
            let _ = ShowWindow(find.1, SW_RESTORE);
        }
        let _ = SetForegroundWindow(find.1);
    }
    true
}

fn schedule_script_step() {
    let delay: f64 = std::env::var("IRIS_WIN32_SCRIPT_DELAY").ok().and_then(|d| d.parse().ok()).unwrap_or(2.0);
    unsafe {
        SetTimer(Some(main_window()), TIMER_SCRIPT, (delay.max(0.05) * 1000.0) as u32, None);
    }
}

/// Run the next scripted step and schedule the one after.
fn script_step() {
    let Some(step) = SCRIPT.with(|q| q.borrow_mut().pop_front()) else { return };
    eprintln!("iris-win32 script: {step}");
    // The next step is due whether or not this one returns soon: a pop-up
    // menu or a dialog runs a loop of its own, and the steps after it are
    // what look at it and close it.
    schedule_script_step();
    if let Some(path) = step.strip_prefix("shot:") {
        report_shot(crate::shot::window(main_window(), path), path);
    } else if let Some(path) = step.strip_prefix("shotarea:") {
        // What is on the screen over the main window: catches pop-up menus,
        // which are windows of their own.
        report_shot(crate::shot::screen_over(main_window(), path), path);
    } else if step == "endmenu" {
        unsafe {
            let _ = EndMenu();
        }
    } else if let Some(at) = step.strip_prefix("hover:") {
        // Where the full-screen chrome thinks the pointer is, in DIPs of the
        // main window, or `off`; the real pointer is not moved.
        let at = at.split_once(',').and_then(|(x, y)| Some((x.trim().parse().ok()?, y.trim().parse().ok()?)));
        crate::window::fake_pointer(at);
    } else if let Some((w, h)) = step.strip_prefix("size:").and_then(|s| s.split_once(',')) {
        if let (Ok(w), Ok(h)) = (w.parse::<f32>(), h.parse::<f32>()) {
            let hwnd = main_window();
            unsafe {
                let _ = ShowWindow(hwnd, SW_RESTORE);
                let _ = SetWindowPos(hwnd, None, 0, 0, crate::win::px(hwnd, w), crate::win::px(hwnd, h), SWP_NOMOVE | SWP_NOZORDER);
            }
        }
    } else if let Some((x, y)) = step.strip_prefix("move:").and_then(|s| s.split_once(',')) {
        if let (Ok(x), Ok(y)) = (x.parse::<i32>(), y.parse::<i32>()) {
            unsafe {
                let _ = ShowWindow(main_window(), SW_RESTORE);
                let _ = SetWindowPos(main_window(), None, x, y, 0, 0, SWP_NOSIZE | SWP_NOZORDER);
            }
        }
    } else if let Some(keys) = step.strip_prefix("key:") {
        // Scan codes (set 1; `e0` before one for an extended key), pressed and
        // released in turn on the display, as the keyboard would send them.
        // `+1d` only presses a key and `-1d` only lets it go, for chords.
        let mut ext = false;
        for k in keys.split(',') {
            if k == "e0" {
                ext = true;
                continue;
            }
            let (how, code) = match k.as_bytes().first() {
                Some(b'+') => (Some(true), &k[1..]),
                Some(b'-') => (Some(false), &k[1..]),
                _ => (None, k),
            };
            if let Ok(scan) = u32::from_str_radix(code.trim_start_matches("0x"), 16) {
                crate::display::script_key(scan, ext, how);
            }
            ext = false;
        }
    } else if let Some(n) = step.strip_prefix("wheel:").and_then(|n| n.parse::<i32>().ok()) {
        // Notches of the wheel over the display (negative: towards you).
        crate::display::script_wheel(n);
    } else if let Some(id) = step.strip_prefix("view:") {
        // A click on a main-window widget by its id (a status light is
        // `win.light:<light id>`).
        view_event(id, Val::Click);
    } else if step == "dump:display" {
        println!("iris-win32 display: {}", crate::display::describe());
    } else if let Some(n) = step.strip_prefix("benchpaint:").and_then(|n| n.parse().ok()) {
        println!("iris-win32 benchpaint: {}", crate::display::bench_paint(n));
    } else if step == "dump:window" {
        let mut rc = windows::Win32::Foundation::RECT::default();
        unsafe {
            let _ = GetWindowRect(main_window(), &mut rc);
        }
        let (dpi, aware) = unsafe {
            use windows::Win32::UI::HiDpi::{GetAwarenessFromDpiAwarenessContext, GetDpiForWindow, GetThreadDpiAwarenessContext};
            (GetDpiForWindow(main_window()), GetAwarenessFromDpiAwarenessContext(GetThreadDpiAwarenessContext()).0)
        };
        println!("iris-win32 window: {},{} {}x{} zoomed={} dpi={dpi} awareness={aware}", rc.left, rc.top, rc.right - rc.left, rc.bottom - rc.top, unsafe { IsZoomed(main_window()).as_bool() });
    } else if step == "dump:chrome" {
        println!("iris-win32 chrome: {}", crate::window::describe_chrome());
    } else if let Some(path) = step.strip_prefix("shotw:") {
        // The window in front: a panel or a dialog, not the main one.
        report_shot(crate::shot::window(unsafe { GetForegroundWindow() }, path), path);
    } else if let Some(name) = step.strip_prefix("select:") {
        select_machine(name.to_string());
    } else if let Some(tab) = step.strip_prefix("tab:") {
        with(|s| s.win.set_tab(tab));
        refresh();
    } else if let Some(page) = step.strip_prefix("page:") {
        let page = page.to_string();
        open_settings(Some(&page));
    } else if let Some((id, v)) = step.strip_prefix("set:").and_then(|s| s.split_once('=')) {
        // set:ID=i:N | b:0/1 | t:TEXT | n:NUMBER, as the control would report.
        let val = match v.split_once(':') {
            Some(("i", n)) => n.parse().ok().map(Val::Index),
            Some(("b", b)) => Some(Val::Bool(b == "1")),
            Some(("t", t)) => Some(Val::Text(t.to_string())),
            Some(("n", n)) => n.parse().ok().map(Val::Number),
            Some(("c", _)) => Some(Val::Click),
            _ => None,
        };
        if let Some(val) = val {
            route_control(id.to_string(), val);
        }
    } else if step == "dump:library" {
        with(|s| {
            println!("iris-win32 library:");
            for g in s.app.library() {
                println!("  {} ({})", g.title, if g.collapsed { "collapsed" } else { "open" });
                for r in g.rows {
                    println!("    {}{} - {}", r.name, if r.selected { " *" } else { "" }, r.subtitle);
                }
            }
        });
    } else if step == "dump:browser" {
        with(|s| match s.app.browser() {
            Some(b) => {
                println!("iris-win32 browser: {:?} read-only: {:?}", b.path(), b.read_only_reason());
                for r in b.rows() {
                    println!("  {} {} {} {}:{}", r.mode, r.size, r.name, r.owner, r.group);
                }
            }
            None => println!("iris-win32 browser: none open"),
        });
    } else if let Some(text) = step.strip_prefix("type:") {
        let text = text.replace("\\n", "\n");
        if !crate::effects::script_type(&text) {
            match with(|s| s.browser.clone()).flatten().filter(|b| b.editor_text().is_some()) {
                Some(b) => b.set_editor_text(&text),
                None => eprintln!("iris-win32 script: nothing is asking for text"),
            }
        }
    } else if let Some(r) = step.strip_prefix("answer:") {
        if !crate::effects::script_answer(r) {
            eprintln!("iris-win32 script: no question is open");
        }
    } else if let Some(paths) = step.strip_prefix("drop:") {
        let paths = paths.split(',').map(std::path::PathBuf::from).collect();
        browser(BrowserAction::Drop { paths, into: None });
    } else if let Some(rows) = step.strip_prefix("pick:") {
        browser(BrowserAction::Select(rows.split(',').filter_map(|r| r.parse().ok()).collect()));
    } else if let Some(row) = step.strip_prefix("open:").and_then(|r| r.parse().ok()) {
        browser(BrowserAction::Activate(row));
    } else if step == "quit" {
        dispatch(AppAction::RequestQuit);
    } else {
        command(&step);
    }
}

fn report_shot(r: Result<(), String>, path: &str) {
    match r {
        Ok(()) => eprintln!("iris-win32 script: wrote {path}"),
        Err(e) => eprintln!("iris-win32 script: no screenshot: {e}"),
    }
}

/// A form control's report by its id's owner, as the surfaces route them.
fn route_control(id: String, v: Val) {
    if id.starts_with("create-disk.") {
        create_disk_control(id, v)
    } else if id.starts_with("new-machine.") || id.starts_with("wizard.") {
        new_machine_control(id, v)
    } else if id.starts_with("prefs.") {
        prefs_control(id, v)
    } else if id.starts_with("browser.") {
        browser_control(&id, matches!(v, Val::Bool(true)))
    } else {
        setting(id, v)
    }
}

/// A settings value from what a widget reported, when it is one already.
pub fn plain_value(v: &Val) -> Option<Value> {
    Some(match v {
        Val::Bool(b) => Value::Bool(*b),
        Val::Index(i) => Value::Index(*i),
        Val::Text(t) => Value::Text(t.clone()),
        Val::Number(n) => Value::Number(*n),
        Val::Click => Value::Bool(true),
        _ => return None,
    })
}
