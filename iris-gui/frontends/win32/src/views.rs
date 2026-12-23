//! What the main window shows, each built fresh from the controller: the
//! command bar, the library, the machine page and the status bar. Nothing
//! here keeps state; the ids the widgets report are command ids, which the
//! shell runs as they are.

use iris_gui_core::controller::app::{AppController, GroupKey, LibraryGroup, RowDot};
use iris_gui_core::controller::commands::{self, menu as m};
use iris_gui_core::controller::icons::Icon;
use iris_gui_core::controller::ids::{self, item, toolbar as tb};
use iris_gui_core::controller::keys::KeyMap;
use iris_gui_core::controller::overview::{HardwareRow, Overview};
use iris_gui_core::controller::suspend::{state_title, SUSPENDED};
use iris_gui_core::controller::session::{LightState, LightTarget, Picture as StatePicture, RunState, SavedState};
use iris_gui_core::controller::{Enabled, Severity};

use crate::gfx::{Align, Art, Font};
use crate::ui::{self, Fill, Look, Node, Picture, Tone};

/// Ids the views use for themselves; everything else is a command id.
pub const SELECT: &str = "win.select:";
pub const GROUP: &str = "win.group:";
pub const TAB: &str = "win.tab:";
pub const TITLE_MENU: &str = "win.machines";
pub const ADD_MENU: &str = "win.add";
/// The arrow beside a toolbar button that has a menu: the button's id follows.
pub const DROP: &str = "win.drop:";
pub const LIGHT: &str = "win.light:";
pub const TAB_DETAILS: &str = "details";
pub const TAB_STATES: &str = "states";

/// The command bar: what the controller's layout asks for, left to right.
pub fn toolbar(app: &AppController, library_shown: bool) -> Node {
    let keys = KeyMap::default();
    let mut items = Vec::new();
    for id in app.toolbar_layout() {
        match id {
            tb::GAP => items.push(ui::spring()),
            tb::TITLE => items.push(title(app)),
            tb::SHOW_LIBRARY => {
                let tip = commands::tip(id, &keys);
                let text = if library_shown { t!("tb-hide-library") } else { t!("tb-show-library") };
                let shortcut = tip.map(|t| t.shortcut).unwrap_or_default();
                let hover = if shortcut.is_empty() { text } else { format!("{text} ({shortcut})") };
                items.push(ui::icon_button(id, Art::Ui(Icon::ShowLibrary), hover).w(40.0).h(36.0));
            }
            _ => {
                let Some(tip) = app.tip(id, &keys) else { continue };
                let enabled = app.command_enabled(id);
                let mut b = if id == tb::POWER_ON {
                    // The one thing to do with a stopped machine.
                    ui::art_button(id, Art::Ui(tip.icon), tip.tooltip.clone()).look(Look::Accent).h(32.0)
                } else {
                    ui::icon_button(id, Art::Ui(tip.icon), String::new()).w(40.0).h(36.0)
                };
                b = b.tip(tip.hover_text()).enabled(&enabled).held(commands::held(id));
                // The forced version of a graceful action sits in a menu
                // beside it: Shut Down has Power Off, Restart has Reset.
                if commands::toolbar_menu(id).is_empty() {
                    items.push(b);
                } else {
                    let arrow = ui::icon_button(format!("{DROP}{id}"), Art::Ui(Icon::Up), String::new()).drop().w(18.0).h(36.0);
                    let arrow = Node { kind: ui::Kind::Button { text: String::new(), art: None, look: Look::Subtle, drop: true, ink: Tone::Dim }, ..arrow };
                    items.push(ui::row(vec![b, arrow]));
                }
            }
        }
    }
    ui::row(items).gap(2.0).pad4(8.0, 6.0, 12.0, 6.0)
}

/// The selected machine's picture, name and model. A click lists the
/// machines, to switch without the library open.
fn title(app: &AppController) -> Node {
    let o = app.overview();
    let (name, sub, icon) = match (&o, app.selected()) {
        (Some(o), Some(name)) => (name.to_string(), o.state.clone().unwrap_or_else(|| o.spec.clone()), Some(o.icon)),
        _ => (t!("app-name"), String::new(), None),
    };
    let mut kids = Vec::new();
    if let Some(icon) = icon {
        kids.push(ui::art(Art::Machine(icon), 26.0, Tone::Dim));
    }
    let mut lines = vec![ui::text(Font::Strong, Tone::Text, name)];
    if !sub.is_empty() {
        lines.push(ui::dim(sub));
    }
    kids.push(ui::col(lines));
    ui::list_row(TITLE_MENU, false, vec![ui::row(kids).gap(10.0)]).pad4(10.0, 2.0, 12.0, 2.0).tip(t!("tb-switch-machine")).max_w(360.0)
}

/// The library: the machines in their groups, and the way to add one.
pub fn library(groups: &[LibraryGroup]) -> Node {
    let mut rows = vec![ui::row(vec![
        ui::text(Font::Strong, Tone::Text, t!("library-title")),
        ui::spring(),
        ui::icon_button(ADD_MENU, Art::Ui(Icon::NewMachine), t!("mb-new-machine")).w(32.0).h(28.0),
    ])
    .pad4(12.0, 8.0, 6.0, 4.0)];
    for g in groups {
        let key = match &g.key {
            GroupKey::Folder(name) => format!("{GROUP}{name}"),
            // A family is not a folder: nothing to fold or rename.
            GroupKey::Family(_) => String::new(),
        };
        let heading = ui::text(Font::Caption, Tone::Dim, g.title.to_uppercase());
        let head = if key.is_empty() {
            ui::row(vec![heading]).pad4(12.0, 12.0, 8.0, 4.0)
        } else {
            let fold = ui::text(Font::Caption, Tone::Dim, if g.collapsed { "▸" } else { "▾" });
            ui::list_row(key, false, vec![ui::row(vec![fold, heading]).gap(6.0)]).pad4(12.0, 8.0, 8.0, 4.0)
        };
        rows.push(head);
        if g.collapsed {
            continue;
        }
        for r in &g.rows {
            let mut kids = vec![
                ui::art(Art::Machine(r.icon), 30.0, Tone::Dim),
                ui::col(vec![ui::label(r.name.clone()), ui::dim(r.subtitle.clone())]).grow(),
            ];
            match &r.dot {
                Some(RowDot::Running) => kids.push(Node::new(ui::Kind::Dot(Tone::Good)).tip(t!("status-running"))),
                Some(RowDot::Problem(why)) => kids.push(Node::new(ui::Kind::Dot(Tone::Warn)).tip(why.clone())),
                None => {}
            }
            if !matches!(r.dot, Some(RowDot::Running)) {
                let id = item::id(item::START_MACHINE, &r.name);
                kids.push(ui::icon_button(id, Art::Ui(Icon::PowerOn), t!("tb-start-machine", name = r.name.as_str())).w(30.0).h(28.0));
            }
            rows.push(ui::list_row(format!("{SELECT}{}", r.name), r.selected, vec![ui::row(kids).gap(10.0)]).pad4(12.0, 5.0, 6.0, 5.0));
        }
    }
    ui::col(rows).pad4(4.0, 0.0, 4.0, 8.0)
}

fn severity_art(s: Severity) -> (Icon, Tone) {
    match s {
        Severity::Info => (Icon::Info, Tone::Accent),
        Severity::Warning => (Icon::Warning, Tone::Warn),
        Severity::Error => (Icon::Error, Tone::Error),
    }
}

fn picture(p: &StatePicture) -> Picture {
    Picture::File(p.path.clone(), p.modified)
}

/// The machine page: the last screen with a large Start button over it, the
/// warnings, then Details or Saved States.
pub fn summary(app: &AppController, tab: &str) -> Node {
    let Some(o) = app.overview() else {
        let mut kids = vec![ui::art(Art::Ui(Icon::NewMachine), 48.0, Tone::Dim), ui::text(Font::Subtitle, Tone::Text, t!("toast-no-machine"))];
        if app.is_empty() {
            kids.push(ui::para(Font::Body, Tone::Dim, t!("ov-no-machine")).centered());
            kids.push(ui::accent_button(m::NEW_MACHINE, t!("mb-new-machine")));
        }
        return ui::col(vec![ui::space(0.0, 80.0), ui::col(kids).gap(12.0).align(Align::Center)]);
    };
    let mut page = Vec::new();
    for (severity, text) in &o.warnings {
        let (icon, tone) = severity_art(*severity);
        page.push(ui::card(vec![ui::row(vec![ui::art(Art::Ui(icon), 18.0, tone), ui::para(Font::Body, Tone::Text, text.clone()).grow()]).gap(10.0)]));
    }
    page.push(screen(app, &o));
    let states = format!("{} ({})", t!("ov-saved-states"), o.states.len());
    let seg = |id: &str, label: String| {
        let b = ui::button(format!("{TAB}{id}"), label).w(150.0);
        if tab == id {
            b.look(Look::Accent)
        } else {
            b
        }
    };
    page.push(ui::row(vec![ui::spring(), seg(TAB_DETAILS, t!("ov-details")), seg(TAB_STATES, states), ui::spring()]).gap(4.0));
    if tab == TAB_STATES {
        page.push(saved_states(app, &o));
    } else {
        page.push(details(app, &o));
    }
    ui::col(vec![ui::col(page).gap(14.0).max_w(820.0)]).align(Align::Center).pad4(24.0, 20.0, 24.0, 24.0)
}

fn screen(app: &AppController, o: &Overview) -> Node {
    // The last screen when there is one, else the machine's picture; the
    // Start button over the first and under the second.
    let start = o.state.is_none().then(|| {
        let enabled = app.command_enabled(tb::POWER_ON);
        ui::art_button(tb::POWER_ON, Art::Ui(Icon::PowerOn), app.power_on_label()).look(Look::Accent).h(40.0).enabled(&enabled)
    });
    let caption = o.state.as_ref().map(|state| ui::text(Font::Strong, Tone::White, state.clone()));
    let layers = match &o.preview {
        Some(p) => {
            let mut v = vec![Node::new(ui::Kind::Image { src: picture(p), radius: 0.0 }).grow()];
            v.extend(start.or(caption));
            v
        }
        None => {
            let mut v = vec![ui::art(Art::Machine(o.icon), 140.0, Tone::White)];
            v.extend(start.or(caption));
            vec![ui::col(v).gap(8.0).align(Align::Center)]
        }
    };
    Node::new(ui::Kind::Pane { fill: Fill::Screen, radius: 8.0, border: false, selected: false }).kids(vec![ui::overlay(layers).h(300.0)]).pad(8.0)
}

fn details(app: &AppController, o: &Overview) -> Node {
    let mut rows = Vec::new();
    for (i, r) in o.rows.iter().enumerate() {
        if i > 0 {
            rows.push(ui::sep());
        }
        rows.push(hardware_row(app, r));
    }
    let edit = ui::button(tb::MACHINE_SETTINGS, t!("ov-edit-settings")).enabled(&app.command_enabled(tb::MACHINE_SETTINGS));
    ui::col(vec![ui::card(rows).pad4(14.0, 4.0, 14.0, 4.0), ui::row(vec![ui::spring(), edit])]).gap(12.0)
}

fn hardware_row(app: &AppController, r: &HardwareRow) -> Node {
    let mut kids = vec![
        ui::art(Art::Ui(r.icon), 18.0, Tone::Dim),
        ui::text(Font::Body, Tone::Dim, r.label.clone()).w(130.0),
        ui::col(if r.note.is_empty() { vec![ui::label(r.value.clone())] } else { vec![ui::label(r.value.clone()), ui::dim(r.note.clone())] }).grow(),
    ];
    // Titled, not an icon alone: a folder by itself reads as "choose
    // another image".
    if r.browsable {
        if let Some(LightTarget::Disk { key } | LightTarget::CdRom { key }) = &r.target {
            let id = item::id(item::BROWSE_DISK, key);
            let on = app.command_enabled(&id);
            kids.push(ui::art_button(id, Art::Ui(Icon::BrowseFiles), t!("ov-browse")).enabled(&on));
        }
    }
    if r.convertible {
        if let Some(LightTarget::Disk { key }) = &r.target {
            kids.push(ui::button(item::id(item::CONVERT_DISK, key), t!("ov-convert")).tip(t!("convert-menu-tip")));
            kids.push(ui::button(item::id(item::DECLINE_CONVERT, key), t!("convert-keep")).tip(t!("convert-keep-tip")));
        }
    }
    ui::row(kids).gap(10.0).pad4(0.0, 8.0, 0.0, 8.0)
}

fn thumb(p: Option<&StatePicture>, fallback: Art) -> Node {
    let inner = match p {
        Some(p) => Node::new(ui::Kind::Image { src: picture(p), radius: 0.0 }).grow(),
        None => ui::art(fallback, 28.0, Tone::White),
    };
    Node::new(ui::Kind::Pane { fill: Fill::Screen, radius: 4.0, border: false, selected: false }).kids(vec![ui::overlay(vec![inner]).h(72.0)]).w(96.0)
}

fn saved_states(app: &AppController, o: &Overview) -> Node {
    let mut rows = vec![ui::row(vec![
        thumb(o.preview.as_ref(), Art::Machine(o.icon)),
        ui::col(vec![
            ui::text(Font::Strong, Tone::Text, t!("ov-current-state")),
            ui::dim(o.state.clone().unwrap_or_else(|| t!("ov-not-running"))),
            ui::dim(t!("ov-save-while-running")),
        ])
        .grow(),
    ])
    .gap(12.0)
    .pad4(0.0, 8.0, 0.0, 8.0)];
    if o.states.is_empty() {
        rows.push(ui::sep());
        rows.push(ui::row(vec![ui::text(Font::Body, Tone::Dim, t!("ov-no-states"))]).pad4(0.0, 12.0, 0.0, 12.0));
    }
    for s in &o.states {
        rows.push(ui::sep());
        rows.push(state_row(app, s));
    }
    ui::card(rows).pad4(14.0, 4.0, 14.0, 4.0)
}

fn state_row(app: &AppController, s: &SavedState) -> Node {
    let when = s.saved.map(format_time).unwrap_or_default();
    let mut kids = vec![
        thumb(s.picture.as_ref(), Art::Ui(Icon::SavedStates)),
        ui::col(vec![ui::label(state_title(&s.name)), ui::dim(format!("{} · {}", t!("ov-saved-at", when = when.as_str()), human(s.bytes)))]).grow(),
    ];
    for (prefix, icon, tip) in [
        (item::RESTORE_STATE, Icon::Restore, t!("ov-restore")),
        (item::RENAME_STATE, Icon::Rename, t!("ov-rename")),
        (item::DELETE_STATE, Icon::Delete, t!("ov-delete")),
    ] {
        // The start button resumes a suspended machine; here it is discarded.
        if s.name == SUSPENDED && prefix != item::DELETE_STATE {
            continue;
        }
        let id = item::id(prefix, &s.name);
        let on = app.command_enabled(&id);
        kids.push(ui::icon_button(id, Art::Ui(icon), tip).enabled(&on));
    }
    ui::row(kids).gap(8.0).pad4(0.0, 8.0, 0.0, 8.0)
}

pub fn human(n: u64) -> String {
    if n >= 1 << 30 {
        format!("{:.1} GB", n as f64 / (1u64 << 30) as f64)
    } else if n >= 1 << 20 {
        format!("{:.1} MB", n as f64 / (1u64 << 20) as f64)
    } else {
        format!("{} KB", n >> 10)
    }
}

/// Seconds since 1970 as the user's short date and time.
fn format_time(secs: u64) -> String {
    crate::win::local_time(secs)
}

/// Shown in place of the display while it is in a window of its own.
pub fn detached_note() -> Node {
    ui::col(vec![
        ui::space(0.0, 80.0),
        ui::col(vec![
            ui::art(Art::Ui(Icon::DetachDisplay), 40.0, Tone::Dim),
            ui::text(Font::Body, Tone::Dim, t!("display-detached-note")),
            ui::button(tb::DETACH_DISPLAY, t!("tb-attach")),
        ])
        .gap(12.0)
        .align(Align::Center),
    ])
}

/// The status bar: what the machine is doing on the left, a light for each
/// device on the right.
pub fn status(app: &AppController, toast: Option<&str>) -> Node {
    let bar = app.status_bar();
    let mut kids: Vec<Node> = Vec::new();
    // "Running" goes without saying while the display is up.
    if bar.run_state != RunState::Running {
        kids.push(ui::text(Font::Caption, Tone::Text, bar.run_label.clone()).id(ids::status::RUN_STATE));
    }
    if let Some(p) = &bar.cpu_pending {
        kids.push(ui::text(Font::Caption, Tone::Warn, p.clone()));
    }
    if bar.unsaved {
        kids.push(ui::text(Font::Caption, Tone::Dim, "•").tip(t!("welcome-unsaved")));
    }
    if app.display().captured() {
        // Advice, not state: the status bar's quiet tone, as the Mac's.
        kids.push(ui::text(Font::Caption, Tone::Dim, app.display().release_hint()));
    }
    if let Some(job) = app.conversion() {
        kids.push(ui::dim(format!("{} {}", job.label, job.phase)));
        kids.push(ui::progress(job.progress.fraction()).w(140.0));
        kids.push(ui::button(iris_gui_core::controller::convert::CANCEL_ID, t!("common-cancel")).h(22.0));
    } else if let Some(p) = app.session().syncing() {
        kids.push(ui::dim(t!("status-syncing")).tip(t!("modal-sync-dont-quit")));
        kids.push(ui::progress(Some(p.overall())).w(140.0));
    }
    if let Some(t) = toast {
        kids.push(ui::text(Font::Caption, Tone::Text, t.to_string()).id(ids::status::TOAST));
    }
    kids.push(ui::spring());
    for l in &bar.lights {
        let tone = match l.state {
            LightState::Off => Tone::Dim,
            LightState::Idle => Tone::Text,
            LightState::Reading | LightState::Active => Tone::Good,
            LightState::Writing => Tone::Warn,
            LightState::Fault => Tone::Error,
        };
        let mut b = ui::icon_button(format!("{LIGHT}{}", l.id), Art::Ui(l.icon), l.tooltip.clone()).ink(tone).w(30.0).h(24.0);
        if l.state == LightState::Off {
            b = Node { off: None, ..b };
        }
        match &l.badge {
            Some(badge) => kids.push(ui::row(vec![b, ui::dim(badge.clone())])),
            None => kids.push(b),
        }
    }
    if let Some(mips) = &bar.mips {
        kids.push(ui::dim(mips.clone()).id(ids::status::MIPS));
    }
    ui::row(kids).gap(10.0).pad4(12.0, 0.0, 12.0, 0.0)
}

/// Whether a command can run now, as the views grey things out.
pub fn can(e: &Enabled) -> bool {
    e.is_yes()
}
