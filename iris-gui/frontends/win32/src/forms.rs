//! Forms drawn from the controllers' field lists: one renderer for every
//! `FieldKind`, and the windows that use it (the machine settings, the
//! application preferences, the New Machine wizard, the blank-image form).
//!
//! A control's id is the controller's control id, so what it reports needs no
//! table here: [`resolve`] turns the widget's value into the settings value
//! the field takes, and the controller's own `action_for` does the rest.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use iris_gui_core::controller::app::{AppAction, AppController};
use iris_gui_core::controller::create_disk::{self, CreateDiskAction, CreateDiskController};
use iris_gui_core::controller::icons::Icon;
use iris_gui_core::controller::new_machine::{field as wizard_field, NewMachineSpec};
use iris_gui_core::controller::preferences;
use iris_gui_core::controller::settings::{
    self, control_id, part, DiskRow, Field, FieldKind, ForwardRow, Section, SettingsAction, Value,
};
use iris_gui_core::controller::{Answer, Effect, Severity};
use windows::Win32::Foundation::HWND;

use crate::gfx::{Align, Art, Font};
use crate::menu::Item;
use crate::ui::{self, Fill, Kind, Look, Node, Surface, Tone, Val};
use crate::win::px;

/// The width of a form's label column.
const LABEL_W: f32 = 190.0;
/// Marks a button that asks for a file for the field whose id precedes it.
const PICK: &str = "#pick";
/// Marks a button that empties the field whose id precedes it.
const CLEAR: &str = "#clear";

/// Every field as a row: its label, then its control.
pub fn form(fields: &[Field]) -> Node {
    ui::col(fields.iter().map(field).collect()).gap(10.0)
}

fn field(f: &Field) -> Node {
    let off = f.enabled.reason();
    // The help is the tooltip; a disabled field says why instead.
    let tip = off.map(str::to_string).or_else(|| f.help.clone()).unwrap_or_default();
    let labelled = |control: Node| {
        ui::row(vec![ui::para(Font::Body, Tone::Text, f.label.clone()).w(LABEL_W).tip(tip.clone()).off(off), control.tip(tip.clone()).off(off)]).gap(12.0)
    };
    match &f.kind {
        FieldKind::Choice { options, selected } => labelled(ui::choice(f.id, options, *selected)),
        FieldKind::GroupedChoice { groups, selected } => {
            let mut items = Vec::new();
            for (title, options) in groups {
                items.push((title.clone(), true));
                items.extend(options.iter().map(|o| (o.clone(), false)));
            }
            labelled(Node::new(Kind::Choice { items, selected: *selected }).id(f.id))
        }
        FieldKind::Toggle(on) => labelled(ui::toggle(f.id, *on)),
        FieldKind::Text { value, placeholder, error } => {
            let control = ui::edit(f.id, value.clone()).hint(placeholder.clone()).w(280.0);
            match error {
                Some(e) => ui::col(vec![labelled(control), ui::row(vec![ui::space(LABEL_W + 12.0, 0.0), ui::para(Font::Caption, Tone::Error, e.clone()).grow()])]).gap(2.0),
                None => labelled(control),
            }
        }
        FieldKind::Number { value, step, unit, .. } => {
            let shown = if *step < 1.0 { format!("{value}") } else { format!("{}", value.round() as i64) };
            labelled(ui::row(vec![ui::edit(f.id, shown).w(110.0), ui::text(Font::Body, Tone::Dim, unit.clone())]).gap(8.0))
        }
        FieldKind::DateTime { value, .. } => labelled(
            // The shell draws its own controls, so this is a box to type in,
            // in the format the core writes; it is refused if it is not a date.
            ui::row(vec![
                ui::edit(f.id, settings::format_datetime(*value)).w(190.0),
                ui::text(Font::Body, Tone::Dim, t!("config-rtc-utc")),
            ])
            .gap(8.0),
        ),
        // The button carries its own label, so the label column stays empty.
        FieldKind::Action => ui::row(vec![ui::space(LABEL_W + 12.0, 0.0), ui::button(f.id, f.label.clone()).tip(tip.clone()).off(off)]),
        FieldKind::Path { value, .. } => labelled(
            ui::row(vec![ui::edit(f.id, value.clone()).grow(), ui::button(control_id(f.id, None, Some(part::BROWSE)), t!("common-browse"))]).gap(8.0).grow(),
        ),
        FieldKind::Memory { mb, stops, .. } => {
            let at = stops.iter().position(|s| s == mb).unwrap_or(0);
            labelled(
                ui::row(vec![
                    Node::new(Kind::Slider { at, stops: stops.len() }).id(f.id).grow(),
                    ui::text(Font::Body, Tone::Text, t!("config-megabytes", size = *mb)).w(90.0),
                ])
                .gap(10.0)
                .grow(),
            )
        }
        FieldKind::BankGrid { banks, sizes, summary } => {
            let options: Vec<String> = sizes.iter().map(|s| if *s == 0 { t!("settings-bank-empty") } else { t!("config-megabytes", size = *s) }).collect();
            let mut lines = Vec::new();
            for (i, pair) in banks.chunks(2).enumerate() {
                let mut cells = Vec::new();
                for (j, bank) in pair.iter().enumerate() {
                    let n = i * 2 + j;
                    cells.push(ui::text(Font::Body, Tone::Dim, t!("config-ram-bank", bank = n)).w(70.0));
                    cells.push(ui::choice(control_id(f.id, Some(n), None), &options, sizes.iter().position(|s| s == bank).unwrap_or(0)).w(130.0).off(off));
                }
                lines.push(ui::row(cells).gap(8.0));
            }
            lines.push(ui::dim(summary.clone()));
            ui::row(vec![ui::para(Font::Body, Tone::Text, f.label.clone()).w(LABEL_W).tip(tip.clone()), ui::col(lines).gap(6.0).grow()]).gap(12.0)
        }
        FieldKind::DiskTable(rows) => {
            let mut kids = vec![ui::text(Font::Strong, Tone::Text, f.label.clone())];
            kids.extend(rows.iter().enumerate().map(|(i, r)| disk_row(f.id, i, r, off)));
            kids.push(
                ui::row(vec![
                    ui::art_button(control_id(f.id, None, Some(part::ADD_DISK)), Art::Ui(Icon::Disk), t!("settings-add-disk")).off(off),
                    ui::art_button(control_id(f.id, None, Some(part::ADD_CDROM)), Art::Ui(Icon::CdRom), t!("settings-add-cdrom")).off(off),
                ])
                .gap(8.0),
            );
            ui::col(kids).gap(10.0)
        }
        FieldKind::PortForwardTable(rows) => {
            let mut kids = vec![ui::text(Font::Strong, Tone::Text, f.label.clone())];
            kids.extend(rows.iter().enumerate().map(|(i, r)| forward_row(f.id, i, r, off)));
            kids.push(ui::row(vec![ui::button(control_id(f.id, None, Some(part::ADD)), t!("config-forward-add")).drop().off(off)]));
            ui::col(kids).gap(8.0)
        }
        FieldKind::Toml { text } => ui::col(vec![
            ui::text(Font::Strong, Tone::Text, f.label.clone()),
            ui::text_box(f.id, text.clone(), false).lines(18).off(off),
            ui::row(vec![ui::spring(), ui::accent_button(control_id(f.id, None, Some(part::APPLY)), t!("extra-apply")).off(off)]),
        ])
        .gap(8.0),
        FieldKind::Note(severity, text) => {
            let (icon, tone) = match severity {
                Severity::Info => (Icon::Info, Tone::Accent),
                Severity::Warning => (Icon::Warning, Tone::Warn),
                Severity::Error => (Icon::Error, Tone::Error),
            };
            ui::row(vec![ui::art(Art::Ui(icon), 18.0, tone), ui::para(Font::Body, Tone::Text, text.clone()).grow()]).gap(10.0).align(Align::Start)
        }
    }
}

fn disk_row(field: &str, i: usize, r: &DiskRow, off: Option<&str>) -> Node {
    let id = |p: &str| control_id(field, Some(i), Some(p));
    let mut lines = vec![ui::row(vec![
        ui::art(Art::Ui(if r.is_cdrom() { Icon::CdRom } else if r.is_daynaport() { Icon::Network } else { Icon::Disk }), 18.0, Tone::Dim),
        ui::text(Font::Strong, Tone::Text, t!("ov-scsi", id = r.name.as_str())),
        ui::choice(id(part::KIND), &settings::disk_kind_labels(), settings::disk_kind_index(r)).w(150.0).off(off),
        ui::spring(),
        ui::button(id(part::REMOVE), t!("config-remove")).look(Look::Danger).off(off),
    ])
    .gap(10.0)];
    if r.is_daynaport() {
        for (p, label, value) in [(part::MAC, t!("config-scsi-mac"), &r.mac), (part::SUBNET, t!("config-scsi-subnet"), &r.subnet)] {
            lines.push(ui::row(vec![ui::text(Font::Body, Tone::Dim, label).w(150.0), ui::edit(id(p), value.clone()).w(240.0).off(off)]).gap(8.0));
        }
    } else {
        let mut path = vec![ui::edit(id(part::PATH), r.path.clone()).hint(t!("settings-disk-image")).grow().off(off), ui::button(id(part::PICK), t!("settings-choose")).off(off)];
        if r.is_disk() {
            path.push(ui::button(id(part::NEW_DISK), t!("scsi-create-blank")).off(off));
        }
        lines.push(ui::row(path).gap(8.0));
    }
    if r.is_cdrom() {
        for (n, disc) in r.discs.iter().enumerate() {
            let slot = id(&format!("{}{n}", part::DISC));
            lines.push(
                ui::row(vec![
                    ui::text(Font::Body, Tone::Dim, t!("config-scsi-changer-slot", n = n + 1)).w(110.0),
                    ui::edit(slot.clone(), disc.clone()).grow().off(off),
                    ui::button(format!("{slot}{PICK}"), t!("settings-choose")).off(off),
                    ui::icon_button(format!("{slot}{CLEAR}"), Art::Ui(Icon::Delete), t!("config-remove")).off(off),
                ])
                .gap(8.0),
            );
        }
        lines.push(ui::row(vec![ui::button(id(part::ADD_DISC), t!("config-scsi-add-disc")).off(off)]));
    }
    let mut options = Vec::new();
    if r.can_overlay() && !r.is_daynaport() {
        options.push(ui::check(id(part::OVERLAY), r.overlay, t!("settings-overlay")).off(off));
    }
    if r.is_disk() {
        options.push(ui::check(id(part::SCRATCH), r.scratch, t!("config-scsi-scratch")).off(off));
        if r.scratch {
            options.push(ui::edit(id(part::SCRATCH_MB), r.scratch_mb.to_string()).w(90.0).tip(t!("config-scsi-scratch-size")).off(off));
            options.push(ui::text(Font::Body, Tone::Dim, "MB"));
        }
        options.push(ui::check(id(part::WRITE_CACHE), r.write_cache, t!("config-scsi-write-cache")).tip(t!("config-scsi-write-cache-tip")).off(off));
    }
    if !options.is_empty() {
        lines.push(ui::row(options).gap(16.0));
    }
    if let Some(problem) = &r.problem {
        lines.push(ui::row(vec![ui::art(Art::Ui(Icon::Warning), 16.0, Tone::Warn), ui::para(Font::Caption, Tone::Warn, problem.clone()).grow()]).gap(8.0));
    }
    ui::card(lines).gap(8.0)
}

fn forward_row(field: &str, i: usize, r: &ForwardRow, off: Option<&str>) -> Node {
    let id = |p: &str| control_id(field, Some(i), Some(p));
    ui::row(vec![
        ui::choice(id(part::TCP), &["TCP".to_string(), "UDP".to_string()], if r.tcp { 0 } else { 1 }).w(90.0).off(off),
        ui::text(Font::Body, Tone::Dim, t!("config-forward-host")),
        ui::edit(id(part::HOST), r.host_port.to_string()).w(80.0).off(off),
        ui::text(Font::Body, Tone::Dim, t!("config-forward-guest")),
        ui::edit(id(part::GUEST), r.guest_port.to_string()).w(80.0).off(off),
        ui::check(id(part::ANY), r.any_interface, t!("config-forward-bind-any")).off(off),
        ui::spring(),
        ui::icon_button(id(part::REMOVE), Art::Ui(Icon::Delete), t!("config-remove")).off(off),
    ])
    .gap(8.0)
}

/// What a form control's report means for the field it belongs to: the
/// control id the controller knows and the value in the form that field
/// takes. `None` for what is not a change (a key, a refused number).
///
/// Runs with nothing borrowed: Add Forward opens its menu here.
pub fn resolve(surface: Surface, fields: &[Field], id: &str, v: Val) -> Option<(String, Value)> {
    let base = id.split('/').next().unwrap_or(id);
    let of = fields.iter().find(|f| f.id == base);
    let last = id.rsplit('/').next().unwrap_or("");
    Some(match v {
        Val::Bool(b) => (id.to_string(), Value::Bool(b)),
        Val::Index(i) => match of.map(|f| &f.kind) {
            // A bank's choice is a size, not a position.
            Some(FieldKind::BankGrid { sizes, .. }) => (id.to_string(), Value::Number(*sizes.get(i)? as f64)),
            _ => (id.to_string(), Value::Index(i)),
        },
        Val::Number(n) => match of.map(|f| &f.kind) {
            Some(FieldKind::Memory { stops, .. }) => (id.to_string(), Value::Number(*stops.get(n as usize)? as f64)),
            _ => (id.to_string(), Value::Number(n)),
        },
        Val::Text(text) => match of.map(|f| &f.kind) {
            // The editor's text goes with its Apply button, not as typed.
            Some(FieldKind::Toml { .. }) => return None,
            Some(FieldKind::Number { .. }) => (id.to_string(), Value::Number(text.trim().replace(',', ".").parse().ok()?)),
            Some(FieldKind::DateTime { .. }) => (id.to_string(), Value::Number(settings::parse_datetime(&text)? as f64)),
            _ if last == part::SCRATCH_MB => (id.to_string(), Value::Number(text.trim().parse().ok()?)),
            _ => (id.to_string(), Value::Text(text.trim().to_string())),
        },
        Val::Click => {
            if let Some(slot) = id.strip_suffix(PICK) {
                (slot.to_string(), Value::Bool(true))
            } else if let Some(slot) = id.strip_suffix(CLEAR) {
                (slot.to_string(), Value::Text(String::new()))
            } else if let (Some(FieldKind::Toml { .. }), true) = (of.map(|f| &f.kind), last == part::APPLY) {
                (id.to_string(), Value::Text(surface.edit_text(base)?))
            } else if let (Some(FieldKind::PortForwardTable(rows)), true) = (of.map(|f| &f.kind), last == part::ADD) {
                // The suggestions, then Custom: the answer is the position.
                let presets = settings::forward_menu(rows);
                let mut items: Vec<Item> = presets.iter().enumerate().map(|(i, (p, on))| Item::new(i.to_string(), p.label.clone()).enabled(on.is_yes())).collect();
                items.push(Item::separator());
                items.push(Item::new(presets.len().to_string(), t!("config-forward-custom")));
                let at = surface.screen_rect(id)?;
                let picked = crate::menu::popup(surface.hwnd, &items, at.left, at.bottom + 2)?;
                (id.to_string(), Value::Index(picked.parse().ok()?))
            } else {
                (id.to_string(), Value::Bool(true))
            }
        }
        Val::Double | Val::Context | Val::Typing(_) | Val::Submit | Val::Cancel => return None,
    })
}

fn handler(f: impl Fn(String, Val) + 'static) -> ui::Handler {
    Rc::new(move |id: &str, v: Val| f(id.to_string(), v))
}

// --- machine settings ---------------------------------------------------------

/// The id of a section's row in the settings window's list.
const PAGE: &str = "settings-page:";

/// The machine settings: the sections down the left, the chosen one's form on
/// the right. Edits apply at once and are saved by the controller, so there
/// is nothing to confirm and the machine stays in view beside it.
pub struct SettingsWindow {
    pub hwnd: HWND,
    nav: Surface,
    page: Surface,
    sections: RefCell<Vec<Section>>,
    current: RefCell<String>,
}

impl SettingsWindow {
    pub fn new() -> Rc<Self> {
        let parts: Rc<Cell<Option<(Surface, Surface)>>> = Rc::new(Cell::new(None));
        let hwnd = {
            let parts = parts.clone();
            crate::win::panel(
                Some(crate::app::main_window()),
                &t!("tb-settings"),
                900,
                620,
                true,
                move |hwnd, w, h| {
                    if let Some((nav, page)) = parts.get() {
                        let side = px(hwnd, 240.0).min(w / 2);
                        nav.place(0, 0, side, h);
                        page.place(side, 0, w - side, h);
                    }
                },
                crate::app::close_settings,
            )
        };
        crate::win::set_min(hwnd, 640, 400);
        crate::win::remember(hwnd, "settings");
        let nav = Surface::new(hwnd, Fill::Window, handler(crate::app::setting));
        let page = Surface::new(hwnd, Fill::Layer, handler(crate::app::setting));
        parts.set(Some((nav, page)));
        crate::win::relayout(hwnd);
        Rc::new(Self { hwnd, nav, page, sections: RefCell::default(), current: RefCell::default() })
    }

    pub fn show_page(&self, id: &str) {
        *self.current.borrow_mut() = id.to_string();
    }

    pub fn refresh(&self, app: &AppController) {
        let sections = app.settings_sections();
        let mut current = self.current.borrow_mut();
        if !sections.iter().any(|s| s.id == *current) {
            *current = sections.first().map(|s| s.id.to_string()).unwrap_or_default();
        }
        let title = match app.selected() {
            Some(name) => format!("{} - {name}", t!("tb-settings")),
            None => t!("tb-settings"),
        };
        crate::win::set_title(self.hwnd, &title);
        let rows = sections
            .iter()
            .map(|s| {
                ui::list_row(
                    format!("{PAGE}{}", s.id),
                    s.id == *current,
                    vec![ui::row(vec![ui::art(Art::Ui(s.icon), 20.0, Tone::Dim), ui::col(vec![ui::label(s.title.clone()), ui::dim(s.summary.clone())]).grow()]).gap(12.0)],
                )
                .pad4(12.0, 7.0, 8.0, 7.0)
            })
            .collect();
        self.nav.set(ui::col(rows).pad(6.0).gap(2.0));
        let page = match sections.iter().find(|s| s.id == *current) {
            Some(s) => {
                let kids = vec![ui::text(Font::Subtitle, Tone::Text, s.title.clone()), form(&s.fields)];
                ui::col(kids).gap(16.0).pad4(24.0, 18.0, 24.0, 24.0)
            }
            None => ui::col(vec![]),
        };
        self.page.set(page);
        *self.sections.borrow_mut() = sections;
    }

    /// What a control's report means. `None` when it only changed the window
    /// (another page) or meant nothing.
    pub fn event(&self, id: &str, v: Val) -> Option<SettingsAction> {
        if let Some(page) = id.strip_prefix(PAGE) {
            if v == Val::Click {
                *self.current.borrow_mut() = page.to_string();
            }
            return None;
        }
        let sections = self.sections.borrow().clone();
        let current = self.current.borrow().clone();
        let fields: Vec<Field> = sections.iter().find(|s| s.id == current).map(|s| s.fields.clone()).unwrap_or_default();
        let (id, value) = resolve(self.page, &fields, id, v)?;
        let mut disk_keys: Vec<u8> = Vec::new();
        let mut forwards: Vec<ForwardRow> = Vec::new();
        for f in sections.iter().flat_map(|s| s.fields.iter()) {
            match &f.kind {
                FieldKind::DiskTable(rows) => disk_keys = rows.iter().map(|r| r.key).collect(),
                FieldKind::PortForwardTable(rows) => forwards = rows.clone(),
                _ => {}
            }
        }
        settings::action_for(&id, value, &disk_keys, &forwards)
    }
}

// --- application preferences ----------------------------------------------------

const PREFS_TAB: &str = "prefs-tab:";

pub struct PrefsWindow {
    pub hwnd: HWND,
    surface: Surface,
    tab: RefCell<String>,
    fields: RefCell<Vec<Field>>,
}

impl PrefsWindow {
    pub fn new() -> Rc<Self> {
        let part: Rc<Cell<Option<Surface>>> = Rc::new(Cell::new(None));
        let hwnd = {
            let part = part.clone();
            crate::win::panel(
                Some(crate::app::main_window()),
                &t!("prefs-window-title"),
                600,
                420,
                false,
                move |_, w, h| {
                    if let Some(s) = part.get() {
                        s.place(0, 0, w, h);
                    }
                },
                crate::app::close_prefs,
            )
        };
        let surface = Surface::new(hwnd, Fill::Layer, handler(crate::app::prefs_control));
        part.set(Some(surface));
        crate::win::relayout(hwnd);
        Rc::new(Self { hwnd, surface, tab: RefCell::default(), fields: RefCell::default() })
    }

    pub fn refresh(&self, app: &AppController) {
        let tabs = preferences::tabs(app.prefs());
        let mut tab = self.tab.borrow_mut();
        if !tabs.iter().any(|t| t.id == *tab) {
            *tab = tabs.first().map(|t| t.id.to_string()).unwrap_or_default();
        }
        let mut heads = vec![];
        for t in &tabs {
            let b = ui::art_button(format!("{PREFS_TAB}{}", t.id), Art::Ui(t.icon), t.title.clone());
            heads.push(if t.id == *tab { b.look(Look::Accent) } else { b });
        }
        let fields = tabs.into_iter().find(|t| t.id == *tab).map(|t| t.fields).unwrap_or_default();
        self.surface.set(ui::col(vec![ui::row(heads).gap(6.0), ui::sep(), form(&fields)]).gap(16.0).pad(24.0));
        *self.fields.borrow_mut() = fields;
    }

    pub fn event(&self, id: &str, v: Val) -> Option<AppAction> {
        if let Some(tab) = id.strip_prefix(PREFS_TAB) {
            *self.tab.borrow_mut() = tab.to_string();
            return None;
        }
        let fields = self.fields.borrow().clone();
        let (id, value) = resolve(self.surface, &fields, id, v)?;
        preferences::action_for(&id, value)
    }
}

// --- the New Machine wizard -----------------------------------------------------

const WIZ_BACK: &str = "wizard.back";
const WIZ_NEXT: &str = "wizard.next";
const WIZ_CANCEL: &str = "wizard.cancel";

/// The wizard's content width, and the strip the buttons keep at the bottom,
/// in device-independent pixels.
const WIZ_W: f32 = 660.0;
const WIZ_FOOT: f32 = 64.0;

/// What a wizard control's report asks the shell to do.
pub enum Wizard {
    Nothing,
    /// Ask for a file; the answer comes back through `picked`.
    Effect(Effect),
    Close,
    Create(AppAction),
}

pub struct NewMachineWindow {
    pub hwnd: HWND,
    body: Surface,
    foot: Surface,
    spec: RefCell<NewMachineSpec>,
    step: Cell<usize>,
}

impl NewMachineWindow {
    pub fn new() -> Rc<Self> {
        let parts: Rc<Cell<Option<(Surface, Surface)>>> = Rc::new(Cell::new(None));
        let hwnd = {
            let parts = parts.clone();
            crate::win::panel(
                Some(crate::app::main_window()),
                &t!("dialog-new-machine-title"),
                660,
                560,
                false,
                move |hwnd, w, h| {
                    if let Some((body, foot)) = parts.get() {
                        let bar = px(hwnd, WIZ_FOOT);
                        body.place(0, 0, w, h - bar);
                        foot.place(0, h - bar, w, bar);
                    }
                },
                crate::app::close_new_machine,
            )
        };
        let body = Surface::new(hwnd, Fill::Layer, handler(crate::app::new_machine_control));
        let foot = Surface::new(hwnd, Fill::Window, handler(crate::app::new_machine_control)).fixed();
        parts.set(Some((body, foot)));
        crate::win::relayout(hwnd);
        let me = Rc::new(Self { hwnd, body, foot, spec: RefCell::new(NewMachineSpec::default()), step: Cell::new(0) });
        me.redraw();
        me
    }

    /// One step's form, as the body shows it.
    fn page(spec: &NewMachineSpec, steps: &[(String, Vec<Field>)], step: usize) -> Node {
        let (title, fields) = steps.get(step).cloned().unwrap_or_default();
        let mut kids = vec![
            ui::text(Font::Subtitle, Tone::Text, t!("dialog-new-machine-title")),
            ui::dim(format!("{} / {} - {title}", step + 1, steps.len())),
        ];
        if step == 0 {
            let icon = iris_gui_core::controller::profile::traits(spec.profile).icon;
            kids.push(ui::col(vec![ui::art(Art::Machine(icon), 96.0, Tone::Dim)]).align(Align::Center).pad4(0.0, 8.0, 0.0, 8.0));
        }
        kids.push(form(&fields));
        ui::col(kids).gap(14.0).pad4(28.0, 22.0, 28.0, 22.0)
    }

    /// Give the window the smallest height that holds every step, so it
    /// keeps its size (and the buttons stay put) as the wizard goes on.
    fn fit(&self) {
        let spec = self.spec.borrow();
        let steps = spec.steps();
        let mut tall: f32 = 0.0;
        for step in 0..steps.len() {
            tall = tall.max(self.body.measure(&Self::page(&spec, &steps, step), WIZ_W).1);
        }
        drop(spec);
        let h = (tall + WIZ_FOOT).clamp(320.0, 720.0);
        crate::win::resize_client(self.hwnd, WIZ_W as i32, h.ceil() as i32);
    }

    fn redraw(&self) {
        let spec = self.spec.borrow();
        let steps = spec.steps();
        let step = self.step.get().min(steps.len().saturating_sub(1));
        self.step.set(step);
        let last = step + 1 >= steps.len();
        self.body.set(Self::page(&spec, &steps, step));
        let can = if last { spec.can_create() } else { spec.can_continue(step) };
        let mut buttons = vec![ui::button(WIZ_CANCEL, t!("common-cancel")).w(96.0), ui::spring()];
        if step > 0 {
            buttons.push(ui::button(WIZ_BACK, t!("wizard-back")).w(96.0));
        }
        let next = if last { t!("dialog-new-machine-create") } else { t!("wizard-continue") };
        buttons.push(ui::accent_button(WIZ_NEXT, next).w(120.0).enabled(&can).tip(can.reason().unwrap_or_default()));
        self.foot.set(ui::row(buttons).gap(8.0).pad4(20.0, 0.0, 20.0, 0.0).h(WIZ_FOOT));
        drop(spec);
        self.fit();
    }

    pub fn event(&self, id: &str, v: Val) -> Wizard {
        match (id, &v) {
            (WIZ_CANCEL, Val::Click) => return Wizard::Close,
            (WIZ_BACK, Val::Click) => {
                self.step.set(self.step.get().saturating_sub(1));
                self.redraw();
                return Wizard::Nothing;
            }
            (WIZ_NEXT, Val::Click) => {
                let spec = self.spec.borrow();
                let last = self.step.get() + 1 >= spec.steps().len();
                if last {
                    return if spec.can_create().is_yes() { Wizard::Create(spec.create()) } else { Wizard::Nothing };
                }
                if spec.can_continue(self.step.get()).is_yes() {
                    self.step.set(self.step.get() + 1);
                }
                drop(spec);
                self.redraw();
                return Wizard::Nothing;
            }
            _ => {}
        }
        let fields: Vec<Field> = self.spec.borrow().steps().into_iter().flat_map(|(_, f)| f).collect();
        let Some((id, value)) = resolve(self.body, &fields, id, v) else { return Wizard::Nothing };
        // A Browse button asks for the file of the field it belongs to.
        let base = id.split('/').next().unwrap_or(&id).to_string();
        if id != base || [wizard_field::CREATE].contains(&id.as_str()) {
            if let Some(effect) = self.spec.borrow().pick(&base).or_else(|| self.spec.borrow().pick(&id)) {
                return Wizard::Effect(effect);
            }
        }
        self.spec.borrow_mut().apply(&id, value);
        self.redraw();
        Wizard::Nothing
    }

    /// A file dialog's answer; `true` when it was the wizard's.
    pub fn picked(&self, answer: &Answer) -> bool {
        let mine = self.spec.borrow_mut().picked(answer);
        if mine {
            self.redraw();
        }
        mine
    }
}

// --- a blank disk image -----------------------------------------------------------

pub struct CreateDiskWindow {
    pub hwnd: HWND,
    surface: Surface,
    fields: RefCell<Vec<Field>>,
}

impl CreateDiskWindow {
    pub fn new(name: &str) -> Rc<Self> {
        let part: Rc<Cell<Option<Surface>>> = Rc::new(Cell::new(None));
        let hwnd = {
            let part = part.clone();
            crate::win::panel(
                Some(crate::app::main_window()),
                &format!("{} - {name}", t!("create-disk-title")),
                620,
                300,
                false,
                move |_, w, h| {
                    if let Some(s) = part.get() {
                        s.place(0, 0, w, h);
                    }
                },
                || crate::app::create_disk(CreateDiskAction::Close),
            )
        };
        let surface = Surface::new(hwnd, Fill::Layer, handler(crate::app::create_disk_control));
        part.set(Some(surface));
        crate::win::relayout(hwnd);
        Rc::new(Self { hwnd, surface, fields: RefCell::default() })
    }

    pub fn refresh(&self, c: &CreateDiskController) {
        let fields = c.fields();
        let mut kids = vec![form(&fields)];
        let job = c.job();
        if let Some(job) = &job {
            kids.push(ui::dim(job.label.clone()));
            kids.push(ui::progress(job.progress.fraction()));
        }
        let can = c.can_create();
        let mut buttons = vec![ui::spring()];
        if job.is_some() {
            buttons.push(ui::button("create-disk.cancel", t!("common-cancel")).w(96.0));
        }
        buttons.push(ui::accent_button("create-disk.create", t!("create-disk-create")).w(120.0).enabled(&can).tip(can.reason().unwrap_or_default()));
        kids.push(ui::spring());
        kids.push(ui::row(buttons).gap(8.0));
        self.surface.set(ui::col(kids).gap(14.0).pad(24.0));
        *self.fields.borrow_mut() = fields;
    }

    pub fn event(&self, id: &str, v: Val) -> Option<CreateDiskAction> {
        match (id, &v) {
            ("create-disk.create", Val::Click) => return Some(CreateDiskAction::Create),
            ("create-disk.cancel", Val::Click) => return Some(CreateDiskAction::Cancel),
            _ => {}
        }
        let fields = self.fields.borrow().clone();
        let (id, value) = resolve(self.surface, &fields, id, v)?;
        if id == control_id(create_disk::field::FILE, None, Some(part::BROWSE)) {
            return Some(CreateDiskAction::Pick);
        }
        let field = [create_disk::field::FORMAT, create_disk::field::SIZE, create_disk::field::FILE].into_iter().find(|f| *f == id)?;
        Some(CreateDiskAction::Set { field, value })
    }
}
