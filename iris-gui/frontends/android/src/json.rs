//! What the controllers say, as JSON for Compose.
//!
//! A form's field becomes an object with a `kind` Compose draws one way
//! each. The wide tables of the machine settings (disks, port forwards,
//! memory banks) become cards of plain fields here, so Compose has no kind
//! of its own for each table.

use std::cell::RefCell;
use std::collections::HashMap;

use iris_gui_core::controller::commands::{MenuEntry, MenuGroup};
use iris_gui_core::controller::icons::Icon;
use iris_gui_core::controller::profile::MachineIcon;
use iris_gui_core::controller::settings::{
    control_id, disk_kind_index, disk_kind_labels, forward_menu, part, DiskRow, Field, FieldKind, ForwardRow,
};
use iris_gui_core::controller::{Enabled, Severity};
use serde_json::{json, Value};

/// A changer disc's Remove button: its slot's id with this suffix, which
/// means an empty path (out of the changer).
pub const CLEAR_DISC: &str = "#clear";

thread_local! {
    /// The SVG of every icon named to Compose, for when it asks to draw it.
    static ICONS: RefCell<HashMap<&'static str, &'static str>> = RefCell::default();
}

/// An icon by name; its picture can be had from [`svg`] from then on.
pub fn icon(i: Icon) -> Value {
    ICONS.with(|m| m.borrow_mut().insert(i.svg_name(), i.svg()));
    json!(i.svg_name())
}

pub fn machine_icon(i: MachineIcon) -> Value {
    ICONS.with(|m| m.borrow_mut().insert(i.svg_name(), i.svg()));
    json!(i.svg_name())
}

/// The picture of an icon named before.
pub fn svg(name: &str) -> Option<&'static str> {
    ICONS.with(|m| m.borrow().get(name).copied())
}

pub fn severity(s: &Severity) -> &'static str {
    match s {
        Severity::Info => "info",
        Severity::Warning => "warning",
        Severity::Error => "error",
    }
}

/// `v` with whether it can be used, and why not.
pub fn with_enabled(mut v: Value, e: &Enabled) -> Value {
    v["enabled"] = json!(e.is_yes());
    if let Some(why) = e.reason().filter(|r| !r.is_empty()) {
        v["why"] = json!(why);
    }
    v
}

pub fn entry(e: &MenuEntry) -> Value {
    with_enabled(json!({ "id": e.id, "label": e.label }), &e.enabled)
}

/// A submenu.
pub fn submenu(title: &str, items: Vec<Value>) -> Value {
    json!({ "label": title, "items": items, "enabled": !items.is_empty() })
}

/// The line between two parts of a menu.
pub fn rule() -> Value {
    json!({ "rule": true })
}

pub fn group(g: &MenuGroup) -> Value {
    let mut v = submenu(&g.title, g.entries.iter().map(entry).collect());
    v["icon"] = icon(g.icon);
    v
}

fn control(kind: &str, id: String, label: &str) -> Value {
    json!({ "kind": kind, "id": id, "label": label, "enabled": true })
}

fn button(id: String, label: &str) -> Value {
    control("button", id, label)
}

fn text(id: String, label: &str, value: &str) -> Value {
    let mut v = control("text", id, label);
    v["value"] = json!(value);
    v
}

fn toggle(id: String, label: &str, on: bool, help: Option<String>) -> Value {
    let mut v = control("toggle", id, label);
    v["on"] = json!(on);
    v["help"] = json!(help);
    v
}

fn choice(id: String, label: &str, options: &[String], selected: usize) -> Value {
    let mut v = control("choice", id, label);
    v["groups"] = json!([{ "title": "", "options": options }]);
    v["selected"] = json!(selected);
    v
}

/// A path with the button that picks one.
fn path(id: String, label: &str, value: &str, browse: String, browse_label: &str) -> Value {
    let mut v = text(id, label, value);
    v["kind"] = json!("path");
    // A file picked elsewhere: its name, where the path says nothing.
    v["picked"] = json!(iris_gui_core::controller::suspend::picked_name(value));
    v["browse"] = json!(browse);
    v["browseLabel"] = json!(browse_label);
    v
}

fn note(level: &str, text: &str) -> Value {
    json!({ "kind": "note", "id": "", "label": "", "enabled": true, "level": level, "text": text })
}

fn disk_card(id: &str, r: usize, d: &DiskRow) -> Value {
    let at = |p: &str| control_id(id, Some(r), Some(p));
    let mut f = vec![choice(at(part::KIND), "", &disk_kind_labels(), disk_kind_index(d))];
    if d.is_daynaport() {
        let mut mac = text(at(part::MAC), &t!("config-scsi-mac"), &d.mac);
        mac["help"] = json!(t!("config-scsi-mac-tip"));
        let mut subnet = text(at(part::SUBNET), &t!("config-scsi-subnet"), &d.subnet);
        subnet["help"] = json!(t!("config-scsi-subnet-tip"));
        subnet["placeholder"] = json!("192.168.10.0/24");
        f.extend([mac, subnet]);
    } else {
        f.push(path(at(part::PATH), "", &d.path, at(part::PICK), &t!("settings-choose")));
        if d.is_disk() {
            f.push(button(at(part::NEW_DISK), &t!("scsi-create-blank")));
        }
    }
    if d.can_overlay() && !d.is_daynaport() {
        f.push(toggle(at(part::OVERLAY), &t!("settings-overlay"), d.overlay, Some(t!("settings-overlay-tip"))));
    }
    if d.is_disk() {
        f.push(toggle(at(part::SCRATCH), &t!("config-scsi-scratch"), d.scratch, None));
        if d.scratch {
            let mut size = control("number", at(part::SCRATCH_MB), &t!("create-disk-size"));
            size["value"] = json!(d.scratch_mb);
            size["unit"] = json!(t!("create-disk-size-unit"));
            f.push(size);
        }
        f.push(toggle(at(part::WRITE_CACHE), &t!("config-scsi-write-cache"), d.write_cache, Some(t!("config-scsi-write-cache-tip"))));
    }
    if d.is_cdrom() {
        for (n, disc) in d.discs.iter().enumerate() {
            let slot = at(&format!("{}{n}", part::DISC));
            f.push(path(slot.clone(), &t!("config-scsi-changer-slot", n = n + 1), disc, slot.clone(), &t!("settings-choose")));
            f.push(button(format!("{slot}{CLEAR_DISC}"), &t!("config-remove")));
        }
        let mut add = button(at(part::ADD_DISC), &t!("config-scsi-add-disc"));
        add["help"] = json!(t!("config-scsi-changer"));
        f.push(add);
    }
    if let Some(p) = &d.problem {
        f.push(note("warning", p));
    }
    json!({ "title": format!("SCSI {}", d.name), "remove": at(part::REMOVE), "fields": f })
}

fn forward_card(id: &str, r: usize, w: &ForwardRow) -> Value {
    let at = |p: &str| control_id(id, Some(r), Some(p));
    let protos = [t!("config-forward-tcp"), t!("config-forward-udp")];
    let port = |p: &str, label: String, n: u16| {
        let mut v = text(at(p), &label, &n.to_string());
        v["digits"] = json!(true);
        v
    };
    let f = vec![
        choice(at(part::TCP), "", &protos, if w.tcp { 0 } else { 1 }),
        port(part::HOST, t!("config-forward-host"), w.host_port),
        port(part::GUEST, t!("config-forward-guest"), w.guest_port),
        toggle(at(part::ANY), &t!("config-forward-bind-any"), w.any_interface, None),
    ];
    json!({ "title": "", "remove": at(part::REMOVE), "fields": f })
}

/// "Add Forward": the suggested forwards, then Custom, each reporting its
/// index, Custom the one past the rest.
fn forward_add(id: &str, rows: &[ForwardRow]) -> Value {
    let presets = forward_menu(rows);
    let n = presets.len();
    let mut items: Vec<Value> = presets
        .iter()
        .enumerate()
        .map(|(i, (p, e))| {
            let mut v = with_enabled(json!({ "index": i, "label": p.label }), e);
            v["detail"] = json!(p.tip);
            v
        })
        .collect();
    items.push(json!({ "index": n, "label": t!("config-forward-custom"), "enabled": true }));
    json!({
        "kind": "menu", "id": control_id(id, None, Some(part::ADD)), "label": t!("config-forward-add"),
        "enabled": true, "items": items,
    })
}

/// One field of a form.
pub fn field(f: &Field) -> Value {
    let id = f.id;
    let mut v = match &f.kind {
        FieldKind::Choice { options, selected } => choice(id.into(), &f.label, options, *selected),
        FieldKind::GroupedChoice { groups, selected } => {
            let mut v = control("choice", id.into(), &f.label);
            v["groups"] = groups.iter().map(|(t, o)| json!({ "title": t, "options": o })).collect();
            v["selected"] = json!(selected);
            v
        }
        FieldKind::Toggle(on) => toggle(id.into(), &f.label, *on, None),
        FieldKind::Text { value, placeholder, error } => {
            let mut v = text(id.into(), &f.label, value);
            v["placeholder"] = json!(placeholder);
            v["error"] = json!(error);
            v
        }
        FieldKind::Number { value, min, max, step, unit } => {
            let mut v = control("number", id.into(), &f.label);
            v["value"] = json!(value);
            v["unit"] = json!(unit);
            v["fraction"] = json!(*step < 1.0);
            // Arrows only where a few taps cover the range.
            if *step >= 1.0 && max > min && (max - min) / step <= 64.0 {
                v["step"] = json!({ "by": step, "min": min, "max": max });
            }
            v
        }
        FieldKind::DateTime { value, min, max } => {
            let mut v = control("datetime", id.into(), &f.label);
            v["value"] = json!(value);
            v["min"] = json!(min);
            v["max"] = json!(max);
            v["unit"] = json!(t!("config-rtc-utc"));
            v
        }
        FieldKind::Action => button(id.into(), &f.label),
        FieldKind::Memory { mb, stops, .. } => {
            let mut v = control("memory", id.into(), &f.label);
            v["value"] = json!(mb);
            v["stops"] = json!(stops);
            v
        }
        FieldKind::Path { value, .. } => {
            path(id.into(), &f.label, value, control_id(id, None, Some(part::BROWSE)), &t!("common-browse"))
        }
        FieldKind::BankGrid { banks, sizes, summary } => {
            let labels: Vec<String> =
                sizes.iter().map(|mb| if *mb == 0 { t!("common-none") } else { format!("{mb} MB") }).collect();
            let cells: Vec<Value> = banks
                .iter()
                .enumerate()
                .map(|(i, mb)| {
                    let at = sizes.iter().position(|s| s == mb).unwrap_or(0);
                    choice(control_id(id, Some(i), None), &(i + 1).to_string(), &labels, at)
                })
                .collect();
            json!({ "kind": "cards", "id": id, "label": f.label, "cards": [{ "title": "", "fields": cells }], "add": [note("info", summary)] })
        }
        FieldKind::DiskTable(rows) => {
            let cards: Vec<Value> = rows.iter().enumerate().map(|(r, d)| disk_card(id, r, d)).collect();
            let add = [
                button(control_id(id, None, Some(part::ADD_DISK)), &t!("settings-add-disk")),
                button(control_id(id, None, Some(part::ADD_CDROM)), &t!("settings-add-cdrom")),
            ];
            json!({ "kind": "cards", "id": id, "label": f.label, "cards": cards, "add": add })
        }
        FieldKind::PortForwardTable(rows) => {
            let cards: Vec<Value> = rows.iter().enumerate().map(|(r, w)| forward_card(id, r, w)).collect();
            json!({ "kind": "cards", "id": id, "label": f.label, "cards": cards, "add": [forward_add(id, rows)] })
        }
        FieldKind::Toml { text: toml } => {
            let mut v = text(id.into(), &f.label, toml);
            v["kind"] = json!("toml");
            v["apply"] = json!(control_id(id, None, Some(part::APPLY)));
            v
        }
        FieldKind::Note(s, words) => {
            let mut v = note(severity(s), words);
            v["id"] = json!(id);
            v["label"] = json!(f.label);
            v
        }
    };
    if let Some(h) = &f.help {
        v["help"] = json!(h);
    }
    with_enabled(v, &f.enabled)
}

pub fn fields(list: &[Field]) -> Value {
    list.iter().map(field).collect()
}
