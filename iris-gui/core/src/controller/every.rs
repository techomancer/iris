//! The settings no other screen has, so that an app can change every key of a
//! machine's file: plain keys from a table, and the entries of `[[devices]]`.
//!
//! A field reads and writes the config as the file would: the key is changed
//! in the TOML and the whole is read back, so a wrong value is refused with
//! the message the file would give. A key left empty goes back to its default.

use std::collections::HashSet;

use iris::config::{Dump, MachineConfig, MachineProfile as P};
use iris::devices::{ConfiguredDevice, DEVICE_TYPES};
use iris::topology::DevicePlacement;
use parking_lot::Mutex;
use toml::{Table, Value as Toml};

use super::icons::Icon;
use super::settings::{field, Field, FieldKind, PickKind, Section, Value};
use super::{Enabled, Severity};
use crate::model::hardware;

const KEY: &str = "settings.key.";
const DEVICE: &str = "settings.device.";
const ADD: &str = "settings.device.add";
const REMOVE: &str = "remove";
/// The sections the keys go in, besides the ones the settings already have.
const DETAILS: &str = "settings.details";
const TESTING: &str = "settings.testing";
const DISPLAY: &str = super::ids::settings::DISPLAY;
const NETWORK: &str = super::ids::settings::NETWORK;
const PERFORMANCE: &str = "settings.performance";

/// How a key is shown, and what an absent one means.
#[derive(Clone, Copy)]
enum Kind {
    Toggle(bool),
    /// The default, least, most and step.
    Number(f64, f64, f64, f64),
    /// A number that may be left out: what is shown when it is.
    Maybe(&'static str),
    /// The same, written in hexadecimal.
    Hex,
    Text(&'static str),
    /// Texts with commas between them.
    Texts(&'static str),
    Numbers(&'static str),
    /// The first is the default.
    Choice(&'static [&'static str]),
    /// One of these, always written.
    OneOf(&'static [&'static str]),
    File,
    Folder,
    /// Anything else, as TOML spells it.
    Any,
}

struct Key {
    path: &'static str,
    section: &'static str,
    label: fn() -> String,
    help: fn() -> String,
    kind: Kind,
    on: fn(P) -> bool,
}

fn all(_: P) -> bool {
    true
}
fn none() -> String {
    String::new()
}
fn indy(p: P) -> bool {
    matches!(p, P::IndyIp24 | P::Indigo2Ip22 | P::Indigo2Ip28)
}
fn origin(p: P) -> bool {
    matches!(p, P::Origin200Ip29 | P::Origin2000Ip27 | P::Onyx2Ip27)
}
fn bricks(p: P) -> bool {
    matches!(p, P::FuelIp34 | P::Origin3200Ip35 | P::Onyx3000Ip35)
}
fn l1(p: P) -> bool {
    bricks(p) || p == P::TezroIp53
}

macro_rules! key {
    ($path:literal, $section:ident, $kind:expr, $on:expr, $label:expr) => {
        Key { path: $path, section: $section, label: || $label, help: none, kind: $kind, on: $on }
    };
    ($path:literal, $section:ident, $kind:expr, $on:expr, $label:expr, $help:expr) => {
        Key { path: $path, section: $section, label: || $label, help: || $help, kind: $kind, on: $on }
    };
}

use Kind::*;

const KEYS: &[Key] = &[
    key!("machine.console", DETAILS, Text("serial1"), all, t!("every-console"), t!("every-console-help")),
    key!("machine.cache", DETAILS, Choice(&["auto", "full", "shadow"]), all, t!("every-cache"), t!("every-cache-help")),
    key!("machine.clock_multiplier", DETAILS, Maybe("2"), |p| indy(p) || p == P::O2Ip32, t!("every-clock-multiplier"), t!("every-clock-multiplier-help")),
    key!("clock.fixed_mhz", DETAILS, Maybe("auto"), all, t!("every-fixed-mhz"), t!("every-fixed-mhz-help")),
    key!("machine.prid", DETAILS, Hex, all, t!("every-prid"), t!("every-prid-help")),
    key!("machine.fpu_prid", DETAILS, Hex, all, t!("every-fpu-prid")),
    key!("machine.gio_timeout_aborts", DETAILS, Toggle(true), indy, t!("every-gio-timeout"), t!("every-gio-timeout-help")),
    key!("machine.emu_id", DETAILS, Number(0.0, 0.0, 4095.0, 1.0), |p| matches!(p, P::FuelIp34 | P::TezroIp53), t!("every-emu-id"), t!("every-emu-id-help")),
    key!("machine.flash", DETAILS, Text("flash.bin"), |p| !indy(p) && p != P::O2Ip32, t!("every-flash"), t!("every-flash-help")),
    key!("machine.controller_store", DETAILS, Text("controller.bin"), origin, t!("every-controller-store"), t!("every-flash-help")),
    key!("machine.io_prom", DETAILS, File, |p| matches!(p, P::Origin2000Ip27 | P::Onyx2Ip27), t!("every-io-prom"), t!("every-io-prom-help")),
    key!("machine.l1_port", DETAILS, Maybe("8882"), l1, t!("every-l1-port")),
    key!("machine.l1_log", DETAILS, Text("l1.log"), l1, t!("every-l1-log")),
    key!("machine.l1_revision", DETAILS, Text("1.48.1"), bricks, t!("every-l1-revision")),
    key!("machine.brick_serial", DETAILS, Text("EMUN00"), bricks, t!("every-brick-serial")),
    key!("machine.ps2_input", DETAILS, Toggle(true), |p| p == P::FuelIp34, t!("every-ps2-input")),
    key!("machine.usb_input", DETAILS, Toggle(false), |p| p == P::FuelIp34, t!("every-usb-input"), t!("every-usb-input-help")),
    key!("machine.mouse", DETAILS, Toggle(true), |p| p == P::O2Ip32, t!("every-o2-mouse")),
    key!("machine.arcs_fpu", DETAILS, Toggle(false), |p| p == P::O2Ip32, t!("every-arcs-fpu"), t!("every-arcs-fpu-help")),
    key!("no_audio", DETAILS, Toggle(false), all, t!("every-no-audio"), t!("every-no-audio-help")),
    key!("keyboard", DETAILS, Choice(&["ansi", "iso", "jis"]), all, t!("every-keyboard"), t!("every-keyboard-help")),
    key!("mouse_scroll_pixels_per_line", DETAILS, Number(40.0, 1.0, 1000.0, 1.0), all, t!("every-scroll"), t!("every-scroll-help")),
    key!("scsi_deferred_int", DETAILS, Toggle(true), all, t!("every-scsi-deferred"), t!("every-scsi-deferred-help")),
    key!("graphics.threads", DISPLAY, Maybe("auto"), all, t!("every-gfx-threads"), t!("every-gfx-threads-help")),
    key!("graphics.tile", DISPLAY, Maybe("32"), all, t!("every-gfx-tile"), t!("every-gfx-tile-help")),
    key!("graphics.syphon", DISPLAY, Toggle(false), all, t!("every-syphon"), t!("every-syphon-help")),
    key!("graphics.gpu_backend", DISPLAY, Choice(&["auto", "vulkan", "metal", "dx12", "gl"]), all, t!("every-gpu-backend")),
    key!("graphics.gpu_present", DISPLAY, Choice(&["direct", "readback"]), all, t!("every-gpu-present"), t!("every-gpu-present-help")),
    key!("renderer", DISPLAY, Choice(&["wgpu", "gl"]), all, t!("every-renderer"), t!("every-standalone")),
    key!("vsync", DISPLAY, Toggle(false), all, t!("every-vsync"), t!("every-standalone")),
    key!("lock_aspect_ratio", DISPLAY, Toggle(true), all, t!("every-aspect"), t!("every-standalone")),
    key!("scale", DISPLAY, Number(1.0, 1.0, 4.0, 1.0), all, t!("every-scale"), t!("every-standalone")),
    key!("headless", DISPLAY, Toggle(false), all, t!("every-headless"), t!("every-headless-help")),
    key!("network.rx_hold", NETWORK, Toggle(true), all, t!("every-rx-hold"), t!("every-rx-hold-help")),
    key!("jitv2.compile", PERFORMANCE, Choice(&["async", "sync"]), all, t!("every-jit-compile"), t!("every-jit-compile-help")),
    key!("debug.no_idle", PERFORMANCE, Toggle(false), all, t!("every-no-idle"), t!("every-no-idle-help")),
    key!("serial_log", TESTING, Text("serial.log"), all, t!("every-serial-log"), t!("every-serial-log-help")),
    key!("serial_log_overwrite", TESTING, Toggle(false), all, t!("every-serial-log-overwrite")),
    key!("serial_log_timestamps", TESTING, Choice(&["off", "wall", "ecs"]), all, t!("every-serial-log-timestamps")),
    key!("monitor_port", TESTING, Maybe("8888"), all, t!("every-monitor-port"), t!("every-monitor-port-help")),
    key!("gdb_port", TESTING, Maybe("off"), all, t!("every-gdb-port")),
    key!("debug.log", TESTING, Text("scsi,net"), all, t!("every-debug-log"), t!("every-debug-log-help")),
    key!("debug.startup", TESTING, Texts("status, ps"), all, t!("every-debug-startup"), t!("every-debug-startup-help")),
    key!("load_elf", TESTING, File, all, t!("every-load-elf"), t!("every-load-elf-help")),
    key!("ci", TESTING, Toggle(false), all, t!("every-ci"), t!("every-ci-help")),
    key!("ci_socket", TESTING, Text(""), all, t!("every-ci-socket")),
    key!("ci_display", TESTING, Toggle(false), all, t!("every-ci-display")),
    key!("cheritest_dump_hook", TESTING, Toggle(false), indy, t!("every-cheritest"), t!("every-cheritest-help")),
];

/// A device option's label and kind. Some mean another thing on another type.
fn option(ty: &str, key: &str) -> (String, Kind) {
    match (ty, key) {
        (_, "at") => (t!("every-dev-at"), Text("")),
        (_, "name") => (t!("every-dev-name"), Text("")),
        ("serial", "backend") => (t!("every-dev-serial-backend"), Texts("tcp:8880, log:serial.txt")),
        (_, "backend") => (t!("every-dev-backend"), Text("")),
        ("hostserial" | "midi_raw" | "spaceball", "path") => (t!("every-dev-port"), Text("")),
        ("virtio_9p", "path") => (t!("every-dev-path"), Folder),
        (_, "path") => (t!("every-dev-path"), File),
        ("virtio_serial", "port") => (t!("every-dev-virtio-ports"), Any),
        (_, "write_cache") => (t!("every-dev-write-cache"), Toggle(true)),
        (_, "overlay") => (t!("every-dev-overlay"), Toggle(false)),
        (_, "flash") => (t!("every-flash"), Text("")),
        ("newport", "resolution") => (t!("every-dev-resolution"), Choice(&["guest", "1024x768", "1280x960", "1280x1024"])),
        ("express", "model") => (t!("every-dev-model"), OneOf(&["xz", "elan", "extreme"])),
        ("impact", "model") => (t!("every-dev-model"), OneOf(&["solid", "high", "max"])),
        ("vpro", "model") => (t!("every-dev-model"), OneOf(&["v6", "v8", "v10", "v12"])),
        ("kona", "model") => (t!("every-dev-model"), OneOf(&["ir2", "ir2e", "ir3"])),
        (_, "raster_managers") => (t!("every-dev-raster-managers"), Number(1.0, 1.0, 2.0, 1.0)),
        (_, "dump") => (t!("every-dev-dump"), Text("")),
        (_, "run_config") => (t!("every-dev-run-config"), Text("time_pct=100,repeats=3")),
        (_, "tag") => (t!("every-dev-tag"), Text("share")),
        (_, "readonly") => (t!("every-dev-readonly"), Toggle(false)),
        (_, "owners") => (t!("every-dev-owners"), Choice(&["squash", "passthrough"])),
        (_, "uid") => (t!("every-dev-uid"), Maybe("0")),
        (_, "gid") => (t!("every-dev-gid"), Maybe("0")),
        (_, "uid_map") => (t!("every-dev-uid-map"), Text("")),
        (_, "gid_map") => (t!("every-dev-gid-map"), Text("")),
        (_, "gain") => (t!("every-dev-gain"), Number(1.0, 0.0, 16.0, 0.1)),
        (_, "axes") => (t!("every-dev-axes"), Texts("x, y, z, rx, ry, rz")),
        (_, "buttons") => (t!("every-dev-buttons"), Numbers("1, 2, 3, 4")),
        (_, "mac") => (t!("every-dev-mac"), Text("08:00:69:12:34:56")),
        (_, "standard") => (t!("every-dev-standard"), Choice(&["ntsc", "pal"])),
        (_, "fit") => (t!("every-dev-fit"), Choice(&["stretch", "letterbox"])),
        (_, "prebuf_ms") => (t!("every-dev-prebuf"), Number(20.0, 0.0, 1000.0, 1.0)),
        (_, "latency_ms") => (t!("every-dev-latency"), Maybe("auto")),
        (_, "channels") => (t!("every-dev-channels"), Number(2.0, 2.0, 8.0, 2.0)),
        (_, "input") => (t!("every-dev-input"), Text("off")),
        (_, "input_first") => (t!("every-dev-input-first"), Maybe("1")),
        (_, "output") => (t!("every-dev-output"), Text("default")),
        (_, "output_first") => (t!("every-dev-output-first"), Maybe("1")),
        // A key newer than this table.
        (_, key) => (key.to_string(), Any),
    }
}

/// What a new entry has to have to be read at all.
fn needed(ty: &str) -> &'static [(&'static str, &'static str)] {
    match ty {
        "nvme" => &[("path", "nvme.raw")],
        "virtio_9p" => &[("path", ".")],
        "hostserial" => &[("path", "/dev/ttyUSB0"), ("at", "serial2")],
        "midi_synth" => &[("path", "synth.sf2"), ("at", "serial2")],
        "midi_raw" if cfg!(target_os = "macos") => &[("path", "coremidi"), ("at", "serial2")],
        "midi_raw" => &[("path", "/dev/snd/midiC1D0"), ("at", "serial2")],
        "spaceball" | "serial" => &[("at", "serial2")],
        "net" => &[("at", "ethernet")],
        "none" => &[("at", "keyboard")],
        "express" => &[("model", "xz")],
        "impact" => &[("model", "solid")],
        "vpro" => &[("model", "v12")],
        "kona" => &[("model", "ir3")],
        _ => &[],
    }
}

/// The disks have a table of their own.
fn listed(ty: &str) -> bool {
    !matches!(ty, "hdd" | "cdrom" | "daynaport")
}

/// `s` for good: the ids of fields are few, and each is kept once.
fn intern(s: &str) -> &'static str {
    static KEPT: Mutex<Option<HashSet<&'static str>>> = Mutex::new(None);
    let mut kept = KEPT.lock();
    let kept = kept.get_or_insert_default();
    kept.get(s).copied().unwrap_or_else(|| {
        let s: &'static str = Box::leak(s.into());
        kept.insert(s);
        s
    })
}

/// The id of a field made here, if `id` can be one.
pub fn field_id(id: &str) -> Option<&'static str> {
    let known = id.strip_prefix(KEY).is_some_and(|k| KEYS.iter().any(|x| x.path == k));
    (known || id == ADD || device_of(id).is_some()).then(|| intern(id))
}

fn device_of(id: &str) -> Option<(usize, &str)> {
    let (n, key) = id.strip_prefix(DEVICE)?.split_once('.')?;
    let known = [REMOVE, "at", "name"].contains(&key) || DEVICE_TYPES.iter().any(|t| t.keys.contains(&key));
    known.then_some((n.parse().ok()?, key))
}

/// Whether `id`'s value is a folder, for the picker.
pub fn picks_folder(cfg: &MachineConfig, id: &str) -> bool {
    device_of(id).and_then(|(n, key)| Some(matches!(option(cfg.devices.get(n)?.device.spec().name, key).1, Folder))).unwrap_or(false)
}

fn plain(v: &Toml) -> String {
    match v {
        Toml::String(s) => s.clone(),
        v => v.to_string(),
    }
}

fn number(v: &Toml) -> Option<f64> {
    v.as_float().or_else(|| v.as_integer().map(|n| n as f64))
}

/// The control for a key that has `v` now.
fn shown(kind: Kind, v: Option<&Toml>) -> FieldKind {
    let text = |value: String, placeholder: &str| FieldKind::Text { value, placeholder: placeholder.into(), error: None };
    let list = |v: Option<&Toml>| v.and_then(Toml::as_array).map(|a| a.iter().map(plain).collect::<Vec<_>>().join(", ")).unwrap_or_default();
    match kind {
        Toggle(default) => FieldKind::Toggle(v.and_then(Toml::as_bool).unwrap_or(default)),
        Number(default, min, max, step) => FieldKind::Number { value: v.and_then(number).unwrap_or(default), min, max, step, unit: String::new() },
        Maybe(none) => text(v.map(plain).unwrap_or_default(), none),
        Hex => text(v.and_then(Toml::as_integer).map(|n| format!("{n:#06x}")).unwrap_or_default(), &t!("common-auto")),
        Text(none) => text(v.map(plain).unwrap_or_default(), none),
        Texts(none) | Numbers(none) => text(list(v), none),
        Choice(of) | OneOf(of) => {
            let now = v.map(plain);
            FieldKind::Choice { options: of.iter().map(|s| s.to_string()).collect(), selected: now.and_then(|n| of.iter().position(|o| *o == n)).unwrap_or(0) }
        }
        File => FieldKind::Path { value: v.map(plain).unwrap_or_default(), pick: PickKind::File { filters: Vec::new() } },
        Folder => FieldKind::Path { value: v.map(plain).unwrap_or_default(), pick: PickKind::Folder },
        Any => text(v.map(|v| v.to_string()).unwrap_or_default(), ""),
    }
}

/// What the file says for `value`; none when the key is to be left out.
fn written(kind: Kind, value: Value) -> Result<Option<Toml>, String> {
    let whole = |n: f64| if n.fract() == 0.0 { Toml::Integer(n as i64) } else { Toml::Float(n) };
    let parsed = |s: &str| -> Result<Toml, String> {
        if let Some(hex) = s.strip_prefix("0x") {
            return i64::from_str_radix(hex, 16).map(Toml::Integer).map_err(|_| t!("every-not-a-number", text = s));
        }
        s.parse().map(whole).map_err(|_| t!("every-not-a-number", text = s))
    };
    let parts = |s: &str| s.split(',').map(|p| p.trim().to_string()).filter(|p| !p.is_empty()).collect::<Vec<_>>();
    Ok(match (kind, value) {
        (Toggle(default), Value::Bool(on)) => (on != default).then_some(Toml::Boolean(on)),
        (Number(default, min, max, _), Value::Number(n)) => {
            let n = n.clamp(min, max);
            (n != default).then(|| whole(n))
        }
        (OneOf(of), Value::Index(i)) => of.get(i).map(|s| Toml::String(s.to_string())),
        (Choice(of), Value::Index(i)) => (i > 0).then(|| of.get(i)).flatten().map(|s| Toml::String(s.to_string())),
        (_, Value::Text(s)) if s.trim().is_empty() => None,
        (Maybe(_) | Hex, Value::Text(s)) => Some(parsed(s.trim())?),
        (Text(_) | File | Folder, Value::Text(s)) => Some(Toml::String(s.trim().into())),
        (Texts(_), Value::Text(s)) => Some(Toml::Array(parts(&s).into_iter().map(Toml::String).collect())),
        (Numbers(_), Value::Text(s)) => Some(Toml::Array(parts(&s).iter().map(|p| parsed(p)).collect::<Result<_, _>>()?)),
        (Any, Value::Text(s)) => Some(format!("v = {s}").parse::<Table>().map_err(|e| e.message().to_string())?.remove("v").expect("one key")),
        _ => return Err(t!("every-wrong-kind")),
    })
}

fn table_of(cfg: &MachineConfig) -> Table {
    cfg.to_toml(Dump::Full).ok().and_then(|t| t.parse().ok()).unwrap_or_default()
}

fn at<'a>(t: &'a Table, path: &str) -> Option<&'a Toml> {
    let mut parts = path.split('.');
    let mut v = t.get(parts.next()?)?;
    for p in parts {
        v = v.get(p)?;
    }
    Some(v)
}

fn put(t: &mut Table, path: &str, v: Option<Toml>) {
    match path.split_once('.') {
        Some((first, rest)) => {
            if let Some(t) = t.entry(first).or_insert_with(|| Table::new().into()).as_table_mut() {
                put(t, rest, v);
            }
        }
        None => match v {
            Some(v) => _ = t.insert(path.into(), v),
            None => _ = t.remove(path),
        },
    }
}

fn device_table(d: &ConfiguredDevice) -> Table {
    Table::try_from(d).unwrap_or_default()
}

/// The device types the machine has a slot for.
fn types(p: P) -> Vec<&'static str> {
    static KNOWN: Mutex<Vec<(P, Vec<&'static str>)>> = Mutex::new(Vec::new());
    let mut known = KNOWN.lock();
    if let Some((_, t)) = known.iter().find(|k| k.0 == p) {
        return t.clone();
    }
    let mut bare = MachineConfig::default();
    bare.machine.profile = p;
    bare.devices.clear();
    let fits = |ty: &str| listed(ty) && with_placed(&bare, ty).is_ok();
    let t: Vec<_> = DEVICE_TYPES.iter().map(|t| t.name).filter(|ty| fits(ty)).collect();
    known.push((p, t.clone()));
    t
}

/// `cfg` with a new `ty` entry, where it goes by itself.
fn with_new(cfg: &MachineConfig, ty: &str) -> Result<MachineConfig, String> {
    let mut t = Table::from_iter([("type".to_string(), Toml::String(ty.into()))]);
    t.extend(needed(ty).iter().map(|(k, v)| (k.to_string(), Toml::String(v.to_string()))));
    let mut c = cfg.clone();
    c.devices.push(ConfiguredDevice::from_table(t)?);
    DevicePlacement::new(&c)?;
    Ok(c)
}

/// `cfg` with a new `ty` entry, and a carrier for it when it needs one.
fn with_placed(cfg: &MachineConfig, ty: &str) -> Result<MachineConfig, String> {
    // A card takes the place of one of its kind; here a second is a second.
    if needed(ty).is_empty() && !cfg.has_device(ty) {
        if let Some(c) = hardware::with_card(cfg, ty) {
            return Ok(c);
        }
    }
    with_new(cfg, ty).or_else(|e| {
        let on = |carrier: &&str| with_new(cfg, carrier).and_then(|c| with_new(&c, ty)).ok();
        hardware::CARRIERS.iter().filter(|c| !cfg.has_device(c)).find_map(on).ok_or(e)
    })
}

/// Add the fields to `sections`. `enabled` is whether what takes effect at
/// power on can change, and `error` what was wrong with a field's last value.
pub fn add_to(sections: &mut Vec<Section>, cfg: &MachineConfig, enabled: &dyn Fn() -> Enabled, error: Option<&(&'static str, String)>) {
    let table = table_of(cfg);
    let p = cfg.machine.profile;
    let with_error = |f: Field, out: &mut Vec<Field>| {
        let wrong = error.filter(|e| e.0 == f.id).map(|e| e.1.clone());
        out.push(f);
        out.extend(wrong.map(|text| note(Severity::Error, text)));
    };
    let mut places: Vec<(&str, Vec<Field>)> = Vec::new();
    for k in KEYS.iter().filter(|k| (k.on)(p)) {
        let help = [(k.help)(), t!("every-key", key = k.path)].into_iter().filter(|h| !h.is_empty()).collect::<Vec<_>>().join(" ");
        let f = Field { id: intern(&format!("{KEY}{}", k.path)), label: (k.label)(), help: Some(help), kind: shown(k.kind, at(&table, k.path)), enabled: enabled() };
        if !places.iter().any(|(s, _)| *s == k.section) {
            places.push((k.section, Vec::new()));
        }
        with_error(f, &mut places.iter_mut().find(|(s, _)| *s == k.section).expect("just made").1);
    }

    let mut devices = Vec::new();
    let mut count = 0;
    let where_at = DevicePlacement::lenient(cfg, &cfg.devices);
    for (n, d) in cfg.devices.iter().enumerate().filter(|(_, d)| listed(d.device.spec().name)) {
        count += 1;
        let ty = d.device.spec().name;
        let name = match where_at.at(n) {
            Some(at) => t!("every-dev-title", device = d.device.summary(), slot = at.to_string()),
            None => d.device.summary(),
        };
        devices.push(note(Severity::Info, name));
        let t = device_table(d);
        for key in ["at", "name"].iter().chain(d.device.spec().keys) {
            let (label, kind) = option(ty, key);
            let help = Some(t!("every-key", key = *key));
            with_error(Field { id: intern(&format!("{DEVICE}{n}.{key}")), label, help, kind: shown(kind, t.get(*key)), enabled: enabled() }, &mut devices);
        }
        devices.push(Field { id: intern(&format!("{DEVICE}{n}.{REMOVE}")), label: t!("every-dev-remove", device = ty), help: None, kind: FieldKind::Action, enabled: enabled() });
    }
    let options = std::iter::once(t!("every-dev-add-choose")).chain(types(p).iter().map(|s| s.to_string())).collect();
    with_error(Field { id: ADD, label: t!("every-dev-add"), help: Some(t!("every-dev-add-help")), kind: FieldKind::Choice { options, selected: 0 }, enabled: enabled() }, &mut devices);

    let mut new = Vec::new();
    for (id, fields) in places {
        match sections.iter_mut().find(|s| s.id == id) {
            Some(s) => s.fields.extend(fields),
            None => new.push(Section {
                id,
                title: if id == DETAILS { t!("every-section-details") } else { t!("every-section-testing") },
                summary: if id == DETAILS { t!("every-section-details-summary") } else { t!("every-section-testing-summary") },
                icon: if id == DETAILS { Icon::Edit } else { Icon::Check },
                fields,
            }),
        }
    }
    new.insert(1.min(new.len()), Section {
        id: "settings.devices",
        title: t!("every-section-devices"),
        summary: t!("every-section-devices-summary", count = count),
        icon: Icon::Extension,
        fields: devices,
    });
    // The whole file stays last.
    let last = sections.len().saturating_sub(1);
    sections.splice(last..last, new);
}

fn note(severity: Severity, text: String) -> Field {
    Field { id: field::NOTE, label: String::new(), help: None, kind: FieldKind::Note(severity, text), enabled: Enabled::Yes }
}

/// Set the field `id`, one of [`field_id`]'s. Says whether anything changed.
pub fn set(cfg: &mut MachineConfig, id: &str, value: Value) -> Result<bool, String> {
    let new = if id == ADD {
        let Value::Index(i) = value else { return Err(t!("every-wrong-kind")) };
        let Some(&ty) = i.checked_sub(1).and_then(|i| types(cfg.machine.profile).get(i).copied()).as_ref() else { return Ok(false) };
        with_placed(cfg, ty)?
    } else if let Some((n, key)) = device_of(id) {
        let d = cfg.devices.get(n).ok_or_else(|| t!("every-wrong-kind"))?;
        let mut c = cfg.clone();
        if key == REMOVE {
            c.devices.remove(n);
        } else {
            let mut t = device_table(d);
            put(&mut t, key, written(option(d.device.spec().name, key).1, value)?);
            c.devices[n] = ConfiguredDevice::from_table(t)?;
        }
        DevicePlacement::new(&c)?;
        c
    } else {
        let k = id.strip_prefix(KEY).and_then(|p| KEYS.iter().find(|k| k.path == p)).ok_or_else(|| t!("every-wrong-kind"))?;
        let mut t = table_of(cfg);
        let syphon = k.path == "graphics.syphon" && matches!(value, Value::Bool(true));
        put(&mut t, k.path, written(k.kind, value)?);
        if syphon && cfg.graphics.raster == iris::config::RasterUnit::Wgpu && cfg.gpu_raster_boards().contains(&iris::config::GraphicsBoard::Newport) {
            // Syphon takes a Newport's screen from the CPU: the config is refused with both.
            put(&mut t, "graphics.raster", Some("cpu".into()));
            put(&mut t, "graphics.gpu_present", None);
        }
        let text = toml::to_string(&t).map_err(|e| e.to_string())?;
        MachineConfig::from_toml_str(&text).map_err(|e| e.message().to_string())?
    };
    let changed = table_of(&new) != table_of(cfg);
    if changed {
        *cfg = new;
    }
    Ok(changed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controller::settings::{SettingsAction, SettingsController};

    fn machine(p: P) -> MachineConfig {
        let mut cfg = MachineConfig::default();
        cfg.machine.profile = p;
        hardware::switch_profile(&mut cfg, P::IndyIp24);
        cfg
    }

    #[test]
    fn syphon_and_drawing_on_the_gpu_go_together_but_on_a_newport() {
        use crate::controller::settings::field::GPU_RASTER;
        use iris::config::RasterUnit;
        let mut c = SettingsController::default();
        let mut on = |cfg: &mut MachineConfig, field| c.apply(SettingsAction::Set { field, value: Value::Bool(true) }, cfg, None).0;
        let syphon = field_id("settings.key.graphics.syphon").unwrap();
        for syphon_first in [true, false] {
            let mut cfg = machine(P::OctaneIp30);
            for field in if syphon_first { [syphon, GPU_RASTER] } else { [GPU_RASTER, syphon] } {
                assert!(on(&mut cfg, field));
            }
            assert_eq!((cfg.graphics.raster, cfg.graphics.syphon), (RasterUnit::Wgpu, true));
        }
        let mut cfg = machine(P::IndyIp24);
        cfg.graphics.raster = RasterUnit::Wgpu;
        assert!(on(&mut cfg, syphon));
        assert_eq!((cfg.graphics.raster, cfg.graphics.syphon), (RasterUnit::Cpu, true));
        assert!(on(&mut cfg, GPU_RASTER));
        assert_eq!((cfg.graphics.raster, cfg.graphics.syphon), (RasterUnit::Wgpu, false));
    }

    #[test]
    fn a_second_device_of_a_kind_leaves_the_first_alone() {
        let mut cfg = machine(P::OctaneIp30);
        let add = |cfg: &mut MachineConfig, ty| set(cfg, ADD, Value::Index(types(P::OctaneIp30).iter().position(|t| *t == ty).unwrap() + 1));
        let all = |cfg: &MachineConfig| cfg.devices.iter().map(device_table).collect::<Vec<_>>();
        assert_eq!(add(&mut cfg, "ice1724"), Ok(true), "on a cage of its own");
        let first = all(&cfg);
        assert!(add(&mut cfg, "pci_cage").is_err(), "there is room for one");
        assert_eq!(all(&cfg), first);
        assert_eq!(add(&mut cfg, "ice1724"), Ok(true));
        assert_eq!(all(&cfg)[..first.len()], first);
        assert_eq!(cfg.devices.len(), first.len() + 1);
    }

    /// The keys a table of the file takes: what it says when one is wrong.
    fn keys_of(table: &str) -> Vec<String> {
        let text = if table.is_empty() { "zzz = 1".to_string() } else { format!("[{table}]\nzzz = 1") };
        let e = toml::from_str::<MachineConfig>(&text).expect_err("no key is called zzz").to_string();
        let (_, list) = e.split_once("expected ").unwrap_or_else(|| panic!("[{table}]: {e}"));
        list.split('`').skip(1).step_by(2).map(String::from).collect()
    }

    /// Keys with a control in another section.
    const ELSEWHERE: &[&str] = &[
        "prom", "nvram", "nveeprom", "banks", "nat_subnet", "port_forward", "devices", "nfs", "rtc_offset",
        "machine.profile", "machine.cpu", "machine.cpus", "machine.nodes", "network.nfs_pcap_ip", "network.tftp_dir", "network.rsh_dir",
        "graphics.raster", "vnc.listen", "vnc.max_fps", "vnc.password_file",
        "jitv2.threads", "jitv2.intrun", "jitv2.cache", "jitv2.cache_dir",
        "perf.thread_affinity", "perf.cpu_core", "perf.rex3_core", "perf.refresh_core", "perf.full_speed_hidden",
    ];
    /// Keys that are not for a person to set: older spellings that still load,
    /// tables whose keys are looked at here, and what the program itself writes.
    const NOT_SHOWN: &[&str] = &[
        "schema", "machine", "network", "graphics", "vnc", "jitv2", "debug", "perf", "clock",
        "o2", "octane", "origin200", "origin2000", "onyx2", "fuel", "tezro", "origin3200", "onyx3000",
        "scsi", "vino", "audio", "impact", "ultra64", "virtio_serial", "virtio_9p", "test_device", "test_device_dump", "test_device_run_config",
        "machine.c_bricks", "network.mode", "network.pcap_interface", "network.mac", "network.stream",
        "graphics.board", "graphics.heads", "graphics.resolution", "graphics.flash", "graphics.newport_mode", "debug.gui_gl_capture", "debug.debug_log",
        "serial_port_a", "serial_port_b", "serial_socket_a", "serial_socket_b", "serial_log_a", "serial_log_b",
    ];

    #[test]
    fn every_key_of_the_file_has_a_control() {
        let mut missing = Vec::new();
        for table in ["", "machine", "network", "graphics", "vnc", "jitv2", "debug", "perf", "clock"] {
            for key in keys_of(table) {
                let path = if table.is_empty() { key } else { format!("{table}.{key}") };
                if !KEYS.iter().any(|k| k.path == path) && !ELSEWHERE.contains(&path.as_str()) && !NOT_SHOWN.contains(&path.as_str()) {
                    missing.push(path);
                }
            }
        }
        assert!(missing.is_empty(), "no control for {missing:?}");
        for t in DEVICE_TYPES.iter().filter(|t| listed(t.name)) {
            for key in t.keys {
                assert_ne!(option(t.name, key).0, **key, "{}.{key} needs a label", t.name);
            }
        }
    }

    #[test]
    fn every_key_can_be_set_and_put_back() {
        for p in P::ALL {
            let first = machine(p);
            for k in KEYS.iter().filter(|k| (k.on)(p)) {
                let id = field_id(&format!("{KEY}{}", k.path)).unwrap();
                let new = match (k.path, k.kind) {
                    ("machine.console", _) => Value::Text("serial2".into()),
                    ("machine.l1_revision", _) => Value::Text("1.2.3".into()),
                    ("graphics.tile", _) => Value::Text("64".into()),
                    ("machine.clock_multiplier", _) => Value::Text("3".into()),
                    (_, Toggle(d)) => Value::Bool(!d),
                    (_, Number(d, ..)) => Value::Number(d + 1.0),
                    (_, Maybe(_)) => Value::Text("9".into()),
                    (_, Hex) => Value::Text("0x0440".into()),
                    (_, Choice(_)) => Value::Index(1),
                    _ => Value::Text("a, b".into()),
                };
                let mut cfg = first.clone();
                let before = shown(k.kind, at(&table_of(&cfg), k.path));
                assert_eq!(set(&mut cfg, id, new.clone()), Ok(true), "{p:?} {}", k.path);
                let now = shown(k.kind, at(&table_of(&cfg), k.path));
                assert_ne!(now, before, "{p:?} {}", k.path);
                let back = match before {
                    FieldKind::Toggle(on) => Value::Bool(on),
                    FieldKind::Number { value, .. } => Value::Number(value),
                    FieldKind::Choice { selected, .. } => Value::Index(selected),
                    FieldKind::Text { value, .. } | FieldKind::Path { value, .. } => Value::Text(value),
                    _ => unreachable!(),
                };
                assert_eq!(set(&mut cfg, id, back), Ok(true), "{p:?} {}", k.path);
                assert_eq!(shown(k.kind, at(&table_of(&cfg), k.path)), shown(k.kind, at(&table_of(&first), k.path)), "{p:?} {}", k.path);
            }
        }
    }

    #[test]
    fn devices_come_go_and_change() {
        let mut c = SettingsController::default();
        let mut cfg = machine(P::OctaneIp30);
        let set = |c: &mut SettingsController, cfg: &mut MachineConfig, id: &str, value| {
            c.apply(SettingsAction::Set { field: field_id(id).unwrap(), value }, cfg, None).0
        };
        for ty in ["audio", "nvme", "midi_raw", "personal_video", "rad"] {
            let i = types(P::OctaneIp30).iter().position(|t| *t == ty).unwrap_or_else(|| panic!("{ty}"));
            assert!(set(&mut c, &mut cfg, ADD, Value::Index(i + 1)), "{ty}: {:?}", c.sections(&cfg, false).iter().flat_map(|s| &s.fields).find(|f| matches!(f.kind, FieldKind::Note(Severity::Error, _))));
        }
        let n = cfg.devices.iter().position(|d| d.device.spec().name == "audio").unwrap();
        assert!(set(&mut c, &mut cfg, &format!("{DEVICE}{n}.prebuf_ms"), Value::Number(35.0)));
        assert!(set(&mut c, &mut cfg, &format!("{DEVICE}{n}.input"), Value::Text("BlackHole 16ch".into())));
        assert!(cfg.to_toml(Dump::Full).unwrap().contains("prebuf_ms = 35"));
        // A wrong value stays out, and the screen says why.
        assert!(!set(&mut c, &mut cfg, &format!("{DEVICE}{n}.at"), Value::Text("nowhere".into())));
        let errors = |c: &SettingsController, cfg: &MachineConfig| c.sections(cfg, false).iter().flat_map(|s| s.fields.clone()).filter(|f| matches!(f.kind, FieldKind::Note(Severity::Error, _))).count();
        assert_eq!(errors(&c, &cfg), 1);
        let count = cfg.devices.len();
        assert!(set(&mut c, &mut cfg, &format!("{DEVICE}{n}.{REMOVE}"), Value::Bool(true)));
        assert_eq!((cfg.devices.len(), errors(&c, &cfg)), (count - 1, 0));
    }
}
