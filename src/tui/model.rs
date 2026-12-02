//! The configuration builder's model: the open file, its machine's slots and what is in each, and the edits a user
//! makes. No terminal here; `super` draws it.

use std::path::{Path, PathBuf};

use crate::config::{CacheModel, Cli, Dump, GraphicsBoard, MachineConfig, MachineProfile};
use crate::devices::{ConfiguredDevice, DeviceModel, DEVICE_TYPES};
use crate::slot_path::MachineSlotPath;
use crate::topology::{DeviceFamily, DevicePlacement, MachineSlotKind};

use super::settings;

/// The file being edited.
pub struct Doc {
    /// Where it is saved; until it is `named`, only the name a save suggests.
    pub path: PathBuf,
    /// The user has named the file: it was opened, or created under a name. A new machine started without one
    /// asks for it on the first save.
    pub named: bool,
    pub cfg: MachineConfig,
    /// Changed since it was opened or saved.
    pub dirty: bool,
    /// What reading the file said: older keys it turned into their current form, a device with no slot.
    pub notes: Vec<String>,
    /// Whether a save would replace a file that is there, and whether that file has been kept as `.bak`.
    exists: bool,
    backed_up: bool,
}

/// What a slot holds.
#[derive(Clone, Debug, PartialEq)]
pub enum Content {
    /// A part of the board, which takes nothing itself.
    Builtin(String),
    /// A device: an entry of the config (its index in `cfg.devices`), or one the machine adds when `index` is `None`.
    /// `default` when the user did not choose it.
    Device { index: Option<usize>, summary: String, default: bool },
    Empty,
}

/// One line of the slot tree.
#[derive(Clone, Debug)]
pub struct SlotRow {
    pub path: MachineSlotPath,
    pub depth: usize,
    /// The slot's step under its parent, with its aliases.
    pub label: String,
    pub content: Content,
    /// What the slot takes, as `--list-slots` says it.
    pub takes: String,
    /// Whether a device can be put here.
    pub open: bool,
}

/// An entry of the file that found no slot.
#[derive(Clone, Debug)]
pub struct Unplaced {
    pub index: usize,
    pub summary: String,
    pub error: String,
}

/// A device entry being written (its type, then a line per key), or the machine's own settings.
#[derive(Clone, Debug)]
pub struct Form {
    /// The device type; `machine` for the machine form.
    pub ty: &'static str,
    /// The entry it replaces, `None` for a new one.
    pub index: Option<usize>,
    pub fields: Vec<Field>,
    pub kind: FormKind,
}

/// What a form writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FormKind {
    /// A `[[devices]]` entry.
    Device,
    /// The machine, its processor and clock (`m`).
    Machine,
    /// Every other key of the file (`c`): see [`super::settings`].
    Settings,
}

impl Form {
    /// The value of `key`, trimmed; empty when the form has no such line.
    pub fn value(&self, key: &str) -> &str {
        self.fields.iter().find(|f| f.key == key).map_or("", |f| f.value.trim())
    }
}

#[derive(Clone, Debug)]
pub struct Field {
    pub key: String,
    /// As typed: TOML when it reads as TOML, else a string (as `--device` reads a value).
    pub value: String,
    /// The values the key takes, when there are few.
    pub choices: Vec<String>,
    /// What an empty value means, shown in its place.
    pub hint: String,
}

impl Field {
    /// Whether the value names a file, which the file browser can pick.
    pub fn is_file(&self) -> bool {
        let key = self.key.rsplit('.').next().unwrap_or("");
        matches!(
            key,
            "path" | "flash" | "discs" | "prom" | "nvram" | "nveeprom" | "load_elf" | "serial_log" | "l1_log" | "controller_store"
                | "io_prom" | "password_file" | "test_device_dump" | "test_device_run_config"
        )
    }

    /// Whether the value names a directory, which the file browser can pick too.
    pub fn is_dir(&self) -> bool {
        matches!(self.key.as_str(), "nfs.shared_dir" | "network.tftp_dir" | "network.rsh_dir" | "jitv2.cache_dir")
    }

    /// Whether the key takes a list of files (a CD changer's `discs`).
    pub fn is_list(&self) -> bool {
        self.key == "discs"
    }

    /// Take a file the browser picked: the value of a single-file key, one more entry of a list.
    pub fn pick(&mut self, file: &str) {
        if !self.is_list() {
            self.value = file.to_string();
            return;
        }
        let mut files = match list(self.value.trim()) {
            toml::Value::Array(a) => a,
            _ => Vec::new(),
        };
        files.push(file.into());
        self.value = toml::Value::Array(files).to_string();
    }
}

/// The device type named `ty`.
fn device_type(ty: &str) -> Option<&'static crate::devices::DeviceTypeSpec> {
    DEVICE_TYPES.iter().find(|t| t.name == ty)
}

impl Doc {
    /// Read `path`, with the command line's changes when `cli` is given.
    pub fn open(path: &Path, cli: Option<&Cli>) -> Result<Doc, String> {
        let cfg = MachineConfig::try_load(&path.to_string_lossy())?;
        let cfg = match cli {
            Some(cli) => cli.apply(cfg),
            None => cfg,
        };
        Ok(Doc::settled(path, cfg, true))
    }

    /// The file at `path` as `text`, fixed by hand after it did not read; it is written when saved.
    pub fn from_text(path: &Path, text: &str) -> Result<Doc, String> {
        let cfg = MachineConfig::from_toml_str(text).map_err(|e| e.message().to_string())?;
        cfg.clone().resolved()?;
        let mut doc = Doc::settled(path, cfg, path.exists());
        doc.dirty = true;
        Ok(doc)
    }

    /// A new file for `profile` at `path`, which is not written until it is saved. Unless `named`, `path` is only
    /// the name the first save suggests.
    pub fn create(path: &Path, profile: MachineProfile, cli: Option<&Cli>, named: bool) -> Result<Doc, String> {
        let cfg = MachineConfig::from_toml_str(&format!("[machine]\nprofile = \"{}\"\n", profile.name())).map_err(|e| e.message().to_string())?;
        let cfg = match cli {
            Some(cli) => cli.apply(cfg),
            None => cfg,
        };
        let mut doc = Doc::settled(path, cfg, named && path.exists());
        doc.named = named;
        doc.dirty = true;
        Ok(doc)
    }

    fn settled(path: &Path, cfg: MachineConfig, exists: bool) -> Doc {
        let mut doc = Doc { path: path.to_path_buf(), named: true, cfg, dirty: false, notes: Vec::new(), exists, backed_up: false };
        doc.settle();
        if !doc.cfg.old_keys.is_empty() {
            doc.notes.push(format!("converted from older keys ({}); saving writes the current ones", doc.cfg.old_keys.join(", ")));
        }
        doc
    }

    /// Fold the older card flags into entries, as a run does. A device with no slot is shown, not refused.
    fn settle(&mut self) {
        let _ = self.cfg.resolve_slots();
    }

    fn placement(&self) -> DevicePlacement {
        DevicePlacement::lenient(&self.cfg, &self.cfg.devices)
    }

    /// The machine's slots, each with what is in it, and the entries that found none.
    pub fn rows(&self) -> (Vec<SlotRow>, Vec<Unplaced>) {
        let p = self.placement();
        let n = self.cfg.devices.len();
        let mut held = std::collections::HashMap::new();
        let mut unplaced = Vec::new();
        for (d, path) in p.placed() {
            held.entry(path.clone()).or_insert((d.clone(), d.default));
        }
        for idx in 0..n {
            if let Some(error) = p.error(idx) {
                unplaced.push(Unplaced { index: idx, summary: self.cfg.devices[idx].device.summary(), error: error.to_string() });
            }
        }
        let entry_at = |path: &MachineSlotPath| (0..n).find(|&i| p.at(i) == Some(path));
        let mut rows: Vec<SlotRow> = Vec::new();
        for s in &p.slots {
            let parent = rows.iter().rposition(|r| s.path.starts_with(&r.path) && r.path != s.path);
            let depth = parent.map_or(0, |i| rows[i].depth + 1);
            let full = s.path.to_string();
            let step = match parent.map(|i| rows[i].path.to_string()) {
                Some(up) if !up.is_empty() => full.strip_prefix(&format!("{up}/")).unwrap_or(&full).to_string(),
                _ => full.clone(),
            };
            let label = if s.aliases.is_empty() { step } else { format!("{step} ({})", s.aliases.join(", ")) };
            let content = match (&s.kind, held.get(&s.path)) {
                (MachineSlotKind::Fixed(part) | MachineSlotKind::ScsiBus { part, .. } | MachineSlotKind::PciBus(part), _) => Content::Builtin(part.to_string()),
                (_, Some((d, default))) => Content::Device { index: entry_at(&s.path), summary: d.device.summary(), default: *default },
                (_, None) => Content::Empty,
            };
            let open = matches!(s.kind, MachineSlotKind::Open(f) if !f.is_empty()) || matches!(s.kind, MachineSlotKind::Extra { .. });
            rows.push(SlotRow { path: s.path.clone(), depth, label, content, takes: s.label(), open });
        }
        (rows, unplaced)
    }

    /// The device types that go in the slot at `path`.
    pub fn types_for(&self, path: &MachineSlotPath) -> Vec<&'static str> {
        let p = self.placement();
        let Some(slot) = p.slot(path) else { return Vec::new() };
        let boards: Vec<GraphicsBoard> = [slot.boards, slot.named].concat();
        DEVICE_TYPES
            .iter()
            .filter(|t| match t.family {
                DeviceFamily::Gfx => boards.iter().any(|b| b.family() == t.name),
                DeviceFamily::Empty => false,
                family => slot.kind.takes(family, true),
            })
            .map(|t| t.name)
            .collect()
    }

    /// A form for a new device of type `ty` at `path`.
    pub fn new_form(&self, ty: &'static str, path: &MachineSlotPath) -> Form {
        let mut form = Form { ty, index: None, fields: Vec::new(), kind: FormKind::Device };
        form.fields.push(field("type", ty.to_string(), self.type_choices(ty, path)));
        form.fields.push(field("name", String::new(), Vec::new()));
        form.fields.push(field("at", path.to_string(), Vec::new()));
        let spec = DEVICE_TYPES.iter().find(|t| t.name == ty).expect("a device type");
        for key in spec.keys() {
            form.fields.push(field(key, String::new(), self.choices(ty, key, Some(path))));
        }
        form
    }

    /// A form for entry `index`, or for the machine's default device at `path` (which becomes an entry when applied).
    pub fn edit_form(&self, index: Option<usize>, path: &MachineSlotPath) -> Option<Form> {
        let dev = match index {
            Some(i) => self.cfg.devices.get(i)?.clone(),
            None => {
                let p = self.placement();
                let (d, _) = p.placed().find(|(_, at)| *at == path)?;
                ConfiguredDevice { at: Some(path.to_string()), default: false, ..d.clone() }
            }
        };
        let ty = dev.device.spec().name;
        let table = toml::Table::try_from(&dev).ok()?;
        let mut form = Form { ty, index, fields: vec![field("type", ty.to_string(), self.type_choices(ty, path))], kind: FormKind::Device };
        for key in ["name", "at"].into_iter().chain(dev.device.spec().keys().iter().copied()) {
            let value = table.get(key).map(shown).unwrap_or_default();
            form.fields.push(field(key, value, self.choices(ty, key, Some(path))));
        }
        Some(form)
    }

    /// The types a form at `path` can switch to: those that fit the slot, and its own.
    fn type_choices(&self, ty: &'static str, path: &MachineSlotPath) -> Vec<String> {
        let mut types = self.types_for(path);
        if !types.contains(&ty) {
            types.insert(0, ty);
        }
        types.into_iter().map(String::from).collect()
    }

    /// `form` as a device of type `ty`: the same name and slot, and the values of the keys both types take.
    pub fn retype(&self, form: &Form, ty: &str) -> Result<Form, String> {
        let spec = device_type(ty).ok_or_else(|| format!("no device type {ty}"))?;
        let path: MachineSlotPath = form.value("at").parse().unwrap_or_else(|_| MachineSlotPath::root());
        let choices = form.fields.iter().find(|f| f.key == "type").map(|f| f.choices.clone()).unwrap_or_default();
        let mut new = Form { ty: spec.name, index: form.index, fields: vec![field("type", spec.name.to_string(), choices)], kind: FormKind::Device };
        for key in ["name", "at"] {
            new.fields.push(field(key, form.value(key).to_string(), Vec::new()));
        }
        for key in spec.keys() {
            let choices = self.choices(spec.name, key, Some(&path));
            let old = form.value(key);
            let value = if choices.is_empty() || choices.iter().any(|c| c == old) { old.to_string() } else { String::new() };
            new.fields.push(field(key, value, choices));
        }
        Ok(new)
    }

    /// The machine's settings as a form: the machine, its processor and how many, the node boards where it can
    /// have several, the cache model, the clock and the identity the processor reports.
    pub fn machine_form(&self) -> Form {
        Self::machine_fields(&self.cfg, self.cfg.machine.profile, None)
    }

    /// `form` again after its machine changed: the lines that machine has, keeping what still applies.
    pub fn machine_form_for(&self, form: &Form) -> Result<Form, String> {
        let profile = MachineProfile::from_name(form.value("profile"))?;
        Ok(Self::machine_fields(&self.cfg, profile, Some(form)))
    }

    fn machine_fields(cfg: &MachineConfig, profile: MachineProfile, keep: Option<&Form>) -> Form {
        let same = profile == cfg.machine.profile;
        let kept = |key: &str, choices: &[String], current: String| {
            let v = keep.map(|f| f.value(key).to_string()).unwrap_or(current);
            match choices.is_empty() || choices.contains(&v) {
                true => v,
                false => choices[0].clone(),
            }
        };
        let names = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let mut fields = vec![field("profile", profile.name().to_string(), MachineProfile::ALL.iter().map(|p| p.name().to_string()).collect())];
        let cpus: Vec<String> = profile.cpus().iter().map(|p| p.name()).collect();
        let cpu = if same { cfg.cpu().name() } else { cpus[0].clone() };
        fields.push(hinted("cpu", kept("cpu", &cpus, cpu), cpus, "the machine's first"));
        let counts = names(match profile.max_cpus() {
            4 => &["1", "2", "4"],
            2 => &["1", "2"],
            _ => &[],
        });
        if !counts.is_empty() {
            let each = if profile.node_boards_vary() { "processors on each node board" } else { "processors" };
            let n = if same { cfg.machine.cpus() } else { 1 };
            fields.push(hinted("cpus", kept("cpus", &counts, n.to_string()), counts, each));
        }
        if profile.node_boards_vary() {
            let n = if same { cfg.node_boards() } else { 1 };
            fields.push(hinted("nodes", kept("nodes", &names(&["1", "2"]), n.to_string()), names(&["1", "2"]), "node boards"));
        }
        let cache = |c: CacheModel| match c {
            CacheModel::Auto => "auto",
            CacheModel::Full => "full",
            CacheModel::Shadow => "shadow",
        };
        let caches = names(&["auto", "full", "shadow"]);
        fields.push(hinted("cache", kept("cache", &caches, cache(cfg.machine.cache).to_string()), caches, "the R10000 family always runs shadow"));
        let part = profile.part(Some(fields[1].value.as_str())).unwrap_or(profile.cpus()[0]);
        // The clock IRIX and the PROMs report, twice the Count rate that `[clock] fixed_mhz` sets.
        let mhz = cfg.clock.fixed_mhz.map(|m| (m * 2.0).to_string()).unwrap_or_default();
        fields.push(hinted("cpu_mhz", kept("cpu_mhz", &[], mhz), Vec::new(), &format!("the part's, {}", part.mhz)));
        let ratios: &[&str] = match part.family {
            crate::cpu::parts::Family::R4400 => &["2", "3", "4", "6", "8"],
            crate::cpu::parts::Family::R5000 => &["2", "3", "4", "5", "6", "7", "8"],
            _ => &[],
        };
        if !ratios.is_empty() {
            let ratios = names(ratios);
            let m = if same { cfg.machine.clock_multiplier.map(|m| m.to_string()).unwrap_or_default() } else { String::new() };
            let m = keep.map(|f| f.value("clock_multiplier").to_string()).filter(|v| v.is_empty() || ratios.contains(v)).unwrap_or(m);
            fields.push(hinted("clock_multiplier", m, ratios, "2: the processor clock over the system clock, as Config reports it"));
        }
        let hex = |v: Option<u32>| v.map(|v| format!("{v:#06x}")).unwrap_or_default();
        fields.push(hinted("prid", kept("prid", &[], hex(cfg.machine.prid)), Vec::new(), &format!("the part's, {:#06x}", part.prid())));
        fields.push(hinted("fpu_prid", kept("fpu_prid", &[], hex(cfg.machine.fpu_prid)), Vec::new(), "the part's"));
        Form { ty: "machine", index: None, fields, kind: FormKind::Machine }
    }

    /// Write the machine form into the file, as `[machine]` and `[clock]` keys; refused, with the config as it was,
    /// where the file would not read.
    pub fn apply_machine(&mut self, form: &Form) -> Result<(), String> {
        let mut t: toml::Table = toml::from_str(&self.text()?).map_err(|e| e.message().to_string())?;
        let set = |t: &mut toml::Table, key: &str, v: &str| match v {
            "" => {
                t.remove(key);
            }
            v => {
                t.insert(key.to_string(), value(v));
            }
        };
        let m = t.entry("machine").or_insert_with(|| toml::Table::new().into()).as_table_mut().ok_or("[machine] is not a table")?;
        for key in ["profile", "cpu", "cpus", "nodes", "prid", "fpu_prid", "clock_multiplier"] {
            set(m, key, form.value(key));
        }
        // A key the machine has no line for goes back to its default, and so does the default cache.
        m.remove("c_bricks");
        match form.value("cache") {
            "" | "auto" => m.remove("cache"),
            v => m.insert("cache".into(), v.into()),
        };
        let clock = t.entry("clock").or_insert_with(|| toml::Table::new().into()).as_table_mut().ok_or("[clock] is not a table")?;
        match form.value("cpu_mhz") {
            "" => {
                clock.remove("fixed_mhz");
            }
            v => {
                let mhz: f64 = v.parse().ok().filter(|m: &f64| *m > 0.0).ok_or_else(|| format!("cpu_mhz {v}: a clock in MHz"))?;
                clock.insert("fixed_mhz".into(), (mhz / 2.0).into());
            }
        }
        if clock.is_empty() {
            t.remove("clock");
        }
        let text = toml::to_string(&t).map_err(|e| e.to_string())?;
        // What a run would refuse of these keys; the rest of the file is checked as any edit is.
        let cfg = MachineConfig::from_toml_str(&text).map_err(|e| e.message().to_string())?;
        cfg.cpu_part()?;
        cfg.machine.profile.accepts_cpus(cfg.machine.cpus())?;
        cfg.clock_ec()?;
        self.set_text(&text)
    }

    /// The form of every key outside the devices and the machine form that this machine reads: empty where the file
    /// leaves the key to its default, which the line shows instead.
    pub fn settings_form(&self) -> Result<Form, String> {
        let profile = self.cfg.machine.profile;
        let file: toml::Table = toml::from_str(&self.text()?).map_err(|e| e.message().to_string())?;
        let base = settings::defaults(profile);
        let fields = settings::SETTINGS
            .iter()
            .filter(|s| s.fits(profile))
            .map(|s| {
                let value = settings::get(&file, s.key).map(shown).unwrap_or_default();
                let hint = match (s.hint, settings::get(&base, s.key)) {
                    ("", Some(v)) => shown(v),
                    (h, _) => h.to_string(),
                };
                Field { key: s.key.to_string(), value, choices: s.choices.iter().map(|c| c.to_string()).collect(), hint }
            })
            .collect();
        Ok(Form { ty: "settings", index: None, fields, kind: FormKind::Settings })
    }

    /// Write the settings form into the file: a value sets its key, an empty one leaves it to the default. Refused,
    /// with the config as it was, where the file would not read.
    pub fn apply_settings(&mut self, form: &Form) -> Result<(), String> {
        let mut t: toml::Table = toml::from_str(&self.text()?).map_err(|e| e.message().to_string())?;
        for f in &form.fields {
            let v = f.value.trim();
            settings::set(&mut t, &f.key, (!v.is_empty()).then(|| value(v))).map_err(|e| format!("{}: {e}", f.key))?;
        }
        let text = toml::to_string(&t).map_err(|e| e.to_string())?;
        self.set_text(&text)
    }

    fn choices(&self, ty: &str, key: &str, path: Option<&MachineSlotPath>) -> Vec<String> {
        match key {
            "model" => {
                let fits = path.and_then(|p| self.placement().slot(p).map(|s| [s.boards, s.named].concat()));
                GraphicsBoard::ALL
                    .into_iter()
                    .filter(|b| b.family() == ty && fits.as_ref().is_none_or(|f| f.contains(b)))
                    .map(|b| b.as_str().to_string())
                    .collect()
            }
            "overlay" | "scratch" | "write_cache" | "readonly" => vec!["true".into(), "false".into()],
            _ => Vec::new(),
        }
    }

    /// Write `form` into the file: the entry it edits, or a new one.
    pub fn apply(&mut self, form: &Form) -> Result<(), String> {
        let mut t = toml::Table::new();
        t.insert("type".into(), form.ty.into());
        for f in form.fields.iter().filter(|f| f.key != "type") {
            let v = f.value.trim();
            if !v.is_empty() {
                t.insert(f.key.clone(), if f.is_list() { list(v) } else { value(v) });
            }
        }
        let dev = ConfiguredDevice::from_table(t)?;
        let written = toml::Table::try_from(&dev).ok();
        let (before, dirty) = (self.cfg.clone(), self.dirty);
        match form.index {
            Some(i) => self.cfg.devices[i] = dev,
            None => self.cfg.devices.push(dev),
        }
        self.changed();
        // Refused where it cannot go (a taken slot, a bad name), with the config as it was.
        let p = self.placement();
        let at = self.cfg.devices.iter().position(|d| toml::Table::try_from(d).ok() == written);
        if let Some(e) = at.and_then(|i| p.error(i)) {
            let e = e.to_string();
            (self.cfg, self.dirty) = (before, dirty);
            return Err(e);
        }
        Ok(())
    }

    /// Take entry `index` out of the file. Without the last entry it is a file that names no device, and gets the
    /// default disks as it would when read.
    pub fn remove(&mut self, index: usize) {
        self.cfg.devices.remove(index);
        if self.cfg.devices.is_empty() {
            self.cfg.devices = MachineConfig::default().devices;
        }
        self.changed();
    }

    /// Leave the slot at `path` empty where the machine would put a default there.
    pub fn leave_empty(&mut self, path: &MachineSlotPath) {
        self.cfg.devices.push(ConfiguredDevice::new(&path.to_string(), DeviceModel::Empty));
        self.changed();
    }

    pub fn set_machine(&mut self, profile: MachineProfile) {
        self.cfg.machine.profile = profile;
        self.changed();
    }

    fn changed(&mut self) {
        // As a file is read: the default disks only when it names no device of its own.
        if self.cfg.devices.iter().any(|d| !d.default) {
            self.cfg.devices.retain(|d| !d.default);
        }
        self.settle();
        self.dirty = true;
    }

    /// The file as a save writes it: current spellings, only what differs from the machine's defaults.
    pub fn text(&self) -> Result<String, String> {
        self.cfg.to_toml(Dump::Minimal)
    }

    /// Replace the whole config with `text`, as edited by hand.
    pub fn set_text(&mut self, text: &str) -> Result<(), String> {
        let cfg = MachineConfig::from_toml_str(text).map_err(|e| e.message().to_string())?;
        cfg.clone().resolved()?;
        self.cfg = cfg;
        self.changed();
        Ok(())
    }

    /// Whether saving to the file it was opened from would replace one.
    pub fn replaces(&self) -> bool {
        self.exists && !self.backed_up
    }

    /// Save to `to` (the file's own path when `None`, which a file not yet `named` does not have). Replacing the file it was opened from keeps that one as `.bak`
    /// the first time. Says what it did.
    pub fn save(&mut self, to: Option<PathBuf>) -> Result<String, String> {
        let text = self.text()?;
        if to.is_none() && !self.named {
            return Err("the file has no name yet: save it as one".into());
        }
        let path = to.unwrap_or_else(|| self.path.clone());
        let mut said = format!("saved {}", path.display());
        if path == self.path && self.replaces() {
            let bak = PathBuf::from(format!("{}.bak", path.display()));
            std::fs::copy(&path, &bak).map_err(|e| format!("{}: {e}", bak.display()))?;
            self.backed_up = true;
            said += &format!(" (the original is {})", bak.display());
        } else if path != self.path && path.exists() {
            return Err(format!("{} exists", path.display()));
        }
        std::fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))?;
        if path != self.path || !self.named {
            self.path = path;
            self.backed_up = true;
        }
        self.named = true;
        self.exists = true;
        self.dirty = false;
        Ok(said)
    }

    /// What a run would say of the config, from the current directory: warnings, then problems.
    pub fn check(&self) -> (Vec<String>, Vec<String>) {
        let mut cfg = self.cfg.clone();
        let mut problems = Vec::new();
        if let Err(e) = cfg.resolve_slots() {
            problems.push(e);
            return (Vec::new(), problems);
        }
        problems.extend(crate::validate_config::problems(&cfg));
        (crate::validate_config::warnings(&cfg), problems)
    }
}

fn field(key: &str, value: String, choices: Vec<String>) -> Field {
    Field { key: key.to_string(), value, choices, hint: String::new() }
}

fn hinted(key: &str, value: String, choices: Vec<String>, hint: &str) -> Field {
    Field { hint: hint.to_string(), ..field(key, value, choices) }
}

/// A value as a form shows it: a string bare, anything else as TOML.
fn shown(v: &toml::Value) -> String {
    match v {
        toml::Value::String(s) => s.clone(),
        v => v.to_string(),
    }
}

/// A value as typed: TOML when it reads as TOML, else a string, so a path needs no quotes.
fn value(v: &str) -> toml::Value {
    toml::from_str::<toml::Table>(&format!("v = {v}")).ok().and_then(|mut t| t.remove("v")).unwrap_or_else(|| v.into())
}

/// A list as typed: a TOML array, or bare paths separated by commas (empty: none).
fn list(v: &str) -> toml::Value {
    match value(v) {
        a @ toml::Value::Array(_) => a,
        _ => toml::Value::Array(v.split(',').map(str::trim).filter(|p| !p.is_empty()).map(Into::into).collect()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discs_take_a_list_and_browsing_adds_to_it() {
        let mut f = field("discs", String::new(), Vec::new());
        f.pick("a/IRIX 4.0.5H.iso");
        f.pick("a/IDO_4.1.1.iso");
        assert_eq!(list(&f.value), toml::Value::Array(vec!["a/IRIX 4.0.5H.iso".into(), "a/IDO_4.1.1.iso".into()]));
        assert_eq!(list("x.iso, y.iso"), toml::Value::Array(vec!["x.iso".into(), "y.iso".into()]));
        let mut p = field("path", "old".into(), Vec::new());
        p.pick("new.iso");
        assert_eq!(p.value, "new.iso");
    }

    fn indy(devices: &str) -> Doc {
        let cfg = MachineConfig::from_toml_str(&format!("[machine]\nprofile = \"indy_ip24\"\n{devices}")).unwrap();
        Doc::settled(Path::new("t.toml"), cfg, false)
    }

    fn row<'a>(rows: &'a [SlotRow], path: &str) -> &'a SlotRow {
        rows.iter().find(|r| r.path.to_string() == path).unwrap_or_else(|| panic!("no slot {path}"))
    }

    /// The tree has the machine's slots, built-in parts, entries and defaults, each under its parent.
    #[test]
    fn rows_show_what_each_slot_holds() {
        let doc = indy("[[devices]]\ntype = \"hdd\"\nat = \"scsi0/t2\"\npath = \"irix.img\"\n");
        let (rows, unplaced) = doc.rows();
        assert!(unplaced.is_empty());
        assert_eq!(row(&rows, "hpc3/c0").content, Content::Builtin("wd33c93a".into()));
        assert_eq!(row(&rows, "hpc3/c0/t2").content, Content::Device { index: Some(0), summary: "hdd irix.img".into(), default: false });
        assert_eq!(row(&rows, "hpc3/c0/t2").depth, row(&rows, "hpc3/c0").depth + 1);
        assert!(matches!(row(&rows, "gfx").content, Content::Device { index: None, default: true, .. }), "the Newport is the machine's");
        assert_eq!(row(&rows, "hpc3/c0/t3").content, Content::Empty);
        assert!(row(&rows, "hpc3/c0/t3").open);
    }

    /// An empty SCSI target offers the SCSI types, the graphics slot the boards that fit it.
    #[test]
    fn a_slot_offers_the_types_that_fit() {
        let doc = indy("");
        let t3: MachineSlotPath = "hpc3/c0/t3".parse().unwrap();
        assert_eq!(doc.types_for(&t3), ["hdd", "cdrom", "daynaport"]);
        let gfx: MachineSlotPath = "gfx".parse().unwrap();
        assert!(doc.types_for(&gfx).contains(&"newport"));
        assert!(doc.types_for(&gfx).contains(&"express"));
        assert!(!doc.types_for(&gfx).contains(&"vpro"));
    }

    /// A form adds an entry, edits it, and a removal takes it out; a bad value is refused with its reason.
    #[test]
    fn forms_add_edit_and_remove_entries() {
        let mut doc = indy("");
        let t3: MachineSlotPath = "hpc3/c0/t3".parse().unwrap();
        let mut form = doc.new_form("hdd", &t3);
        form.fields.iter_mut().find(|f| f.key == "path").unwrap().value = "disk.raw".into();
        doc.apply(&form).unwrap();
        assert!(doc.dirty);
        let (rows, _) = doc.rows();
        assert_eq!(row(&rows, "hpc3/c0/t3").content, Content::Device { index: Some(0), summary: "hdd disk.raw".into(), default: false });
        // A file with a disk of its own gets no default disks, as when it is read back.
        assert_eq!(row(&rows, "hpc3/c0/t1").content, Content::Empty);
        assert_eq!(MachineConfig::from_toml_str(&doc.text().unwrap()).unwrap().devices.len(), 1);
        let mut form = doc.edit_form(Some(0), &t3).unwrap();
        assert_eq!(form.fields.iter().find(|f| f.key == "path").unwrap().value, "disk.raw");
        form.fields.iter_mut().find(|f| f.key == "overlay").unwrap().value = "true".into();
        doc.apply(&form).unwrap();
        assert!(doc.text().unwrap().contains("overlay = true"), "{}", doc.text().unwrap());
        form.fields.iter_mut().find(|f| f.key == "size_mb").unwrap().value = "\"big\"".into();
        assert!(doc.apply(&form).is_err());
        // An entry that cannot be placed is refused, and the config is as it was.
        let mut bad = doc.new_form("cdrom", &"hpc3/c0/t3".parse().unwrap());
        bad.fields.iter_mut().find(|f| f.key == "name").unwrap().value = "Not.A.Name".into();
        let before = doc.cfg.devices.len();
        assert!(doc.apply(&bad).unwrap_err().contains("name"));
        assert_eq!(doc.cfg.devices.len(), before);
        doc.remove(0);
        assert_eq!(row(&doc.rows().0, "hpc3/c0/t3").content, Content::Empty);
        assert!(matches!(row(&doc.rows().0, "hpc3/c0/t1").content, Content::Device { default: true, .. }), "no entries: the defaults again");
    }

    /// Editing the machine's default board makes it an entry; changing the machine leaves a device that no longer fits unplaced.
    #[test]
    fn defaults_become_entries_and_a_new_machine_flags_misfits() {
        let mut doc = indy("");
        let gfx: MachineSlotPath = "gfx".parse().unwrap();
        let form = doc.edit_form(None, &gfx).unwrap();
        assert_eq!(form.ty, "newport");
        doc.apply(&form).unwrap();
        assert_eq!(doc.cfg.devices.iter().filter(|d| !d.default).count(), 1);
        let mut doc = indy("[[devices]]\ntype = \"hdd\"\nat = \"scsi0/t2\"\npath = \"irix.img\"\n");
        doc.set_machine(MachineProfile::O2Ip32);
        let (_, unplaced) = doc.rows();
        assert_eq!(unplaced.len(), 0, "scsi0/t2 exists on the O2 too");
        let mut doc = indy("[[devices]]\ntype = \"express\"\nmodel = \"xz\"\n");
        doc.set_machine(MachineProfile::O2Ip32);
        assert_eq!(doc.rows().1.len(), 1, "the O2 takes no GR2");
    }

    /// A file in the older spellings reads into the current ones, and saving writes those, keeping the original as .bak.
    #[test]
    fn old_files_are_converted_and_kept() {
        let dir = std::env::temp_dir().join(format!("iris-tui-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("old.toml");
        std::fs::write(&path, "[machine]\nprofile = \"indy_ip24\"\n\n[scsi.2]\npath = \"irix.img\"\n").unwrap();
        let mut doc = Doc::open(&path, None).unwrap();
        assert!(!doc.notes.is_empty(), "the older key is reported");
        assert!(doc.replaces());
        let said = doc.save(None).unwrap();
        assert!(said.contains(".bak"), "{said}");
        let text = std::fs::read_to_string(&path).unwrap();
        assert!(text.contains("type = \"hdd\"") && !text.contains("[scsi"), "{text}");
        assert!(std::fs::read_to_string(dir.join("old.toml.bak")).unwrap().contains("[scsi.2]"));
        assert!(!doc.replaces(), "the .bak is made once");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A device form starts with its type, which lists what fits the slot; a new type keeps the name, the slot
    /// and the keys both types take, and drops a model the new type does not have.
    #[test]
    fn a_form_changes_its_device_type() {
        let doc = Doc::settled(Path::new("t.toml"), MachineConfig::from_toml_str("[machine]\nprofile = \"indigo2_ip22\"\n").unwrap(), false);
        let gfx: MachineSlotPath = "gfx".parse().unwrap();
        let form = doc.edit_form(None, &gfx).unwrap();
        assert_eq!((form.fields[0].key.as_str(), form.value("type")), ("type", "newport"));
        assert!(form.fields[0].choices.iter().any(|c| c == "express"), "{:?}", form.fields[0].choices);
        let mut xz = doc.retype(&form, "express").unwrap();
        assert_eq!((xz.ty, xz.value("at")), ("express", form.value("at")));
        assert!(xz.fields.iter().find(|f| f.key == "model").unwrap().choices.iter().any(|c| c == "xz"));
        xz.fields.iter_mut().find(|f| f.key == "model").unwrap().value = "xz".into();
        let impact = doc.retype(&xz, "impact").unwrap();
        assert_eq!(impact.value("model"), "", "xz is not an IMPACT");
        let mut doc = doc;
        doc.apply(&xz).unwrap();
        assert!(doc.text().unwrap().contains("type = \"express\""), "{}", doc.text().unwrap());
        assert!(doc.retype(&form, "nope").is_err());
    }

    /// The settings form offers the keys this machine reads, shows what the file sets, writes what is typed and
    /// takes out what is emptied.
    #[test]
    fn the_settings_form_writes_the_other_keys() {
        let cfg = MachineConfig::from_toml_str("[machine]\nprofile = \"indigo2_ip22\"\n").unwrap();
        let mut doc = Doc::settled(Path::new("t.toml"), cfg, false);
        let set = |form: &mut Form, k: &str, v: &str| form.fields.iter_mut().find(|f| f.key == k).unwrap().value = v.into();
        let mut form = doc.settings_form().unwrap();
        assert!(form.fields.iter().all(|f| f.value.is_empty()), "a default file sets none of them");
        assert_eq!(form.fields.iter().find(|f| f.key == "nvram").unwrap().hint, "nvram.bin", "the default is shown in its place");
        assert!(!form.fields.iter().any(|f| f.key == "machine.mouse"), "an O2's key");
        assert!(form.fields.iter().find(|f| f.key == "nveeprom").unwrap().is_file());
        assert!(form.fields.iter().find(|f| f.key == "nfs.shared_dir").unwrap().is_dir());
        set(&mut form, "nvram", "ip22_405/nvram.bin");
        set(&mut form, "nveeprom", "ip22_405/nveeprom.bin");
        set(&mut form, "rtc_offset.years", "-30");
        set(&mut form, "machine.gio_timeout_aborts", "false");
        set(&mut form, "port_forward", "[{ proto = \"tcp\", host_port = 2323, guest_port = 23 }]");
        set(&mut form, "debug.startup", "[\"help\"]");
        doc.apply_settings(&form).unwrap();
        let c = &doc.cfg;
        assert_eq!((c.nvram.as_str(), c.nveeprom.as_str(), c.rtc_offset.years), ("ip22_405/nvram.bin", "ip22_405/nveeprom.bin", -30));
        assert_eq!((c.machine.gio_timeout_aborts, c.port_forward.len(), c.debug.startup.len()), (Some(false), 1, 1));
        // Read back, the form shows what was written; emptied, a key goes back to its default.
        let mut form = doc.settings_form().unwrap();
        assert_eq!((form.value("nvram"), form.value("rtc_offset.years")), ("ip22_405/nvram.bin", "-30"));
        set(&mut form, "rtc_offset.years", "");
        doc.apply_settings(&form).unwrap();
        assert_eq!(doc.cfg.rtc_offset.years, 0);
        assert!(!doc.text().unwrap().contains("rtc_offset"));
        set(&mut form, "keyboard", "dvorak");
        assert!(doc.apply_settings(&form).is_err(), "a value the file refuses");
        assert_eq!(doc.cfg.nvram, "ip22_405/nvram.bin", "refused, as it was");
    }

    /// The machine form sets the processor, the processors per board, the node boards, the cache model, the
    /// Count clock and the reported ids, and refuses what the machine does not take.
    #[test]
    fn the_machine_form_writes_machine_keys() {
        let mut doc = indy("");
        let form = doc.machine_form();
        let keys: Vec<&str> = form.fields.iter().map(|f| f.key.as_str()).collect();
        assert_eq!(keys, ["profile", "cpu", "cache", "cpu_mhz", "clock_multiplier", "prid", "fpu_prid"], "an Indy has one processor and one board");
        let mut form = form;
        form.fields.iter_mut().find(|f| f.key == "profile").unwrap().value = "origin2000_ip27".into();
        let mut form = doc.machine_form_for(&form).unwrap();
        let set = |form: &mut Form, k: &str, v: &str| form.fields.iter_mut().find(|f| f.key == k).unwrap().value = v.into();
        assert!(form.fields.iter().any(|f| f.key == "nodes"));
        set(&mut form, "cpus", "2");
        set(&mut form, "nodes", "2");
        set(&mut form, "cache", "full");
        set(&mut form, "cpu_mhz", "180");
        set(&mut form, "prid", "0x0926");
        set(&mut form, "fpu_prid", "0x0900");
        doc.apply_machine(&form).unwrap();
        let c = &doc.cfg;
        assert_eq!((c.machine.profile, c.machine.cpus(), c.node_boards(), c.total_cpus()), (MachineProfile::Origin2000Ip27, 2, 2, 4));
        assert_eq!((c.machine.cache, c.clock.fixed_mhz, c.machine.prid, c.machine.fpu_prid), (CacheModel::Full, Some(90.0), Some(0x926), Some(0x900)));
        assert_eq!(c.prid(), 0x926);
        assert!(!doc.machine_form().fields.iter().any(|f| f.key == "clock_multiplier"), "an R10000 takes it from the board");
        // Read back, the form shows what was written.
        let again = doc.machine_form();
        assert_eq!((again.value("nodes"), again.value("prid"), again.value("cpu_mhz")), ("2", "0x0926", "180"));
        set(&mut form, "cpus", "3");
        assert!(doc.apply_machine(&form).is_err());
        assert_eq!(doc.cfg.machine.cpus(), 2, "refused, as it was");
        // Back to an Indy: the keys it has no line for go.
        set(&mut form, "profile", "indy_ip24");
        let form = doc.machine_form_for(&form).unwrap();
        doc.apply_machine(&form).unwrap();
        assert_eq!((doc.cfg.machine.profile, doc.cfg.node_boards(), doc.cfg.machine.cpus()), (MachineProfile::IndyIp24, 1, 1));
        let mut form = doc.machine_form();
        set(&mut form, "clock_multiplier", "5");
        assert!(doc.apply_machine(&form).unwrap_err().contains("2, 3, 4, 6 or 8"), "an R4400 has no 5");
        set(&mut form, "clock_multiplier", "3");
        doc.apply_machine(&form).unwrap();
        assert_eq!(doc.cfg.clock_ec(), Ok(Some(1)));
    }

    /// A machine started without a name asks for one: a plain save refuses, a save under a name names it.
    #[test]
    fn an_unnamed_machine_is_saved_under_a_name() {
        let dir = std::env::temp_dir().join(format!("iris-tui-unnamed-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut doc = Doc::create(&dir.join("iris.toml"), MachineProfile::Indigo2Ip22, None, false).unwrap();
        assert!(!doc.named && doc.save(None).is_err());
        let to = dir.join("mine.toml");
        doc.save(Some(to.clone())).unwrap();
        assert!(doc.named && !doc.dirty && doc.path == to);
        assert!(std::fs::read_to_string(&to).unwrap().contains("indigo2_ip22"));
        doc.save(None).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Hand-edited text replaces the config; text that does not read is refused and the config stays.
    #[test]
    fn text_edits_replace_the_config() {
        let mut doc = indy("");
        let text = doc.text().unwrap().replace("indy_ip24", "indigo2_ip22");
        doc.set_text(&text).unwrap();
        assert_eq!(doc.cfg.machine.profile, MachineProfile::Indigo2Ip22);
        assert!(doc.set_text("[machine]\nprofile = \"nope\"\n").is_err());
        assert_eq!(doc.cfg.machine.profile, MachineProfile::Indigo2Ip22);
        // `devices = []` is a machine with no disks, and stays one.
        doc.set_text("devices = []\n[machine]\nprofile = \"indy_ip24\"\n").unwrap();
        assert!(doc.cfg.devices.is_empty());
        assert!(doc.text().unwrap().contains("devices = []"), "{}", doc.text().unwrap());
    }
}

