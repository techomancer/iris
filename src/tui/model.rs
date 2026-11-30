//! The configuration builder's model: the open file, its machine's slots and what is in each, and the edits a user
//! makes. No terminal here; `super` draws it.

use std::path::{Path, PathBuf};

use crate::config::{Cli, Dump, GraphicsBoard, MachineConfig, MachineProfile};
use crate::devices::{ConfiguredDevice, DeviceModel, DEVICE_TYPES};
use crate::slot_path::MachineSlotPath;
use crate::topology::{DeviceFamily, DevicePlacement, MachineSlotKind};

/// The file being edited.
pub struct Doc {
    pub path: PathBuf,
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

/// A device entry being written: its type, and a line per key.
#[derive(Clone, Debug)]
pub struct Form {
    pub ty: &'static str,
    /// The entry it replaces, `None` for a new one.
    pub index: Option<usize>,
    pub fields: Vec<Field>,
}

#[derive(Clone, Debug)]
pub struct Field {
    pub key: String,
    /// As typed: TOML when it reads as TOML, else a string (as `--device` reads a value).
    pub value: String,
    /// The values the key takes, when there are few.
    pub choices: Vec<String>,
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

    /// A new file for `profile` at `path`, which is not written until it is saved.
    pub fn create(path: &Path, profile: MachineProfile, cli: Option<&Cli>) -> Result<Doc, String> {
        let cfg = MachineConfig::from_toml_str(&format!("[machine]\nprofile = \"{}\"\n", profile.name())).map_err(|e| e.message().to_string())?;
        let cfg = match cli {
            Some(cli) => cli.apply(cfg),
            None => cfg,
        };
        let mut doc = Doc::settled(path, cfg, path.exists());
        doc.dirty = true;
        Ok(doc)
    }

    fn settled(path: &Path, cfg: MachineConfig, exists: bool) -> Doc {
        let mut doc = Doc { path: path.to_path_buf(), cfg, dirty: false, notes: Vec::new(), exists, backed_up: false };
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
        let mut form = Form { ty, index: None, fields: Vec::new() };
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
        let mut form = Form { ty, index, fields: Vec::new() };
        for key in ["name", "at"].into_iter().chain(dev.device.spec().keys().iter().copied()) {
            let value = table.get(key).map(shown).unwrap_or_default();
            form.fields.push(field(key, value, self.choices(ty, key, Some(path))));
        }
        Some(form)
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
        for f in &form.fields {
            let v = f.value.trim();
            if !v.is_empty() {
                t.insert(f.key.clone(), value(v));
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

    /// Save to `to` (the file's own path when `None`). Replacing the file it was opened from keeps that one as `.bak`
    /// the first time. Says what it did.
    pub fn save(&mut self, to: Option<PathBuf>) -> Result<String, String> {
        let text = self.text()?;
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
        if path != self.path {
            self.path = path;
            self.backed_up = true;
        }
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
    Field { key: key.to_string(), value, choices }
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

#[cfg(test)]
mod tests {
    use super::*;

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
