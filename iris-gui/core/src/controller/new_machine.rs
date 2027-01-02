//! The new-machine dialog: what a new machine starts with and the rules that
//! keep the choices consistent (a profile change resets the CPU, graphics,
//! RAM and the name that followed the old model).

use iris::config::{GraphicsBoard, MachineConfig, MachineProfile, ScsiDeviceConfig, MAX_BANKS};
use iris::devices::BoardConfig;
use iris::cpu::parts::Part;
use iris::dev::ng1::vc2_timings::NewportResolution;

use super::settings::{Field, Value};
use super::{Answer, Effect, Enabled, PickSpec, Severity};
use crate::model::hardware::{default_name, distribute_ram, with_card};
use crate::model::{machines, ram};

/// The choices in the dialog. Plain data: a shell edits it, then asks
/// [`NewMachineSpec::build`] for the config.
#[derive(Debug, Clone, PartialEq)]
pub struct NewMachineSpec {
    pub name: String,
    pub profile: MachineProfile,
    pub cpu: &'static Part,
    /// Processors on each node board, and the node boards.
    pub cpus: u8,
    pub nodes: u8,
    /// The board; none for no board.
    pub graphics: Option<BoardConfig>,
    pub resolution: NewportResolution,
    pub use_embedded_prom: bool,
    pub prom_path: String,
    pub nvram_path: String,
    pub nveeprom_path: String,
    pub ram_total_mb: u32,
    /// Set each bank instead of a total.
    pub ram_advanced: bool,
    pub ram_banks: [u32; MAX_BANKS],
    /// The first disk's image; empty for none.
    pub disk_path: String,
    pub cdrom_path: String,
    pub attach_cdrom: bool,
}

impl Default for NewMachineSpec {
    fn default() -> Self {
        let profile = MachineProfile::default();
        let mut s = Self {
            name: String::new(),
            profile,
            cpu: profile.cpus()[0],
            cpus: 1,
            nodes: 1,
            graphics: Some(BoardConfig::default()),
            resolution: NewportResolution::default(),
            use_embedded_prom: true,
            prom_path: "prom.bin".into(),
            nvram_path: crate::model::settings::GuiSettings::default_nvram_path(),
            nveeprom_path: crate::model::settings::GuiSettings::default_nveeprom_path(),
            ram_total_mb: 256,
            ram_advanced: false,
            ram_banks: iris::config::banks_from4([128, 128, 0, 0]),
            disk_path: crate::model::settings::GuiSettings::default_disk_path(1),
            cdrom_path: String::new(),
            attach_cdrom: false,
        };
        s.name = default_name(profile).into();
        s
    }
}

impl NewMachineSpec {
    /// Change the profile and refit what depends on it. A name the user has
    /// not changed follows the model.
    pub fn set_profile(&mut self, p: MachineProfile) {
        if p == self.profile {
            return;
        }
        let name = self.name.trim();
        if name.is_empty() || name == default_name(self.profile) {
            self.name = default_name(p).into();
        }
        self.profile = p;
        self.cpu = p.cpus()[0];
        let mut cfg = MachineConfig::default();
        cfg.machine.profile = p;
        (self.cpus, self.nodes) = (cfg.machine.cpus(), cfg.node_boards() as u8);
        self.graphics = starting_board(p).map(BoardConfig::new);
        self.use_embedded_prom = true;
        self.ram_total_mb = ram::default_total(p);
        self.ram_banks = distribute_ram(self.ram_total_mb, p);
        self.resolution = NewportResolution::Guest;
    }

    /// The name the machine will get (the model's when left empty).
    pub fn effective_name(&self) -> &str {
        let n = self.name.trim();
        if n.is_empty() {
            default_name(self.profile)
        } else {
            n
        }
    }

    /// Why the name cannot be used, if it cannot.
    pub fn name_error(&self) -> Option<String> {
        machines::validate_name(self.effective_name()).err()
    }

    /// The RAM totals this profile offers.
    pub fn ram_presets(&self) -> &'static [u32] {
        ram::ram_presets(self.profile)
    }

    /// The profile and processor alone: what decides the memory layouts.
    fn base_config(&self) -> MachineConfig {
        // A whole machine of this type (its board, disks, NVRAM), as `build`
        // makes: the memory layouts are checked with the config's validate().
        let mut cfg = MachineConfig::default();
        let from = cfg.machine.profile;
        cfg.machine.profile = self.profile;
        crate::model::hardware::switch_profile(&mut cfg, from);
        cfg.set_cpu(self.cpu);
        self.fit_processors(&mut cfg);
        cfg
    }

    fn fit_processors(&self, cfg: &mut MachineConfig) {
        if self.cpus != cfg.machine.cpus() {
            cfg.machine.cpus = Some(self.cpus);
        }
        if usize::from(self.nodes) != cfg.node_boards() {
            cfg.set_node_boards(self.nodes);
        }
    }

    /// Every RAM total this machine and processor can hold.
    fn ram_totals(&self) -> Vec<u32> {
        ram::layouts(&self.base_config()).into_iter().map(|(t, _)| t).collect()
    }

    /// The config to create.
    pub fn build(&self) -> MachineConfig {
        let p = self.profile;
        let mut cfg = MachineConfig::default();
        cfg.machine.profile = p;
        cfg.set_cpu(self.cpu);
        self.fit_processors(&mut cfg);
        cfg.banks_set = true;
        // Only what the user asked for: no default targets. First, since the
        // board below is one of the devices.
        cfg.devices.clear();
        // The app chooses where the board draws: see `RasterUnit::Auto`.
        cfg.graphics.raster = iris::config::RasterUnit::Auto;
        if !p.graphics_boards().is_empty() {
            cfg.set_graphics(self.graphics.clone().map(|b| BoardConfig {
                resolution: if b.model == GraphicsBoard::Newport { self.resolution } else { b.resolution },
                ..b
            }));
        }
        // "(embedded)" names the PROM built into iris.
        cfg.prom = if self.use_embedded_prom || self.prom_path.is_empty() {
            "(embedded)".into()
        } else {
            self.prom_path.clone()
        };
        cfg.nvram = self.nvram_path.clone();
        cfg.nveeprom = self.nveeprom_path.clone();
        // The layout the slider found for this amount (it holds with this
        // processor), else the plain distribution.
        cfg.banks = if self.ram_advanced {
            self.ram_banks
        } else {
            match ram::layout_near(&self.base_config(), self.ram_total_mb) {
                Some((total, banks)) if total == self.ram_total_mb => bank_array(&banks),
                _ => distribute_ram(self.ram_total_mb, p),
            }
        };
        if p == MachineProfile::OctaneIp30 {
            // Keep the PROM's flash records between runs.
            cfg.octane.flash = Some("flash-ip30.bin".into());
            // One video board, which both takes and gives a picture.
            if let Some(with) = with_card(&cfg, iris::dev::divo::NAME) {
                cfg = with;
            }
        }
        if starts_with_rad(p) {
            // In the first slot that takes it.
            let mut with = cfg.clone();
            with.set_device("rad", true);
            if with.validate().is_ok() {
                cfg = with;
            }
        }
        if p.is_ip35_bricks() {
            if !self.disk_path.is_empty() {
                // On the I-brick's loop, at loop ID 1.
                let disk = ScsiDeviceConfig { path: self.disk_path.clone(), ..Default::default() };
                cfg.devices.push(iris::devices::ConfiguredDevice::new("xio15/pci0/1/loop1", iris::devices::DeviceModel::Scsi(disk)));
            }
        } else {
            if !self.disk_path.is_empty() {
                cfg.set_disk(1, ScsiDeviceConfig { path: self.disk_path.clone(), ..Default::default() });
            }
            if self.attach_cdrom && !self.cdrom_path.is_empty() {
                cfg.set_disk(4, ScsiDeviceConfig { path: self.cdrom_path.clone(), cdrom: true, ..Default::default() });
            }
        }
        cfg
    }
}

/// Field ids of the new-machine form ([`NewMachineSpec::fields`]).
pub mod field {
    pub const NAME: &str = "new-machine.name";
    pub const MODEL: &str = "new-machine.model";
    pub const CPU: &str = "new-machine.cpu";
    pub const CPUS: &str = "new-machine.cpus";
    pub const NODES: &str = "new-machine.nodes";
    pub const GRAPHICS: &str = "new-machine.graphics";
    pub const RAM: &str = "new-machine.ram";
    pub const DISK: &str = "new-machine.disk";
    pub const ATTACH_CDROM: &str = "new-machine.attach-cdrom";
    pub const CDROM: &str = "new-machine.cdrom";
    pub const NOTE: &str = "new-machine.note";
    /// The Create button.
    pub const CREATE: &str = "new-machine.create";
}

/// The board a new machine starts with: the machine's own default, or, where the slot is empty
/// by default, the board that gives it a screen. An Onyx2 without a pipe is an Origin 2000, and a
/// Fuel or a Tezro without a VPro has only its serial console; the PROM of each then draws
/// nothing, which in a window looks like a machine that does not start.
fn starting_board(p: MachineProfile) -> Option<GraphicsBoard> {
    match p {
        _ if p.ip28() => Some(GraphicsBoard::SolidImpact),
        MachineProfile::Onyx2Ip27 => Some(GraphicsBoard::Ir3),
        MachineProfile::FuelIp34 | MachineProfile::TezroIp53 => Some(GraphicsBoard::V12),
        _ => p.default_board(),
    }
}

fn bank_array(banks: &[u32]) -> [u32; MAX_BANKS] {
    let mut out = [0u32; MAX_BANKS];
    for (slot, b) in out.iter_mut().zip(banks) {
        *slot = *b;
    }
    out
}

/// The machines with PCI slots and no sound of their own, which start with the RAD digital
/// audio card in one: the Fuel, the Tezro and the Onyx 3000.
fn starts_with_rad(p: MachineProfile) -> bool {
    matches!(p, MachineProfile::FuelIp34 | MachineProfile::TezroIp53 | MachineProfile::Onyx3000Ip35)
}

/// Purposes of the image pickers' answers.
pub const PICK_DISK: &str = "app.new-machine.disk";
pub const PICK_CDROM: &str = "app.new-machine.cdrom";

impl NewMachineSpec {
    /// The form as fields, the same kinds the settings use, so a shell draws
    /// it with its settings renderer. Path fields browse with
    /// [`NewMachineSpec::pick`].
    pub fn fields(&self) -> Vec<Field> {
        use super::settings::{FieldKind as K, PickKind};
        let p = self.profile;
        let one = |n: usize, why: String| Enabled::when(n > 1, || why);
        let cpus = p.cpus();
        let boards = crate::model::hardware::board_choices(p);
        let presets = self.ram_presets();
        let mut f = vec![
            Field {
                id: field::NAME,
                label: t!("dialog-new-machine-name"),
                help: None,
                kind: K::Text { value: self.name.clone(), placeholder: default_name(p).into(), error: self.name_error() },
                enabled: Enabled::Yes,
            },
            Field {
                id: field::MODEL,
                label: t!("dialog-new-machine-model"),
                help: None,
                kind: super::profile::profile_choice(p),
                enabled: Enabled::Yes,
            },
            Field {
                id: field::CPU,
                label: t!("dialog-new-machine-cpu"),
                help: None,
                kind: K::Choice {
                    options: cpus.iter().map(|c| super::profile::cpu_label(c)).collect(),
                    selected: cpus.iter().position(|c| std::ptr::eq(*c, self.cpu)).unwrap_or(0),
                },
                enabled: one(cpus.len(), t!("settings-one-cpu")),
            },
        ];
        f.extend(super::settings::processor_fields(p, self.cpus, self.nodes, (field::CPUS, field::NODES), Enabled::Yes));
        // The O2's display is built in: no board to choose.
        if p != MachineProfile::O2Ip32 {
            f.push(Field {
                id: field::GRAPHICS,
                label: t!("config-graphics-board"),
                help: None,
                kind: K::Choice {
                    options: boards.iter().map(crate::model::hardware::board_label).collect(),
                    selected: crate::model::hardware::board_position(&boards, &self.graphics),
                },
                enabled: one(boards.len(), t!("settings-one-board")),
            });
        }
        f.extend([
            Field {
                id: field::RAM,
                label: t!("settings-memory"),
                help: None,
                // The Machine settings page's slider and box: every amount
                // this machine and processor can hold.
                kind: match self.ram_totals() {
                    totals if !totals.is_empty() => K::Memory {
                        mb: self.ram_total_mb,
                        stops: super::settings::memory_stops(&totals, self.ram_total_mb),
                        totals,
                    },
                    _ => K::Choice {
                        options: presets.iter().map(|mb| t!("dialog-new-machine-mb", size = *mb)).collect(),
                        selected: presets.iter().position(|mb| *mb == self.ram_total_mb).unwrap_or(0),
                    },
                },
                enabled: Enabled::Yes,
            },
            Field {
                id: field::DISK,
                label: t!("dialog-new-machine-hdd"),
                help: Some(t!("dialog-new-machine-hdd-help", size = crate::model::disk_image::DEFAULT_MB / 1024)),
                kind: K::Path { value: self.disk_path.clone(), pick: PickKind::File { filters: Vec::new() } },
                enabled: Enabled::Yes,
            },
        ]);
        if !p.is_ip35_bricks() {
            f.push(Field {
                id: field::ATTACH_CDROM,
                label: t!("dialog-new-machine-cdrom-attach"),
                help: None,
                kind: K::Toggle(self.attach_cdrom),
                enabled: Enabled::Yes,
            });
            if self.attach_cdrom {
                f.push(Field {
                    id: field::CDROM,
                    label: t!("dialog-new-machine-cdrom"),
                    help: None,
                    kind: K::Path { value: self.cdrom_path.clone(), pick: PickKind::File { filters: Vec::new() } },
                    enabled: Enabled::Yes,
                });
            }
        }
        f
    }

    /// Apply a form control's new value. `false` when it changed nothing.
    pub fn apply(&mut self, id: &str, value: Value) -> bool {
        let before = self.clone();
        match (id, value) {
            (field::NAME, Value::Text(t)) => self.name = t,
            (field::MODEL, Value::Index(i)) => {
                if let Some(p) = super::profile::menu_order().get(i) {
                    self.set_profile(*p);
                }
            }
            (field::CPU, Value::Index(i)) => {
                if let Some(c) = self.profile.cpus().get(i) {
                    self.cpu = c;
                    // Keep an amount this processor can hold.
                    if let Some((total, banks)) = ram::layout_near(&self.base_config(), self.ram_total_mb) {
                        self.ram_total_mb = total;
                        self.ram_banks = bank_array(&banks);
                    }
                }
            }
            (field::CPUS, Value::Index(i)) => {
                if let Some(n) = self.profile.cpu_counts().get(i) {
                    self.cpus = *n;
                }
            }
            (field::NODES, Value::Index(i)) if self.profile.node_boards_vary() && i < usize::from(super::settings::MAX_NODES) => self.nodes = i as u8 + 1,
            (field::GRAPHICS, Value::Index(i)) => {
                if let Some(b) = crate::model::hardware::board_choices(self.profile).into_iter().nth(i) {
                    self.graphics = b;
                }
            }
            // The slider or the box: the nearest amount the machine holds.
            (field::RAM, Value::Number(mb)) => {
                if let Some((total, banks)) = ram::layout_near(&self.base_config(), mb.round().max(0.0) as u32) {
                    self.ram_total_mb = total;
                    self.ram_banks = bank_array(&banks);
                }
            }
            (field::RAM, Value::Index(i)) => {
                if let Some(mb) = self.ram_presets().get(i) {
                    self.ram_total_mb = *mb;
                    self.ram_banks = distribute_ram(*mb, self.profile);
                }
            }
            (field::DISK, Value::Text(t)) => self.disk_path = t.trim().to_string(),
            (field::ATTACH_CDROM, Value::Bool(b)) => self.attach_cdrom = b,
            (field::CDROM, Value::Text(t)) => self.cdrom_path = t.trim().to_string(),
            _ => {}
        }
        *self != before
    }

    /// The picker a path field's Browse button opens; its answer comes back
    /// as `Answer::Picked` and goes to [`NewMachineSpec::picked`].
    pub fn pick(&self, id: &str) -> Option<Effect> {
        let (purpose, title, filters) = match id {
            field::DISK => (PICK_DISK, t!("dialog-new-machine-hdd-picker"), vec![(t!("dialog-new-machine-hdd-filter"), vec!["img".into(), "raw".into(), "chd".into(), "hda".into()])]),
            field::CDROM => (PICK_CDROM, t!("dialog-new-machine-cdrom-picker"), vec![(t!("dialog-new-machine-iso-filter"), vec!["iso".into(), "img".into(), "bin".into(), "toast".into(), "cdr".into(), "chd".into()])]),
            _ => return None,
        };
        Some(Effect::PickFile(PickSpec {
            purpose,
            title,
            filters,
            save: false,
            file_name: String::new(),
            start_dir: None,
            multiple: false,
        }))
    }

    /// A picker's answer: set the field it was for.
    pub fn picked(&mut self, answer: &Answer) -> bool {
        let Answer::Picked { purpose, paths } = answer else { return false };
        let id = match *purpose {
            PICK_DISK => field::DISK,
            PICK_CDROM => field::CDROM,
            _ => return false,
        };
        let Some(path) = paths.first() else { return false };
        self.apply(id, Value::Text(path.to_string_lossy().into_owned()))
    }

    /// Why Create is not available now, if it is not.
    pub fn can_create(&self) -> Enabled {
        match self.name_error() {
            Some(e) => Enabled::No(e),
            None => Enabled::Yes,
        }
    }

    /// The wizard's steps, in order: a title and the fields on it (the
    /// machine type; name and hardware; disks; a summary before Create).
    pub fn steps(&self) -> Vec<(String, Vec<Field>)> {
        let all = self.fields();
        let take = |ids: &[&str]| -> Vec<Field> { all.iter().filter(|f| ids.contains(&f.id)).cloned().collect() };
        let summary = self
            .summary()
            .into_iter()
            .map(|(label, value)| Field {
                id: field::NOTE,
                label,
                help: None,
                kind: super::settings::FieldKind::Note(Severity::Info, value),
                enabled: Enabled::Yes,
            })
            .collect();
        vec![
            (t!("wizard-step-type"), take(&[field::MODEL])),
            (t!("wizard-step-hardware"), take(&[field::NAME, field::CPU, field::CPUS, field::NODES, field::GRAPHICS, field::RAM])),
            (t!("wizard-step-disks"), take(&[field::DISK, field::ATTACH_CDROM, field::CDROM])),
            (t!("wizard-step-summary"), summary),
        ]
    }

    /// Whether the wizard can go on from `step`, and if not why: the name
    /// is chosen on the hardware step.
    pub fn can_continue(&self, step: usize) -> Enabled {
        if step == 1 {
            return self.can_create();
        }
        Enabled::Yes
    }

    /// The hard disk line of the summary: a path in the new machine's folder
    /// is a blank disk made with it.
    fn disk_summary(&self) -> String {
        if self.disk_path.is_empty() {
            t!("wizard-none")
        } else if machines::makes_blank(&self.disk_path) {
            t!("wizard-new-blank-disk", path = self.disk_path.as_str(), size = crate::model::disk_image::DEFAULT_MB / 1024)
        } else {
            crate::model::summary::shown_path(&self.disk_path, None)
        }
    }

    /// What will be made, as label and value lines.
    pub fn summary(&self) -> Vec<(String, String)> {
        let mut v = vec![
            (t!("dialog-new-machine-name"), self.effective_name().to_string()),
            (t!("dialog-new-machine-model"), self.profile.label().to_string()),
            (t!("dialog-new-machine-cpu"), super::profile::cpus_label(self.cpu, usize::from(self.cpus) * usize::from(self.nodes))),
            (t!("settings-memory"), t!("dialog-new-machine-mb", size = self.ram_total_mb)),
            (t!("dialog-new-machine-hdd"), self.disk_summary()),
        ];
        if self.attach_cdrom {
            v.push((t!("dialog-new-machine-cdrom"), if self.cdrom_path.is_empty() { t!("wizard-no-disc") } else { crate::model::summary::shown_path(&self.cdrom_path, None) }));
        }
        v
    }

    /// The action that creates the machine.
    pub fn create(&self) -> super::app::AppAction {
        super::app::AppAction::CreateMachine { name: self.effective_name().to_string(), config: Box::new(self.build()) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_wizard_covers_every_field_once() {
        let mut s = NewMachineSpec::default();
        s.attach_cdrom = true;
        let mut seen: Vec<&str> = s.steps().iter().flat_map(|(_, f)| f.iter().map(|x| x.id)).filter(|id| *id != field::NOTE).collect();
        seen.sort_unstable();
        let mut all: Vec<&str> = s.fields().iter().map(|x| x.id).filter(|id| *id != field::NOTE).collect();
        all.sort_unstable();
        assert_eq!(seen, all);
        assert_eq!(s.steps().len(), 4);
        assert!(!s.summary().is_empty());
    }

    #[test]
    fn the_new_machine_has_the_board_that_was_chosen() {
        use crate::model::hardware::{board_choices, board_label};
        for p in MachineProfile::ALL {
            for (i, want) in board_choices(p).iter().enumerate() {
                let mut s = NewMachineSpec::default();
                s.set_profile(p);
                s.apply(field::GRAPHICS, Value::Index(i));
                let cfg = s.build();
                assert_eq!(board_label(&cfg.graphics_entry()), board_label(want), "{p:?}");
                // What the switch in the settings and the start go by.
                let gpu = want.as_ref().is_some_and(|b| b.model.is_impact() || b.model.is_vpro());
                assert_eq!(cfg.auto_raster_prefers_gpu(), gpu, "{p:?} {}", board_label(want));
            }
        }
    }

    #[test]
    fn memory_is_the_slider_and_snaps_to_what_the_machine_holds() {
        use super::super::settings::FieldKind;
        let mut s = NewMachineSpec::default();
        s.set_profile(MachineProfile::O2Ip32);
        let ram = s.fields().into_iter().find(|f| f.id == field::RAM).unwrap();
        let FieldKind::Memory { totals, stops, .. } = ram.kind else { panic!("{:?}", ram.kind) };
        assert_eq!(totals.last(), Some(&1024), "an O2 holds up to 1 GB");
        assert!(stops.contains(&512) && stops.contains(&1024));
        // A typed amount snaps to the nearest the O2 holds; the config validates.
        assert!(s.apply(field::RAM, Value::Number(1000.0)));
        assert_eq!(s.ram_total_mb, 1024);
        let cfg = s.build();
        assert_eq!(cfg.banks.iter().sum::<u32>(), 1024);
        cfg.validate().unwrap();
    }

    /// A new Octane has the DIVO whatever its graphics, and no second video
    /// board; the board keeps its firmware. Other machines start without one.
    #[test]
    fn a_new_octane_has_the_divo_as_its_one_video_board() {
        use iris::devices::DeviceModel;
        for p in MachineProfile::ALL {
            for i in 0..crate::model::hardware::board_choices(p).len().max(1) {
                let mut s = NewMachineSpec::default();
                s.set_profile(p);
                s.apply(field::GRAPHICS, Value::Index(i));
                let cfg = s.build();
                let boards = [iris::dev::divo::NAME, iris::dev::evo::NAME].map(|ty| cfg.has_device(ty));
                assert_eq!(boards, [p == MachineProfile::OctaneIp30, false], "{p:?} graphics {i}");
                for d in &cfg.devices {
                    assert!(!matches!(&d.device, DeviceModel::Divo(d) if d.flash.is_none()), "{p:?} graphics {i}");
                }
                cfg.validate().unwrap_or_else(|e| panic!("{p:?} graphics {i}: {e}"));
            }
        }
    }

    #[test]
    fn the_form_edits_the_spec() {
        let mut s = NewMachineSpec::default();
        let fields = s.fields();
        assert!(fields.iter().any(|f| f.id == field::NAME));
        let o2 = super::super::profile::menu_order().iter().position(|m| *m == MachineProfile::O2Ip32).unwrap();
        assert!(s.apply(field::MODEL, Value::Index(o2)));
        assert_eq!(s.profile, MachineProfile::O2Ip32);
        assert!(!s.fields().iter().any(|f| f.id == field::GRAPHICS), "the O2's display is built in");
        assert!(!s.apply(field::MODEL, Value::Index(o2)), "no change");
        assert!(s.apply(field::ATTACH_CDROM, Value::Bool(true)));
        assert!(s.fields().iter().any(|f| f.id == field::CDROM));
        let picked = Answer::Picked { purpose: PICK_CDROM, paths: vec!["/x/irix.iso".into()] };
        assert!(s.picked(&picked));
        assert_eq!(s.cdrom_path, "/x/irix.iso");
        assert!(matches!(s.pick(field::DISK), Some(Effect::PickFile(_))));
        s.apply(field::NAME, Value::Text("../bad".into()));
        assert!(matches!(s.can_create(), Enabled::No(_)));
        s.apply(field::NAME, Value::Text("lab".into()));
        assert_eq!(s.can_create(), Enabled::Yes);
        s.build().validate().unwrap();
    }

    #[test]
    fn every_profile_builds_a_valid_machine() {
        for p in MachineProfile::ALL {
            let mut s = NewMachineSpec::default();
            s.set_profile(p);
            assert_eq!(s.effective_name(), default_name(p));
            s.build().validate().unwrap_or_else(|e| panic!("{p:?}: {e}"));
        }
    }

    /// Every count the form offers makes a machine that validates and has them.
    /// A new Fuel, Tezro or Onyx 3000 has the RAD card, whatever its graphics; the machines with
    /// sound of their own, and the servers, start without it.
    #[test]
    fn a_new_fuel_tezro_or_onyx_3000_has_the_rad_card() {
        use MachineProfile as P;
        for p in MachineProfile::ALL {
            for i in 0..crate::model::hardware::board_choices(p).len().max(1) {
                let mut s = NewMachineSpec::default();
                s.set_profile(p);
                s.apply(field::GRAPHICS, Value::Index(i));
                let cfg = s.build();
                assert_eq!(cfg.has_device("rad"), matches!(p, P::FuelIp34 | P::TezroIp53 | P::Onyx3000Ip35), "{p:?} graphics {i}");
                cfg.validate().unwrap_or_else(|e| panic!("{p:?} graphics {i}: {e}"));
            }
        }
    }

    #[test]
    fn every_processor_and_board_count_builds() {
        for p in MachineProfile::ALL {
            let mut s = NewMachineSpec::default();
            s.set_profile(p);
            let shown = |s: &NewMachineSpec, id: &str| s.fields().iter().any(|f| f.id == id);
            assert_eq!(shown(&s, field::CPUS), p.max_cpus() > 1, "{p:?}");
            assert_eq!(shown(&s, field::NODES), p.node_boards_vary(), "{p:?}");
            for (i, cpus) in p.cpu_counts().into_iter().enumerate() {
                for nodes in 1..=if p.node_boards_vary() { 2u8 } else { 1 } {
                    s.apply(field::CPUS, Value::Index(i));
                    s.apply(field::NODES, Value::Index(usize::from(nodes) - 1));
                    let cfg = s.build();
                    assert_eq!((cfg.machine.cpus(), cfg.node_boards()), (cpus, usize::from(nodes)), "{p:?}");
                    cfg.validate().unwrap_or_else(|e| panic!("{p:?} {cpus} x {nodes}: {e}"));
                }
            }
        }
    }

    /// A new Onyx2, Fuel or Tezro has a board to show its PROM on, as the machines that have a
    /// default board do; the servers have none.
    #[test]
    fn a_new_graphics_machine_starts_with_a_board() {
        use MachineProfile as P;
        for p in MachineProfile::ALL {
            let mut s = NewMachineSpec::default();
            s.set_profile(p);
            let cfg = s.build();
            let server = matches!(p, P::Origin200Ip29 | P::Origin2000Ip27 | P::Origin3200Ip35);
            // The O2's display is built in.
            assert_eq!(cfg.graphics_entry().is_some(), !server && p != P::O2Ip32, "{p:?}");
            cfg.validate().unwrap_or_else(|e| panic!("{p:?}: {e}"));
        }
    }

    #[test]
    fn a_typed_name_survives_a_profile_change() {
        let mut s = NewMachineSpec { name: "lab".into(), ..Default::default() };
        s.set_profile(MachineProfile::O2Ip32);
        assert_eq!(s.name, "lab");
        assert!(s.name_error().is_none());
        s.name = "../x".into();
        assert!(s.name_error().is_some());
    }
}
