//! The machine slots: each machine's slots, declared as data by [`MachineProfile::slots`], which builds no hardware.
//! The config check, `--list-slots` and the GUI read that list; [`DevicePlacement`] checks a slot exists, takes the device and is free.

use std::collections::HashMap;

use crate::config::{GraphicsBoard, MachineConfig, MachineProfile};
use crate::dev::isp2200::LOOP_ID_MAX;
use crate::devices::{BoardConfig, ConfiguredDevice, DeviceModel};
use crate::slot_path::MachineSlotPath;
use crate::pci::PciBus;

/// The kind of a device, which decides the slots that take it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceFamily {
    /// A CD-ROM or DaynaPort on a SCSI bus.
    Scsi,
    /// A hard disk, which also fits a Fibre Channel loop ID.
    Disk,
    Pci,
    /// An XIO option board: the PCI shoehorn.
    Xio,
    /// The Digital Video Option, the one XIO board that is not the Octane's alone: it has its
    /// driver for the Origin, Onyx2 and IP35 machines as well.
    DigitalVideo,
    /// The Octane's PCI module, which has a port of its own.
    Cage,
    Gio,
    Gfx,
    Virtio,
    /// A device on a serial port: a host serial port, a MIDI synth or a host MIDI port.
    Serial,
    /// The host end of an Ethernet port.
    Net,
    /// The O2's audio/video option board.
    AvBoard,
    /// The picture at a video input.
    Video,
    /// The host output of a sound chip.
    Audio,
    Empty,
    Keyboard,
}

impl DeviceFamily {
    pub fn label(self) -> &'static str {
        match self {
            DeviceFamily::Scsi | DeviceFamily::Disk => "scsi devices",
            DeviceFamily::Pci => "pci cards",
            DeviceFamily::Xio => "xio boards",
            DeviceFamily::DigitalVideo => "a digital video board",
            DeviceFamily::Cage => "a pci module",
            DeviceFamily::Gio => "gio cards",
            DeviceFamily::Gfx => "a graphics board",
            DeviceFamily::Virtio => "virtio devices",
            DeviceFamily::Serial => "serial devices",
            DeviceFamily::Net => "network backends",
            DeviceFamily::AvBoard => "an a/v board",
            DeviceFamily::Video => "cameras",
            DeviceFamily::Audio => "audio backends",
            DeviceFamily::Empty => "nothing",
            DeviceFamily::Keyboard => "a keyboard",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum MachineSlotKind {
    /// A built-in part that takes nothing itself.
    Fixed(&'static str),
    /// A SCSI controller (or channel), alias `scsiN` in list order, with
    /// targets 1 to `ids` as slots below it.
    ScsiBus { part: &'static str, ids: u8 },
    /// A board's PCI bus, its devices as slots below it.
    PciBus(&'static str),
    /// A slot that takes devices of these families; none for a slot whose board nothing models.
    Open(&'static [DeviceFamily]),
    /// A slot the board does not have: virtio goes here by default, on this
    /// interrupt pin (`PCI_INTA`..), and a card only when it names it.
    Extra { pin: u8 },
}

impl MachineSlotKind {
    /// A slot for a PCI card.
    pub const PCI_SLOT: MachineSlotKind = MachineSlotKind::Open(&[DeviceFamily::Pci]);

    /// Whether a device of `family` fits; a card fits an extra slot only when `named`.
    pub fn takes(&self, family: DeviceFamily, named: bool) -> bool {
        match self {
            MachineSlotKind::Open(_) | MachineSlotKind::Extra { .. } if family == DeviceFamily::Empty => true,
            // A serial device or a GIO slot's board (a second head) goes only where it is named.
            MachineSlotKind::Open(families) if family == DeviceFamily::Serial || family == DeviceFamily::Gfx && families.contains(&DeviceFamily::Gio) => named && families.contains(&family),
            MachineSlotKind::Open(families) => families.contains(&family),
            MachineSlotKind::Extra { .. } => family == DeviceFamily::Virtio || (named && family == DeviceFamily::Pci),
            _ => false,
        }
    }

    fn label(&self) -> String {
        match self {
            MachineSlotKind::Extra { .. } => DeviceFamily::Virtio.label().into(),
            MachineSlotKind::Open([]) => "nothing modelled".into(),
            MachineSlotKind::Open(families) => {
                let mut labels: Vec<_> = families.iter().map(|k| k.label()).collect();
                labels.dedup();
                labels.join(", ")
            }
            _ => "-".into(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct MachineSlot {
    pub path: MachineSlotPath,
    pub kind: MachineSlotKind,
    pub aliases: Vec<String>,
    pub boards: &'static [GraphicsBoard],
    /// Boards that go here only when an entry names the slot.
    pub named: &'static [GraphicsBoard],
    pub default: Option<GraphicsBoard>,
    /// Why no second board has a slot, on a machine whose one graphics slot this is; a refused board is told.
    pub sole: Option<&'static str>,
}

impl MachineSlot {
    pub fn takes(&self, device: &DeviceModel, named: bool) -> bool {
        let takes_board = |b: &BoardConfig| self.boards.contains(&b.model) || named && self.named.contains(&b.model);
        self.kind.takes(device.spec().family, named) && !matches!(device, DeviceModel::Board(b) if !takes_board(b))
    }

    pub(crate) fn label(&self) -> String {
        match [self.boards, self.named].concat() {
            boards if boards.is_empty() => self.kind.label(),
            boards => format!("{} ({})", self.kind.label(), board_label(&boards)),
        }
    }
}

/// `newport, impact solid, vpro v6`.
fn board_label(boards: &[GraphicsBoard]) -> String {
    boards.iter().map(|b| if b.family() == b.as_str() { b.as_str().into() } else { format!("{} {b}", b.family()) }).collect::<Vec<_>>().join(", ")
}

fn slot_path(at: &str) -> MachineSlotPath {
    at.parse().expect("a slot path")
}

/// A slot goes after the last slot under its parent, so a device's slots
/// list beside it.
fn insert_slot(slots: &mut Vec<MachineSlot>, path: MachineSlotPath, kind: MachineSlotKind, aliases: Vec<String>) {
    assert!(!slots.iter().any(|s| s.path == path), "{path} declared twice");
    let parent = path.parent().unwrap_or_default();
    let i = slots.iter().rposition(|s| s.path.starts_with(&parent)).map_or(slots.len(), |i| i + 1);
    slots.insert(i, MachineSlot { path, kind, aliases, boards: &[], named: &[], default: None, sole: None });
}

fn names(aliases: &[&str]) -> Vec<String> {
    aliases.iter().map(|a| a.to_string()).collect()
}

/// A slot at `at` that takes devices of `families`, with machine aliases.
pub fn open_slot(slots: &mut Vec<MachineSlot>, at: &str, families: &'static [DeviceFamily], aliases: &[&str]) {
    insert_slot(slots, slot_path(at), MachineSlotKind::Open(families), names(aliases));
}

pub fn boards(slots: &mut [MachineSlot], at: &str, boards: &'static [GraphicsBoard], default: Option<GraphicsBoard>) {
    let slot = slots.iter_mut().find(|s| s.path == slot_path(at)).expect("a declared slot");
    (slot.boards, slot.default) = (boards, default);
}

pub fn sole_board(slots: &mut [MachineSlot], at: &str, why: &'static str) {
    slots.iter_mut().find(|s| s.path == slot_path(at)).expect("a declared slot").sole = Some(why);
}

pub fn named_boards(slots: &mut [MachineSlot], at: &str, named: &'static [GraphicsBoard]) {
    slots.iter_mut().find(|s| s.path == slot_path(at)).expect("a declared slot").named = named;
}

pub fn fixed_slot(slots: &mut Vec<MachineSlot>, at: &str, part: &'static str, aliases: &[&str]) {
    insert_slot(slots, slot_path(at), MachineSlotKind::Fixed(part), names(aliases));
}

/// The next SCSI controller at `at`, with targets 1 to `ids`.
pub fn scsi_bus_slots(slots: &mut Vec<MachineSlot>, at: &str, part: &'static str, ids: u8) {
    let at = slot_path(at);
    let n = slots.iter().filter(|s| matches!(s.kind, MachineSlotKind::ScsiBus { .. })).count();
    insert_slot(slots, at.clone(), MachineSlotKind::ScsiBus { part, ids }, vec![format!("scsi{n}")]);
    for id in 1..=ids {
        insert_slot(slots, at.target(id), MachineSlotKind::Open(&[DeviceFamily::Scsi, DeviceFamily::Disk]), vec![]);
    }
}

/// A board's PCI bus at `at`, with a slot for each device its table lists and
/// SGI's name for it, where SGI gives one.
pub fn pci_bus_slots(slots: &mut Vec<MachineSlot>, at: &str, name: &'static str, table: &[(u8, MachineSlotKind, Option<&'static str>)]) {
    let at = slot_path(at);
    insert_slot(slots, at.clone(), MachineSlotKind::PciBus(name), vec![]);
    for (d, kind, alias) in table {
        let dev = at.dev(*d);
        match kind {
            MachineSlotKind::ScsiBus { part, ids } => scsi_bus_slots(slots, &dev.to_string(), part, *ids),
            kind => insert_slot(slots, dev, kind.clone(), alias.map(String::from).into_iter().collect()),
        }
    }
}

/// A Fibre Channel adapter's loop at `at`: a slot for each loop ID.
pub fn loop_slots(slots: &mut Vec<MachineSlot>, at: &MachineSlotPath) {
    for id in 0..=LOOP_ID_MAX {
        insert_slot(slots, at.loop_id(id), MachineSlotKind::Open(&[DeviceFamily::Disk]), vec![]);
    }
}

/// Whether some slot takes a device of `family`.
pub fn slots_take(slots: &[MachineSlot], family: DeviceFamily) -> bool {
    slots.iter().any(|s| s.kind.takes(family, true))
}

/// The SCSI controllers, by number, with their target ids.
pub fn scsi_buses(slots: &[MachineSlot]) -> Vec<(u8, MachineSlotPath, Vec<u8>)> {
    let buses = slots.iter().filter_map(|s| match s.kind {
        MachineSlotKind::ScsiBus { ids, .. } => Some((s.path.clone(), (1..=ids).collect())),
        _ => None,
    });
    buses.enumerate().map(|(n, (at, ids))| (n as u8, at, ids)).collect()
}

/// (controller, id) of a SCSI target slot.
pub fn scsi_target(slots: &[MachineSlot], at: &MachineSlotPath) -> Option<(u8, u8)> {
    let id = at.target_id()?;
    let bus = at.parent()?;
    scsi_buses(slots).into_iter().find(|b| b.1 == bus).map(|b| (b.0, id))
}

/// The target slot for `id` on controller `n`.
pub fn scsi_target_slot(slots: &[MachineSlot], n: u8, id: u8) -> Option<MachineSlotPath> {
    let at = scsi_buses(slots).into_iter().find(|b| b.0 == n)?.1.target(id);
    slots.iter().any(|s| s.path == at).then_some(at)
}

pub(crate) fn slot_alias<'a>(slots: &'a [MachineSlot], name: &str) -> Option<&'a MachineSlotPath> {
    slots.iter().find(|s| s.aliases.iter().any(|a| a == name)).map(|s| &s.path)
}

pub(crate) fn machine_name(profile: MachineProfile) -> &'static str {
    profile.product_name().unwrap_or(profile.label())
}

/// A slot path written with a machine alias or a local name first, as a path.
fn expand(
    machine: &str,
    slots: &[MachineSlot],
    at: &str,
    names: &mut dyn FnMut(&str) -> Result<Option<MachineSlotPath>, String>,
) -> Result<MachineSlotPath, String> {
    let (first, rest) = at.split_once('/').unwrap_or((at, ""));
    let base = match slot_alias(slots, first) {
        Some(l) => l.clone(),
        None => match names(first)? {
            Some(l) => l,
            None if !MachineSlotPath::is_step(first) => return Err(format!("the {machine} has no slot {at}")),
            None => return at.parse(),
        },
    };
    Ok(if rest.is_empty() { base } else { base.extend(&rest.parse()?) })
}

/// The id the disc changers take for a CD-ROM drive, `16 * controller + id`,
/// from a slot path, a machine alias such as `scsi1/t4`, or a bare number.
pub fn drive_id(profile: MachineProfile, spec: &str) -> Result<usize, String> {
    if let Some(n) = crate::config::legacy::drive_number(spec) {
        return Ok(n);
    }
    let slots = profile.slots();
    let at = expand(machine_name(profile), &slots, spec, &mut |_| Ok(None))?;
    let (n, id) = scsi_target(&slots, &at).ok_or_else(|| format!("{at} is not a SCSI target"))?;
    Ok(usize::from(crate::config::scsi_slot(n, id)))
}

/// The IP22 adds the GR2 Elan and Extreme.
const GIO_BOARDS: &[GraphicsBoard] = &[GraphicsBoard::Newport, GraphicsBoard::Xz, GraphicsBoard::SolidImpact, GraphicsBoard::HighImpact, GraphicsBoard::MaxImpact];
/// What the Indigo2's second graphics slot takes: an IMPACT as well as a Newport.
const GIO0_BOARDS: &[GraphicsBoard] = &[GraphicsBoard::Newport, GraphicsBoard::SolidImpact, GraphicsBoard::HighImpact, GraphicsBoard::MaxImpact];
const IP22_BOARDS: &[GraphicsBoard] = &[
    GraphicsBoard::Newport, GraphicsBoard::Xz, GraphicsBoard::Elan, GraphicsBoard::Extreme,
    GraphicsBoard::SolidImpact, GraphicsBoard::HighImpact, GraphicsBoard::MaxImpact,
];

impl MachineProfile {
    /// The slots of the machine, in the order automatic placement tries them.
    pub fn slots(self) -> Vec<MachineSlot> {
        use MachineProfile as P;
        let mut s = Vec::new();
        match self {
            P::IndyIp24 | P::Indigo2Ip22 | P::Indigo2Ip28 => {
                crate::dev::hpc3::Hpc3::slots(&mut s, self.guinness());
                open_slot(&mut s, "gfx", &[DeviceFamily::Gfx], &["graphics"]);
                boards(&mut s, "gfx", if self == P::Indigo2Ip22 { IP22_BOARDS } else { GIO_BOARDS }, Some(GraphicsBoard::Newport));
                // gio1 first, so a card with no `at` leaves gio0, where a second head answers; only virtio goes in gio1.
                open_slot(&mut s, "gio1", &[DeviceFamily::Virtio], &[]);
                open_slot(&mut s, "gio0", &[DeviceFamily::Gio, DeviceFamily::Virtio, DeviceFamily::Gfx], &[]);
                boards(&mut s, "gio0", if self == P::IndyIp24 { &[GraphicsBoard::Newport] } else { GIO0_BOARDS }, None);
                if self == P::IndyIp24 {
                    sole_board(&mut s, "gfx", "an IMPACT board is an Indigo2 option, and an Indy's GIO slots do not take one");
                    // The Indy's VINO, with its one video input.
                    fixed_slot(&mut s, "vino", "vino", &[]);
                    open_slot(&mut s, "vino/video", &[DeviceFamily::Video], &["video"]);
                }
            }
            P::O2Ip32 => crate::ip32_machine::slots(&mut s),
            P::OctaneIp30 => crate::ip30_machine::slots(&mut s),
            P::Origin200Ip29 | P::Origin2000Ip27 | P::Onyx2Ip27 => crate::ip27::slots(&mut s, self),
            P::FuelIp34 => crate::ip34_machine::slots(&mut s),
            P::TezroIp53 => crate::ip53_machine::slots(&mut s),
            P::Origin3200Ip35 | P::Onyx3000Ip35 => crate::ip35_machine::slots(&mut s, self == P::Onyx3000Ip35),
        }
        if !matches!(self, P::Origin200Ip29 | P::Origin2000Ip27) {
            open_slot(&mut s, "keyboard", &[DeviceFamily::Keyboard], &[]);
        }
        // The serial ports a device can take, by the number on the case.
        for (n, _) in crate::dev::serial_dev::ports(self) {
            open_slot(&mut s, &format!("serial{n}"), &[DeviceFamily::Serial], &[]);
        }
        s
    }

    /// The slots for the machine's own board, the `graphics` slot first, built once: a front end asks every frame.
    fn main_slots(self) -> &'static [MachineSlot] {
        static SLOTS: std::sync::OnceLock<Vec<(MachineProfile, Vec<MachineSlot>)>> = std::sync::OnceLock::new();
        let all = SLOTS.get_or_init(|| {
            let find = |p: MachineProfile| {
                let mut slots = p.slots();
                slots.retain(|s| !s.boards.is_empty() || s.aliases.iter().any(|a| a == "graphics"));
                slots.sort_by_key(|s| !s.aliases.iter().any(|a| a == "graphics"));
                slots
            };
            MachineProfile::EVERY.into_iter().map(|p| (p, find(p))).collect()
        });
        all.iter().find(|(p, _)| *p == self).map_or(&[], |(_, s)| s)
    }

    fn graphics_slot(self) -> Option<&'static MachineSlot> {
        self.main_slots().iter().find(|s| s.aliases.iter().any(|a| a == "graphics"))
    }

    /// Whether `at` names a graphics slot that `board` (any, for `none`) is the machine's own board in.
    pub fn is_graphics_slot(self, at: &str, board: Option<GraphicsBoard>) -> bool {
        names_main_slot(self.main_slots(), at, board)
    }

    /// The boards the machine's own board slots take, the `graphics` slot's first.
    pub fn graphics_boards(self) -> Vec<GraphicsBoard> {
        self.main_slots().iter().flat_map(|s| s.boards.iter().copied()).collect()
    }

    pub fn default_board(self) -> Option<GraphicsBoard> {
        self.graphics_slot().and_then(|s| s.default)
    }
}

const NEWPORT_POINTS: &[&str] = &["rex3", "vc2", "cmap", "xmap", "bt445", "dcb"];

/// Each slot with the trace points of what it holds, as pattern terms.
pub struct SlotPoints(Vec<(MachineSlot, Vec<&'static str>)>);

impl SlotPoints {
    /// The slot `at` names, by path or by a machine alias first.
    pub fn find(&self, at: &str) -> Option<MachineSlotPath> {
        let (first, rest) = at.split_once('/').unwrap_or((at, ""));
        let alias = self.0.iter().find(|r| r.0.aliases.iter().any(|a| a == first)).map(|r| &r.0.path);
        let path = match alias {
            Some(base) if rest.is_empty() => base.clone(),
            Some(base) => base.extend(&rest.parse().ok()?),
            None => at.parse().ok()?,
        };
        self.0.iter().any(|r| r.0.path == path).then_some(path)
    }

    /// The points of every slot at or under `at`; a slot with none takes its parent's, so a SCSI target gets its controller's.
    pub fn under(&self, at: &MachineSlotPath) -> Vec<&'static str> {
        let mut at = Some(at.clone());
        while let Some(p) = at {
            let points: Vec<_> = self.0.iter().filter(|r| r.0.path.starts_with(&p)).flat_map(|r| r.1.iter().copied()).collect();
            if !points.is_empty() {
                return points;
            }
            at = p.parent().filter(|p| p.depth() > 0);
        }
        Vec::new()
    }
}

/// Whether `at` is a slot for the machine's own board and `board` is not one that goes there only by name, as a second does.
/// Any board named at the `graphics` slot takes the place of its default, so it is the machine's own.
///
/// An expansion slot that takes a second head (the Indy's and Indigo2's `gio0`) is not one: a board there sits beside the
/// machine's own, which keeps its place and its default. Counted as one, a config that lists only the second head (what
/// `MachineConfig::set_dual_head` writes) built a machine with no primary board at all.
fn names_main_slot(slots: &[MachineSlot], at: &str, board: Option<GraphicsBoard>) -> bool {
    // (A `none` there keeps its old meaning: no board, the slot left free for a card.)
    let second = |s: &MachineSlot| board.is_some() && s.kind.takes(DeviceFamily::Gio, true);
    let main = |s: &&MachineSlot| (!s.boards.is_empty() || s.aliases.iter().any(|a| a == "graphics")) && !second(s);
    slots.iter().filter(main).any(|s| {
        let graphics = s.aliases.iter().any(|a| a == "graphics");
        (s.path.to_string() == at || s.aliases.iter().any(|a| a == at)) && board.is_none_or(|b| graphics || s.boards.contains(&b) || !s.named.contains(&b))
    })
}

/// A config placed on its machine's slots: where each device went, the slots grown by what devices brought, and the PCI buses
/// the constructor built. Constructors make one and every attach reads it, so placement runs once.
pub struct DevicePlacement {
    pub slots: Vec<MachineSlot>,
    machine: &'static str,
    devices: Vec<ConfiguredDevice>,
    /// Each device's slot, or why it has none; a default device's failure is not an error.
    at: Vec<Result<MachineSlotPath, String>>,
    pci: HashMap<MachineSlotPath, PciBus>,
}

impl DevicePlacement {
    /// The config's own devices, each in a slot of its machine: the first error of a device that is not a default.
    pub fn new(cfg: &MachineConfig) -> Result<DevicePlacement, String> {
        let p = DevicePlacement::lenient(cfg, &cfg.devices);
        match p.devices.iter().zip(&p.at).find_map(|(d, at)| at.as_ref().err().filter(|_| !waits(d))) {
            Some(e) => Err(e.clone()),
            None => Ok(p),
        }
    }

    /// `devices` on `cfg`'s machine, each in its slot where it has one, whatever else is wrong: what an editor shows mid-edit.
    /// A slot's default board is placed unless an entry names the slot: a board with no `at`, or a board or `none` at it.
    pub fn lenient(cfg: &MachineConfig, devices: &[ConfiguredDevice]) -> DevicePlacement {
        let machine = machine_name(cfg.machine.profile);
        let mut slots = cfg.machine.profile.slots();
        // A C-brick the config does not have has no slots.
        if let (true, Some(bricks)) = (cfg.machine.profile.is_ip35_bricks(), cfg.ip35_section().c_bricks) {
            slots.retain(|s| s.path.xio_port().is_none_or(|(node, _)| node < bricks));
        }
        let mut devices = devices.to_vec();
        for slot in slots.iter().filter(|s| s.default.is_some()) {
            let at_slot = |at: &str, board| expand(machine, &slots, at, &mut |_| Ok(None)).is_ok_and(|p| p == slot.path) || names_main_slot(&slots, at, board);
            let named = devices.iter().any(|d| match &d.device {
                DeviceModel::Board(b) => d.at.as_deref().is_none_or(|at| at_slot(at, Some(b.model))),
                DeviceModel::Empty => d.at.as_deref().is_some_and(|at| at_slot(at, None)),
                _ => false,
            });
            if let (false, Some(model)) = (named, slot.default) {
                devices.push(ConfiguredDevice { default: true, ..ConfiguredDevice::new(&slot.path.to_string(), DeviceModel::Board(BoardConfig::new(model))) });
            }
        }
        // A machine with a keyboard slot has a keyboard in it, unless `headless` leaves it empty or an entry places one or says `none`.
        let kb = |d: &ConfiguredDevice| match &d.device {
            DeviceModel::Keyboard => true,
            DeviceModel::Empty => d.at.as_deref().is_some_and(|at| expand(machine, &slots, at, &mut |_| Ok(None)).is_ok_and(|p| p.to_string() == "keyboard")),
            _ => false,
        };
        if !cfg.headless && slots_take(&slots, DeviceFamily::Keyboard) && !devices.iter().any(kb) {
            devices.push(ConfiguredDevice { default: true, ..ConfiguredDevice::new("keyboard", DeviceModel::Keyboard) });
        }
        // A port no entry takes keeps its default listener.
        for (n, tcp) in crate::dev::serial_dev::ports(cfg.machine.profile).iter().filter_map(|p| Some((p.0, p.1?))) {
            let line = crate::dev::serial_dev::SerialDeviceConfig { kind: crate::dev::serial_dev::SerialKind::Line, backend: vec![format!("tcp:{tcp}")], ..Default::default() };
            devices.push(ConfiguredDevice { default: true, ..ConfiguredDevice::new(&format!("serial{n}"), DeviceModel::Serial(line)) });
        }
        // So does an Ethernet port its host end.
        for s in slots.iter().filter(|s| matches!(s.kind, MachineSlotKind::Open([DeviceFamily::Net]))) {
            devices.push(ConfiguredDevice { default: true, ..ConfiguredDevice::new(&s.path.to_string(), DeviceModel::Net(Default::default())) });
        }
        let (slots, at) = layout(machine, slots, &devices);
        DevicePlacement { slots, machine, devices, at, pci: HashMap::new() }
    }

    pub fn machine(&self) -> &'static str {
        self.machine
    }

    /// Where device `i` went, if it has a slot.
    pub fn at(&self, i: usize) -> Option<&MachineSlotPath> {
        self.at[i].as_ref().ok()
    }

    /// Why device `i` has no slot, if it has none.
    pub fn error(&self, i: usize) -> Option<&str> {
        self.at[i].as_ref().err().map(String::as_str)
    }

    /// How a config file writes device `i`'s slot: with its machine alias where it has one, else the full path.
    pub fn at_text(&self, i: usize) -> Option<String> {
        let at = self.at(i)?;
        let alias = |p: &MachineSlotPath| self.slot(p)?.aliases.first().cloned();
        let step = at.to_string();
        let step = step.rsplit('/').next().unwrap_or_default();
        Some(alias(at).or_else(|| Some(format!("{}/{step}", alias(&at.parent()?)?))).unwrap_or_else(|| at.to_string()))
    }

    /// The device at port `at`, a machine alias or a path, and its index: an entry, else the port's default.
    pub fn port(&self, at: &str) -> Option<(usize, &ConfiguredDevice)> {
        let at = slot_alias(&self.slots, at).cloned().or_else(|| at.parse().ok())?;
        (0..self.devices.len()).find(|&i| self.at(i) == Some(&at)).map(|i| (i, &self.devices[i]))
    }

    /// The devices that have a slot, with it, in config order.
    pub fn placed(&self) -> impl Iterator<Item = (&ConfiguredDevice, &MachineSlotPath)> {
        self.devices.iter().zip(&self.at).filter_map(|(d, at)| Some((d, at.as_ref().ok()?)))
    }

    pub fn boards(&self, gio: bool) -> impl Iterator<Item = (&BoardConfig, &MachineSlotPath)> {
        self.placed().filter_map(move |(d, at)| match &d.device {
            DeviceModel::Board(b) if self.slot(at)?.kind.takes(DeviceFamily::Gio, true) == gio => Some((b, at)),
            _ => None,
        })
    }

    pub fn board(&self) -> Option<&BoardConfig> {
        self.boards(false).next().map(|b| b.0)
    }

    pub fn graphics(&self) -> Option<&MachineSlotPath> {
        self.boards(false).next().map(|b| b.1)
    }

    pub fn heads(&self) -> impl Iterator<Item = &BoardConfig> {
        self.boards(true).map(|b| b.0)
    }

    /// Where the keyboard is plugged in, if one is.
    pub fn keyboard(&self) -> Option<&MachineSlotPath> {
        self.placed().find(|(d, _)| matches!(d.device, DeviceModel::Keyboard)).map(|p| p.1)
    }

    /// The slot with this path.
    pub fn slot(&self, at: &MachineSlotPath) -> Option<&MachineSlot> {
        self.slots.iter().find(|s| &s.path == at)
    }

    /// The disks on Fibre Channel loops: each one's loop ID and its index in the devices.
    pub fn loop_disks(&self, card: Option<&MachineSlotPath>) -> Vec<(u8, usize)> {
        let on_card = |i: usize| card.is_none_or(|c| self.at(i).and_then(MachineSlotPath::parent).as_ref() == Some(c));
        (0..self.devices.len()).filter_map(|i| {
            let id = self.at(i)?.loop_number()?;
            (self.devices[i].device.scsi().is_some() && on_card(i)).then_some((id, i))
        }).collect()
    }

    /// Record the PCI bus the machine built at the PCI bus slot `at`.
    pub fn bind_pci(&mut self, at: &str, bus: PciBus) -> Result<(), String> {
        let at: MachineSlotPath = at.parse()?;
        if !matches!(self.slot(&at).map(|s| &s.kind), Some(MachineSlotKind::PciBus(_))) {
            return Err(format!("the {} built a PCI bus at {at}, which its slot list does not declare", self.machine));
        }
        match self.pci.insert(at.clone(), bus) {
            Some(_) => Err(format!("the {} built two PCI buses at {at}", self.machine)),
            None => Ok(()),
        }
    }

    /// The disks of the Fibre Channel loop at `card`, by loop ID.
    pub(crate) fn card_loop(&self, card: &MachineSlotPath) -> crate::dev::isp2200::card::Loop<'_> {
        self.loop_disks(Some(card)).into_iter().filter_map(|(id, i)| Some((id, self.devices[i].device.scsi()?))).collect()
    }

    pub(crate) fn pci(&self, at: &MachineSlotPath) -> Option<&PciBus> {
        self.pci.get(at)
    }

    /// Every PCI bus slot has its bus.
    pub(crate) fn check_pci(&self) -> Result<(), String> {
        match self.slots.iter().find(|s| matches!(s.kind, MachineSlotKind::PciBus(_)) && !self.pci.contains_key(&s.path)) {
            Some(s) => Err(format!("the {}'s slot list declares a PCI bus at {}, which the machine did not build", self.machine, s.path)),
            None => Ok(()),
        }
    }

    /// The trace points of what each slot holds: its built-in part and the device placed there.
    pub fn trace_points(&self) -> SlotPoints {
        let mut rows: Vec<(MachineSlot, Vec<&'static str>)> = self.slots.iter().map(|s| {
            let own: &[&str] = match (&s.kind, s.aliases.first().map(String::as_str)) {
                (MachineSlotKind::Fixed("hpc3"), _) => &["hpc3", "pdma", "seeq", "hal2", "nveeprom"],
                (MachineSlotKind::Fixed("ioc3"), _) => &["ioc"],
                (MachineSlotKind::Fixed("rad1"), _) => &["rad1"],
                (MachineSlotKind::ScsiBus { part: "wd33c93a", .. }, Some("scsi0")) => &["scsi", "pdma.scsi0"],
                (MachineSlotKind::ScsiBus { part: "wd33c93a", .. }, Some("scsi1")) => &["scsi1", "pdma.scsi1"],
                (MachineSlotKind::ScsiBus { part: "isp1040", .. }, _) => &["scsi"],
                _ => &[],
            };
            (s.clone(), own.to_vec())
        }).collect();
        for (d, at) in self.placed() {
            let own: &[&str] = match &d.device {
                DeviceModel::Nvme(_) => &["nvme"],
                DeviceModel::Ice1724 => &["ice1724"],
                DeviceModel::RadCard => &["rad1"],
                DeviceModel::Qla2200 => &["scsi"],
                DeviceModel::Ultra64 => &["ultra"],
                DeviceModel::Board(b) => match b.model {
                    GraphicsBoard::Newport => NEWPORT_POINTS,
                    GraphicsBoard::Xz | GraphicsBoard::Elan | GraphicsBoard::Extreme => &["gr2"],
                    GraphicsBoard::V6 | GraphicsBoard::V8 | GraphicsBoard::V10 | GraphicsBoard::V12 => &["odyssey"],
                    GraphicsBoard::Ir2 | GraphicsBoard::Ir2e | GraphicsBoard::Ir3 => &["kona"],
                    _ => &[],
                },
                _ => &[],
            };
            if let Some(row) = rows.iter_mut().find(|r| &r.0.path == at) {
                row.1.extend(own);
            }
        }
        SlotPoints(rows)
    }
}

/// A default disk waits for the file's devices and is dropped without a slot; a default board does neither.
fn waits(d: &ConfiguredDevice) -> bool {
    d.default && !matches!(d.device, DeviceModel::Board(_))
}

/// How a device claims a slot: by a full path, by naming a bus, or anywhere.
#[derive(Clone, Copy, PartialEq, PartialOrd)]
enum SlotRequest {
    Full,
    Bus,
    Any,
}

/// Where each device goes, and the slots grown by what the placed devices bring: full paths claim first, then devices naming a
/// bus, then the rest, each in device order. A claim restarts the scan; a device with no room waits for slots a later one brings.
fn layout(machine: &str, mut slots: Vec<MachineSlot>, devices: &[ConfiguredDevice]) -> (Vec<MachineSlot>, Vec<Result<MachineSlotPath, String>>) {
    let mut names: HashMap<&str, usize> = HashMap::new();
    let mut out: Vec<Option<Result<MachineSlotPath, String>>> = vec![None; devices.len()];
    for (i, d) in devices.iter().enumerate() {
        let Some(n) = &d.name else { continue };
        let bad = match check_name(n, machine, &slots) {
            Err(e) => Some(format!("[[devices]] {e}")),
            Ok(()) if names.contains_key(n.as_str()) => Some(format!("[[devices]] two devices are named \"{n}\"")),
            Ok(()) => {
                names.insert(n, i);
                None
            }
        };
        out[i] = bad.map(Err);
    }
    let mut taken: HashMap<MachineSlotPath, usize> = HashMap::new();
    // The reason is only true of a board the sole slot would take: a board of another family is refused for that.
    let why = |slots: &[MachineSlot], d: &ConfiguredDevice| {
        let sole = slots.iter().find(|s| s.sole.is_some() && s.takes(&d.device, true));
        sole.and_then(|s| s.sole).map_or(String::new(), |w| format!(": {w}"))
    };
    for defaults in [false, true] {
        'claim: loop {
            for class in [SlotRequest::Full, SlotRequest::Bus, SlotRequest::Any] {
                for i in (0..devices.len()).filter(|&i| waits(&devices[i]) == defaults) {
                    let d = &devices[i];
                    if out[i].is_some() {
                        continue;
                    }
                    let first = d.at.as_deref().and_then(|at| at.split('/').next()).unwrap_or("");
                    if slot_alias(&slots, first).is_none() && names.get(first).is_some_and(|&j| !matches!(out[j], Some(Ok(_)))) {
                        continue;
                    }
                    let name_at = |f: &str| Ok(names.get(f).and_then(|&j| out[j].as_ref()?.as_ref().ok().cloned()));
                    let base = d.at.as_ref().map(|at| expand(machine, &slots, at, &mut |f| name_at(f)));
                    let slot = base.as_ref().and_then(|b| b.as_ref().ok()).and_then(|l| slots.iter().find(|s| &s.path == l));
                    // A slot not in the list yet may come with a device placed later.
                    if slot.is_none() && base.is_some() {
                        continue;
                    }
                    let own = match (&base, slot) {
                        (None, _) => SlotRequest::Any,
                        (_, Some(s)) if !matches!(s.kind, MachineSlotKind::Open(_) | MachineSlotKind::Extra { .. }) => SlotRequest::Bus,
                        _ => SlotRequest::Full,
                    };
                    if own > class {
                        continue;
                    }
                    let ty = d.device.spec();
                    let got = match (own, base) {
                        (SlotRequest::Full, Some(Ok(loc))) => match slot {
                            Some(s) if !s.takes(&d.device, true) => {
                                Err(match &d.device {
                                    DeviceModel::Board(_) => format!("{loc} does not take the {}{}", d.device.summary(), why(&slots, d)),
                                    _ => format!("{loc} does not take a {}", ty.name),
                                })
                            }
                            _ => match taken.get(&loc) {
                                // A board named at a `none` takes the slot, whichever came first.
                                Some(&j) if matches!(d.device, DeviceModel::Board(_)) && matches!(devices[j].device, DeviceModel::Empty) => Ok(loc),
                                Some(&j) if matches!(d.device, DeviceModel::Empty) && matches!(devices[j].device, DeviceModel::Board(_)) => Ok(loc),
                                Some(&j) if matches!(d.device, DeviceModel::Board(_)) => {
                                    Err(format!("{loc} is the graphics board's port, taken by the {} there{}", devices[j].device.spec().name, why(&slots, d)))
                                }
                                Some(&j) => Err(format!("{loc} is taken by the {} there", devices[j].device.spec().name)),
                                None => Ok(loc),
                            },
                        },
                        (_, under) => {
                            let under = under.map(|b| b.expect("checked above"));
                            let free = slots.iter().find(|s| {
                                s.takes(&d.device, false) && !taken.contains_key(&s.path) && under.as_ref().is_none_or(|b| s.path.starts_with(b))
                            });
                            match free {
                                Some(s) => Ok(s.path.clone()),
                                // The slots a later device brings may have room.
                                None => continue,
                            }
                        }
                    };
                    match got {
                        Ok(loc) => {
                            if let Some(bring) = ty.slots {
                                bring(&d.device, &loc, &mut slots);
                            }
                            // `none` at the graphics slot only keeps the default board out and leaves the slot free; elsewhere it holds the slot.
                            if !(matches!(d.device, DeviceModel::Empty) && (taken.contains_key(&loc) || names_main_slot(&slots, &loc.to_string(), None))) {
                                taken.insert(loc.clone(), i);
                            }
                            out[i] = Some(Ok(loc));
                            continue 'claim;
                        }
                        Err(e) => out[i] = Some(Err(device_error(d, &e))),
                    }
                }
            }
            break;
        }
    }
    // What is left names a slot no device brought, waits on itself, or found no room.
    let left: Vec<usize> = (0..devices.len()).filter(|&i| out[i].is_none()).collect();
    for i in left {
        let d = &devices[i];
        let at = d.at.as_deref().unwrap_or("");
        let first = at.split('/').next().unwrap_or("");
        let waits = slot_alias(&slots, first).is_none() && names.get(first).is_some_and(|&j| !matches!(out[j], Some(Ok(_))));
        let name_at = |f: &str| Ok(names.get(f).and_then(|&j| out[j].as_ref()?.as_ref().ok().cloned()));
        let e = match d.at.as_ref().map(|at| expand(machine, &slots, at, &mut |f| name_at(f))) {
            _ if waits => "its slot names itself through local names".to_string(),
            Some(Err(e)) => e,
            Some(Ok(base)) if !slots.iter().any(|s| s.path == base) => format!("the {machine} has no slot {at}{}", why(&slots, d)),
            None if d.device.spec().family == DeviceFamily::Serial => {
                let ports: Vec<String> = slots.iter().filter(|s| s.path.serial_port().is_some()).map(|s| format!("\"{}\"", s.path)).collect();
                format!("needs an at: the {machine}'s serial ports are {}", ports.join(", "))
            }
            base => {
                let on = base.map_or(format!("the {machine}"), |b| b.expect("checked above").to_string());
                format!("no free slot for {} on {on}{}", d.device.spec().family.label(), why(&slots, d))
            }
        };
        out[i] = Some(Err(device_error(d, &e)));
    }
    (slots, out.into_iter().map(|o| o.expect("every device has a result")).collect())
}

fn device_error(d: &ConfiguredDevice, e: &str) -> String {
    if matches!(d.device, DeviceModel::Board(_)) {
        return format!("the graphics board{}: {e}", d.at.as_ref().map(|at| format!(" at \"{at}\"")).unwrap_or_default());
    }
    match &d.at {
        Some(at) => format!("[[devices]] {} at \"{at}\": {e}", d.device.spec().name),
        None => format!("[[devices]] {}: {e}", d.device.spec().name),
    }
}

/// A local name uses lowercase letters, digits, `_` and `-`, does not look
/// like a path step, and does not shadow a machine alias. Uniqueness is the caller's.
fn check_name(name: &str, machine: &str, slots: &[MachineSlot]) -> Result<(), String> {
    if name.is_empty() || !name.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-') {
        return Err(format!("name \"{name}\": use lowercase letters, digits, _ and -"));
    }
    if MachineSlotPath::is_step(name) {
        return Err(format!("name \"{name}\" looks like a slot path step"));
    }
    if slot_alias(slots, name).is_some() {
        return Err(format!("name \"{name}\" shadows the {machine}'s slot {name}"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::MachineConfig;
    use crate::devices::DeviceModel;
    use crate::pci::PciBus;
    use std::sync::Arc;

    struct Map(MachineConfig);

    fn fill(p: MachineProfile) -> Map {
        let mut cfg = MachineConfig::default();
        cfg.machine.profile = p;
        Map(cfg)
    }

    #[test]
    fn headless_leaves_the_keyboard_slot_empty_unless_an_entry_fills_it() {
        for p in MachineProfile::EVERY {
            let mut cfg = MachineConfig::default();
            cfg.machine.profile = p;
            let at = |cfg: &MachineConfig, devices: &[ConfiguredDevice]| DevicePlacement::lenient(cfg, devices).keyboard().map(|at| at.to_string());
            // The Origin 200 and Origin 2000 have no keyboard to plug in. The Onyx2 has: its
            // PROM draws on the pipe only once a keyboard answers.
            let has = !matches!(p, MachineProfile::Origin200Ip29 | MachineProfile::Origin2000Ip27);
            assert_eq!(at(&cfg, &[]).is_some(), has, "{p:?}");
            let unplugged = [ConfiguredDevice::new("keyboard", DeviceModel::Empty)];
            assert_eq!(at(&cfg, &unplugged), None, "{p:?}: none at keyboard");
            cfg.headless = true;
            assert_eq!(at(&cfg, &[]), None, "{p:?}");
            let plugged = [ConfiguredDevice::new("keyboard", DeviceModel::Keyboard)];
            assert_eq!(at(&cfg, &plugged).is_some(), has, "{p:?}");
        }
    }

    impl Map {
        /// `devs` after `none` at the graphics slot, if open, and how many came first.
        fn without_board(&self, devs: &[ConfiguredDevice]) -> (Vec<ConfiguredDevice>, usize) {
            let open = self.slots().iter().any(|s| s.aliases.iter().any(|a| a == "graphics") && matches!(s.kind, MachineSlotKind::Open(_)));
            let none: Vec<_> = open.then(|| ConfiguredDevice::new("graphics", DeviceModel::Empty)).into_iter().collect();
            (none.iter().chain(devs).cloned().collect(), none.len())
        }
        fn slots(&self) -> Vec<MachineSlot> { self.0.machine.profile.slots() }
        fn alias(&self, name: &str) -> Option<MachineSlotPath> { slot_alias(&self.slots(), name).cloned() }
        fn row(&self, at: &MachineSlotPath) -> Option<MachineSlot> { self.slots().into_iter().find(|s| &s.path == at) }
        fn scsi_buses(&self) -> Vec<(u8, MachineSlotPath, Vec<u8>)> { scsi_buses(&self.slots()) }
        fn scsi_target(&self, at: &MachineSlotPath) -> Option<(u8, u8)> { scsi_target(&self.slots(), at) }
        fn scsi_target_slot(&self, n: u8, id: u8) -> Option<MachineSlotPath> { scsi_target_slot(&self.slots(), n, id) }
    }

    fn place(devs: &[ConfiguredDevice], map: &Map) -> Result<Vec<Option<MachineSlotPath>>, String> {
        let mut cfg = map.0.clone();
        let (devices, skip) = map.without_board(devs);
        cfg.devices = devices;
        let p = DevicePlacement::new(&cfg)?;
        Ok((0..devs.len()).map(|i| p.at(i + skip).cloned()).collect())
    }

    fn locate(devs: &[ConfiguredDevice], map: &Map) -> Vec<Option<MachineSlotPath>> {
        let (devices, skip) = map.without_board(devs);
        let p = DevicePlacement::lenient(&map.0, &devices);
        (0..devs.len()).map(|i| p.at(i + skip).cloned()).collect()
    }

    fn list_slots(devs: &[ConfiguredDevice], map: &Map) -> Result<String, String> {
        let mut cfg = map.0.clone();
        cfg.devices = map.without_board(devs).0;
        crate::tree::render(&cfg, crate::tree::Look::PLAIN, false)
    }

    fn hdd(at: &str, path: &str) -> ConfiguredDevice {
        ConfiguredDevice::new(at, DeviceModel::Scsi(crate::config::ScsiDeviceConfig { path: path.into(), ..Default::default() }))
    }

    fn loc(s: &str) -> MachineSlotPath { s.parse().unwrap() }

    #[test]
    fn every_map_has_unique_aliases_that_are_not_hops() {
        for p in MachineProfile::EVERY {
            let map = fill(p);
            let mut seen = std::collections::HashSet::new();
            // A port may take the name of its own last step (`hpc3/ethernet` is `ethernet`).
            for (s, a) in map.slots().iter().flat_map(|s| s.aliases.iter().map(move |a| (s, a))) {
                assert!(!MachineSlotPath::is_step(a) || s.path.to_string().ends_with(&format!("/{a}")), "{p:?}: alias {a} looks like a hop");
                assert!(seen.insert(a.clone()), "{p:?}: alias {a} twice");
            }
        }
    }

    #[test]
    fn locate_follows_an_edit_to_the_devices() {
        let map = fill(MachineProfile::OctaneIp30);
        let mut devs = vec![hdd("scsi0/t1", "a")];
        assert_eq!(locate(&devs, &map), [Some(loc("xio15/pci0/0/t1"))]);
        devs[0].at = Some("scsi1/t4".into());
        assert_eq!(locate(&devs, &map), [Some(loc("xio15/pci0/1/t4"))]);
        assert_eq!(locate(&devs, &fill(MachineProfile::IndyIp24)), [None]);
    }

    #[test]
    fn scsi_aliases_name_each_machines_controllers() {
        use MachineProfile as P;
        for (p, want) in [
            (P::IndyIp24, &["hpc3/c0"][..]),
            (P::Indigo2Ip22, &["hpc3/c0", "hpc3/c1"]),
            (P::O2Ip32, &["pci0/1", "pci0/2"]),
            (P::OctaneIp30, &["xio15/pci0/0", "xio15/pci0/1"]),
            (P::Origin200Ip29, &["xio8/pci0/0", "xio8/pci0/1"]),
            (P::Origin2000Ip27, &["xio8/pci0/0", "xio8/pci0/1"]),
            (P::Onyx2Ip27, &["xio15/pci0/0", "xio15/pci0/1"]),
            (P::FuelIp34, &["xio15/pci0/1/c0", "xio15/pci0/1/c1"]),
            (P::TezroIp53, &["xio15/pci0/3/c0", "xio15/pci0/3/c1"]),
            (P::Origin3200Ip35, &[]),
        ] {
            let got: Vec<String> = fill(p).scsi_buses().iter().map(|b| b.1.to_string()).collect();
            assert_eq!(got, want, "{p:?}");
            for (n, at) in want.iter().enumerate() {
                assert_eq!(fill(p).alias(&format!("scsi{n}")).map(|l| l.to_string()).as_deref(), Some(*at));
            }
        }
        assert_eq!(fill(P::OctaneIp30).scsi_buses()[1].2, (1..=15).collect::<Vec<u8>>());
        assert_eq!(fill(P::IndyIp24).scsi_buses()[0].2, (1..=7).collect::<Vec<u8>>());
    }

    #[test]
    fn a_board_table_gives_the_rows_of_its_bus() {
        let o2 = fill(MachineProfile::O2Ip32);
        assert_eq!(o2.alias("pci_slot"), Some(loc("pci0/3")));
        assert_eq!(o2.row(&loc("pci0/3")).map(|r| r.kind), Some(MachineSlotKind::PCI_SLOT));
        let octane = fill(MachineProfile::OctaneIp30);
        assert_eq!(octane.row(&loc("xio15/pci0/2")).map(|r| r.kind), Some(MachineSlotKind::Fixed("ioc3")));
        assert!(matches!(octane.row(&loc("xio15/pci0")).map(|r| r.kind), Some(MachineSlotKind::PciBus(_))));
    }

    #[test]
    fn a_drive_is_named_by_slot_alias_or_number() {
        use MachineProfile as P;
        for (p, spec, id) in [
            (P::Indigo2Ip22, "hpc3/c1/t4", 20),
            (P::Indigo2Ip22, "scsi1/t4", 20),
            (P::OctaneIp30, "scsi1/t4", 20),
            (P::OctaneIp30, "xio15/pci0/0/t6", 6),
            (P::O2Ip32, "scsi1/t2", 18),
            (P::FuelIp34, "scsi1/t2", 18),
            (P::IndyIp24, "20", 20),
        ] {
            assert_eq!(drive_id(p, spec), Ok(id), "{p:?} {spec}");
        }
        assert!(drive_id(P::IndyIp24, "scsi1/t4").is_err(), "no second controller");
        assert!(drive_id(P::IndyIp24, "scsi0").unwrap_err().contains("not a SCSI target"));
        assert!(drive_id(P::Origin3200Ip35, "scsi0/t1").is_err());
    }

    #[test]
    fn a_slot_resolves_through_an_alias_a_name_or_a_path() {
        let map = fill(MachineProfile::OctaneIp30);
        let mut named = hdd("xio15/pci0/1/t4", "");
        named.name = Some("cd".into());
        let devs = [hdd("scsi0/t1", "a.raw"), named];
        let got = place(&devs, &map).unwrap();
        assert_eq!(got, [Some(loc("xio15/pci0/0/t1")), Some(loc("xio15/pci0/1/t4"))]);
        assert_eq!(map.scsi_target(&loc("xio15/pci0/1/t4")), Some((1, 4)));
        assert_eq!(map.scsi_target_slot(1, 4), Some(loc("xio15/pci0/1/t4")));
        // A name stands for the slot of the device it names; a disk has no slots below it.
        let e = place(&[devs[0].clone(), devs[1].clone(), hdd("cd/t1", "")], &map).unwrap_err();
        assert!(e.contains("has no slot cd/t1"), "{e}");
    }

    #[test]
    fn a_clash_a_missing_slot_or_a_wrong_family_names_the_slot() {
        let map = fill(MachineProfile::IndyIp24);
        let e = place(&[hdd("scsi0/t1", "a"), hdd("hpc3/c0/t1", "b")], &map).unwrap_err();
        assert_eq!(e, "[[devices]] hdd at \"hpc3/c0/t1\": hpc3/c0/t1 is taken by the hdd there");
        let e = place(&[hdd("scsi1/t1", "a")], &map).unwrap_err();
        assert!(e.contains("has no slot scsi1/t1"), "{e}");
        let e = place(&[hdd("scsi0/t8", "a")], &map).unwrap_err();
        assert!(e.contains("no slot scsi0/t8"), "narrow bus: {e}");
        let e = place(&[hdd("scsi0/t1", "a")], &fill(MachineProfile::Origin3200Ip35)).unwrap_err();
        assert!(e.contains("no slot scsi0/t1"), "{e}");
        assert!(place(&[hdd("nowhere", "a")], &map).unwrap_err().contains("has no slot nowhere"));
        assert!(place(&[hdd("hpc3/c0/x1", "a")], &map).unwrap_err().contains("not a slot path step"));
    }

    #[test]
    fn names_are_unique_and_a_cycle_is_an_error() {
        let map = fill(MachineProfile::OctaneIp30);
        let mut a = hdd("b/t1", "");
        a.name = Some("a".into());
        let mut b = hdd("a/t1", "");
        b.name = Some("b".into());
        assert!(place(&[a.clone(), b.clone()], &map).unwrap_err().contains("names itself"));
        let (a, b) = (ConfiguredDevice { name: Some("a".into()), ..hdd("scsi0/t1", "") }, ConfiguredDevice { name: Some("a".into()), ..hdd("scsi0/t2", "") });
        assert!(place(&[a, b], &map).unwrap_err().contains("two devices are named \"a\""));
        let mut s = hdd("scsi0/t1", "");
        s.name = Some("scsi0".into());
        assert!(place(&[s], &map).unwrap_err().contains("shadows"), "a local name may not shadow a machine alias");
    }

    /// A slot's trace points are pattern modules, so each one must name a LogModule.
    #[test]
    fn every_slot_point_names_a_log_module() {
        use crate::devlog::LogModule;
        for profile in MachineProfile::ALL {
            for board in GraphicsBoard::ALL {
                let mut cfg = MachineConfig::default();
                cfg.machine.profile = profile;
                cfg.set_graphics(Some(crate::devices::BoardConfig::new(board)));
                for (_, points) in DevicePlacement::lenient(&cfg, &cfg.devices).trace_points().0 {
                    for p in points {
                        let module = p.split('.').next().unwrap();
                        assert!(LogModule::ALL.iter().any(|m| m.name() == module), "{p} names no LogModule");
                    }
                }
            }
        }
    }

    fn auto(at: Option<&str>) -> ConfiguredDevice {
        ConfiguredDevice { at: at.map(Into::into), ..hdd("", "") }
    }

    fn placed(devs: &[ConfiguredDevice], p: MachineProfile) -> Vec<String> {
        place(devs, &fill(p)).unwrap().into_iter().map(|l| l.unwrap().to_string()).collect()
    }

    /// The Digital Video Option has a place on every machine with a crossbar and a driver for
    /// it, with the camera at its input; the Octane's other XIO boards stay the Octane's, and a
    /// machine with no place for the board says so.
    #[test]
    fn the_digital_video_option_has_a_slot_on_the_crossbar_machines() {
        use MachineProfile::*;
        let entry = |text: &str| ConfiguredDevice::from_table(toml::from_str(text).unwrap()).unwrap();
        for (p, want) in [(Onyx2Ip27, "xio11"), (Onyx3000Ip35, "xio12"), (Origin3200Ip35, "xio12"), (FuelIp34, "xio12"), (TezroIp53, "xio13")] {
            let devs = [entry("type = \"divo\""), entry(&format!("type = \"camera\"\nat = \"{want}/video\"\nbackend = \"test_pattern\""))];
            assert_eq!(placed(&devs, p), [want.to_string(), format!("{want}/video")], "{p:?}");
            let e = place(&[entry("type = \"personal_video\"")], &fill(p)).unwrap_err();
            assert!(e.contains("personal_video"), "{p:?}: {e}");
        }
        // Any of an Onyx2's four free XIO slots, by name.
        assert_eq!(placed(&[entry("type = \"divo\"\nat = \"xio13\"")], Onyx2Ip27), ["xio13"]);
        assert_eq!(placed(&[entry("type = \"divo\"\nat = \"io6\"")], Onyx2Ip27), ["xio12"]);
        for p in [Origin2000Ip27, Origin200Ip29, IndyIp24, O2Ip32] {
            assert!(place(&[entry("type = \"divo\"")], &fill(p)).is_err(), "{p:?}");
        }
    }

    #[test]
    fn full_slots_claim_first_then_buses_then_the_rest_and_the_answer_is_stable() {
        // Entry order is the reverse of claim order.
        let devs = [auto(None), auto(Some("scsi1")), auto(Some("scsi0/t1")), auto(None)];
        let want = ["xio15/pci0/0/t2", "xio15/pci0/1/t1", "xio15/pci0/0/t1", "xio15/pci0/0/t3"];
        assert_eq!(placed(&devs, MachineProfile::OctaneIp30), want);
        assert_eq!(placed(&devs, MachineProfile::OctaneIp30), want);
    }

    #[test]
    fn unplaced_devices_take_the_first_free_target_in_array_order() {
        let mut devs = vec![auto(None), auto(None)];
        devs.insert(1, hdd("scsi0/t2", "taken"));
        assert_eq!(placed(&devs, MachineProfile::IndyIp24), ["hpc3/c0/t1", "hpc3/c0/t2", "hpc3/c0/t3"]);
    }

    #[test]
    fn a_full_bus_or_machine_names_the_family() {
        let seven: Vec<ConfiguredDevice> = (1..=7).map(|n| auto(Some(&format!("scsi0/t{n}")))).collect();
        assert_eq!(placed(&seven, MachineProfile::IndyIp24).len(), 7);
        let map = fill(MachineProfile::IndyIp24);
        let e = place(&[seven.clone(), vec![auto(None)]].concat(), &map).unwrap_err();
        assert_eq!(e, "[[devices]] hdd: no free slot for scsi devices on the SGI Indy (IP24)");
        let e = place(&[seven, vec![auto(Some("scsi0"))]].concat(), &map).unwrap_err();
        assert_eq!(e, "[[devices]] hdd at \"scsi0\": no free slot for scsi devices on hpc3/c0");
    }

    #[test]
    fn a_default_disk_yields_to_a_machine_without_its_slot() {
        let mut d = hdd("scsi0/t1", "scsi1.raw");
        d.default = true;
        assert_eq!(place(&[d.clone()], &fill(MachineProfile::Origin3200Ip35)).unwrap(), [None]);
        assert_eq!(place(&[d.clone(), hdd("scsi0/t1", "mine")], &fill(MachineProfile::IndyIp24)).unwrap(), [None, Some(loc("hpc3/c0/t1"))]);
    }

    fn dev(ty: &str, name: Option<&str>, at: Option<&str>) -> ConfiguredDevice {
        let device = match ty {
            "nvme" => DeviceModel::Nvme(crate::config::NvmeConfig { path: "n.img".into(), ..Default::default() }),
            _ => ConfiguredDevice::from_table(toml::Table::from_iter([("type".to_string(), ty.into())])).unwrap().device,
        };
        ConfiguredDevice { name: name.map(Into::into), at: at.map(Into::into), ..ConfiguredDevice::new("", device) }
    }

    /// An Octane's option boards take the XIO slots in a fixed order, the module its own port.
    #[test]
    fn xio_boards_take_the_slots_in_order() {
        let (shoehorn, cage) = (|| dev("pci_shoehorn", None, None), || dev("pci_cage", None, None));
        let octane = MachineProfile::OctaneIp30;
        assert_eq!(placed(&[cage()], octane), ["xio13"]);
        assert_eq!(placed(&[shoehorn(), cage(), shoehorn()], octane), ["xio10", "xio13", "xio12"]);
        assert_eq!(placed(&[shoehorn(), shoehorn(), shoehorn(), shoehorn()], octane), ["xio10", "xio12", "xio9", "xio11"]);
        assert_eq!(placed(&[shoehorn(), dev("pci_shoehorn", None, Some("xio10"))], octane), ["xio12", "xio10"]);
        let e = place(&[dev("pci_cage", None, Some("xio12"))], &fill(octane)).unwrap_err();
        assert!(e.contains("xio12 does not take a pci_cage"), "{e}");
        assert!(place(&[cage(), cage()], &fill(octane)).unwrap_err().contains("no free slot for a pci module"));
    }

    /// An NVMe card entered ahead of a saved audio card takes its slot: a restore refuses and names the `at` that keeps it.
    #[test]
    fn a_card_added_ahead_of_a_saved_one_is_refused_with_its_slot() {
        let cage = || dev("pci_cage", None, Some("pci_module"));
        let places = |devs: &[ConfiguredDevice]| -> Vec<(String, MachineSlotPath)> {
            let at = place(devs, &fill(MachineProfile::OctaneIp30)).unwrap();
            devs.iter().zip(at).filter(|(d, _)| d.device.spec().name != "pci_cage").map(|(d, at)| (d.device.spec().name.to_string(), at.unwrap())).collect()
        };
        let mut m = crate::snapshot::Manifest::for_current_save();
        m.devices = places(&[cage(), dev("ice1724", None, None)]);
        assert_eq!(m.devices[0].1.to_string(), "xio13/pci0/1");
        let e = crate::snapshot::check_slots(&m, &places(&[cage(), dev("ice1724", None, None), dev("nvme", None, None)])).unwrap_err();
        assert!(e.contains("config has a nvme at xio13/pci0/2") && !e.contains("snapshot has a"), "{e}");
        let e = crate::snapshot::check_slots(&m, &places(&[cage(), dev("nvme", None, None), dev("ice1724", None, None)])).unwrap_err();
        assert!(e.contains("ice1724 at xio13/pci0/1") && e.contains("at = \"xio13/pci0/1\""), "{e}");
    }

    /// A slot a device brings is there for the devices that name it, whatever order they are in, and a card with
    /// no slot waits for the board that brings one.
    #[test]
    fn a_slot_a_device_brings_is_there_for_the_devices_that_name_it() {
        let octane = MachineProfile::OctaneIp30;
        let cards = [dev("nvme", None, None), dev("nvme", None, None), dev("pci_cage", None, Some("pci_module"))];
        assert_eq!(placed(&cards, octane), ["xio13/pci0/1", "xio13/pci0/2", "xio13"]);
        let e = place(&[dev("nvme", None, None)], &fill(octane)).unwrap_err();
        assert!(e.contains("no free slot for pci cards"), "{e}");
        let devs = [
            dev("nvme", None, Some("br/pci0/0")),
            dev("pci_bridge", Some("br"), Some("cage/pci0/2")),
            dev("pci_cage", Some("cage"), Some("shoebox")),
            dev("pci_shoehorn", None, None),
        ];
        assert_eq!(placed(&devs, octane), ["xio13/pci0/2/pci0/0", "xio13/pci0/2", "xio13", "xio10"]);
        let e = place(&[dev("nvme", None, Some("xio13/pci0/1"))], &fill(octane)).unwrap_err();
        assert!(e.contains("has no slot xio13/pci0/1"), "no module, no slot: {e}");
        let text = list_slots(&devs, &fill(octane)).unwrap();
        let at = |s: &str| text.lines().position(|l| l.contains(s)).unwrap_or_else(|| panic!("{s} in\n{text}"));
        assert!(at("xio13 (") < at("-- 2 (br)") && at("-- 2 (br)") < at("`-- 0 "), "{text}");
        assert!(text.lines().any(|l| l.contains("`-- 0 ") && l.contains("nvme n.img")), "{text}");
    }

    #[test]
    fn a_built_pci_bus_is_bound_to_a_declared_row_once_and_every_row_needs_one() {
        use crate::pci::testing::TestHost;
        let host = Arc::new(TestHost::default());
        let bus = || PciBus::new(0, &crate::dev::bridge::PIN_WIRING, Arc::downgrade(&host) as std::sync::Weak<dyn crate::pci::PciHost>);
        let mut cfg = MachineConfig::default();
        cfg.machine.profile = MachineProfile::OctaneIp30;
        let mut r = DevicePlacement::new(&cfg).unwrap();
        assert!(r.check_pci().unwrap_err().contains("declares a PCI bus at xio15/pci0"));
        r.bind_pci("xio15/pci0", bus()).unwrap();
        assert!(r.bind_pci("xio15/pci0", bus()).unwrap_err().contains("two PCI buses"));
        assert!(r.bind_pci("xio13/pci0", bus()).unwrap_err().contains("does not declare"));
        r.check_pci().unwrap();
        assert!(r.pci(&loc("xio15/pci0")).is_some());
    }

    fn card(ty: &str, at: Option<&str>) -> ConfiguredDevice {
        let mut t = toml::Table::new();
        t.insert("type".into(), ty.into());
        at.map(|a| t.insert("at".into(), a.into()));
        ConfiguredDevice::from_table(t).unwrap()
    }

    /// A second board on a machine with one graphics slot is refused with the manual's reason, if the slot would take it.
    #[test]
    fn a_second_board_on_a_one_slot_machine_is_told_why() {
        let board = |ty: &str, model: &str, at: &str| format!("[[devices]]\ntype = \"{ty}\"\nmodel = \"{model}\"\n{at}");
        let refused = |profile: &str, boards: String| {
            let mut cfg = MachineConfig::from_toml_str(&format!("[machine]\nprofile = \"{profile}\"\n{boards}")).unwrap();
            cfg.resolve_slots().and_then(|_| cfg.validate()).unwrap_err()
        };
        let two = board("vpro", "v12", "") + &board("vpro", "v12", "at = \"xio14\"\n");
        assert!(refused("fuel_ip34", two).contains("007-4480-001 p. 26"));
        let two = board("kona", "ir2", "") + &board("kona", "ir2", "at = \"xio11\"\n");
        assert!(refused("onyx2_ip27", two).contains("007-3454-005 p. 8"));
        // A board the slot would not take anyway is refused for that, not for having one slot.
        let wrong = board("vpro", "v12", "") + &board("impact", "solid", "at = \"xio14\"\n");
        assert!(!refused("fuel_ip34", wrong).contains("one graphics slot"));
        let wrong = board("kona", "ir2", "") + &board("vpro", "v12", "");
        assert!(!refused("onyx2_ip27", wrong).contains("007-3454-005"));
    }

    #[test]
    fn a_none_at_gio0_leaves_the_slot_free() {
        let at = place(&[card("none", Some("gio0")), card("ultra64", None)], &fill(MachineProfile::IndyIp24)).unwrap();
        assert_eq!(at[1].as_ref().map(|p| p.to_string()).as_deref(), Some("gio0"));
    }

    #[test]
    fn a_none_at_an_octane_xio_slot_holds_it() {
        let at = place(&[card("none", Some("xio10")), card("pci_shoehorn", None)], &fill(MachineProfile::OctaneIp30)).unwrap();
        assert_eq!(at[1].as_ref().map(|p| p.to_string()).as_deref(), Some("xio12"));
    }

    #[test]
    fn gio_cards_clash_like_any_other_slot() {
        let map = fill(MachineProfile::IndyIp24);
        let e = place(&[card("ultra64", Some("gio0")), card("test_device", Some("gio0"))], &map).unwrap_err();
        assert_eq!(e, "[[devices]] test_device at \"gio0\": gio0 is taken by the ultra64 there");
        let e = place(&[card("newport", Some("gio0")), card("ultra64", None)], &map).unwrap_err();
        assert!(e.starts_with("[[devices]] ultra64: no free slot for gio cards"), "{e}");
        let e = place(&[card("newport", Some("gio1"))], &map).unwrap_err();
        assert!(e.contains("gio1 does not take the newport"), "{e}");
        let e = place(&[card("virtio_serial", Some("gio1")), card("virtio_9p", Some("gio1"))], &map).unwrap_err();
        assert!(e.contains("gio1 is taken by the virtio_serial"), "{e}");
        let e = place(&[card("ultra64", None)], &fill(MachineProfile::OctaneIp30)).unwrap_err();
        assert!(e.contains("no free slot for gio cards"), "{e}");
    }

    #[test]
    fn the_node_machines_name_their_xio_slots() {
        use MachineProfile as P;
        let slots = |p, ats: &[&str]| {
            let map = fill(p);
            for (n, at) in ats.iter().enumerate() {
                assert_eq!(map.alias(&format!("io{}", n + 1)), Some(loc(at)), "{p:?} io{}", n + 1);
            }
            assert!(map.alias(&format!("io{}", ats.len() + 1)).is_none(), "{p:?}");
            map
        };
        let o2k = slots(P::Origin2000Ip27, &[
            "xio8", "xio12", "xio15", "xio11", "xio14", "xio13",
            "node1/xio14", "node1/xio11", "node1/xio15", "node1/xio12", "node1/xio8", "node1/xio13",
        ]);
        slots(P::Onyx2Ip27, &["xio15", "xio11", "xio14", "xio8", "xio13", "xio12"]);
        slots(P::Origin200Ip29, &[]);
        let e = place(&[card("pci_shoehorn", Some("io2"))], &o2k).unwrap_err();
        assert!(e.contains("xio12 does not take a pci_shoehorn"), "{e}");
    }

    #[test]
    fn a_virtio_card_with_no_slot_leaves_slot_0_to_the_cards_that_need_it() {
        let map = fill(MachineProfile::Indigo2Ip22);
        assert_eq!(place(&[card("virtio_serial", None), card("newport", Some("gio0"))], &map).unwrap(), [Some(loc("gio1")), Some(loc("gio0"))]);
        let two = place(&[card("virtio_9p", None), card("virtio_serial", None)], &map).unwrap();
        assert_eq!(two.iter().map(|at| at.as_ref().and_then(|a| a.gio_slot())).collect::<Vec<_>>(), [Some(1), Some(0)]);
    }

    /// virtio takes the extra slots in list order and never a real slot; a card
    /// goes into an extra slot only when it names it.
    #[test]
    fn virtio_goes_only_in_extra_rows_and_cards_only_where_named() {
        let map = fill(MachineProfile::OctaneIp30);
        let devs = [card("virtio_serial", None), card("virtio_9p", None), card("virtio_serial", None)];
        assert_eq!(placed(&devs, MachineProfile::OctaneIp30), ["xio15/pci0/7", "xio15/pci0/5", "xio15/pci0/6"]);
        let e = place(&[devs[0].clone(), devs[0].clone(), devs[0].clone(), devs[0].clone()], &map).unwrap_err();
        assert!(e.contains("no free slot for virtio devices"), "{e}");
        let e = place(&[card("virtio_serial", Some("pci_module/pci0/1"))], &map).unwrap_err();
        assert!(e.contains("has no slot"), "{e}");
        let cage = card("pci_cage", Some("shoebox"));
        let e = place(&[cage, card("virtio_serial", Some("xio13/pci0/1"))], &map).unwrap_err();
        assert!(e.contains("xio13/pci0/1 does not take a virtio_serial"), "{e}");
        assert_eq!(placed(&[card("pci_bridge", Some("xio15/pci0/6"))], MachineProfile::OctaneIp30), ["xio15/pci0/6"]);
        let e = place(&[card("pci_bridge", None)], &map).unwrap_err();
        assert!(e.contains("no free slot for pci cards"), "an unplaced card never takes an extra slot: {e}");
    }

    #[test]
    fn the_ibricks_loop_and_slots_are_named_slots() {
        let map = fill(MachineProfile::Origin3200Ip35);
        for (alias, at) in [("bus1-slot2", "xio15/pci0/2"), ("bus1-slot3", "xio15/pci0/3"), ("bus2-slot1", "xio14/pci0/1"), ("bus2-slot2", "xio14/pci0/2")] {
            assert_eq!(map.alias(alias), Some(loc(at)), "{alias}");
        }
        assert_eq!(map.row(&loc("xio15/pci0/1")).map(|r| r.kind), Some(MachineSlotKind::Fixed("qla2200")));
        // A disk goes on any loop ID, 0 to 125, and nowhere else; an unplaced one takes the first.
        assert_eq!(placed(&[auto(Some("xio15/pci0/1/loop125")), auto(None)], MachineProfile::Origin3200Ip35), ["xio15/pci0/1/loop125", "xio15/pci0/1/loop0"]);
        assert!(place(&[hdd("xio15/pci0/1/loop126", "a")], &map).unwrap_err().contains("no slot xio15/pci0/1/loop126"));
        let cd = ConfiguredDevice::new("xio15/pci0/1/loop3", DeviceModel::Scsi(crate::config::ScsiDeviceConfig { cdrom: true, kind_field: crate::config::ScsiKind::Cdrom, ..Default::default() }));
        assert!(place(&[cd], &map).unwrap_err().contains("does not take a cdrom"));
        let text = list_slots(&[hdd("xio15/pci0/1/loop3", "d.img")], &map).unwrap();
        for want in ["-- loop0-2 ", "-- loop3 ", "-- loop4-125 "] {
            assert!(text.lines().any(|l| l.contains(want)), "{want} in\n{text}");
        }
        assert!(text.lines().any(|l| l.contains("-- 2 (bus1-slot2)") && l.ends_with("takes: pci cards")), "{text}");
    }

    /// The card brings its loop with it, wherever it is placed, and a disk names the card.
    #[test]
    fn a_fibre_channel_card_brings_a_loop_of_its_own() {
        let devs = [
            dev("pci_cage", Some("cage"), Some("shoebox")),
            dev("qla2200", Some("fc"), Some("cage/pci0")),
            hdd("fc/loop9", "d.img"),
            auto(None),
        ];
        let got = placed(&devs, MachineProfile::OctaneIp30);
        assert_eq!(got, ["xio13", "xio13/pci0/1", "xio13/pci0/1/loop9", "xio15/pci0/0/t1"], "an unplaced disk keeps to the SCSI bus");
        let mut cfg = fill(MachineProfile::OctaneIp30).0;
        cfg.devices = devs.to_vec();
        let ids = DevicePlacement::new(&cfg).unwrap().loop_disks(Some(&loc("xio13/pci0/1")));
        assert_eq!(ids.iter().map(|d| d.0).collect::<Vec<_>>(), [9]);
        // Without the card there is no loop, and a second disk cannot take loop ID 9.
        assert!(place(&[hdd("fc/loop9", "d.img")], &fill(MachineProfile::OctaneIp30)).is_err());
        let both = [devs[0].clone(), devs[1].clone(), hdd("fc/loop9", "a"), hdd("xio13/pci0/1/loop9", "b")];
        assert!(place(&both, &fill(MachineProfile::OctaneIp30)).unwrap_err().contains("is taken by the hdd"));
    }

    #[test]
    fn names_follow_the_rule() {
        let slots = MachineProfile::OctaneIp30.slots();
        for good in ["boot", "disk-2", "my_cd", "scsi", "cage"] {
            check_name(good, "Octane", &slots).unwrap_or_else(|e| panic!("{good}: {e}"));
        }
        for hop in ["pci2", "xio15", "t1", "c0", "usb0", "node1", "hpc3", "gfx", "loop3", "7", "exp0"] {
            assert!(check_name(hop, "Octane", &slots).unwrap_err().contains("looks like a slot path step"), "{hop}");
        }
        for bad in ["Boot", "a b", "", "d.1"] {
            assert!(check_name(bad, "Octane", &slots).unwrap_err().contains("lowercase"), "{bad}");
        }
        assert!(check_name("scsi1", "Octane", &slots).unwrap_err().contains("shadows"));
    }

    /// The host pin that device `dev`'s interrupt pin `pin` reaches on a board's routing.
    fn host_pin(routing: &crate::pci::IntxRouting, dev: u8, pin: u8) -> Option<u8> {
        let (_, pins) = routing.intx.iter().find(|d| d.0 == dev)?;
        pins[usize::from(pin) - 1]
    }

    /// The device of an extra slot whose pin another part already drives: a built-in part's
    /// INTA or the SuperIO interrupt (a `BoardIrq` number). The RAD1 raises none.
    fn shared_pin(routing: &crate::pci::IntxRouting, table: &[(u8, MachineSlotKind, Option<&str>)], superio: Option<u8>) -> Option<u8> {
        use crate::pci::PCI_INTA;
        let superio = superio.and_then(|i| routing.board_irqs.get(usize::from(i)).copied());
        let driven = |pin: u8| {
            superio == Some(pin)
                || table.iter().any(|&(dev, ref kind, _)| {
                    let raises = match kind {
                        MachineSlotKind::Fixed(part) => *part != "rad1",
                        MachineSlotKind::ScsiBus { .. } => true,
                        _ => false,
                    };
                    raises && host_pin(routing, dev, PCI_INTA) == Some(pin)
                })
        };
        table.iter().find_map(|&(dev, ref kind, _)| match *kind {
            MachineSlotKind::Extra { pin } if host_pin(routing, dev, pin).is_some_and(driven) => Some(dev),
            _ => None,
        })
    }

    /// No extra slot shares an interrupt pin with a built-in part or the IOC3's SuperIO
    /// interrupt, or the card in it would be told of that part's interrupts.
    #[test]
    fn no_extra_slot_shares_a_pin_with_a_built_in_part() {
        use crate::dev::{bridge::PIN_WIRING, xio_pci::{CAGE_SLOTS, SHOEHORN_SLOTS}};
        use crate::{ip30_machine, ip53_machine};
        let superio = |pin: u8| Some(pin);
        for (name, routing, table, superio) in [
            ("Octane", &PIN_WIRING, ip30_machine::SYSTEM_SLOTS, superio(crate::dev::ioc3::IP30.superio_pin)),
            ("IO9 bus 0", &crate::dev::pic::PIC_ROUTING, ip53_machine::IO9_BUS0_SLOTS, None),
            ("IO9 bus 1", &crate::dev::pic::PIC_ROUTING, ip53_machine::IO9_BUS1_SLOTS, None),
            ("shoehorn", &PIN_WIRING, SHOEHORN_SLOTS, None),
            ("module", &PIN_WIRING, CAGE_SLOTS, None),
        ] {
            assert_eq!(shared_pin(routing, table, superio), None, "{name}");
        }
    }

    /// The graphics board holds its XIO port: an option board cannot take it, and automatic
    /// placement routes around it.
    #[test]
    fn an_option_board_cannot_take_the_graphics_port() {
        let mut cfg = MachineConfig::default();
        cfg.machine.profile = MachineProfile::OctaneIp30;
        cfg.devices = vec![dev("pci_shoehorn", None, Some("xio12"))];
        let e = DevicePlacement::new(&cfg).err().expect("refused");
        assert!(e.contains("xio12 is the graphics board's port, taken by the pci_shoehorn"), "{e}");
        cfg.devices = (0..4).map(|_| dev("pci_shoehorn", None, None)).collect();
        let e = DevicePlacement::new(&cfg).err().expect("refused");
        assert!(e.contains("no free slot for xio boards"), "{e}");
        cfg.devices.pop();
        let p = DevicePlacement::new(&cfg).ok().expect("placed");
        assert_eq!(p.graphics().map(|g| g.to_string()).as_deref(), Some("xio12"));
    }
}
