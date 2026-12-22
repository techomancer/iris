//! The keys older versions of iris wrote, each declared once in [`OLD_KEYS`]: read and turned into its current form, or
//! refused with what to write. `--scsiN`, `--cdromN` and the bare drive number live here too.

use super::*;
use crate::dev::ng1::vc2_timings::NewportResolution;
use crate::devices::{BoardConfig, ConfiguredDevice, DeviceModel, TestDeviceConfig};
use crate::topology::{slots_take, DeviceFamily, DevicePlacement};

/// The older `[ultra64]` section.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Ultra64Config {
    #[serde(default)]
    pub enabled: bool,
}

/// The older `slot` of `[virtio_serial]` and `[virtio_9p]`: a GIO expansion slot.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum VirtioGioSlot {
    Exp0,
    Exp1,
}

/// When a row's fold runs: as the file is read, once `--machine` has picked the machine (before `--device`), or once the
/// devices are placed.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum When {
    Load,
    Chosen,
    Placed,
}

type Taken = fn(&mut MachineConfig) -> Result<Vec<&'static str>, String>;

/// An older key, declared once: its translation and its error both come from the row.
pub(super) struct OldKey {
    when: When,
    how: How,
}

pub(super) enum How {
    /// A key moved into its current form, as a file writes it, which the run's warning names; true when the config had it.
    Fold(&'static str, fn(&mut MachineConfig) -> Result<bool, String>),
    /// Keys whose translations depend on each other: the fold returns the ones the config had.
    Group(&'static [&'static str], Taken),
    /// An unknown field in `sections` (none: anywhere) that iris does not translate; `instead` says what to write.
    Refuse { key: &'static str, sections: &'static [&'static str], instead: &'static str },
}

const fn fold(key: &'static str, when: When, f: fn(&mut MachineConfig) -> Result<bool, String>) -> OldKey {
    OldKey { when, how: How::Fold(key, f) }
}

const fn group(keys: &'static [&'static str], when: When, f: Taken) -> OldKey {
    OldKey { when, how: How::Group(keys, f) }
}

const fn refuse(key: &'static str, sections: &'static [&'static str], instead: &'static str) -> OldKey {
    OldKey { when: When::Load, how: How::Refuse { key, sections, instead } }
}

fn took<T>(old: Option<T>, f: impl FnOnce(T)) -> Result<bool, String> {
    Ok(old.map(f).is_some())
}

fn banks_from(c: &mut MachineConfig, kits: &[u32]) {
    if c.banks == default_banks() && !kits.is_empty() && kits.len() <= MAX_BANKS {
        c.banks = [0; MAX_BANKS];
        c.banks[..kits.len()].copy_from_slice(kits);
    }
}

/// A card flag as a `[[devices]]` entry at gio0, on a machine that has GIO slots; the flag stays set where it has none.
fn gio_card(c: &mut MachineConfig, on: bool, card: impl FnOnce(&mut MachineConfig) -> Result<DeviceModel, String>) -> Result<bool, String> {
    if !on || !slots_take(&c.machine.profile.slots(), DeviceFamily::Gio) {
        return Ok(false);
    }
    let card = card(c)?;
    c.devices.push(ConfiguredDevice::new("gio0", card));
    Ok(true)
}

/// A virtio flag as a `[[devices]]` entry in the GIO slot it named, else wherever the machine has a slot for it.
fn virtio_card(c: &mut MachineConfig, slot: Option<VirtioGioSlot>, card: DeviceModel) -> Result<bool, String> {
    let gio = slots_take(&c.machine.profile.slots(), DeviceFamily::Gio);
    let at = gio.then(|| if slot == Some(VirtioGioSlot::Exp0) { "gio0" } else { "gio1" }.to_string());
    c.devices.push(ConfiguredDevice { at, ..ConfiguredDevice::new("", card) });
    Ok(true)
}

/// Every key an older iris wrote and a current one still reads, or refuses with what to write instead.
pub(super) const OLD_KEYS: &[OldKey] = &[
    fold("scsi", When::Load, scsi_tables),
    fold("o2.prom", When::Load, |c| took(c.o2.prom.take(), |p| if c.prom == DEFAULT_PROM { c.prom = p })),
    fold("o2.flash", When::Load, |c| took(c.o2.flash.take(), |f| if c.nvram == DEFAULT_NVRAM { c.nvram = f })),
    fold("o2.ram_mb", When::Load, |c| {
        took(c.o2.ram_mb.take(), |mb| match crate::dev::crime_mem::kits_for(mb) {
            Ok(kits) => banks_from(c, &kits),
            Err(e) => eprintln!("iris: o2.ram_mb = {mb}: {e}; ignored"),
        })
    }),
    fold("o2.dimms", When::Load, |c| took(c.o2.dimms.take(), |kits| banks_from(c, &kits))),
    fold("o2.disks", When::Load, |c| {
        took((!c.o2.disks.is_empty()).then(|| std::mem::take(&mut c.o2.disks)), |disks| {
            for d in disks {
                let kind = if d.cdrom { ScsiKind::Cdrom } else { ScsiKind::Disk };
                let dev = ScsiDeviceConfig { path: d.path, cdrom: d.cdrom, kind_field: kind, overlay: d.overlay, ..Default::default() };
                c.devices.push(ConfiguredDevice::new(&format!("scsi{}/t{}", d.bus, d.id), DeviceModel::Scsi(dev)));
            }
        })
    }),
    fold("o2.serial_log", When::Load, |c| took(c.o2.serial_log.take(), |l| c.serial_log = c.serial_log.take().or(Some(l)))),
    fold("o2.graphics", When::Load, |c| took(c.o2.graphics.take(), |on| c.headless |= !on)),
    // CP0 Count runs at half the CPU clock.
    fold("o2.cpu_mhz", When::Load, |c| took(c.o2.cpu_mhz.take(), |mhz| c.clock.fixed_mhz = c.clock.fixed_mhz.or(Some(f64::from(mhz) / 2.0)))),
    fold("o2.forwards", When::Load, |c| took((!c.o2.forwards.is_empty()).then(|| std::mem::take(&mut c.o2.forwards)), |f| c.port_forward.extend(f))),
    group(&["graphics.board", "impact.gfx", "graphics.heads", "graphics.resolution", "graphics.flash"], When::Chosen, graphics),
    group(&["network.mode", "network.pcap_interface", "network.stream", "network.mac"], When::Chosen, network),
    fold("vino", When::Chosen, vino),
    fold("audio", When::Chosen, audio),
    fold("o2.net", When::Chosen, o2_net),
    fold("octane.graphics", When::Load, |c| match c.octane.graphics.take() {
        Some(old) => Err(format!("octane.graphics has moved: write the board as a [[devices]] entry (was \"{}\")", old.trim())),
        None => Ok(false),
    }),
    fold("ultra64", When::Placed, |c| {
        gio_card(c, c.ultra64.enabled, |c| {
            c.ultra64.enabled = false;
            Ok(DeviceModel::Ultra64)
        })
    }),
    fold("test_device", When::Placed, |c| {
        if c.test_device_run_config.is_some() && !c.test_device {
            return Err("test_device_run_config needs test_device".into());
        }
        gio_card(c, c.test_device, |c| {
            let run = TestDeviceConfig { dump: c.test_device_dump.take(), run_config: c.test_device_run_config.take() };
            run.run()?;
            c.test_device = false;
            Ok(DeviceModel::TestDevice(run))
        })
    }),
    fold("virtio_serial", When::Placed, |c| match c.virtio_serial.enabled {
        true => {
            let v = std::mem::take(&mut c.virtio_serial);
            virtio_card(c, v.slot, DeviceModel::VirtioSerial(v))
        }
        false => Ok(false),
    }),
    fold("virtio_9p", When::Placed, |c| match c.virtio_9p.enabled {
        true => {
            let v = std::mem::take(&mut c.virtio_9p);
            virtio_card(c, v.slot, DeviceModel::Virtio9p(v))
        }
        false => Ok(false),
    }),
    fold("serial_port_a", When::Placed, |c| {
        let end = c.serial_port_a.take().map(|p| format!("tcp:{p}"));
        serial_end(c, 'a', end)
    }),
    fold("serial_port_b", When::Placed, |c| {
        let end = c.serial_port_b.take().map(|p| format!("tcp:{p}"));
        serial_end(c, 'b', end)
    }),
    fold("o2.serial_port", When::Placed, |c| {
        let end = c.o2.serial_port.take().map(|p| format!("tcp:{p}"));
        serial_end(c, 'a', end)
    }),
    fold("serial_socket_a", When::Placed, |c| {
        let end = c.serial_socket_a.take().map(|p| format!("unix:{p}"));
        serial_end(c, 'a', end)
    }),
    fold("serial_socket_b", When::Placed, |c| {
        let end = c.serial_socket_b.take().map(|p| format!("unix:{p}"));
        serial_end(c, 'b', end)
    }),
    fold("serial_log_a", When::Placed, |c| {
        let end = c.serial_log_a.take().map(|p| format!("log:{p}"));
        serial_end(c, 'a', end)
    }),
    fold("serial_log_b", When::Placed, |c| {
        let end = c.serial_log_b.take().map(|p| format!("log:{p}"));
        serial_end(c, 'b', end)
    }),
    refuse("xio_board", &[], "a `pci_cage` or `pci_shoehorn` [[devices]] entry at the XIO slot"),
    refuse("nvme", &[], "an `nvme` [[devices]] entry"),
    refuse("fibre_channel", &[], "a `qla2200` [[devices]] entry, with its disks as `hdd` entries at CARD/loopN"),
    refuse("audio_card", &[], "an `ice1724` [[devices]] entry"),
    refuse("audio", &["fuel", "tezro", "origin3200", "onyx3000"], "an `ice1724` [[devices]] entry"),
    refuse("node", &["graphics"], "the `at` of the board's [[devices]] entry"),
    refuse("widget", &["graphics"], "the `at` of the board's [[devices]] entry"),
    refuse("bridge_slot", &[], "the `at` of the virtio [[devices]] entry"),
    refuse("control_port", &["o2", "machine"], "`ci = true` and iris-ci: the screen shots, keys and mouse it drove run over the CI socket now"),
    // The old names `ioc3_a`..`ioc4_d` are not mapped, and `ioc4_c` and `ioc4_d` have no port.
    refuse("console", &["fuel", "tezro", "origin3200", "onyx3000"], "`console = \"serial1\"`, `\"serial2\"` or `\"l1\"` under [machine]; the old values are not translated"),
    // The Tezro's IOC4 ports 2 and 3 have no connector, so no slot to attach an entry to.
    refuse("serial_port_c", &[], "nothing: the Tezro's case has two serial ports, serial1 and serial2"),
    refuse("serial_port_d", &[], "nothing: the Tezro's case has two serial ports, serial1 and serial2"),
];

/// Run each row's fold of `when`, noting the keys the config had.
pub(super) fn fold_all(cfg: &mut MachineConfig, when: When) -> Result<(), String> {
    for old in OLD_KEYS.iter().filter(|o| o.when == when) {
        match old.how {
            How::Fold(key, f) => {
                if f(cfg)? {
                    cfg.old_keys.push(key);
                }
            }
            How::Group(keys, f) => {
                let taken = f(cfg)?;
                debug_assert!(taken.iter().all(|k| keys.contains(k)), "{taken:?} not in {keys:?}");
                cfg.old_keys.extend(taken);
            }
            How::Refuse { .. } => {}
        }
    }
    Ok(())
}

impl MachineConfig {
    /// The one line a run says when it translated older keys, naming them.
    pub fn old_keys_warning(&self) -> Option<String> {
        (!self.old_keys.is_empty()).then(|| format!("iris: older config keys or options in use ({}), translated for this run; `--config-dump FILE` writes the new form", self.old_keys.join(", ")))
    }
}

/// An older serial key as an end of the `serial` entry at its channel's port (A listened on 8880, B on 8881). A socket or log
/// key was served beside the default listener, so a new entry starts with `tcp:` at the default.
fn serial_end(c: &mut MachineConfig, channel: char, end: Option<String>) -> Result<bool, String> {
    use crate::dev::serial_dev::{SerialDeviceConfig, SerialKind};
    let Some(end) = end else { return Ok(false) };
    let default = Some(if channel == 'a' { 8880 } else { 8881 });
    let (n, tcp) = crate::dev::serial_dev::ports(c.machine.profile).iter().find(|p| p.1 == default).map(|p| (p.0, p.1.unwrap_or(0))).ok_or_else(|| format!("{end}: this machine has no serial channel {channel}"))?;
    let at = format!("serial{n}");
    if end.starts_with("log:") && crate::dev::serial_dev::console(c)? == Some(n) {
        return Err(format!("{at} is the console here; its log is serial_log, not a {end} end"));
    }
    let entry = c.devices.iter_mut().find(|d| d.at.as_deref() == Some(&at) && matches!(d.device, DeviceModel::Serial(_)));
    match entry.map(|d| &mut d.device) {
        Some(DeviceModel::Serial(s)) if s.kind == SerialKind::Line => {
            if end.starts_with("tcp:") && s.tcp_port().is_some() {
                return Err(format!("{at} has a tcp end in its [[devices]] entry already, and the older key sets {end}"));
            }
            s.backend.push(end);
        }
        Some(DeviceModel::Serial(s)) => return Err(format!("{at} has a {} device, which takes no {end} end", s.kind.name())),
        _ => {
            let backend = if end.starts_with("tcp:") { vec![end] } else { vec![format!("tcp:{tcp}"), end] };
            c.devices.push(ConfiguredDevice::new(&at, DeviceModel::Serial(SerialDeviceConfig { kind: SerialKind::Line, backend, ..Default::default() })));
        }
    }
    Ok(true)
}

/// A parse error for a refused key, with what to write instead; any other error as it was.
pub(super) fn name_replacement(e: toml::de::Error, text: &str) -> toml::de::Error {
    let key = e.message().strip_prefix("unknown field `").and_then(|m| m.split('`').next());
    let section = || {
        let before = text.get(..e.span()?.start)?;
        let header = before.lines().rev().find_map(|l| l.trim().strip_prefix('['))?;
        header.trim_start_matches('[').split(']').next()
    };
    let refused = OLD_KEYS.iter().find_map(|o| match o.how {
        How::Refuse { key: k, sections, instead } if Some(k) == key && (sections.is_empty() || section().is_some_and(|s| sections.contains(&s))) => Some((k, instead)),
        _ => None,
    });
    match refused {
        Some((key, instead)) => <toml::de::Error as serde::de::Error>::custom(format!("{e}\n`{key}` is no longer read: write {instead}")),
        None => e,
    }
}

/// The board an older `[graphics] board` name stands for and its raster managers; the inner none is `none`.
fn old_board(name: &str) -> Option<Option<(GraphicsBoard, u8)>> {
    let k = name.trim().to_ascii_lowercase().replace(['_', '-'], ":");
    let k = k.strip_prefix("vpro:").unwrap_or(&k);
    let (k, rms) = match (k.strip_suffix(":2rm"), k) {
        (Some(k), _) => (k, 2),
        (_, "ir2x2") => ("ir2", 2),
        _ => (k.strip_suffix(":1rm").unwrap_or(k), 1),
    };
    let model = match k {
        "none" => return Some(None),
        "xl" => "newport",
        "gr2" | "gr2:xz" => "xz",
        "gr2:elan" => "elan",
        "gr2:extreme" => "extreme",
        "impact:solid" | "solid:impact" => "solid",
        "impact:high" | "high:impact" => "high",
        "impact:max" | "max:impact" | "maximum:impact" | "maximumimpact" => "max",
        "infinitereality2" => "ir2",
        "infinitereality3" => "ir3",
        k => k,
    };
    Some(Some((model.parse().ok()?, rms)))
}

/// The entry an old board name stands for: no `at` for a board, `graphics` for none.
fn board_entry(board: Option<(GraphicsBoard, u8)>, resolution: NewportResolution, flash: Option<String>) -> ConfiguredDevice {
    match board {
        Some((model, raster_managers)) => ConfiguredDevice { at: None, ..ConfiguredDevice::new("", DeviceModel::Board(BoardConfig { model, raster_managers, resolution, flash })) },
        None => ConfiguredDevice::new("graphics", DeviceModel::Empty),
    }
}

/// `--graphics BOARD` as the entry it stands for; the run's one line names the option.
pub(super) fn graphics_flag(cfg: &mut MachineConfig, name: &str) -> Result<ConfiguredDevice, String> {
    let board = old_board(name).ok_or_else(|| format!("--graphics \"{name}\" is not a graphics board"))?;
    if !cfg.old_keys.contains(&"--graphics") {
        cfg.old_keys.push("--graphics");
    }
    Ok(board_entry(board, NewportResolution::default(), None))
}

/// The older `[graphics]` board keys and `[impact] gfx` as `[[devices]]` entries, read against the machine the config has now.
fn graphics(cfg: &mut MachineConfig) -> Result<Vec<&'static str>, String> {
    let impact = cfg.impact.take().and_then(|i| i.gfx).filter(|g| ["solid", "high", "max"].contains(&g.to_ascii_lowercase().as_str()));
    let g = &mut cfg.graphics;
    let board_key = if g.board.is_none() && impact.is_some() { "impact.gfx" } else { "graphics.board" };
    let (board, heads, res, flash) = (g.board.take().or(impact), g.heads.take().filter(|&h| h != 1), g.resolution.take().filter(|r| !r.is_guest()), g.flash.take());
    let keys: Vec<&'static str> = [(board.is_some(), board_key), (heads.is_some(), "graphics.heads"), (res.is_some(), "graphics.resolution"), (flash.is_some(), "graphics.flash")]
        .into_iter().filter_map(|(set, key)| set.then_some(key)).collect();
    if keys.is_empty() {
        return Ok(keys);
    }
    if !matches!(heads, None | Some(2)) {
        return Err("graphics.heads must be 1 or 2".into());
    }
    // What the GUI wrote for every machine: the machine's own board, or a board for a machine with no slot, is no entry.
    let profile = cfg.machine.profile;
    let default = profile.default_board().map(|m| (m, 1));
    let named = board.as_deref().map(|b| old_board(b).ok_or_else(|| format!("[graphics] board \"{b}\" is not a graphics board"))).transpose()?;
    let want = named.unwrap_or(default);
    if want.is_none() && (res.is_some() || flash.is_some()) {
        return Err("[graphics] resolution and flash need a board".into());
    }
    if res.is_some() && want.map(|w| w.0) != Some(GraphicsBoard::Newport) {
        return Err("[graphics] resolution presets require a newport board".into());
    }
    let mut entries = Vec::new();
    if !profile.graphics_boards().is_empty() && (want != default || res.is_some() || flash.is_some()) {
        entries.push(board_entry(want, res.unwrap_or_default(), flash));
    }
    if heads.is_some() {
        entries.push(ConfiguredDevice::new("gio0", DeviceModel::Board(BoardConfig { resolution: res.unwrap_or_default(), ..Default::default() })));
    }
    cfg.devices.extend(entries);
    Ok(keys)
}

/// `o2.net = false` as an empty Ethernet port, unless the file already has an entry there.
fn o2_net(cfg: &mut MachineConfig) -> Result<bool, String> {
    let Some(on) = cfg.o2.net.take() else { return Ok(false) };
    if !on {
        if cfg.port_device("ethernet").is_some() {
            return Err("o2.net = false and the entry at ethernet both set the Ethernet's host end; keep one".into());
        }
        cfg.set_net(NetMode::Off, None);
    }
    Ok(true)
}

/// The older `[network]` host-end keys as the `net` entry at the Ethernet port. What iris-gui saved as defaults leaves no entry
/// and is dropped if one is there; any other key and an entry both set the host end, so the file is refused.
fn network(cfg: &mut MachineConfig) -> Result<Vec<&'static str>, String> {
    let n = &mut cfg.network;
    let (mode, iface, stream, mac) = (n.legacy_mode.take(), n.legacy_pcap_interface.take(), n.legacy_stream.take(), n.legacy_mac.take());
    let keys: Vec<&'static str> = [(mode.is_some(), "network.mode"), (iface.is_some(), "network.pcap_interface"), (stream.is_some(), "network.stream"), (mac.is_some(), "network.mac")]
        .into_iter().filter_map(|(set, key)| set.then_some(key)).collect();
    if keys.is_empty() {
        return Ok(keys);
    }
    let mode = mode.unwrap_or(NetMode::Nat);
    let arg = match mode {
        NetMode::Pcap => iface,
        NetMode::Stream => stream,
        _ => None,
    };
    let net = NetDevice::of(mode, arg.as_deref(), mac);
    if cfg.port_device("ethernet").is_some() {
        return if net == NetDevice::default() { Ok(Vec::new()) } else { Err(format!("{} and the entry at ethernet both set the Ethernet's host end; keep one", keys.join(", "))) };
    }
    cfg.set_net_end(net);
    Ok(keys)
}

/// `--net-mode` and `--pcap-interface` plug the Ethernet port over whatever the file set there; `--pcap-interface` alone means pcap.
pub(super) fn net_flags(cfg: &mut MachineConfig, mode: Option<NetMode>, iface: Option<&str>) {
    let (mode, flags) = match (mode, iface) {
        (None, None) => return,
        (m, i) => (m.unwrap_or(NetMode::Pcap), [m.map(|_| "--net-mode"), i.map(|_| "--pcap-interface")]),
    };
    let kept = cfg.net_end();
    let arg = iface.or_else(|| kept.end().ok().filter(|e| e.0 == mode).and_then(|e| e.1));
    cfg.set_net(mode, arg);
    for flag in flags.into_iter().flatten() {
        if !cfg.old_keys.contains(&flag) {
            cfg.old_keys.push(flag);
        }
    }
}

/// The older `[vino]` table as the `camera` entry at the Indy's video input. What iris-gui saved as defaults says nothing; a
/// source set where the machine has no video input is dropped, and one beside an entry there is refused.
fn vino(cfg: &mut MachineConfig) -> Result<bool, String> {
    let Some(vino) = cfg.legacy_vino.take() else { return Ok(false) };
    if vino == VinoConfig::default() {
        return Ok(false);
    }
    if !cfg.machine.profile.slots().iter().any(|s| s.aliases.iter().any(|a| a == "video")) {
        eprintln!("iris: [vino] is ignored: this machine has no video input");
        return Ok(false);
    }
    if cfg.port_device("video").is_some() {
        return Err("[vino] and the entry at video both set the camera; keep one".into());
    }
    cfg.set_vino(vino);
    Ok(true)
}

/// The older `[audio]` table as the `audio` entry at the sound port. What iris-gui saved as defaults says nothing; a table
/// where the machine has no sound port is dropped, and one beside an entry there is refused.
fn audio(cfg: &mut MachineConfig) -> Result<bool, String> {
    let Some(mut audio) = cfg.legacy_audio.take() else { return Ok(false) };
    // Before the comparison below: a file that set only the older buffer key
    // is a file that asked for something, not one left at its defaults.
    audio.fold_buffer_frames();
    if audio == AudioConfig::default() {
        return Ok(false);
    }
    let Some(at) = cfg.audio_port() else {
        eprintln!("iris: [audio] is ignored: this machine has no sound port");
        return Ok(false);
    };
    if cfg.port_device(&at).is_some() {
        return Err("[audio] and the entry at the sound port both set the host output; keep one".into());
    }
    cfg.set_audio(audio);
    Ok(true)
}

/// `--audio-host` sets the sound port's host over whatever the file set there.
pub(super) fn audio_flag(cfg: &mut MachineConfig, host: Option<AudioHost>) {
    if let Some(host) = host.filter(|_| cfg.audio_port().is_some()) {
        cfg.set_audio(AudioConfig { host, ..cfg.audio() });
        if !cfg.old_keys.contains(&"--audio-host") {
            cfg.old_keys.push("--audio-host");
        }
    }
}

/// A bare drive id (`16 * controller + id`), the only way older versions
/// named a drive to load or eject.
pub(crate) fn drive_number(spec: &str) -> Option<usize> {
    let n = spec.parse().ok()?;
    eprintln!("iris: drive id {n} is deprecated; name the drive by slot, such as scsi{}/t{}", n / 16, n % 16);
    Some(n)
}

/// The older `[scsi.N]` tables as `[[devices]]` entries at `scsiC/tN`.
fn scsi_tables(cfg: &mut MachineConfig) -> Result<bool, String> {
    let Some(tables) = cfg.legacy_scsi.take() else { return Ok(false) };
    let mut keys: Vec<(u8, toml::Table)> = Vec::new();
    for (key, t) in tables {
        let n = key.parse::<u8>().map_err(|_| format!("[scsi.{key}]: the key is not a SCSI id"))?;
        let toml::Value::Table(t) = t else { return Err(format!("[scsi.{key}] is not a table")) };
        keys.push((n, t));
    }
    keys.sort_by_key(|k| k.0);
    for (key, t) in keys {
        cfg.devices.push(scsi_table(key, t)?);
    }
    Ok(true)
}

/// One `[scsi.KEY]` table: keys 1-15 are ids on `controller` (default 0),
/// and 16 + id names controller 1 directly.
fn scsi_table(key: u8, mut t: toml::Table) -> Result<ConfiguredDevice, String> {
    let controller = match t.remove("controller") {
        None => 0,
        Some(toml::Value::Integer(c @ 0..=255)) => c as u8,
        Some(v) => return Err(format!("[scsi.{key}] controller = {v} is not a controller number")),
    };
    let (controller, id) = match key {
        16.. if controller != 0 && controller != key / 16 => {
            return Err(format!("[scsi.{key}]: the key already puts the target on controller {}; controller = {controller} contradicts it", key / 16))
        }
        16.. => (key / 16, key % 16),
        _ => (controller, key),
    };
    let mut dev: ScsiDeviceConfig = toml::Value::Table(t).try_into().map_err(|e: toml::de::Error| format!("[scsi.{key}]: {}", e.message()))?;
    dev.kind_field = dev.kind();
    dev.cdrom = dev.is_cdrom();
    Ok(ConfiguredDevice::new(&format!("scsi{controller}/t{id}"), DeviceModel::Scsi(dev)))
}

/// `--scsiN PATH` and `--cdromN ISO`: a disk at `scsi0/tN`, which replaces
/// the image of whatever is there once the machine is known.
pub(super) fn shorthand(cfg: &mut MachineConfig, id: u8, path: String, cdrom: bool, discs: Vec<String>) {
    let kind = if cdrom { ScsiKind::Cdrom } else { ScsiKind::Disk };
    let dev = ScsiDeviceConfig { path, cdrom, kind_field: kind, discs, ..Default::default() };
    if !cfg.old_keys.contains(&"--scsiN/--cdromN") {
        cfg.old_keys.push("--scsiN/--cdromN");
    }
    cfg.legacy_shorthands.push(ConfiguredDevice::new(&format!("scsi0/t{id}"), DeviceModel::Scsi(dev)));
}

/// Fold each shorthand into the device already at its slot (the image and changer list change, the rest stays), else add it.
pub(super) fn merge_shorthands(cfg: &mut MachineConfig) {
    for short in std::mem::take(&mut cfg.legacy_shorthands) {
        let placement = DevicePlacement::lenient(cfg, &cfg.devices);
        let mine = short.at.as_deref().and_then(|at| {
            let (alias, target) = at.split_once('/')?;
            Some(crate::topology::slot_alias(&placement.slots, alias)?.extend(&target.parse().ok()?))
        });
        let old = (0..cfg.devices.len()).find(|&i| placement.at(i).is_some() && placement.at(i) == mine.as_ref());
        match (&short.device, old) {
            (DeviceModel::Scsi(new), Some(i)) if cfg.devices[i].device.scsi().is_some() => {
                let d = cfg.devices[i].device.scsi_mut().expect("checked");
                d.path = new.path.clone();
                (d.cdrom, d.kind_field) = (new.cdrom, new.kind_field);
                if !new.discs.is_empty() {
                    d.discs = new.discs.clone();
                }
                cfg.devices[i].default = false;
            }
            _ => cfg.devices.push(short),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    fn places(cfg: &MachineConfig) -> Vec<String> {
        let p = DevicePlacement::new(cfg).unwrap();
        (0..cfg.devices.len()).filter_map(|i| Some(p.at(i)?.to_string())).collect()
    }

    /// `[scsi.17]` is id 1 on controller 1; `controller = 1` on a low key
    /// still works; a key that names a controller cannot be contradicted.
    #[test]
    fn scsi_tables_become_devices_at_their_controller_alias() {
        let cfg = MachineConfig::from_toml_str(r#"
            [machine]
            profile = "indigo2_ip22"
            [scsi.1]
            path = "internal.raw"
            [scsi.17]
            path = "external.raw"
            [scsi.4]
            path = "cd.iso"
            cdrom = true
            controller = 1
        "#).expect("parse");
        let at: Vec<_> = cfg.devices.iter().filter_map(|d| Some((d.at.clone()?, d.device.spec().name))).collect();
        assert_eq!(at, [("scsi0/t1".into(), "hdd"), ("scsi1/t4".into(), "cdrom"), ("scsi1/t1".into(), "hdd")]);
        assert_eq!(places(&cfg), ["hpc3/c0/t1", "hpc3/c1/t4", "hpc3/c1/t1"]);
        assert_eq!(cfg.disks().iter().map(|d| d.0).collect::<Vec<_>>(), [1, 17, 20]);
        let e = MachineConfig::from_toml_str("[scsi.18]\ncontroller = 2\npath = \"x\"").unwrap_err().to_string();
        assert!(e.contains("contradicts"), "{e}");
        let e = MachineConfig::from_toml_str("[scsi.4]\ncdrom = true\n[scsi.20]\ncdrom = true\n[machine]\nprofile = \"indigo2_ip22\"").unwrap();
        let mut both = e.clone();
        both.devices[0].at = Some("scsi1/t4".into());
        assert!(both.validate().unwrap_err().contains("hpc3/c1/t4 is taken"));
        assert!(e.validate().is_ok());
    }

    /// An older O2 config's `o2.disks` become devices, in place of the
    /// default disks, and are gone from the section afterwards.
    #[test]
    fn deprecated_o2_disks_fold_into_devices() {
        let cfg = MachineConfig::from_toml_str(r#"
            [machine]
            profile = "o2_ip32"
            [o2]
            disks = [ { id = 1, path = "sys.raw", overlay = true },
                      { id = 4, path = "cd.iso", cdrom = true, bus = 1 } ]
        "#).expect("parse");
        assert!(cfg.o2.disks.is_empty());
        assert_eq!(cfg.devices.len(), 2, "no default disks beside them");
        assert!(cfg.disk(1).unwrap().overlay);
        assert!(cfg.disk(20).unwrap().is_cdrom());
        assert_eq!(places(&cfg), ["pci0/1/t1", "pci0/2/t4"]);
        let s = toml::to_string_pretty(&cfg).expect("serialize");
        assert!(!s.contains("disks") && !s.contains("[scsi"), "older keys are never written back:\n{s}");
    }

    /// The machine is picked after the file is read, so a table follows it.
    #[test]
    fn a_scsi_table_lands_on_the_machine_the_command_line_picks() {
        let file = MachineConfig::from_toml_str("[scsi.1]\npath = \"root.raw\"\n").unwrap();
        let mut cfg = Cli::parse_from(["iris", "--machine", "indigo2_ip22"]).apply(file);
        cfg.resolve_slots().unwrap();
        assert_eq!(places(&cfg), ["hpc3/c0/t1"]);
    }

    /// `--cdrom4` loads its image into the CD-ROM the file has at target 4,
    /// keeping the drive's other settings.
    #[test]
    fn cdrom4_replaces_the_image_of_the_drive_at_target_4() {
        let file = MachineConfig::from_toml_str(r#"
            [[devices]]
            type = "cdrom"
            at = "hpc3/c0/t4"
            path = "first.iso"
            overlay = true
        "#).unwrap();
        let mut cfg = Cli::parse_from(["iris", "--cdrom4", "other.iso"]).apply(file);
        cfg.resolve_slots().unwrap();
        assert_eq!(cfg.devices.iter().filter(|d| d.device.scsi().is_some()).count(), 1);
        let cd = cfg.disk(4).unwrap();
        assert_eq!((cd.path.as_str(), cd.overlay, cd.is_cdrom()), ("other.iso", true, true));
        // With no drive there, it adds one.
        let mut cfg = Cli::parse_from(["iris", "--scsi2", "two.raw"]).apply(MachineConfig::from_toml_str("devices = []").unwrap());
        cfg.resolve_slots().unwrap();
        assert_eq!(places(&cfg), ["hpc3/c0/t2"]);
    }

    /// The keys that placement replaced are no longer read.
    #[test]
    fn the_dropped_keys_are_unknown_fields() {
        for (text, key) in [
            ("[[xio_board]]\nkind = \"pci-cage\"\n", "xio_board"),
            ("[nvme]\npath = \"d.img\"\n", "nvme"),
            ("[fibre_channel]\n", "fibre_channel"),
            ("[graphics]\nnode = 1\n", "node"),
            ("[graphics]\nwidget = 9\n", "widget"),
            ("[machine]\naudio_card = true\n", "audio_card"),
            ("[machine]\nprofile = \"tezro_ip53\"\n[tezro]\naudio = true\n", "audio"),
            ("[virtio_serial]\nenabled = true\nbridge_slot = 5\n", "bridge_slot"),
        ] {
            let e = MachineConfig::from_toml_str(text).err().map(|e| e.to_string()).unwrap_or_else(|| format!("{key} parsed"));
            assert!(e.contains("unknown field") && e.contains(key), "{key}: {e}");
            assert!(e.contains(&format!("`{key}` is no longer read: write ")) && e.contains("[[devices]]"), "{key}: the error says what replaces it:\n{e}");
        }
        // A key of the same name in another section is only a typo.
        for text in ["banana = 1", "[machine]\naudio = true\n", "[tezro]\nnode = 1\n"] {
            let e = MachineConfig::from_toml_str(text).unwrap_err().to_string();
            assert!(e.contains("unknown field") && !e.contains("no longer read"), "{text}: {e}");
        }
    }

    /// Each older serial key becomes an end of the `serial` entry at its channel's port (A is `serial2` on the Indy and `serial1`
    /// on the Octane and O2): a port key sets `tcp:`, a socket or log key joins the default listener.
    #[test]
    fn the_older_serial_keys_become_a_serial_entry_per_channel() {
        let ends = |text: &str, at: &str| -> Vec<String> {
            let cfg = MachineConfig::from_toml_str(text).unwrap().resolved().unwrap();
            cfg.devices.iter().find_map(|d| match (&d.device, d.at.as_deref()) {
                (DeviceModel::Serial(s), Some(a)) if a == at => Some(s.backend.clone()),
                _ => None,
            }).unwrap_or_default()
        };
        let all = "serial_port_a = 8890\nserial_socket_a = \"/run/a.sock\"\nserial_log_a = \"a.log\"\nserial_socket_b = \"/run/b.sock\"\n";
        assert_eq!(ends(all, "serial2"), ["tcp:8890", "unix:/run/a.sock", "log:a.log"]);
        assert_eq!(ends(all, "serial1"), ["tcp:8881", "unix:/run/b.sock"], "beside the default listener, not instead of it");
        let octane = "[machine]\nprofile = \"octane_ip30\"\n";
        assert_eq!(ends(&format!("serial_log_b = \"b.log\"\n{octane}"), "serial2"), ["tcp:8881", "log:b.log"]);
        assert_eq!(ends("[o2]\nserial_port = 2291\n[machine]\nprofile = \"o2_ip32\"\n", "serial1"), ["tcp:2291"]);
        let cfg = Cli::parse_from(["iris", "--serial-port-b", "9001"]).apply(MachineConfig::default()).resolved().unwrap();
        assert_eq!(cfg.old_keys, ["serial_port_b"]);
        // The console's log is `serial_log`, and a second `tcp:` end or a device on the port is a clash.
        let e = |text: &str| MachineConfig::from_toml_str(text).unwrap().resolved().unwrap_err();
        assert!(e("serial_log_b = \"x.log\"\n").contains("serial1 is the console"));
        assert!(e(&format!("serial_log_a = \"x.log\"\n{octane}")).contains("serial1 is the console"));
        assert!(e("serial_port_a = 1\n[[devices]]\ntype = \"serial\"\nat = \"serial2\"\nbackend = \"tcp:2\"\n").contains("tcp end"));
        assert!(e("serial_port_a = 1\n[[devices]]\ntype = \"hostserial\"\nat = \"serial2\"\npath = \"/dev/ttyUSB0\"\n").contains("takes no tcp:1 end"));
        // The Tezro's ports 2 and 3 have no slot, so those keys stay refused.
        let e = MachineConfig::from_toml_str("serial_port_c = 1\n").unwrap_err().to_string();
        assert!(e.contains("`serial_port_c` is no longer read: write nothing"), "{e}");
    }

    /// A front end that folds the flags when it reads a file sees the cards, and the run's own fold finds
    /// nothing left to add.
    #[test]
    fn folding_the_cards_twice_changes_nothing() {
        let mut cfg = MachineConfig::from_toml_str("[graphics]\nheads = 2\n[virtio_serial]\nenabled = true\n").unwrap();
        cfg.fold_cards().unwrap();
        let names = |c: &MachineConfig| c.devices.iter().map(|d| d.device.spec().name).collect::<Vec<_>>();
        let once = names(&cfg);
        assert!(once.contains(&"newport") && once.contains(&"virtio_serial"), "{once:?}");
        cfg.resolve_slots().unwrap();
        assert_eq!(names(&cfg), once);
    }

    /// A file with no disks gets the two defaults; one that names a disk gets
    /// exactly that one.
    #[test]
    fn default_disks_only_when_the_file_names_none() {
        let empty = MachineConfig::from_toml_str("").unwrap();
        assert_eq!(places(&empty), ["hpc3/c0/t1", "hpc3/c0/t4"]);
        assert!(empty.devices.iter().all(|d| d.default));
        let one = MachineConfig::from_toml_str("[[devices]]\ntype = \"hdd\"\nat = \"scsi0/t2\"\npath = \"mine.raw\"\n").unwrap();
        assert_eq!(places(&one), ["hpc3/c0/t2"]);
        assert!(MachineConfig::from_toml_str("[scsi]\n").unwrap().devices.iter().all(|d| d.device.scsi().is_none()), "an empty [scsi] is no disks");
        let text = toml::to_string(&MachineConfig { devices: vec![], ..MachineConfig::default() }).unwrap();
        assert!(MachineConfig::from_toml_str(&text).unwrap().devices.iter().all(|d| d.device.scsi().is_none()), "a machine saved with none reads back with none");
    }

    /// A file that names only cards still names its devices: the default disks do not come back, as
    /// they would for a saved machine whose disks were all removed.
    #[test]
    fn a_file_with_only_cards_gets_no_default_disks() {
        let card = "[machine]\nprofile = \"octane_ip30\"\n[[devices]]\ntype = \"nvme\"\npath = \"n.img\"\n";
        let cfg = MachineConfig::from_toml_str(card).unwrap();
        assert!(cfg.devices.iter().all(|d| d.device.scsi().is_none()), "no default disks beside the card");
        let text = toml::to_string(&MachineConfig { devices: cfg.devices.clone(), ..cfg }).unwrap();
        let back = MachineConfig::from_toml_str(&text).unwrap();
        assert!(back.devices.iter().all(|d| d.device.scsi().is_none()), "saved and read back:\n{text}");
        assert_eq!(back.devices.len(), 1);
    }

    fn slots(cfg: &MachineConfig) -> Vec<(String, &'static str)> {
        let p = DevicePlacement::new(cfg).unwrap();
        p.placed().filter(|(_, at)| at.gio_slot().is_some()).map(|(d, at)| (at.to_string(), d.device.spec().name)).collect()
    }

    /// The older flags put a card in the slot they named, on the Indy and on
    /// the Indigo2, and leave nothing behind to be written back.
    #[test]
    fn gio_flags_become_cards_in_their_slots() {
        for profile in ["indy_ip24", "indigo2_ip22"] {
            let cfg = MachineConfig::from_toml_str(&format!(
                "[machine]\nprofile = \"{profile}\"\n[ultra64]\nenabled = true\n[virtio_serial]\nenabled = true\n[[virtio_serial.port]]\nname = \"a\"\n"
            )).unwrap();
            let mut cfg = cfg;
            cfg.resolve_slots().unwrap();
            assert_eq!(slots(&cfg), [("gio0".into(), "ultra64"), ("gio1".into(), "virtio_serial")], "{profile}");
            assert!(!cfg.ultra64.enabled && cfg.virtio_serial.is_default());
            let Some(DeviceModel::VirtioSerial(v)) = cfg.devices.iter().map(|d| &d.device).find(|d| matches!(d, DeviceModel::VirtioSerial(_))) else { panic!("not virtio") };
            assert_eq!(v.ports[0].name.as_deref(), Some("a"), "the ports move with the card");
        }
        let mut cfg = MachineConfig::from_toml_str("[virtio_9p]\nenabled = true\nslot = \"exp0\"\npath = \"/x\"\n").unwrap();
        cfg.resolve_slots().unwrap();
        assert_eq!(slots(&cfg), [("gio0".into(), "virtio_9p")]);
    }

    #[test]
    fn two_flags_for_one_slot_are_a_slot_clash() {
        let mut cfg = MachineConfig::from_toml_str("test_device = true\n[ultra64]\nenabled = true\n").unwrap();
        let e = cfg.resolve_slots().unwrap_err();
        assert!(e.contains("test_device at \"gio0\": gio0 is taken by the ultra64"), "{e}");
        assert_eq!(cfg.validate().unwrap_err(), e);
        let mut cfg = MachineConfig::from_toml_str("test_device = true\n[graphics]\nheads = 2\n").unwrap();
        assert!(cfg.resolve_slots().unwrap_err().contains("gio0 is taken by the newport"));
        // `headless` leaves the second head where it is.
        let mut cfg = MachineConfig::from_toml_str("test_device = true\nheadless = true\n[graphics]\nheads = 2\n").unwrap();
        assert!(cfg.resolve_slots().unwrap_err().contains("gio0 is taken by the newport"));
    }

    fn boards(cfg: &MachineConfig) -> Vec<(String, GraphicsBoard, u8, bool)> {
        let board = |d: &ConfiguredDevice| match &d.device {
            DeviceModel::Board(b) => Some((d.device.spec().name.to_string(), b.model, b.raster_managers, d.at.is_some())),
            _ => None,
        };
        cfg.devices.iter().filter_map(board).collect()
    }

    /// Every `[graphics] board` spelling an older iris took, and `--graphics` with it, is the entry it always meant.
    #[test]
    fn every_old_board_spelling_translates_to_its_entry() {
        use GraphicsBoard as B;
        let table: &[(&[&str], &str, B, u8)] = &[
            (&["xz", "gr2", "gr2:xz", "gr2_xz", "gr2-xz"], "express", B::Xz, 1),
            (&["elan", "gr2:elan"], "express", B::Elan, 1),
            (&["extreme", "gr2:extreme", "gr2_extreme", "gr2-extreme"], "express", B::Extreme, 1),
            (&["solidimpact", "solid", "impact:solid", "solid_impact", "Solid-Impact"], "impact", B::SolidImpact, 1),
            (&["highimpact", "high", "impact:high", "high_impact"], "impact", B::HighImpact, 1),
            (&["maximpact", "max", "impact:max", "max_impact", "maximumimpact"], "impact", B::MaxImpact, 1),
            (&["v6", "vpro:v6", "vpro_v6"], "vpro", B::V6, 1),
            (&["v8", "vpro:v8"], "vpro", B::V8, 1),
            (&["v10", "vpro:v10"], "vpro", B::V10, 1),
            (&["v12", "vpro:v12", "vpro_v12"], "vpro", B::V12, 1),
            (&["ir2", "ir2:1rm", "ir2_1rm", "infinitereality2"], "kona", B::Ir2, 1),
            (&["ir2:2rm", "ir2_2rm", "ir2x2"], "kona", B::Ir2, 2),
            (&["ir2e"], "kona", B::Ir2e, 1),
            (&["ir2e:2rm"], "kona", B::Ir2e, 2),
            (&["ir3", "infinitereality3"], "kona", B::Ir3, 1),
        ];
        for (names, family, model, rms) in table {
            for name in *names {
                let text = format!("[machine]\nprofile = \"indigo2_ip22\"\n[graphics]\nboard = \"{name}\"\n");
                assert_eq!(boards(&MachineConfig::from_toml_str(&text).unwrap()), [(family.to_string(), *model, *rms, false)], "board = {name}");
                assert_eq!(boards(&Cli::parse_from(["iris", "--graphics", name]).apply(MachineConfig::default())), [(family.to_string(), *model, *rms, false)], "--graphics {name}");
            }
        }
        // The machine's own board is no entry, another machine's is one, and none empties the slot.
        for name in ["newport", "xl"] {
            assert!(boards(&MachineConfig::from_toml_str(&format!("[graphics]\nboard = \"{name}\"\n")).unwrap()).is_empty());
            let octane = format!("[machine]\nprofile = \"octane_ip30\"\n[graphics]\nboard = \"{name}\"\n");
            assert_eq!(boards(&MachineConfig::from_toml_str(&octane).unwrap())[0].1, B::Newport);
        }
        let none = MachineConfig::from_toml_str("[graphics]\nboard = \"none\"\n").unwrap();
        assert!(none.devices.iter().any(|d| matches!(d.device, DeviceModel::Empty) && d.at.as_deref() == Some("graphics")));
        assert!(MachineConfig::from_toml_str("[graphics]\nboard = \"v14\"\n").unwrap_err().to_string().contains("not a graphics board"));
    }

    /// The GUI's oldest saved format is JSON, and its migration loses the board if only a file's load translated it.
    #[test]
    fn a_saved_json_machine_keeps_its_older_graphics_keys() {
        let mut cfg: MachineConfig = serde_json::from_str(r#"{"machine":{"profile":"octane_ip30"},"graphics":{"board":"v12"}}"#).unwrap();
        cfg.fold_deprecated().unwrap();
        assert_eq!(boards(&cfg), [("vpro".to_string(), GraphicsBoard::V12, 1, false)]);
    }

    /// A `resolution` is Newport's, a lone `flash` needs a board, and `--machine` can change the machine the file's keys are read against.
    #[test]
    fn the_older_graphics_keys_are_read_against_the_final_machine() {
        let file = MachineConfig::parse_toml("[graphics]\nboard = \"newport\"\n").unwrap();
        let octane = Cli::parse_from(["iris", "--machine", "octane_ip30"]).apply(file.clone());
        assert_eq!(boards(&octane)[0].1, GraphicsBoard::Newport, "not the Octane's");
        assert!(boards(&Cli::parse_from(["iris"]).apply(file)).is_empty(), "the Indy's own board");
        for text in [
            "[graphics]\nresolution = \"1024x768\"\n[machine]\nprofile = \"octane_ip30\"\n",
            "[graphics]\nboard = \"solidimpact\"\nresolution = \"1024x768\"\n",
            "[graphics]\nboard = \"none\"\nflash = \"p.bin\"\n",
        ] {
            assert!(MachineConfig::from_toml_str(text).is_err(), "{text}");
        }
    }

    /// `--graphics` replaces the board the file placed, as `--device` does.
    #[test]
    fn the_graphics_flag_replaces_the_files_board() {
        let file = MachineConfig::from_toml_str("[machine]\nprofile = \"octane_ip30\"\n[graphics]\nboard = \"v8\"\n").unwrap();
        let cfg = Cli::parse_from(["iris", "--graphics", "v12"]).apply(file);
        assert_eq!(boards(&cfg), [("vpro".to_string(), GraphicsBoard::V12, 1, false)]);
    }

    #[test]
    fn the_graphics_flag_is_the_entry_a_device_argument_would_be() {
        let entry = |name: &str| toml::to_string(&graphics_flag(&mut MachineConfig::default(), name).unwrap()).unwrap();
        let arg = |arg: &str| toml::to_string(&ConfiguredDevice::from_arg(arg).unwrap()).unwrap();
        for (name, device) in [("vpro:v12", "vpro,model=v12"), ("ir2:2rm", "kona,model=ir2,raster_managers=2"), ("none", "none@graphics"), ("maximumimpact", "impact,model=max")] {
            assert_eq!(entry(name), arg(device), "{name}");
        }
        let mut cfg = MachineConfig::default();
        graphics_flag(&mut cfg, "xz").unwrap();
        assert_eq!(cfg.old_keys, ["--graphics"]);
    }

    /// `heads`, `resolution` and `flash` become the keys of the entries they stood for, and the run's one line names each key.
    #[test]
    fn the_older_graphics_keys_become_entries_and_are_named_once() {
        for (text, entry, keys) in [
            ("[graphics]\nboard = \"ir2:2rm\"\n", "[[devices]] type = \"kona\" model = \"ir2\" raster_managers = 2", vec!["graphics.board"]),
            ("[graphics]\nboard = \"v12\"\n", "[[devices]] type = \"vpro\" model = \"v12\"", vec!["graphics.board"]),
            ("[graphics]\nboard = \"none\"\n", "[[devices]] type = \"none\" at = \"graphics\"", vec!["graphics.board"]),
            ("[graphics]\nheads = 2\n", "[[devices]] type = \"newport\" at = \"gio0\"", vec!["graphics.heads"]),
            ("[graphics]\nresolution = \"1024x768\"\n", "[[devices]] type = \"newport\" resolution = \"1024x768\"", vec!["graphics.resolution"]),
            ("[impact]\ngfx = \"high\"\n", "[[devices]] type = \"impact\" model = \"high\"", vec!["impact.gfx"]),
            ("[impact]\ngfx = \"high\"\n[graphics]\nboard = \"v8\"\n", "[[devices]] type = \"vpro\" model = \"v8\"", vec!["graphics.board"]),
            ("[machine]\nprofile = \"onyx2_ip27\"\n[graphics]\nboard = \"ir2\"\nflash = \"p.bin\"\n", "[[devices]] type = \"kona\" flash = \"p.bin\" model = \"ir2\"", vec!["graphics.board", "graphics.flash"]),
        ] {
            let cfg = MachineConfig::from_toml_str(text).unwrap();
            let entries: Vec<_> = cfg.devices.iter().filter(|d| matches!(d.device, DeviceModel::Board(_) | DeviceModel::Empty)).map(|e| format!("[[devices]] {}", toml::to_string(e).unwrap().lines().collect::<Vec<_>>().join(" "))).collect();
            assert!(entries.iter().any(|e| e == entry), "{text}:\n{entries:?}");
            assert_eq!(cfg.old_keys, keys, "{text}");
            assert!(cfg.old_keys_warning().unwrap().contains(&keys.join(", ")), "{text}");
        }
        // The machine's own board is no entry, but the key is still an old one.
        let own = MachineConfig::from_toml_str("[graphics]\nboard = \"newport\"\nheads = 1\n").unwrap();
        assert!(boards(&own).is_empty() && own.old_keys == ["graphics.board"], "{:?}", own.old_keys);
        let defaults = "[graphics]\nheads = 1\nresolution = \"guest\"\n";
        let cfg = MachineConfig::from_toml_str(defaults).unwrap();
        assert!(cfg.devices.iter().all(|d| !matches!(d.device, DeviceModel::Board(_))) && cfg.old_keys.is_empty());
    }

    /// What the GUI wrote for every machine still loads: its own default board or a board for a machine with no slot is no
    /// entry, and `flash` alone belongs on the default board.
    #[test]
    fn the_guis_saved_boards_load_on_every_machine() {
        let load = |profile: &str, graphics: &str| MachineConfig::from_toml_str(&format!("[machine]\nprofile = \"{profile}\"\n[graphics]\n{graphics}")).unwrap();
        for (profile, board) in [("o2_ip32", "newport"), ("origin200_ip29", "none"), ("origin2000_ip27", "none"), ("origin3200_ip35", "none"), ("indy_ip24", "newport"), ("octane_ip30", "solidimpact")] {
            let cfg = load(profile, &format!("board = \"{board}\"\nheads = 1\nresolution = \"guest\"\n"));
            assert!(cfg.devices.iter().all(|d| !matches!(d.device, DeviceModel::Board(_) | DeviceModel::Empty)), "{profile}");
            DevicePlacement::new(&cfg).unwrap_or_else(|e| panic!("{profile}: {e}"));
        }
        let kona = load("onyx3000_ip35", "flash = \"p.bin\"\n").graphics_entry().unwrap();
        assert_eq!((kona.model, kona.flash.as_deref()), (GraphicsBoard::Ir3, Some("p.bin")));
        let cfg = MachineConfig::from_toml_str("[machine]\nprofile = \"onyx3000_ip35\"\nnodes = 1\n[graphics]\nboard = \"v12\"\n").unwrap();
        assert!(DevicePlacement::new(&cfg).map(drop).unwrap_err().contains("no free slot for a graphics board"));
        for name in ["xl", "gr2_xz", "vpro:v12", "impact:solid", "ir2x2", "maximumimpact"] {
            assert!(MachineConfig::from_toml_str(&format!("[graphics]\nboard = \"{name}\"\n")).is_ok(), "{name}");
        }
    }

    #[test]
    fn a_machine_without_gio_slots_refuses_a_second_head() {
        let octane = "[machine]\nprofile = \"octane_ip30\"\n";
        let mut cfg = MachineConfig::from_toml_str(&format!("{octane}[graphics]\nheads = 2\n")).unwrap();
        assert!(cfg.resolve_slots().unwrap_err().contains("has no slot gio0"));
        assert!(MachineConfig::from_toml_str("[graphics]\nheads = 3\n").unwrap_err().to_string().contains("heads must be 1 or 2"));
    }

    /// An Indigo2 config from before slots and devices: every key in it is translated, the run says so once and names
    /// them, and a dump of the result is the new form, which reads back with nothing to say.
    #[test]
    fn an_older_indigo2_config_translates_and_dumps_the_new_form() {
        let old = r#"
            [machine]
            profile = "indigo2_ip22"
            [graphics]
            heads = 2
            [impact]
            gfx = "max"
            [virtio_serial]
            enabled = true
            [scsi.1]
            path = "irix.raw"
            [scsi.20]
            path = "cd.iso"
            cdrom = true
        "#;
        let mut cfg = MachineConfig::from_toml_str(old).unwrap();
        cfg.fold_cards().unwrap();
        let cfg = cfg.resolved().unwrap();
        assert_eq!(cfg.old_keys, ["scsi", "impact.gfx", "graphics.heads", "virtio_serial"]);
        let line = cfg.old_keys_warning().unwrap();
        assert!(line.contains("scsi, impact.gfx, graphics.heads, virtio_serial") && line.contains("--config-dump FILE"), "{line}");
        let new = cfg.to_toml(Dump::Minimal).unwrap();
        for gone in ["[scsi", "[impact]", "[virtio_serial]", "heads"] {
            assert!(!new.contains(gone), "{gone} in\n{new}");
        }
        for want in ["type = \"impact\"", "model = \"max\"", "type = \"newport\"", "type = \"virtio_serial\"", "at = \"scsi1/t4\"", "type = \"cdrom\""] {
            assert!(new.contains(want), "{want} in\n{new}");
        }
        let again = MachineConfig::from_toml_str(&new).unwrap().resolved().unwrap();
        assert!(again.old_keys.is_empty() && again.old_keys_warning().is_none());
        assert_eq!(again.to_toml(Dump::Minimal).unwrap(), new);
    }

    /// The O2's own section and an Octane's section spell what `[machine]` and the shared keys now hold.
    #[test]
    fn an_older_o2_config_translates_its_section() {
        let cfg = MachineConfig::from_toml_str("[o2]\nram_mb = 256\ngraphics = false\nnet = false\ncpu_mhz = 200\n[machine]\nprofile = \"o2_ip32\"\n").unwrap();
        assert_eq!(cfg.old_keys, ["o2.ram_mb", "o2.graphics", "o2.cpu_mhz", "o2.net"]);
        let new = cfg.resolved().unwrap().to_toml(Dump::Minimal).unwrap();
        for want in ["headless = true", "type = \"none\"\nat = \"ethernet\"", "fixed_mhz = 100.0"] {
            assert!(new.contains(want), "{want} in\n{new}");
        }
        assert!(!new.contains("[o2]"), "{new}");
        let e = MachineConfig::from_toml_str("[octane]\ngraphics = \"maximpact\"").unwrap_err().to_string();
        assert!(e.contains("octane.graphics has moved") && e.contains("[[devices]]") && e.contains("maximpact"), "{e}");
    }

    #[test]
    fn the_older_vino_table_makes_the_camera_entry() {
        let old = MachineConfig::from_toml_str("[vino]\nsource = \"camera\"\nstandard = \"pal\"\ncamera_index = 1\n").unwrap();
        assert_eq!(old.vino(), VinoConfig { source: VinoSource::Camera, standard: VinoStandard::Pal, camera_index: 1, ..Default::default() });
        assert_eq!(old.old_keys, ["vino"]);
        assert!(MachineConfig::from_toml_str("[vino]\nsource = \"off\"\n").unwrap().devices.iter().all(|d| d.device.spec().name != "camera"));
        assert!(!toml::to_string_pretty(&old.for_writing()).unwrap().contains("[vino]"), "saved in the new form");
        assert!(MachineConfig::from_toml_str("[vino]\nsource = \"off\"\n").unwrap().old_keys.is_empty(), "a default table says nothing");
        let e = MachineConfig::from_toml_str("[vino]\nsource = \"black\"\n[[devices]]\ntype = \"camera\"\nat = \"video\"\nbackend = \"test_pattern\"\n").unwrap_err().to_string();
        assert!(e.contains("keep one"), "{e}");
    }

    #[test]
    fn the_older_audio_table_and_flag_make_the_audio_entry() {
        let old = MachineConfig::from_toml_str("[audio]\nhost = \"pulse\"\nlatency_ms = 15\n").unwrap();
        assert_eq!((old.audio().host, old.audio().latency_ms), (AudioHost::Pulse, Some(15)));
        assert_eq!(old.old_keys, ["audio"]);
        assert!(!toml::to_string_pretty(&old.for_writing()).unwrap().contains("[audio]"), "saved in the new form");
        let default = MachineConfig::from_toml_str("[audio]\nhost = \"default\"\nprebuf_ms = 20\n").unwrap();
        assert!(default.devices.iter().all(|d| d.device.spec().name != "audio"), "the default says nothing");
        let cli = Cli::parse_from(["iris", "--audio-host", "null"]);
        assert_eq!(cli.apply(MachineConfig::default()).audio().host, AudioHost::Null);
        let entry = "[[devices]]\ntype = \"audio\"\nat = \"audio\"\nbackend = \"pulse\"\n";
        let file = MachineConfig::from_toml_str(entry).unwrap();
        assert_eq!(Cli::parse_from(["iris", "--audio-host", "null"]).apply(file).audio().host, AudioHost::Null);
        let e = MachineConfig::from_toml_str(&format!("[audio]\nhost = \"null\"\n{entry}")).unwrap_err().to_string();
        assert!(e.contains("keep one"), "{e}");
        assert!(MachineConfig::from_toml_str(&format!("[audio]\nhost = \"default\"\n{entry}")).unwrap().old_keys.is_empty());
    }

    #[test]
    fn the_older_network_keys_and_flags_make_the_net_entry() {
        let text = "[network]\nmode = \"pcap\"\npcap_interface = \"eth0\"\nmac = \"08:00:69:aa:bb:cc\"\n";
        let old = MachineConfig::from_toml_str(text).unwrap();
        assert_eq!(old.net_end(), NetDevice { backend: "pcap:eth0".into(), mac: Some("08:00:69:aa:bb:cc".into()) });
        assert_eq!(old.old_keys, ["network.mode", "network.pcap_interface", "network.mac"]);
        assert!(!toml::to_string_pretty(&old.for_writing()).unwrap().contains("pcap_interface"), "saved in the new form");
        assert!(MachineConfig::from_toml_str("[network]\nmode = \"nat\"\n").unwrap().devices.iter().all(|d| d.device.spec().name != "net"), "the default says nothing");
        let cli = Cli::parse_from(["iris", "--pcap-interface", "eth1"]);
        assert_eq!(cli.apply(MachineConfig::default()).net_end().backend, "pcap:eth1");
        let cli = Cli::parse_from(["iris", "--net-mode", "off"]);
        assert_eq!(cli.apply(MachineConfig::default()).network().mode, NetMode::Off);
    }

    /// A flag beats the file's entry, and an older key that is not the default clashes with one rather than being dropped.
    #[test]
    fn a_net_flag_beats_the_entry_and_an_older_key_clashes_with_it() {
        let entry = "[[devices]]\ntype = \"net\"\nat = \"ethernet\"\nbackend = \"nat\"\n";
        let file = || MachineConfig::from_toml_str(entry).unwrap();
        assert_eq!(Cli::parse_from(["iris", "--net-mode", "off"]).apply(file()).net_end().end().unwrap().0, NetMode::Off);
        assert_eq!(Cli::parse_from(["iris", "--pcap-interface", "eth1"]).apply(file()).net_end().backend, "pcap:eth1");
        assert!(MachineConfig::from_toml_str(&format!("[network]\nmode = \"nat\"\n{entry}")).unwrap().old_keys.is_empty(), "a default table says nothing");
        for text in [format!("[network]\nmode = \"off\"\n{entry}"), format!("[o2]\nnet = false\n[machine]\nprofile = \"o2_ip32\"\n{entry}")] {
            let e = MachineConfig::from_toml_str(&text).unwrap_err().to_string();
            assert!(e.contains("keep one"), "{e}");
        }
    }
}
