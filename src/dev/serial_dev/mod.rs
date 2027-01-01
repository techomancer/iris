//! What a config puts on a guest serial port with a `[[devices]]` entry at `serialN`, the number printed on the
//! machine's case: `serial`, the port's TCP, Unix socket and log ends, which a port with no entry gets as its default
//! listener, or `hostserial`, `midi_synth` and `midi_raw` in place of them. Each is a [`SerialBackend`].
//!
//! `hostserial` is a host serial port ([`host_tty`]) that follows the guest's rate, framing and modem lines, so a
//! real device behaves as it would on the machine's own connector.
//! `midi_synth` plays on a SoundFont synth ([`midi`]); `midi_raw` passes the
//! bytes to a host MIDI port. `spaceball` is a Spaceball 5000 FLX made from a
//! host 6DOF device ([`magellan`], [`hid6dof`]). A tablet made from host input
//! events comes later; see `clanker/plans/serial-peripherals.md`.

#[cfg(target_os = "macos")]
pub mod core_midi;
pub mod hid6dof;
pub mod host_tty;
pub mod magellan;
pub mod midi;
#[cfg(target_os = "macos")]
pub mod midi_port;
pub mod spnav;

use std::sync::Arc;

/// The `serdev.*` trace points.
pub const EVENTS: &[&str] = crate::devlog::events::SERDEV;
pub(crate) const EV_TTY: u32 = crate::devlog::event(EVENTS, "tty");
pub(crate) const EV_SPACEBALL: u32 = crate::devlog::event(EVENTS, "spaceball");
pub(crate) const EV_6DOF: u32 = crate::devlog::event(EVENTS, "6dof");

use serde::{Deserialize, Serialize};

use crate::config::MachineConfig;
use crate::dev::serial_host::{ends, null_serial_backend, End, open_line, open_log, CiSerialBackend, Console, ConsoleKeys, SerialBackend, TeeBackend, TypedBackend};
use crate::dev::serial_log::SerialLog;
use crate::devices::DeviceModel;
use crate::topology::DevicePlacement;

/// Which serial device a `[[devices]]` entry is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SerialKind {
    /// The port's host ends: TCP, Unix sockets and logs.
    Line,
    /// A host serial port, passed through.
    #[default]
    HostSerial,
    /// The SoundFont synth.
    MidiSynth,
    /// A host MIDI port: a raw MIDI device, or a serial port with a MIDI interface.
    MidiRaw,
    /// A Spaceball 5000 FLX made from a host 6DOF device.
    Spaceball,
}

impl SerialKind {
    pub fn name(self) -> &'static str {
        match self {
            SerialKind::Line => "serial",
            SerialKind::HostSerial => "hostserial",
            SerialKind::MidiSynth => "midi_synth",
            SerialKind::MidiRaw => "midi_raw",
            SerialKind::Spaceball => "spaceball",
        }
    }

    pub fn from_name(name: &str) -> Option<SerialKind> {
        [SerialKind::Line, SerialKind::HostSerial, SerialKind::MidiSynth, SerialKind::MidiRaw, SerialKind::Spaceball].into_iter().find(|k| k.name() == name)
    }
}

/// A MIDI port's two sockets, as the guest sees them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MidiSide {
    In,
    Out,
}

/// What a `midi_raw` has on its MIDI In or its MIDI Out through CoreMIDI, as its `path` and `output` say it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MidiPlug {
    /// `off`
    Off,
    /// `coremidi`: a port of IRIS's own, which other programs play to or hear.
    Own,
    /// `coremidi:NAME`: the device, bus or other program's port of that name, now or when it comes.
    Device(String),
}

impl MidiPlug {
    /// None for a path that is not CoreMIDI's.
    pub fn parse(text: &str) -> Option<MidiPlug> {
        if text == "off" {
            return Some(MidiPlug::Off);
        }
        let rest = text.strip_prefix("coremidi")?;
        match rest.strip_prefix(':').map(str::trim) {
            Some("") => Some(MidiPlug::Own),
            Some(name) => Some(MidiPlug::Device(name.into())),
            None => rest.is_empty().then_some(MidiPlug::Own),
        }
    }
}

impl std::fmt::Display for MidiPlug {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MidiPlug::Off => f.write_str("off"),
            MidiPlug::Own => f.write_str("coremidi"),
            MidiPlug::Device(name) => write!(f, "coremidi:{name}"),
        }
    }
}

/// A serial device's options. `path` is the host end: the serial port for
/// `hostserial`, the SoundFont for `midi_synth`, the MIDI port for `midi_raw`,
/// and for `spaceball` the host 6DOF device (empty for the first one found,
/// `spacenavd` or `spacenavd:SOCKET` for the one spacenavd reports).
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct SerialDeviceConfig {
    #[serde(skip)]
    pub kind: SerialKind,
    #[serde(default)]
    pub path: String,
    /// `midi_raw` on macOS: where MIDI Out goes, if not to `path` as well: as `path`, or `off`. `path` can be `off` too then.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<String>,
    /// `serial`: the host ends, one string or a list: `tcp:PORT`, `unix:PATH` or `log:PATH`. None leaves the port unplugged.
    /// `midi_synth`: the host audio it plays to, as an `audio` entry's `backend`; none is the host's default.
    #[serde(default, deserialize_with = "crate::backend::list", skip_serializing_if = "Vec::is_empty")]
    pub backend: Vec<String>,
    /// `midi_synth`: how loud it plays, times the synth's own level (1.0),
    /// which leaves room for many voices; the host mix clips above full scale.
    /// `spaceball`: how far the cap goes for the guest, times a real device's range.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gain: Option<f32>,
    /// `spaceball`: the host axes behind the Spaceball's Tx, Ty, Tz, Rx, Ry, Rz, each `x`, `y`, `z`, `rx`, `ry` or
    /// `rz`, `-` to negate.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub axes: Option<Vec<String>>,
    /// `spaceball`: the host button behind each Spaceball key, in key order (0 for none).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub buttons: Option<Vec<u8>>,
}

impl SerialDeviceConfig {
    /// The first TCP port a `serial` entry listens on.
    pub fn tcp_port(&self) -> Option<u16> {
        ends(&self.backend).ok()?.into_iter().find_map(|e| if let End::Tcp(p) = e { Some(p) } else { None })
    }

    /// The value of the entry's first `kind:` end (`unix` or `log`).
    pub fn end(&self, kind: &str) -> Option<&str> {
        self.backend.iter().find_map(|b| b.strip_prefix(kind)?.strip_prefix(':'))
    }

    /// Replace the entry's `kind:` end with `value`; none drops it.
    pub fn set_end(&mut self, kind: &str, value: Option<&str>) {
        self.backend.retain(|b| b.strip_prefix(kind).and_then(|r| r.strip_prefix(':')).is_none());
        self.backend.extend(value.map(|v| format!("{kind}:{v}")));
    }

    /// Listen on `port` instead, keeping the entry's other ends; none drops the listener.
    pub fn set_tcp_port(&mut self, port: Option<u16>) {
        self.backend.retain(|b| !b.starts_with("tcp:"));
        self.backend.extend(port.map(|p| format!("tcp:{p}")));
    }

    /// The host output a `midi_synth` plays to.
    pub fn synth_output(&self) -> Result<crate::config::AudioConfig, String> {
        match self.backend.as_slice() {
            [] => Ok(Default::default()),
            [b] => crate::config::AudioDevice { backend: b.clone(), ..Default::default() }.config(),
            _ => Err("midi_synth takes one backend".into()),
        }
    }

    /// What a `midi_raw` has on its MIDI In and its MIDI Out through CoreMIDI; none for another device or a raw port.
    pub fn midi_plugs(&self) -> Option<[MidiPlug; 2]> {
        let input = MidiPlug::parse(&self.path).filter(|_| self.kind == SerialKind::MidiRaw)?;
        let output = self.output.as_deref().map_or(Some(input.clone()), MidiPlug::parse)?;
        Some([input, output])
    }

    /// The `midi_raw` entry for `plugs`.
    pub fn midi_raw([input, output]: [MidiPlug; 2]) -> Self {
        let out = (output != input).then(|| output.to_string());
        Self { kind: SerialKind::MidiRaw, path: input.to_string(), output: out, ..Default::default() }
    }

    /// How a `spaceball` makes the host device into the Spaceball.
    pub fn spaceball_mapping(&self) -> Result<magellan::Mapping, String> {
        let mut m = match &self.axes {
            Some(a) => magellan::Mapping::from_names(a)?,
            None if spnav::socket(&self.path).is_some() => magellan::Mapping::spacenavd(),
            None => magellan::Mapping::usb(),
        };
        if let Some(b) = &self.buttons {
            m.set_buttons(b)?;
        }
        m.gain = self.gain.unwrap_or(1.0);
        Ok(m)
    }

    pub fn check(&self) -> Result<(), String> {
        if self.gain.is_some_and(|g| !(0.0..=16.0).contains(&g)) {
            return Err("gain is from 0 to 16".into());
        }
        let needs = match self.kind {
            SerialKind::Line => return ends(&self.backend).map(drop),
            SerialKind::Spaceball => return self.spaceball_mapping().map(drop),
            SerialKind::HostSerial => "needs a path: a host serial port such as /dev/ttyUSB0",
            SerialKind::MidiSynth => "needs a path: a General MIDI SoundFont (.sf2)",
            SerialKind::MidiRaw => "needs a path: a host MIDI port such as /dev/snd/midiC1D0, a serial port, or on macOS \"coremidi\" or \"coremidi:DEVICE\"",
        };
        if self.path.is_empty() {
            return Err(needs.into());
        }
        if self.kind == SerialKind::MidiSynth {
            self.synth_output()?;
        }
        match self.midi_plugs() {
            Some([MidiPlug::Off, MidiPlug::Off]) => Err("has neither a MIDI In nor a MIDI Out".into()),
            Some(_) if !cfg!(target_os = "macos") => Err(format!("{}: CoreMIDI is on macOS only; name a raw MIDI port such as /dev/snd/midiC1D0", self.path)),
            None if self.output.is_some() => Err("output is for CoreMIDI: \"coremidi\", \"coremidi:DEVICE\" or \"off\", and so is path then".into()),
            _ => Ok(()),
        }
    }
}

/// The serial entries of a config that have a port, with the port's default listener: (case number, the entry,
/// whether it is the port's default).
fn placed(cfg: &MachineConfig) -> Vec<(u8, SerialDeviceConfig, bool)> {
    let p = DevicePlacement::lenient(cfg, &cfg.devices);
    p.placed().filter_map(|(d, at)| match &d.device {
        DeviceModel::Serial(s) => Some((at.serial_port()?, s.clone(), d.default)),
        _ => None,
    }).collect()
}

/// Each serial device names its port: left to choose, it would take the console. Which ports exist and that each
/// takes one device, placement checks.
pub fn validate(cfg: &MachineConfig) -> Result<(), String> {
    console(cfg)?;
    for d in &cfg.devices {
        let DeviceModel::Serial(s) = &d.device else { continue };
        if d.at.is_none() {
            let names: Vec<String> = ports(cfg.machine.profile).iter().map(|p| format!("\"serial{}\"", p.0)).collect();
            return Err(format!("[[devices]] {} needs an at: this machine's serial ports are {}", s.kind.name(), names.join(", ")));
        }
        s.check().map_err(|e| format!("[[devices]] {}: {e}", s.kind.name()))?;
    }
    Ok(())
}

/// The names `machine.console` takes, the machine's own console first: `l1` where it has one, then its serial ports.
pub fn consoles(profile: crate::config::MachineProfile) -> Vec<String> {
    let l1 = matches!(profile, crate::config::MachineProfile::FuelIp34 | crate::config::MachineProfile::TezroIp53 | crate::config::MachineProfile::Origin3200Ip35 | crate::config::MachineProfile::Onyx3000Ip35);
    l1.then(|| "l1".to_string()).into_iter().chain(ports(profile).iter().map(|p| format!("serial{}", p.0))).collect()
}

/// The serial port that serves CI and `serial_log`: `machine.console` (`serialN`, or `l1` on a machine with an L1
/// console, which is not a serial port), else the machine's own. `None` is the L1.
pub fn console(cfg: &MachineConfig) -> Result<Option<u8>, String> {
    let profile = cfg.machine.profile;
    let names = consoles(profile);
    let Some(name) = cfg.machine.console.as_deref() else { return Ok(names[0].strip_prefix("serial").and_then(|n| n.parse().ok())) };
    if !names.iter().any(|n| n == name) {
        return Err(format!("machine.console \"{name}\" is not a console of the {}: write {}", crate::topology::machine_name(profile), names.join(", ")));
    }
    Ok(name.strip_prefix("serial").and_then(|n| n.parse().ok()))
}

/// The TCP port of the console on 127.0.0.1, for a front end to connect to.
pub fn console_port(cfg: &MachineConfig) -> Option<u16> {
    use crate::config::MachineProfile as P;
    match console(cfg).ok()? {
        None => match cfg.machine.profile {
            P::FuelIp34 => Some(cfg.fuel.l1_port.unwrap_or(8882)),
            P::TezroIp53 => Some(cfg.tezro.l1_port.unwrap_or(8882)),
            _ => Some(cfg.ip35_section().l1_port.unwrap_or(8882)),
        },
        Some(n) => {
            placed(cfg).into_iter().find(|p| p.0 == n)?.1.tcp_port()
        }
    }
}

/// The host end of serial port `n` of machine `tag`, `board` being the chip's name for it: the entry placed there, or
/// the default listener. The console also takes `ci`, `log` (`serial_log`, opened here if the caller has none) and `keys`.
pub fn connect(cfg: &MachineConfig, tag: &str, board: &str, n: u8, ci: Option<&Arc<CiSerialBackend>>, log: Option<&Arc<SerialLog>>, keys: Option<&Arc<ConsoleKeys>>) -> Result<Arc<dyn SerialBackend>, String> {
    let label = format!("{tag} serial{n}");
    #[cfg(target_os = "macos")]
    if let Some((_, plugs)) = cfg.midi_port().filter(|p| p.0 == n) {
        return Ok(crate::dev::serial_map::mapped(board, Some(n), false, cfg, midi_port::MidiPort::open(cfg, &label, n, plugs)?));
    }
    let console = (console(cfg)? == Some(n)).then(|| Console { ci: ci.filter(|_| cfg.ci), log: log.cloned().or_else(|| open_log(cfg, &label)) });
    let is_console = console.is_some();
    let backend = match placed(cfg).into_iter().find(|p| p.0 == n) {
        Some((_, d, default)) if d.kind == SerialKind::Line => open_line(cfg, &label, &ends(&d.backend)?, default, console),
        Some((_, d, _)) => {
            let b = open(n, &d, cfg)?;
            match console {
                Some(c) => {
                    log::warn!("{label} is the console port; the console now goes to the {}", d.kind.name());
                    match c.log {
                        Some(l) => Arc::new(TeeBackend::new(b, l)),
                        None => b,
                    }
                }
                None => b,
            }
        }
        None => null_serial_backend(),
    };
    let backend = match keys.filter(|_| is_console) {
        Some(keys) => Arc::new(TypedBackend::new(backend, keys.clone())),
        None => backend,
    };
    Ok(crate::dev::serial_map::mapped(board, Some(n), is_console, cfg, backend))
}

/// Wire a board with an L1 console: the L1 (TCP on 8882 unless `l1` sets one, and its log) into `set[0]`, the I/O chip's
/// two ports into the others. Returns the CI console under `--ci`, and what types on the console.
pub fn connect_l1_board(cfg: &MachineConfig, tag: &str, chip: [&str; 2], l1: (Option<u16>, Option<&str>), set: [&dyn Fn(Arc<dyn SerialBackend>); 3]) -> Result<(Option<Arc<CiSerialBackend>>, Arc<ConsoleKeys>), String> {
    let ci = cfg.ci.then(|| Arc::new(CiSerialBackend::new()));
    let keys = Arc::new(ConsoleKeys::default());
    let label = format!("{tag} L1");
    let console = console(cfg)?.is_none().then(|| Console { ci: ci.as_ref(), log: open_log(cfg, &label) });
    let mut ends = vec![End::Tcp(l1.0.unwrap_or(8882))];
    ends.extend(l1.1.filter(|_| console.is_none()).map(|log| End::Log(log.into())));
    let is_console = console.is_some();
    let mut line = open_line(cfg, &label, &ends, l1.0.is_none(), console);
    if is_console {
        line = Arc::new(TypedBackend::new(line, keys.clone()));
    }
    set[0](crate::dev::serial_map::mapped("L1", None, is_console, cfg, line));
    for ((n, _), (board, set)) in ports(cfg.machine.profile).iter().zip(chip.into_iter().zip(&set[1..])) {
        set(connect(cfg, tag, board, *n, ci.as_ref(), None, Some(&keys))?);
    }
    Ok((ci, keys))
}

/// The device `d` on serial port `n`. An error means its host end could not be opened.
fn open(n: u8, d: &SerialDeviceConfig, cfg: &MachineConfig) -> Result<Arc<dyn SerialBackend>, String> {
    let (name, path) = (d.kind.name(), d.path.as_str());
    #[cfg(target_os = "macos")]
    if let Some(plugs) = d.midi_plugs() {
        return core_midi::CoreMidi::open(&plugs)
            .map(|m| {
                log::info!("serial{n}: midi_raw, {}", m.describe());
                Arc::new(m) as Arc<dyn SerialBackend>
            })
            .map_err(|e| format!("midi_raw at serial{n}: {e}"));
    }
    match d.kind {
        SerialKind::Line => unreachable!("a line is opened by connect"),
        SerialKind::HostSerial | SerialKind::MidiRaw => {
            let open = if d.kind == SerialKind::MidiRaw { host_tty::HostTty::open_midi(path) } else { host_tty::HostTty::open(path) };
            open.map(|t| {
                log::info!("serial{n}: {name} passes through to {path}");
                Arc::new(t) as Arc<dyn SerialBackend>
            })
            .map_err(|e| format!("{name} at serial{n}: {path}: {e}"))
        }
        SerialKind::MidiSynth => d.synth_output().and_then(|out| midi::MidiSynth::open(path, d.gain.unwrap_or(1.0), &out, cfg.no_audio))
            .map(|m| {
                log::info!("serial{n}: midi_synth plays on the SoundFont synth, {path}");
                Arc::new(m) as Arc<dyn SerialBackend>
            })
            .map_err(|e| format!("midi_synth at serial{n}: {e}")),
        SerialKind::Spaceball => d.spaceball_mapping().and_then(|m| magellan::Spaceball::open(path, m))
            .map(|s| {
                log::info!("serial{n}: spaceball, a Spaceball 5000 FLX from the host 6DOF device {}", if path.is_empty() { "found first" } else { path });
                Arc::new(s) as Arc<dyn SerialBackend>
            })
            .map_err(|e| format!("spaceball at serial{n}: {e}")),
    }
}

/// The serial ports a machine wires to the host: each one's number as the case prints it, and default TCP port. Where
/// the case prints none (an I-brick's single SERIAL), they are numbered from 1 in chip order.
pub fn ports(profile: crate::config::MachineProfile) -> &'static [(u8, Option<u16>)] {
    use crate::config::MachineProfile as P;
    match profile {
        P::IndyIp24 | P::Indigo2Ip22 | P::Indigo2Ip28 => &[(1, Some(8881)), (2, Some(8880))],
        // The case's DB9s are 1 and 2; they are the IOC4's ports 0 and 1.
        P::TezroIp53 => &[(1, Some(8880)), (2, Some(8881))],
        // The case prints tty_1 to tty_4: the BaseIO's two, then the MediaIO card's.
        P::Onyx2Ip27 => &[(1, Some(8880)), (2, Some(8881)), (3, None), (4, None)],
        _ => &[(1, Some(8880)), (2, Some(8881))],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::MachineProfile;

    /// What the front end types arrives on the console port of a machine without `--ci`, and on no other port.
    #[test]
    fn typed_keys_arrive_on_the_console_port_only() {
        for (console, on) in [(None, 1), (Some("serial2"), 2)] {
            let mut cfg = MachineConfig::default();
            cfg.machine.profile = MachineProfile::OctaneIp30;
            cfg.machine.console = console.map(str::to_string);
            for at in ["serial1", "serial2"] {
                cfg.devices.push(crate::devices::ConfiguredDevice::from_arg(&format!("serial@{at},backend=tcp:0")).unwrap());
            }
            let keys = Arc::new(ConsoleKeys::default());
            let ends: Vec<_> = [1, 2].map(|n| connect(&cfg, "test", "UART", n, None, None, Some(&keys)).unwrap()).into();
            keys.type_in(b"hi");
            let (console, other) = (&ends[on - 1], &ends[2 - on]);
            assert!(other.recv_byte().is_err(), "serial{}", 3 - on);
            assert_eq!([console.recv_byte().unwrap(), console.recv_byte().unwrap()], *b"hi");
            assert!(console.recv_byte().is_err());
        }
    }

    fn cfg(profile: MachineProfile, devices: &str) -> Result<MachineConfig, String> {
        let mut c: MachineConfig = toml::from_str(devices).map_err(|e| e.to_string())?;
        c.machine.profile = profile;
        c.resolve_slots()?;
        c.validate()?;
        Ok(c)
    }

    /// The type of the entry the config puts on serial port `n`, if one is there.
    fn section_at(cfg: &MachineConfig, n: u8) -> Option<&'static str> {
        placed(cfg).into_iter().find(|(p, _, default)| *p == n && !default).map(|(_, d, _)| d.kind.name())
    }

    /// A serial device names a port the machine has, one device each, with a path.
    #[test]
    fn a_serial_device_names_a_port_the_machine_has_once() {
        let indy = MachineProfile::IndyIp24;
        let c = cfg(indy, "[[devices]]\ntype = \"hostserial\"\nat = \"serial2\"\npath = \"/dev/ttyUSB0\"\n").unwrap();
        assert_eq!(section_at(&c, 2), Some("hostserial"));
        assert_eq!(section_at(&c, 1), None);
        let two = "[[devices]]\ntype = \"hostserial\"\nat = \"serial2\"\npath = \"/dev/ttyUSB0\"\n[[devices]]\ntype = \"midi_raw\"\nat = \"serial2\"\npath = \"/dev/midi3\"\n";
        assert!(cfg(indy, two).unwrap_err().contains("taken"), "{}", cfg(indy, two).unwrap_err());
        let tezro = "[[devices]]\ntype = \"midi_raw\"\nat = \"serial2\"\npath = \"/dev/midi3\"\n";
        assert_eq!(section_at(&cfg(MachineProfile::TezroIp53, tezro).unwrap(), 2), Some("midi_raw"), "a Tezro's DB9s are 1 and 2");
        let third = tezro.replace("serial2", "serial3");
        assert!(cfg(indy, &third).is_err() && cfg(MachineProfile::TezroIp53, &third).is_err(), "neither has a serial3");
        let anywhere = "[[devices]]\ntype = \"hostserial\"\npath = \"/dev/ttyUSB0\"\n";
        assert!(cfg(indy, anywhere).unwrap_err().contains("needs an at"), "{}", cfg(indy, anywhere).unwrap_err());
        let no_path = "[[devices]]\ntype = \"hostserial\"\nat = \"serial1\"\n";
        assert!(cfg(indy, no_path).unwrap_err().contains("needs a path"));
    }

    /// A `serial` entry's Unix socket and log ends are read and replaced one at a time, leaving its TCP end alone.
    #[test]
    fn a_line_entry_edits_its_unix_and_log_ends() {
        let mut s = SerialDeviceConfig { kind: SerialKind::Line, backend: vec!["tcp:8880".into()], ..Default::default() };
        s.set_end("unix", Some("/run/a"));
        s.set_end("log", Some("a.log"));
        s.set_end("unix", Some("/run/b"));
        assert_eq!((s.end("unix"), s.end("log"), s.tcp_port()), (Some("/run/b"), Some("a.log"), Some(8880)));
        s.set_end("log", None);
        assert_eq!(s.backend, ["tcp:8880", "unix:/run/b"]);
    }

    /// The MIDI types: a SoundFont for the synth, with a gain in range.
    #[test]
    fn midi_types_take_their_paths() {
        let indy = MachineProfile::IndyIp24;
        let synth = "[[devices]]\ntype = \"midi_synth\"\nat = \"serial2\"\npath = \"x.sf2\"\ngain = 2.0\n";
        let c = cfg(indy, synth).unwrap();
        assert_eq!(section_at(&c, 2), Some("midi_synth"));
        assert!(cfg(indy, &synth.replace("2.0", "20.0")).unwrap_err().contains("gain"));
        let raw_gain = "[[devices]]\ntype = \"midi_raw\"\nat = \"serial2\"\npath = \"/dev/midi3\"\ngain = 2.0\n";
        assert!(cfg(indy, raw_gain).unwrap_err().contains("no key gain"));
        let core = cfg(indy, "[[devices]]\ntype = \"midi_raw\"\nat = \"serial2\"\npath = \"coremidi:IAC Driver Bus 1\"\n");
        assert_eq!(core.is_ok(), cfg!(target_os = "macos"), "CoreMIDI is macOS's");
        let raw = |ends: &str| cfg(indy, &format!("[[devices]]\ntype = \"midi_raw\"\nat = \"serial2\"\n{ends}\n"));
        assert!(raw("path = \"off\"").unwrap_err().contains("neither"));
        assert!(raw("path = \"/dev/midi3\"\noutput = \"off\"").unwrap_err().contains("CoreMIDI"));
        assert_eq!(raw("path = \"off\"\noutput = \"coremidi:Keys\"").is_ok(), cfg!(target_os = "macos"));
        let out = |b: &str| cfg(indy, &format!("{synth}backend = {b}\n")).map(|c| placed(&c)[0].1.synth_output());
        assert_eq!(out("\"null\"").unwrap().unwrap().host, crate::config::AudioHost::Null);
        assert_eq!(out("\"file:m.wav\"").unwrap().unwrap().file.as_deref(), Some(std::path::Path::new("m.wav")));
        assert!(out("\"tape\"").unwrap_err().contains("backend"));
        assert!(out("[\"null\", \"default\"]").unwrap_err().contains("one backend"));
    }

    #[test]
    fn a_path_names_what_is_on_a_side() {
        let device = |n: &str| Some(MidiPlug::Device(n.into()));
        for (text, plug) in [
            ("off", Some(MidiPlug::Off)), ("coremidi", Some(MidiPlug::Own)), ("coremidi:", Some(MidiPlug::Own)),
            ("coremidi:IAC Driver Bus 1", device("IAC Driver Bus 1")), ("/dev/snd/midiC1D0", None), ("coremidix", None),
        ] {
            assert_eq!(MidiPlug::parse(text), plug, "{text}");
        }
        assert_eq!(MidiPlug::parse(&device("A: B").unwrap().to_string()), device("A: B"));
    }

    /// Each side is written and read back, and with neither the port has no entry. The console and a port with another
    /// device are left alone, and the ports before the last to the network.
    #[test]
    fn midi_goes_on_a_free_port_and_comes_off() {
        let mut c = MachineConfig::default();
        c.machine.profile = MachineProfile::OctaneIp30;
        let (off, keys, disks) = ([MidiPlug::Off, MidiPlug::Off], MidiPlug::Device("Keys".into()), c.devices.len());
        assert_eq!(c.midi_port(), Some((2, off.clone())));
        for plugs in [[keys.clone(), MidiPlug::Off], [MidiPlug::Off, MidiPlug::Own], [keys.clone(), keys.clone()], [MidiPlug::Own, keys]] {
            c.set_midi(2, plugs.clone());
            assert_eq!(c.midi_port(), Some((2, plugs)));
            assert_eq!(c.devices.len(), disks + 1);
        }
        c.set_midi(2, off.clone());
        assert_eq!(c.devices.len(), disks);
        c.devices.push(crate::devices::ConfiguredDevice::from_arg("serial@serial2,backend=tcp:0").unwrap());
        assert_eq!(c.midi_port(), None);
        c.machine.console = Some("serial2".into());
        assert_eq!(c.midi_port(), Some((1, off.clone())));
        let mut onyx2 = MachineConfig::default();
        onyx2.machine.profile = MachineProfile::Onyx2Ip27;
        assert_eq!(onyx2.midi_port(), Some((4, off)));
        onyx2.set_midi(2, [MidiPlug::Own, MidiPlug::Own]);
        assert_eq!(onyx2.midi_port().unwrap().0, 2, "where the file has it");
    }

    /// `spaceball` needs no path (the first host 6DOF device), and checks its axes and buttons.
    #[test]
    fn spaceball_takes_axes_and_buttons() {
        let indy = MachineProfile::IndyIp24;
        let sb = "[[devices]]\ntype = \"spaceball\"\nat = \"serial2\"\n";
        assert_eq!(section_at(&cfg(indy, sb).unwrap(), 2), Some("spaceball"));
        let full = format!("{sb}path = \"046d:c625\"\ngain = 0.5\naxes = [\"x\", \"z\", \"-y\", \"rx\", \"rz\", \"-ry\"]\nbuttons = [1, 2, 0, 21]\n");
        let c = cfg(indy, &full).unwrap();
        let m = placed(&c)[0].1.spaceball_mapping().unwrap();
        assert_eq!((m.gain, m.buttons[3], m.buttons[4], m.axes[2].negate), (0.5, 21, 0, true));
        let spnav = cfg(indy, &format!("{sb}path = \"spacenavd\"\n")).unwrap();
        assert_eq!(placed(&spnav)[0].1.spaceball_mapping().unwrap(), magellan::Mapping::spacenavd(), "spacenavd's frame by default");
        assert!(cfg(indy, &format!("{sb}axes = [\"x\"]\n")).unwrap_err().contains("six"));
        assert!(cfg(indy, &format!("{sb}buttons = [40]\n")).is_err());
        assert!(cfg(indy, "[[devices]]\ntype = \"hostserial\"\nat = \"serial2\"\npath = \"/dev/ttyUSB0\"\naxes = []\n").unwrap_err().contains("axes"));
    }

    /// `none` at a port unplugs it: the default listener goes, and the other port keeps its own.
    #[test]
    fn none_at_a_port_unplugs_it() {
        let c = cfg(MachineProfile::IndyIp24, "[[devices]]\ntype = \"none\"\nat = \"serial2\"\n").unwrap();
        assert_eq!(placed(&c).iter().map(|(n, ..)| *n).collect::<Vec<_>>(), [1]);
    }

    /// A port with no entry listens on its default TCP port, which an entry for the port replaces. The Indy's console,
    /// serial1, is channel B on 8881.
    #[test]
    fn a_port_with_no_entry_gets_its_default_listener() {
        let lines = |c: &MachineConfig| placed(c).into_iter().map(|(n, d, default)| (n, d.backend.join(" "), default)).collect::<Vec<_>>();
        let indy = cfg(MachineProfile::IndyIp24, "").unwrap();
        assert_eq!(lines(&indy), [(1, "tcp:8881".into(), true), (2, "tcp:8880".into(), true)]);
        let entry = "[[devices]]\ntype = \"serial\"\nat = \"serial2\"\nbackend = [\"unix:/run/a\", \"log:a.log\"]\n";
        assert_eq!(lines(&cfg(MachineProfile::IndyIp24, entry).unwrap()), [(2, "unix:/run/a log:a.log".into(), false), (1, "tcp:8881".into(), true)]);
        assert_eq!(lines(&cfg(MachineProfile::TezroIp53, "").unwrap()), [(1, "tcp:8880".into(), true), (2, "tcp:8881".into(), true)]);
        let (onyx2, origin) = (cfg(MachineProfile::Onyx2Ip27, "").unwrap(), cfg(MachineProfile::Origin2000Ip27, "").unwrap());
        assert_eq!((lines(&onyx2).len(), lines(&origin).len()), (2, 2), "the MediaIO's serial3 and serial4 have no listener");
        let mio = entry.replace("serial2", "serial4");
        assert!(cfg(MachineProfile::Onyx2Ip27, &mio).is_ok() && cfg(MachineProfile::Origin2000Ip27, &mio).is_err());
    }

    /// `machine.console` names a serial port or the L1; the old IOC names are refused with the ports to write.
    #[test]
    fn the_console_is_a_port_name() {
        let with = |profile, name: Option<&str>| {
            let mut c = MachineConfig::default();
            c.machine.profile = profile;
            c.machine.console = name.map(Into::into);
            console(&c)
        };
        assert_eq!(with(MachineProfile::IndyIp24, None), Ok(Some(1)));
        assert_eq!(with(MachineProfile::FuelIp34, None), Ok(None), "the L1");
        assert_eq!(with(MachineProfile::FuelIp34, Some("serial2")), Ok(Some(2)));
        assert_eq!(with(MachineProfile::TezroIp53, Some("serial2")), Ok(Some(2)));
        assert_eq!(with(MachineProfile::OctaneIp30, Some("serial2")), Ok(Some(2)));
        let e = with(MachineProfile::FuelIp34, Some("ioc3_a")).unwrap_err();
        assert!(e.contains("write l1, serial1, serial2"), "{e}");
        assert!(with(MachineProfile::OctaneIp30, Some("l1")).unwrap_err().contains("write serial1, serial2"));
        assert!(with(MachineProfile::TezroIp53, Some("serial3")).is_err(), "the Tezro has two");
    }
}
