//! The MIDI devices on a machine's serial port for MIDI, chosen while it runs (macOS).
//!
//! One port is for MIDI (`MachineConfig::midi_port`), the others are left to
//! the network. A `midi_raw` entry says what it starts with. [`set`] changes
//! its MIDI In or its MIDI Out for the running machine; with neither the port
//! has its own listener. Nothing is written to the configuration.

use std::io;
use std::sync::{Arc, Weak};

use parking_lot::{Mutex, RwLock};

use super::core_midi::{self, CoreMidi};
use super::{MidiPlug, MidiSide};
use crate::config::MachineConfig;
use crate::dev::serial_host::{ends, null_serial_backend, open_line, LineConfig, ModemIn, ModemOut, SerialBackend};
use crate::hptimer::TimerManager;
use crate::net::wake::host_io;

const NONE: [MidiPlug; 2] = [MidiPlug::Off, MidiPlug::Off];

/// The port of the machine that runs. There is one for the process: with two machines in it, the newest one's.
static LIVE: Mutex<Weak<MidiPort>> = Mutex::new(Weak::new());

/// A serial port that MIDI goes on and off.
pub(super) struct MidiPort {
    /// N of `serialN`.
    number: u8,
    /// The machine's config with no entry for the port, and what its messages call it.
    bare: MachineConfig,
    label: String,
    /// CoreMIDI's end, made for the first device and kept as long as the port: a part of each one made stays in memory
    /// for good (`CoreMidi::named`). Held while what is plugged in changes.
    midi: Mutex<Option<Arc<CoreMidi>>>,
    /// That end while something is plugged in, else the line.
    end: RwLock<Arc<dyn SerialBackend>>,
    timers: Mutex<Option<Arc<TimerManager>>>,
}

impl MidiPort {
    pub(super) fn open(cfg: &MachineConfig, label: &str, number: u8, plugs: [MidiPlug; 2]) -> Result<Arc<Self>, String> {
        let mut bare = cfg.clone();
        bare.set_midi(number, NONE);
        let port = Self {
            number,
            bare,
            label: label.into(),
            midi: Mutex::new(None),
            end: RwLock::new(null_serial_backend()),
            timers: Mutex::new(None),
        };
        if plugs == NONE {
            port.put(port.line());
        } else {
            port.plug(plugs)?;
            log::info!("serial{number}: midi_raw, {}", port.describe());
        }
        let port = Arc::new(port);
        *LIVE.lock() = Arc::downgrade(&port);
        Ok(port)
    }

    /// What the port is with no entry: its default listener, if it has one.
    fn line(&self) -> Arc<dyn SerialBackend> {
        let own = super::placed(&self.bare).into_iter().find(|p| p.0 == self.number);
        own.and_then(|(_, d, default)| Some(open_line(&self.bare, &self.label, &ends(&d.backend).ok()?, default, None))).unwrap_or_else(null_serial_backend)
    }

    fn put(&self, end: Arc<dyn SerialBackend>) {
        let timers = self.timers.lock();
        if let Some(tm) = &*timers {
            end.bind_timers(tm);
        }
        let was = std::mem::replace(&mut *self.end.write(), end);
        drop((timers, was));
        host_io().wake.notify();
    }

    fn plugs(&self) -> [MidiPlug; 2] {
        self.midi.lock().as_ref().map_or(NONE, |m| m.plugs())
    }

    fn set(&self, side: MidiSide, plug: MidiPlug) -> Result<(), String> {
        let mut plugs = self.plugs();
        plugs[side as usize] = plug;
        self.plug(plugs)
    }

    fn plug(&self, plugs: [MidiPlug; 2]) -> Result<(), String> {
        let mut midi = self.midi.lock();
        let failed = |e: io::Error| format!("midi_raw at serial{}: {e}", self.number);
        let m = match &*midi {
            Some(m) => m.clone(),
            None if plugs == NONE => return Ok(()),
            None => midi.insert(Arc::new(CoreMidi::new().map_err(failed)?)).clone(),
        };
        let was = m.plugs();
        if was == NONE {
            m.clear();
        }
        let done = m.plug(&plugs).map_err(failed);
        // What came of it, for a device that failed too.
        let now = m.plugs();
        if (now == NONE) != (was == NONE) {
            self.put(if now == NONE { self.line() } else { m });
        }
        done
    }
}

impl SerialBackend for MidiPort {
    fn send_byte(&self, byte: u8) {
        self.end.read().send_byte(byte);
    }
    fn set_line(&self, line: LineConfig) {
        self.end.read().set_line(line);
    }
    fn set_modem(&self, out: ModemOut) {
        self.end.read().set_modem(out);
    }
    fn modem_in(&self) -> ModemIn {
        self.end.read().modem_in()
    }
    fn bind_timers(&self, tm: &Arc<TimerManager>) {
        let mut timers = self.timers.lock();
        self.end.read().bind_timers(tm);
        *timers = Some(tm.clone());
    }
    fn raw(&self) -> bool {
        self.end.read().raw()
    }
    fn describe(&self) -> String {
        self.end.read().describe()
    }
    fn flush(&self) {
        self.end.read().flush();
    }
    fn queued(&self) -> bool {
        self.end.read().queued()
    }
    fn dropped(&self) -> u64 {
        self.end.read().dropped()
    }
    fn recv_byte(&self) -> io::Result<u8> {
        self.end.read().recv_byte()
    }
}

fn live() -> Option<Arc<MidiPort>> {
    LIVE.lock().upgrade()
}

/// The running machine's serial port for MIDI, and what is on its MIDI In and MIDI Out.
pub fn port() -> Option<(u8, [MidiPlug; 2])> {
    live().map(|p| (p.number, p.plugs()))
}

/// Put `plug` on a side of the running machine's port.
pub fn set(side: MidiSide, plug: MidiPlug) -> Result<(), String> {
    live().ok_or("the machine has no serial port free for MIDI")?.set(side, plug)
}

/// What can go on `side` now: nothing, IRIS's own port and the Mac's devices. `on` is among them, there or not.
pub fn choices(side: MidiSide, on: &MidiPlug) -> Vec<MidiPlug> {
    list(on, core_midi::devices(side))
}

fn list(on: &MidiPlug, devices: Vec<String>) -> Vec<MidiPlug> {
    let mut all = vec![MidiPlug::Off, MidiPlug::Own];
    all.extend(devices.into_iter().map(MidiPlug::Device));
    let same = |c: &MidiPlug| matches!((c, on), (MidiPlug::Device(a), MidiPlug::Device(b)) if a.eq_ignore_ascii_case(b));
    match all.iter().position(same) {
        // As the config writes it, so that it is the one marked.
        Some(i) => all[i] = on.clone(),
        None if !all.contains(on) => all.push(on.clone()),
        None => {}
    }
    all
}

/// The monitor's `midi-port`.
pub fn command(args: &[&str], w: &mut dyn io::Write) -> Result<(), String> {
    let port = live().ok_or("the machine has no serial port free for MIDI")?;
    let side = match args.first() {
        None => {
            let [input, output] = port.plugs();
            let _ = writeln!(w, "serial{}: in {input}, out {output}", port.number);
            return Ok(());
        }
        Some(&"in") => MidiSide::In,
        Some(&"out") => MidiSide::Out,
        Some(_) => return Err("Usage: midi-port [in | out] [off | N | DEVICE]".into()),
    };
    let all = || choices(side, &port.plugs()[side as usize]);
    if args.len() > 1 {
        let text = args[1..].join(" ");
        let plug = match text.parse::<usize>() {
            Ok(n) => n.checked_sub(1).and_then(|i| all().into_iter().nth(i)).ok_or_else(|| format!("no device {n}; there are {}", all().len()))?,
            Err(_) => MidiPlug::parse(&text).unwrap_or(MidiPlug::Device(text)),
        };
        port.set(side, plug)?;
    }
    let on = &port.plugs()[side as usize];
    for (i, c) in all().iter().enumerate() {
        let _ = writeln!(w, "{} {} {c}", if c == on { '*' } else { ' ' }, i + 1);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn device(name: &str) -> MidiPlug {
        MidiPlug::Device(name.into())
    }

    /// An Octane whose serial2 listens on any free port.
    fn octane() -> MachineConfig {
        let mut cfg = MachineConfig::default();
        cfg.machine.profile = crate::config::MachineProfile::OctaneIp30;
        cfg.ci = true;
        cfg
    }

    #[test]
    fn a_port_goes_from_its_listener_to_midi_and_back() {
        let port = MidiPort::open(&octane(), "test serial2", 2, NONE).unwrap();
        let listens = |p: &MidiPort| p.describe().contains("127.0.0.1:") && !p.raw();
        assert!(listens(&port), "{}", port.describe());
        port.bind_timers(&Arc::new(TimerManager::new()));
        if port.plug([device("IRIS test nobody"), MidiPlug::Off]).is_err() {
            return;     // no MIDI server
        }
        assert!(port.raw() && port.describe().contains("not there"), "{}", port.describe());
        assert!(port.recv_byte().is_err());
        let made = || port.midi.lock().clone().unwrap();
        let first = made();
        port.plug(NONE).unwrap();
        assert!(listens(&port), "{}", port.describe());
        assert_eq!(port.plugs(), NONE);
        port.set(MidiSide::Out, device("IRIS test nobody")).unwrap();
        assert!(port.raw() && Arc::ptr_eq(&first, &made()), "one client for the port's life");
    }

    #[test]
    fn each_side_is_set_by_itself() {
        let port = MidiPort::open(&octane(), "test serial2", 2, NONE).unwrap();
        if port.set(MidiSide::In, device("IRIS test nobody")).is_err() {
            return;     // no MIDI server
        }
        port.set(MidiSide::Out, device("IRIS test no one")).unwrap();
        assert_eq!(port.plugs(), [device("IRIS test nobody"), device("IRIS test no one")]);
        port.set(MidiSide::In, MidiPlug::Off).unwrap();
        assert_eq!(port.plugs(), [MidiPlug::Off, device("IRIS test no one")]);
        port.set(MidiSide::Out, MidiPlug::Off).unwrap();
        assert!(!port.raw(), "{}", port.describe());
    }

    /// Wait until `done`, for five seconds at most.
    fn until(mut done: impl FnMut() -> bool) {
        let end = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !done() && std::time::Instant::now() < end {
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }

    /// A device that is plugged in hears none of what was on the line before, and nothing it played before it came off is
    /// left for the guest.
    #[test]
    fn a_device_plugged_in_starts_anew() {
        let name = format!("IRIS anew {}", std::process::id());
        let Ok(peer) = CoreMidi::open_as(&name, &[MidiPlug::Own, MidiPlug::Own]) else { return };
        let port = MidiPort::open(&octane(), "test serial2", 2, NONE).unwrap();
        let send = |to: &dyn SerialBackend, bytes: &[u8]| bytes.iter().for_each(|&b| to.send_byte(b));
        for note in [60, 61] {
            send(&*port, "\u{d0}".as_bytes());      // C3 90, which in MIDI begin a program change and a note
            port.plug([device(&name), device(&name)]).unwrap();
            until(|| !port.describe().contains("not there"));
            assert!(port.recv_byte().is_err());
            send(&*port, &[1, 2, 0x91, note, 100]);
            let mut got = Vec::new();
            until(|| {
                got.extend(std::iter::from_fn(|| peer.recv_byte().ok()));
                got.len() >= 3
            });
            assert_eq!(got, [0x91, note, 100]);
            let before = port.describe();
            send(&peer, &[0x92, note, 100]);
            until(|| port.describe() != before);
            port.plug(NONE).unwrap();
        }
    }

    #[test]
    fn the_list_has_what_is_on_even_a_device_that_has_gone() {
        let there = || vec!["Bus 1".to_string(), "Keys".to_string()];
        assert_eq!(list(&MidiPlug::Own, there()), [MidiPlug::Off, MidiPlug::Own, device("Bus 1"), device("Keys")]);
        assert_eq!(list(&device("keys"), there())[3], device("keys"), "a name is found in any case");
        assert_eq!(list(&device("Pads"), there())[4], device("Pads"));
    }
}
