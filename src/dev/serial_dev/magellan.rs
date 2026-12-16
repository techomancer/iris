//! `spaceball`: a Spaceball 5000 FLX on a guest serial port, made from a host
//! 6DOF device ([`hid6dof`](super::hid6dof)).
//!
//! The serial Spaceball 5000 FLX speaks the Magellan protocol (see
//! `docs/peripherals/spaceball.md`): printable packets ended by CR, numbers
//! four bits to a character. [`Magellan`] is the device's side of that
//! protocol, with no I/O: it answers the host's commands and turns the host
//! device's state into `d` (motion) and `k` (key) packets. [`Spaceball`] joins
//! it to the host device and the guest's UART.
//!
//! What the guest's drivers need, from IRIX's own `magellan` module and
//! 3Dconnexion's IRIX driver: every set command (`m0`, `nH`, `q00`, `p00`,
//! `z`, `m3`) is answered with itself, byte for byte; a beep (`bK`, `b9`) with
//! a bare `b`; `c3A` with `c33`; `vQ` with the version line, whose length and
//! field columns the IRIX module checks. Both drivers resend a command until
//! its answer matches, so a wrong answer stalls them rather than failing.
//!
//! The device takes its power from DTR and RTS: with either low it is off,
//! says nothing and drops what it is sent, and it starts again in its power-on
//! state. It sends at the line's own pace, one packet per packet-time, built
//! from the latest state when there is room, so the guest never gets a
//! backlog of old motion.

use std::collections::VecDeque;
use std::io;
use std::sync::atomic::Ordering;
use std::sync::{Arc, OnceLock};

use parking_lot::Mutex;

use super::hid6dof::{SixDofState, Source, SourceShared};
use super::EV_SPACEBALL;
use crate::devlog::LogModule;
use crate::dev::serial_host::{LineConfig, ModemIn, ModemOut, SerialBackend};
use crate::hptimer::{Timer, TimerManager};
use crate::net::wake::host_io;

/// The answer to `vQ`, as the real device gives it: 53 bytes with the CR. The
/// IRIX module checks the length and reads the version at column 21 and the
/// date at column 44.
pub const VERSION: &[u8; 53] = b"v  SPACEBALL Version 8.20  3Dconnexion GmbH 05/11/02\r";

/// A nibble as the Magellan sends it: the value in the low four bits, the high
/// bits chosen for even parity.
const NIBBLE: &[u8; 16] = b"0AB3D56GH9:K<MN?";

/// How long the device takes to start after it is powered, in ns. The drivers wait 0.7 s or more.
const POWER_UP_NS: u64 = 300_000_000;
/// The longest command kept; the rest of a longer one is dropped.
const CMD_MAX: usize = 16;
/// Answers waiting to go out, at most; a guest that sends faster loses the oldest.
const REPLIES_MAX: usize = 256;
/// The device's own null radius until the host sets one (`nH`), in host device counts.
const NULL_DEFAULT: i32 = 8;
/// A host device at full deflection gives this many Magellan counts at gain 1.
/// A real Spaceball 5000 FLX reports about ±400 to ±440 at its stops under
/// IRIX's settings, where a SpaceNavigator reaches about ±400 to ±460 of its
/// ±500: one to one, near enough.
const FULL_SCALE: f32 = 500.0;
/// While the cap is off centre the device repeats its motion packet this often, changed or not, as a real
/// 5000 FLX does under IRIX's settings (about 24 a second, identical packets included); at rest it is silent.
const REPEAT_NS: u64 = 42_000_000;
/// How many keys a `k` packet carries.
pub const KEYS: usize = 12;

/// One axis of the device's output: which host axis (0..5 = X, Y, Z, Rx, Ry, Rz), negated or not.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AxisMap {
    pub from: usize,
    pub negate: bool,
}

/// How the host device becomes the Spaceball.
#[derive(Debug, Clone, PartialEq)]
pub struct Mapping {
    /// The Spaceball's Tx, Ty, Tz, Rx, Ry, Rz.
    pub axes: [AxisMap; 6],
    /// The host button behind each Spaceball key (from 1; 0 is none).
    pub buttons: [u8; KEYS],
    pub gain: f32,
}

const AXIS_NAMES: [&str; 6] = ["x", "y", "z", "rx", "ry", "rz"];

impl Default for Mapping {
    /// For a USB device read directly; see [`Mapping::usb`].
    fn default() -> Self {
        Self::usb()
    }
}

impl Mapping {
    /// A 3Dconnexion USB device has Y and Z the other way round from the
    /// serial devices. This is spacenavd's conversion of USB devices to its
    /// frame (the serial Spaceball's), then the Tz and Rz flip that both IRIX
    /// drivers apply to a Magellan; the signs are still to be checked against
    /// a real 5000 FLX.
    pub fn usb() -> Self {
        Self::from_names(&["x", "-z", "y", "rx", "-rz", "ry"]).expect("the USB mapping")
    }

    /// spacenavd reports every device in the serial Spaceball's frame: only the Magellan's Tz and Rz flip remains.
    pub fn spacenavd() -> Self {
        Self::from_names(&["x", "y", "-z", "rx", "ry", "-rz"]).expect("the spacenavd mapping")
    }

    /// The Spaceball's six axes from host axis names (`x`, `y`, `z`, `rx`, `ry`, `rz`), each optionally negated with `-`.
    pub fn from_names<S: AsRef<str>>(names: &[S]) -> Result<Mapping, String> {
        if names.len() != 6 {
            return Err(format!("axes takes six names, for Tx, Ty, Tz, Rx, Ry, Rz; got {}", names.len()));
        }
        let mut axes = [AxisMap { from: 0, negate: false }; 6];
        for (a, n) in axes.iter_mut().zip(names) {
            let n = n.as_ref().trim().to_lowercase();
            let (negate, name) = match n.strip_prefix('-') {
                Some(r) => (true, r),
                None => (false, n.strip_prefix('+').unwrap_or(&n)),
            };
            let from = AXIS_NAMES.iter().position(|&x| x == name).ok_or_else(|| format!("axes: \"{n}\" is not one of x, y, z, rx, ry, rz (with - to negate)"))?;
            *a = AxisMap { from, negate };
        }
        let buttons = std::array::from_fn(|i| i as u8 + 1);
        Ok(Mapping { axes, buttons, gain: 1.0 })
    }

    /// Host buttons for the Spaceball keys, in key order; keys past the list have none.
    pub fn set_buttons(&mut self, list: &[u8]) -> Result<(), String> {
        if list.len() > KEYS {
            return Err(format!("buttons lists at most {KEYS}, one host button for each Spaceball key"));
        }
        if list.iter().any(|&b| b > 32) {
            return Err("buttons are host button numbers, 1 to 32 (0 for none)".into());
        }
        self.buttons = [0; KEYS];
        self.buttons[..list.len()].copy_from_slice(list);
        Ok(())
    }
}

/// The device's side of the Magellan protocol.
pub struct Magellan {
    map: Mapping,
    powered: bool,
    /// When it has started after power-up, in ns.
    ready_at: u64,
    /// Time on the line for one character, in ns.
    char_ns: u64,
    cmd: [u8; CMD_MAX],
    cmd_len: usize,
    /// Answers to send, whole packets ended by CR.
    replies: VecDeque<u8>,
    /// The packet on the line now.
    cur: VecDeque<u8>,
    /// When the line is free for the next packet.
    next_ok: u64,
    /// Mode bits (`m`): 1 = translation, 2 = rotation.
    mode: u8,
    /// Null radius (`n`), in host device counts.
    null: i32,
    /// The last value of each set command, by its letter, for a query (`mQ`).
    settings: [[u8; 4]; 26],
    /// Host axes where `z` last zeroed the device.
    offset: [i32; 6],
    /// What the guest last got.
    sent_axes: [i32; 6],
    sent_keys: u16,
    /// When the last motion packet went on the line.
    sent_d_at: u64,
    /// The Tx the last motion packet carried, after [`Magellan::dither`].
    sent_tx: i32,
    /// The next nudge for a Tx that would repeat: +1 or -1.
    dither: i32,
    /// How often motion off centre is repeated ([`REPEAT_NS`]); `None` sends motion on change only.
    repeat_ns: Option<u64>,
    pub packets_d: u64,
    pub packets_k: u64,
    pub commands: u64,
    /// The last command the guest sent, for the monitor.
    pub last_cmd: [u8; CMD_MAX],
    pub last_cmd_len: usize,
}

impl Magellan {
    pub fn new(map: Mapping) -> Self {
        let mut m = Magellan {
            map,
            powered: false,
            ready_at: 0,
            char_ns: char_ns(LineConfig { stop_bits: 2, ..LineConfig::default() }),
            cmd: [0; CMD_MAX],
            cmd_len: 0,
            replies: VecDeque::with_capacity(REPLIES_MAX),
            cur: VecDeque::with_capacity(32),
            next_ok: 0,
            mode: 0,
            null: NULL_DEFAULT,
            settings: [[0; 4]; 26],
            offset: [0; 6],
            sent_axes: [0; 6],
            sent_keys: 0,
            sent_d_at: 0,
            sent_tx: 0,
            dither: 1,
            repeat_ns: Some(REPEAT_NS),
            packets_d: 0,
            packets_k: 0,
            commands: 0,
            last_cmd: [0; CMD_MAX],
            last_cmd_len: 0,
        };
        m.reset();
        m
    }

    /// The power-on state: motion off until the host sets a mode, as the drivers expect (both send `m0` first).
    fn reset(&mut self) {
        self.cmd_len = 0;
        self.replies.clear();
        self.cur.clear();
        self.mode = 0;
        self.null = NULL_DEFAULT;
        self.settings = [[0; 4]; 26];
        for (letter, v) in [(b'm', b"0" as &[u8]), (b'n', b"H"), (b'q', b"00"), (b'p', b"00"), (b'c', b"30")] {
            self.store(letter, v);
        }
        self.offset = [0; 6];
        self.sent_axes = [0; 6];
        self.sent_keys = 0;
        self.sent_tx = 0;
    }

    pub fn powered(&self) -> bool {
        self.powered
    }

    pub fn mode(&self) -> u8 {
        self.mode
    }

    /// The guest's DTR and RTS: the device's supply.
    pub fn set_power(&mut self, on: bool, now: u64) {
        if on == self.powered {
            return;
        }
        self.powered = on;
        self.reset();
        self.ready_at = now + POWER_UP_NS;
        self.next_ok = self.ready_at;
    }

    pub fn set_line(&mut self, line: LineConfig) {
        self.char_ns = char_ns(line);
    }

    /// A byte from the guest.
    pub fn receive(&mut self, b: u8, state: &SixDofState) {
        if !self.powered {
            return;
        }
        match b {
            b'\r' => {
                let len = std::mem::take(&mut self.cmd_len);
                if len > 0 {
                    let cmd = self.cmd;
                    self.command(&cmd[..len], state);
                }
            }
            b'\n' => {}
            _ if self.cmd_len < CMD_MAX => {
                self.cmd[self.cmd_len] = b;
                self.cmd_len += 1;
            }
            _ => {}
        }
    }

    fn store(&mut self, letter: u8, value: &[u8]) {
        if let Some(slot) = self.settings.get_mut(letter.wrapping_sub(b'a') as usize) {
            let n = value.len().min(4);
            *slot = [0; 4];
            slot[..n].copy_from_slice(&value[..n]);
        }
    }

    fn command(&mut self, cmd: &[u8], state: &SixDofState) {
        self.commands += 1;
        self.last_cmd[..cmd.len()].copy_from_slice(cmd);
        self.last_cmd_len = cmd.len();
        crate::dlog!(LogModule::Serdev, EV_SPACEBALL, "spaceball: guest> {}", String::from_utf8_lossy(cmd));
        let (letter, arg) = (cmd[0], &cmd[1..]);
        if arg == b"Q" {
            match letter {
                b'v' => return self.reply(VERSION),
                b'k' => {
                    let keys = self.keys(state);
                    return self.reply(&key_packet(keys));
                }
                _ => {
                    // A setting's query: its letter and value.
                    let Some(v) = self.settings.get(letter.wrapping_sub(b'a') as usize).copied() else { return };
                    let n = v.iter().position(|&c| c == 0).unwrap_or(4);
                    let mut p = [0u8; 6];
                    p[0] = letter;
                    p[1..1 + n].copy_from_slice(&v[..n]);
                    p[1 + n] = b'\r';
                    return self.reply(&p[..n + 2]);
                }
            }
        }
        match letter {
            b'm' => self.mode = arg.first().map_or(0, |&c| c & 0x0f),
            b'n' => self.null = arg.first().map_or(NULL_DEFAULT, |&c| (c & 0x0f) as i32),
            b'z' => self.offset = state.axes,
            b'b' => return self.reply(b"b\r"),
            // Compress mode: the Spaceball 5000 answers 3A with 33, which 3Dconnexion's driver checks for.
            b'c' if arg == b"3A" => {
                self.store(b'c', b"33");
                return self.reply(b"c33\r");
            }
            _ => {}
        }
        if letter.is_ascii_lowercase() {
            self.store(letter, arg);
        }
        // A set command is answered with itself.
        let mut echo = [0u8; CMD_MAX + 1];
        echo[..cmd.len()].copy_from_slice(cmd);
        echo[cmd.len()] = b'\r';
        self.reply(&echo[..=cmd.len()]);
    }

    fn reply(&mut self, packet: &[u8]) {
        crate::dlog!(LogModule::Serdev, EV_SPACEBALL, "spaceball: device> {}", String::from_utf8_lossy(&packet[..packet.len() - 1]));
        if self.replies.len() + packet.len() > REPLIES_MAX {
            return;
        }
        self.replies.extend(packet);
    }

    /// The Spaceball keys pressed now, key 1 as bit 0.
    fn keys(&self, state: &SixDofState) -> u16 {
        self.map.buttons.iter().enumerate().fold(0, |k, (i, &b)| if b != 0 && state.buttons & (1 << (b - 1)) != 0 { k | 1 << i } else { k })
    }

    /// The motion to report now, in Magellan counts.
    fn axes(&self, state: &SixDofState) -> [i32; 6] {
        let range = if state.range > 0 { state.range } else { 500 };
        let scale = FULL_SCALE / range as f32 * self.map.gain;
        let mut out = [0i32; 6];
        for (i, (o, m)) in out.iter_mut().zip(&self.map.axes).enumerate() {
            let on = if i < 3 { self.mode & 1 != 0 } else { self.mode & 2 != 0 };
            let raw = state.axes[m.from] - self.offset[m.from];
            if !on || raw.abs() <= self.null {
                continue;
            }
            let v = (raw as f32 * scale).round() as i32;
            *o = (if m.negate { -v } else { v }).clamp(-32768, 32767);
        }
        out
    }

    /// The next byte for the guest, if the line has one for it now.
    pub fn next_byte(&mut self, now: u64, state: &SixDofState) -> Option<u8> {
        if !self.powered || now < self.ready_at {
            return None;
        }
        if self.cur.is_empty() {
            if now < self.next_ok {
                return None;
            }
            self.fill(now, state);
            if self.cur.is_empty() {
                return None;
            }
            self.next_ok = now + self.cur.len() as u64 * self.char_ns;
        }
        self.cur.pop_front()
    }

    /// Put the next packet on the line: an answer first, then keys, then motion.
    fn fill(&mut self, now: u64, state: &SixDofState) {
        if let Some(end) = self.replies.iter().position(|&c| c == b'\r') {
            self.cur.extend(self.replies.drain(..=end));
            return;
        }
        let keys = self.keys(state);
        if keys != self.sent_keys {
            self.sent_keys = keys;
            self.packets_k += 1;
            self.cur.extend(key_packet(keys));
            return;
        }
        let axes = self.axes(state);
        let repeat = self.repeat_ns.is_some_and(|r| axes != [0; 6] && now >= self.sent_d_at.saturating_add(r));
        if axes != self.sent_axes || repeat {
            self.sent_axes = axes;
            self.sent_d_at = now;
            self.packets_d += 1;
            let wire = self.dither(axes);
            self.cur.extend(motion_packet(wire));
        }
    }

    /// IRIX's Spaceball input ignores a motion packet whose Tx is the same as the last one's. A real cap always
    /// jitters, so its Tx never holds still; a host device often reads exactly 0 on an axis it is not pushed along,
    /// and then the guest would freeze while the cap is held. A Tx that would repeat is moved by one count, up and
    /// down in turn. Rest (all zero) goes out as it is.
    fn dither(&mut self, mut axes: [i32; 6]) -> [i32; 6] {
        if axes != [0; 6] && axes[0] == self.sent_tx {
            axes[0] += self.dither;
            self.dither = -self.dither;
        }
        self.sent_tx = axes[0];
        axes
    }

    /// When the device will next have something to send, given the host state, if it is waiting for the line.
    pub fn due(&self, state: &SixDofState) -> Option<u64> {
        if !self.powered {
            return None;
        }
        let axes = self.axes(state);
        let pending = !self.cur.is_empty() || !self.replies.is_empty() || self.keys(state) != self.sent_keys || axes != self.sent_axes;
        if pending {
            return Some(self.next_ok.max(self.ready_at));
        }
        // Held off centre: the next repeat.
        let r = self.repeat_ns.filter(|_| axes != [0; 6])?;
        Some(self.sent_d_at.saturating_add(r).max(self.next_ok).max(self.ready_at))
    }
}

/// One character's time on the line: start bit, data, parity, stop bits.
fn char_ns(line: LineConfig) -> u64 {
    let bits = 1 + line.data_bits as u64 + (line.parity != crate::dev::serial_host::Parity::None) as u64 + line.stop_bits as u64;
    bits * 1_000_000_000 / line.baud.unwrap_or(9600).max(50) as u64
}

/// `k` and three nibbles: keys 1-4, 5-8, 9-12, lowest key in the lowest bit.
pub fn key_packet(keys: u16) -> [u8; 5] {
    [b'k', NIBBLE[(keys & 15) as usize], NIBBLE[(keys >> 4 & 15) as usize], NIBBLE[(keys >> 8 & 15) as usize], b'\r']
}

/// `d` and six axes, each four nibbles from the top, offset by 32768.
pub fn motion_packet(axes: [i32; 6]) -> [u8; 26] {
    let mut p = [0u8; 26];
    p[0] = b'd';
    for (i, a) in axes.iter().enumerate() {
        let v = (a + 32768).clamp(0, 65535) as u16;
        for k in 0..4 {
            p[1 + i * 4 + k] = NIBBLE[(v >> (12 - 4 * k) & 15) as usize];
        }
    }
    p[25] = b'\r';
    p
}

struct Inner {
    dev: Mutex<Magellan>,
    source: Arc<SourceShared>,
    /// Wakes the UART when the line is free for a packet that is waiting.
    timer: OnceLock<Timer>,
    /// Host time, for a UART with no machine clock bound yet.
    start: std::time::Instant,
    want: String,
    /// The host's DTR and RTS, which the device's cable returns on RI and CTS.
    lines: Mutex<ModemOut>,
}

impl Inner {
    fn now(&self) -> u64 {
        match self.timer.get() {
            Some(t) => t.now(),
            None => self.start.elapsed().as_nanos() as u64,
        }
    }

    fn rearm(&self, dev: &Magellan, state: &SixDofState) {
        if let Some(t) = self.timer.get() {
            t.set_due(dev.due(state));
        }
    }
}

/// A Spaceball 5000 FLX made from a host 6DOF device.
pub struct Spaceball {
    inner: Arc<Inner>,
    _source: Source,
}

impl Spaceball {
    /// Read the host device `want` names (empty for the first one found, `spacenavd` for spacenavd's) and present it
    /// as a Spaceball 5000 FLX.
    pub fn open(want: &str, map: Mapping) -> Result<Spaceball, String> {
        let source = Source::open(want, Box::new(|| host_io().wake.notify()))?;
        let inner = Arc::new(Inner {
            dev: Mutex::new(Magellan::new(map)),
            source: source.shared.clone(),
            timer: OnceLock::new(),
            start: std::time::Instant::now(),
            want: if want.is_empty() { "auto".into() } else { want.into() },
            lines: Mutex::new(ModemOut::default()),
        });
        Ok(Spaceball { inner, _source: source })
    }
}

impl SerialBackend for Spaceball {
    fn send_byte(&self, byte: u8) {
        let state = *self.inner.source.state.lock();
        let mut dev = self.inner.dev.lock();
        dev.receive(byte, &state);
        self.inner.rearm(&dev, &state);
        drop(dev);
        host_io().wake.notify();
    }

    fn recv_byte(&self) -> io::Result<u8> {
        let state = *self.inner.source.state.lock();
        let now = self.inner.now();
        let mut dev = self.inner.dev.lock();
        let b = dev.next_byte(now, &state);
        if b.is_none() {
            self.inner.rearm(&dev, &state);
        }
        b.ok_or_else(|| io::ErrorKind::WouldBlock.into())
    }

    fn set_line(&self, line: LineConfig) {
        self.inner.dev.lock().set_line(line);
    }

    fn set_modem(&self, out: ModemOut) {
        let now = self.inner.now();
        let state = *self.inner.source.state.lock();
        let mut dev = self.inner.dev.lock();
        if *self.inner.lines.lock() != out {
            crate::dlog!(LogModule::Serdev, EV_SPACEBALL, "spaceball: out: DTR {} RTS {}", if out.dtr { "on" } else { "off" }, if out.rts { "on" } else { "off" });
        }
        *self.inner.lines.lock() = out;
        let on = out.dtr && out.rts;
        if on != dev.powered() {
            log::info!("spaceball: {}", if on { "powered by DTR and RTS" } else { "off (DTR or RTS low)" });
            crate::dlog!(LogModule::Serdev, EV_SPACEBALL, "spaceball: {}", if on { "powered by DTR and RTS" } else { "off" });
        }
        dev.set_power(on, now);
        self.inner.rearm(&dev, &state);
    }

    /// The cable returns the host's RTS on CTS and its DTR on RI, as a real FLX on a
    /// USB adapter shows; DCD and DSR stay low.
    fn modem_in(&self) -> ModemIn {
        let out = *self.inner.lines.lock();
        ModemIn { cts: out.rts, dcd: false, dsr: false, ri: out.dtr }
    }

    fn bind_timers(&self, tm: &Arc<TimerManager>) {
        self.inner.timer.get_or_init(|| {
            let t = Timer::new(tm, &Arc::downgrade(&self.inner), |_: &Inner, _| host_io().wake.notify());
            t.start();
            t
        });
    }

    fn raw(&self) -> bool {
        true
    }

    fn describe(&self) -> String {
        let dev = self.inner.dev.lock();
        let from = self.inner.source.device.lock().clone().unwrap_or_else(|| format!("no host device yet (looking for {})", self.inner.want));
        let last = String::from_utf8_lossy(&dev.last_cmd[..dev.last_cmd_len]).into_owned();
        format!(
            "spaceball (5000 FLX, Magellan) from {from}; {}, mode m{}; {} commands (last \"{last}\"), {} motion and {} key packets sent",
            if dev.powered() { "powered" } else { "off" },
            dev.mode(),
            dev.commands,
            dev.packets_d,
            dev.packets_k,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A powered device that sends motion on change only, so a test sees each packet once.
    fn powered() -> (Magellan, u64) {
        let mut m = Magellan::new(Mapping::default());
        m.repeat_ns = None;
        m.set_power(true, 0);
        (m, POWER_UP_NS)
    }

    /// Send `cmd` and CR; collect what comes back, letting time run as the line takes it.
    fn ask(m: &mut Magellan, now: &mut u64, state: &SixDofState, cmd: &str) -> String {
        for b in cmd.bytes().chain([b'\r']) {
            m.receive(b, state);
        }
        drain(m, now, state)
    }

    fn drain(m: &mut Magellan, now: &mut u64, state: &SixDofState) -> String {
        let mut out = Vec::new();
        for _ in 0..1000 {
            match m.next_byte(*now, state) {
                Some(b) => out.push(b),
                None => match m.due(state) {
                    Some(t) if t > *now => *now = t,
                    _ => break,
                },
            }
        }
        String::from_utf8(out).unwrap()
    }

    /// IRIX's `magellan` module's start-up: each command must come back byte for byte, a beep as a bare `b`, and the
    /// version line in exactly 53 bytes with the version at column 21 and the date at 44.
    #[test]
    fn answers_the_irix_drivers_start_up() {
        let (mut m, mut now) = powered();
        let s = SixDofState::default();
        assert_eq!(ask(&mut m, &mut now, &s, ""), "", "a bare CR flushes");
        for cmd in ["z", "m0", "nH", "q00", "p00", "z"] {
            assert_eq!(ask(&mut m, &mut now, &s, cmd), format!("{cmd}\r"));
        }
        let v = ask(&mut m, &mut now, &s, "vQ");
        assert_eq!(v.len(), 53);
        assert_eq!((&v[21..25], &v[44..52]), ("8.20", "05/11/02"));
        assert_eq!(ask(&mut m, &mut now, &s, "m3"), "m3\r");
        assert_eq!(ask(&mut m, &mut now, &s, "bK"), "b\r");
        // 3Dconnexion's driver.
        assert_eq!(ask(&mut m, &mut now, &s, "pAA"), "pAA\r");
        assert_eq!(ask(&mut m, &mut now, &s, "nM"), "nM\r");
        assert_eq!(ask(&mut m, &mut now, &s, "c3A"), "c33\r");
        assert_eq!(ask(&mut m, &mut now, &s, "mQ"), "m3\r");
        assert_eq!(ask(&mut m, &mut now, &s, "kQ"), "k000\r");
    }

    /// Unpowered, it is silent and forgets; powered, it waits before it answers.
    #[test]
    fn it_needs_power_and_time_to_start() {
        let mut m = Magellan::new(Mapping::default());
        let s = SixDofState::default();
        let mut now = 0;
        assert_eq!(ask(&mut m, &mut now, &s, "vQ"), "");
        m.set_power(true, 0);
        for b in b"m3\r" {
            m.receive(*b, &s);
        }
        assert_eq!(m.next_byte(POWER_UP_NS - 1, &s), None, "still starting");
        assert_eq!(m.next_byte(POWER_UP_NS, &s), Some(b'm'));
    }

    /// Motion goes out in mode 3 only, mapped from the USB frame and scaled to full scale, one packet per packet-time;
    /// a change while one is on the line waits for it, and the guest gets the latest, not each step.
    #[test]
    fn motion_is_paced_and_latest() {
        let (mut m, mut now) = powered();
        let mut s = SixDofState { range: 500, ..SixDofState::default() };
        s.axes = [500, 0, 0, 0, 0, 0];
        assert_eq!(drain(&mut m, &mut now, &s), "", "mode 0: no motion");
        let d = ask(&mut m, &mut now, &s, "m3");
        assert_eq!(d, "m3\r".to_string() + std::str::from_utf8(&motion_packet([500, 0, 0, 0, 0, 0])).unwrap(), "the answer, then motion");
        // Two changes while the line is busy: only the second goes.
        s.axes = [0, 100, 0, 0, 0, 0];
        assert!(m.next_byte(now, &s).is_none(), "the last packet is still on the line");
        now = m.due(&s).unwrap();
        assert_eq!(m.next_byte(now, &s), Some(b'd'));
        let busy = m.due(&s).unwrap();
        while m.next_byte(now, &s).is_some() {}
        s.axes = [0, 0, 250, 0, 0, 0];
        assert_eq!(m.next_byte(now, &s), None, "the line is busy");
        assert!(busy > now);
        now = busy;
        let d = drain(&mut m, &mut now, &s);
        assert_eq!(d, String::from_utf8(motion_packet([1, -250, 0, 0, 0, 0]).to_vec()).unwrap(), "USB Z is Magellan -Y; Tx was 0 already, so it moves by one");
        // Within the null radius is rest, and rest is sent once.
        s.axes = [3, -2, 0, 0, 1, 0];
        assert_eq!(drain(&mut m, &mut now, &s), String::from_utf8(motion_packet([0; 6]).to_vec()).unwrap());
        assert_eq!(drain(&mut m, &mut now, &s), "");
    }

    /// Each host axis lands in its own slot of the `d` packet, under both mappings: no slot repeats another.
    #[test]
    fn every_axis_has_its_own_slot() {
        for (map, want) in [
            (Mapping::spacenavd(), [100, 200, -300, 400, 450, -480]),
            (Mapping::usb(), [100, -300, 200, 400, -480, 450]),
        ] {
            let mut m = Magellan::new(map);
            m.repeat_ns = None;
            m.set_power(true, 0);
            let mut now = POWER_UP_NS;
            let s = SixDofState { range: 500, axes: [100, 200, 300, 400, 450, 480], buttons: 0 };
            let d = ask(&mut m, &mut now, &s, "m3");
            assert_eq!(d, "m3\r".to_string() + std::str::from_utf8(&motion_packet(want)).unwrap());
        }
    }

    /// `z` makes the present deflection the new rest.
    #[test]
    fn zero_takes_the_present_deflection() {
        let (mut m, mut now) = powered();
        let mut s = SixDofState { range: 500, axes: [40, 0, 0, 0, 0, 0], buttons: 0 };
        ask(&mut m, &mut now, &s, "m3");
        drain(&mut m, &mut now, &s);
        assert_eq!(ask(&mut m, &mut now, &s, "z"), "z\r".to_string() + std::str::from_utf8(&motion_packet([0; 6])).unwrap(), "the answer first, then rest");
        s.axes[0] = 40;
        assert_eq!(drain(&mut m, &mut now, &s), "");
    }

    /// A cap held still off centre keeps sending the same packet about 24 times a second; back at rest, one rest packet
    /// and then silence.
    #[test]
    fn held_motion_repeats_and_rest_is_quiet() {
        let mut m = Magellan::new(Mapping::default());
        m.set_power(true, 0);
        let mut now = POWER_UP_NS;
        let mut s = SixDofState { range: 500, ..SixDofState::default() };
        s.axes = [200, 0, 0, 0, 0, 0];
        for b in b"m3\r" {
            m.receive(*b, &s);
        }
        // A second of the line, the host state unchanged: the answer, then motion over and over.
        let end = now + 1_000_000_000;
        while now < end {
            match m.next_byte(now, &s) {
                Some(_) => {}
                None => now = m.due(&s).expect("held motion is always due"),
            }
        }
        let sent = m.packets_d;
        assert!((22..=26).contains(&sent), "{sent} packets in a second");
        s.axes = [0; 6];
        let d = drain(&mut m, &mut now, &s);
        assert!(d.ends_with(std::str::from_utf8(&motion_packet([0; 6])).unwrap()));
        assert_eq!(m.due(&s), None, "silent at rest");
    }

    /// Consecutive motion packets never carry the same Tx (IRIX drops such a packet); rest stays exact.
    #[test]
    fn tx_never_repeats() {
        let mut m = Magellan::new(Mapping::default());
        m.set_power(true, 0);
        let mut now = POWER_UP_NS;
        let mut s = SixDofState { range: 500, ..SixDofState::default() };
        s.axes = [0, 0, 300, 0, 0, 0];
        for b in b"m3\r" {
            m.receive(*b, &s);
        }
        let mut out = Vec::new();
        let end = now + 500_000_000;
        while now < end {
            match m.next_byte(now, &s) {
                Some(b) => out.push(b),
                None => now = m.due(&s).unwrap(),
            }
        }
        let tx: Vec<i32> = out
            .split(|&c| c == b'\r')
            .filter(|p| p.len() == 25 && p[0] == b'd')
            .map(|p| p[1..5].iter().fold(0i32, |v, &c| v << 4 | (c & 15) as i32) - 32768)
            .collect();
        assert!(tx.len() > 5);
        assert!(tx.windows(2).all(|w| w[0] != w[1]), "{tx:?}");
        assert!(tx.iter().all(|t| t.abs() <= 1), "within a count of the real 0: {tx:?}");
        s.axes = [0; 6];
        let d = drain(&mut m, &mut now, &s);
        assert!(d.ends_with(std::str::from_utf8(&motion_packet([0; 6])).unwrap()), "rest is exact");
    }

    /// Keys: three nibbles, key 1 in the lowest bit; mapped host buttons; sent on change, ahead of motion.
    #[test]
    fn keys_are_three_nibbles() {
        assert_eq!(&key_packet(0b1_0000_0001), b"kA0A\r");
        assert_eq!(&key_packet(0x0f0), b"k0?0\r");
        let (mut m, mut now) = powered();
        let mut s = SixDofState { range: 500, ..SixDofState::default() };
        s.buttons = 0b10;
        assert_eq!(drain(&mut m, &mut now, &s), "kB00\r");
        let mut map = Mapping::default();
        map.set_buttons(&[0, 0, 0, 0, 0, 0, 0, 0, 2]).unwrap();
        let mut m = Magellan::new(map);
        m.set_power(true, 0);
        now = POWER_UP_NS;
        assert_eq!(drain(&mut m, &mut now, &s), "k00A\r", "host button 2 as key 9");
    }

    /// The nibble table has even parity, and a packet decodes back the way the drivers read it.
    #[test]
    fn motion_packet_round_trips() {
        assert!(NIBBLE.iter().enumerate().all(|(v, &c)| c & 15 == v as u8 && c.count_ones() % 2 == 0));
        let axes = [1, -1, 7200, -7200, 32767, -32768];
        let p = motion_packet(axes);
        let back: Vec<i32> = (0..6).map(|i| p[1 + i * 4..5 + i * 4].iter().fold(0i32, |v, &c| v << 4 | (c & 15) as i32) - 32768).collect();
        assert_eq!(back, axes);
    }

    #[test]
    fn axes_and_buttons_are_checked() {
        assert!(Mapping::from_names(&["x", "y", "z", "rx", "ry"]).is_err());
        assert!(Mapping::from_names(&["x", "y", "w", "rx", "ry", "rz"]).is_err());
        let m = Mapping::from_names(&["-X", "+y", "z", "rx", "ry", "-rz"]).unwrap();
        assert_eq!((m.axes[0], m.axes[5]), (AxisMap { from: 0, negate: true }, AxisMap { from: 5, negate: true }));
        assert!(Mapping::default().set_buttons(&[1; 13]).is_err());
        assert!(Mapping::default().set_buttons(&[33]).is_err());
    }
}

#[cfg(test)]
mod hw_tests {
    use super::*;

    /// Against a real host device, opt-in: `IRIS_TEST_6DOF=SpacePilot cargo test --lib magellan::hw_tests -- --ignored
    /// --nocapture`. Powers the Spaceball, runs IRIX's start-up commands, then prints what it sends for three seconds;
    /// move the cap to see motion.
    #[test]
    #[ignore]
    fn a_host_device_drives_the_spaceball() {
        let Ok(want) = std::env::var("IRIS_TEST_6DOF") else { return };
        let sb = Spaceball::open(&want, Mapping::default()).expect("open");
        sb.set_modem(ModemOut { dtr: true, rts: true, brk: false });
        std::thread::sleep(std::time::Duration::from_millis(400));
        for cmd in ["", "z", "m0", "nH", "q00", "p00", "z", "vQ", "m3", "bK"] {
            for b in cmd.bytes().chain([b'\r']) {
                sb.send_byte(b);
            }
        }
        let (mut out, until) = (Vec::new(), std::time::Instant::now() + std::time::Duration::from_secs(3));
        while std::time::Instant::now() < until {
            match sb.recv_byte() {
                Ok(b) => out.push(b),
                Err(_) => std::thread::sleep(std::time::Duration::from_millis(2)),
            }
        }
        let text = String::from_utf8_lossy(&out);
        for line in text.split('\r') {
            eprintln!("{line}");
        }
        eprintln!("{}", sb.describe());
        assert!(text.contains("v  SPACEBALL Version 8.20") && text.contains("m3\r") && text.contains("b\r"), "{text:?}");
    }
}
