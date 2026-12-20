// Derived from MAME's xbox_usb.cpp and xbox_usb.h (the OHCI host controller),
// BSD-3-Clause, copyright Samuele Zannoli.

//! The Lucent USS-312 USB controller: two root ports, OHCI registers and
//! descriptor processing through the PCI bridge's DMA interface.
//!
//! The Fuel's root ports are empty, as on a machine with nothing plugged in.
//! The tests plug a function into a port with `attach` and drive the
//! descriptor and packet scheduling engine through it. Isochronous
//! traffic, suspend/resume, external hubs, USB storage and legacy keyboard/SMI
//! routing are unsupported. Scheduling uses synthetic work units rather than
//! wire time. Register behavior follows OpenHCI 1.0a and the USS-312 revision 5
//! data sheet.
//!
//! Ported from src/mame/shared/xbox_usb.cpp and xbox_usb.h in MAME,
//! revision 2ee9b1e30299b122b131cab0bd7912abc2b095ba.

use crate::hptimer::{Timer, TimerManager};
use crate::irq::IrqLine;
use crate::pci::{Bar, PciConfig, PciConfigPolicy, PciDma, PciFunction, PciFunctionState, PCI_INTA};
use crate::snapshot::{field, field_u32, field_u32s, field_u64, field_u8, field_u8s, StateTable};
use crate::traits::{Device, Resettable, Saveable};
use parking_lot::{Mutex, MutexGuard};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Pid {
    Setup = 0,
    Out = 1,
    In = 2,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UsbPacket {
    pub endpoint: u8,
    pub pid: Pid,
    pub toggle: bool,
    /// IN requests name capacity; OUT and SETUP carry their bytes.
    pub capacity: usize,
    pub data: Vec<u8>,
    pub time_ms: u64,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UsbOutcome {
    Ack(Vec<u8>),
    Nak,
    Stall,
    NoResponse,
    CrcError,
    BitStuffError,
}
pub trait UsbFunction: Send + Sync {
    fn reset(&self);
    fn address(&self) -> u8;
    fn low_speed(&self) -> bool {
        false
    }
    fn transact(&self, packet: UsbPacket) -> UsbOutcome;
    /// The function's state for a snapshot of the controller it is plugged
    /// into; `None` for a function that cannot save it, which refuses the
    /// snapshot ([`Ohci::snapshot_blocker`]).
    fn snapshot_state(&self) -> Option<toml::Value> {
        None
    }
    /// Load what [`UsbFunction::snapshot_state`] saved.
    fn restore_state(&self, _state: &toml::Value) -> Result<(), String> {
        Err("this USB function has no snapshot state".into())
    }
}

mod engine;
pub mod hid;
mod schedule;

const EVENTS: u32 = 0x4000_007f;
const WDH: u32 = 2;
const UE: u32 = 16;
const RHSC: u32 = 64;
const PPS: u32 = 0x100;
const CHANGES: u32 = 0x1f0000;
/// The state lock as a frame holds it: it lets go around every DMA transfer
/// and USB transaction, and takes the lock back after.
type Guard<'a> = MutexGuard<'a, State>;
struct State {
    r: [u32; 23],
    ports: [Option<Arc<dyn UsbFunction>>; 2],
    low_speed: [bool; 2],
    reset_ms: [u8; 2],
    done_delay: u8,
    now_ms: u64,
    active_fi: u32,
    bit_credit: u64,
    /// The level last driven onto the line; `None` until the first drive
    /// after a reset, which always reaches the line.
    out: Option<bool>,
}
impl State {
    fn new() -> Self {
        let mut r = [0; 23];
        r[0] = 0x110;
        r[13] = 0x2edf;
        r[17] = 0x628;
        r[18] = 0x1000_0902;
        r[19] = 0x60000;
        Self {
            r,
            ports: [None, None],
            low_speed: [false; 2],
            reset_ms: [0; 2],
            done_delay: 7,
            now_ms: 0,
            active_fi: 0x2edf,
            bit_credit: 0,
            out: None,
        }
    }
    fn soft_reset(&mut self) {
        let control = (self.r[1] & 0x300) | 0xc0;
        let keep = [self.r[18], self.r[19], self.r[20], self.r[21], self.r[22]];
        let ports = self.ports.clone();
        let low_speed = self.low_speed;
        let resets = self.reset_ms;
        let time = self.now_ms;
        *self = Self::new();
        self.r[1] = control;
        self.r[18..23].copy_from_slice(&keep);
        self.ports = ports;
        self.low_speed = low_speed;
        self.reset_ms = resets;
        self.now_ms = time;
    }
    fn irq(&self) -> bool {
        self.r[1] & 0x100 == 0 && self.r[4] & 0x80000000 != 0 && self.r[3] & self.r[4] & EVENTS != 0
    }
    fn powered(&self, p: usize) -> bool {
        self.r[18] & 0x200 != 0 || self.r[21 + p] & PPS != 0
    }
    fn individual(&self, p: usize) -> bool {
        self.r[18] & 0x100 != 0 && self.r[19] & (1 << (17 + p)) != 0
    }
    fn power(&mut self, p: usize, on: bool) {
        if self.r[18] & 0x200 != 0 || on {
            self.r[21 + p] |= PPS;
            if self.ports[p].is_some() && self.r[21 + p] & 1 == 0 {
                self.r[21 + p] |= 1 | 0x10000 | if self.low_speed[p] { 0x200 } else { 0 };
                self.r[3] |= RHSC;
            }
        } else {
            let previous = self.r[21 + p];
            self.r[21 + p] &= !(PPS | 0x17);
            if previous & 1 != 0 {
                self.r[21 + p] |= 0x10000;
            }
            if previous & 2 != 0 {
                self.r[21 + p] |= 0x20000;
            }
            if previous & 3 != 0 {
                self.r[3] |= RHSC;
            }
            self.reset_ms[p] = 0;
        }
    }
}

pub struct Ohci {
    pci: PciFunctionState,
    state: Mutex<State>,
    running: AtomicBool,
    /// The frame timer. Its clock is the machine's, so the guest's idea of a
    /// millisecond and the controller's agree.
    timer: Timer,
    /// Machine clock reading at the last frame boundary counted; `u64::MAX` while stopped.
    anchor: AtomicU64,
    /// Frames counted from the clock that no thread has run yet.
    owed: AtomicU64,
    /// A thread is running frames. Frames run one at a time, in order, on
    /// whichever thread finds them owed and this clear; the others leave
    /// theirs to it.
    busy: AtomicBool,
    /// While stopped: how far past its last frame boundary the clock was
    /// when the controller stopped (or as a snapshot recorded it), in ns.
    /// Start puts the anchor that far back, so a stop, a snapshot and a load
    /// keep the frames' phase against the machine clock.
    phase: AtomicU64,
}
impl Ohci {
    pub fn new(tm: &Arc<TimerManager>) -> Arc<Self> {
        let config = PciConfig::new_with_policy(
            0x11c1,
            0x5802,
            0x0c0310,
            0x10,
            [
                Bar::Mem(0x1000),
                Bar::Unused,
                Bar::Unused,
                Bar::Unused,
                Bar::Unused,
                Bar::Unused,
            ],
            PCI_INTA,
            PciConfigPolicy {
                status: 0x0200,
                status_w1c_mask: 0x8000,
                command_mask: 0x0006,
                latency_mask: 0,
                cache_line_mask: 0,
                registers: &[],
            },
        );
        config.set_subsystem_identity(0xffff_ffff);
        Arc::new_cyclic(|me| Self {
            pci: PciFunctionState::new(config),
            state: Mutex::new(State::new()),
            running: AtomicBool::new(false),
            timer: Timer::new(tm, me, |h: &Ohci, _| h.sync_clock()),
            anchor: AtomicU64::new(u64::MAX),
            owed: AtomicU64::new(0),
            busy: AtomicBool::new(false),
            phase: AtomicU64::new(0),
        })
    }
    /// Deliver every frame boundary the clock has passed. Every register
    /// access calls this, so a read sees the frame count the guest's own
    /// clock implies, however late the timer ran.
    pub fn sync_clock(&self) {
        let now = self.timer.now();
        let mut elapsed = 0;
        let _ = self.anchor.try_update(Ordering::AcqRel, Ordering::Acquire, |at| {
            elapsed = now.saturating_sub(at) / 1_000_000;
            (elapsed != 0).then(|| at + elapsed * 1_000_000)
        });
        if elapsed != 0 {
            self.advance_frames(elapsed);
            self.rearm();
        }
    }
    /// Arm the frame timer only while frames have an effect (a port reset, a done head,
    /// an enabled list or an SOF/FNO interrupt); idle, an access catches up.
    fn rearm(&self) {
        let s = self.state.lock();
        let busy = s.reset_ms != [0; 2]
            || s.r[12] != 0
            || (s.r[1] & 0xc0 == 0x80 && s.r[3] & UE == 0 && ((s.r[1] & 0x34 != 0 && s.ports.iter().any(Option::is_some)) || s.r[4] & 0x24 != 0));
        let anchor = self.anchor.load(Ordering::Acquire);
        self.timer.set_due((busy && anchor != u64::MAX).then(|| anchor + 1_000_000));
    }
    /// Drive the line to the level the state gives, under the state lock,
    /// when it differs from the level last driven. The lock orders the
    /// levels as the state changed; the parent never calls back down.
    fn drive_irq(&self) {
        let mut s = self.state.lock();
        let level = s.irq();
        if s.out != Some(level) {
            s.out = Some(level);
            if let Some(line) = self.pci.irq() {
                line.set(level);
            }
        }
    }
    /// Plug a function into a root port.
    pub fn attach(&self, port: usize, function: Arc<dyn UsbFunction>) -> Result<(), String> {
        if port >= 2 {
            return Err("OHCI has two ports".into());
        }
        if self.state.lock().ports[port].is_some() {
            return Err("OHCI port occupied".into());
        }
        let low_speed = function.low_speed();
        function.reset();
        {
            let mut s = self.state.lock();
            if s.ports[port].is_some() {
                return Err("OHCI port occupied".into());
            }
            if s.powered(port) {
                s.r[21 + port] |= 1 | 0x10000;
            }
            s.low_speed[port] = low_speed;
            if low_speed {
                s.r[21 + port] |= 0x200;
            }
            s.ports[port] = Some(function);
            s.r[3] |= RHSC;
        }
        self.drive_irq();
        self.rearm();
        Ok(())
    }
    pub fn detach(&self, port: usize) -> Result<(), String> {
        if port >= 2 {
            return Err("OHCI has two ports".into());
        }
        {
            let mut s = self.state.lock();
            let enabled = s.r[21 + port] & 2;
            s.ports[port] = None;
            s.low_speed[port] = false;
            s.reset_ms[port] = 0;
            s.r[21 + port] =
                (s.r[21 + port] & PPS) | 0x10000 | if enabled != 0 { 0x20000 } else { 0 };
            s.r[3] |= RHSC;
        }
        self.drive_irq();
        self.rearm();
        Ok(())
    }
    /// Deterministic millisecond ticks; the timer and `sync_clock` deliver the same ticks from the clock.
    pub fn advance_frames(&self, count: u64) {
        if count != 0 {
            self.owed.fetch_add(count, Ordering::AcqRel);
        }
        // Whoever wins `busy` runs every frame owed, including ones another
        // thread adds meanwhile. Checking `owed` again after letting go of
        // `busy` catches frames added just as the runner finished.
        while self.owed.load(Ordering::Acquire) != 0 && !self.busy.swap(true, Ordering::Acquire) {
            loop {
                let n = self.owed.swap(0, Ordering::AcqRel);
                if n == 0 {
                    break;
                }
                for _ in 0..n {
                    if !self.running.load(Ordering::Acquire) {
                        break;
                    }
                    self.frame();
                    self.drive_irq();
                }
            }
            self.busy.store(false, Ordering::Release);
        }
    }
    fn frame(&self) {
        let s = &mut self.state.lock();
        s.now_ms = s.now_ms.wrapping_add(1);
        for p in 0..2 {
            if s.reset_ms[p] != 0 {
                s.reset_ms[p] -= 1;
                if s.reset_ms[p] == 0 {
                    s.r[21 + p] = (s.r[21 + p] & !16) | 2 | (1 << 20);
                    s.r[3] |= RHSC;
                }
            }
        }
        if s.r[1] & 0xc0 != 0x80 || s.r[3] & UE != 0 {
            return;
        }
        s.bit_credit += 12000;
        while s.bit_credit >= u64::from((s.active_fi & 0x3fff) + 1) {
            s.bit_credit -= u64::from((s.active_fi & 0x3fff) + 1);
            s.active_fi = s.r[13];
            if self.schedule(s).is_err() {
                s.r[3] |= UE;
                s.bit_credit = 0;
                self.pci.config().set_status_bits(0x8000);
                break;
            }
        }
    }
}
impl PciFunction for Ohci {
    fn state(&self) -> &PciFunctionState {
        &self.pci
    }
    fn attached(&self) {
        self.drive_irq();
    }
    fn reset(&self) {
        Resettable::power_on(self);
    }
    fn bar_read(&self, bar: usize, off: u32, width: usize) -> u32 {
        if bar != 0 || width != 4 || off & 3 != 0 || off > 0x58 {
            crate::dlog!(
                crate::devlog::LogModule::Usb,
                "ohci unsupported read at register offset {off:#x}, width {width}"
            );
            return 0;
        }
        self.sync_clock();
        let s = self.state.lock();
        let i = (off / 4) as usize;
        if i == 5 {
            s.r[4]
        } else if i == 21 || i == 22 {
            s.r[i] | if s.r[18] & 0x200 != 0 { PPS } else { 0 }
        } else {
            s.r[i]
        }
    }
    fn bar_write(&self, bar: usize, off: u32, val: u32, width: usize) {
        if bar != 0 || width != 4 || off & 3 != 0 || off > 0x58 {
            crate::dlog!(
                crate::devlog::LogModule::Usb,
                "ohci unsupported write at register offset {off:#x}, width {width}"
            );
            return;
        }
        self.sync_clock();
        let mut reset = None;
        {
            let mut s = self.state.lock();
            match off / 4 {
                1 => {
                    let old = s.r[1];
                    s.r[1] = val & 0x7ff;
                    if val & 0xc0 == 0x80 && old & 0xc0 != 0x80 {
                        // OpenHCI 1.0a 6.2.1, 7.3.2, 7.3.3: entering
                        // UsbOperational loads HcFmRemaining from the frame
                        // interval and increments HcFmNumber, with no SOF at
                        // the load; the first follows one frame later. The
                        // free-running clock's phase therefore restarts here.
                        s.bit_credit = 0;
                        s.active_fi = s.r[13];
                        s.r[14] = (s.r[13] & 0x8000_0000) | (s.r[13] & 0x3fff);
                        let old_frame = s.r[15] as u16;
                        let frame = old_frame.wrapping_add(1);
                        s.r[15] = u32::from(frame);
                        if (old_frame ^ frame) & 0x8000 != 0 {
                            s.r[3] |= 32;
                        }
                        if self.anchor.load(Ordering::Acquire) != u64::MAX {
                            self.anchor.store(self.timer.now(), Ordering::Release);
                        }
                    }
                    if val & 0xc0 == 0 && old & 0xc0 != 0 {
                        s.r[18] = 0x10000902;
                        for p in 0..2 {
                            s.power(p, false);
                        }
                    }
                    if val & 0xc0 == 0x40 || val & 0xc0 == 0xc0 {
                        crate::dlog!(
                            crate::devlog::LogModule::Usb,
                            "ohci suspend/resume timing unsupported at control register offset 0x04"
                        );
                    }
                }
                2 => {
                    if val & 1 != 0 {
                        s.soft_reset();
                    } else {
                        s.r[2] |= val & 6;
                        if val & 8 != 0 {
                            s.r[3] |= 1 << 30;
                        }
                    }
                }
                3 => s.r[3] &= !(val & EVENTS),
                4 => s.r[4] |= val & (EVENTS | 0x80000000),
                5 => s.r[4] &= !(val & (EVENTS | 0x80000000)),
                6 => s.r[6] = val & !255,
                7..=11 => s.r[(off / 4) as usize] = val & !15,
                13 => s.r[13] = val & 0xffff3fff,
                16 => s.r[16] = val & 0x3fff,
                17 => s.r[17] = val & 0xfff,
                18 => {
                    s.r[18] = (s.r[18] & !0xff001b00) | (val & 0xff001b00);
                    if val & 0x200 != 0 {
                        for p in 0..2 {
                            s.power(p, true);
                        }
                    }
                }
                19 => s.r[19] = val & 0x60006,
                20 => {
                    if val & (1 << 15) != 0 {
                        s.r[20] |= 1 << 15;
                    }
                    if val & (1 << 31) != 0 {
                        s.r[20] &= !(1 << 15);
                    }
                    if val & (1 << 17) != 0 {
                        s.r[20] &= !(1 << 17);
                    }
                    if s.r[18] & 0x200 == 0 {
                        for p in 0..2 {
                            if !s.individual(p) {
                                if val & 1 != 0 {
                                    s.power(p, false);
                                }
                                if val & (1 << 16) != 0 {
                                    s.power(p, true);
                                }
                            }
                        }
                    }
                }
                21 | 22 => {
                    let p = (off / 4 - 21) as usize;
                    let i = 21 + p;
                    s.r[i] &= !(val & CHANGES);
                    if val & 1 != 0 {
                        s.r[i] &= !2;
                    }
                    if val & 2 != 0 {
                        if s.r[i] & 1 != 0 && s.powered(p) {
                            s.r[i] |= 2;
                        } else {
                            s.r[i] |= 1 << 16;
                        }
                    }
                    if val & 12 != 0 {
                        crate::dlog!(
                            crate::devlog::LogModule::Usb,
                            "ohci port suspend/resume unsupported at port register offset {:#x}",
                            0x54 + p * 4
                        );
                    }
                    if val & 16 != 0 {
                        if s.r[i] & 1 != 0 && s.powered(p) {
                            s.r[i] |= 16;
                            s.r[i] &= !2;
                            s.reset_ms[p] = 10;
                            reset = s.ports[p].clone();
                        } else {
                            s.r[i] |= 1 << 16;
                        }
                    }
                    if s.individual(p) && s.r[18] & 0x200 == 0 {
                        if val & PPS != 0 {
                            s.power(p, true);
                        }
                        if val & 0x200 != 0 {
                            s.power(p, false);
                        }
                    }
                    if s.r[i] & CHANGES != 0 {
                        s.r[3] |= RHSC;
                    }
                }
                _ => {
                    crate::dlog!(
                        crate::devlog::LogModule::Usb,
                        "ohci write to read-only register offset {off:#x}"
                    );
                }
            }
        }
        if let Some(f) = reset {
            f.reset();
        }
        self.drive_irq();
        self.rearm();
    }
}
impl Resettable for Ohci {
    fn power_on(&self) {
        let ports = {
            let mut s = self.state.lock();
            let ports = s.ports.clone();
            let low_speed = s.low_speed;
            *s = State::new();
            s.ports = ports.clone();
            s.low_speed = low_speed;
            ports
        };
        for f in ports.into_iter().flatten() {
            f.reset();
        }
        self.phase.store(0, Ordering::Release);
        self.drive_irq();
    }
}
impl Device for Ohci {
    fn start(&self) {
        if self.running.swap(true, Ordering::AcqRel) {
            return;
        }
        let phase = self.phase.swap(0, Ordering::AcqRel);
        self.anchor.store(self.timer.now().saturating_sub(phase), Ordering::Release);
        self.rearm();
        self.timer.start();
    }
    fn stop(&self) {
        self.sync_clock();
        self.running.store(false, Ordering::Release);
        let anchor = self.anchor.swap(u64::MAX, Ordering::AcqRel);
        if anchor != u64::MAX {
            self.phase.store(self.timer.now().saturating_sub(anchor), Ordering::Release);
        }
        self.timer.set_due(None);
        self.timer.stop();
        // A frame another thread is running finishes before stop returns.
        while self.busy.load(Ordering::Acquire) {
            std::hint::spin_loop();
        }
    }
    fn is_running(&self) -> bool {
        self.running.load(Ordering::Acquire)
    }
    fn step(&self, _: u64) {}
}

impl Ohci {
    /// Why the controller cannot be saved now, if it cannot: a function on
    /// a root port that has no snapshot state, or a frame still running on
    /// another thread (the machine is not stopped).
    pub fn snapshot_blocker(&self) -> Option<String> {
        if self.busy.load(Ordering::Acquire) {
            return Some("OHCI: a frame is running".into());
        }
        let s = self.state.lock();
        s.ports.iter().enumerate().find_map(|(p, f)| {
            f.as_ref().filter(|f| f.snapshot_state().is_none()).map(|_| format!("OHCI: the function on root port {p} cannot be saved"))
        })
    }
}

// The controller's state for a snapshot: the operational registers, the
// frame engine (the frame counter, the remaining bit credit and the frame
// interval in force, the done-queue delay, each port's reset countdown), the
// level last driven onto INTA, the frame clock's phase against the machine
// clock, and the state of the function on each root port. The PCI header is
// the bus's to save. Which functions are plugged in is the board's; a load
// onto other ports is refused. Descriptors and the HCCA live in guest
// memory, and a transfer never spans frames, so nothing is in flight
// between frames. The level is restored without driving the line: the
// bridge's saved wire levels carry it.
impl Saveable for Ohci {
    fn save_state(&self) -> toml::Value {
        let anchor = self.anchor.load(Ordering::Acquire);
        let phase = if anchor == u64::MAX { self.phase.load(Ordering::Acquire) } else { self.timer.now().saturating_sub(anchor) };
        let s = self.state.lock();
        let ports = s
            .ports
            .iter()
            .map(|f| match f {
                None => toml::Value::Boolean(false),
                Some(f) => f.snapshot_state().unwrap_or(toml::Value::Boolean(true)),
            })
            .collect();
        StateTable::new()
            .u32s("r", &s.r)
            .u8s("reset_ms", &s.reset_ms)
            .u8("done_delay", s.done_delay)
            .u64("now_ms", s.now_ms)
            .u32("active_fi", s.active_fi)
            .u64("bit_credit", s.bit_credit)
            .u8("out", s.out.map_or(0, |level| 1 + u8::from(level)))
            .u64("phase", phase)
            .value("ports", toml::Value::Array(ports))
            .build()
    }

    fn load_state(&self, v: &toml::Value) -> Result<(), String> {
        let r = field_u32s::<23>(v, "r")?;
        let reset_ms = field_u8s::<2>(v, "reset_ms")?;
        let done_delay = field_u8(v, "done_delay")?;
        let now_ms = field_u64(v, "now_ms")?;
        let active_fi = field_u32(v, "active_fi")?;
        let bit_credit = field_u64(v, "bit_credit")?;
        let out = match field_u8(v, "out")? {
            0 => None,
            1 => Some(false),
            2 => Some(true),
            n => return Err(format!("out: {n} is not a level")),
        };
        let phase = field_u64(v, "phase")?;
        let saved = field(v, "ports")?.as_array().ok_or("ports: not a list")?;
        if saved.len() != 2 {
            return Err(format!("ports: {} entries, expected 2", saved.len()));
        }
        let ports = self.state.lock().ports.clone();
        for (p, (f, state)) in ports.iter().zip(saved).enumerate() {
            match (f, state.as_bool()) {
                (None, Some(false)) => {}
                (Some(_), Some(true)) => return Err(format!("root port {p}: the saved function has no state")),
                (Some(f), None) => f.restore_state(state).map_err(|e| format!("root port {p}: {e}"))?,
                _ => return Err(format!("root port {p}: the saved controller has another function plugged in")),
            }
        }
        {
            let mut s = self.state.lock();
            s.r = r;
            s.reset_ms = reset_ms;
            s.done_delay = done_delay;
            s.now_ms = now_ms;
            s.active_fi = active_fi;
            s.bit_credit = bit_credit;
            s.out = out;
        }
        // Normally loaded stopped, for start to place the anchor; a running
        // controller takes the phase at once.
        if self.anchor.load(Ordering::Acquire) == u64::MAX {
            self.phase.store(phase, Ordering::Release);
        } else {
            self.anchor.store(self.timer.now().saturating_sub(phase), Ordering::Release);
            self.rearm();
        }
        Ok(())
    }
}

#[cfg(test)]
mod register_tests {
    use super::*;
    use crate::pci::PciFunction;
    use crate::traits::Resettable;

    #[test]
    fn lucent_identity_and_reset_contract() {
        let hc = Ohci::new(&Arc::new(TimerManager::new()));
        assert_eq!(hc.state().config().read(0), 0x5802_11c1);
        assert_eq!(hc.state().config().read(2), 0x0c03_1010);
        assert_eq!(hc.state().config().read(11), 0xffff_ffff);
        assert_eq!(hc.state().config().read(1), 0x0200_0000);
        assert_eq!(hc.bar_read(0, 0, 4), 0x110);
        assert_eq!(hc.bar_read(0, 0x10, 4), 0);
        assert_eq!(hc.bar_read(0, 0x34, 4), 0x2edf);
        assert_eq!(hc.bar_read(0, 0x48, 4), 0x1000_0902);
        assert_eq!(hc.bar_read(0, 0x4c, 4), 0x0006_0000);
        for p in [0x54, 0x58] {
            assert_eq!(hc.bar_read(0, p, 4), 0);
        }
        hc.bar_write(0, 0x10, 0xffff_ffff, 4);
        hc.bar_write(0, 0x08, 1, 4);
        assert_eq!(hc.bar_read(0, 0x10, 4), 0);
        assert_eq!(hc.bar_read(0, 0x04, 4) & 0xc0, 0xc0);
        hc.power_on();
        assert_eq!(hc.bar_read(0, 0x04, 4), 0);
    }
}

#[cfg(test)]
#[path = "ohci/tests.rs"]
mod tests;

#[cfg(test)]
#[path = "ohci/hid_tests.rs"]
mod hid_tests;
