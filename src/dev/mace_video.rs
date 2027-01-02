//! MACE's video section, and the Analog A/V board ("AV1") for the slot it
//! leads to.
//!
//! MACE has two video-in channels and one video-out channel
//! (`mace_vchan`), at offsets 0x100000, 0x180000 and 0x200000, and an I2C
//! controller at 0x330000, which is VINO's with a configuration register
//! more. Each channel interrupts on a CRIME input of its own, and the timer
//! block has the time and number of its last field (MSC/UST, at +0x38 on).
//!
//! The board carries a SAA7111 decoder and a SAA7185 encoder on that I2C bus.
//! IRIX's `mvp` driver finds it by which chips answer. With no board there is
//! nothing on the bus and no signal, and the channels stay quiet.
//!
//! # Time
//!
//! A thread paces fields by the source, opens it when an input channel is
//! put to use and closes it some seconds after the last is done. IRIX takes
//! only the start-of-field interrupt and expects to find the field before
//! done by then, so a field's end is held until the guest has taken its start.
//!
//! # Not modelled
//!
//! Video out: its fields are timed and its buffers consumed, and the picture
//! goes nowhere. The digital ports and the digital camera (port CD), which
//! have no signal. The decoder's picture controls and input selection: every
//! analog input sees the one source.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock, Weak};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};

use crate::config::CameraDevice;
use crate::dev::crime_mem::{O2Memory, RamWindow};
use crate::dev::i2c::I2cBus;
use crate::dev::mace_ust::MaceUst;
use crate::dev::mace_vchan::{event, reg, Channel, Scratch};
use crate::dev::video_board::{black, Input, RegisterChip, SAA7111, SAA7111_STATUS, SAA7185, SAA7185_STATUS, SOURCE_LINGER, SOURCE_START};
use crate::devlog::LogModule;
use crate::dlog;
use crate::ip32::{MACE_BASE, MACE_UST_MSC};
use crate::irq::IrqLine;
use crate::snapshot::{field, field_bool, field_u64, StateTable};
use crate::traits::{Device, Resettable, Saveable};
use crate::video_source::{Field, FieldParity, VideoSource, VideoStandard};

/// The board's device type in a config.
pub const NAME: &str = "av1";
pub const LABEL: &str = "O2 Analog A/V board";

const CHANNELS: [u32; 3] = [MACE_BASE + 0x10_0000, MACE_BASE + 0x18_0000, MACE_BASE + 0x20_0000];
const OUT: usize = 2;
const I2C: u32 = MACE_BASE + 0x33_0000;
/// The channels' MSC/UST registers.
const MSC_UST: u32 = MACE_UST_MSC + 0x38;
/// MACE's revision, in bits 35:32 of the output channel's hardware register:
/// `hinv` on a real O2 says "MVP unit 0 version 1.4", and this is the 1.
const REVISION: u64 = 1 << 32;
const HARDWARE_BITS: u64 = 0x7f_ffff;

/// The controller's control register.
mod i2c {
    pub const NOT_IDLE: u8 = 1 << 0;
    pub const READ: u8 = 1 << 1;
    pub const HOLD: u8 = 1 << 2;
    pub const NACK: u8 = 1 << 5;
}

/// The I2C controller. Transfers complete at once, so it is never busy.
struct I2c {
    config: u8,
    control: u8,
    data: u8,
    nack: bool,
    bus: I2cBus,
}

impl I2c {
    fn new() -> Self {
        Self { config: 0, control: 0, data: 0, nack: false, bus: I2cBus::new() }
    }

    fn release(&mut self) {
        self.bus.end();
        self.control &= !i2c::NOT_IDLE;
    }

    fn reset(&mut self) {
        self.release();
        (self.config, self.control, self.data, self.nack) = (0, 0, 0, false);
    }

    fn send(&mut self) {
        self.nack = if self.bus.busy() {
            !self.bus.send(self.data)
        } else {
            let addr = self.data >> 1;
            self.bus.scan(addr);
            !(self.bus.busy() && self.bus.start_selected(addr, self.data & 1 != 0, true))
        };
        if self.control & i2c::HOLD == 0 {
            self.release();
        }
    }

    fn read(&self, off: u32) -> u64 {
        match off {
            0x00 | 0x08 => self.config as u64 & 0xf | 3 << 4,
            0x10 => (self.control | if self.nack { i2c::NACK } else { 0 }) as u64,
            0x18 => self.data as u64,
            _ => 0,
        }
    }

    fn write(&mut self, off: u32, val: u8) {
        match off {
            0x00 | 0x08 => {
                self.config = val;
                if val & 1 != 0 {
                    self.release();
                    (self.control, self.nack) = (0, false);
                }
            }
            0x10 => {
                self.control = val & (i2c::NOT_IDLE | i2c::READ | i2c::HOLD);
                if val & i2c::NOT_IDLE == 0 {
                    self.release();
                    self.nack = false;
                } else if val & i2c::READ != 0 {
                    self.data = if self.bus.busy() { self.bus.recv() } else { 0xff };
                    if val & i2c::HOLD == 0 {
                        self.release();
                    }
                }
            }
            0x18 => {
                self.data = val;
                // Sent whatever NOT_IDLE says: the driver idles the bus with
                // HOLD alone and writes on.
                if self.control & i2c::READ == 0 {
                    self.send();
                }
            }
            _ => {}
        }
    }
}

struct State {
    channels: [Channel; 3],
    i2c: I2c,
}

/// The board in the slot.
struct Board {
    decoder: Arc<RegisterChip>,
    encoder: Arc<RegisterChip>,
    /// What its analog inputs see.
    input: Option<Input>,
}

impl Board {
    fn reset(&self) {
        self.decoder.reset();
        self.encoder.reset();
        self.decoder.set(SAA7111_STATUS, Input::decoder_status(self.input.as_ref()));
    }
}

/// `irq` holds the level last driven on each line, and is held while one is
/// driven so that levels arrive in the order they were worked out. It is
/// taken before `st`. `memory` is held while a field is written: a channel
/// switched off waits for it, after which nothing more reaches its buffers.
pub struct MaceVideo {
    st: Mutex<State>,
    irq: Mutex<[bool; 3]>,
    memory: Mutex<()>,
    /// Told of a stop, of a write that changes what the thread has to do,
    /// and, while a field waits for the guest, of every write and status
    /// read; with `st`.
    changed: Condvar,
    /// The thread is at the end of a field, waiting for the guest to take
    /// what the field left.
    in_field: AtomicBool,
    lines: OnceLock<[IrqLine; 3]>,
    board: OnceLock<Board>,
    ram: Arc<O2Memory>,
    ust: Arc<MaceUst>,
    me: Weak<MaceVideo>,
    running: AtomicBool,
    worker: Mutex<Option<JoinHandle<()>>>,
}

/// What the thread holds from field to field.
struct Worker {
    window: RamWindow,
    scratch: Scratch,
    source: Option<Box<dyn VideoSource>>,
    opened: Instant,
    last_used: Instant,
    /// Paces the output channel while no input is in use.
    clock: Option<Box<dyn VideoSource>>,
}

impl MaceVideo {
    pub fn new(ram: Arc<O2Memory>, ust: Arc<MaceUst>) -> Arc<Self> {
        Arc::new_cyclic(|me| Self {
            st: Mutex::new(State { channels: [Channel::new(false), Channel::new(false), Channel::new(true)], i2c: I2c::new() }),
            irq: Mutex::default(),
            memory: Mutex::default(),
            changed: Condvar::new(),
            in_field: AtomicBool::new(false),
            lines: OnceLock::new(),
            board: OnceLock::new(),
            ram,
            ust,
            me: me.clone(),
            running: AtomicBool::new(false),
            worker: Mutex::default(),
        })
    }

    /// The channels' interrupts, in channel order.
    pub fn connect_irq(&self, lines: [IrqLine; 3]) {
        assert!(self.lines.set(lines).is_ok(), "connected once");
    }

    /// Put the Analog A/V board in the slot, with `camera` at its inputs.
    pub fn install_board(&self, camera: Option<CameraDevice>) {
        let board = Board {
            decoder: RegisterChip::new(SAA7111, LogModule::Mvp),
            encoder: RegisterChip::write_only(SAA7185, LogModule::Mvp, SAA7185_STATUS),
            input: camera.map(Input::new),
        };
        board.reset();
        {
            let bus = &mut self.st.lock().i2c.bus;
            bus.add(board.decoder.clone());
            bus.add(board.encoder.clone());
        }
        assert!(self.board.set(board).is_ok(), "one slot");
    }

    /// Which register `addr` is, if it is one of these.
    fn decode(addr: u32) -> Option<Target> {
        let addr = addr & !7;
        if (MSC_UST..MSC_UST + 24).contains(&addr) {
            return Some(Target::MscUst(((addr - MSC_UST) / 8) as usize));
        }
        if (I2C..I2C + 0x20).contains(&addr) {
            return Some(Target::I2c(addr - I2C));
        }
        CHANNELS.iter().position(|b| (*b..b + reg::END).contains(&addr)).map(|n| Target::Channel(n, addr - CHANNELS[n]))
    }

    pub fn contains(addr: u32) -> bool {
        Self::decode(addr).is_some()
    }

    /// Whether channel `n`'s source has a signal: port AB from the decoder
    /// has the board's; the digital ports have none. The output makes its own.
    fn signal(&self, st: &State, n: usize) -> bool {
        if n == OUT {
            return st.channels[OUT].get(reg::CONFIG) & 1 != 0;
        }
        let source = st.channels[n].get(reg::CONFIG) >> 2 & 3;
        let hardware = st.channels[OUT].get(reg::HARDWARE);
        source == 0 && hardware & 3 == 1 && self.board.get().is_some_and(|b| b.input.is_some())
    }

    pub fn read(&self, addr: u32) -> u64 {
        let v = match Self::decode(addr) {
            Some(Target::MscUst(n)) => self.st.lock().channels[n].msc_ust(),
            Some(Target::I2c(off)) => self.st.lock().i2c.read(off),
            Some(Target::Channel(OUT, reg::HARDWARE)) => self.st.lock().channels[OUT].get(reg::HARDWARE) & HARDWARE_BITS | REVISION,
            Some(Target::Channel(n, off)) => {
                let mut st = self.st.lock();
                let signal = self.signal(&st, n);
                let v = st.channels[n].read(off, signal);
                drop(st);
                if off == reg::STATUS {
                    if self.in_field.load(Ordering::Acquire) {
                        self.changed.notify_all();
                    }
                    self.drive_interrupts();
                }
                v
            }
            None => 0,
        };
        dlog!(LogModule::Mvp, "mvp: read {:#x} -> {v:#x}", addr - MACE_BASE);
        v
    }

    pub fn write(&self, addr: u32, val: u64) {
        dlog!(LogModule::Mvp, "mvp: write {:#x} = {val:#x}", addr - MACE_BASE);
        match Self::decode(addr) {
            Some(Target::MscUst(n)) => self.st.lock().channels[n].set_msc_ust(val),
            Some(Target::I2c(off)) => self.st.lock().i2c.write(off, val as u8),
            Some(Target::Channel(n, off)) => {
                // The thread sleeps while no channel wants fields: IRIX writes
                // these registers all the time, and only a write that changes
                // the answer has anything to tell it.
                let (before, stopped, after) = {
                    let mut st = self.st.lock();
                    let before = self.wanted(&st);
                    let stopped = st.channels[n].write(off, val);
                    (before, stopped, self.wanted(&st))
                };
                if stopped {
                    drop(self.memory.lock());
                }
                if before != after || self.in_field.load(Ordering::Acquire) {
                    self.changed.notify_all();
                }
                self.drive_interrupts();
            }
            None => {}
        }
    }

    /// A 32-bit read is the half `addr` names; STATUS has nothing in its upper
    /// one, and a read of that takes no event.
    pub fn read32(&self, addr: u32) -> u32 {
        match (addr & 4, Self::decode(addr)) {
            (0, Some(Target::Channel(_, reg::STATUS))) => 0,
            (0, _) => (self.read(addr) >> 32) as u32,
            _ => self.read(addr) as u32,
        }
    }

    pub fn write32(&self, addr: u32, val: u32) {
        let old = match Self::decode(addr) {
            Some(Target::Channel(n, off)) => self.st.lock().channels[n].get(off),
            Some(Target::MscUst(n)) => self.st.lock().channels[n].msc_ust(),
            Some(Target::I2c(_)) if addr & 4 == 0 => return,
            _ => 0,
        };
        self.write(addr, if addr & 4 == 0 { old & 0xffff_ffff | (val as u64) << 32 } else { old & !0xffff_ffff | val as u64 });
    }

    /// Bring CRIME's inputs to the levels the channels have.
    fn drive_interrupts(&self) {
        let Some(lines) = self.lines.get() else { return };
        let mut driven = self.irq.lock();
        let levels = { let st = self.st.lock(); [0, 1, 2].map(|n| st.channels[n].interrupting()) };
        for (n, level) in levels.into_iter().enumerate() {
            if std::mem::replace(&mut driven[n], level) != level {
                lines[n].set(level);
            }
        }
    }

    /// Whether an input channel, and any at all, has use for fields.
    fn wanted(&self, st: &State) -> (bool, bool) {
        let input = (0..OUT).any(|n| st.channels[n].in_use() && self.signal(st, n));
        (input, input || st.channels[OUT].in_use())
    }

    /// The thread: fields while a channel wants them.
    fn run(&self) {
        let now = Instant::now();
        let mut w = Worker { window: self.ram.window(), scratch: Scratch::default(), source: None, opened: now, last_used: now, clock: None };
        while self.running.load(Ordering::Acquire) {
            let (input, any) = {
                let mut st = self.st.lock();
                let wanted = self.wanted(&st);
                if !wanted.1 && self.running.load(Ordering::Acquire) {
                    self.changed.wait_for(&mut st, Duration::from_secs(1));
                }
                wanted
            };
            if input {
                w.last_used = Instant::now();
            } else if w.source.is_some() && w.last_used.elapsed() > SOURCE_LINGER {
                dlog!(LogModule::Mvp, "mvp: video source closed");
                w.source = None;
            }
            if any {
                self.next_field(&mut w, input);
            } else {
                w.clock = None;
            }
        }
    }

    /// Wait for the source's next field and take it through the channels.
    fn next_field(&self, w: &mut Worker, input: bool) {
        let board_input = self.board.get().and_then(|b| b.input.as_ref());
        let source = if input {
            w.source.get_or_insert_with(|| {
                dlog!(LogModule::Mvp, "mvp: video source opened");
                w.opened = Instant::now();
                board_input.expect("a channel has a signal").open(NAME)
            })
        } else {
            w.clock.get_or_insert_with(|| black(board_input.map_or(VideoStandard::Ntsc, |i| i.standard)))
        };
        if !source.ready() && w.opened.elapsed() < SOURCE_START {
            std::thread::sleep(Duration::from_millis(10));
            return;
        }
        let field = source.next_field();
        let standard = source.standard();
        self.field(standard, &field, &mut w.window, &mut w.scratch);
    }

    /// One field from its beginning to the end of its transfers.
    fn field(&self, standard: VideoStandard, field: &Field, window: &mut RamWindow, scratch: &mut Scratch) {
        let began = Instant::now();
        // The odd field is the one sent first, which in 525-line video has
        // the lower line of each pair.
        let even = match standard {
            VideoStandard::Ntsc => field.parity == FieldParity::Even,
            VideoStandard::Pal => field.parity == FieldParity::Odd,
        };
        let ust = self.ust.counter() as u32;
        window.begin();
        {
            let mut st = self.st.lock();
            for n in 0..3 {
                if st.channels[n].in_use() && self.signal(&st, n) {
                    let window = &*window;
                    st.channels[n].begin(even, ust, |at| page_list(window, at));
                }
            }
        }
        self.drive_interrupts();
        let mut overflow = [false; 3];
        for (n, overflow) in overflow.iter_mut().enumerate().take(OUT) {
            let _memory = self.memory.lock();
            // Read again: the guest may have stopped it since.
            let Some(t) = self.st.lock().channels[n].moving() else { continue };
            *overflow = !t.run(field, standard, window, scratch);
            dlog!(LogModule::Mvp, "mvp: channel {n} {} field, {:?} at format {:#x}{}", if even { "even" } else { "odd" }, t.size(),
                t.config >> 10 & 7, if *overflow { ", past its last page" } else { "" });
        }
        window.end();
        let end = standard.field_period() * 3 / 4;
        {
            // Before the lock: a write or a read that comes earlier is seen
            // by the first check below.
            self.in_field.store(true, Ordering::Release);
            let mut st = self.st.lock();
            while self.running.load(Ordering::Acquire) {
                let left = end.saturating_sub(began.elapsed());
                if !left.is_zero() {
                    self.changed.wait_for(&mut st, left);
                } else if !st.channels.iter().any(|c| c.moving().is_some() && c.waiting()) {
                    break;
                } else {
                    self.changed.wait_for(&mut st, end);
                }
            }
            self.in_field.store(false, Ordering::Release);
            for (c, overflow) in st.channels.iter_mut().zip(overflow) {
                c.finish(overflow);
            }
        }
        self.drive_interrupts();
    }
}

enum Target {
    /// Register `1` of channel `0`.
    Channel(usize, u32),
    MscUst(usize),
    I2c(u32),
}

/// The 32 page numbers of the list at `at`; none where there is no memory.
fn page_list(ram: &RamWindow, at: u32) -> [u16; 32] {
    std::array::from_fn(|i| ram.dma_offset(at + 2 * i as u32).map_or(0, |p| ram.get_be(p, 2) as u16))
}

impl Resettable for MaceVideo {
    fn power_on(&self) {
        {
            let mut st = self.st.lock();
            st.channels = [Channel::new(false), Channel::new(false), Channel::new(true)];
            st.i2c.reset();
        }
        if let Some(b) = self.board.get() {
            b.reset();
        }
        self.drive_interrupts();
    }
}

impl Saveable for MaceVideo {
    fn save_state(&self) -> toml::Value {
        let st = self.st.lock();
        let mut t = StateTable::new();
        for (n, c) in st.channels.iter().enumerate() {
            t.value(&format!("channel{n}"), c.save());
        }
        let c = &st.i2c;
        let (selected, broadcast) = c.bus.selection();
        t.u8s("i2c", &[c.config, c.control, c.data, c.nack as u8])
            .u64("i2c_selected", selected.iter().fold(0, |m, n| m | 1 << n))
            .bool("i2c_broadcast", broadcast);
        if let Some(b) = self.board.get() {
            t.value("decoder", b.decoder.save_state()).value("encoder", b.encoder.save_state());
        }
        t.build()
    }

    fn load_state(&self, v: &toml::Value) -> Result<(), String> {
        if let Some(b) = self.board.get() {
            b.decoder.load_state(field(v, "decoder").map_err(|_| "the snapshot's machine had no A/V board")?)?;
            b.encoder.load_state(field(v, "encoder")?)?;
        } else if field(v, "decoder").is_ok() {
            return Err("the snapshot's machine had an A/V board".into());
        }
        {
            let mut st = self.st.lock();
            for (n, c) in st.channels.iter_mut().enumerate() {
                c.load(field(v, &format!("channel{n}"))?)?;
            }
            let [config, control, data, nack] = crate::snapshot::field_u8s(v, "i2c")?;
            let selected = field_u64(v, "i2c_selected")?;
            let places: Vec<usize> = (0..64).filter(|n| selected >> n & 1 != 0).collect();
            let c = &mut st.i2c;
            c.bus.restore_selection(&places, field_bool(v, "i2c_broadcast")?)?;
            (c.config, c.control, c.data, c.nack) = (config, control, data, nack != 0);
        }
        self.drive_interrupts();
        Ok(())
    }
}

/// The thread runs from start to stop.
impl Device for MaceVideo {
    fn step(&self, _cycles: u64) {}

    fn start(&self) {
        if self.running.swap(true, Ordering::AcqRel) {
            return;
        }
        let Some(video) = self.me.upgrade() else { return };
        *self.worker.lock() = Some(std::thread::Builder::new().name("mace-video".into()).spawn(move || { crate::thread_affinity::favour(); video.run() }).expect("a thread for MACE video"));
    }

    fn stop(&self) {
        {
            let _st = self.st.lock();
            self.running.store(false, Ordering::Release);
        }
        self.changed.notify_all();
        if let Some(w) = self.worker.lock().take() {
            let _ = w.join();
        }
    }

    fn is_running(&self) -> bool {
        self.running.load(Ordering::Acquire)
    }

    fn register_commands(&self) -> Vec<(String, String)> {
        vec![("mvp".to_string(), "MACE video: mvp status".to_string())]
    }

    fn execute_command(&self, cmd: &str, args: &[&str], mut w: Box<dyn std::io::Write + Send>) -> Result<(), String> {
        if cmd != "mvp" || !matches!(args, [] | ["status"]) {
            return Err("Usage: mvp status".to_string());
        }
        let st = self.st.lock();
        let board = match self.board.get() {
            None => "no A/V board".to_string(),
            Some(b) => format!("{LABEL}, {}", b.input.as_ref().map_or("nothing at its inputs".to_string(), |i| format!("{:?} signal", i.standard))),
        };
        writeln!(w, "{board}").ok();
        for (n, c) in st.channels.iter().enumerate() {
            writeln!(w, "{}: control {:#x} status {:#x} config {:#x} next {:#x} field {} {}{}", ["in 1", "in 2", "out"][n], c.get(reg::CONTROL),
                c.get(reg::STATUS), c.get(reg::CONFIG), c.get(reg::NEXT_DESC), c.msc_ust() >> 32,
                if c.get(reg::CONTROL) & event::DMA != 0 { "DMA on" } else { "DMA off" }, if self.signal(&st, n) { ", signal" } else { "" }).ok();
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "mace_video_tests.rs"]
mod tests;
