//! OCTANE Personal Video ("EVO"), the video option board for an XIO slot: a
//! Bridge strapped for GIO ([`Bridge::attach_gio`]) with two VGI1 video DMA
//! chips and the board's own registers behind it.
//!
//! No hardware manual for the board is public. What is here was read out of
//! IRIX 6.5's `evo` and `giobr` drivers, so each statement is what the driver
//! relies on, not a measurement of a board.
//!
//! # How IRIX finds it
//!
//! `giobr` takes a Bridge whose status register has PCI mode clear and reads
//! one word from each of four GIO slots, small-window offset + 4. The low
//! seven bits of each make a byte of a product ID:
//!
//! | offset   | size | byte  | here |
//! |----------|------|-------|------|
//! | 0x200000 | 4 MB | 31:24 | 0x11, the first VGI1 |
//! | 0x600000 | 2 MB | 23:16 | 0x11, the second VGI1 |
//! | 0x700000 | 1 MB | 15:8  | 0x42, the board's ID register |
//! | 0x800000 | 4 MB | 7:0   | 0 |
//!
//! 0x11114200 is the ID `evo` registers for.
//!
//! # Board registers
//!
//! At 0x700000 in blocks of registers 16 bytes apart, the first at +4. The
//! driver reads and writes the ID, revision, miscellaneous and VOC (output
//! controller) registers as words and the byte-wide chips as bytes at the
//! same address. The miscellaneous registers are 16 bits wide: a word write
//! carries the value in its low half and a word read returns it in its high
//! half. Here a read has it in both, the low half being a guess.
//!
//! | offset | block |
//! |--------|-------|
//! | 0x0000 | board ID |
//! | 0x1000 | I2C controller |
//! | 0x2000 | FPGAs: bytes configure them, words reach the registers of a loaded one |
//! | 0x3000, 0x3800 | scalers 1 and 2: an index and a data register |
//! | 0x4000 | colour space converter select |
//! | 0x5000, 0x5800, 0x5c00 | colour space converters 1 to 3 |
//! | 0x6000, 0x6800 | crosspoint muxes 1 and 2 |
//! | 0xb000 | miscellaneous |
//! | 0xe000 | board revision |
//! | 0xf000 | VOC |
//!
//! Those without behaviour here hold what was written.
//!
//! The nine FPGAs load serially: a low pulse on a chip's PROGRAM bit clears it,
//! bytes go to its configuration port, and its DONE bit rises with the last
//! byte of a bitstream of the chip's length. The bitstreams are not looked at.
//!
//! The I2C controller is a PCF8584. On its bus are the SAA7111 decoder and
//! the SAA7185 encoder. The parts a digital camera or breakout box would add
//! are absent, and the driver takes their silence as nothing connected.
//!
//! # Video
//!
//! A `camera` entry at the board's `video` slot is the picture at its inputs:
//! the decoder locks to it, and the VGI1s ([`vgi1`]) take its fields through
//! their scalers to memory. A thread paces that, opens the source when a
//! channel is set up and closes it some seconds after the last is done.
//!
//! # Not modelled
//!
//! The crosspoint muxes, so every capture channel sees the one source,
//! whichever node IRIX has on it: the screen source gives the camera too.
//! Video out. The decoder's picture controls (brightness, hue and so on) and
//! `freeze`. The VGI1 chip ID is a placeholder, which the driver only prints.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};

use crate::config::{CameraDevice, VinoSource, VinoStandard};
use crate::dev::bridge::{Bridge, RawFlash, PIN_WIRING};
use crate::dev::camera::CameraSource;
use crate::dev::i2c::{BusBusy, I2cBus, I2cTarget};
use crate::dev::pcf8584::{self, Pcf8584};
use crate::dev::w1;
use crate::dev::w1::sgi::{board_record_part, BoardRecord};
use crate::devlog::LogModule;
use crate::dlog;
use crate::pci::{PciDma, PciHost};
use crate::snapshot::{field, field_bytes, field_u64_vec, field_u8, StateTable};
use crate::traits::{BusDevice, BusRead16, BusRead32, BusRead64, BusRead8, Device, Resettable, Saveable, BUS_OK};
use crate::video_source::{BlackSource, Field, TestPatternSource, VideoSource, VideoStandard};
use crate::xtalk::Upstream;

/// The device type's name in a config.
pub const NAME: &str = "personal_video";
pub const LABEL: &str = "OCTANE Personal Video";

/// The board's Bridge revision: unknown, Bridge D as a placeholder.
const BRIDGE_REVISION: u32 = 4;
/// The blank part on each flash select, as on [`super::xio_pci`]'s boards.
const BLANK_FLASH_SIZE: u32 = 2 << 20;

/// Small-window offsets of the GIO slots.
const VGI1_BASES: [u64; 2] = [0x20_0000, 0x60_0000];
const BOARD_BASE: u64 = 0x70_0000;
const BOARD_SIZE: u64 = 0x1_0000;

/// Blocks of board registers, as offsets from the board's slot.
mod block {
    pub const ID: usize = 0x0000;
    pub const I2C: usize = 0x1000;
    pub const FPGA_CONFIG: usize = 0x2000;
    /// The scalers in front of the VGI1s: an index register and a data one.
    pub const SCALERS: [usize; 2] = [0x3000, 0x3800];
    pub const MISC: usize = 0xb000;
    pub const REVISION: usize = 0xe000;
}

const BOARD_ID: u32 = 0x42;
/// Revision 2, as real boards' `hinv` lines read ("revision 2.0"). The driver picks
/// its FPGA bitstreams by it, and takes 0 for a prototype.
const BOARD_REVISION: u32 = 2;

/// Registers of the `MISC` block: PROGRAM, a bit per FPGA, and on reads of
/// the other DONE, likewise. Writes to that one are the board reset.
const MISC_PROGRAM: usize = 0x00;
const MISC_DONE: usize = 0x10;
const MISC_SIZE: usize = 0x71 * 16;

/// The length of each FPGA's bitstream on a revision 2 board, in the order of
/// their PROGRAM and DONE bits. Configuration register 16n is FPGA n's.
const BITSTREAMS: [u32; 9] = [0x1ed1, 0x1400, 0x399f, 0x1400, 0x399f, 0x1400, 0x1ed1, 0xb73f, 0x1400];

#[path = "evo_vgi1.rs"]
mod vgi1;
use vgi1::{Scale, Vgi1};

/// Bridge interrupt pins of the VGI1s.
const VGI1_PINS: [u8; 2] = [4, 5];
/// How long the source stays open after the last channel is done with it, so
/// a camera is on only while something captures.
const SOURCE_LINGER: Duration = Duration::from_secs(5);
/// How long the first field waits for a source to have a picture: long enough
/// for a camera to start, so that a capture of one frame is not a black one.
const SOURCE_START: Duration = Duration::from_secs(5);

/// An I2C chip that is a file of byte registers: a write's first byte is the
/// register, and it moves on with each byte after.
struct RegisterChip {
    addr7: u8,
    st: Mutex<ChipState>,
}

struct ChipState {
    regs: [u8; 256],
    at: u8,
    /// The next byte written is the register number.
    selecting: bool,
}

impl RegisterChip {
    fn new(addr7: u8) -> Arc<Self> {
        Arc::new(Self { addr7, st: Mutex::new(ChipState { regs: [0; 256], at: 0, selecting: false }) })
    }

    fn set(&self, reg: u8, val: u8) {
        self.st.lock().regs[reg as usize] = val;
    }

    fn reset(&self) {
        *self.st.lock() = ChipState { regs: [0; 256], at: 0, selecting: false };
    }
}

impl I2cTarget for RegisterChip {
    fn claims(&self, addr7: u8) -> bool {
        addr7 == self.addr7
    }

    fn answers_general_call(&self) -> bool {
        false
    }

    fn start(&self, _addr7: u8, recv: bool) -> bool {
        self.st.lock().selecting = !recv;
        true
    }

    fn send(&self, byte: u8) -> bool {
        let mut st = self.st.lock();
        if std::mem::take(&mut st.selecting) {
            st.at = byte;
        } else {
            let at = st.at;
            dlog!(LogModule::Evo, "evo: i2c {:#x} register {at:#x} = {byte:#x}", self.addr7);
            st.regs[at as usize] = byte;
            st.at = at.wrapping_add(1);
        }
        true
    }

    fn recv(&self) -> u8 {
        let mut st = self.st.lock();
        let at = st.at;
        st.at = at.wrapping_add(1);
        st.regs[at as usize]
    }
}

impl Saveable for RegisterChip {
    fn save_state(&self) -> toml::Value {
        let st = self.st.lock();
        StateTable::new().u8s("regs", &st.regs).u8("at", st.at).u8("selecting", st.selecting as u8).build()
    }

    fn load_state(&self, v: &toml::Value) -> Result<(), String> {
        let regs = field_bytes(v, "regs")?.try_into().map_err(|_| "regs: not 256 registers".to_string())?;
        *self.st.lock() = ChipState { regs, at: field_u8(v, "at")?, selecting: field_u8(v, "selecting")? != 0 };
        Ok(())
    }
}

/// The SAA7111 video decoder and its status register: bit 6 set is no
/// horizontal lock, bit 5 a 60 Hz field rate.
const SAA7111: u8 = 0x24;
const SAA7111_STATUS: u8 = 0x1f;
const SAA7111_UNLOCKED: u8 = 1 << 6;
const SAA7111_60HZ: u8 = 1 << 5;
/// The SAA7185 video encoder.
const SAA7185: u8 = 0x44;

struct State {
    /// The board's registers as written, by offset / 16.
    board: Vec<u32>,
    /// Bytes loaded into each FPGA since its PROGRAM pulse.
    loaded: [u32; 9],
    vgi1: [Vgi1; 2],
    scalers: [Scaler; 2],
}

/// A scaler's registers, reached through an index. Sizes are pairs of bytes,
/// the low one first.
#[derive(Clone, Default)]
struct Scaler {
    index: u8,
    regs: [u8; 32],
}

impl Scaler {
    const LINES_IN: usize = 0;
    const WIDTH_IN: usize = 2;
    const LINES_OUT: usize = 4;
    const WIDTH_OUT: usize = 6;

    fn write(&mut self, off: usize, val: u8) {
        match off {
            0x00 => self.index = val,
            0x10 => self.regs[self.index as usize % 32] = val,
            _ => {}
        }
    }

    /// What it makes of a field of `size`: that itself, until it is set up.
    fn scale(&self, size: (u32, u32)) -> Scale {
        let get = |at: usize| u16::from_le_bytes([self.regs[at], self.regs[at + 1]]) as u32;
        let pair = |i, o, whole| if get(i) == 0 || get(o) == 0 { (whole, whole) } else { (get(i), get(o)) };
        Scale { width: pair(Self::WIDTH_IN, Self::WIDTH_OUT, size.0), lines: pair(Self::LINES_IN, Self::LINES_OUT, size.1) }
    }
}

impl State {
    fn new() -> Self {
        let mut st = Self {
            board: vec![0; (BOARD_SIZE / 16) as usize],
            loaded: [0; 9],
            vgi1: [Vgi1::new(), Vgi1::new()],
            scalers: Default::default(),
        };
        // PROGRAM is active low and idles high.
        st.board[(block::MISC + MISC_PROGRAM) / 16] = 0x1ff;
        st
    }

    fn done(&self) -> u32 {
        self.loaded.iter().zip(BITSTREAMS).enumerate().fold(0, |m, (i, (&n, len))| m | u32::from(n >= len) << i)
    }
}

/// The picture at the board's video inputs.
struct Input {
    camera: CameraDevice,
    standard: VideoStandard,
}

impl Input {
    fn new(camera: CameraDevice) -> Self {
        let standard = match camera.standard {
            VinoStandard::Ntsc => VideoStandard::Ntsc,
            VinoStandard::Pal => VideoStandard::Pal,
        };
        Self { camera, standard }
    }

    /// A field as the decoder samples it, at 13.5 MHz.
    fn field_size(standard: VideoStandard) -> (u32, u32) {
        (720, standard.field_size().1)
    }

    fn open(&self) -> Box<dyn VideoSource> {
        let size = Self::field_size(self.standard);
        let (source, index) = self.camera.end().expect("the config was checked");
        match source {
            VinoSource::Camera => match CameraSource::with_field_size(self.standard, index, size, self.camera.fit) {
                Ok(c) => return Box::new(c),
                Err(e) => eprintln!("{NAME}: camera {index} unavailable ({e}); the picture stays black"),
            },
            VinoSource::TestPattern => return Box::new(TestPatternSource::with_field_size(self.standard, size)),
            VinoSource::Black | VinoSource::Off => {}
        }
        Box::new(BlackSource::with_field_size(self.standard, size))
    }
}

/// The Bridge as the board's chips reach it.
struct Host {
    bridge: std::sync::Weak<Bridge>,
    dma: Arc<dyn PciDma>,
}

/// What is on the Bridge's GIO bus.
///
/// `irq` holds the level last driven on each VGI1's pin, and is held while
/// one is driven so that levels arrive in the order they were worked out. It
/// is taken before `st`, which is never held over a call to the Bridge.
pub struct EvoCard {
    st: Mutex<State>,
    irq: Mutex<[bool; 2]>,
    /// Told of register writes and of a stop; with `st`.
    changed: Condvar,
    host: OnceLock<Host>,
    input: Option<Input>,
    me: std::sync::Weak<EvoCard>,
    running: AtomicBool,
    worker: Mutex<Option<JoinHandle<()>>>,
    i2c: Pcf8584,
    decoder: Arc<RegisterChip>,
    encoder: Arc<RegisterChip>,
}

/// Where a small-window offset goes.
enum Target {
    /// Register `1` of VGI1 `0`.
    Vgi1(usize, usize),
    /// The register's offset in the board's slot, from the block's first.
    Board(usize),
    Nothing,
}

fn decode(addr: u64) -> Target {
    let addr = addr & 0xff_ffff;
    if (BOARD_BASE..BOARD_BASE + BOARD_SIZE).contains(&addr) {
        return Target::Board((addr - BOARD_BASE) as usize & !0xf);
    }
    for (i, base) in VGI1_BASES.into_iter().enumerate() {
        if (base..base + vgi1::SIZE as u64).contains(&addr) {
            return Target::Vgi1(i, (addr - base) as usize & !7);
        }
    }
    Target::Nothing
}

impl EvoCard {
    fn new(input: Option<Input>) -> Self {
        let (decoder, encoder) = (RegisterChip::new(SAA7111), RegisterChip::new(SAA7185));
        let mut bus = I2cBus::new();
        bus.add(decoder.clone());
        bus.add(encoder.clone());
        let card = Self {
            st: Mutex::new(State::new()),
            irq: Mutex::default(),
            changed: Condvar::new(),
            host: OnceLock::new(),
            input,
            me: std::sync::Weak::new(),
            running: AtomicBool::new(false),
            worker: Mutex::default(),
            i2c: Pcf8584::new(bus, BusBusy::default()),
            decoder,
            encoder,
        };
        card.power_on();
        card
    }

    fn board_read(&self, off: usize) -> u32 {
        let v = match off {
            _ if off & !0xfff == block::ID => BOARD_ID,
            _ if off & !0xfff == block::REVISION => BOARD_REVISION,
            _ if off & !0xfff == block::I2C => self.i2c.read_register(i2c_register(off)) as u32,
            _ if off == block::MISC + MISC_DONE * 16 => both_halves(self.st.lock().done()),
            _ if (block::MISC..block::MISC + MISC_SIZE).contains(&off) => both_halves(self.st.lock().board[off / 16]),
            _ => self.st.lock().board[off / 16],
        };
        dlog!(LogModule::Evo, "evo: read {off:#x} -> {v:#x}");
        v
    }

    fn board_write(&self, off: usize, size: usize, val: u32) {
        let mut st = self.st.lock();
        if off & !0xfff == block::FPGA_CONFIG && size == 1 {
            // One line for each bitstream, not for each byte.
            let n = (off - block::FPGA_CONFIG) / 0x100;
            if let Some(&len) = BITSTREAMS.get(n).filter(|_| off & 0xff == 0) {
                st.loaded[n] = st.loaded[n].saturating_add(1);
                if st.loaded[n] == len {
                    dlog!(LogModule::Evo, "evo: FPGA {n} configured");
                }
            }
            return;
        }
        dlog!(LogModule::Evo, "evo: write {off:#x} = {val:#x}");
        if off & !0xfff == block::I2C {
            drop(st);
            return self.i2c.write_register(i2c_register(off), val as u8);
        }
        if off == block::MISC + MISC_PROGRAM * 16 {
            for (n, loaded) in st.loaded.iter_mut().enumerate() {
                if val >> n & 1 == 0 {
                    *loaded = 0;
                }
            }
        }
        for (n, base) in block::SCALERS.into_iter().enumerate() {
            if off & !0x7ff == base {
                st.scalers[n].write(off - base, val as u8);
            }
        }
        st.board[off / 16] = val;
    }

    fn vgi1_read(&self, chip: usize, off: usize) -> u64 {
        let v = self.st.lock().vgi1[chip].read(off);
        dlog!(LogModule::Evo, "evo: VGI1 {chip} read {off:#x} -> {v:#x}");
        v
    }

    /// The bits of `mask` are written.
    fn vgi1_write(&self, chip: usize, off: usize, val: u64, mask: u64) {
        dlog!(LogModule::Evo, "evo: VGI1 {chip} write {off:#x} = {val:#x}");
        self.st.lock().vgi1[chip].write(off, val, mask);
        self.changed.notify_all();
        self.drive_interrupts();
    }

    /// Bring the Bridge's pins to the levels the VGI1s have.
    fn drive_interrupts(&self) {
        let mut driven = self.irq.lock();
        let levels = {
            let st = self.st.lock();
            [st.vgi1[0].interrupting(), st.vgi1[1].interrupting()]
        };
        let Some(bridge) = self.host.get().and_then(|h| h.bridge.upgrade()) else { return };
        for (n, level) in levels.into_iter().enumerate() {
            if std::mem::replace(&mut driven[n], level) != level {
                bridge.set_irq(VGI1_PINS[n], level);
            }
        }
    }

    /// The worker: fields from the source while a channel wants them.
    fn capture(&self) {
        let mut source: Option<Box<dyn VideoSource>> = None;
        let mut scratch = vgi1::Scratch::default();
        let mut last_used = Instant::now();
        let mut opened = Instant::now();
        while self.running.load(Ordering::Acquire) {
            let wanted = {
                let mut st = self.st.lock();
                let wanted = st.vgi1.iter().any(Vgi1::in_use);
                if !wanted && self.running.load(Ordering::Acquire) {
                    self.changed.wait_for(&mut st, Duration::from_secs(1));
                }
                wanted
            };
            if !wanted {
                if source.is_some() && last_used.elapsed() > SOURCE_LINGER {
                    dlog!(LogModule::Evo, "evo: video source closed");
                    source = None;
                }
                continue;
            }
            let source = source.get_or_insert_with(|| {
                dlog!(LogModule::Evo, "evo: video source opened");
                opened = Instant::now();
                self.input.as_ref().map_or_else(|| Box::new(BlackSource::with_field_size(VideoStandard::Ntsc, Input::field_size(VideoStandard::Ntsc))) as _, Input::open)
            });
            if !source.ready() && opened.elapsed() < SOURCE_START {
                std::thread::sleep(Duration::from_millis(10));
                continue;
            }
            let field = source.next_field();
            self.field(source.standard(), &field, &mut scratch);
            last_used = Instant::now();
        }
    }

    /// One field from its beginning to the end of its transfers.
    fn field(&self, standard: VideoStandard, field: &Field, scratch: &mut vgi1::Scratch) {
        let began = Instant::now();
        let period = standard.field_period();
        let line = period * 2 / match standard { VideoStandard::Ntsc => 525, VideoStandard::Pal => 625 };
        let (transfers, scales) = {
            let mut st = self.st.lock();
            for chip in &mut st.vgi1 {
                chip.begin(vgi1::is_second(standard, field.parity), line);
            }
            let size = (field.width, field.height);
            ([st.vgi1[0].transfers(), st.vgi1[1].transfers()], [st.scalers[0].scale(size), st.scalers[1].scale(size)])
        };
        self.drive_interrupts();
        if let Some(host) = self.host.get() {
            for (chip, scale) in transfers.iter().zip(&scales) {
                for t in chip.iter().flatten() {
                    if let Err(e) = t.run(field, scale, &*host.dma, scratch) {
                        dlog!(LogModule::Evo, "evo: field not moved: {e}");
                    }
                }
            }
        }
        // The end comes late in the field, and never before the guest has
        // taken its beginning: the driver counts one against the other.
        {
            let mut st = self.st.lock();
            while self.running.load(Ordering::Acquire) {
                let left = (period * 3 / 4).saturating_sub(began.elapsed());
                if !left.is_zero() {
                    self.changed.wait_for(&mut st, left);
                } else if st.vgi1.iter().all(Vgi1::caught_up) || transfers.iter().flatten().all(Option::is_none) {
                    break;
                } else {
                    self.changed.wait_for(&mut st, period);
                }
            }
            st.vgi1.iter_mut().for_each(Vgi1::finish);
        }
        self.drive_interrupts();
    }

    fn read(&self, addr: u64, size: usize) -> u64 {
        match decode(addr) {
            Target::Vgi1(chip, off) => {
                let shift = 8 * (8 - size as u32 - (addr as u32 & 7));
                self.vgi1_read(chip, off) >> shift & u64::MAX >> (64 - 8 * size)
            }
            Target::Board(off) if addr & 0xc == 4 || size == 8 => self.board_read(off) as u64 & u64::MAX >> (64 - 8 * size),
            _ => 0,
        }
    }

    fn write(&self, addr: u64, size: usize, val: u64) -> u32 {
        match decode(addr) {
            Target::Vgi1(chip, off) => {
                let shift = 8 * (8 - size as u32 - (addr as u32 & 7));
                self.vgi1_write(chip, off, val << shift, u64::MAX >> (64 - 8 * size) << shift);
            }
            Target::Board(off) if addr & 0xc == 4 || size == 8 => self.board_write(off, size, val as u32),
            _ => dlog!(LogModule::Evo, "evo: write to nothing at {addr:#x} /{size} = {val:#x}"),
        }
        BUS_OK
    }
}

/// A 16-bit register as a word read returns it.
fn both_halves(v: u32) -> u32 {
    v << 16 | v & 0xffff
}

/// The board's I2C registers are the PCF8584's two, 16 bytes apart.
fn i2c_register(off: usize) -> u64 {
    if off & 0x10 != 0 { pcf8584::A0_STRIDE } else { 0 }
}

/// Every cycle completes: what a board answers at an address it does not
/// decode is unknown, and reads zero.
impl BusDevice for EvoCard {
    fn read8(&self, addr: u64) -> BusRead8 {
        BusRead8::ok(self.read(addr, 1) as u8)
    }
    fn write8(&self, addr: u64, val: u8) -> u32 {
        self.write(addr, 1, val as u64)
    }
    fn read16(&self, addr: u64) -> BusRead16 {
        BusRead16::ok(self.read(addr & !1, 2) as u16)
    }
    fn write16(&self, addr: u64, val: u16) -> u32 {
        self.write(addr & !1, 2, val as u64)
    }
    fn read32(&self, addr: u64) -> BusRead32 {
        BusRead32::ok(self.read(addr & !3, 4) as u32)
    }
    fn write32(&self, addr: u64, val: u32) -> u32 {
        self.write(addr & !3, 4, val as u64)
    }
    fn read64(&self, addr: u64) -> BusRead64 {
        BusRead64::ok(self.read(addr & !7, 8))
    }
    fn write64(&self, addr: u64, val: u64) -> u32 {
        self.write(addr & !7, 8, val)
    }
}

impl Resettable for EvoCard {
    fn power_on(&self) {
        *self.st.lock() = State::new();
        self.i2c.power_on();
        self.decoder.reset();
        self.encoder.reset();
        self.decoder.set(SAA7111_STATUS, match &self.input {
            None => SAA7111_UNLOCKED,
            Some(Input { standard: VideoStandard::Ntsc, .. }) => SAA7111_60HZ,
            Some(Input { standard: VideoStandard::Pal, .. }) => 0,
        });
        self.drive_interrupts();
    }
}

impl Saveable for EvoCard {
    fn save_state(&self) -> toml::Value {
        let mut t = StateTable::new();
        t.value("i2c", self.i2c.save_state()).value("decoder", self.decoder.save_state()).value("encoder", self.encoder.save_state());
        let st = self.st.lock();
        let board: Vec<u64> = st.board.iter().map(|&v| v as u64).collect();
        t.u64s("board", &board).u32s("loaded", &st.loaded).value("vgi1_0", st.vgi1[0].save()).value("vgi1_1", st.vgi1[1].save());
        for (n, s) in st.scalers.iter().enumerate() {
            t.u8s(&format!("scaler{n}"), &s.regs).u8(&format!("scaler_index{n}"), s.index);
        }
        t.build()
    }

    fn load_state(&self, v: &toml::Value) -> Result<(), String> {
        let words = |key: &str, len: usize| {
            field_u64_vec(v, key).and_then(|w| if w.len() == len { Ok(w) } else { Err(format!("{key}: {} registers, expected {len}", w.len())) })
        };
        let scaler = |n: usize| -> Result<Scaler, String> {
            let regs = field_bytes(v, &format!("scaler{n}"))?.try_into().map_err(|_| format!("scaler{n}: not 32 registers"))?;
            Ok(Scaler { index: field_u8(v, &format!("scaler_index{n}"))?, regs })
        };
        let st = State {
            scalers: [scaler(0)?, scaler(1)?],
            board: words("board", (BOARD_SIZE / 16) as usize)?.into_iter().map(|w| w as u32).collect(),
            loaded: crate::snapshot::field_u32s(v, "loaded")?,
            vgi1: [Vgi1::load(field(v, "vgi1_0")?)?, Vgi1::load(field(v, "vgi1_1")?)?],
        };
        self.decoder.load_state(field(v, "decoder")?)?;
        self.encoder.load_state(field(v, "encoder")?)?;
        self.i2c.load_state(field(v, "i2c")?)?;
        // The Bridge's own state has its pins as they were driven.
        *self.irq.lock() = [st.vgi1[0].interrupting(), st.vgi1[1].interrupting()];
        *self.st.lock() = st;
        Ok(())
    }
}

/// The capture thread runs from start to stop.
impl Device for EvoCard {
    fn step(&self, _cycles: u64) {}

    fn start(&self) {
        if self.running.swap(true, Ordering::AcqRel) {
            return;
        }
        let Some(card) = self.me.upgrade() else { return };
        *self.worker.lock() = Some(std::thread::Builder::new().name("evo-video".into()).spawn(move || card.capture()).expect("a thread for the video board"));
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
}

/// The board: its Bridge, which the machine maps at the board's port, and
/// what is behind it.
pub struct EvoBoard {
    widget: u8,
    bridge: Arc<Bridge>,
    card: Arc<EvoCard>,
}

impl EvoBoard {
    /// A board on Crossbow port `widget`, its Bridge wired up as
    /// [`super::xio_pci::XioPciBoard::new`]'s is.
    /// `camera` is what its video inputs see.
    pub fn new(widget: u8, up: Upstream, camera: Option<CameraDevice>) -> Self {
        let bridge = Bridge::new(up, &PIN_WIRING);
        bridge.set_widget(widget);
        bridge.set_revision(BRIDGE_REVISION);
        // The part number is a real board's; the name on its record is not known.
        let barcode = format!("EMUV{widget:02}");
        let mut wire = w1::Bus::new();
        wire.add(Box::new(board_record_part(
            &BoardRecord { barcode: &barcode, part: "030-1156-003", revision: "A", name: "EVO" },
            0x5145_4d55_5600 | widget as u64,
        )));
        bridge.set_microlan(wire);
        for select in 0..2 {
            bridge.attach_flash(select, Arc::new(RawFlash::new(&[], BLANK_FLASH_SIZE as usize)), BLANK_FLASH_SIZE);
        }
        let card = Arc::new_cyclic(|me| EvoCard { me: me.clone(), ..EvoCard::new(camera.map(Input::new)) });
        bridge.attach_gio(card.clone());
        let host = Host { bridge: Arc::downgrade(&bridge), dma: bridge.dma_for(0) };
        assert!(card.host.set(host).is_ok(), "a new board");
        Self { widget, bridge, card }
    }

    /// The Crossbow port the board is on.
    pub fn widget(&self) -> u8 {
        self.widget
    }

    pub fn bridge(&self) -> &Arc<Bridge> {
        &self.bridge
    }

    pub fn card(&self) -> &Arc<EvoCard> {
        &self.card
    }
}

impl Resettable for EvoBoard {
    fn power_on(&self) {
        self.bridge.reset();
        self.card.power_on();
    }
}

impl Saveable for EvoBoard {
    fn save_state(&self) -> toml::Value {
        StateTable::new().value("bridge", self.bridge.save_state()).value("card", self.card.save_state()).build()
    }

    fn load_state(&self, v: &toml::Value) -> Result<(), String> {
        self.bridge.load_state(field(v, "bridge")?)?;
        self.card.load_state(field(v, "card")?)
    }
}

#[cfg(test)]
#[path = "evo_tests.rs"]
mod tests;
