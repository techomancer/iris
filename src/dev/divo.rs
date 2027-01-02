//! SGI's Digital Video Option ("DIVO"): serial digital video in and out on an
//! XIO board, for the Octane, Origin and Onyx2.
//!
//! No hardware manual is public. This is what IRIX's `divo` driver and the
//! board's own firmware image rely on, read from their object code, and only
//! as far as the driver can tell: the firmware's processor is not emulated,
//! what it does for the driver is.
//!
//! # The board
//!
//! A Bridge with two PCI devices, SGI LINCs (10a9:0002), at device 0 (pipe 0,
//! video in) and device 2 (pipe 1, video out). The driver takes the board's
//! part number from its one-wire record, and maps both LINCs' 128 MB BARs as
//! one 256 MB range, so pipe 1's must follow pipe 0's.
//!
//! In a LINC's BAR:
//!
//! | offset | what |
//! |---|---|
//! | 0x0440_0000 + n * 0x1_0000 | mailbox slot n of 32: a 64-bit command |
//! | 0x04c0_0800 | the video chip's PCI ID, 0x000810a9, which the driver checks |
//! | 0x0500_0608 | a byte store restarts the board's time counter |
//! | 0x0780_0000 | control: bits 3:2 hold the processor in reset |
//! | 0x0780_0018 | interrupts to the host, written 1 to clear |
//! | 0x0780_0020 | their mask, 1 is masked |
//!
//! Everything else stores what is written to it.
//!
//! # Commands
//!
//! The driver puts commands in the slots in turn, and reads how far the
//! firmware has come from the status page in host memory. The firmware's
//! answers go to a ring of 128-byte messages in host memory, each with an
//! interrupt. Command numbers are in [`cmd`], messages in [`msg`].
//!
//! # Transfers
//!
//! A descriptor is an 80-byte header and the bus addresses of the pages of an
//! image. The firmware takes one for each image, says so, moves the image and
//! says that too, with the time and the count of the field it began in.
//!
//! # Not modelled
//!
//! Audio, compression, SDTI, VITC and the crosspoint: both links in carry the
//! one input. A new board's flash has no firmware: IRIX writes it, and it lasts
//! from run to run if the device has a `flash` file.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock, Weak};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use parking_lot::{Condvar, Mutex};

use crate::config::CameraDevice;
use crate::dev::sflash::storage::FlashBacking;
use crate::dev::bridge::{Bridge, RawFlash, DEV_64BIT_DEVICE, DEV_SWAP_PROGRAMMED, PIN_WIRING};
use crate::dev::video_board::{self, Input, SOURCE_LINGER, SOURCE_START};
use crate::dev::w1;
use crate::dev::w1::sgi::{board_record_part, BoardRecord};
use crate::devlog::LogModule;
use crate::dlog;
use crate::pci::{Bar, DevFn, PciConfig, PciFunction, PciFunctionState, PCI_INTA};
use crate::snapshot::{field, field_bool, field_u32, field_u64, field_u64_vec, StateTable};
use crate::syphon_out::Picture;
use crate::traits::{Device, Resettable, Saveable};
use crate::video_source::{Field, FieldParity, VideoSource, VideoStandard};
use crate::xtalk::Upstream;

#[path = "divo_image.rs"]
mod image;
use image::{Format, Frame};
#[path = "divo_flash.rs"]
mod flash;
use flash::Flash;

/// The file with both pipes' flash, one after the other, and where a pipe's begins.
type Store = (Arc<Mutex<FlashBacking>>, usize);

/// The device type's name in a config.
pub const NAME: &str = "divo";
pub const LABEL: &str = "Digital Video Option (DIVO)";
/// The Syphon server for the board's video output.
const OUTPUT: &str = "DIVO";

const VENDOR_SGI: u16 = 0x10a9;
const DEVICE_LINC: u16 = 2;
/// The PCI device of each pipe on this variant of the board.
const PIPE_SLOTS: [u8; 2] = [0, 2];
const BAR_SIZE: u32 = 0x0800_0000;
/// Unknown, Bridge D as a placeholder.
const BRIDGE_REVISION: u32 = 4;
const BLANK_FLASH_SIZE: u32 = 0x1_0000;

const MAILBOX: u32 = 0x0440_0000;
const MAILBOX_SLOTS: u32 = 32;
const VIDEO_CHIP_ID: (u32, u32) = (0x04c0_0800, 0x0008_10a9);
const TIME_RESTART: u32 = 0x0500_0608;
const CONTROL: u32 = 0x0780_0000;
const CONTROL_RESET: u32 = 3 << 2;
const INT_STATUS: u32 = 0x0780_0018;
const INT_MASK: u32 = 0x0780_0020;
const INT_HOST: u32 = 1 << 20;
const FLASH: u32 = 0x07c0_0000;

/// Bytes in a message, a status page's part that is used, and a descriptor's header.
const MESSAGE: usize = 128;
const STATUS: usize = 24;
const HEADER: usize = 80;
/// A driver never has more than two descriptors out; this only bounds a wrong one.
const MAX_DESCRIPTORS: usize = 16;

/// Mailbox commands, bits 63:58.
mod cmd {
    pub const WRITE_BYTE: u32 = 0;
    pub const WRITE_HALF: u32 = 1;
    pub const WRITE_WORD: u32 = 2;
    pub const CONTROL: u32 = 3;
    pub const PAGE_SIZE: u32 = 8;
    pub const RING_ADDR: u32 = 9;
    pub const RING_ENTRIES: u32 = 0xa;
    pub const RING_READ: u32 = 0xb;
    pub const STATUS_ADDR: u32 = 0xc;
    pub const UST_PARAMS: u32 = 0xd;
    pub const READ_BYTE: u32 = 0x10;
    pub const READ_HALF: u32 = 0x11;
    pub const READ_WORD: u32 = 0x12;
    pub const ECHO: u32 = 0x13;
    /// A list of commands in host memory.
    pub const BLOCK: u32 = 0x20;
    pub const DESCRIPTOR: u32 = 0x21;
    pub const PACKER: u32 = 0x23;
    pub const DESCRIPTOR_2: u32 = 0x24;
    pub const AUDIO_PACKER: u32 = 0x25;
    pub const ABORT: u32 = 0x26;
    pub const PACKER_2: u32 = 0x27;
    pub const AUDIO_PACKER_2: u32 = 0x28;
}

/// Message types: one bit each, set in the mask for the ones the driver wants.
mod msg {
    pub const EVEN_FIELD: u32 = 0x100;
    pub const ODD_FIELD: u32 = 0x200;
    pub const TRANSFERRED: u32 = 0x8000;
    pub const SKIP: u32 = 0x1_0000;
    pub const REPEAT: u32 = 0x2_0000;
    pub const ECHO: u32 = 0x0100_0000;
    pub const VALUE: u32 = 0x0400_0000;
    pub const BLOCK_DONE: u32 = 0x0800_0000;
    pub const DESCRIPTOR_DONE: u32 = 0x1000_0000;
    pub const PACKER_DONE: u32 = 0x2000_0000;
    pub const AUDIO_PACKER_DONE: u32 = 0x4000_0000;
    /// What the firmware sends whatever the driver asked for: the ends of transfers and answers to commands.
    pub const ALWAYS: u32 = 0xef03_8882;
}

/// Control numbers ([`cmd::CONTROL`], bits 57:52).
pub mod ctrl {
    pub const WIDTH: usize = 0;
    pub const HEIGHT: usize = 1;
    pub const WORDS_PER_LINE: usize = 2;
    pub const CAPTURE_TYPE: usize = 6;
    pub const COLOR_SPACE: usize = 0x11;
    pub const VIDEO_TOGGLE: usize = 0x13;
    pub const MASK: usize = 0x15;
    pub const MASK_2: usize = 0x1c;
    pub const COUNT: usize = 64;
}

/// `bits` bits of a command from bit `from`, counted from the top.
fn part(c: u64, from: u32, bits: u32) -> u64 {
    c << from >> (64 - bits)
}

/// The address in a command: bits 63:56, and 47:7.
fn address(c: u64) -> u64 {
    part(c, 15, 8) << 56 | part(c, 23, 41) << 7
}

/// An image to move.
#[derive(Clone, Debug, PartialEq)]
struct Descriptor {
    index: u32,
    pages: Vec<u64>,
    /// Its header, for an image out: the first word is its size in words.
    header: Vec<u32>,
}

struct State {
    regs: BTreeMap<u32, u32>,
    /// The half of a mailbox slot that has come, by slot: the high word, the low.
    half: [[Option<u32>; 2]; MAILBOX_SLOTS as usize],
    running: bool,
    status_addr: u64,
    ring_addr: u64,
    ring_entries: u32,
    ring_at: u32,
    sequence: u32,
    page_size: u32,
    ns_per_tick: u32,
    /// The board's time counter: `time_base_ns` when `time_from` was, on
    /// the host's clock. A restored snapshot sets the base.
    time_from: Instant,
    time_base_ns: u64,
    ctrl: [u64; ctrl::COUNT],
    /// The packer's program, which has the layout of a pixel in memory.
    packer: Vec<u8>,
    descriptors: VecDeque<Descriptor>,
    next_index: u32,
    fields: u64,
    flash: Flash,
}

impl State {
    fn new() -> Self {
        State {
            regs: BTreeMap::from([(INT_MASK, u32::MAX)]),
            half: Default::default(),
            running: false,
            status_addr: 0,
            ring_addr: 0,
            ring_entries: 0,
            ring_at: 0,
            sequence: 0,
            page_size: 16384,
            ns_per_tick: 1,
            time_from: Instant::now(),
            time_base_ns: 0,
            ctrl: [0; ctrl::COUNT],
            packer: Vec::new(),
            descriptors: VecDeque::new(),
            next_index: 0,
            fields: 0,
            flash: Flash::factory(),
        }
    }

    fn reg(&self, at: u32) -> u32 {
        match at {
            _ if at == VIDEO_CHIP_ID.0 => VIDEO_CHIP_ID.1,
            FLASH..BAR_SIZE => u32::from_be_bytes([0, 1, 2, 3].map(|i| self.flash.read(at - FLASH + i))),
            _ => self.regs.get(&at).copied().unwrap_or(0),
        }
    }

    fn interrupting(&self) -> bool {
        self.reg(INT_STATUS) & !self.reg(INT_MASK) != 0
    }

    fn ticks(&self) -> u64 {
        self.time_ns() / self.ns_per_tick.max(1) as u64
    }

    fn time_ns(&self) -> u64 {
        self.time_base_ns + self.time_from.elapsed().as_nanos() as u64
    }

    fn moving(&self) -> bool {
        self.running && (self.ctrl[ctrl::VIDEO_TOGGLE] & 1 != 0 || !self.descriptors.is_empty())
    }

    /// The firmware starts afresh. The LINC's own registers stay.
    fn restart(&mut self) {
        let (regs, flash) = (std::mem::take(&mut self.regs), std::mem::take(&mut self.flash));
        *self = State { regs, flash, time_from: self.time_from, time_base_ns: self.time_base_ns, running: true, ..State::new() };
    }
}

/// One LINC, and what its processor does.
pub struct Pipe {
    n: usize,
    me: Weak<Pipe>,
    pci: PciFunctionState,
    bridge: OnceLock<Weak<Bridge>>,
    input: Option<Arc<Input>>,
    st: Mutex<State>,
    store: Option<Store>,
    /// The state changed in a way the thread may wait for.
    changed: Condvar,
    /// The level the interrupt pin has. Taken before `st`.
    irq: Mutex<bool>,
    running: AtomicBool,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl Pipe {
    fn new(n: usize, input: Option<Arc<Input>>, flash: Flash, store: Option<Store>) -> Arc<Self> {
        let bars = [Bar::Mem(BAR_SIZE), Bar::Unused, Bar::Unused, Bar::Unused, Bar::Unused, Bar::Unused];
        Arc::new_cyclic(|me| Pipe {
            n,
            me: me.clone(),
            pci: PciFunctionState::new(PciConfig::new(VENDOR_SGI, DEVICE_LINC, 0x04_0000, 1, bars, PCI_INTA)),
            bridge: OnceLock::new(),
            input,
            st: Mutex::new(State { flash, ..State::new() }),
            store,
            changed: Condvar::new(),
            irq: Mutex::new(false),
            running: AtomicBool::new(false),
            worker: Mutex::new(None),
        })
    }

    /// Write a part of the flash to its file, if it has one.
    fn keep_flash(&self, flash: &Flash, part: std::ops::Range<usize>) {
        let Some((file, from)) = &self.store else { return };
        let mut file = file.lock();
        let mut failed = None;
        flash.each_piece(part, |at, bytes| {
            if failed.is_none() {
                failed = file.write_range(from + at, bytes).err();
            }
        });
        if let Some(e) = failed {
            // The driver sees a sector written; the file is only its copy.
            log::warn!("divo: the flash file could not be written: {e}");
        }
    }

    /// The address the processor used: the Bridge, in the order its register
    /// for the device asks for, has moved a narrow access to another lane.
    fn aimed(&self, off: u32, width: usize) -> u32 {
        let order = self.bridge.get().and_then(Weak::upgrade).map_or(0, |b| b.register(0x204 + 8 * PIPE_SLOTS[self.n] as u32));
        if order & DEV_SWAP_PROGRAMMED != 0 {
            return off;
        }
        off ^ (if order & DEV_64BIT_DEVICE != 0 { 8 } else { 4 } - width as u32)
    }

    /// The board is a big-endian one: with nothing swapped, memory's bytes
    /// come to the 64-bit bus with each doubleword reversed.
    fn read_host(&self, at: u64, data: &mut [u8]) -> bool {
        let ok = self.pci.dma().is_some_and(|d| d.dma_read(at, data).is_ok());
        data.chunks_exact_mut(8).for_each(<[u8]>::reverse);
        if !ok {
            dlog!(LogModule::Divo, "divo{}: nothing at {at:#x}", self.n);
        }
        ok
    }

    fn write_host(&self, at: u64, data: &mut [u8]) -> bool {
        data.chunks_exact_mut(8).for_each(<[u8]>::reverse);
        let ok = self.pci.dma().is_some_and(|d| d.dma_write(at, data).is_ok());
        if !ok {
            dlog!(LogModule::Divo, "divo{}: nothing at {at:#x}", self.n);
        }
        ok
    }

    fn drive_interrupt(&self) {
        let mut driven = self.irq.lock();
        let level = self.st.lock().interrupting();
        if std::mem::replace(&mut *driven, level) != level {
            if let Some(line) = self.pci.irq() {
                line.set(level);
            }
        }
    }

    /// Send the host a message, unless it does not want its kind.
    fn tell(&self, st: &mut State, words: &[u32]) {
        let wanted = msg::ALWAYS | (st.ctrl[ctrl::MASK] | st.ctrl[ctrl::MASK_2]) as u32;
        if words[0] & !wanted != 0 || st.ring_addr == 0 || st.ring_entries == 0 {
            return;
        }
        let mut m = [0u8; MESSAGE];
        let ends = [st.sequence, 1];
        for (at, w) in words.iter().enumerate().chain([(30, &ends[0]), (31, &ends[1])]) {
            m[4 * at..4 * at + 4].copy_from_slice(&w.to_be_bytes());
        }
        dlog!(LogModule::Divo, "divo{}: message {} {words:x?}", self.n, st.ring_at);
        self.write_host(st.ring_addr + st.ring_at as u64 * MESSAGE as u64, &mut m);
        st.ring_at = (st.ring_at + 1) % st.ring_entries;
        st.sequence = st.sequence.wrapping_add(1);
        *st.regs.entry(INT_STATUS).or_default() |= INT_HOST;
    }

    /// Bring the status page up to date; `slot` is the last mailbox slot read.
    fn post_status(&self, st: &State, slot: u32) {
        if st.status_addr == 0 {
            return;
        }
        let (ust, msc) = (st.ticks(), st.fields);
        let mut page = [0u8; STATUS];
        for (at, w) in [(ust >> 32) as u32, ust as u32, (msc >> 32) as u32, msc as u32, msc as u32, slot].iter().enumerate() {
            page[4 * at..4 * at + 4].copy_from_slice(&w.to_be_bytes());
        }
        self.write_host(st.status_addr, &mut page);
    }

    fn command(&self, st: &mut State, c: u64) {
        let what = part(c, 0, 6) as u32;
        let low = c as u32;
        if what != cmd::RING_READ {
            dlog!(LogModule::Divo, "divo{}: command {what:#x} {c:#018x}", self.n);
        }
        let index = part(c, 13, 2) as u32;
        match what {
            cmd::WRITE_BYTE | cmd::WRITE_HALF | cmd::WRITE_WORD => {
                st.regs.insert(part(c, 6, 26) as u32, low);
            }
            cmd::CONTROL => self.control(st, part(c, 6, 6) as usize, part(c, 12, 52)),
            cmd::PAGE_SIZE => st.page_size = low & 0xffff,
            cmd::RING_ADDR => st.ring_addr = address(c),
            cmd::RING_ENTRIES => (st.ring_entries, st.ring_at, st.sequence) = (low, 0, 0),
            cmd::RING_READ => {}
            cmd::STATUS_ADDR => st.status_addr = address(c),
            cmd::UST_PARAMS => st.ns_per_tick = part(c, 6, 32) as u32,
            cmd::READ_BYTE | cmd::READ_HALF | cmd::READ_WORD => {
                let v = st.reg(low & 0x03ff_ffff);
                self.tell(st, &[msg::VALUE, v, 0]);
            }
            cmd::ECHO => self.tell(st, &[msg::ECHO, low]),
            cmd::BLOCK => {
                let mut list = vec![0u8; 8 * part(c, 6, 7) as usize];
                if self.read_host(address(c), &mut list) {
                    for c in list.as_chunks::<8>().0 {
                        let c = u64::from_be_bytes(*c);
                        // A list in a list would have no end.
                        if part(c, 0, 6) as u32 != cmd::BLOCK {
                            self.command(st, c);
                        }
                    }
                }
                self.tell(st, &[msg::BLOCK_DONE, 0, index]);
            }
            cmd::DESCRIPTOR | cmd::DESCRIPTOR_2 => {
                let mut bytes = vec![0u8; HEADER + 8 * part(c, 6, 9) as usize];
                if !self.read_host(address(c), &mut bytes) || st.descriptors.len() == MAX_DESCRIPTORS {
                    return;
                }
                let (header, pages) = bytes.split_at(HEADER);
                let index = st.next_index;
                st.next_index ^= 1;
                let d = Descriptor {
                    index,
                    header: header.as_chunks().0.iter().map(|w| u32::from_be_bytes(*w)).collect(),
                    pages: pages.as_chunks().0.iter().map(|p| u64::from_be_bytes(*p)).collect(),
                };
                dlog!(LogModule::Divo, "divo{}: image {index}: {} pages from {:#x?}, header {:x?}", self.n, d.pages.len(), d.pages.first(), d.header);
                st.descriptors.push_back(d);
                self.tell(st, &[msg::DESCRIPTOR_DONE, index]);
            }
            cmd::PACKER | cmd::PACKER_2 => {
                let mut program = vec![0u8; 0x500];
                self.read_host(address(c), &mut program);
                dlog!(LogModule::Divo, "divo{}: packer {index} {:02x?}", self.n, program);
                st.packer = program;
                self.tell(st, &[msg::PACKER_DONE, index]);
            }
            cmd::AUDIO_PACKER | cmd::AUDIO_PACKER_2 => self.tell(st, &[msg::AUDIO_PACKER_DONE, index]),
            cmd::ABORT => st.descriptors.clear(),
            _ => {}
        }
    }

    fn control(&self, st: &mut State, n: usize, v: u64) {
        let was = std::mem::replace(&mut st.ctrl[n], v);
        // Off lets the images it has go through: the driver waits for them.
        if n == ctrl::VIDEO_TOGGLE && v & !was & 1 != 0 {
            st.next_index = 0;
        }
    }

    /// The next field's beginning.
    fn begin(&self, second: bool) {
        {
            let mut st = self.st.lock();
            st.fields += 1;
            let slot = st.regs.get(&MAILBOX).copied().unwrap_or(MAILBOX_SLOTS - 1);
            self.post_status(&st, slot);
            self.tell(&mut st, &[if second { msg::ODD_FIELD } else { msg::EVEN_FIELD }]);
        }
        self.drive_interrupt();
    }

    fn standard(&self) -> VideoStandard {
        self.input.as_ref().map_or(VideoStandard::Ntsc, |i| i.standard)
    }

    /// The pipe's thread: a field at a time, from the input while one is wanted.
    fn work(&self) {
        let mut source: Option<Box<dyn VideoSource>> = None;
        let mut server = None;
        let mut frame = Frame::default();
        let (mut last_used, mut opened, mut due) = (Instant::now(), Instant::now(), Instant::now());
        let mut parity = false;
        while self.running.load(Ordering::Acquire) {
            let moving = {
                let mut st = self.st.lock();
                if !st.running {
                    self.changed.wait_for(&mut st, Duration::from_secs(1));
                    due = Instant::now();
                    continue;
                }
                st.moving()
            };
            let period = self.standard().field_period();
            let mut field = None;
            if self.n == 0 && moving {
                let s = source.get_or_insert_with(|| {
                    opened = Instant::now();
                    self.input.as_ref().map_or_else(|| video_board::black(VideoStandard::Ntsc), |i| i.open(NAME))
                });
                last_used = Instant::now();
                if s.ready() || opened.elapsed() >= SOURCE_START {
                    field = Some(s.next_field());
                    due = Instant::now();
                }
            } else if last_used.elapsed() > SOURCE_LINGER {
                source = None;
            }
            match &field {
                Some(f) => parity = (f.parity == FieldParity::Odd) != (self.standard() == VideoStandard::Pal),
                None => {
                    due += period;
                    let left = due.saturating_duration_since(Instant::now());
                    if left.is_zero() {
                        due = Instant::now();
                    }
                    std::thread::sleep(left);
                    parity = !parity;
                }
            }
            self.begin(parity);
            if self.n == 0 {
                if let Some(f) = field {
                    self.take_in(&f, parity, &mut frame);
                }
            } else if moving {
                self.put_out(parity, &mut frame, &mut server);
            }
            self.drive_interrupt();
        }
    }

    /// The image the next transfer has, if one can begin.
    fn next(&self) -> Option<(Format, Descriptor, u32)> {
        let st = self.st.lock();
        let d = st.descriptors.front()?;
        Some((Format::of(&st.ctrl, &st.packer), d.clone(), st.page_size))
    }

    /// Say that the image `d` has moved, unless the driver has given it up.
    fn done(&self, d: &Descriptor, words: u32, fields: u64) {
        let mut st = self.st.lock();
        if st.descriptors.front().is_none_or(|f| f.index != d.index) {
            return;
        }
        st.descriptors.pop_front();
        let (ust, msc) = (st.ticks(), st.fields - (fields - 1));
        self.tell(&mut st, &[msg::TRANSFERRED, d.index, (ust >> 32) as u32, ust as u32, (msc >> 32) as u32, msc as u32, words]);
    }

    fn missed(&self, what: u32) {
        let mut st = self.st.lock();
        let (ust, msc) = (st.ticks(), st.fields);
        self.tell(&mut st, &[what, (ust >> 32) as u32, ust as u32, (msc >> 32) as u32, msc as u32]);
    }

    /// Every byte of `image` to or from the pages of `d`.
    fn each_page(&self, d: &Descriptor, page: u32, image: &mut [u8], to_host: bool) {
        for (part, &at) in image.chunks_mut(page.max(8) as usize).zip(&d.pages) {
            // Whole doublewords: a last few bytes would not be reversed.
            let len = part.len() & !7;
            if to_host { self.write_host(at, &mut part[..len]) } else { self.read_host(at, &mut part[..len]) };
        }
    }

    fn take_in(&self, field: &Field, second: bool, frame: &mut Frame) {
        let Some((format, d, page)) = self.next() else {
            return self.missed(msg::SKIP);
        };
        if format.frames {
            // An image of both fields begins with the first.
            if !second {
                frame.begin(&format);
            } else if !frame.began {
                return;
            }
        } else {
            frame.begin(&format);
        }
        frame.pack(field, second, &format);
        if format.frames && !second {
            return;
        }
        frame.began = false;
        self.each_page(&d, page, &mut frame.bytes, true);
        self.done(&d, (frame.bytes.len() / 4) as u32, if format.frames { 2 } else { 1 });
    }

    fn put_out(&self, second: bool, frame: &mut Frame, server: &mut Option<Picture>) {
        let Some((format, d, page)) = self.next() else {
            return self.missed(msg::REPEAT);
        };
        if format.frames && !second {
            return;
        }
        frame.begin(&format);
        self.each_page(&d, page, &mut frame.bytes, false);
        // Only a host that can publish the picture builds it (and the tests,
        // which look at it).
        if Picture::POSSIBLE || cfg!(test) {
            frame.show(second, &format, self.standard());
            if server.is_none() {
                *server = Picture::new(OUTPUT);
            }
            if let Some(s) = server {
                s.publish(&frame.pixels, frame.width, frame.height);
            }
        }
        self.done(&d, d.header[0], if format.frames { 2 } else { 1 });
    }
}

impl PciFunction for Pipe {
    fn state(&self) -> &PciFunctionState {
        &self.pci
    }

    fn bar_read(&self, _bar: usize, off: u32, width: usize) -> u32 {
        let at = self.aimed(off, width);
        let v = self.st.lock().reg(at & !3) >> (8 * (4 - width as u32 - (at & 3)));
        if at < FLASH {
            dlog!(LogModule::Divo, "divo{}: read {at:#x}/{width} -> {v:#x}", self.n);
        }
        v & u32::MAX >> (32 - 8 * width)
    }

    fn bar_write(&self, _bar: usize, off: u32, val: u32, width: usize) {
        let at = self.aimed(off, width);
        let mut st = self.st.lock();
        if (MAILBOX..MAILBOX + (MAILBOX_SLOTS << 16)).contains(&at) && width == 4 {
            let slot = (at - MAILBOX) >> 16;
            let halves = &mut st.half[slot as usize];
            halves[(at >> 2 & 1) as usize] = Some(val);
            let [Some(high), Some(low)] = *halves else { return };
            *halves = [None; 2];
            if st.running {
                self.command(&mut st, (high as u64) << 32 | low as u64);
                st.regs.insert(MAILBOX, slot);
                self.post_status(&st, slot);
            }
        } else {
            if at >= FLASH {
                for i in 0..width as u32 {
                    if let Some(new) = st.flash.write(at - FLASH + i, (val >> (8 * (width as u32 - 1 - i))) as u8) {
                        dlog!(LogModule::Divo, "divo{}: flash {new:#x?}", self.n);
                        self.keep_flash(&st.flash, new);
                    }
                }
                return;
            }
            dlog!(LogModule::Divo, "divo{}: write {at:#x}/{width} = {val:#x}", self.n);
            let (reg, shift) = (at & !3, 8 * (4 - width as u32 - (at & 3)));
            let mask = u32::MAX >> (32 - 8 * width) << shift;
            let was = st.reg(reg);
            let now = was & !mask | val << shift & mask;
            match reg {
                INT_STATUS => _ = st.regs.insert(reg, was & !now),
                _ => _ = st.regs.insert(reg, now),
            }
            match reg {
                TIME_RESTART => (st.time_from, st.time_base_ns) = (Instant::now(), 0),
                CONTROL if now & CONTROL_RESET == 0 && !st.running => st.restart(),
                CONTROL if now & CONTROL_RESET != 0 => st.running = false,
                _ => {}
            }
        }
        drop(st);
        self.changed.notify_all();
        self.drive_interrupt();
    }

    fn reset(&self) {
        {
            let mut st = self.st.lock();
            let flash = std::mem::take(&mut st.flash);
            *st = State { flash, ..State::new() };
        }
        self.drive_interrupt();
    }
}

impl Saveable for Pipe {
    fn save_state(&self) -> toml::Value {
        let st = self.st.lock();
        let regs: Vec<u64> = st.regs.iter().map(|(&at, &v)| (at as u64) << 32 | v as u64).collect();
        let mut t = StateTable::new();
        t.u64s("regs", &regs).bool("running", st.running).u64("status_addr", st.status_addr).u64("ring_addr", st.ring_addr);
        t.u32("ring_entries", st.ring_entries).u32("ring_at", st.ring_at).u32("sequence", st.sequence).u32("page_size", st.page_size);
        t.u32("ns_per_tick", st.ns_per_tick).u64("time_ns", st.time_ns()).u64s("ctrl", &st.ctrl);
        t.u8s("packer", &st.packer).u32("next_index", st.next_index).u64("fields", st.fields);
        let descriptors = st.descriptors.iter().map(|d| StateTable::new().u32("index", d.index).u64s("pages", &d.pages).u32s("header", &d.header).build());
        t.value("descriptors", toml::Value::Array(descriptors.collect()));
        t.value("flash", st.flash.save_state());
        t.value("config", self.pci.config().save_state()).build()
    }

    fn load_state(&self, v: &toml::Value) -> Result<(), String> {
        let descriptors = field(v, "descriptors")?.as_array().ok_or("descriptors: not a list")?;
        let descriptors = descriptors.iter().map(|d| {
            let header: [u32; HEADER / 4] = crate::snapshot::field_u32s(d, "header")?;
            Ok(Descriptor { index: field_u32(d, "index")?, pages: field_u64_vec(d, "pages")?, header: header.to_vec() })
        });
        let st = State {
            regs: field_u64_vec(v, "regs")?.into_iter().map(|r| ((r >> 32) as u32, r as u32)).collect(),
            half: Default::default(),
            running: field_bool(v, "running")?,
            status_addr: field_u64(v, "status_addr")?,
            ring_addr: field_u64(v, "ring_addr")?,
            ring_entries: field_u32(v, "ring_entries")?,
            ring_at: field_u32(v, "ring_at")?,
            sequence: field_u32(v, "sequence")?,
            page_size: field_u32(v, "page_size")?,
            ns_per_tick: field_u32(v, "ns_per_tick")?,
            time_from: Instant::now(),
            time_base_ns: field_u64(v, "time_ns")?,
            ctrl: field_u64_vec(v, "ctrl")?.try_into().map_err(|_| "ctrl: not 64 controls")?,
            packer: crate::snapshot::field_bytes(v, "packer")?,
            descriptors: descriptors.collect::<Result<_, String>>()?,
            next_index: field_u32(v, "next_index")?,
            fields: field_u64(v, "fields")?,
            flash: Flash::field(v)?,
        };
        self.pci.config().load_state(field(v, "config")?)?;
        // The Bridge's own state has its pins as they were driven.
        *self.irq.lock() = st.interrupting();
        self.keep_flash(&st.flash, 0..flash::SIZE as usize);
        *self.st.lock() = st;
        Ok(())
    }
}

/// The pipe's thread runs from start to stop.
impl Device for Pipe {
    fn step(&self, _cycles: u64) {}

    fn start(&self) {
        if self.running.swap(true, Ordering::AcqRel) {
            return;
        }
        let Some(pipe) = self.me.upgrade() else { return };
        let name = format!("divo-video{}", self.n);
        *self.worker.lock() = Some(std::thread::Builder::new().name(name).spawn(move || { crate::thread_affinity::favour(); pipe.work() }).expect("a thread for the video board"));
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
/// its two pipes.
pub struct DivoBoard {
    widget: u8,
    bridge: Arc<Bridge>,
    pipes: [Arc<Pipe>; 2],
}

impl DivoBoard {
    /// A board on Crossbow port `widget`, wired up as
    /// [`super::xio_pci::XioPciBoard::new`]'s is. `camera` is what its inputs see, and
    /// `flash` the file its flash is kept in, or it is as new each time.
    pub fn new(widget: u8, up: Upstream, camera: Option<CameraDevice>, flash: Option<&str>) -> Result<Self, String> {
        let mut image = Flash::factory().image().repeat(PIPE_SLOTS.len());
        let store = flash.map(|path| FlashBacking::open(path, &mut image).map_err(|e| format!("divo: flash {path}: {e}")));
        let store = store.transpose()?.map(|f| Arc::new(Mutex::new(f)));
        let bridge = Bridge::new(up, &PIN_WIRING);
        bridge.set_widget(widget);
        bridge.set_revision(BRIDGE_REVISION);
        // The driver looks for the part number; the rest is made up.
        let barcode = format!("EMUD{widget:02}");
        let mut wire = w1::Bus::new();
        wire.add(Box::new(board_record_part(
            &BoardRecord { barcode: &barcode, part: "030-1305-001", revision: "A", name: "DIVO" },
            0x5145_4d55_4400 | widget as u64,
        )));
        bridge.set_microlan(wire);
        for select in 0..2 {
            bridge.attach_flash(select, Arc::new(RawFlash::new(&[], BLANK_FLASH_SIZE as usize)), BLANK_FLASH_SIZE);
        }
        let input = camera.map(|c| Arc::new(Input::new(c)));
        let pipes = [0, 1].map(|n| {
            let from = n * flash::SIZE as usize;
            Pipe::new(n, input.clone(), Flash::from_image(&image[from..][..flash::SIZE as usize]), store.clone().map(|s| (s, from)))
        });
        for (p, device) in pipes.iter().zip(PIPE_SLOTS) {
            assert!(p.bridge.set(Arc::downgrade(&bridge)).is_ok(), "a new pipe");
            bridge.set_dma_64bit(device, true);
            bridge.bus().attach(DevFn { device, function: 0 }, p.clone());
        }
        Ok(Self { widget, bridge, pipes })
    }

    /// The Crossbow port the board is on.
    pub fn widget(&self) -> u8 {
        self.widget
    }

    pub fn bridge(&self) -> &Arc<Bridge> {
        &self.bridge
    }

    pub fn pipes(&self) -> &[Arc<Pipe>; 2] {
        &self.pipes
    }
}

/// The boards `cfg` places, for a machine that has them on a crossbar: each one's widget (the
/// number of its `xioN` slot), the camera at its input and the file its flash is kept in.
pub fn placed(cfg: &crate::config::MachineConfig) -> Result<Vec<(u8, Option<CameraDevice>, Option<String>)>, String> {
    let resolved = crate::topology::DevicePlacement::new(cfg)?;
    let boards = resolved.placed().filter_map(|(d, at)| match &d.device {
        crate::devices::DeviceModel::Divo(board) => {
            let camera = match resolved.port(&format!("{at}/video")).map(|(_, d)| &d.device) {
                Some(crate::devices::DeviceModel::Camera(c)) => Some(c.clone()),
                _ => None,
            };
            Some((at.last_number()?, camera, board.flash.clone()))
        }
        _ => None,
    });
    Ok(boards.collect())
}

impl Resettable for DivoBoard {
    fn power_on(&self) {
        self.bridge.reset();
        self.bridge.reset_pci();
    }
}

impl Saveable for DivoBoard {
    fn save_state(&self) -> toml::Value {
        let mut t = StateTable::new();
        t.value("bridge", self.bridge.save_state());
        t.value("pipe0", self.pipes[0].save_state()).value("pipe1", self.pipes[1].save_state()).build()
    }

    fn load_state(&self, v: &toml::Value) -> Result<(), String> {
        self.bridge.load_state(field(v, "bridge")?)?;
        self.pipes[0].load_state(field(v, "pipe0")?)?;
        self.pipes[1].load_state(field(v, "pipe1")?)
    }
}

#[cfg(test)]
#[path = "divo_tests.rs"]
mod tests;
