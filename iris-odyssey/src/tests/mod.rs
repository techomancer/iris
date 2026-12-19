//! Unit tests for the VPro (Odyssey) board model.
//!
//! The cases are register-contract tests of the board, grounded in captures
//! from real boards. A doc comment names the QEMU case a test comes from.
//! Cases about other machines' fabrics, QOM properties, migration streams
//! or the rasteriser's pixel maths are not repeated here.
//!
//! The tests reach the board through `Board` and `Odyssey`, the same
//! surface the machine uses: memory-mapped reads and writes, and the
//! command stream pushed through the command-FIFO port. With no board
//! thread running, a command store runs in the store, which is how a
//! test sees its effect at once.

use super::board::Board;
use super::consts::{cmd, route};
use crate::irq::InterruptController;
use crate::traits::BusDevice;
use parking_lot::Mutex;
use std::sync::Arc;

mod catalogue;
mod display;
mod fills;
mod dma;
mod fifo;
mod fault;
mod index;
mod interrupts;
mod monitor;
mod objects;
mod pixels;
mod present;
mod program;
mod query;
mod raster;
mod registers;
mod stop;

pub(super) const VPRO_WIDGET: u32 = 11;
const HEART_WIDGET: u64 = 8;
const HEART_PACKET: u64 = 0x80;
/// HEART vectors the tests route the board's four interrupt sources to.
pub(super) const FLAG_VECTOR: u32 = 18;
pub(super) const DMA_VECTOR: u32 = 19;
pub(super) const RETRACE_VECTOR: u32 = 20;
pub(super) const SOFTSYNC_VECTOR: u32 = 21;

// Aperture offsets the older tests name directly.
const IDENTITY: u64 = 0x0004;
const MEMORY_CONFIG: u64 = 0x106c;
const CONTROL: u64 = 0x0024;
const ROUTE_DEST_UPPER: u64 = 0x1044;
const ROUTE_DEST_LOWER: u64 = 0x104c;
const ROUTE_VECTORS: u64 = 0x1054;
pub(super) const ROUTE_ENABLES: u32 = route::ENABLE_DMA | route::ENABLE_RETRACE | route::ENABLE_SOFTSYNC;
const INTR_CLEAR: u64 = 0x101c;
const INTR_ENABLE_SET: u64 = 0x1034;
const INTR_FIFO_LOW_WATER: u64 = 0x200;
const TEST_VECTOR: u32 = 18;
const IDENTITY_DEFAULT: u32 = 0xac013047;

/// Records every (line, level) the board drives.
#[derive(Default)]
pub(super) struct Recorder(Mutex<Vec<(u32, bool)>>);

impl InterruptController for Recorder {
    fn set_line(&self, line: u32, level: bool) {
        self.0.lock().push((line, level));
    }
}

impl Recorder {
    /// The level of `line` after the last event on it.
    pub(super) fn level(&self, line: u32) -> bool {
        self.0.lock().iter().rev().find(|e| e.0 == line).map(|e| e.1).unwrap_or(false)
    }

    /// Every event on `line`, oldest first.
    pub(super) fn events(&self, line: u32) -> Vec<bool> {
        self.0.lock().iter().filter(|e| e.0 == line).map(|e| e.1).collect()
    }

    /// Whether the board has sent no packet at all.
    pub(super) fn silent(&self) -> bool {
        self.0.lock().is_empty()
    }
}

/// A started-board handle on the Octane's widget windows, as the machine
/// builds one, with a recorder for the interrupt controller and 128 MB of
/// guest RAM.
pub(crate) fn octane_board(widget: u8, product: &str, raster: crate::gfx_display::RasterUnit) -> Result<Arc<super::Odyssey>, String> {
    octane_board_with(widget, product, raster, Arc::new(Recorder::default()))
}

/// `octane_board` with the interrupt controller given.
pub(crate) fn octane_board_with(widget: u8, product: &str, raster: crate::gfx_display::RasterUnit, irq: Arc<dyn InterruptController>) -> Result<Arc<super::Odyssey>, String> {
    super::Odyssey::new(widget, product, irq, Ram::new(128 << 20), crate::status::MachineStatus::detached(), (2, 32), (raster, "auto"))
}

pub(super) fn board(product: &str) -> (Box<Board>, Arc<Recorder>) {
    let rec = Arc::new(Recorder::default());
    let mut s = Board::new(product, VPRO_WIDGET).expect("board");
    s.test_screen();
    s.front.lock().packets = Some(super::interface::heart_sender(rec.clone()));
    (s, rec)
}

/// Guest RAM for the board's DMA: a flat big-endian byte array that
/// starts at address zero.
pub(super) struct Ram(Mutex<Vec<u8>>);

impl Ram {
    pub(super) fn new(len: usize) -> Arc<Self> {
        Arc::new(Ram(Mutex::new(vec![0; len])))
    }

    pub(super) fn put(&self, addr: u64, bytes: &[u8]) {
        self.0.lock()[addr as usize..][..bytes.len()].copy_from_slice(bytes);
    }

    pub(super) fn get(&self, addr: u64, len: usize) -> Vec<u8> {
        self.0.lock()[addr as usize..][..len].to_vec()
    }

    pub(super) fn half(&self, addr: u64) -> u16 {
        u16::from_be_bytes(self.get(addr, 2).try_into().unwrap())
    }
}

impl BusDevice for Ram {
    fn read8(&self, addr: u64) -> crate::traits::BusRead8 {
        match self.0.lock().get(addr as usize) {
            Some(b) => crate::traits::BusRead8 { status: crate::traits::BUS_OK, data: *b },
            None => crate::traits::BusRead8::err(),
        }
    }
    fn write8(&self, addr: u64, val: u8) -> u32 {
        match self.0.lock().get_mut(addr as usize) {
            Some(b) => {
                *b = val;
                crate::traits::BUS_OK
            }
            None => crate::traits::BUS_ERR,
        }
    }
    fn read32(&self, addr: u64) -> crate::traits::BusRead32 {
        match self.0.lock().get(addr as usize..addr as usize + 4) {
            Some(b) => crate::traits::BusRead32 {
                status: crate::traits::BUS_OK,
                data: u32::from_be_bytes(b.try_into().unwrap()),
            },
            None => crate::traits::BusRead32::err(),
        }
    }
    fn write32(&self, addr: u64, val: u32) -> u32 {
        match self.0.lock().get_mut(addr as usize..addr as usize + 4) {
            Some(b) => {
                b.copy_from_slice(&val.to_be_bytes());
                crate::traits::BUS_OK
            }
            None => crate::traits::BUS_ERR,
        }
    }
    fn read64(&self, addr: u64) -> crate::traits::BusRead64 {
        match self.0.lock().get(addr as usize..addr as usize + 8) {
            Some(b) => crate::traits::BusRead64 {
                status: crate::traits::BUS_OK,
                data: u64::from_be_bytes(b.try_into().unwrap()),
            },
            None => crate::traits::BusRead64::err(),
        }
    }
    fn write64(&self, addr: u64, val: u64) -> u32 {
        match self.0.lock().get_mut(addr as usize..addr as usize + 8) {
            Some(b) => {
                b.copy_from_slice(&val.to_be_bytes());
                crate::traits::BUS_OK
            }
            None => crate::traits::BUS_ERR,
        }
    }
}

/// A board whose DMA reaches 40 MiB of RAM.
pub(super) fn board_with_ram() -> (Box<Board>, Arc<Recorder>, Arc<Ram>) {
    let (mut s, rec) = board("v12");
    let ram = Ram::new(40 << 20);
    s.guest = Some(ram.clone());
    (s, rec, ram)
}

pub(super) fn reg_read(s: &mut Board, off: u64) -> u32 {
    s.mmio_read(off, 4) as u32
}

pub(super) fn reg_write(s: &mut Board, off: u64, value: u32) {
    s.mmio_write(off, value as u64, 4);
}

/// One command-FIFO word.
pub(super) fn cmd(s: &mut Board, word: u32) {
    s.mmio_write(cmd::FIFO, word as u64, 4);
}

/// Two command-FIFO words in one 64-bit store, upper half first.
pub(super) fn cmd64(s: &mut Board, first: u32, second: u32) {
    s.mmio_write(cmd::FIFO, (first as u64) << 32 | second as u64, 8);
}

/// A register-select word for `reg`, as the driver sends it.
pub(super) fn select(reg: u32) -> u32 {
    cmd::REGISTER_TAG | reg
}

/// Program the routed destination to HEART's packet register, with the
/// four sources on their own vectors and all three source enables set,
/// as the shipped kernel programs it.
pub(super) fn route_to_heart(s: &mut Board) {
    reg_write(s, route::DEST_UPPER, (HEART_WIDGET << 25) as u32 | ROUTE_ENABLES);
    reg_write(s, route::DEST_LOWER, HEART_PACKET as u32);
    reg_write(
        s,
        route::VECTORS,
        SOFTSYNC_VECTOR << 24 | RETRACE_VECTOR << 16 | DMA_VECTOR << 8 | FLAG_VECTOR,
    );
}

/// Colour field `buffer` (0 the A field, 1 the B) of the frame buffer
/// Board::test_screen() sets up, whatever pixel mode a test selected since.
pub(super) fn screen_field(s: &Board, buffer: u32) -> crate::view::Rows {
    use crate::field::Layout;
    use crate::view::{Rows, View, MAX_DIM};
    use crate::vram::{Format, Surface};
    let f = Format::decode(0x0040_6d50);
    let l = Layout::of(f);
    Rows::new(s.vram_ptr(), View::colour(&Surface::new(0x2000, 80, f.fb_log2), l.field(buffer != 0), MAX_DIM))
}

/// Byte `b` (0 the window id, 1 the overlay) of the window-id buffer
/// Board::test_screen() sets up, at linear screen index `i` (y * 1280 + x).
pub(super) fn aux_at(s: &Board, b: u32, i: u32) -> u8 {
    s.gpu_sync();
    let w = crate::vram::Surface::new(0x14_2000, 80, 1);
    s.vram.ptr_shared().load(w.offset(i % 1280, i / 1280) + b as u64, 1) as u8
}

pub(super) fn set_aux(s: &mut Board, b: u32, i: u32, v: u8) {
    s.gpu_sync();
    let w = crate::vram::Surface::new(0x14_2000, 80, 1);
    let at = w.offset(i % 1280, i / 1280) + b as u64;
    s.vram.ptr().store(at, 1, v as u64);
}

/// The test screen's stencil at (x, y).
pub(super) fn screen_stencil(s: &Board, x: i32, y: i32) -> u32 {
    use crate::field::Layout;
    use crate::view::{Rows, View, MAX_DIM};
    use crate::vram::{Format, Surface};
    s.gpu_sync();
    let f = Format::decode(0x0040_6d50);
    let (_, st) = View::depth_stencil(&Surface::new(0x2000, 80, f.fb_log2), &Layout::of(f), MAX_DIM);
    Rows::new(s.vram_ptr(), st).load1(x, y).unwrap_or(0) as u32
}

/// The pixel at (x, y) of colour buffer `buffer`, as 0xRRGGBBAA.
/// Whether the test boards run on the GPU raster unit (`VPRO_GPU=1` with
/// the `wgpu` feature): the raster thread's own mechanics are not there
/// to test then.
pub(super) fn gpu_unit_tests() -> bool {
    cfg!(feature = "wgpu") && std::env::var("VPRO_GPU").is_ok()
}

pub(super) fn pixel(s: &Board, buffer: u32, x: i32, y: i32) -> u32 {
    s.gpu_sync();
    screen_field(s, buffer).load_word(x, y).unwrap_or(0)
}

/// Store a pixel into colour buffer 0, as a draw would.
pub(super) fn pixel_write(s: &mut Board, x: i32, y: i32, value: u32) {
    s.gpu_sync();
    screen_field(s, 0).store_word(x, y, value);
}
