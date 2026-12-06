//! GBE, the O2's display back end: its registers, the beam and timing
//! interrupts, the colour maps and cursor, and scan-out of the tiled frame
//! buffer.
//!
//! The O2 has no video memory. The frame buffer is ordinary RAM in 64 KB
//! tiles; GBE fetches it through a tile list and turns it into pixels.
//! Scan-out is a pure function of RAM and the GBE registers
//! ([`Gbe::render`]). GBE is a DMA master on the memory controller, so it
//! does not see what the CPU still holds in its caches, exactly as on the
//! hardware.

use crate::dev::crime::mem::{O2Memory, RamWindow};
use crate::dev::crime::trace::{self as trc, Block, O2Trace};
use crate::snapshot::{get_field, hex_u64, load_u32_slice, toml_u32, toml_u64, u32_slice_to_toml};
use crate::traits::{BusDevice, BusRead32, BusRead64, Saveable, BUS_OK};
use std::sync::{Arc, Mutex};

/// GBE register offsets from its base, `0x1600_0000`.
pub mod gbe_reg {
    pub const CTRLSTAT: u32 = 0x00000;
    pub const DOTCLOCK: u32 = 0x00004;
    pub const I2C: u32 = 0x00008;
    pub const I2CFP: u32 = 0x00010;
    pub const DEVICE_ID: u32 = 0x00014;
    pub const VT_XY: u32 = 0x10000;
    pub const VT_XYMAX: u32 = 0x10004;
    pub const VT_FLAGS: u32 = 0x10018;
    pub const VT_INTR01: u32 = 0x10020;
    pub const VT_INTR23: u32 = 0x10024;
    pub const VT_HCMAP: u32 = 0x1003c;
    pub const VT_VCMAP: u32 = 0x10040;
    pub const OVR_WIDTH_TILE: u32 = 0x20000;
    pub const OVR_CONTROL: u32 = 0x20004;
    pub const OVR_CONTROL_SHADOW: u32 = 0x20008;
    pub const FRM_SIZE_TILE: u32 = 0x30000;
    pub const FRM_SIZE_PIXEL: u32 = 0x30004;
    pub const FRM_CONTROL: u32 = 0x30008;
    pub const FRM_CONTROL_SHADOW: u32 = 0x3000c;
    pub const DID_CONTROL: u32 = 0x40000;
    pub const DID_CONTROL_SHADOW: u32 = 0x40004;
    pub const MODE: u32 = 0x48000;
    pub const CMAP: u32 = 0x50000;
    pub const CM_FIFO: u32 = 0x58000;
    pub const GMAP: u32 = 0x60000;
    pub const CRS_POS: u32 = 0x70000;
    pub const CRS_CTL: u32 = 0x70004;
    pub const CRS_CMAP1: u32 = 0x70008;
    pub const CRS_GLYPH: u32 = 0x78000;
}

use gbe_reg::*;

/// What scan-out reads memory through: a [`ScanSnapshot`] of the pages one
/// frame needs.
pub trait ScanMem {
    fn dma_offset(&self, addr: u32) -> Option<usize>;
    fn len(&self) -> usize;
}

/// The 64 KB pages one frame of scan-out reads (tile lists, tiles, the DID
/// table), copied out of RAM under its lock so the scan itself runs without
/// it. Scanning straight out of locked RAM kept the CPU, which takes the same
/// lock for every load and store, waiting most of the time.
pub struct ScanSnapshot {
    slot: std::collections::HashMap<u32, usize>,
    bytes: Vec<u8>,
}

impl ScanMem for ScanSnapshot {
    fn dma_offset(&self, addr: u32) -> Option<usize> {
        self.slot.get(&(addr >> 16)).map(|s| s * 0x10000 + (addr & 0xffff) as usize)
    }
    fn len(&self) -> usize {
        self.bytes.len()
    }
}

/// The pages are copied as RAM keeps them, so byte `o` is at `o ^ 3`.
impl std::ops::Index<usize> for ScanSnapshot {
    type Output = u8;
    fn index(&self, o: usize) -> &u8 {
        &self.bytes[o ^ 3]
    }
}

/// Offsets 0 to the end of the video-capture block.
const GBE_WORDS: usize = 0x81000 / 4;
pub(crate) const VT_FREEZE: u32 = 1 << 31;
pub(crate) const DOTCLOCK_RUN: u32 = 1 << 20;
/// Dots the beam moves on every read of VT_XY, on top of guest time, so a
/// poll for blanking always sees it move even if guest time stands still.
const DOTS_PER_READ: u64 = 32;

struct GbeState {
    r: Vec<u32>,
    /// Guest microseconds when the beam was last unfrozen.
    t0: u64,
    /// VT_XY reads since then.
    reads: u64,
    /// Beam position (in dots since t0) when vt_crossings last looked.
    seen_dots: u64,
    /// Once the display's refresh thread runs the frame ([`Gbe::retrace`]):
    /// microseconds at the last start of vertical blanking, and the count
    /// of them.
    vb: Option<(u64, u64)>,
    /// Shadow writes waiting for vertical blanking: (live offset, value,
    /// frame number when written).
    pending: Vec<(u32, u32, u64)>,
}

/// How one mode-table entry's pixels become colours on the screen.
#[derive(Clone, Copy)]
enum Show {
    /// Value (after the half is picked and masked) to colour, through the
    /// slot's table (`ScanMemo::tabs`).
    Table { shift: u32, mask: u32 },
    /// A 32-bit pixel's three channels, each already in its byte, through
    /// the slot's channel tables (`ScanMemo::chans`).
    Channels,
    /// A 32-bit pixel whose channels are shown as they are.
    Plain,
}

/// Entries of a slot's colour table: a 15-bit value's.
const SHOW_TAB: usize = 1 << 15;

/// A way of showing with the slot's tables.
struct ShowAt<'a> {
    kind: Show,
    tab: &'a [u32],
    ch: &'a [[u32; 256]; 3],
}

impl ShowAt<'_> {
    #[inline(always)]
    fn one(&self, p: u32) -> u32 {
        match self.kind {
            Show::Table { shift, mask } => self.tab[((p >> shift) & mask) as usize],
            Show::Channels => {
                let t = self.ch;
                0xff00_0000 | t[0][(p >> 24) as usize] | t[1][(p >> 16) as usize & 0xff] | t[2][(p >> 8) as usize & 0xff]
            }
            Show::Plain => p.swap_bytes() | 0xff00_0000,
        }
    }

    /// A run of a tile row's words (pixels of `bpp` bytes, the first in
    /// the top of a word) into `dst`, one loop for each way of showing.
    fn words(&self, words: &[u32], bpp: usize, dst: &mut [u32]) {
        match (self.kind, bpp) {
            (Show::Plain, 4) => {
                for (o, &p) in dst.iter_mut().zip(words) {
                    *o = p.swap_bytes() | 0xff00_0000;
                }
            }
            (Show::Channels, 4) => {
                let t = self.ch;
                for (o, &p) in dst.iter_mut().zip(words) {
                    *o = 0xff00_0000 | t[0][(p >> 24) as usize] | t[1][(p >> 16) as usize & 0xff] | t[2][(p >> 8) as usize & 0xff];
                }
            }
            (Show::Table { shift, mask }, 4) => {
                // The table has an entry for every value the mask leaves.
                let (mask, rgb) = (mask as usize, self.tab);
                if rgb.len() > mask {
                    for (o, &p) in dst.iter_mut().zip(words) {
                        *o = rgb[(p >> shift) as usize & mask];
                    }
                }
            }
            (_, 2) => {
                for (o, &word) in dst.chunks_mut(2).zip(words) {
                    o[0] = self.one(word >> 16);
                    if let Some(o) = o.get_mut(1) {
                        *o = self.one(word & 0xffff);
                    }
                }
            }
            _ => {
                for (o, &word) in dst.chunks_mut(4).zip(words) {
                    for (k, o) in o.iter_mut().enumerate() {
                        *o = self.one((word >> (24 - 8 * k)) & 0xff);
                    }
                }
            }
        }
    }
}

/// What [`Gbe::render_direct`] last left in a buffer, so the next call
/// scans only what changed, and the tables it keeps between frames.
pub struct ScanMemo {
    valid: bool,
    /// The registers the picture comes from, in one number.
    state: u64,
    /// What each band of 128 lines showed; 0 for one scanned every time.
    bands: Vec<u64>,
    shows: [Option<Show>; 32],
    /// Scratch kept between frames, all of it sized when the memo is made:
    /// the colour and gamma maps, every line's window-ID spans with where
    /// each line's begin, each mode slot's colour and channel tables, the
    /// frame's and overlay's tiles and the overlay's colours.
    cmap: Vec<u32>,
    gmap: Vec<u32>,
    spans: Vec<(u16, u8)>,
    rows: Vec<u32>,
    tabs: Vec<u32>,
    chans: Vec<[[u32; 256]; 3]>,
    tiles: Vec<Option<usize>>,
    ovr_tiles: Vec<Option<usize>>,
    ovr_rgb: [u32; 256],
}

impl Default for ScanMemo {
    fn default() -> Self {
        ScanMemo {
            valid: false,
            state: 0,
            bands: Vec::with_capacity(64),
            shows: [None; 32],
            cmap: Vec::with_capacity(6144),
            gmap: Vec::with_capacity(256),
            spans: Vec::with_capacity(1 << 16),
            rows: Vec::with_capacity(4097),
            tabs: vec![0; 32 * SHOW_TAB],
            chans: vec![[[0; 256]; 3]; 32],
            tiles: Vec::with_capacity(TILES_MAX),
            ovr_tiles: Vec::with_capacity(OVR_TILES_MAX),
            ovr_rgb: [0; 256],
        }
    }
}

/// The most tiles a frame's and the overlay's tile lists hold.
const TILES_MAX: usize = 65536;
const OVR_TILES_MAX: usize = 4096;

impl ScanMemo {
    /// The buffer no longer holds the last frame: scan all of the next.
    pub fn forget(&mut self) {
        self.valid = false;
    }

    /// `words` folded into `seed`: four strides side by side, so the
    /// multiplies of one do not wait on another's. For telling a change,
    /// not for anything an adversary feeds.
    #[inline]
    fn hash(seed: u64, words: &[u32]) -> u64 {
        const K: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut lane = [seed, seed ^ K, seed.rotate_left(17), seed.rotate_left(41) ^ K];
        let mut chunks = words.chunks_exact(8);
        for c in &mut chunks {
            for (l, pair) in lane.iter_mut().zip(c.chunks_exact(2)) {
                *l = (l.rotate_left(23) ^ (pair[0] as u64 | (pair[1] as u64) << 32)).wrapping_mul(K);
            }
        }
        let mut h = lane[0] ^ lane[1].rotate_left(13) ^ lane[2].rotate_left(29) ^ lane[3].rotate_left(47);
        for &x in chunks.remainder() {
            h = (h.rotate_left(23) ^ x as u64).wrapping_mul(K);
        }
        (h ^ words.len() as u64).wrapping_mul(K) ^ (h >> 31)
    }
}

pub struct Gbe {
    s: Mutex<GbeState>,
    /// Time in microseconds (MACE UST).
    now: Arc<dyn Fn() -> u64 + Send + Sync>,
    /// The monitor's `o2 pixel X Y`: the point to describe on the next
    /// frame, and what the scan-out found there.
    pub probe: Mutex<(Option<(usize, usize)>, String)>,
    /// The four vertical-timing interrupts, into CRIME's latched inputs
    /// 16..19 ([`Self::connect_irq`]).
    irq: std::sync::OnceLock<[crate::irq::IrqLine; 4]>,
    /// The annotated trace, shared with CRIME and its rendering engine.
    pub tr: Arc<O2Trace>,
}

impl Gbe {
    /// Wire the vertical-timing interrupts into CRIME.
    pub fn connect_irq(&self, crime: Arc<dyn crate::irq::InterruptController>) {
        let _ = self.irq.set(std::array::from_fn(|n| crate::irq::IrqLine::new(crime.clone(), 16 + n as u32)));
    }

    /// Raise the timing interrupts whose line the beam has crossed since the
    /// last call, where no display runs the frame (a bus on its own: the
    /// tests and the bring-up harness). With a display its refresh thread
    /// raises them ([`Self::retrace`], [`Self::timing_interrupt`]).
    pub fn service(&self) {
        self.tr.flush(false);
        let crossed = self.vt_crossings();
        for n in 0..4 {
            if crossed & (1 << n) != 0 {
                self.timing_interrupt(n);
            }
        }
    }

    /// The beam reached line VT_INTR`n`: CRIME latches the interrupt.
    pub fn timing_interrupt(&self, n: usize) {
        let Some(lines) = self.irq.get() else { return };
        crate::pf_instant!(crate::perfetto::events::GBE_VT_INTR, n);
        if self.tr.on(trc::TRACE_GBE) {
            self.tr.event("GBE", format_args!("timing interrupt {n}"));
        }
        lines[n].set(true);
    }

    /// Vertical blanking begins, on the display's refresh thread, which runs
    /// the frame from here on: the beam is at the first line after the
    /// picture, the shadows written during the frame go live, and the beam
    /// position the guest reads follows from this moment. Returns where each
    /// timing interrupt's line is, in lines after this one (None for a line
    /// the frame does not have), for the thread to call
    /// [`Self::timing_interrupt`] at; all None while the timing generator is
    /// stopped.
    pub fn retrace(&self) -> [Option<u32>; 4] {
        let mut s = self.s.lock().unwrap();
        if s.vb.is_none() {
            // What waits on a frame counted from t0 goes live now.
            for (live, v, _) in std::mem::take(&mut s.pending) {
                s.r[(live / 4) as usize] = v;
            }
        }
        let frames = s.vb.map_or(0, |(_, f)| f) + 1;
        s.vb = Some((self.now(), frames));
        s.reads = 0;
        self.latch(&mut s);
        let Some((_, maxy)) = Self::totals(&s.r) else { return [None; 4] };
        let first_blank = (Self::get(&s.r, VT_VCMAP) >> 12) & 0xfff;
        let (i01, i23) = (Self::get(&s.r, VT_INTR01), Self::get(&s.r, VT_INTR23));
        let v_total = maxy as u32;
        [(i01 >> 12) & 0xfff, i01 & 0xfff, (i23 >> 12) & 0xfff, i23 & 0xfff]
            .map(|line| (line < v_total).then(|| (line + v_total - first_blank % v_total) % v_total))
    }

    /// The frame's totals while the timing generator runs: dots a line and
    /// lines a frame.
    fn totals(r: &[u32]) -> Option<(u64, u64)> {
        if Self::get(r, VT_XY) & VT_FREEZE != 0 || Self::get(r, DOTCLOCK) & DOTCLOCK_RUN == 0 {
            return None;
        }
        let max = Self::get(r, VT_XYMAX);
        let (maxx, maxy) = ((max & 0xfff) as u64, ((max >> 12) & 0xfff) as u64);
        (maxx != 0 && maxy != 0).then_some((maxx, maxy))
    }

    /// Dots the beam has moved since `t0`, or with a display running the
    /// frame, since line 0 of the frame its last retrace belongs to.
    fn dots(&self, s: &GbeState, maxx: u64, maxy: u64) -> u64 {
        let moved = |since: u64| self.now().saturating_sub(since) * Self::dot_hz(&s.r) / 1_000_000 + s.reads * DOTS_PER_READ;
        match s.vb {
            Some((at, _)) => (((Self::get(&s.r, VT_VCMAP) >> 12) & 0xfff) as u64 % maxy) * maxx + moved(at),
            None => moved(s.t0),
        }
    }

    pub fn new(now: Arc<dyn Fn() -> u64 + Send + Sync>) -> Self {
        let mut r = vec![0u32; GBE_WORDS];
        // GPIO pins unconfigured (inputs), chip id 1.
        r[(CTRLSTAT / 4) as usize] = 0x03ff_ffc1;
        r[(VT_XY / 4) as usize] = VT_FREEZE;
        Self { s: Mutex::new(GbeState { r, t0: 0, reads: 0, seen_dots: 0, vb: None, pending: Vec::new() }), now, probe: Mutex::new((None, String::new())), irq: std::sync::OnceLock::new(), tr: Arc::new(O2Trace::default()) }
    }

    fn now(&self) -> u64 {
        (self.now)()
    }

    fn get(r: &[u32], off: u32) -> u32 {
        r.get((off / 4) as usize).copied().unwrap_or(0)
    }

    /// The dot clock in Hz: 20 MHz x (M+1) / ((N+1) x 2^P).
    fn dot_hz(r: &[u32]) -> u64 {
        let d = Self::get(r, DOTCLOCK);
        let m = (d & 0xff) as u64 + 1;
        let n = ((d >> 8) & 0x3f) as u64 + 1;
        let p = (d >> 14) & 3;
        20_000_000 * m / (n << p)
    }

    fn beam(&self, s: &mut GbeState) -> u32 {
        let xy = Self::get(&s.r, VT_XY);
        if xy & VT_FREEZE != 0 {
            return VT_FREEZE;
        }
        let max = Self::get(&s.r, VT_XYMAX);
        let (maxx, maxy) = ((max & 0xfff) as u64, ((max >> 12) & 0xfff) as u64);
        if Self::get(&s.r, DOTCLOCK) & DOTCLOCK_RUN == 0 || maxx == 0 || maxy == 0 {
            return xy & 0x00ff_ffff;
        }
        s.reads += 1;
        let dots = self.dots(s, maxx, maxy);
        let x = dots % maxx;
        let y = (dots / maxx) % maxy;
        ((y as u32) << 12) | x as u32
    }

    /// Frames the beam has completed since t0, or None while the timing
    /// generator is stopped (frozen, no dot clock, or no timing set).
    fn frame(&self, s: &GbeState) -> Option<u64> {
        let (maxx, maxy) = Self::totals(&s.r)?;
        match s.vb {
            // The display counts the retraces.
            Some((_, frames)) => Some(frames),
            None => Some(self.dots(s, maxx, maxy) / (maxx * maxy)),
        }
    }

    /// Copy every shadow written before the current frame into its live
    /// register, as the start of vertical blanking does; all of them at once
    /// if the timing generator has stopped.
    fn latch(&self, s: &mut GbeState) {
        if s.pending.is_empty() {
            return;
        }
        let now = self.frame(s);
        let pending = std::mem::take(&mut s.pending);
        for (live, val, at) in pending {
            if now.is_none_or(|f| f > at) {
                crate::pf_instant!(crate::perfetto::events::GBE_LATCH, val);
                if self.tr.on(trc::TRACE_GBE) {
                    self.tr.event("GBE", format_args!("latched {} = {val:#010x}", trc::gbe_reg_name(live)));
                }
                s.r[(live / 4) as usize] = val;
            } else {
                s.pending.push((live, val, at));
            }
        }
    }

    /// The video timing the guest programmed: pixels a line and lines a
    /// frame (VT_XYMAX holds the totals: the PROM's 1280x1024 mode writes
    /// 1680 and 1065, the totals of IRIX's 1280x1024_60 format) at the dot
    /// clock (20 MHz x 16 / 3 there, 59.62 Hz). None while the clock is
    /// stopped or no totals are set.
    pub fn video_totals(&self) -> Option<(u32, u32, u64)> {
        let s = self.s.lock().unwrap();
        let max = Self::get(&s.r, VT_XYMAX);
        let (maxx, maxy) = (max & 0xfff, (max >> 12) & 0xfff);
        (Self::get(&s.r, DOTCLOCK) & DOTCLOCK_RUN != 0 && maxx != 0 && maxy != 0).then(|| (maxx, maxy, Self::dot_hz(&s.r)))
    }

    /// Which of the four vertical-timing interrupts fired since the last call:
    /// bit n when the beam reached line VT_INTRn (CRIME latches them as its
    /// bits 16..19). A line beyond the frame never fires.
    pub fn vt_crossings(&self) -> u32 {
        let mut s = self.s.lock().unwrap();
        // A display that runs the frame raises them itself.
        if s.vb.is_some() {
            return 0;
        }
        let Some((maxx, maxy)) = Self::totals(&s.r) else { return 0 };
        let now = self.dots(&s, maxx, maxy);
        let last = std::mem::replace(&mut s.seen_dots, now);
        if now <= last {
            return 0;
        }
        let (i01, i23) = (Self::get(&s.r, VT_INTR01), Self::get(&s.r, VT_INTR23));
        let lines = [(i01 >> 12) & 0xfff, i01 & 0xfff, (i23 >> 12) & 0xfff, i23 & 0xfff];
        let period = maxx * maxy;
        // Crossings of `off` (mod period) at or before `p`.
        let count = |p: u64, off: u64| if p < off { 0 } else { (p - off) / period + 1 };
        let mut fired = 0;
        for (n, &line) in lines.iter().enumerate() {
            let line = line as u64;
            if line >= maxy {
                continue;
            }
            let off = line * maxx;
            if count(now, off) != count(last, off) {
                fired |= 1 << n;
            }
        }
        fired
    }

    fn read_reg(&self, off: u32) -> u32 {
        let mut s = self.s.lock().unwrap();
        self.latch(&mut s);
        let v = match off {
            CTRLSTAT => {
                let v = Self::get(&s.r, CTRLSTAT);
                // Chip id 1, monitor sense 0, and board revision 1 on the
                // strap pin io_3 while it is an input: with revision 0 the
                // PROM loads a bit-reversed gamma ramp for early boards.
                let strap = if v & (1 << 13) != 0 { 1 << 12 } else { 0 };
                (v & !0x1f) | 1 | strap
            }
            // Inverted I2C with nothing on the bus: the lines read as driven.
            I2C | I2CFP => Self::get(&s.r, off) & 3,
            DEVICE_ID => 0x666,
            VT_XY => self.beam(&mut s),
            // An idle rev-1 colour-map FIFO, the one value every poller takes.
            CM_FIFO => 0,
            _ => Self::get(&s.r, off),
        };
        if self.tr.on(trc::TRACE_GBE) {
            self.tr.access(Block::Gbe, false, 32, off, v as u64, trc::gbe_is_poll(off), false);
        }
        v
    }

    fn write_reg(&self, off: u32, val: u32) {
        if self.tr.on(trc::TRACE_GBE) {
            self.tr.access(Block::Gbe, true, 32, off, val as u64, false, trc::gbe_is_table(off));
        }
        let mut s = self.s.lock().unwrap();
        let i = (off / 4) as usize;
        if i >= s.r.len() {
            return;
        }
        if off == VT_XY && val & VT_FREEZE == 0 && s.r[i] & VT_FREEZE != 0 {
            // Frame numbers restart with the beam: nothing pending may wait
            // on the old count.
            for (live, v, _) in std::mem::take(&mut s.pending) {
                s.r[(live / 4) as usize] = v;
            }
            s.t0 = self.now();
            s.reads = 0;
            s.seen_dots = 0;
        }
        s.r[i] = val;
        // The hardware copies each DMA control's shadow into the live
        // register at the start of vertical blanking, so until then the live
        // one still reads what it held. IRIX depends on that: its mode set
        // writes the overlay shadow with DMA on and then waits for the live
        // bit to read the old state, which it would never see if the copy
        // were immediate. Pollers that wait for the new value get it a frame
        // later. With the timing generator stopped there is no blanking to
        // wait for, and the copy is immediate.
        let live = match off {
            OVR_CONTROL_SHADOW => Some(OVR_CONTROL),
            FRM_CONTROL_SHADOW => Some(FRM_CONTROL),
            DID_CONTROL_SHADOW => Some(DID_CONTROL),
            _ => None,
        };
        if let Some(l) = live {
            self.latch(&mut s);
            match self.frame(&s) {
                Some(f) => {
                    s.pending.retain(|p| p.0 != l);
                    s.pending.push((l, val, f));
                }
                None => s.r[(l / 4) as usize] = val,
            }
        }
    }

    /// The registers that decide what is on screen, for a report.
    pub fn summary(&self) -> String {
        let s = self.s.lock().unwrap();
        let g = |o: u32| Self::get(&s.r, o);
        format!(
            "ctrlstat {:#010x} dotclock {:#010x} vt_xy {:#010x} xymax {:#010x} hcmap {:#010x} vcmap {:#010x} \
             flags {:#x} tile {:#010x} pix {:#010x} frm {:#010x}/{:#010x} did {:#010x} mode0 {:#x}",
            g(CTRLSTAT), g(DOTCLOCK), g(VT_XY), g(VT_XYMAX), g(VT_HCMAP), g(VT_VCMAP), g(VT_FLAGS),
            g(FRM_SIZE_TILE), g(FRM_SIZE_PIXEL), g(FRM_CONTROL), g(FRM_CONTROL_SHADOW), g(DID_CONTROL), g(MODE)
        )
    }

    /// Render from `ram`: copy the frame's pages, then scan them.
    pub fn render_from(&self, ram: &O2Memory, out: &mut [u8]) -> Option<(u32, u32)> {
        let snap = {
            let m = &*ram;
            self.snapshot(&m)
        };
        self.render(&snap, out)
    }

    /// Copy the pages the next [`Self::render`] reads.
    pub fn snapshot(&self, mem: &O2Memory) -> ScanSnapshot {
        let r = {
            let mut s = self.s.lock().unwrap();
            self.latch(&mut s);
            s.r.clone()
        };
        let g = |off: u32| Self::get(&r, off);
        let h = ((g(VT_VCMAP) >> 12) & 0xfff) as u32;
        let mut pages: Vec<u32> = Vec::new();
        let bus = mem.phys();
        let rd16 = |a: u32| mem.dma_offset(a).map(|p| bus.read16(p as u64).data).unwrap_or(0);
        // A tile list and its tiles: `ctl` holds the list address and the
        // DMA enable, `tile` the width in tiles and the partial tile.
        let list = |ctl: u32, tile: u32, rows: u32, pages: &mut Vec<u32>| {
            let per_row = ((tile >> 5) & 0xff) + ((tile & 0x1f) != 0) as u32;
            if ctl & 1 == 0 || per_row == 0 {
                return;
            }
            let base = ctl & 0xffff_ffe0;
            let n = (per_row * rows.div_ceil(128)).min(65536);
            for p in (base >> 16)..=((base + 2 * n) >> 16) {
                pages.push(p);
            }
            for i in 0..n {
                let e = rd16(base + 2 * i) as u32;
                if e != 0 {
                    pages.push(e);
                }
            }
        };
        list(g(FRM_CONTROL), g(FRM_SIZE_TILE), g(FRM_SIZE_PIXEL) >> 16, &mut pages);
        list(g(OVR_CONTROL), g(OVR_WIDTH_TILE), h, &mut pages);
        let did = g(DID_CONTROL);
        if did & (1 << 16) != 0 {
            pages.push(did & 0xffff);
        }
        pages.sort_unstable();
        pages.dedup();
        let mut snap = ScanSnapshot { slot: std::collections::HashMap::new(), bytes: Vec::with_capacity(pages.len() * 0x10000) };
        let mut words = vec![0u64; 0x10000 / 8];
        for p in pages {
            if let Some(o) = mem.dma_offset(p << 16) {
                // A page never crosses a bank. Kept as RAM keeps it: each
                // word a host u32, so byte `o` is at `o ^ 3`.
                if bus.read_block(o as u64, &mut words) != BUS_OK {
                    continue;
                }
                snap.slot.insert(p, snap.slot.len());
                for w in &words {
                    snap.bytes.extend_from_slice(&((w >> 32) as u32).to_ne_bytes());
                    snap.bytes.extend_from_slice(&(*w as u32).to_ne_bytes());
                }
            }
        }
        snap
    }

    /// CRS_POS: x in bits 11:0 and y in bits 27:16, each a 12-bit signed
    /// number (the X server puts the glyph at -6 to keep a hotspot on the
    /// edge).
    fn cursor_xy(crs: u32) -> (i32, i32) {
        let sext12 = |v: u32| ((v & 0xfff) as i32) << 20 >> 20;
        (sext12(crs), sext12(crs >> 16))
    }

    /// The hardware cursor when enabled: its glyph's top-left on screen and
    /// one opaque-pixel mask word per row (bit `c` = column `c`), 32x32.
    pub fn cursor(&self) -> Option<(i32, i32, Vec<u64>)> {
        let r = {
            let mut s = self.s.lock().unwrap();
            self.latch(&mut s);
            [Self::get(&s.r, CRS_CTL), Self::get(&s.r, CRS_POS)]
                .into_iter()
                .chain((0..64).map(|i| Self::get(&s.r, CRS_GLYPH + 4 * i)))
                .collect::<Vec<u32>>()
        };
        if r[0] & 1 == 0 {
            return None;
        }
        let (x, y) = Self::cursor_xy(r[1]);
        // Two bits a pixel, 16 pixels a word, leftmost in the top bits; as
        // `render` draws it.
        let mask = (0..32usize).map(|dy| (0..32usize).fold(0u64, |m, dx| {
            let word = r[2 + 2 * dy + dx / 16];
            m | (((word >> (30 - 2 * (dx % 16))) & 3 != 0) as u64) << dx
        })).collect();
        Some((x, y, mask))
    }

    /// Scan the frame straight out of RAM into `out` (rows of `stride`
    /// pixels, `0xFFBBGGRR`, row 0 at the top): what [`Self::render`] makes,
    /// for the display's own frames, with no copy of the pages and nothing
    /// worked out per pixel. Each mode-table entry in use gets a table from
    /// pixel value to finished colour (its type's decode, colour map and
    /// gamma applied), or three channel tables for the 32-bit types; a line
    /// goes a span of one entry at a time, a tile row's words at a go. The
    /// overlay shows over it where its bytes are not 0, the cursor over
    /// both. RAM is read while the CPU and the rendering engine write it, as
    /// GBE reads it.
    ///
    /// `memo` is what the last call with it left in `out`: the tables are
    /// kept while the registers they come from stand, and a band of 128
    /// lines (a row of tiles) is scanned again only when what it shows
    /// changed: its tiles' words, its window-ID spans, its overlay, the
    /// cursor over it. `out` must be the buffer of that last call,
    /// untouched; [`ScanMemo::forget`] says it is not.
    ///
    /// Returns the size and whether any of `out` was written, or None when
    /// the display is off or does not fit.
    pub fn render_direct(&self, ram: &mut crate::dev::crime_mem::RamWindow, out: &mut [u32], stride: usize, memo: &mut ScanMemo) -> Option<(u32, u32, bool)> {
        // The registers the scan reads, copied under the lock: the guest
        // polls the beam through the same lock while the frame is made.
        let (ctl, wids, crs) = {
            let mut s = self.s.lock().unwrap();
            self.latch(&mut s);
            let g = |off: u32| Self::get(&s.r, off);
            let ctl = [g(VT_HCMAP), g(VT_VCMAP), g(CTRLSTAT), g(DOTCLOCK), g(VT_XY), g(VT_FLAGS), g(FRM_SIZE_TILE), g(FRM_SIZE_PIXEL), g(FRM_CONTROL), g(OVR_CONTROL), g(OVR_WIDTH_TILE), g(DID_CONTROL), g(CRS_CTL), g(CRS_POS)];
            let wids: [u32; 32] = std::array::from_fn(|i| g(MODE + 4 * i as u32));
            memo.cmap.clear();
            memo.cmap.extend_from_slice(&s.r[(CMAP / 4) as usize..(CMAP / 4) as usize + 6144]);
            memo.gmap.clear();
            memo.gmap.extend_from_slice(&s.r[(GMAP / 4) as usize..(GMAP / 4) as usize + 256]);
            let crs: [u32; 67] = std::array::from_fn(|i| if i < 3 { g(CRS_CMAP1 + 4 * i as u32) } else { g(CRS_GLYPH + 4 * (i as u32 - 3)) });
            (ctl, wids, crs)
        };
        let [hcmap, vcmap, ctrlstat, dotclock, vt_xy, vt_flags, tile, frm_pixel, frm, ovr, ovr_tile, did, crs_ctl, crs_pos] = ctl;
        let (w, h) = (((hcmap >> 12) & 0xfff) as usize, ((vcmap >> 12) & 0xfff) as usize);
        if (ctrlstat >> 28) & 3 != 3 || dotclock & DOTCLOCK_RUN == 0 || vt_xy & VT_FREEZE != 0 || w == 0 || h == 0 || vt_flags & 0xa == 0xa || w > stride || h * stride > out.len() {
            return None;
        }
        ram.begin();
        let ram = &*ram;
        // Everything but the cursor's place, which only the bands under
        // the cursor show.
        let state = {
            let mut k = ScanMemo::hash(0x9E37_79B9, &ctl[..13]);
            for part in [&wids[..], &memo.cmap[..], &memo.gmap[..], &crs[..]] {
                k = ScanMemo::hash(k, part);
            }
            k ^ ((w as u64) << 40 | (h as u64) << 20 | stride as u64)
        };
        let fresh = !memo.valid || memo.state != state;
        if fresh {
            memo.shows = [None; 32];
        }
        let ScanMemo { cmap: cmap_words, gmap: gmap_words, shows, spans, rows, bands, tabs, chans, tiles, ovr_tiles, ovr_rgb, .. } = memo;
        let cmap = |i: u32| cmap_words[(i % 6144) as usize];
        let gmap = |v: u32, shift: u32| (gmap_words[(v & 0xff) as usize] >> shift) & 0xff;
        let pack = |r: u32, g: u32, b: u32| 0xff00_0000 | (b & 0xff) << 16 | (g & 0xff) << 8 | (r & 0xff);

        // The normal planes as one byte stream (section 2.3 of the spec).
        let rhs = (tile & 0x1f) as usize;
        let wt = ((tile >> 5) & 0xff) as usize;
        let bpp = 1usize << ((tile >> 13) & 3).min(2);
        let fb_h = (frm_pixel >> 16) as usize;
        let per_row = wt + (rhs != 0) as usize;
        let line_bytes = wt * 512 + rhs * 32;
        let dma = frm & 1 != 0 && per_row != 0 && line_bytes != 0;
        let rd16 = |a: u32| ram.dma_offset(a & !1).filter(|&p| ram.holds(p, 2)).map(|p| ram.get_be(p, 2)).unwrap_or(0);
        let rd32 = |a: u32| rd16(a) << 16 | rd16(a + 2);
        // A tile list's tiles as guest physical addresses, resolved once,
        // into the memo's list.
        let tile_list = |out: &mut Vec<Option<usize>>, on: bool, ctl: u32, n: usize| {
            out.clear();
            if !on {
                return;
            }
            let list = ctl & 0xffff_ffe0;
            out.extend((0..n).map(|i| match rd16(list + 2 * i as u32) {
                0 => None,
                e => ram.dma_offset(e << 16).filter(|&p| ram.holds(p, 0x10000)),
            }));
        };
        tile_list(tiles, dma, frm, (per_row * fb_h.div_ceil(128)).min(TILES_MAX));
        let tiles = &*tiles;
        // The pixel at byte `s` of the stream, where no tile row holds a
        // whole span (a stream whose lines are not the screen's).
        let fetch = |s: usize| -> u32 {
            let (line, col) = (s / line_bytes.max(1), s % line_bytes.max(1));
            if !dma || line >= fb_h {
                return 0;
            }
            let Some(Some(base)) = tiles.get((line / 128) * per_row + col / 512) else { return 0 };
            ram.get_be(base + (line % 128) * 512 + col % 512, bpp as u32)
        };
        let ovr_rhs = (ovr_tile & 0x1f) as usize;
        let ovr_per_row = ((ovr_tile >> 5) & 0xff) as usize + (ovr_rhs != 0) as usize;
        let ovr_line = ((ovr_tile >> 5) & 0xff) as usize * 512 + ovr_rhs * 32;
        let ovr_dma = ovr & 1 != 0 && ovr_per_row != 0 && ovr_line != 0;
        tile_list(ovr_tiles, ovr_dma, ovr, (ovr_per_row * h.div_ceil(128)).min(OVR_TILES_MAX));
        let ovr_tiles = &*ovr_tiles;
        // Overlay value v's colour: map entry 0x1100 + v, through gamma.
        if ovr_dma {
            for (v, o) in ovr_rgb.iter_mut().enumerate() {
                let c = cmap(0x1100 + v as u32);
                *o = pack(gmap(c >> 24, 24), gmap((c >> 16) & 0xff, 16), gmap((c >> 8) & 0xff, 8));
            }
        }
        let ovr_rgb = &*ovr_rgb;

        // Every line's spans of one window ID: (first x past the span, ID).
        let use_did = did & (1 << 16) != 0 && wids.iter().any(|&m| m != wids[0]);
        let table = (did & 0xffff) << 16;
        spans.clear();
        rows.clear();
        let mut frame_i = 0u32;
        for y in 0..h {
            rows.push(spans.len() as u32);
            if !use_did {
                spans.push((w as u16, 0));
                continue;
            }
            // Frame entry: 25:19 block, 18:11 offset, 10:0 last line. Its
            // line table (16-bit entries, 15:11 DID, 10:0 last x) sits in
            // one 512-byte block of the 64 KB table.
            let fe = rd32(table + 4 * frame_i.min(16383));
            let (block, off, yend) = ((fe >> 19) & 0x7f, (fe >> 11) & 0xff, fe & 0x7ff);
            let lt = table + 512 * block + 2 * off;
            let (mut x, mut k, mut last) = (0usize, 0u32, 0u8);
            while x < w && k < 256 - off {
                let le = rd16(lt + 2 * k);
                let (d, xend) = ((le >> 11) as u8 & 31, (le & 0x7ff) as usize);
                let end = (xend + 1).min(w).max(x);
                if end > x {
                    // A span of the ID before it only grows that one.
                    match spans.last_mut().filter(|s| s.1 == d && x > 0) {
                        Some(s) => s.0 = end as u16,
                        None => spans.push((end as u16, d)),
                    }
                    last = d;
                }
                x = end;
                k += 1;
            }
            // Anything past the table's last span keeps that span's ID.
            if x < w {
                match spans.last_mut().filter(|s| s.1 == last && x > 0) {
                    Some(s) => s.0 = w as u16,
                    None => spans.push((w as u16, last)),
                }
            }
            if y as u32 >= yend {
                frame_i += 1;
            }
        }
        rows.push(spans.len() as u32);

        // Per mode-table entry in use: how its pixels become colours.
        let show_of = |wid: u32, tab: &mut [u32], ch: &mut [[u32; 256]; 3]| -> Show {
            let typ = (wid >> 2) & 7;
            let cm = (wid >> 5) & 0x1f;
            let gamma = wid & (1 << 10) == 0;
            let finish = |mut rr: u32, mut gg: u32, mut bb: u32| {
                if typ >= 2 && cm != 0 {
                    rr = cmap((cm << 8) | rr) >> 24;
                    gg = (cmap((cm << 8) | gg) >> 16) & 0xff;
                    bb = (cmap((cm << 8) | bb) >> 8) & 0xff;
                }
                if gamma {
                    (rr, gg, bb) = (gmap(rr, 24), gmap(gg, 16), gmap(bb, 8));
                }
                (rr, gg, bb)
            };
            if typ > 4 {
                let t = ch;
                let mut plain = true;
                for v in 0..256u32 {
                    let (rr, gg, bb) = finish(v, v, v);
                    plain &= (rr & 0xff, gg & 0xff, bb & 0xff) == (v, v, v);
                    t[0][v as usize] = rr & 0xff;
                    t[1][v as usize] = (gg & 0xff) << 8;
                    t[2][v as usize] = (bb & 0xff) << 16;
                }
                // Every channel comes out as it went in: the word's bytes
                // the other way round.
                return if plain { Show::Plain } else { Show::Channels };
            }
            // A type narrower than the frame buffer reads one half of the
            // word: buf 10 the upper half, otherwise the lower.
            let (shift, mask) = if bpp > 1 {
                let half = bpp as u32 * 4;
                (if wid & 3 == 2 { half } else { 0 }, (1u32 << half) - 1)
            } else {
                (0, 0xff)
            };
            // The bits of the value the type reads.
            let bits = match typ { 0 | 2 => 8, 1 | 3 => 12, _ => 15 };
            let mask = mask & ((1u32 << bits) - 1);
            for p in 0..=mask {
                let (rr, gg, bb) = match typ {
                    0 => { let c = cmap((cm << 8) | (p & 0xff)); (c >> 24, (c >> 16) & 0xff, (c >> 8) & 0xff) }
                    1 => { let c = cmap(p & 0xfff); (c >> 24, (c >> 16) & 0xff, (c >> 8) & 0xff) }
                    2 => { let (r3, g3, b2) = ((p >> 5) & 7, (p >> 2) & 7, p & 3); ((r3 << 5) | (r3 << 2) | (r3 >> 1), (g3 << 5) | (g3 << 2) | (g3 >> 1), b2 * 0x55) }
                    3 => (((p >> 8) & 0xf) * 0x11, ((p >> 4) & 0xf) * 0x11, (p & 0xf) * 0x11),
                    _ => { let e = |v: u32| (v << 3) | (v >> 2); (e((p >> 10) & 0x1f), e((p >> 5) & 0x1f), e(p & 0x1f)) }
                };
                let (rr, gg, bb) = finish(rr, gg, bb);
                tab[p as usize] = pack(rr, gg, bb);
            }
            Show::Table { shift, mask }
        };
        let crs_on = crs_ctl & 1 != 0;
        let (cx, cy) = Self::cursor_xy(crs_pos);
        // Whether a line of the screen is a run of whole pixels in one line
        // of the stream, so a span is a run of words in each tile it crosses.
        let lined = dma && w * bpp == line_bytes;

        let n_bands = h.div_ceil(128);
        if fresh || bands.len() != n_bands {
            bands.clear();
            bands.resize(n_bands, 0);
        }
        let mut wrote = false;
        for band in 0..n_bands {
            let (y0, y1) = (band * 128, (band * 128 + 128).min(h));
            // What the band shows, in one number. A stream whose lines are
            // not the screen's has no band of tiles to itself: scanned
            // every time.
            let key = if lined {
                let mut k = ScanMemo::hash(band as u64 + 1, &[]);
                for (list, per_row, on) in [(&tiles, per_row, y0 < fb_h), (&ovr_tiles, ovr_per_row, ovr_dma)] {
                    for t in 0..if on { per_row } else { 0 } {
                        match list.get(band * per_row + t).copied().flatten() {
                            Some(base) => {
                                k = ScanMemo::hash(k ^ base as u64, ram.words(base, (y1 - y0) * 128).unwrap_or(&[]));
                            }
                            None => k = ScanMemo::hash(k, &[0]),
                        }
                    }
                }
                for s in &spans[rows[y0] as usize..rows[y1] as usize] {
                    k = ScanMemo::hash(k, &[s.0 as u32 | (s.1 as u32) << 16]);
                }
                k = ScanMemo::hash(k, &rows[y0..y1]);
                if crs_on && cy < y1 as i32 && cy + 32 > y0 as i32 {
                    k = ScanMemo::hash(k, &[crs_pos]);
                }
                Some(k | 1)
            } else {
                None
            };
            if !fresh && key.is_some_and(|k| k == bands[band]) {
                continue;
            }
            bands[band] = key.unwrap_or(0);
            wrote = true;
            for y in y0..y1 {
                let row = &mut out[y * stride..y * stride + w];
                let tile_row = if lined && y < fb_h { Some((y / 128) * per_row) } else { None };
                let mut x = 0;
                for &(end, d) in &spans[rows[y] as usize..rows[y + 1] as usize] {
                    let (end, d) = (end as usize, d as usize);
                    if shows[d].is_none() {
                        shows[d] = Some(show_of(wids[d], &mut tabs[d * SHOW_TAB..(d + 1) * SHOW_TAB], &mut chans[d]));
                    }
                    let show = ShowAt { kind: shows[d].unwrap(), tab: &tabs[d * SHOW_TAB..(d + 1) * SHOW_TAB], ch: &chans[d] };
                    while x < end {
                        // The words of this tile's row that hold pixels x..
                        let col = x * bpp;
                        let mut n = (end - x).min((512 - col % 512) / bpp);
                        if col % 4 != 0 {
                            // Up to the next word, pixel by pixel.
                            n = n.min((4 - col % 4) / bpp);
                        }
                        let words = tile_row
                            .and_then(|t| tiles.get(t + col / 512).copied().flatten())
                            .filter(|_| col % 4 == 0)
                            .and_then(|base| ram.words(base + (y % 128) * 512 + col % 512, (n * bpp).div_ceil(4)));
                        let dst = &mut row[x..x + n];
                        match words {
                            Some(words) => show.words(words, bpp, dst),
                            None => {
                                for (k, o) in dst.iter_mut().enumerate() {
                                    *o = show.one(fetch((y * w + x + k) * bpp));
                                }
                            }
                        }
                        x += n;
                    }
                }
                if ovr_dma {
                    // 8-bit pixels in their own tiles; zero is clear, and
                    // most of a screen's words are.
                    for x0 in (0..w.min(ovr_line)).step_by(512) {
                        let Some(Some(base)) = ovr_tiles.get((y / 128) * ovr_per_row + x0 / 512) else { continue };
                        let n = (w.min(ovr_line) - x0).min(512);
                        let Some(words) = ram.words(base + (y % 128) * 512, n.div_ceil(4)) else { continue };
                        // A clear run is told at a glance.
                        if words.iter().fold(0, |any, &word| any | word) == 0 {
                            continue;
                        }
                        for (k, &word) in words.iter().enumerate() {
                            if word == 0 {
                                continue;
                            }
                            for j in 0..4 {
                                let (x, v) = (x0 + 4 * k + j, (word >> (24 - 8 * j)) & 0xff);
                                if v != 0 && x < w {
                                    row[x] = ovr_rgb[v as usize];
                                }
                            }
                        }
                    }
                }
                if crs_on && (0..32).contains(&(y as i32 - cy)) {
                    let dy = (y as i32 - cy) as usize;
                    for dx in 0..32usize {
                        let x = cx + dx as i32;
                        if x < 0 || x as usize >= w {
                            continue;
                        }
                        let v = (crs[3 + 2 * dy + dx / 16] >> (30 - 2 * (dx % 16))) & 3;
                        if v != 0 {
                            let c = crs[v as usize - 1];
                            row[x as usize] = pack(c >> 24, (c >> 16) & 0xff, (c >> 8) & 0xff);
                        }
                    }
                }
            }
        }
        memo.state = state;
        memo.valid = true;
        Some((w as u32, h as u32, wrote))
    }

    /// Scan the frame out of RAM into `out` (R, G, B, A bytes, row 0 at the
    /// top), as GBE would. Returns the size drawn, or None when the display
    /// is off. `out` must hold the largest mode (2048 x 2048 pixels).
    pub fn render<M: ScanMem + std::ops::Index<usize, Output = u8>>(&self, mem: &M, out: &mut [u8]) -> Option<(u32, u32)> {
        let r = {
            let mut s = self.s.lock().unwrap();
            self.latch(&mut s);
            s.r.clone()
        };
        let g = |off: u32| Self::get(&r, off);
        let w = (g(VT_HCMAP) >> 12) & 0xfff;
        let h = (g(VT_VCMAP) >> 12) & 0xfff;
        if (g(CTRLSTAT) >> 28) & 3 != 3
            || g(DOTCLOCK) & DOTCLOCK_RUN == 0
            || g(VT_XY) & VT_FREEZE != 0
            || w == 0
            || h == 0
            || g(VT_FLAGS) & 0xa == 0xa
            || (w as usize * h as usize * 4) > out.len()
        {
            return None;
        }
        let (w, h) = (w as usize, h as usize);

        // The normal planes as one byte stream (section 2.3 of the spec).
        let tile = g(FRM_SIZE_TILE);
        let rhs = (tile & 0x1f) as usize;
        let wt = ((tile >> 5) & 0xff) as usize;
        let bpp = 1usize << ((tile >> 13) & 3).min(2);
        let fb_h = (g(FRM_SIZE_PIXEL) >> 16) as usize;
        let per_row = wt + (rhs != 0) as usize;
        let line_bytes = wt * 512 + rhs * 32;
        let frm = g(FRM_CONTROL);
        let dma = frm & 1 != 0 && per_row != 0 && line_bytes != 0;
        // Each tile's offset in `mem`, resolved once per frame.
        let mut tiles: Vec<Option<usize>> = Vec::new();
        if dma {
            let list = frm & 0xffff_ffe0;
            let n = per_row * fb_h.div_ceil(128);
            tiles.reserve(n);
            for i in 0..n.min(65536) {
                let e = mem
                    .dma_offset(list + 2 * i as u32)
                    .filter(|&o| o + 1 < mem.len())
                    .map(|o| u16::from_be_bytes([mem[o], mem[o + 1]]))
                    .unwrap_or(0);
                tiles.push(if e == 0 { None } else { mem.dma_offset((e as u32) << 16).filter(|&o| o + 0x10000 <= mem.len()) });
            }
        }
        let fetch = |s: usize| -> u32 {
            if !dma {
                return 0;
            }
            let (line, col) = (s / line_bytes, s % line_bytes);
            if line >= fb_h {
                return 0;
            }
            let Some(Some(base)) = tiles.get((line / 128) * per_row + col / 512) else { return 0 };
            let o = base + (line % 128) * 512 + col % 512;
            match bpp {
                1 => mem[o] as u32,
                2 => u16::from_be_bytes([mem[o], mem[o + 1]]) as u32,
                _ => u32::from_be_bytes([mem[o], mem[o + 1], mem[o + 2], mem[o + 3]]),
            }
        };

        // The overlay planes: 8-bit pixels over the normal ones, in their own
        // tile list (same width-in-tiles layout as the normal planes). Zero is
        // clear; anything else is colour map entry 0x1100 + the pixel, always
        // through the gamma map (GBE spec). The X server draws its pop-up
        // menus here.
        let ovr = g(OVR_CONTROL);
        let ovr_tile = g(OVR_WIDTH_TILE);
        let ovr_rhs = (ovr_tile & 0x1f) as usize;
        let ovr_per_row = ((ovr_tile >> 5) & 0xff) as usize + (ovr_rhs != 0) as usize;
        let ovr_line = ((ovr_tile >> 5) & 0xff) as usize * 512 + ovr_rhs * 32;
        let ovr_dma = ovr & 1 != 0 && ovr_per_row != 0 && ovr_line != 0;
        let ovr_tiles: Vec<Option<usize>> = if ovr_dma {
            let list = ovr & 0xffff_ffe0;
            (0..(ovr_per_row * h.div_ceil(128)).min(4096))
                .map(|i| {
                    let e = mem
                        .dma_offset(list + 2 * i as u32)
                        .filter(|&o| o + 1 < mem.len())
                        .map(|o| u16::from_be_bytes([mem[o], mem[o + 1]]))
                        .unwrap_or(0);
                    if e == 0 { None } else { mem.dma_offset((e as u32) << 16).filter(|&o| o + 0x10000 <= mem.len()) }
                })
                .collect()
        } else {
            Vec::new()
        };
        let ovr_at = |x: usize, y: usize| -> u32 {
            if !ovr_dma || x >= ovr_line {
                return 0;
            }
            let Some(Some(base)) = ovr_tiles.get((y / 128) * ovr_per_row + x / 512) else { return 0 };
            mem[base + (y % 128) * 512 + x % 512] as u32
        };

        // Each pixel's WID (mode-table entry) comes from the DID tables when
        // DID DMA is on and the 32 WIDs differ; otherwise WID 0, which is
        // all the PROM and the BSD consoles use. IRIX's X server runs 8-bit
        // indexed windows (the colour index in a pixel's low byte) beside
        // 24-bit ones, and only the DIDs say which a pixel belongs to.
        let did = g(DID_CONTROL);
        let wids: Vec<u32> = (0..32).map(|i| g(MODE + 4 * i)).collect();
        let use_did = did & (1 << 16) != 0 && wids.iter().any(|&m| m != wids[0]);
        let mut line_did = vec![0u8; if use_did { w } else { 0 }];
        let table = (did & 0xffff) << 16;
        let rd16 = |a: u32| mem.dma_offset(a).filter(|&o| o + 1 < mem.len()).map(|o| u16::from_be_bytes([mem[o], mem[o + 1]])).unwrap_or(0);
        let rd32 = |a: u32| (rd16(a) as u32) << 16 | rd16(a + 2) as u32;
        let mut frame_i = 0u32;
        let cmap = |i: u32| g(CMAP + 4 * (i % 6144));
        let gmap = |v: u32, shift: u32| (g(GMAP + 4 * (v & 0xff)) >> shift) & 0xff;
        let crs_on = g(CRS_CTL) & 1 != 0;
        let crs = g(CRS_POS);
        let probe_at = self.probe.lock().unwrap().0;
        let (cx, cy) = Self::cursor_xy(crs);

        for y in 0..h {
            if use_did {
                // Frame entry: 25:19 block, 18:11 offset, 10:0 last line. Its
                // line table (16-bit entries, 15:11 DID, 10:0 last x) sits in
                // one 512-byte block of the 64 KB table.
                let fe = rd32(table + 4 * frame_i.min(16383));
                let (block, off, yend) = ((fe >> 19) & 0x7f, (fe >> 11) & 0xff, fe & 0x7ff);
                let lt = table + 512 * block + 2 * off;
                let (mut x, mut k) = (0usize, 0u32);
                while x < w && k < 256 - off {
                    let le = rd16(lt + 2 * k);
                    let (d, xend) = ((le >> 11) as u8, (le & 0x7ff) as usize);
                    while x < w && x <= xend {
                        line_did[x] = d;
                        x += 1;
                    }
                    k += 1;
                }
                // Anything past the table's last span keeps that span's DID.
                let last = if x > 0 { line_did[x - 1] } else { 0 };
                line_did[x..].fill(last);
                if y as u32 >= yend {
                    frame_i += 1;
                }
            }
            for x in 0..w {
                let wid = if use_did { wids[line_did[x] as usize & 31] } else { wids[0] };
                let typ = (wid >> 2) & 7;
                let cm = (wid >> 5) & 0x1f;
                let gamma = wid & (1 << 10) == 0;
                let p = fetch((y * w + x) * bpp);
                // A type narrower than the frame buffer reads one half of the
                // word: buf 10 the upper half, otherwise the lower.
                let p = if typ <= 4 && bpp > 1 {
                    let half = bpp as u32 * 4;
                    let mask = (1u32 << half) - 1;
                    if wid & 3 == 2 { (p >> half) & mask } else { p & mask }
                } else {
                    p
                };
                let (mut rr, mut gg, mut bb) = match typ {
                    0 => {
                        let c = cmap((cm << 8) | (p & 0xff));
                        (c >> 24, (c >> 16) & 0xff, (c >> 8) & 0xff)
                    }
                    1 => {
                        let c = cmap(p & 0xfff);
                        (c >> 24, (c >> 16) & 0xff, (c >> 8) & 0xff)
                    }
                    2 => {
                        let (r3, g3, b2) = ((p >> 5) & 7, (p >> 2) & 7, p & 3);
                        ((r3 << 5) | (r3 << 2) | (r3 >> 1), (g3 << 5) | (g3 << 2) | (g3 >> 1), b2 * 0x55)
                    }
                    3 => (((p >> 8) & 0xf) * 0x11, ((p >> 4) & 0xf) * 0x11, (p & 0xf) * 0x11),
                    4 => {
                        let e = |v: u32| (v << 3) | (v >> 2);
                        (e((p >> 10) & 0x1f), e((p >> 5) & 0x1f), e(p & 0x1f))
                    }
                    _ => (p >> 24, (p >> 16) & 0xff, (p >> 8) & 0xff),
                };
                if typ >= 2 && cm != 0 {
                    rr = cmap((cm << 8) | rr) >> 24;
                    gg = (cmap((cm << 8) | gg) >> 16) & 0xff;
                    bb = (cmap((cm << 8) | bb) >> 8) & 0xff;
                }
                if gamma {
                    (rr, gg, bb) = (gmap(rr, 24), gmap(gg, 16), gmap(bb, 8));
                }
                let ov = ovr_at(x, y);
                if probe_at == Some((x, y)) {
                    let raw = fetch((y * w + x) * bpp);
                    self.probe.lock().unwrap().1 = format!(
                        "raw {raw:#010x} did {} wid {wid:#x} type {typ} cmap {cm} gamma {gamma} pixel {p:#x} rgb {rr:02x}{gg:02x}{bb:02x} overlay {ov:#x}",
                        if use_did { line_did[x] as i32 } else { -1 }
                    );
                }
                if ov != 0 {
                    let c = cmap(0x1100 + ov);
                    (rr, gg, bb) = (gmap(c >> 24, 24), gmap((c >> 16) & 0xff, 16), gmap((c >> 8) & 0xff, 8));
                }
                if crs_on {
                    let (dx, dy) = (x as i32 - cx, y as i32 - cy);
                    if (0..32).contains(&dx) && (0..32).contains(&dy) {
                        let word = g(CRS_GLYPH + 4 * (2 * dy as u32 + (dx as u32 / 16)));
                        let v = (word >> (30 - 2 * (dx as u32 % 16))) & 3;
                        if v != 0 {
                            let c = g(CRS_CMAP1 + 4 * (v - 1));
                            (rr, gg, bb) = (c >> 24, (c >> 16) & 0xff, (c >> 8) & 0xff);
                        }
                    }
                }
                let o = (y * w + x) * 4;
                out[o] = rr as u8;
                out[o + 1] = gg as u8;
                out[o + 2] = bb as u8;
                out[o + 3] = 255;
            }
        }
        Some((w as u32, h as u32))
    }
}

/// Narrower accesses reach the 32-bit register holding them.
impl BusDevice for Gbe {
    fn read8(&self, addr: u64) -> crate::traits::BusRead8 {
        crate::traits::BusRead8::ok(self.read32(addr & !3).data as u8)
    }
    fn read16(&self, addr: u64) -> crate::traits::BusRead16 {
        crate::traits::BusRead16::ok(self.read32(addr & !3).data as u16)
    }
    fn write8(&self, addr: u64, val: u8) -> u32 {
        self.write32(addr & !3, val as u32)
    }
    fn write16(&self, addr: u64, val: u16) -> u32 {
        self.write32(addr & !3, val as u32)
    }
    fn read32(&self, addr: u64) -> BusRead32 {
        BusRead32::ok(self.read_reg((addr as u32) & 0xffffc))
    }
    fn read64(&self, addr: u64) -> BusRead64 {
        let a = (addr as u32) & 0xffff8;
        BusRead64::ok((self.read_reg(a) as u64) << 32 | self.read_reg(a + 4) as u64)
    }
    fn write32(&self, addr: u64, val: u32) -> u32 {
        self.write_reg((addr as u32) & 0xffffc, val);
        BUS_OK
    }
    fn write64(&self, addr: u64, val: u64) -> u32 {
        let a = (addr as u32) & 0xffff8;
        self.write_reg(a, (val >> 32) as u32);
        self.write_reg(a + 4, val as u32);
        BUS_OK
    }
}

/// The registers (TLBs, colour maps and cursor among them), the beam's
/// timing reference, and the shadow writes still waiting for blanking. The
/// timing is in guest time, which the UST restores.
impl Saveable for Gbe {
    fn save_state(&self) -> toml::Value {
        let s = self.s.lock().unwrap();
        let mut t = toml::map::Map::new();
        t.insert("regs".into(), u32_slice_to_toml(&s.r));
        t.insert("t0".into(), hex_u64(s.t0));
        t.insert("reads".into(), hex_u64(s.reads));
        t.insert("seen_dots".into(), hex_u64(s.seen_dots));
        let pending = s.pending.iter().map(|&(off, val, frame)| {
            toml::Value::Array(vec![
                toml::Value::Integer(off as i64),
                toml::Value::Integer(val as i64),
                hex_u64(frame),
            ])
        }).collect();
        t.insert("pending".into(), toml::Value::Array(pending));
        toml::Value::Table(t)
    }

    fn load_state(&self, v: &toml::Value) -> Result<(), String> {
        let mut s = self.s.lock().unwrap();
        if let Some(r) = get_field(v, "regs") {
            load_u32_slice(r, &mut s.r);
        }
        let u = |k: &str| get_field(v, k).and_then(toml_u64).unwrap_or(0);
        s.t0 = u("t0");
        s.reads = u("reads");
        s.seen_dots = u("seen_dots");
        // The retraces are counted again from the display's next one, which
        // also makes what was pending live.
        s.vb = None;
        s.pending.clear();
        if let Some(toml::Value::Array(a)) = get_field(v, "pending") {
            for e in a {
                if let Some([off, val, frame]) = e.as_array().map(|x| x.as_slice()) {
                    s.pending.push((
                        toml_u32(off).unwrap_or(0),
                        toml_u32(val).unwrap_or(0),
                        toml_u64(frame).unwrap_or(0),
                    ));
                }
            }
        }
        Ok(())
    }
}

impl crate::traits::Device for Gbe {
    fn step(&self, _cycles: u64) {}
    fn stop(&self) {}
    fn start(&self) {}
    fn is_running(&self) -> bool { true }

    fn register_commands(&self) -> Vec<(String, String)> {
        vec![("gbe".to_string(), "GBE display engine: gbe status | gbe trace <file> [re,cpu,gbe,crime,irq|all] | gbe trace off|flush".to_string())]
    }

    fn execute_command(&self, cmd: &str, args: &[&str], mut w: Box<dyn std::io::Write + Send>) -> Result<(), String> {
        use std::io::Write;
        if cmd != "gbe" {
            return Err("Command not found".to_string());
        }
        match args.first().copied().unwrap_or("status") {
            "status" => {
                writeln!(w, "GBE: {}", self.summary()).ok();
                match self.video_totals() {
                    Some((h, v, hz)) => writeln!(w, "  timing: {h} x {v} total at {hz} Hz: {:.3} Hz", hz as f64 / (h as f64 * v as f64)).ok(),
                    None => writeln!(w, "  timing: none (dot clock stopped or no frame size)").ok(),
                };
                {
                    let s = self.s.lock().unwrap();
                    let (i01, i23) = (Self::get(&s.r, VT_INTR01), Self::get(&s.r, VT_INTR23));
                    writeln!(
                        w,
                        "  timing interrupts at lines {} {} {} {} (blank from line {}); frame run by {}",
                        (i01 >> 12) & 0xfff, i01 & 0xfff, (i23 >> 12) & 0xfff, i23 & 0xfff,
                        (Self::get(&s.r, VT_VCMAP) >> 12) & 0xfff,
                        match s.vb { Some((_, n)) => format!("the display ({n} retraces)"), None => "the service clock".into() },
                    ).ok();
                }
                Ok(())
            }
            "trace" => self.tr.command(&args[1..], &mut w),
            _ => Err("Usage: gbe status | trace <file> [re,cpu,gbe,crime,irq|all] | trace off|flush".to_string()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gbe() -> Gbe {
        let t = Arc::new(std::sync::atomic::AtomicU64::new(0));
        Gbe::new(Arc::new(move || t.load(std::sync::atomic::Ordering::Relaxed)))
    }

    #[test]
    fn gbe_save_load_round_trip() {
        let src = gbe();
        src.write32(DOTCLOCK as u64, DOTCLOCK_RUN | 0x0123);
        src.write32((CMAP + 4 * 7) as u64, 0x00ff_8000);
        {
            let mut s = src.s.lock().unwrap();
            s.t0 = 1_000_000;
            s.reads = 42;
            s.seen_dots = 9999;
            s.pending.push((FRM_CONTROL, 0x8000_0001, 17));
        }
        let v1 = src.save_state();

        let dst = gbe();
        dst.load_state(&v1).expect("load_state");
        assert_eq!(v1, dst.save_state(), "Gbe save_state mismatch after load_state round-trip");
    }
}
