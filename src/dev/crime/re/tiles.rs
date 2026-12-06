//! The registers a primitive draws with, and the tile TLBs decoded.
//!
//! Every tile TLB (A, B and C at 0x1000, 0x1200, 0x1400, the texture TLB
//! at 0x1600 and the clip-ID TLB at 0x16e0) is a run of 16-bit entries,
//! four to a 64-bit register, bit 15 valid and 14:0 the 64 KB tile. `Tiles`
//! holds them all with each valid tile's place in memory, decoded once per
//! change of the TLB registers or of the memory decode: a primitive then
//! finds a tile with one table read. TLB writes take effect once the pipe
//! has drained (spec), so a table never changes under a primitive.
//!
//! The engine keeps one copy of the tables, decoded again (with the pipe
//! drained) after a TLB write or a change of the memory decode.
//! `PipeRegs` is what a primitive draws with: a page of the pixel pipe's
//! registers (0x2000-0x21ff) and the tables, by reference. Setup reads the
//! live registers; a queued primitive's workers read its render-state
//! version's page (`state.rs`).

use std::ops::Index;
use std::sync::Arc;

use crate::dev::crime::mem::RamWindow;

/// Entries from 0x1000 to the end of TLB.cid (0x1700), two bytes each.
pub(super) const TLB_ENTRIES: usize = 0x700 / 2;

/// The entry index of entry `e` of the TLB at register offset `tlb`.
#[inline(always)]
pub(super) fn entry_index(tlb: u32, e: u32) -> usize {
    ((tlb - 0x1000) / 2 + e) as usize
}

/// A register file the pixel pipe reads: the engine's own registers, or a
/// primitive's copy. Indexed by word (offset / 4), as the register vector.
pub(super) trait RegFile: Index<usize, Output = u32> {
    /// Raw TLB entry `idx` (`entry_index`).
    fn tlb_entry(&self, idx: usize) -> u16;
    /// Where entry `idx`'s tile starts in `mem`, if the entry is valid and
    /// the whole tile is fitted memory.
    fn tile_base(&self, mem: &RamWindow, idx: usize) -> Option<usize>;
}

impl RegFile for [u32] {
    #[inline]
    fn tlb_entry(&self, idx: usize) -> u16 {
        let w = self[0x1000 / 4 + idx / 2];
        if idx % 2 == 0 { (w >> 16) as u16 } else { w as u16 }
    }

    fn tile_base(&self, mem: &RamWindow, idx: usize) -> Option<usize> {
        let e = self.tlb_entry(idx);
        if e & 0x8000 == 0 {
            return None;
        }
        // From a one-entry cache: a primitive stays in one tile for many
        // pixels, and resolving the tile through the memory decode every
        // pixel was a fifth of the engine's time under perfly. (In the
        // memory, not a thread-local: on macOS each thread-local access is
        // a call.)
        let tile = (e & 0x7fff) as u64;
        let key = tile | (mem.decode_gen() << 16);
        let (k, b) = mem.tile.get();
        if k == key {
            return Some(b);
        }
        let b = tile_offset(mem, tile)?;
        mem.tile.set((key, b));
        Some(b)
    }
}

impl RegFile for Vec<u32> {
    fn tlb_entry(&self, idx: usize) -> u16 {
        self[..].tlb_entry(idx)
    }

    fn tile_base(&self, mem: &RamWindow, idx: usize) -> Option<usize> {
        self[..].tile_base(mem, idx)
    }
}

/// Tile `tile`'s offset in `mem`, if all 64 KB of it are there.
fn tile_offset(mem: &RamWindow, tile: u64) -> Option<usize> {
    mem.dma_offset((tile as u32) << 16).filter(|&o| mem.holds(o, 0x10000))
}

/// The engine's one copy of the tables: decoded again, after the pipe has
/// drained, once a TLB register or the memory decode has changed.
pub(super) struct TileTable {
    t: Box<std::cell::UnsafeCell<Tiles>>,
    ok: std::sync::atomic::AtomicBool,
}

// SAFETY: only the raster thread writes the tables, with nothing queued;
// workers read them while their primitives are queued.
unsafe impl Sync for TileTable {}

impl TileTable {
    pub(super) fn new() -> TileTable {
        TileTable {
            t: Box::new(std::cell::UnsafeCell::new(Tiles { entries: [0; TLB_ENTRIES], base: [usize::MAX; TLB_ENTRIES], decode_gen: u64::MAX })),
            ok: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// A TLB register was written.
    pub(super) fn invalidate(&self) {
        self.ok.store(false, std::sync::atomic::Ordering::Relaxed);
    }

    /// The tables for registers `r` and the decode `mem` has now, and
    /// whether they were decoded again: then `drain` first waits for every
    /// queued primitive. Raster thread only.
    pub(super) fn current(&self, r: &[u32], mem: &mut RamWindow, drain: impl FnOnce(&mut RamWindow)) -> (*const Tiles, bool) {
        use std::sync::atomic::Ordering::Relaxed;
        let p = self.t.get();
        // SAFETY: only this thread writes the tables.
        let stale = !self.ok.load(Relaxed) || unsafe { (*p).decode_gen } != mem.decode_gen();
        if stale {
            drain(mem);
            // SAFETY: drained: no primitive reads them now.
            unsafe { (*p).rebuild(r, mem) };
            self.ok.store(true, Relaxed);
        }
        (p, stale)
    }
}

/// Every tile TLB entry and where its tile is.
pub(super) struct Tiles {
    entries: [u16; TLB_ENTRIES],
    /// `usize::MAX` for an invalid entry or a tile outside memory.
    base: [usize; TLB_ENTRIES],
    /// The memory decode the bases were read through.
    pub(super) decode_gen: u64,
}

impl Tiles {
    /// The texture TLB's 128 entries' tile bases (`usize::MAX` where
    /// invalid), for the fragment JIT.
    pub(super) fn tex_bases(&self) -> *const usize {
        self.base[entry_index(super::re_reg::TLB_TEX, 0)..].as_ptr()
    }

    pub(super) fn build(r: &[u32], mem: &RamWindow) -> Tiles {
        let mut t = Tiles { entries: [0; TLB_ENTRIES], base: [usize::MAX; TLB_ENTRIES], decode_gen: 0 };
        t.rebuild(r, mem);
        t
    }

    /// Decode the TLBs again, in place.
    pub(super) fn rebuild(&mut self, r: &[u32], mem: &RamWindow) {
        self.decode_gen = mem.decode_gen();
        for i in 0..TLB_ENTRIES {
            let e = r.tlb_entry(i);
            self.entries[i] = e;
            self.base[i] = if e & 0x8000 != 0 { tile_offset(mem, (e & 0x7fff) as u64).unwrap_or(usize::MAX) } else { usize::MAX };
        }
    }
}

/// The pixel pipe's page of registers.
pub(super) const PAGE: usize = 0x2000 / 4;
pub(super) const PAGE_WORDS: usize = 0x200 / 4;

/// Words of the pixel pipe's page that are not render state: a
/// primitive's own geometry and colours (vertices, shade, depth, fog and
/// texture coordinate steppers, antialiasing, FG and BG, the stipple
/// position the engine writes back) and the transfer addresses, which only
/// copies read, on the raster thread. A write to any other word that
/// changes it starts a new render-state version (`StateRing`).
pub(super) const GEOMETRY_WORD: [bool; PAGE_WORDS] = {
    let mut g = [false; PAGE_WORDS];
    // (first offset, end offset) of each run.
    let runs: [(u32, u32); 11] = [
        (0x2060, 0x2064), // PRIMITIVE
        (0x2070, 0x2078), // VERTEX_0, VERTEX_1
        (0x2080, 0x2098), // GL vertices
        (0x20a0, 0x20b8), // transfer addresses and steps
        (0x20c0, 0x20c4), // STIPPLE_MODE (index and count)
        (0x20d0, 0x20dc), // FG, BG
        (0x20e0, 0x2110), // shade starts and gradients
        (0x2120, 0x2160), // texture coordinate steppers, scale flags
        (0x2178, 0x2190), // fog stepper
        (0x2190, 0x2198), // antialiasing
        (0x21c8, 0x21e0), // depth stepper
    ];
    let mut k = 0;
    while k < runs.len() {
        let mut o = runs[k].0;
        while o < runs[k].1 {
            g[((o - 0x2000) / 4) as usize] = true;
            o += 4;
        }
        k += 1;
    }
    g
};

/// What a primitive draws with: a page of the pixel pipe's registers and
/// the tile tables, by reference. Workers get the page of the primitive's
/// render-state version and the engine's one copy of the tables, both kept
/// unchanged while it is queued; setup reads the live registers.
pub(super) struct PipeRegs {
    page: *const u32,
    tiles: *const Tiles,
    /// A page and tables of its own (tests).
    own: Option<Box<([u32; PAGE_WORDS], Arc<Tiles>)>>,
}

// SAFETY: the page and tables are read only, and outlive the primitive
// (`view`'s contract).
unsafe impl Send for PipeRegs {}
unsafe impl Sync for PipeRegs {}

impl PipeRegs {
    /// A copy of its own of `r`'s page and `tiles` (tests).
    pub(super) fn new(r: &[u32], tiles: Arc<Tiles>) -> PipeRegs {
        let mut own = Box::new(([0; PAGE_WORDS], tiles));
        own.0.copy_from_slice(&r[PAGE..PAGE + PAGE_WORDS]);
        PipeRegs { page: own.0.as_ptr(), tiles: Arc::as_ptr(&own.1), own: Some(own) }
    }

    /// The page at `page` (`PAGE_WORDS` words) and the tables at `tiles`.
    ///
    /// # Safety
    /// Both stay alive and unchanged for as long as the result is used.
    pub(super) unsafe fn view(page: *const u32, tiles: *const Tiles) -> PipeRegs {
        PipeRegs { page, tiles, own: None }
    }

    pub(super) fn tiles(&self) -> &Tiles {
        let _ = &self.own;
        // SAFETY: `view`'s contract, or our own.
        unsafe { &*self.tiles }
    }
}

impl Index<usize> for PipeRegs {
    type Output = u32;
    /// Word `i` (offset / 4) of the pixel pipe's page. Anything else is a
    /// register a primitive must not read once started: a TLB goes through
    /// the tables, the rest belongs to the MTE and the interface buffer.
    #[inline(always)]
    fn index(&self, i: usize) -> &u32 {
        let k = i.wrapping_sub(PAGE);
        assert!(k < PAGE_WORDS, "register word {i:#x} is not in the pixel pipe's page");
        // SAFETY: in the page, which `view`'s contract keeps alive.
        unsafe { &*self.page.add(k) }
    }
}

impl RegFile for PipeRegs {
    #[inline(always)]
    fn tlb_entry(&self, idx: usize) -> u16 {
        self.tiles().entries[idx]
    }

    #[inline(always)]
    fn tile_base(&self, _mem: &RamWindow, idx: usize) -> Option<usize> {
        let b = self.tiles().base[idx];
        (b != usize::MAX).then_some(b)
    }
}
