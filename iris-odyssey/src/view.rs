//! One field of a surface in board memory, as a drawing reaches it: the
//! colour of the front or back buffer, depth, stencil, the window-id byte or
//! the overlay byte. Built from the registers that name it (the pixel mode,
//! block 0x017; the scan-out bases for the window-id buffer) and nothing
//! else; `Rows` adds the memory.
//!
//! The accessors trade in the model's words: a colour as 0xRRGGBBAA, depth
//! as its 24-bit value, a byte as itself; a field stored any other way
//! converts through its codec (field.rs). Memory is words (vram.rs): a
//! field is a bit range of one.

use super::field::{Codec, Field, Layout, FIELD_FOUR, PIXEL_FMT_B};
use super::vram::{Format, Surface, VramPtr, PITCH_MASK, TILE, UNIT};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum Kind {
    /// No such field: loads find nothing, stores are dropped.
    #[default]
    None,
    /// R, G, B, A, 8 bits each, R highest.
    Rgba8,
    /// A 24-bit depth word in three bytes.
    Z24,
    Byte,
    /// Any other field (field.rs), converted through the 0xRRGGBBAA word.
    Coded(Codec),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct View {
    /// The surface's first byte.
    base: u64,
    pitch: u32,
    log2: u8,
    /// The field's first byte inside the pixel.
    at: u8,
    pub kind: Kind,
    pub width: u32,
    pub height: u32,
}

/// The largest drawable on a side (published); a surface's rows past it
/// are no drawing's.
pub(crate) const MAX_DIM: u32 = 4096;

impl View {
    fn of(s: &Surface, at: u8, kind: Kind, height: u32) -> View {
        View {
            base: s.base as u64 * UNIT,
            pitch: s.pitch,
            log2: s.bpp_log2,
            at,
            kind,
            width: s.pitch * TILE,
            height,
        }
    }

    /// Colour field `f` of surface `s`.
    pub fn colour(s: &Surface, f: Field, height: u32) -> View {
        let kind = match f.codec {
            Codec::Texel { bytes: 4, field: FIELD_FOUR } => Kind::Rgba8,
            Codec::Byte => Kind::Byte,
            c => Kind::Coded(c),
        };
        View::of(s, f.at, kind, height)
    }

    /// The same field holding its word as codec `c`.
    pub fn with_codec(self, c: Codec) -> View {
        let kind = match c {
            Codec::Texel { bytes: 4, field: FIELD_FOUR } => Kind::Rgba8,
            Codec::Byte => Kind::Byte,
            c => Kind::Coded(c),
        };
        View { kind, ..self }
    }

    /// The depth and stencil fields of layout `l` over `s`.
    pub fn depth_stencil(s: &Surface, l: &Layout, height: u32) -> (View, View) {
        match l.depth {
            Some(at) => (View::of(s, at, Kind::Z24, height), View::of(s, at + 3, Kind::Byte, height)),
            None => (View::default(), View::default()),
        }
    }

    /// The byte address of the field at (x, y), when it is in the view.
    #[inline(always)]
    pub fn offset(&self, x: i32, y: i32) -> Option<u64> {
        if self.kind == Kind::None || x < 0 || y < 0 || x as u32 >= self.width || y as u32 >= self.height {
            return None;
        }
        Some(self.addr(x, y))
    }

    /// The byte address of the field at (x, y), unchecked.
    #[inline(always)]
    pub fn addr(&self, x: i32, y: i32) -> u64 {
        const { assert!(TILE == 16) };
        let (x, y) = (x as u32 as u64, y as u32 as u64);
        let tile = (y >> 4).wrapping_mul(self.pitch as u64).wrapping_add(x >> 4);
        self.base.wrapping_add((tile << 8 | (y & 15) << 4 | (x & 15)) << self.log2).wrapping_add(self.at as u64)
    }

    /// The view's placement: the surface's first byte, its pitch in tiles,
    /// log2 of its pixel size and the field's byte inside the pixel (for
    /// the GPU instantiation's slots).
    #[cfg_attr(not(feature = "wgpu"), allow(dead_code, reason = "used by the GPU raster unit"))]
    pub fn parts(&self) -> (u64, u32, u8, u8) {
        (self.base, self.pitch, self.log2, self.at)
    }

    /// The view `by` bytes further into the pixel.
    pub fn shifted(mut self, by: i64) -> View {
        self.at = (self.at as i64 + by) as u8;
        self
    }

    fn field(&self) -> Field {
        let codec = match self.kind {
            Kind::Coded(c) => c,
            _ => Codec::Byte,
        };
        Field { at: 0, codec }
    }

    /// Bytes the field covers: what a raw copy moves.
    pub fn len(&self) -> u32 {
        match self.kind {
            Kind::None => 0,
            Kind::Rgba8 => 4,
            Kind::Z24 => 3,
            Kind::Byte => 1,
            // The field is 8 bytes; its lanes fill the first 6, and a raw
            // copy moves all 8.
            Kind::Coded(Codec::Lanes) => 8,
            Kind::Coded(Codec::Byte) => 1,
            Kind::Coded(Codec::Texel { bytes, .. }) => bytes as u32,
        }
    }

    /// The view's surface as a draw mark's store (`display::Marks`): its
    /// first byte, pitch and pixel size.
    pub fn store_key(&self) -> u64 {
        store_key(self.base, self.pitch, self.log2)
    }

    /// The bytes of a pixel the field covers, a bit each from the pixel's
    /// first byte; every byte for a pixel too large to name them.
    pub fn pixel_bytes(&self) -> u64 {
        pixel_bytes(self.at as u32, self.len())
    }

    /// Bytes the field holds its value in (a coded field's codec).
    fn value_len(&self) -> u32 {
        match self.kind {
            Kind::Coded(_) => self.field().value_len(),
            _ => self.len(),
        }
    }
}

/// A surface as a draw mark's store: its first byte, its pitch in tiles
/// and log2 of its pixel size.
pub(crate) fn store_key(base: u64, pitch: u32, log2: u8) -> u64 {
    (base & 0xffff_ffff) | (pitch as u64 & 0xff_ffff) << 32 | (log2 as u64) << 56
}

/// Bytes `at` to `at + len` of a pixel as a mark's planes.
pub(crate) fn pixel_bytes(at: u32, len: u32) -> u64 {
    if len == 0 {
        0
    } else if at + len > 64 {
        u64::MAX
    } else {
        (u64::MAX >> (64 - len)) << at
    }
}

/// Where a drawing lands, from the board's registers alone: the pixel
/// mode's colour fields (A and B, chosen by the buffer select), its depth
/// and stencil, and the window-id and overlay bytes of the window-id buffer
/// the scan-out names (PB&J 0x2800 base, 0x2807 stride), which the id test
/// reads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DestViews {
    pub colour: [View; 2],
    pub depth: View,
    pub stencil: View,
    pub did: View,
    pub overlay: View,
    /// The status word's SCRATCH_BUFFER: no buffer select, window clip,
    /// id test or window offset.
    pub scratch: bool,
}

impl DestViews {
    pub fn of(pixel_mode: &[u32; 4], wid_base: u32, wid_stride: u32) -> DestViews {
        let f = Format::decode(pixel_mode[2]);
        let s = Surface::new(pixel_mode[0], pixel_mode[1] & PITCH_MASK, f.fb_log2);
        let l = Layout::of(f);
        let (depth, stencil) = View::depth_stencil(&s, &l, MAX_DIM);
        let w = Surface::new(wid_base, wid_stride, 1);
        let wl = Layout::of(Format { fb_log2: 1, win_log2: 1, pixel_fmt: PIXEL_FMT_B, ..Default::default() });
        DestViews {
            colour: [View::colour(&s, l.front, MAX_DIM), View::colour(&s, l.back, MAX_DIM)],
            depth,
            stencil,
            did: if wid_stride != 0 { View::colour(&w, wl.front, MAX_DIM) } else { View::default() },
            overlay: if wid_stride != 0 { View::colour(&w, wl.back, MAX_DIM) } else { View::default() },
            scratch: f.scratch,
        }
    }
}

/// A view with the memory it reaches.
#[derive(Clone, Copy)]
pub(crate) struct Rows {
    mem: VramPtr,
    pub v: View,
}

impl Default for Rows {
    fn default() -> Rows {
        Rows { mem: VramPtr::null(), v: View::default() }
    }
}

impl Rows {
    pub fn new(mem: VramPtr, v: View) -> Rows {
        Rows { mem, v }
    }

    /// The same rows, storing quietly (`VramPtr::quiet`).
    pub fn quiet(&self) -> Rows {
        Rows { mem: self.mem.quiet(), v: self.v }
    }

    /// The memory, for a store that addresses the field itself (`addr`).
    #[inline(always)]
    pub fn mem(&self) -> VramPtr {
        self.mem
    }

    /// The field's byte address at (x, y), unchecked: the rasteriser and
    /// the clip rectangles keep a drawing in its window. For a view of a
    /// field the surface has (`kind` not None).
    #[inline(always)]
    pub fn addr(&self, x: i32, y: i32) -> u64 {
        self.v.addr(x, y)
    }

    /// The field's word (see the module), when (x, y) is in the view.
    #[inline(always)]
    pub fn load_word(&self, x: i32, y: i32) -> Option<u32> {
        let a = self.v.offset(x, y)?;
        let v = self.mem.load(a, self.v.value_len());
        Some(match self.v.kind {
            Kind::Coded(_) => self.v.field().load(v),
            _ => v as u32,
        })
    }

    #[inline(always)]
    pub fn store_word(&self, x: i32, y: i32, w: u32) {
        let Some(a) = self.v.offset(x, y) else { return };
        let v = match self.v.kind {
            Kind::Coded(_) => self.v.field().store(w),
            Kind::Z24 => w as u64 & 0xff_ffff,
            Kind::Byte => w as u64 & 0xff,
            _ => w as u64,
        };
        self.mem.store(a, self.v.value_len(), v);
    }

    #[inline(always)]
    pub fn load1(&self, x: i32, y: i32) -> Option<u8> {
        let a = self.v.offset(x, y)?;
        Some(self.mem.load(a, 1) as u8)
    }

    #[inline(always)]
    pub fn store1(&self, x: i32, y: i32, v: u8) {
        if let Some(a) = self.v.offset(x, y) {
            self.mem.store(a, 1, v as u64);
        }
    }

    /// The field's raw value, all `len()` bytes of it, unconverted.
    pub fn load_raw(&self, x: i32, y: i32) -> u64 {
        self.v.offset(x, y).map_or(0, |a| self.mem.load(a, self.v.len()))
    }

    pub fn store_raw(&self, x: i32, y: i32, v: u64) {
        if let Some(a) = self.v.offset(x, y) {
            self.mem.store(a, self.v.len(), v);
        }
    }

    /// load_raw() of the pixels from (x0, y) on, one for each of `out`: a
    /// tile's row of sixteen is consecutive pixels, so the address is worked
    /// out once a run and the view's bounds once a row.
    pub fn load_raw_row(&self, y: i32, x0: i32, out: &mut [u64]) {
        let Some((lo, hi)) = self.in_view(y, x0, out.len()) else { return out.fill(0) };
        out[..lo].fill(0);
        out[hi..].fill(0);
        let (len, stride) = (self.v.len(), 1u64 << self.v.log2);
        let mut i = lo;
        while i < hi {
            let x = x0.wrapping_add(i as i32);
            let n = (16 - (x & 15) as usize).min(hi - i);
            let mut a = self.v.addr(x, y);
            for o in &mut out[i..i + n] {
                *o = self.mem.load(a, len);
                a = a.wrapping_add(stride);
            }
            i += n;
        }
    }

    /// store_raw() of `src` at the pixels from (x0, y) on, likewise.
    pub fn store_raw_row(&self, y: i32, x0: i32, src: &[u64]) {
        let Some((lo, hi)) = self.in_view(y, x0, src.len()) else { return };
        let (len, stride) = (self.v.len(), 1u64 << self.v.log2);
        let mut i = lo;
        while i < hi {
            let x = x0.wrapping_add(i as i32);
            let n = (16 - (x & 15) as usize).min(hi - i);
            let mut a = self.v.addr(x, y);
            for &v in &src[i..i + n] {
                self.mem.store_quiet(a, len, v);
                a = a.wrapping_add(stride);
            }
            i += n;
        }
        if lo < hi {
            self.mem.mark_written();
        }
    }

    /// Which of the `n` pixels from (x0, y) on are in the view, as a range
    /// of their numbers; None when the row is not.
    fn in_view(&self, y: i32, x0: i32, n: usize) -> Option<(usize, usize)> {
        if self.v.kind == Kind::None || y < 0 || y as u32 >= self.v.height {
            return None;
        }
        let (x0, n) = (x0 as i64, n as i64);
        let lo = (-x0).clamp(0, n);
        let hi = (self.v.width as i64 - x0).clamp(lo, n);
        Some((lo as usize, hi as usize))
    }

    /// Store the same word at pixels x0 to x1 of row y, those in the view.
    /// The word is encoded for the field once, as store_word() encodes it.
    pub fn fill(&self, y: i32, x0: i32, x1: i32, w: u32) {
        let (x0, x1) = (x0.max(0), x1.min(self.v.width as i32 - 1));
        if self.v.kind == Kind::None || y < 0 || y as u32 >= self.v.height || x0 > x1 {
            return;
        }
        let v = match self.v.kind {
            Kind::Coded(_) => self.v.field().store(w),
            Kind::Z24 => w as u64 & 0xff_ffff,
            Kind::Byte => w as u64 & 0xff,
            _ => w as u64,
        };
        let len = self.v.value_len();
        // Tile row segments (16 pixels) whose words the field fills
        // whole or by a fixed merge store as slice runs; anything else
        // keeps the per-pixel stores.
        let stride = 1u32 << self.v.log2;
        let mut x = x0;
        while x <= x1 {
            let seg_end = x1.min((x & !15) + 15);
            let seg_len = (seg_end - x + 1) as usize;
            let a = self.v.addr(x, y);
            // By where the field sits in its word: at % 8 == 0 puts a
            // 4-byte field in a word's high half, == 4 in its low half;
            // a 3-byte field at == 0 covers the top three bytes.
            let done = match (len, stride, self.v.at % 8) {
                (4, 4, 0) => self.mem.fill_halves(a, seg_len, 0, v as u32),
                (3, 4, 0) => self.mem.fill_halves(a, seg_len, 0x0000_00FF, (v as u32) << 8),
                (4, 8, 0) => self.mem.fill_words_step(a, seg_len, 1, 0xFFFF_FFFF, v << 32),
                (4, 8, 4) => self.mem.fill_words_step(a, seg_len, 1, 0xFFFF_FFFF_0000_0000, v),
                (4, 16, 0) => self.mem.fill_words_step(a, seg_len, 2, 0xFFFF_FFFF, v << 32),
                (4, 16, 4) => self.mem.fill_words_step(a, seg_len, 2, 0xFFFF_FFFF_0000_0000, v),
                (3, 8, 0) => self.mem.fill_words_step(a, seg_len, 1, 0x0000_00FF_FFFF_FFFF, v << 40),
                (3, 16, 0) => self.mem.fill_words_step(a, seg_len, 2, 0x0000_00FF_FFFF_FFFF, v << 40),
                // Any other field that lies in one word of a pixel of whole
                // words: the same merge, its mask from where the field is.
                // The X server's colour-index windows are these (a 2-byte
                // field at byte 6 of a 16-byte pixel).
                (1..=7, 8.., _) if (a & 7) as u32 + len <= 8 => {
                    let shift = 64 - 8 * ((a & 7) as u32 + len);
                    let m = ((1u64 << (8 * len)) - 1) << shift;
                    self.mem.fill_words_step(a, seg_len, (stride / 8) as usize, !m, (v << shift) & m)
                }
                _ => false,
            };
            if !done {
                for gx in x..=seg_end {
                    self.mem.store_quiet(self.v.addr(gx, y), len, v);
                }
            }
            x = seg_end + 1;
        }
        self.mem.mark_written();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::vram::Vram;

    #[test]
    fn a_double_buffered_window_keeps_its_fields_apart() {
        let mut m = Vram::new(1 << 20);
        let s = Surface::new(0x100, 2, 4);
        let l = Layout::of(Format::decode(0x20406d50));
        let mem = m.ptr();
        let front = Rows::new(mem, View::colour(&s, l.front, 64));
        let back = Rows::new(mem, View::colour(&s, l.back, 64));
        let (dv, sv) = View::depth_stencil(&s, &l, 64);
        let (depth, stencil) = (Rows::new(mem, dv), Rows::new(mem, sv));
        front.store_word(5, 17, 0x0102_0304);
        back.store_word(5, 17, 0x0506_0708);
        depth.store_word(5, 17, 0xab_cdef);
        stencil.store1(5, 17, 0x5a);
        assert_eq!(front.load_word(5, 17), Some(0x0102_0304));
        assert_eq!(back.load_word(5, 17), Some(0x0506_0708));
        assert_eq!(depth.load_word(5, 17), Some(0xab_cdef));
        assert_eq!(stencil.load1(5, 17), Some(0x5a));
        // What the scan-out's display mode for this window reads.
        let shown = super::super::frame::mode_fields(0x009655a6);
        let px = s.offset(5, 17);
        let read = |f: &super::super::field::Field| f.load(mem.load(px + f.at as u64, f.value_len()));
        assert_eq!(read(&shown[0]), 0x0102_0304);
        assert_eq!(read(&shown[1]), 0x0506_0708);
        assert_eq!(depth.load_word(6, 17), Some(0));
        assert_eq!(front.load_word(32, 0), None);
    }

    #[test]
    fn a_4444_field_converts_on_the_way() {
        let mut m = Vram::new(1 << 20);
        let s = Surface::new(0x100, 2, 3);
        let l = Layout::of(Format::decode(0x49d0));
        assert_eq!((l.front.at, l.back.at, l.depth), (6, 4, Some(0)));
        let front = Rows::new(m.ptr(), View::colour(&s, l.front, 64));
        front.store_word(1, 1, 0xa520_ff00);
        assert_eq!(front.load_word(1, 1), Some(0xaa22_ff00));
    }

    /// fill() leaves what a store of each pixel leaves, memory and dirty
    /// map, for every field position, start and length across two tiles.
    #[test]
    fn a_fill_is_its_pixels_stores() {
        let mut bad = Vec::new();
        let noise: Vec<u64> = (0..1u64 << 12).map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15)).collect();
        let (mut a, mut b) = (Vram::new(1 << 15), Vram::new(1 << 15));
        a.track_dirty();
        b.track_dirty();
        let (pa, pb) = (a.ptr(), b.ptr());
        let texel = |bytes| Codec::Texel { bytes, field: FIELD_FOUR };
        for (codec, len) in [(Codec::Byte, 1u8), (texel(2), 2), (texel(4), 4), (Codec::Lanes, 6), (Codec::Byte, 3)] {
            for log2 in 0..=5u8 {
                for at in (0..1u8 << log2).filter(|at| at + len <= 1 << log2 && at % 8 + len <= 8) {
                    // The last base ends the surface's first row of tiles at the end of memory.
                    let row = 2 * 256u64 << log2;
                    for base in [0x100u32, (((1u64 << 15) - row) / UNIT) as u32] {
                        let s = Surface::new(base, 2, log2);
                        let v = if len == 3 { View::of(&s, at, Kind::Z24, 16) } else { View::colour(&s, Field { at, codec }, 16) };
                        let mut wrong = 0;
                        for x0 in 0..32 {
                            for x1 in x0..32 {
                                for y in [0, 15] {
                                    pa.write_words_untracked(0, &noise);
                                    pb.write_words_untracked(0, &noise);
                                    pa.clear_dirty();
                                    pb.clear_dirty();
                                    Rows::new(pa, v).fill(y, x0, x1, 0x1234_5678);
                                    for x in x0..=x1 {
                                        Rows::new(pb, v).store_word(x, y, 0x1234_5678);
                                    }
                                    let same = pa.words(0, noise.len()) == pb.words(0, noise.len());
                                    let dirty = pa.take_dirty_runs() == pb.take_dirty_runs();
                                    if !(same && dirty) {
                                        if wrong == 0 {
                                            println!("len {len} stride {} at {at} base {base:#x}: first wrong x {x0}..={x1} y {y} memory {same} dirty {dirty}", 1 << log2);
                                        }
                                        wrong += 1;
                                    }
                                }
                            }
                        }
                        if wrong != 0 {
                            bad.push((len, log2, at, base, wrong));
                        }
                    }
                }
            }
        }
        assert!(bad.is_empty(), "(len, log2, at, base, fills wrong of 1056): {bad:?}");
    }

    /// load_raw_row() and store_raw_row() leave and give what load_raw() and
    /// store_raw() of each pixel do, memory and dirty map, for every field
    /// position, across tiles and off both edges of the view.
    #[test]
    fn a_row_is_its_pixels_loads_and_stores() {
        let noise: Vec<u64> = (0..1u64 << 12).map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15)).collect();
        let (mut a, mut b) = (Vram::new(1 << 15), Vram::new(1 << 15));
        a.track_dirty();
        b.track_dirty();
        let (pa, pb) = (a.ptr(), b.ptr());
        let texel = |bytes| Codec::Texel { bytes, field: FIELD_FOUR };
        let mut cases = 0;
        // A raw row moves len() bytes: all 8 of a Lanes field, not its 6 value bytes.
        for (codec, len) in [(Codec::Byte, 1u8), (texel(2), 2), (texel(4), 4), (Codec::Lanes, 8), (Codec::Byte, 3)] {
            for log2 in 0..=5u8 {
                for at in (0..1u8 << log2).filter(|at| at + len <= 1 << log2 && at % 8 + len <= 8) {
                    let row = 2 * 256u64 << log2;
                    for base in [0x100u32, (((1u64 << 15) - row) / UNIT) as u32] {
                        let s = Surface::new(base, 2, log2);
                        // 24 pixels wide in a surface of 32: the view ends inside a tile.
                        let mut v = if len == 3 { View::of(&s, at, Kind::Z24, 24) } else { View::colour(&s, Field { at, codec }, 24) };
                        v.width = 24;
                        for x0 in [-5, 0, 3, 15, 16, 20, 23, 24, 30] {
                            for n in [0usize, 1, 2, 13, 16, 17, 33] {
                                for y in [-1, 0, 15, 23, 24] {
                                    pa.write_words_untracked(0, &noise);
                                    pb.write_words_untracked(0, &noise);
                                    pa.clear_dirty();
                                    pb.clear_dirty();
                                    let (ra, rb) = (Rows::new(pa, v), Rows::new(pb, v));
                                    let mut got = vec![7u64; n];
                                    ra.load_raw_row(y, x0, &mut got);
                                    let want: Vec<u64> = (0..n).map(|i| rb.load_raw(x0 + i as i32, y)).collect();
                                    assert_eq!(got, want, "load len {len} stride {} at {at} x0 {x0} n {n} y {y}", 1 << log2);
                                    let src: Vec<u64> = (0..n as u64).map(|i| (i + 1).wrapping_mul(0x0123_4567_89ab_cdef)).collect();
                                    ra.store_raw_row(y, x0, &src);
                                    for (i, &w) in src.iter().enumerate() {
                                        rb.store_raw(x0 + i as i32, y, w);
                                    }
                                    assert!(pa.words(0, noise.len()) == pb.words(0, noise.len()), "store len {len} stride {} at {at} x0 {x0} n {n} y {y}", 1 << log2);
                                    assert_eq!(pa.take_dirty_runs(), pb.take_dirty_runs(), "dirty len {len} stride {} at {at} x0 {x0} n {n} y {y}", 1 << log2);
                                    cases += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(cases > 10_000, "{cases}");
    }
}
