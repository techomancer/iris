//! The pixel pipeline: points, lines, rectangles and triangles, from the
//! registers to memory, and the per-fragment operations they share. Today's
//! interpreter; `clanker/plans/crime-tiled-raster.md` moves it onto 8x8
//! blocks, worker threads and a fragment JIT.

use super::*;

/// How a pixel narrower than its 32-bit word sits in it (`CrimeRe::narrow`).
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Narrow {
    Word,
    /// A1R5G5B5 at this byte offset in the word.
    Half(usize),
    /// RG3B2 at this byte offset in the word.
    Byte332(usize),
}

/// A buffer the RE draws through: which TLB, and bytes per pixel word.
#[derive(Clone, Copy)]
pub(super) struct Buf {
    pub(super) tlb: u32,
    pub(super) bd: u32,
}

/// Pixel offsets along a row of a buffer, located once per tile: a tile row
/// is contiguous, so the rest of it is the first pixel's offset plus a
/// stride. Locating every pixel was a sixth of the engine's time under GL.
pub(super) struct RowCursor {
    pub(super) buf: Buf,
    pub(super) y: u32,
    pub(super) x_lo: u32,
    pub(super) x_hi: u32,
    pub(super) base: Option<usize>,
}

impl RowCursor {
    pub(super) fn new(buf: Buf) -> Self {
        RowCursor { buf, y: u32::MAX, x_lo: 1, x_hi: 0, base: None }
    }

    #[inline]
    pub(super) fn at<R: RegFile + ?Sized>(&mut self, r: &R, mem: &RamWindow, x: u32, y: u32) -> Option<usize> {
        if y != self.y || x < self.x_lo || x > self.x_hi {
            let tw = 512 / self.buf.bd;
            self.y = y;
            self.x_lo = x - x % tw;
            self.x_hi = self.x_lo + tw - 1;
            self.base = CrimeRe::locate(r, mem, self.buf, self.x_lo, y);
        }
        self.base.map(|b| b + ((x - self.x_lo) * self.buf.bd) as usize)
    }
}

/// The screen masks of [`CrimeRe::clip_ok`], decoded once per primitive:
/// testing every pixel against the registers was a sixth of the engine's
/// time under GL. Also the clip-ID test (ClipMode bit 11).
/// Antialiased-line coverage (0..255) by eighth of |slope| (Antialias.line's
/// top three bits) and distance index k: the fragment's signed distance e
/// from the ideal line along the minor axis, q = ceil(16 e), k = |q| (at most
/// 15), none unless -16 < q <= 16. The spec calls this a
/// 128x8 ROM and gives no contents; these are the real O2's, read back with
/// test/gltest/aatest.c.
pub(super) const AA_COVERAGE: [[u32; 16]; 8] = [
    [198, 197, 193, 187, 179, 168, 156, 142, 127, 112, 97, 83, 70, 58, 47, 37],
    [198, 197, 193, 187, 179, 169, 157, 143, 128, 113, 99, 85, 71, 59, 48, 38],
    [198, 197, 194, 188, 180, 170, 158, 145, 131, 116, 102, 88, 74, 62, 51, 41],
    [198, 197, 194, 188, 181, 172, 160, 148, 134, 120, 106, 92, 79, 67, 55, 45],
    [198, 197, 194, 189, 182, 174, 163, 151, 139, 125, 111, 98, 85, 73, 62, 51],
    [198, 197, 195, 190, 184, 176, 167, 156, 144, 131, 118, 105, 93, 81, 70, 59],
    [198, 198, 195, 191, 186, 179, 170, 161, 150, 139, 127, 114, 102, 91, 80, 69],
    [198, 198, 196, 192, 188, 182, 174, 166, 157, 147, 136, 125, 114, 102, 92, 82],
];

/// Line stipple (Stipple.mode, spec table 7-12): the pattern bit at the
/// index, bit 31 first, for maxRepeat + 1 pixels each, the index wrapping
/// after maxIndex. The driver puts glLineStipple's factor - 1 in maxRepeat
/// and the 16-bit pattern, bit-reversed, in both halves of the pattern.
/// A GL line leaves the index and count where it stopped (`pixel_pipe`
/// writes them back), so a strip's segments carry on. An X line does not:
/// the X server loads the mode once and draws a glyph's rows as lines, each
/// from the same index.
#[derive(Clone, Copy)]
pub(super) struct LineStipple {
    pub(super) pattern: u32,
    pub(super) index: u32,
    pub(super) max_index: u32,
    pub(super) rep: u32,
    pub(super) max_rep: u32,
}

impl LineStipple {
    pub(super) fn new(mode: u32, pattern: u32) -> Self {
        LineStipple { pattern, index: (mode >> 24) & 0x1f, max_index: (mode >> 16) & 0x1f, rep: (mode >> 8) & 0xff, max_rep: mode & 0xff }
    }

    /// This pixel's bit, then a step.
    pub(super) fn next(&mut self) -> bool {
        let on = (self.pattern >> (31 - self.index)) & 1 != 0;
        if self.rep >= self.max_rep {
            self.rep = 0;
            self.index = if self.index >= self.max_index { 0 } else { self.index + 1 };
        } else {
            self.rep += 1;
        }
        on
    }

    pub(super) fn mode(&self) -> u32 {
        self.index << 24 | self.max_index << 16 | self.rep << 8 | self.max_rep
    }
}

pub(super) struct Clip {
    pub(super) inside: [[i32; 4]; 5],
    pub(super) n_inside: usize,
    pub(super) outside: [[i32; 4]; 5],
    pub(super) n_outside: usize,
    /// The scissor (DrawMode bit 20) in screen pixels, max edges exclusive.
    pub(super) scissor: Option<[i32; 4]>,
    pub(super) cid: Option<CidMap>,
}

/// The clip-ID plane as the test reads it: one bit per screen pixel, the
/// leftmost of each eight in bit 7, in 512-byte rows of the tiles of
/// TLB.cid. Two maps share the rows: map 0 in byte columns 0-255, map 1
/// (ClipMode bit 10) in 256-511. A pixel passes where its bit is set.
/// Read off the X server's `crmDrawCID` (IRIX 6.5.22 crm.so), which sets a
/// window's visible area with MTE clears into buffer 6, x / 8 the byte
/// column, partial end columns from tables of 0x01010101.. (pixels at the
/// right of a byte) and 0x80808080.. (at the left), and map 1 at +256.
pub(super) struct CidMap {
    pub(super) tiles: [Option<usize>; 16],
    pub(super) col0: u32,
}

impl CidMap {
    pub(super) fn new<R: RegFile + ?Sized>(r: &R, mem: &RamWindow) -> Self {
        let mut tiles = [None; 16];
        for (n, t) in tiles.iter_mut().enumerate() {
            *t = CrimeRe::locate(r, mem, Buf { tlb: TLB_CID, bd: 1 }, 0, 128 * n as u32);
        }
        CidMap { tiles, col0: if r[(CLIP_MODE / 4) as usize] & (1 << 10) != 0 { 256 } else { 0 } }
    }

    /// Whether (x, y) is in the map. Through an invalid entry the engine
    /// reads nothing; the pixel is drawn, as before the plane was modelled.
    #[inline]
    pub(super) fn ok(&self, mem: &RamWindow, x: i32, y: i32) -> bool {
        let (x, y) = (x as u32, y as u32);
        let col = self.col0 + x / 8;
        let Some(Some(base)) = self.tiles.get((y >> 7) as usize) else { return true };
        if col >= 512 {
            return true;
        }
        (mem[base + ((y & 127) * 512 + col) as usize] >> (7 - (x & 7))) & 1 != 0
    }
}

impl Clip {
    pub(super) fn new<R: RegFile + ?Sized>(r: &R, mem: &RamWindow) -> Self {
        let mut c = Self::masks(r);
        if r[(CLIP_MODE / 4) as usize] & (1 << 11) != 0 {
            c.cid = Some(CidMap::new(r, mem));
        }
        c
    }

    /// The screen masks alone.
    pub(super) fn masks<R: RegFile + ?Sized>(r: &R) -> Self {
        let mode = r[(CLIP_MODE / 4) as usize];
        let mut c = Clip { inside: [[0; 4]; 5], n_inside: 0, outside: [[0; 4]; 5], n_outside: 0, scissor: None, cid: None };
        // The scissor rectangle (0x2048) is in the window's own space, the
        // one GL vertices use (4096 + x, y counted down from the window's
        // top): glScissor(20, 30, 60, 50) in a 128-line window arrives as
        // 0x1014103010501062. The destination window offset puts it on the
        // screen, as it does the vertices.
        if r[(DRAWMODE / 4) as usize] & draw::SCISSOR != 0 {
            let (x0, y0) = CrimeRe::xy(r[(SCISSOR / 4) as usize]);
            let (x1, y1) = CrimeRe::xy(r[(SCISSOR / 4 + 1) as usize]);
            let (ox, oy) = CrimeRe::offset_xy(r[(WINOFFSET_DST / 4) as usize]);
            c.scissor = Some([x0 + ox, y0 + oy, x1 + ox, y1 + oy]);
        }
        for i in 0..5 {
            if mode & (1 << (5 + i)) == 0 {
                continue;
            }
            let (x0, y0) = CrimeRe::xy(r[((CLIP_RECT0 + 8 * i) / 4) as usize]);
            let (x1, y1) = CrimeRe::xy(r[((CLIP_RECT0 + 8 * i) / 4 + 1) as usize]);
            if mode & (1 << i) != 0 {
                c.inside[c.n_inside] = [x0, y0, x1, y1];
                c.n_inside += 1;
            } else {
                c.outside[c.n_outside] = [x0, y0, x1, y1];
                c.n_outside += 1;
            }
        }
        c
    }

    #[inline]
    pub(super) fn masks_ok(&self, x: i32, y: i32) -> bool {
        let hit = |b: &[i32; 4]| x >= b[0] && x < b[2] && y >= b[1] && y < b[3];
        (self.n_inside == 0 || self.inside[..self.n_inside].iter().any(hit))
            && !self.outside[..self.n_outside].iter().any(hit)
            && self.scissor.as_ref().is_none_or(hit)
    }

    #[inline]
    pub(super) fn ok(&self, mem: &RamWindow, x: i32, y: i32) -> bool {
        self.masks_ok(x, y) && self.cid.as_ref().is_none_or(|c| x < 0 || y < 0 || c.ok(mem, x, y))
    }
}

impl CrimeRe {
    pub(super) fn buf<R: RegFile + ?Sized>(&self, r: &R, mode: u32, what: &str) -> Option<Buf> {
        let b = (mode >> 10) & 7;
        let bd = 1 << ((mode >> 8) & 3).min(2);
        if b > 2 {
            self.note(format_args!("{what} buffer {b} (linear/other)"));
            return None;
        }
        let _ = r;
        Some(Buf { tlb: TLB_A + 0x200 * b, bd })
    }

    /// Byte offset in `mem` of pixel (x, y) of `buf`, through its tile TLB.
    pub(super) fn locate<R: RegFile + ?Sized>(r: &R, mem: &RamWindow, buf: Buf, x: u32, y: u32) -> Option<usize> {
        let tw = 512 / buf.bd;
        // TLB.cid is one tile wide: entry n is the n-th band of 128 rows.
        let cols = if buf.tlb == TLB_CID { 1 } else { 16 };
        if x / tw >= cols || y / 128 >= 16 {
            return None;
        }
        let entry = (y / 128) * cols + x / tw;
        let base = r.tile_base(mem, entry_index(buf.tlb, entry))?;
        Some(base + ((y % 128) * 512 + (x % tw) * buf.bd) as usize)
    }

    pub(super) fn get_px(mem: &RamWindow, o: usize, bd: u32) -> u32 {
        mem.get_be(o, bd)
    }

    /// A register colour as a pixel of `bd` bytes: its low bytes, wherever
    /// the pixel sits in its word. IRIX's X server writes an 8-bit index as
    /// is (FG 0x00000002); the BSDs repeat it in every byte, which reads
    /// the same either way.
    pub(super) fn lane(v: u32, _o: usize, bd: u32) -> u32 {
        if bd >= 4 { v } else { v & ((1 << (8 * bd)) - 1) }
    }

    pub(super) fn logic(op: u32, s: u32, d: u32) -> u32 {
        match op & 0xf {
            0 => 0,
            1 => s & d,
            2 => s & !d,
            3 => s,
            4 => !s & d,
            5 => d,
            6 => s ^ d,
            7 => s | d,
            8 => !(s | d),
            9 => !(s ^ d),
            10 => !d,
            11 => s | !d,
            12 => !s,
            13 => !s | d,
            14 => !(s & d),
            _ => u32::MAX,
        }
    }

    /// Write `src` to the pixel at `o`, through the logic op, plane mask and
    /// byte-lane enables.
    pub(super) fn put<R: RegFile + ?Sized>(r: &R, mem: &mut RamWindow, o: usize, bd: u32, src: u32) {
        let dm = r[(DRAWMODE / 4) as usize];
        let reads = dm & (draw::LOGIC_OP | draw::PLANE_MASK) != 0;
        let old = if reads { Self::get_px(mem, o, bd) } else { 0 };
        let mut v = if dm & draw::LOGIC_OP != 0 { Self::logic(r[(LOGIC_OP / 4) as usize], src, old) } else { src };
        if dm & draw::PLANE_MASK != 0 {
            let m = Self::lane(r[(COLOR_MASK / 4) as usize], o, bd);
            v = (v & m) | (old & !m);
        }
        let lanes = (dm >> 3) & 0xf;
        if lanes == 0xf {
            mem.put_be(o, bd, v);
        } else {
            // The enabled byte lanes (lane bit 3 - (address & 3) for each
            // byte) as a mask over the pixel: one read-modify-write.
            let mut m = 0u32;
            for k in 0..bd as usize {
                if lanes & (1 << (3 - ((o + k) & 3))) != 0 {
                    m |= 0xff << (8 * (bd as usize - 1 - k));
                }
            }
            if m != 0 {
                let cur = if reads { old } else { Self::get_px(mem, o, bd) };
                mem.put_be(o, bd, (cur & !m) | (v & m));
            }
        }
    }

    /// `put` for a pixel of BufMode `mode`: a narrow one (`narrow`) into
    /// its half or byte of the word only.
    pub(super) fn put_px<R: RegFile + ?Sized>(r: &R, mem: &mut RamWindow, o: usize, mode: u32, bd: u32, v: u32) {
        match Self::narrow(mode, bd) {
            Narrow::Half(off) => Self::put(r, mem, o + off, 2, v),
            Narrow::Byte332(off) => Self::put(r, mem, o + off, 1, v),
            Narrow::Word => Self::put(r, mem, o, bd, v),
        }
    }

    pub(super) fn xy(v: u32) -> (i32, i32) {
        ((v >> 16) as i32, (v & 0xffff) as i32)
    }

    /// Whether the screen masks let pixel (x, y) be drawn. CLIP_MODE bit
    /// 5 + i enables ScrMask[i] (CLIP_RECT0 + 8i, 64 bits: x0, y0 high, x1,
    /// y1 low, the max edges exclusive) and bit i says whether a pixel must
    /// be inside it (1) or outside it (0). A pixel must lie in one of the
    /// enabled inside masks, if there are any, and in none of the outside
    /// ones. The spec's table numbers the masks the other way round; IRIX
    /// pairs bit 5 with ScrMask\[0\] (mode 0x21 clips to the Icon Catalog's
    /// rectangle in mask 0, the other four zero). 4Dwm fills a minimized
    /// window's frame with masks 0-3 (mode 0x1ef), which keeps the fill off
    /// the icon picture, and redraws a whole frame with all five (0x3ff):
    /// mask 4 is the title bar, so reading only four left titles blank.
    pub(super) fn clip_ok<R: RegFile + ?Sized>(r: &R, x: i32, y: i32) -> bool {
        Clip::masks(r).masks_ok(x, y)
    }

    /// A window offset: two signed 16-bit halves. IRIX's GL windows sit at
    /// offsets like (-3443, -3477) -- the window origin less a 4096 guard --
    /// which read unsigned put every triangle 62,000 pixels off screen.
    pub(super) fn offset_xy(v: u32) -> (i32, i32) {
        ((v >> 16) as u16 as i16 as i32, v as u16 as i16 as i32)
    }

    /// Run the pixel pipe's current primitive.
    /// A 32-bit pixel moved between buffers whose pixel types (BufMode
    /// 7:4) differ: through RGBA. RGB keeps its colour in the low three
    /// bytes (0x00RRGGBB) and ABGR is RGBA reversed. IRIX's X server keeps
    /// pixmaps as RGB in linear B and the screen as RGBA; copying the word
    /// unchanged gave 0x00c0c0c0's grey back as 0x00c0c0 -- cyan.
    /// A pixel narrower than its word (`narrow`) goes through RGBA too: a
    /// read-back of a 5,5,5 window took the whole word, the other half's
    /// bytes and all.
    pub(super) fn convert(v: u32, from_mode: u32, to_mode: u32, bd: u32) -> u32 {
        let (from, to) = ((from_mode >> 4) & 0xf, (to_mode >> 4) & 0xf);
        let (nf, nt) = (Self::narrow_of(from_mode), Self::narrow_of(to_mode));
        if (from == to && nf == nt) || (bd != 4 && nf == Narrow::Word && nt == Narrow::Word) {
            return v;
        }
        let word = |c: [u32; 4]| c[0] << 24 | c[1] << 16 | c[2] << 8 | c[3];
        let rgba = match (nf, from) {
            (Narrow::Half(o), _) => word(Self::unpack1555(if o == 0 && (from_mode >> 8) & 3 == 2 { v >> 16 } else { v & 0xffff })),
            (Narrow::Byte332(_), _) => word(Self::unpack332(v & 0xff)),
            (_, 1) => (v << 8) | 0xff,
            (_, 3) => v.swap_bytes(),
            _ => v,
        };
        let c = [rgba >> 24, (rgba >> 16) & 0xff, (rgba >> 8) & 0xff, rgba & 0xff];
        match (nt, to) {
            (Narrow::Half(_), _) => (c[3] >= 0x80) as u32 * 0x8000 | (c[0] >> 3) << 10 | (c[1] >> 3) << 5 | c[2] >> 3,
            (Narrow::Byte332(_), _) => Self::pack332(c, None, [0; 3]),
            (_, 1) => rgba >> 8,
            (_, 3) => rgba.swap_bytes(),
            _ => rgba,
        }
    }

    pub(super) fn pixel_pipe(&self) {
        crate::pf_scope!(crate::perfetto::events::RE_PRIM, self.drawn.load(std::sync::atomic::Ordering::Relaxed));
        self.drawn.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let r = self.regs.lock().unwrap();
        let g = |off: u32| r[(off / 4) as usize];
        let (dm, prim) = (g(DRAWMODE), g(PRIMITIVE));
        // A transfer to or from a linear buffer reads the linear TLB and the
        // transfer registers: it runs on the registers themselves.
        if dm & draw::PIXEL_XFER != 0 && (prim >> 24) & 3 == 3 {
            let (sb, db) = ((g(BUFMODE_SRC) >> 10) & 7, (g(BUFMODE_DST) >> 10) & 7);
            if matches!(sb, 4 | 5) || matches!(db, 4 | 5) {
                self.fence();
                self.xfer_linear(&r);
                return;
            }
        }
        // Everything else is set up from the registers as they are now and
        // the engine's tile tables (decoded again, with the pipe drained, if
        // a TLB or the memory decode changed); workers draw with the
        // primitive's render-state version (`state.rs`).
        let mut ram = Draw::new(self.win.raster());
        let mem: &mut RamWindow = &mut ram;
        let pool = self.pool.get();
        let (tiles, rebuilt) = self.tiles.current(&r, mem, |mem| {
            if let Some(pool) = pool {
                pool.drain(mem);
            }
        });
        // SAFETY: the registers stay locked while `p` is used (setup), and
        // the tables change only with nothing queued.
        let p = unsafe { PipeRegs::view(r[PAGE..].as_ptr(), tiles) };
        // A copy reads what earlier primitives drew.
        if dm & draw::PIXEL_XFER != 0 {
            if let Some(pool) = pool {
                pool.drain(mem);
            }
        }
        // Where this primitive's kernel context goes: the pool slot it will
        // take (once that slot's last primitive has retired), or the
        // engine's own with one thread.
        if super::jit::mode() != super::jit::MODE_OFF {
            let at = match pool {
                Some(pool) => pool.reserve_ctx(mem),
                None => self.solo_ctx.0.get(),
            };
            self.next_ctx.store(at, std::sync::atomic::Ordering::Relaxed);
        }
        // The render-state version: the current one, or a new one if a
        // render-state word changed (or the tables did).
        let changed = self.state_dirty.swap(false, std::sync::atomic::Ordering::Relaxed) || rebuilt;
        let seq = pool.map_or(0, |pool| pool.staged());
        let states = self.states.raster();
        let (v, new) = states.version(&r, changed, seq, |last| {
            if let Some(pool) = pool {
                pool.wait_retired(mem, last);
            }
        });
        if new {
            self.state_versions.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        if super::jit::mode() != super::jit::MODE_OFF {
            self.next_sctx.store(states.sctx(v), std::sync::atomic::Ordering::Relaxed);
        }
        // SAFETY: the version's page is not written again until this
        // primitive has retired, nor are the tables.
        let jr = unsafe { PipeRegs::view(states.page(v), tiles) };
        let stipple = std::cell::Cell::new(None);
        if let Some((mut kernel, walk, clip)) = self.prepare(&p, mem, &stipple) {
            if super::jit::mode() != super::jit::MODE_OFF {
                self.attach_jit(&p, &mut kernel, &walk);
            }
            drop(r);
            let acc = match (pool, &kernel) {
                (Some(pool), _) => pool.submit(mem, Job { regs: jr, kernel }, walk, &clip),
                // One thread: each block drawn as the walk makes it.
                (None, Kernel::Tri(f)) => walk.run(mem, &clip, |mem, b, _| f.block(&jr, mem, b)),
                (None, Kernel::Line(f)) => walk.run(mem, &clip, |mem, b, c| f.block(&jr, mem, b, c)),
                (None, Kernel::Paint(f)) => walk.run(mem, &clip, |mem, b, _| f.block(&jr, mem, b)),
            };
            if let Some(acc) = acc {
                *self.acc.raster() = acc;
            }
        } else {
            drop(r);
        }
        // A stippled line leaves the pattern where it stopped, so the next
        // segment of a strip carries on from there.
        if let Some(mode) = stipple.get() {
            self.regs.lock().unwrap()[(STIPPLE_MODE / 4) as usize] = mode;
        }
    }

    /// A copy of `h` rows of `w` pixels: `read(mem, j, i)` gives row j's
    /// pixel i and `write(mem, j, i, v)` puts it. Everything is read
    /// before anything is written, through the engine's scratch, which
    /// holds any screen; a larger copy goes in bands of rows, the last
    /// band first when `rev` (the order that leaves a row of an
    /// overlapping copy unwritten until it has been read).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn banded_copy(
        &self,
        mem: &mut RamWindow,
        w: usize,
        h: usize,
        rev: bool,
        mut read: impl FnMut(&RamWindow, usize, usize) -> u32,
        mut write: impl FnMut(&mut RamWindow, usize, usize, u32),
    ) {
        let s = self.scratch.raster();
        let band = (s.len() / w.max(1)).max(1);
        let mut done = 0;
        while done < h {
            let n = band.min(h - done);
            let first = if rev { h - done - n } else { done };
            for j in 0..n {
                for i in 0..w {
                    s[j * w + i] = read(mem, first + j, i);
                }
            }
            for j in 0..n {
                for i in 0..w {
                    write(mem, first + j, i, s[j * w + i]);
                }
            }
            done += n;
        }
    }

    /// A line's or register-colour primitive's kernel (triangles get theirs
    /// in `tri_frag`). One of a few pixels draws faster than its kernel is
    /// set up, and stays with the interpreter.
    fn attach_jit(&self, r: &PipeRegs, kernel: &mut Kernel, walk: &Walk) {
        let small = match walk {
            Walk::Acc(acc) => acc.blocks.iter().map(|(b, _)| b.mask.count_ones() as u64).sum::<u64>() <= super::jit::SMALL,
            Walk::Rect { rect: (xa, ya, xb, yb), .. } => (*xb - *xa + 1) as u64 * (*yb - *ya + 1) as u64 <= super::jit::SMALL,
            Walk::Tri(_) => false,
        };
        match kernel {
            Kernel::Line(_) | Kernel::Paint(_) if small => {
                super::jit::SMALL_PRIMS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            Kernel::Line(f) => f.jit = super::jit::compile_for(self, r, self.next_sctx(), self.next_ctx(), |c| f.jit_parts(r, c)),
            Kernel::Paint(f) => f.jit = super::jit::compile_for(self, r, self.next_sctx(), self.next_ctx(), |c| f.jit_parts(r, c)),
            Kernel::Tri(_) => {}
        }
    }

    /// Where the current primitive's kernel context is built (`pixel_pipe`).
    pub(super) fn next_ctx(&self) -> *mut super::jit::Ctx {
        self.next_ctx.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The current render-state version's kernel context (`pixel_pipe`).
    pub(super) fn next_sctx(&self) -> *mut super::jit::SCtx {
        self.next_sctx.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// The engine's block accumulator, lent to a line or point and given
    /// back once its blocks are queued.
    fn take_acc(&self) -> BlockAcc {
        let mut a = std::mem::take(self.acc.raster());
        // Given back, it is empty; only a walk that never ran leaves one
        // to make again.
        if a.blocks.capacity() < block::ACC_BLOCKS {
            a = BlockAcc::reserve();
        }
        a.blocks.clear();
        a
    }

    /// Set the current primitive up: its kernel, how its blocks are made
    /// and its clipping. A copy runs here (with every earlier primitive
    /// drawn) and gives None.
    pub(super) fn prepare(&self, r: &PipeRegs, mem: &mut RamWindow, stipple_out: &std::cell::Cell<Option<u32>>) -> Option<(Kernel, Walk, Clip)> {
        let g = |off: u32| r[(off / 4) as usize];
        let dm = g(DRAWMODE);
        let prim = g(PRIMITIVE);
        let dst = self.buf(r, g(BUFMODE_DST), "dst")?;
        let (ox, oy) = Self::offset_xy(g(WINOFFSET_DST));
        // In GL mode points and rectangles take their corners from the GL
        // vertex registers too (perfly's panel text: one stippled GL
        // rectangle per glyph row).
        let ((x0, y0), (x1, y1)) = if dm & draw::GL != 0 {
            let v = |off: u32| ((gl_fixed(g(off)) >> 6) as i32, (gl_fixed(g(off + 4)) >> 6) as i32);
            (v(TRI_V0), v(TRI_V0 + 8))
        } else {
            (Self::xy(g(VERTEX_0)), Self::xy(g(VERTEX_1)))
        };
        let (x0, y0, x1, y1) = (x0 + ox, y0 + oy, x1 + ox, y1 + oy);
        let smode = g(STIPPLE_MODE);
        let pattern = g(STIPPLE_PATTERN);
        let clip = Clip::new(r, mem);
        let paint = PaintFrag::new(r, dst);

        match (prim >> 24) & 3 {
            // A shaded GL point: a line from the vertex to itself, so it
            // takes the shade colour, blending and a double-pix half as GL
            // lines do. bz's world is shaded GL points; painted with FG
            // they all came out black. (A flat one, or one into an 8-bit
            // colour-index buffer such as flight's, keeps FG as it stands.)
            // A depth-tested one goes the same way: glCopyPixels of depth
            // redraws the copied values as points that write Z. So does a
            // blended one: antialiased points arrive as one point per pixel
            // with the coverage in FG's alpha.
            0 if dm & draw::GL != 0 && dm & (draw::SHADE | draw::DEPTH_TEST | draw::BLEND) != 0 && (dst.bd == 4 || Self::narrow(g(BUFMODE_DST), dst.bd) != Narrow::Word) => {
                let (f, acc) = Self::gl_line(r, dst, ox, oy, false, true, stipple_out, self.take_acc());
                Some((Kernel::Line(f), Walk::Acc(acc), clip))
            }
            // Point.
            0 => {
                let mut acc = self.take_acc();
                acc.add(x0, y0, 0, true);
                Some((Kernel::Paint(paint), Walk::Acc(acc), clip))
            }
            // Line, Bresenham, the end pixel unless told to skip it.
            1 if dm & draw::GL != 0 => {
                let skip_last = prim & (1 << 18) != 0;
                let (f, acc) = Self::gl_line(r, dst, ox, oy, skip_last, false, stipple_out, self.take_acc());
                Some((Kernel::Line(f), Walk::Acc(acc), clip))
            }
            1 => Some((Kernel::Paint(paint), Walk::Acc(Self::x_line(dm, prim, (x0, y0), (x1, y1), smode, pattern, self.take_acc())), clip)),
            // Rectangle: both corners inclusive.
            3 => {
                let (xa, xb) = (x0.min(x1).max(0) as u32, x0.max(x1).max(0) as u32);
                let (ya, yb) = (y0.min(y1).max(0) as u32, y0.max(y1).max(0) as u32);
                if (xb - xa) > 4096 || (yb - ya) > 4096 {
                    self.note(format_args!("rect {xa},{ya}..{xb},{yb}"));
                    return None;
                }
                if dm & draw::PIXEL_XFER != 0 {
                    // A copy, read whole before any write, so overlaps come
                    // out as the drivers' traversal order intends.
                    let src = self.buf(r, g(BUFMODE_SRC), "src")?;
                    let (sx0, sy0) = Self::xy(g(XFER_SRC));
                    let blend = Self::xfer_blends(r, dst.bd);
                    if dm & draw::GL != 0 {
                        // glCopyPixels: as a read-back's source end
                        // (`xfer_to_linear`), XFER_SRC is a pixel in window
                        // coordinates the source offset places modulo 4096,
                        // stepping XFER_STEP_X / XFER_STEP_ROW per column
                        // and row in the edge type's directions; the
                        // destination walks from the first vertex the same
                        // way. Taken as screen coordinates, glprim's copy of
                        // its left half read the screen's top-left corner.
                        let edge = (prim >> 16) & 3;
                        let (ddx, ddy) = (if edge & 1 != 0 { -1 } else { 1 }, if edge & 2 != 0 { 1 } else { -1 });
                        let (stx, sty) = (g(XFER_STEP_X) as i32 * ddx, g(XFER_STEP_ROW) as i32 * ddy);
                        let (sox, soy) = Self::offset_xy(g(WINOFFSET_SRC));
                        let (w, h) = ((x1 - x0).abs() + 1, (y1 - y0).abs() + 1);
                        // Rows in bands, those the source reaches before
                        // the destination does first.
                        let src_first = (sy0 + soy) & 0xfff;
                        let rev = (src_first - y0) * ddy < 0;
                        self.banded_copy(
                            mem,
                            w as usize,
                            h as usize,
                            rev,
                            |mem, j, i| {
                                let (i, j) = (i as i32, j as i32);
                                let sx = ((sx0 + i * stx + sox) & 0xfff) as u32;
                                let sy = ((sy0 + j * sty + soy) & 0xfff) as u32;
                                let v = Self::locate(r, mem, src, sx, sy).map(|o| Self::get_px(mem, o, src.bd)).unwrap_or(0);
                                if blend { v } else { Self::convert(v, g(BUFMODE_SRC), g(BUFMODE_DST), src.bd.min(dst.bd)) }
                            },
                            |mem, j, i, v| {
                                let (x, y) = (x0 + i as i32 * ddx, y0 + j as i32 * ddy);
                                if x < 0 || y < 0 || !clip.ok(mem, x, y) {
                                    return;
                                }
                                if let Some(o) = Self::locate(r, mem, dst, x as u32, y as u32) {
                                    let v = if blend { Self::blend_xfer(r, v, Self::get_px(mem, o, 4)) } else { v };
                                    Self::put_px(r, mem, o, g(BUFMODE_DST), dst.bd, v);
                                }
                            },
                        );
                        return None;
                    }
                    let (dxs, dys) = (sx0 - x0, sy0 - y0);
                    if Self::word_copy(r, src, dst) {
                        // Whole words, a tile's row at a time (`runs.rs`):
                        // the X server's scrolls and window moves.
                        let merge = super::runs::Merge::new(r);
                        let (w, h) = ((xb - xa + 1) as usize, (yb - ya + 1) as usize);
                        let s = self.scratch.raster();
                        let band = (s.len() / w).max(1);
                        let mut done = 0;
                        while done < h {
                            let n = band.min(h - done);
                            let first = if dys < 0 { h - done - n } else { done };
                            for j in 0..n {
                                Self::read_tiled_row(r, mem, src, xa as i32 + dxs, (ya as usize + first + j) as i32 + dys, &mut s[j * w..][..w]);
                            }
                            for j in 0..n {
                                Self::merge_tiled_row(r, mem, dst, &clip, &merge, xa as i32, (ya as usize + first + j) as i32, &s[j * w..][..w]);
                            }
                            done += n;
                        }
                        return None;
                    }
                    // Rows in bands: top first when the source is below.
                    self.banded_copy(
                        mem,
                        (xb - xa + 1) as usize,
                        (yb - ya + 1) as usize,
                        dys < 0,
                        |mem, j, i| {
                            let (px, py) = (xa as i32 + i as i32 + dxs, ya as i32 + j as i32 + dys);
                            let v = if px >= 0 && py >= 0 {
                                Self::locate(r, mem, src, px as u32, py as u32).map(|o| Self::get_px(mem, o, src.bd)).unwrap_or(0)
                            } else {
                                0
                            };
                            if blend { v } else { Self::convert(v, g(BUFMODE_SRC), g(BUFMODE_DST), src.bd.min(dst.bd)) }
                        },
                        |mem, j, i, v| {
                            let (x, y) = (xa + i as u32, ya + j as u32);
                            if !clip.ok(mem, x as i32, y as i32) {
                                return;
                            }
                            if let Some(o) = Self::locate(r, mem, dst, x, y) {
                                let v = if blend { Self::blend_xfer(r, v, Self::get_px(mem, o, 4)) } else { v };
                                Self::put_px(r, mem, o, g(BUFMODE_DST), dst.bd, v);
                            }
                        },
                    );
                    None
                } else {
                    let stipple = (dm & draw::POLY_STIPPLE != 0).then_some(((smode >> 24) & 0x1f, (smode >> 16) & 0x1f, pattern));
                    let opaque = dm & draw::OPAQUE_STIPPLE != 0;
                    Some((Kernel::Paint(paint), Walk::Rect { rect: (xa, ya, xb, yb), stipple, opaque }, clip))
                }
            }
            // Triangles: `CrimeRe::triangle` (re/tri.rs).
            2 => {
                let (f, edges) = self.triangle(r, dst, ox, oy)?;
                Some((Kernel::Tri(f), Walk::Tri(edges), clip))
            }
            _ => {
                self.note(format_args!("primitive type 3?"));
                None
            }
        }
    }

    /// The fog stage (spec 7.3.7.9): `f` is the stepper's value, 9.12 in
    /// register units (the driver loads factor x 255 x 4096). Its fraction
    /// is dropped and the integer part f8 clamped to 0..255; each of R, G, B
    /// becomes Fc + f8 (C - Fc) / 255, truncated, with Fc the fog colour's
    /// byte (`Fog.color`, R high). Alpha is kept. The real O2's fogged white
    /// ramp reads back f8 itself in every column, which a shift by 8 misses
    /// in half of them.
    pub(super) fn fog_rgb(colour: u32, f: i64, c: [u32; 4]) -> [u32; 4] {
        let f8 = (f >> 12).clamp(0, 255);
        let fc = [colour >> 24, (colour >> 16) & 0xff, (colour >> 8) & 0xff];
        let mix = |k: usize| (fc[k] as i64 + f8 * (c[k] as i64 - fc[k] as i64) / 255).clamp(0, 255) as u32;
        [mix(0), mix(1), mix(2), c[3]]
    }

    /// OpenGL blending of source `s` over destination `d` (RGBA, 0-255)
    /// by the Blend register: op in 11:8 (ADD, MIN, MAX, SUBTRACT,
    /// REVERSE_SUBTRACT), source factor in 7:4 and destination factor in
    /// 3:0, numbered as the spec lists them; `konst` is the constant colour,
    /// RGBA with R high. MIN and MAX ignore the factors, as in OpenGL.
    pub(super) fn blend(func: u32, konst: u32, s: [u32; 4], d: [u32; 4]) -> [u32; 4] {
        let k = [konst >> 24, (konst >> 16) & 0xff, (konst >> 8) & 0xff, konst & 0xff];
        // Factor `code` for channel `i` in 1/255; `other` is the colour the
        // COLOR factors name (the destination's for the source factor, the
        // source's for the destination factor).
        let factor = |code: u32, other: &[u32; 4], i: usize| -> i64 {
            (match code {
                0 => 0,
                1 => 255,
                2 => other[i],
                3 => 255 - other[i],
                4 => s[3],
                5 => 255 - s[3],
                6 => d[3],
                7 => 255 - d[3],
                8 => k[i],
                9 => 255 - k[i],
                10 => k[3],
                11 => 255 - k[3],
                12 if i < 3 => s[3].min(255 - d[3]),
                _ => 255,
            }) as i64
        };
        let (op, sf, df) = ((func >> 8) & 0xf, (func >> 4) & 0xf, func & 0xf);
        [0, 1, 2, 3].map(|i| {
            // Products in 1/255^2; a quotient by 255 never falls on a
            // half, so rounding to nearest is exact.
            let (a, b) = (s[i] as i64 * factor(sf, &d, i), d[i] as i64 * factor(df, &s, i));
            let v = match op {
                1 => return s[i].min(d[i]),
                2 => return s[i].max(d[i]),
                3 => a - b,
                4 => b - a,
                _ => a + b,
            };
            ((v.max(0) + 127) / 255).min(255) as u32
        })
    }

    /// Whether fragments of draw mode `dm` are dithered.
    pub(super) fn dithers(dm: u32) -> bool {
        dm & draw::DITHER != 0 && DITHER_ENABLED.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// A shaded (stepped) 8-bit channel reduced to 5 bits, dithered at
    /// (x, y): see `dither_to`.
    pub(super) fn dither5(c: u32, x: i32, y: i32) -> u32 {
        Self::dither_to(c * 16, 5, x, y)
    }

    /// A channel reduced to `bits` with the engine's 4 x 4 ordered dither,
    /// as measured on a real O2 (2026-12-03; the spec leaves dithering
    /// "TBD"): level = floor(v (2^n - 1) / 255 + m / 16), v the channel in
    /// sixteenths of an 8-bit step (`c16`) and m the matrix entry at screen
    /// (x & 3, y & 3). Flat 3,3,2 clears of every green from 0 to 37 rank
    /// all 16 thresholds, and 5,5,5 quads of greens c + 0.25 match the same
    /// matrix exactly. A flat colour from FG enters at c + 1/2 (the clear of
    /// (255, 128, 191) puts B's 2-bit level 3 on 4 pixels, not 3); a shaded
    /// one at its stepped value. IRIX's software spans use another matrix.
    pub(super) fn dither_to(c16: u32, bits: u32, x: i32, y: i32) -> u32 {
        const M: [[u32; 4]; 4] = [[1, 9, 5, 13], [11, 3, 15, 7], [4, 12, 0, 8], [14, 6, 10, 2]];
        let m = M[(y & 3) as usize][(x & 3) as usize];
        let max = (1 << bits) - 1;
        ((c16 * max + m * 255) / (255 * 16)).min(max)
    }

    /// An RG3B2 pixel (R 7:5, G 4:2, B 1:0, spec figure 7-6) from RGBA,
    /// dithered at (x, y) or truncated.
    /// A texture stepper's value as the divider takes it: without its low 12
    /// bits, which hold the half LSB the driver adds for rounding (0x800 in
    /// every start). glprim's lines at t = 1/8 of a 32-texel map hold
    /// tq 0x90000000800 over q 0x20000800: 3.9984 texels divided whole,
    /// exactly 4 as the real O2 samples it.
    pub(super) fn persp_q(v: i64) -> i64 {
        v >> 12
    }

    /// The level of detail in sixteenths, from the steps in s and t
    /// (`tex_coord` units) to the neighbouring pixels: rho is the largest in
    /// texels of the base level (spec 7.3.7.5). Its log2 is taken as the
    /// real O2 does (test/gltest/lodtest.c, 64 steps an octave, levels 1 to
    /// 4 apart): rho in 1/512 texel, truncated; the octave e from its top
    /// bit; the sixteenths within it (rho9 + 31) >> (5 + e), less 16. That
    /// is rho a step of 1/32 of a sixteenth up, cut, in every octave: 1.0109
    /// texels a pixel is already 1/16, 2.0218 still 0, 1.4142 is 7/16
    /// (log2 gives 8/16). At most 0 for rho up to 1: magnification.
    pub(super) fn tex_lod<const N: usize>(t: &Texture, steps: [(i64, i64); N]) -> i64 {
        let rho = steps.iter().map(|&(ds, dt)| (ds.unsigned_abs() * t.w as u64).max(dt.unsigned_abs() * t.h as u64)).max().unwrap_or(0);
        // rho came in 2^-30 texel.
        let rho9 = rho >> 21;
        if rho9 <= 512 {
            return 0;
        }
        let e = (63 - rho9.leading_zeros() as i64) - 9;
        16 * e + ((rho9 + 31) >> (5 + e)) as i64 - 16
    }

    /// The texture function (Texture.mode 1:0) on fragment colour `f` and
    /// texel `tx`, both RGBA in 8-bit units.
    pub(super) fn tex_env<R: RegFile + ?Sized>(r: &R, t: &Texture, tx: [u32; 4], f: [u32; 4]) -> [u32; 4] {
        // Texture function (Texture.mode 1:0), as OpenGL's for maps with
        // and without alpha. `tx` is in 8.8 (a filtered texel keeps its
        // fraction), `f` in 8 bits; each result is rounded to nearest.
        let rgba_map = t.has_alpha();
        let (tx, f) = (tx.map(|v| v as u64), f.map(|v| v as u64));
        // n / d to nearest, n >= 0.
        let trunc = TEX_ENV_TRUNC.load(std::sync::atomic::Ordering::Relaxed);
        let rd = |n: u64, d: u64| ((if trunc { n } else { n + d / 2 }) / d).min(255) as u32;
        let texel = |k: usize| rd(tx[k], 256);
        match r[(TEX_MODE / 4) as usize] & 3 {
            // REPLACE
            3 => {
                let c = |k: usize| if t.has_rgb() { texel(k) } else { f[k] as u32 };
                [c(0), c(1), c(2), if rgba_map { texel(3) } else { f[3] as u32 }]
            }
            // DECAL: the map over the fragment by the map's alpha.
            1 => {
                // ta in 1/(255 * 256).
                let ta = if rgba_map { tx[3] } else { 255 * 256 };
                let mix = |k: usize| rd(f[k] * 256 * (255 * 256 - ta) + tx[k] * ta, 255 * 256 * 256);
                [mix(0), mix(1), mix(2), f[3] as u32]
            }
            // BLEND: the fragment towards the environment colour
            // by the texel, per GL; alpha multiplies, except an
            // intensity map, which blends alpha too.
            2 => {
                let env = r[(TEX_ENV_COLOR / 4) as usize];
                let ec = [24u32, 16, 8, 0].map(|sh| ((env >> sh) & 0xff) as u64);
                let mix = |k: usize| rd(f[k] * (255 * 256 - tx[k]) + ec[k] * tx[k], 255 * 256);
                let a = match t.typ {
                    6 => mix(3),
                    _ if rgba_map => rd(f[3] * tx[3], 255 * 256),
                    _ => f[3] as u32,
                };
                if t.has_rgb() { [mix(0), mix(1), mix(2), a] } else { [f[0] as u32, f[1] as u32, f[2] as u32, a] }
            }
            // MODULATE.
            _ => {
                let m = |k: usize| rd(f[k] * tx[k], 255 * 256);
                [m(0), m(1), m(2), if rgba_map { m(3) } else { f[3] as u32 }]
            }
        }
    }

    /// `frac` is each channel's fraction in sixteenths, which dithering
    /// adds (`dither_to`; a flat FG colour carries half a step).
    pub(super) fn pack332([r, g, b, _]: [u32; 4], dither: Option<(i32, i32)>, frac: [u32; 3]) -> u32 {
        let q = |c: u32, f: u32, n: u32| match dither {
            Some((x, y)) => Self::dither_to(c * 16 + f, n, x, y),
            None => c >> (8 - n),
        };
        q(r, frac[0], 3) << 5 | q(g, frac[1], 3) << 2 | q(b, frac[2], 2)
    }

    /// RGBA (alpha 255) from an RG3B2 pixel, each channel's bits repeated.
    pub(super) fn unpack332(v: u32) -> [u32; 4] {
        let e3 = |c: u32| (c << 5) | (c << 2) | (c >> 1);
        [e3((v >> 5) & 7), e3((v >> 2) & 7), (v & 3) * 0x55, 255]
    }

    /// RGBA from an A1R5G5B5 pixel, each channel's bits repeated.
    pub(super) fn unpack1555(v: u32) -> [u32; 4] {
        let e = |c: u32| (c << 3) | (c >> 2);
        [e((v >> 10) & 0x1f), e((v >> 5) & 0x1f), e(v & 0x1f), if v & 0x8000 != 0 { 255 } else { 0 }]
    }

    /// Where a narrow pixel sits in a buffer of 32-bit words, by BufMode
    /// (pixel type 7:4, pixel depth 3:2): 16-bit RGB(A) is A1R5G5B5 in one
    /// half (bit 0 picks the high one), 8-bit RGB is RG3B2 in the low byte.
    /// IRIX's GL draws its 5,5,5 and 3,3,2 visuals this way (BufMode 0x224
    /// and 0x210; the window clears go to bytes 0x33333333 of each word).
    /// A pbuffer of those visuals has words of the pixel's own size
    /// (BufMode `0x124`: A1R5G5B5 in 16-bit words).
    pub(super) fn narrow(mode: u32, bd: u32) -> Narrow {
        match (bd, (mode >> 4) & 0xf, (mode >> 2) & 3) {
            (4, 1..=3, 1) => Narrow::Half(if mode & 1 == 0 { 2 } else { 0 }),
            (2, 1..=3, 1) => Narrow::Half(0),
            (4, 1, 0) => Narrow::Byte332(3),
            (1, 1, 0) => Narrow::Byte332(0),
            _ => Narrow::Word,
        }
    }

    /// `narrow` for BufMode's own word size (bits 9:8).
    pub(super) fn narrow_of(mode: u32) -> Narrow {
        Self::narrow(mode, 1 << ((mode >> 8) & 3).min(2))
    }

    /// The alpha test: whether alpha `a` passes function `func` against `aref`.
    pub(super) fn alpha_pass(func: u32, aref: u32, a: u32) -> bool {
        match func {
            0 => false,
            1 => a < aref,
            2 => a == aref,
            3 => a <= aref,
            4 => a > aref,
            5 => a != aref,
            6 => a >= aref,
            _ => true,
        }
    }
}
