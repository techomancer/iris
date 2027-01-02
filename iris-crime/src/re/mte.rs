//! The memory transfer engine (MTE): clears and copies of tiled buffers
//! (frame buffers, the clip-ID plane) and of linear pages.

use super::*;

impl CrimeRe {
    /// Run the memory transfer engine's current transfer (NetBSD's clears
    /// and scrolls).
    /// RAM offset of byte `addr` of linear buffer `which` (0 = A, 1 = B).
    ///
    /// A linear buffer is 32 pages of 4 KB: entry `(addr >> 12) & 31`, kept
    /// in pairs, the even page in a word's high half and the odd one in its
    /// low half. An entry is bit 31 valid and the page number below it, so
    /// the byte is at `page << 12 | addr & 0xfff`. IRIX maps a buffer onto
    /// the pages it is about to clear or copy, with the page number equal to
    /// the address it then hands the MTE.
    pub(super) fn linear(r: &[u32], mem: &RamWindow, which: u32, addr: u32) -> Option<usize> {
        let idx = (addr >> 12) & 31;
        let word = TLB_LINEAR_A + 0x80 * which + 8 * (idx / 2);
        let e = r[(word / 4 + (idx & 1)) as usize];
        if e & (1 << 31) == 0 {
            return None;
        }
        mem.dma_offset(((e & 0x000f_ffff) << 12) | (addr & 0xfff))
    }

    /// An MTE clear or copy whose buffers are linear: DST0..=DST1 (and SRC0
    /// on) are byte addresses, not x/y. The kernel zeroes and copies pages
    /// this way; doing nothing left them holding whatever was there before.
    pub(super) fn mte_linear(&self, r: &[u32], copy: bool, sbuf: u32, dbuf: u32) {
        let g = |off: u32| r[(off / 4) as usize];
        let (d0, d1) = (g(MTE_DST0), g(MTE_DST1));
        if d1 < d0 || d1 - d0 >= 32 * 4096 {
            self.note(format_args!("mte linear span {d0:#x}..{d1:#x}"));
            return;
        }
        let s0 = g(MTE_SRC0);
        let fg = g(MTE_FG);
        let mask = g(MTE_BYTEMASK);
        let mut ram = Draw::new(self.win.raster());
        let mem: &mut RamWindow = &mut ram;
        // A 4 KB page at a time: each is contiguous behind its TLB entry.
        let mut a = d0;
        // A copy's page of source bytes in the engine's scratch (0x100
        // where unmapped); a clear needs none.
        let mut scratch = copy.then(|| self.scratch.raster());
        while a <= d1 {
            let end = d1.min(a | 0xfff);
            let n = (end - a + 1) as usize;
            let Some(o) = Self::linear(r, mem, dbuf - 4, a) else {
                a = end + 1;
                continue;
            };
            let wanted = |k: usize| (mask >> (31 - ((a as usize + k) & 31))) & 1 != 0;
            if copy {
                // The source byte for each, None where its page is unmapped.
                let src = scratch.as_mut().expect("a copy has the scratch");
                let mut page = (u32::MAX, None);
                for (k, b) in src[..n].iter_mut().enumerate() {
                    let sa = s0.wrapping_add(a - d0 + k as u32);
                    if page.0 != sa >> 12 {
                        page = (sa >> 12, Self::linear(r, mem, sbuf - 4, sa & !0xfff));
                    }
                    *b = page.1.map_or(0x100, |so| mem[so + (sa & 0xfff) as usize] as u32);
                }
                mem.write_span(o, n, |k| if wanted(k) && src[k] < 0x100 { Some(src[k] as u8) } else { None });
            } else {
                mem.write_span(o, n, |k| wanted(k).then(|| (fg >> (24 - 8 * ((a as usize + k) & 3))) as u8));
            }
            a = end + 1;
        }
    }

    /// Carry out an MTE transfer, and count it done for a status read
    /// waiting on it.
    pub(super) fn transfer(&self) {
        if !self.transfer_lag.is_zero() {
            std::thread::sleep(self.transfer_lag);
        }
        self.fence();
        self.mte();
        self.transfers_done.fetch_add(1, std::sync::atomic::Ordering::Release);
    }

    pub(super) fn mte(&self) {
        crate::pf_scope!(crate::perfetto::events::RE_MTE, self.drawn.load(std::sync::atomic::Ordering::Relaxed));
        self.drawn.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        // The registers stay locked for the primitive: copying all 24 KB of
        // them per primitive was a tenth of the engine's time under X.
        let r = self.regs.lock().unwrap();
        let g = |off: u32| r[(off / 4) as usize];
        let mode = g(MTE_MODE);
        let copy = mode & (1 << 11) != 0;
        let dbuf = (mode >> 2) & 7;
        let sbuf = (mode >> 5) & 7;
        let linear = |b: u32| b == 4 || b == 5;
        if linear(dbuf) && (!copy || linear(sbuf)) {
            self.mte_linear(&r, copy, sbuf, dbuf);
            return;
        }
        // MTE x is in bytes: one byte per "pixel" through the tile TLB.
        // Buffer 6 is the clip-ID plane (see `CidMap`): the X server sets a
        // window's area there and IRIX empties both maps at start-up.
        // Buffer 3, the texture TLB, has no tile grid modelled here.
        let tiled = |b: u32| match b {
            0..=2 => Some(Buf { tlb: TLB_A + 0x200 * b, bd: 1 }),
            6 => Some(Buf { tlb: TLB_CID, bd: 1 }),
            _ => None,
        };
        let (Some(dst), Some(src)) = (tiled(dbuf), if copy { tiled(sbuf) } else { tiled(0) }) else {
            self.note(format_args!("mte buffers src {sbuf} dst {dbuf}"));
            return;
        };
        let (dx0, dy0) = Self::xy(g(MTE_DST0));
        let (dx1, dy1) = Self::xy(g(MTE_DST1));
        let (sx0, sy0) = Self::xy(g(MTE_SRC0));
        let dstep = g(MTE_DST_STEP) as i32;
        let sstep = g(MTE_SRC_STEP) as i32;
        let (dstep, sstep) = (if dstep < 0 { -1 } else { 1 }, if sstep < 0 { -1 } else { 1 });
        let rows = (dy1 - dy0).unsigned_abs() + 1;
        let (xa, xb) = (dx0.min(dx1).max(0), dx0.max(dx1).max(0));
        if rows > 4096 || xb - xa > 8192 {
            self.note(format_args!("mte span {xa}..{xb} x {rows}"));
            return;
        }
        let fg = g(MTE_FG);
        let bytemask = g(MTE_BYTEMASK);
        let stippled = mode & (1 << 10) != 0;
        let stipple = g(MTE_STIPPLE);
        let bpp = 1u32 << ((mode >> 8) & 3).min(2);
        let mut ram = Draw::new(self.win.raster());
        let mem: &mut RamWindow = &mut ram;
        // A copy's source row (at most 8193 bytes: the span is checked
        // above) in the engine's scratch; a clear needs none.
        let mut scratch = copy.then(|| self.scratch.raster());
        for i in 0..rows as i32 {
            let dy = dy0 + i * dstep;
            if dy < 0 {
                continue;
            }
            if copy {
                // The source row first, a tile's worth at a time.
                let sy = sy0 + i * sstep;
                let row = scratch.as_mut().expect("a copy has the scratch");
                let mut x = xa;
                while x <= xb {
                    let sx = sx0 + (x - xa);
                    let n = if sx < 0 { 1 } else { (xb - x + 1).min(512 - (sx & 511)) };
                    let base = if sx < 0 || sy < 0 { None } else { Self::locate(&r[..], mem, src, sx as u32, sy as u32) };
                    let at = (x - xa) as usize;
                    for k in 0..n as usize {
                        row[at + k] = base.map_or(0, |o| mem[o + k] as u32);
                    }
                    x += n;
                }
            }
            // The destination a tile's 512-byte row at a time.
            let mut x = xa;
            while x <= xb {
                let n = (xb - x + 1).min(512 - (x & 511));
                let Some(o) = Self::locate(&r[..], mem, dst, x as u32, dy as u32) else {
                    x += n;
                    continue;
                };
                let x0 = x;
                if copy {
                    let from = (x0 - xa) as usize;
                    let row = scratch.as_ref().expect("a copy has the scratch");
                    mem.write_span(o, n as usize, |k| Some(row[from + k] as u8));
                } else if !stippled && bytemask == (bytemask >> 28).wrapping_mul(0x1111_1111) {
                    // No stipple and the same byte mask in every word (page
                    // clears, depth clears, the X server's low-byte fills):
                    // whole words through a mask, ragged ends a byte at a
                    // time. The memory offset and x agree mod 4.
                    let nib = bytemask >> 28;
                    let wm = (0..4).fold(0u32, |m, j| if nib & (1 << (3 - j)) != 0 { m | (0xff << (8 * (3 - j))) } else { m });
                    let (start, end) = (o, o + n as usize);
                    let (a0, a1) = ((start + 3) & !3, end & !3);
                    let byte = |at: usize| (nib & (1 << (3 - (at & 3))) != 0).then(|| (fg >> (24 - 8 * (at & 3))) as u8);
                    if a0 >= a1 {
                        mem.write_span(start, n as usize, |k| byte(start + k));
                    } else {
                        mem.write_span(start, a0 - start, |k| byte(start + k));
                        mem.fill_words_masked(a0, (a1 - a0) / 4, fg, wm);
                        mem.write_span(a1, end - a1, |k| byte(a1 + k));
                    }
                } else if stippled && bpp == 4 && x0 & 3 == 0 && n & 3 == 0 && bytemask == (bytemask >> 28).wrapping_mul(0x1111_1111) && super::runs::enabled() {
                    // The X server's text: a stippled span of whole 32-bit
                    // pixels, the same bytes of each. A word per pixel, its
                    // stipple bit counted as the bytes' below.
                    let nib = bytemask >> 28;
                    let wm = (0..4).fold(0u32, |m, j| if nib & (1 << (3 - j)) != 0 { m | (0xff << (8 * (3 - j))) } else { m });
                    let first = (x0 - (xa & !31)) as u32 / 4;
                    mem.fill_words_where(o, n as usize / 4, fg, wm, |i| (stipple >> (31 - (first + i as u32) % 32)) & 1 != 0);
                } else {
                    mem.write_span(o, n as usize, |k| {
                        let x = x0 + k as i32;
                        // A stippled clear writes only the pixels whose mask
                        // bit is set: one bit per pixel, most significant
                        // first, counted from the 32-byte block holding the
                        // row's first byte (eight pixels at 32 bpp, 32 at 8
                        // bpp) and wrapping after bit 31. IRIX's X server
                        // draws text a row and a mask at a time: from the row
                        // start, the login screen's 8-bit labels come out
                        // shifted; without the wrap, the 32-pixel spans of a
                        // 32-bit terminal lose their last seven pixels, most
                        // of every fourth character.
                        if stippled {
                            let b = ((x - (xa & !31)) as u32 / bpp) % 32;
                            if (stipple >> (31 - b)) & 1 == 0 {
                                return None;
                            }
                        }
                        // byteMask: one bit per byte of a 32-byte block, most
                        // significant first. The kernel's page clears pass all
                        // ones; IRIX's X server passes 0x11111111 to clear
                        // only the low byte of each 32-bit pixel, and writing
                        // the whole pixel instead blacked out what it had
                        // drawn.
                        if (bytemask >> (31 - (x as u32 & 31))) & 1 == 0 {
                            return None;
                        }
                        Some((fg >> (24 - 8 * ((o + k) as u32 & 3))) as u8)
                    });
                }
                x += n;
            }
        }
    }
}
