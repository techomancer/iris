//! Pixel transfers between the tiled buffers and linear A/B (the X
//! server's pixmaps, glReadPixels), and their pixel-type conversion.

use super::runs::End;
use super::*;

impl CrimeRe {
    /// A rectangle pixel transfer with a linear buffer at either end: the
    /// X server keeps icons and saved screen areas in linear B and copies
    /// them in and out this way. The linear end starts at a byte address
    /// (XFER_SRC for a source, XFER_DST for a destination) for the
    /// rectangle's top-left pixel and moves XFER_STEP_X bytes per pixel and
    /// XFER_STEP_ROW from the end of one row to the start of the next. The
    /// login screen's copies out of a 16-pixel-wide pixmap all have steps 4
    /// and 4 + (16 - width) x 4: a 64-byte pitch whatever the width.
    pub(super) fn xfer_linear(&self, r: &[u32]) {
        let g = |off: u32| r[(off / 4) as usize];
        let (sm, dmode) = (g(BUFMODE_SRC), g(BUFMODE_DST));
        let (sb, db) = ((sm >> 10) & 7, (dmode >> 10) & 7);
        let (sbd, dbd) = (1u32 << ((sm >> 8) & 3).min(2), 1u32 << ((dmode >> 8) & 3).min(2));
        let lin = |b: u32| b == 4 || b == 5;
        if !lin(sb) && sb <= 2 && lin(db) {
            return self.xfer_to_linear(r);
        }
        if (!lin(sb) && sb > 2) || (!lin(db) && db > 2) {
            self.note(format_args!("xfer buffers src {sb} dst {db}"));
            return;
        }
        let (ox, oy) = Self::offset_xy(g(WINOFFSET_DST));
        // Under DrawMode's GL bit (glDrawPixels, IRIS GL's lrectwrite) the
        // corners are in the GL vertex registers and the rectangle is
        // walked from the first one in the edge type's directions, as a
        // read-back's is (`xfer_to_linear`): bottom to top for GL's image
        // rows. The X server's corners are in the X ones, walked from the
        // top-left.
        let gl = g(DRAWMODE) & draw::GL != 0;
        let ((x0, y0), (x1, y1)) = if gl {
            let v = |off: u32| ((gl_fixed(g(off)) >> 6) as i32, (gl_fixed(g(off + 4)) >> 6) as i32);
            (v(TRI_V0), v(TRI_V0 + 8))
        } else {
            (Self::xy(g(VERTEX_0)), Self::xy(g(VERTEX_1)))
        };
        let (x0, y0, x1, y1) = (x0 + ox, y0 + oy, x1 + ox, y1 + oy);
        let (w, h) = if gl {
            ((x1 - x0).abs() + 1, (y1 - y0).abs() + 1)
        } else {
            (x0.max(x1).max(0) - x0.min(x1).max(0) + 1, y0.max(y1).max(0) - y0.min(y1).max(0) + 1)
        };
        if w > 4097 || h > 4097 {
            self.note(format_args!("xfer rect {x0},{y0}..{x1},{y1}"));
            return;
        }
        let ((sx, sy), (dx, dy)) = if gl {
            let edge = (g(PRIMITIVE) >> 16) & 3;
            ((x0, y0), (if edge & 1 != 0 { -1 } else { 1 }, if edge & 2 != 0 { 1 } else { -1 }))
        } else {
            ((x0.min(x1).max(0), y0.min(y1).max(0)), (1, 1))
        };
        let (step_x, step_row) = (g(XFER_STEP_X), g(XFER_STEP_ROW));
        // A linear end is addressed in bytes, but its pixels are words of
        // the buffer's depth; an address off that alignment is taken down
        // to it (demograph's transfers aborted the emulator on 0x...001).
        let skew = |b: u32, bd: u32, a: u32| lin(b) && (a | step_x | step_row) & (bd - 1) != 0;
        if skew(sb, sbd, g(XFER_SRC)) || skew(db, dbd, g(XFER_DST)) {
            self.note(format_args!("xfer unaligned linear end (src {sb}/{sbd}, dst {db}/{dbd})"));
        }
        // Offset of the rectangle's pixel (i, j), counted from where the
        // walk starts, along the linear end.
        let row = ((w - 1) as u32).wrapping_mul(step_x).wrapping_add(step_row);
        let lin_off = |i: usize, j: usize| -> u32 { (j as u32).wrapping_mul(row).wrapping_add((i as u32).wrapping_mul(step_x)) };
        let at = |i: usize, j: usize| (sx + i as i32 * dx, sy + j as i32 * dy);
        let (sx0, sy0) = Self::xy(g(XFER_SRC));
        let src_tiled = Buf { tlb: TLB_A + 0x200 * sb.min(2), bd: sbd };
        let dst_tiled = Buf { tlb: TLB_A + 0x200 * db.min(2), bd: dbd };
        let mut ram = Draw::new(self.win.raster());
        let mem: &mut RamWindow = &mut ram;
        let clip = Clip::new(r, mem);
        let src_at = |mem: &RamWindow, i: usize, j: usize| -> Option<usize> {
            if lin(sb) {
                let a = g(XFER_SRC).wrapping_add(lin_off(i, j));
                Self::linear(r, mem, sb - 4, a & !(sbd - 1))
            } else {
                let (x, y) = at(i, j);
                let (px, py) = (x + sx0 - x0, y + sy0 - y0);
                if px < 0 || py < 0 {
                    return None;
                }
                Self::locate(r, mem, src_tiled, px as u32, py as u32)
            }
        };
        let dst_at = |mem: &RamWindow, i: usize, j: usize| -> Option<usize> {
            if lin(db) {
                let a = g(XFER_DST).wrapping_add(lin_off(i, j));
                Self::linear(r, mem, db - 4, a & !(dbd - 1))
            } else {
                let (x, y) = at(i, j);
                if x < 0 || y < 0 {
                    return None;
                }
                Self::locate(r, mem, dst_tiled, x as u32, y as u32)
            }
        };
        // Whole words in rows, each end next to each other in memory.
        if Self::word_xfer(r) && step_x == 4 {
            let src = |j: usize| {
                if lin(sb) {
                    End::Linear { which: sb - 4, addr: g(XFER_SRC).wrapping_add(lin_off(0, j)) }
                } else {
                    let (x, y) = at(0, j);
                    End::Tiled { buf: src_tiled, x: x + sx0 - x0, y: y + sy0 - y0, dir: dx, wrap: false }
                }
            };
            let dst = |j: usize| {
                if lin(db) {
                    End::Linear { which: db - 4, addr: g(XFER_DST).wrapping_add(lin_off(0, j)) }
                } else {
                    let (x, y) = at(0, j);
                    End::Tiled { buf: dst_tiled, x, y, dir: dx, wrap: false }
                }
            };
            let (w, h) = (w as usize, h as usize);
            let s = self.scratch.raster();
            let band = (s.len() / w).max(1);
            for first in (0..h).step_by(band) {
                let n = band.min(h - first);
                for j in 0..n {
                    Self::read_row(r, mem, src(first + j), &mut s[j * w..][..w]);
                }
                for j in 0..n {
                    let (x, y) = at(0, first + j);
                    Self::write_row(r, mem, dst(first + j), Some((&clip, x, y, dx)), &s[j * w..][..w]);
                }
            }
            return;
        }
        // Read the whole source first, as the tiled copy does.
        let blend = Self::xfer_blends(r, dbd);
        self.banded_copy(
            mem,
            w as usize,
            h as usize,
            false,
            |mem, j, i| {
                let v = src_at(mem, i, j).map(|o| Self::get_px(mem, o, sbd)).unwrap_or(0);
                if blend { v } else { Self::convert(v, sm, dmode, sbd.min(dbd)) }
            },
            |mem, j, i, v| {
                let (x, y) = at(i, j);
                if !clip.ok(mem, x, y) {
                    return;
                }
                if let Some(o) = dst_at(mem, i, j) {
                    let v = if blend { Self::blend_xfer(r, v, Self::get_px(mem, o, 4)) } else { v };
                    if lin(db) { Self::put(r, mem, o, dbd, v) } else { Self::put_px(r, mem, o, dmode, dbd, v) }
                }
            },
        );
    }

    /// A rectangle read out of a tiled buffer into a linear one: how IRIX's
    /// OpenGL reads pixels back (the kernel transfers them into a buffer the
    /// library then copies out).
    ///
    /// The rectangle (Primitive op-code 3) has its corners in the GL vertex
    /// registers (13.6 fixed point) under DrawMode's GL bit, else in the X
    /// ones, both ends included; only its size matters here. The source end
    /// starts at XFER_SRC, a pixel in window coordinates that the source
    /// window offset places on the screen modulo 4096 (GL windows carry the
    /// 4096-pixel guard band in the offset), and moves XFER_STEP_X /
    /// XFER_STEP_ROW pixels per column and row, in the directions the
    /// Primitive register's edge type gives (bottom to top is up the
    /// screen). The destination end starts at XFER_DST, a byte address in
    /// the linear buffer, moves a pixel's width per column and
    /// XFER_DST_STRIDE bytes from a row's last pixel to the next row's
    /// first, as a linear source's XFER_STEP_ROW does: rows are packed when
    /// it equals the pixel width (IRIX's GL: 4 at 32 bits; its X server: 1
    /// at 8).
    pub(super) fn xfer_to_linear(&self, r: &[u32]) {
        let g = |off: u32| r[(off / 4) as usize];
        let (sm, dmode) = (g(BUFMODE_SRC), g(BUFMODE_DST));
        let (sb, db) = ((sm >> 10) & 7, (dmode >> 10) & 7);
        let (sbd, dbd) = (1u32 << ((sm >> 8) & 3).min(2), 1u32 << ((dmode >> 8) & 3).min(2));
        let ((x0, y0), (x1, y1)) = if g(DRAWMODE) & draw::GL != 0 {
            let fx = |off: u32| (g(off) as i32) >> 6;
            ((fx(TRI_V0), fx(TRI_V0 + 4)), (fx(TRI_V0 + 8), fx(TRI_V0 + 12)))
        } else {
            (Self::xy(g(VERTEX_0)), Self::xy(g(VERTEX_1)))
        };
        let (w, h) = ((x1 - x0).abs() + 1, (y1 - y0).abs() + 1);
        if w > 4096 || h > 4096 {
            self.note(format_args!("xfer to linear {w}x{h}"));
            return;
        }
        let edge = (g(PRIMITIVE) >> 16) & 3;
        let (dx, dy) = (if edge & 1 != 0 { -1 } else { 1 }, if edge & 2 != 0 { 1 } else { -1 });
        let (sx0, sy0) = Self::xy(g(XFER_SRC));
        let (step_x, step_y) = ((g(XFER_STEP_X) as i32).wrapping_mul(dx), (g(XFER_STEP_ROW) as i32).wrapping_mul(dy));
        let (ox, oy) = Self::offset_xy(g(WINOFFSET_SRC));
        let src = Buf { tlb: TLB_A + 0x200 * sb, bd: sbd };
        let dst0 = g(XFER_DST);
        let pitch = ((w - 1) as u32).wrapping_mul(dbd).wrapping_add(g(XFER_DST_STRIDE));
        let mut ram = Draw::new(self.win.raster());
        let mem: &mut RamWindow = &mut ram;
        // Whole words, a row at a time through the scratch: the same unless
        // the buffers are one memory, which a read-back's never are.
        if Self::word_xfer(r) && matches!(step_x, 1 | -1) {
            let s = &mut self.scratch.raster()[..w as usize];
            for j in 0..h {
                let from = End::Tiled { buf: src, x: sx0 + ox, y: sy0 + j * step_y + oy, dir: step_x, wrap: true };
                Self::read_row(r, mem, from, s);
                let addr = dst0.wrapping_add((j as u32).wrapping_mul(pitch));
                Self::write_row(r, mem, End::Linear { which: db - 4, addr }, None, s);
            }
            return;
        }
        for j in 0..h {
            let row = dst0.wrapping_add((j as u32).wrapping_mul(pitch));
            for i in 0..w {
                let sx = ((sx0 + i * step_x + ox) & 0xfff) as u32;
                let sy = ((sy0 + j * step_y + oy) & 0xfff) as u32;
                let v = Self::locate(r, mem, src, sx, sy).map(|o| Self::get_px(mem, o, sbd)).unwrap_or(0);
                let a = row.wrapping_add(i as u32 * dbd);
                if let Some(o) = Self::linear(r, mem, db - 4, a & !(dbd - 1)) {
                    Self::put(r, mem, o, dbd, Self::convert(v, sm, dmode, sbd.min(dbd)));
                }
            }
        }
    }

    /// Whether a transfer into a buffer of `dbd`-byte words blends: with
    /// DrawMode.enBlend set and an RGB(A) destination of 32-bit words, not
    /// split for double buffering. NetBSD's X server draws antialiased text
    /// and other Render composites this way, a linear buffer of pixels with
    /// alpha blended onto the screen.
    pub(super) fn xfer_blends<R: RegFile + ?Sized>(r: &R, dbd: u32) -> bool {
        let (dm, dmode) = (r[(DRAWMODE / 4) as usize], r[(BUFMODE_DST / 4) as usize]);
        dm & draw::BLEND != 0 && dbd == 4 && (dmode >> 4) & 0xf != 0 && dmode & 2 == 0
    }

    /// Source pixel `s`, as read from its buffer, blended over destination
    /// pixel `d` by the Blend register, in the destination's pixel type. A
    /// pixel narrower than its 32-bit type arrives zero-extended, so an
    /// 8-bit buffer of RGBA pixels gives alpha only: NetBSD blends black
    /// text from its 8-bit glyph masks so, with a ZERO source factor.
    pub(super) fn blend_xfer<R: RegFile + ?Sized>(r: &R, s: u32, d: u32) -> u32 {
        let g = |off: u32| r[(off / 4) as usize];
        let (smode, dmode) = (g(BUFMODE_SRC), g(BUFMODE_DST));
        let split = |v: u32, mode: u32| {
            let v = Self::convert(v, mode, 0x20, 4);
            [v >> 24, (v >> 16) & 0xff, (v >> 8) & 0xff, v & 0xff]
        };
        let [r8, g8, b8, a8] = Self::blend(g(BLEND_FUNC), g(BLEND_CONST), split(s, smode), split(d, dmode));
        Self::convert(r8 << 24 | g8 << 16 | b8 << 8 | a8, 0x20, dmode, 4)
    }
}
