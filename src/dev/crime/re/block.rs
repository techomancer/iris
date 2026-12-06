//! 8x8 blocks: what the walkers produce and the fragment kernels consume
//! (`clanker/plans/crime-tiled-raster.md`, M2).
//!
//! A block is 8x8 pixels at a multiple of 8 in buffer coordinates, with a
//! 64-bit mask of the pixels a primitive draws there (bit 8 * row + column).
//! Every clip test is folded into the mask before the block leaves the
//! walker: the screen masks, the scissor and the clip-ID plane. A block
//! lies inside one 64 KB tile of every buffer (a tile is 128 rows by at
//! least 128 pixels), so a kernel finds the tile once per block and steps
//! inside it.

use super::*;

/// One 8x8 block of a primitive.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Block8 {
    pub(super) x: u32,
    pub(super) y: u32,
    /// The pixels drawn, bit 8 * (y & 7) + (x & 7).
    pub(super) mask: u64,
    /// For register-colour primitives (`PaintFrag`): the pixels that take
    /// FG; the rest of `mask` takes BG (an opaque stipple).
    pub(super) fg: u64,
}

/// Bits 0..n of a u64, n up to 64.
#[inline(always)]
fn ones(n: i32) -> u64 {
    if n >= 64 { !0 } else if n <= 0 { 0 } else { (1u64 << n) - 1 }
}

/// The pixels of block (bx, by) inside [x0, x1) x [y0, y1).
#[inline]
pub(super) fn rect_mask(x0: i32, y0: i32, x1: i32, y1: i32, bx: i32, by: i32) -> u64 {
    let (cx0, cx1) = ((x0 - bx).clamp(0, 8), (x1 - bx).clamp(0, 8));
    let (ry0, ry1) = ((y0 - by).clamp(0, 8), (y1 - by).clamp(0, 8));
    if cx0 >= cx1 || ry0 >= ry1 {
        return 0;
    }
    let cols = ones(cx1) & !ones(cx0);
    (ones(8 * ry1) & !ones(8 * ry0)) & (cols * 0x0101_0101_0101_0101)
}

impl CidMap {
    /// `ok` for the 64 pixels of block (bx, by): one byte of the plane per
    /// row, the leftmost pixel in bit 7.
    pub(super) fn block_mask(&self, mem: &RamWindow, bx: u32, by: u32) -> u64 {
        let col = self.col0 + bx / 8;
        let Some(Some(base)) = self.tiles.get((by >> 7) as usize) else { return !0 };
        if col >= 512 {
            return !0;
        }
        let mut m = 0u64;
        for j in 0..8u32 {
            let b = mem[base + (((by + j) & 127) * 512 + col) as usize];
            m |= (b.reverse_bits() as u64) << (8 * j);
        }
        m
    }
}

impl Clip {
    /// Whether no test can reject a pixel.
    pub(super) fn open(&self) -> bool {
        self.n_inside == 0 && self.n_outside == 0 && self.scissor.is_none() && self.cid.is_none()
    }

    /// `ok` for the 64 pixels of block (bx, by).
    pub(super) fn block_mask(&self, mem: &RamWindow, bx: u32, by: u32) -> u64 {
        let (x, y) = (bx as i32, by as i32);
        let rm = |b: &[i32; 4]| rect_mask(b[0], b[1], b[2], b[3], x, y);
        let mut m = if self.n_inside == 0 { !0 } else { self.inside[..self.n_inside].iter().fold(0, |m, b| m | rm(b)) };
        for b in &self.outside[..self.n_outside] {
            m &= !rm(b);
        }
        if let Some(s) = &self.scissor {
            m &= rm(s);
        }
        if m != 0 {
            if let Some(c) = &self.cid {
                m &= c.block_mask(mem, bx, by);
            }
        }
        m
    }
}

/// Blocks built up pixel by pixel (lines and points), with a coverage byte
/// per pixel for antialiased lines. A line walks monotonically, so the
/// block a pixel belongs to is almost always one of the last few made: only
/// those are searched, and a block made twice is harmless (its pixels are
/// distinct).
#[derive(Default)]
pub(super) struct BlockAcc {
    pub(super) blocks: Vec<(Block8, [u8; 64])>,
}

/// Blocks a `BlockAcc` holds: room for any primitive's (the longest line,
/// 8192 steps, 64 pixels wide, makes about 9500). The engine keeps one,
/// made at start-up, and lends it to each line or point.
pub(super) const ACC_BLOCKS: usize = 16384;

impl BlockAcc {
    /// An accumulator with all its room, for the engine to keep.
    pub(super) fn reserve() -> Self {
        BlockAcc { blocks: Vec::with_capacity(ACC_BLOCKS) }
    }

    /// Add pixel (x, y), with coverage `cov` and whether it takes FG.
    /// Pixels outside 0..8191 are dropped.
    #[inline]
    pub(super) fn add(&mut self, x: i32, y: i32, cov: u8, fg: bool) {
        if !(0..8192).contains(&x) || !(0..8192).contains(&y) {
            return;
        }
        let (bx, by) = ((x & !7) as u32, (y & !7) as u32);
        let bit = 1u64 << (8 * (y & 7) + (x & 7));
        let i = (x & 7 | (y & 7) << 3) as usize;
        let n = self.blocks.len();
        let hit = self.blocks[n.saturating_sub(24)..].iter().rposition(|(b, _)| b.x == bx && b.y == by).map(|k| k + n.saturating_sub(24));
        let (b, c) = match hit {
            Some(k) => &mut self.blocks[k],
            // Never grown: past its room a pixel is dropped (no primitive
            // the engine can draw gets there).
            None if n == ACC_BLOCKS => return,
            None => {
                self.blocks.push((Block8 { x: bx, y: by, mask: 0, fg: 0 }, [0; 64]));
                self.blocks.last_mut().unwrap()
            }
        };
        b.mask |= bit;
        if fg {
            b.fg |= bit;
        }
        c[i] = cov;
    }

    /// Fold `clip` into every block and hand the non-empty ones to `run`,
    /// leaving the accumulator empty.
    pub(super) fn flush(&mut self, mem: &mut RamWindow, clip: &Clip, mut run: impl FnMut(&mut RamWindow, &Block8, &[u8; 64])) {
        let open = clip.open();
        for (mut b, c) in self.blocks.drain(..) {
            if !open {
                b.mask &= clip.block_mask(mem, b.x, b.y);
            }
            if b.mask != 0 {
                run(mem, &b, &c);
            }
        }
    }
}

/// Where block `b`'s top-left pixel is in `buf`, if the tile is mapped:
/// pixel (x, y) of the block is `base + (y & 7) * 512 + (x & 7) * bd`.
#[inline]
pub(super) fn block_base<R: RegFile + ?Sized>(r: &R, mem: &RamWindow, buf: Buf, b: &Block8) -> Option<usize> {
    CrimeRe::locate(r, mem, buf, b.x, b.y)
}

/// The pixels of a mask, as (index, x, y) in the block's buffer coordinates.
#[inline(always)]
pub(super) fn pixels(b: &Block8, mask: u64) -> impl Iterator<Item = (usize, u32, u32)> + '_ {
    let mut m = mask;
    std::iter::from_fn(move || {
        if m == 0 {
            return None;
        }
        let i = m.trailing_zeros();
        m &= m - 1;
        Some((i as usize, b.x + (i & 7), b.y + (i >> 3)))
    })
}

/// A pixel's offset from its block's base.
#[inline(always)]
pub(super) fn pix_off(i: usize, bd: u32) -> usize {
    (i >> 3) * 512 + (i & 7) * bd as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rect_masks_cut_rows_and_columns() {
        assert_eq!(rect_mask(0, 0, 8, 8, 0, 0), !0);
        assert_eq!(rect_mask(2, 0, 3, 1, 0, 0), 1 << 2);
        assert_eq!(rect_mask(0, 7, 8, 9, 0, 0), 0xff << 56);
        assert_eq!(rect_mask(9, 9, 20, 20, 0, 0), 0);
        assert_eq!(rect_mask(-5, -5, 1, 1, 0, 0), 1);
        assert_eq!(rect_mask(12, 8, 13, 16, 8, 8), 0x1010_1010_1010_1010);
    }
}
