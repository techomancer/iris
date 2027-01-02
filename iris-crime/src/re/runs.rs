//! Pixel transfers a run at a time. A row of 32-bit pixels is contiguous
//! within a tile and within a page of a linear buffer, so its place, its
//! clipping and its conversion are settled once per run and the words are
//! moved together. `xfer.rs` keeps the per-pixel code for everything else.

use super::pipe::{Buf, Clip, Narrow};
use super::*;

/// Off in the tests that compare with the per-pixel code.
#[cfg(test)]
pub(super) static ENABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
/// Held by a test while it switches `ENABLED`, which every engine reads.
#[cfg(test)]
pub(super) static SWITCHING: std::sync::Mutex<()> = std::sync::Mutex::new(());

pub(super) fn enabled() -> bool {
    #[cfg(test)]
    return ENABLED.load(std::sync::atomic::Ordering::SeqCst);
    #[cfg(not(test))]
    true
}

/// One end of a row: where its first pixel is and which way it goes.
#[derive(Clone, Copy)]
pub(super) enum End {
    /// Pixel (x, y) of a tiled buffer, then x + dir (1 or -1). `wrap`:
    /// coordinates are modulo 4096, else pixels left of 0 are not there.
    Tiled { buf: Buf, x: i32, y: i32, dir: i32, wrap: bool },
    /// Byte address in linear buffer `which`, then upwards.
    Linear { which: u32, addr: u32 },
}

impl End {
    /// Pixel `i`'s offset (None: not mapped), how many pixels from it on lie
    /// next to each other, and whether they go down in memory.
    fn run(&self, r: &[u32], mem: &RamWindow, i: usize) -> (Option<usize>, usize, bool) {
        match *self {
            End::Tiled { buf, x, y, dir, wrap } => {
                let (mut x, mut y) = (x + i as i32 * dir, y);
                if wrap {
                    (x, y) = (x & 0xfff, y & 0xfff);
                }
                let tw = 512 / buf.bd as i32;
                let at = x.rem_euclid(tw);
                let n = if dir < 0 { at + 1 } else { tw - at } as usize;
                let o = if x < 0 || y < 0 { None } else { CrimeRe::locate(r, mem, buf, x as u32, y as u32) };
                (o, n, dir < 0)
            }
            End::Linear { which, addr } => {
                let a = addr.wrapping_add(4 * i as u32) & !3;
                (CrimeRe::linear(r, mem, which, a), (0x1000 - (a & 0xfff) as usize) / 4, false)
            }
        }
    }
}

impl Clip {
    /// Whether pixels x0..=x1 of row y are all drawn or all not; None when
    /// they differ or the clip-ID plane decides.
    fn run(&self, x0: i32, x1: i32, y: i32) -> Option<bool> {
        if self.cid.is_some() {
            return None;
        }
        // Some(all in or all out) of one rectangle.
        let hit = |b: &[i32; 4]| {
            if y < b[1] || y >= b[3] || x1 < b[0] || x0 >= b[2] {
                Some(false)
            } else {
                (x0 >= b[0] && x1 < b[2]).then_some(true)
            }
        };
        let any = |l: &[[i32; 4]]| {
            let mut out = Some(false);
            for b in l {
                match hit(b) {
                    Some(true) => return Some(true),
                    None => out = None,
                    _ => {}
                }
            }
            out
        };
        let inside = if self.n_inside == 0 { Some(true) } else { any(&self.inside[..self.n_inside]) };
        let kept = any(&self.outside[..self.n_outside]).map(|h| !h);
        let scissor = self.scissor.as_ref().map_or(Some(true), hit);
        match [inside, kept, scissor] {
            l if l.contains(&Some(false)) => Some(false),
            l if l.contains(&None) => None,
            _ => Some(true),
        }
    }
}

/// How a copied word goes into its pixel: through the logic op, the plane
/// mask and the byte-lane enables, as `CrimeRe::put` takes one pixel.
pub(super) struct Merge {
    /// The logic op, unless it is a plain copy (3).
    op: Option<u32>,
    /// The bits a pixel takes: the plane mask and the enabled lanes. A
    /// 32-bit pixel is a word of memory, so the lanes are the same bytes of
    /// every pixel (lane bit 3 - n for byte n).
    keep: u32,
    /// No lane is enabled: nothing is written.
    none: bool,
}

impl Merge {
    pub(super) fn new<R: RegFile + ?Sized>(r: &R) -> Self {
        let g = |off: u32| r[(off / 4) as usize];
        let dm = g(DRAWMODE);
        let op = (dm & draw::LOGIC_OP != 0).then(|| g(LOGIC_OP) & 0xf).filter(|&op| op != 3);
        let lanes = (dm >> 3) & 0xf;
        let lane_mask = (0..4).fold(0u32, |m, j| if lanes & (1 << j) != 0 { m | 0xff << (8 * j) } else { m });
        let planes = if dm & draw::PLANE_MASK != 0 { g(COLOR_MASK) } else { u32::MAX };
        Merge { op, keep: planes & lane_mask, none: lane_mask == 0 }
    }

    /// The pixel that holds `old` after `src` is put.
    #[inline(always)]
    fn px(&self, src: u32, old: u32) -> u32 {
        let v = match self.op {
            Some(op) => CrimeRe::logic(op, src, old),
            None => src,
        };
        old ^ ((old ^ v) & self.keep)
    }

    /// Put the words of `src` at `o`.
    fn run(&self, mem: &mut RamWindow, o: usize, src: &[u32]) {
        if self.none {
            return;
        }
        if self.op.is_none() && self.keep == u32::MAX {
            return mem.write_words(o, false, src);
        }
        // A tile's row at the most.
        let mut old = [0u32; 128];
        for (part, at) in src.chunks(old.len()).zip((o..).step_by(4 * old.len())) {
            let old = &mut old[..part.len()];
            mem.read_words(at, false, old);
            match self.op {
                None => old.iter_mut().zip(part).for_each(|(d, &s)| *d ^= (*d ^ s) & self.keep),
                Some(_) => old.iter_mut().zip(part).for_each(|(d, &s)| *d = self.px(s, *d)),
            }
            mem.write_words(at, false, old);
        }
    }
}

/// Pixel (x, y) of a tiled buffer of 32-bit pixels: its offset (None: not
/// mapped, or left of or above the buffer) and how many pixels from it on
/// share that answer and lie next to each other.
fn tile_run<R: RegFile + ?Sized>(r: &R, mem: &RamWindow, buf: Buf, x: i32, y: i32) -> (Option<usize>, usize) {
    if x < 0 {
        return (None, (-x) as usize);
    }
    let tw = 512 / buf.bd as i32;
    let o = if y < 0 { None } else { CrimeRe::locate(r, mem, buf, x as u32, y as u32) };
    (o, (tw - x % tw) as usize)
}

impl CrimeRe {
    /// Whether a copy between these tiled buffers moves whole 32-bit words:
    /// no blend, and no pixel narrower than its word. The logic op, the
    /// plane mask and the byte lanes are the same for every word (`Merge`).
    pub(super) fn word_copy<R: RegFile + ?Sized>(r: &R, src: Buf, dst: Buf) -> bool {
        let (sm, dm) = (r[(BUFMODE_SRC / 4) as usize], r[(BUFMODE_DST / 4) as usize]);
        enabled() && src.bd == 4 && dst.bd == 4 && Self::narrow_of(sm) == Narrow::Word && Self::narrow_of(dm) == Narrow::Word && !Self::xfer_blends(r, 4)
    }

    /// Read the row from pixel (x, y) of tiled buffer `buf` into `out`, in
    /// the destination's pixel type; 0 where there is no pixel.
    pub(super) fn read_tiled_row<R: RegFile + ?Sized>(r: &R, mem: &RamWindow, buf: Buf, x: i32, y: i32, out: &mut [u32]) {
        let mut i = 0;
        while i < out.len() {
            let (o, n) = tile_run(r, mem, buf, x + i as i32, y);
            let n = n.min(out.len() - i);
            match o {
                Some(o) => mem.read_words(o, false, &mut out[i..i + n]),
                None => out[i..i + n].fill(0),
            }
            i += n;
        }
        Self::convert_run(out, r[(BUFMODE_SRC / 4) as usize], r[(BUFMODE_DST / 4) as usize]);
    }

    /// Put `row` from pixel (x, y) of tiled buffer `buf` on, x and y not
    /// negative, where `clip` lets it.
    pub(super) fn merge_tiled_row<R: RegFile + ?Sized>(r: &R, mem: &mut RamWindow, buf: Buf, clip: &Clip, merge: &Merge, x: i32, y: i32, row: &[u32]) {
        let mut i = 0;
        while i < row.len() {
            let x0 = x + i as i32;
            let (o, n) = tile_run(r, mem, buf, x0, y);
            let n = n.min(row.len() - i);
            let part = &row[i..i + n];
            if let Some(o) = o {
                match clip.run(x0, x0 + n as i32 - 1, y) {
                    Some(true) => merge.run(mem, o, part),
                    Some(false) => {}
                    None => {
                        for (k, &v) in part.iter().enumerate() {
                            if !merge.none && clip.ok(mem, x0 + k as i32, y) {
                                let at = o + 4 * k;
                                let old = mem.get_be(at, 4);
                                mem.put_be(at, 4, merge.px(v, old));
                            }
                        }
                    }
                }
            }
            i += n;
        }
    }

    /// Whether a transfer under these registers is one of whole 32-bit words
    /// stored as they come: no blend, logic op, plane mask or byte lanes.
    pub(super) fn word_xfer(r: &[u32]) -> bool {
        let (sm, dm) = (r[(BUFMODE_SRC / 4) as usize], r[(BUFMODE_DST / 4) as usize]);
        let draw = r[(DRAWMODE / 4) as usize];
        enabled()
            && (sm >> 8) & 3 >= 2
            && (dm >> 8) & 3 >= 2
            && Self::narrow_of(sm) == Narrow::Word
            && Self::narrow_of(dm) == Narrow::Word
            && draw & (draw::LOGIC_OP | draw::PLANE_MASK) == 0
            && (draw >> 3) & 0xf == 0xf
            && !Self::xfer_blends(r, 4)
    }

    /// `convert` for a run of words.
    fn convert_run(v: &mut [u32], from_mode: u32, to_mode: u32) {
        let (from, to) = ((from_mode >> 4) & 0xf, (to_mode >> 4) & 0xf);
        if from == to {
            return;
        }
        match from {
            1 => v.iter_mut().for_each(|v| *v = *v << 8 | 0xff),
            3 => v.iter_mut().for_each(|v| *v = v.swap_bytes()),
            _ => {}
        }
        match to {
            1 => v.iter_mut().for_each(|v| *v >>= 8),
            3 => v.iter_mut().for_each(|v| *v = v.swap_bytes()),
            _ => {}
        }
    }

    /// Read a row into `out`, in the destination's pixel type.
    pub(super) fn read_row(r: &[u32], mem: &RamWindow, end: End, out: &mut [u32]) {
        let mut i = 0;
        while i < out.len() {
            let (o, n, down) = end.run(r, mem, i);
            let n = n.min(out.len() - i);
            let run = &mut out[i..i + n];
            match o {
                Some(o) => mem.read_words(o, down, run),
                None => run.fill(0),
            }
            i += n;
        }
        Self::convert_run(out, r[(BUFMODE_SRC / 4) as usize], r[(BUFMODE_DST / 4) as usize]);
    }

    /// Write a row. `clip` with the screen position of its first pixel and
    /// the way it goes, or None for no clipping.
    pub(super) fn write_row(r: &[u32], mem: &mut RamWindow, end: End, clip: Option<(&Clip, i32, i32, i32)>, row: &[u32]) {
        let mut i = 0;
        while i < row.len() {
            let (o, n, down) = end.run(r, mem, i);
            let n = n.min(row.len() - i);
            let part = &row[i..i + n];
            if let Some(o) = o {
                match clip {
                    None => mem.write_words(o, down, part),
                    Some((clip, x, y, dir)) => {
                        let x = |k: usize| x + (i + k) as i32 * dir;
                        let (a, b) = (x(0), x(n - 1));
                        match clip.run(a.min(b), a.max(b), y) {
                            Some(true) => mem.write_words(o, down, part),
                            Some(false) => {}
                            None => {
                                for (k, &v) in part.iter().enumerate() {
                                    if clip.ok(mem, x(k), y) {
                                        mem.put_be(if down { o - 4 * k } else { o + 4 * k }, 4, v);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            i += n;
        }
    }
}
