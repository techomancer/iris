//! Pixel transfers a run at a time. A row of 32-bit pixels is contiguous
//! within a tile and within a page of a linear buffer, so its place, its
//! clipping and its conversion are settled once per run and the words are
//! moved together. `xfer.rs` keeps the per-pixel code for everything else.

use super::pipe::{Buf, Clip, Narrow};
use super::*;

/// Off in the tests that compare with the per-pixel code.
#[cfg(test)]
pub(super) static ENABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

fn enabled() -> bool {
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

impl CrimeRe {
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
