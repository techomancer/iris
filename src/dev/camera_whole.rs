//! Whole frames for programs in the guest that take the host's video directly
//! (`host_video`), with no broadcast standard between: square pixels, every
//! line, R, G, B, A bytes, in each size that is asked for.
//!
//! The capture thread makes them, so that the guest's processor only copies,
//! and one open camera serves every size. The buffers are used again: once a
//! size has had three frames, no frame allocates anything.

use std::cell::RefCell;
use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use super::Shared;

/// So many sizes at once. One more takes the place of the one asked for
/// longest ago.
pub const SIZES: usize = 4;
/// Frames of a size are made until nobody has asked for it for so long.
const WANTED: Duration = Duration::from_secs(2);

/// The sizes that are asked for, each with its newest frame.
#[derive(Default)]
pub(crate) struct Frames(Vec<Size>);

struct Size {
    size: (u32, u32),
    since: Instant,
    asked: Instant,
    newest: Option<(u64, Arc<Vec<u8>>)>,
    /// Earlier frames, written again once nobody reads them. Two are enough:
    /// a reader keeps one.
    spare: Vec<Arc<Vec<u8>>>,
}

impl Frames {
    /// The newest frame of `size` and its number, or how long it has been
    /// asked for in vain.
    pub(super) fn ask(&mut self, size: (u32, u32)) -> Result<(u64, Arc<Vec<u8>>), Duration> {
        let now = Instant::now();
        if self.get(size).is_none() {
            if self.0.len() == SIZES {
                let oldest = (0..SIZES).min_by_key(|&i| self.0[i].asked).unwrap_or(0);
                self.0.swap_remove(oldest);
            }
            self.0.push(Size { size, since: now, asked: now, newest: None, spare: Vec::new() });
        }
        let s = self.get(size).expect("just put there");
        s.asked = now;
        s.newest.clone().ok_or(now - s.since)
    }

    /// There is no picture any more.
    pub(super) fn clear(&mut self) {
        for s in &mut self.0 {
            s.newest = None;
        }
    }

    fn get(&mut self, size: (u32, u32)) -> Option<&mut Size> {
        self.0.iter_mut().find(|s| s.size == size)
    }

    /// A buffer for the next frame of `size`, which nobody else holds.
    fn buffer(&mut self, size: (u32, u32)) -> Arc<Vec<u8>> {
        let free = self.get(size).and_then(|s| {
            let i = s.spare.iter().position(|b| Arc::strong_count(b) == 1)?;
            Some(s.spare.swap_remove(i))
        });
        free.unwrap_or_default()
    }

    fn publish(&mut self, size: (u32, u32), number: u64, frame: Arc<Vec<u8>>) {
        // The size may be given up by now, and its buffers with it.
        if let Some(s) = self.get(size) {
            s.spare.extend(s.newest.replace((number, frame)).map(|(_, old)| old));
        }
    }
}

/// What a capture thread keeps from frame to frame.
#[derive(Default)]
struct Kept {
    pixels: Vec<u32>,
    plans: Vec<Plan>,
}

thread_local! {
    // It goes with the thread, as the camera does.
    static KEPT: RefCell<Kept> = Default::default();
}

/// Make a picture of 0xAARRGGBB pixels the newest frame, in every size asked
/// for. The number of pictures so far.
pub(super) fn publish(shared: &Mutex<Shared>, src: &[u32], w: u32, h: u32) -> u64 {
    KEPT.with_borrow_mut(|k| publish_with(&mut k.plans, shared, src, w, h))
}

/// The same for packed YUYV.
pub(super) fn publish_yuyv(shared: &Mutex<Shared>, yuyv: &[u8], bt709: bool, w: u32, h: u32) -> u64 {
    KEPT.with_borrow_mut(|k| {
        yuyv_to_argb(yuyv, bt709, &mut k.pixels);
        publish_with(&mut k.plans, shared, &k.pixels, w, h)
    })
}

fn publish_with(plans: &mut Vec<Plan>, shared: &Mutex<Shared>, src: &[u32], w: u32, h: u32) -> u64 {
    let mut sizes = [(0, 0); SIZES];
    let mut s = shared.lock();
    let from = (w as usize, h as usize);
    if w == 0 || h == 0 || src.len() < from.0 * from.1 {
        return s.frame_count;
    }
    s.frame_count += 1;
    let number = s.frame_count;
    let frames = s.whole.get_or_insert_default();
    frames.0.retain(|s| s.asked.elapsed() < WANTED);
    for (to, s) in sizes.iter_mut().zip(&frames.0) {
        *to = s.size;
    }
    drop(s);
    // The lock is not held while a frame is made: a guest's processor may
    // want it.
    for size in sizes.into_iter().filter(|s| *s != (0, 0)) {
        let mut frame = shared.lock().whole.get_or_insert_default().buffer(size);
        let to = (size.0 as usize, size.1 as usize);
        Plan::of(plans, from, to).draw(src, Arc::get_mut(&mut frame).expect("nobody else holds it"));
        shared.lock().whole.get_or_insert_default().publish(size, number, frame);
    }
    number
}

/// Packed YUYV to 0xAARRGGBB.
fn yuyv_to_argb(yuyv: &[u8], bt709: bool, out: &mut Vec<u32>) {
    // 16.16 fixed point, video range to full range.
    let (rv, gu, gv, bu) = if bt709 { (117489, 13975, 34925, 138438) } else { (104597, 25675, 53279, 132201) };
    out.clear();
    out.reserve(yuyv.len() / 2);
    for p in yuyv.chunks_exact(4) {
        let (u, v) = (p[1] as i32 - 128, p[3] as i32 - 128);
        let (r, g, b) = (rv * v, -gu * u - gv * v, bu * u);
        for y in [p[0], p[2]] {
            let y = 76309 * (y as i32 - 16) + (1 << 15);
            let c = |add: i32| ((y + add) >> 16).clamp(0, 255) as u32;
            out.push(0xff00_0000 | c(r) << 16 | c(g) << 8 | c(b));
        }
    }
}

/// How pictures of one size go into frames of another, worked out once.
struct Plan {
    from: (usize, usize),
    to: (usize, usize),
    /// The picture's place in the frame: x, y, width, height.
    at: (usize, usize, usize, usize),
    across: Vec<Span>,
    down: Vec<Span>,
    /// A row of the frame being added up, and the source's row that was last
    /// scaled across: two of the frame's can share it.
    sum: Vec<[u32; 3]>,
    line: Vec<[u32; 3]>,
}

/// What of the source a pixel is made of: the first pixel, and the weights of
/// it and of those after it, 256 in all.
type Span = (usize, Vec<u32>);

/// The spans of `to` pixels: down, the area each covers; up, between the two
/// nearest.
fn spans(from: usize, to: usize) -> Vec<Span> {
    let step = from as f64 / to as f64;
    (0..to).map(|i| {
        let (first, parts): (usize, Vec<f64>) = if step >= 1.0 {
            let (a, b) = (i as f64 * step, ((i + 1) as f64 * step).min(from as f64));
            let first = a as usize;
            let last = (b.ceil() as usize).clamp(first + 1, from);
            (first, (first..last).map(|x| (b.min(x as f64 + 1.0) - a.max(x as f64)) / step).collect())
        } else {
            let at = ((i as f64 + 0.5) * step - 0.5).clamp(0.0, (from - 1) as f64);
            let first = at as usize;
            let part = at - first as f64;
            if first + 1 < from { (first, vec![1.0 - part, part]) } else { (first, vec![1.0]) }
        };
        // The running total is rounded, not each weight: that would change
        // the brightness.
        let all: f64 = parts.iter().sum();
        let (mut sum, mut given) = (0.0, 0);
        let w = parts.iter().map(|p| {
            sum += p;
            let to = (sum / all * 256.0).round() as u32;
            to - std::mem::replace(&mut given, to)
        }).collect();
        (first, w)
    }).collect()
}

/// Where a `sw`x`sh` picture goes in a `w`x`h` frame, both of square pixels.
fn inside((sw, sh): (usize, usize), (w, h): (usize, usize)) -> (usize, usize, usize, usize) {
    let (pw, ph) = if sw * h >= sh * w { (w, (w * sh + sw / 2) / sw) } else { ((h * sw + sh / 2) / sh, h) };
    let (pw, ph) = (pw.clamp(1, w), ph.clamp(1, h));
    ((w - pw) / 2, (h - ph) / 2, pw, ph)
}

impl Plan {
    fn new(from: (usize, usize), to: (usize, usize)) -> Self {
        let at = inside(from, to);
        let row = vec![[0; 3]; at.2];
        Self { from, to, at, across: spans(from.0, at.2), down: spans(from.1, at.3), sum: row.clone(), line: row }
    }

    /// The plan for these sizes, a new one if `plans` has none.
    fn of(plans: &mut Vec<Plan>, from: (usize, usize), to: (usize, usize)) -> &mut Plan {
        let i = plans.iter().position(|p| (p.from, p.to) == (from, to)).unwrap_or_else(|| {
            if plans.len() == SIZES {
                plans.remove(0);
            }
            plans.push(Plan::new(from, to));
            plans.len() - 1
        });
        &mut plans[i]
    }

    /// `src` in a frame, black where it does not reach.
    fn draw(&mut self, src: &[u32], out: &mut Vec<u8>) {
        let (sw, w, (x, y, pw, ph)) = (self.from.0, self.to.0, self.at);
        let black = |b: &mut [u8]| b.as_chunks_mut().0.fill([0, 0, 0, 255]);
        out.resize(w * self.to.1 * 4, 0);
        black(&mut out[..y * w * 4]);
        black(&mut out[(y + ph) * w * 4..]);
        let (sum, line) = (&mut self.sum, &mut self.line);
        let mut have = usize::MAX;
        for ((first, weights), row) in self.down.iter().zip(out[y * w * 4..].chunks_exact_mut(w * 4)) {
            sum.fill([0; 3]);
            for (k, &wy) in weights.iter().enumerate() {
                if have != first + k {
                    have = first + k;
                    let from = &src[have * sw..][..sw];
                    for (to, (first, weights)) in line.iter_mut().zip(&self.across) {
                        let mut c = [0u32; 3];
                        for (p, w) in from[*first..].iter().zip(weights) {
                            c[0] += (p >> 16 & 255) * w;
                            c[1] += (p >> 8 & 255) * w;
                            c[2] += (p & 255) * w;
                        }
                        *to = c;
                    }
                }
                for (s, l) in sum.iter_mut().zip(line.iter()) {
                    for c in 0..3 {
                        s[c] += l[c] * wy;
                    }
                }
            }
            black(&mut row[..x * 4]);
            black(&mut row[(x + pw) * 4..]);
            for (to, s) in row[x * 4..].chunks_exact_mut(4).zip(sum.iter()) {
                *to.as_mut_array::<4>().expect("four") = [s[0], s[1], s[2], 255 << 16].map(|c| ((c + (1 << 15)) >> 16) as u8);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fit_into(src: &[u32], sw: usize, sh: usize, w: usize, h: usize) -> Vec<u8> {
        // What the frame before left behind must not show.
        let mut out = vec![0x5a; w * h * 4];
        Plan::new((sw, sh), (w, h)).draw(src, &mut out);
        out
    }

    #[test]
    fn a_picture_keeps_its_shape_colour_and_brightness() {
        // 1920x1080 fills 1024x576; every pixel stays what it is.
        let f = fit_into(&vec![0xff11_8bfe; 1920 * 1080], 1920, 1080, 1024, 576);
        assert_eq!(f.len(), 1024 * 576 * 4);
        assert!(f.chunks_exact(4).all(|p| p == [0x11, 0x8b, 0xfe, 255]));
        // A 4:3 one has bars at its sides, a small one is enlarged.
        let f = fit_into(&vec![0xffff_ffff; 320 * 240], 320, 240, 1024, 576);
        let row = &f[300 * 1024 * 4..][..1024 * 4];
        assert_eq!(row.chunks_exact(4).filter(|p| *p == [255; 4]).count(), 768);
        assert_eq!(row.chunks_exact(4).filter(|p| *p == [0, 0, 0, 255]).count(), 256);
        // A wide one has them above and below.
        let f = fit_into(&vec![0xffff_ffff; 200 * 50], 200, 50, 100, 100);
        let rows: Vec<bool> = f.chunks_exact(400).map(|r| r.chunks_exact(4).all(|p| *p == [255; 4])).collect();
        assert_eq!(rows.iter().filter(|r| **r).count(), 25);
        assert!(f.chunks_exact(4).all(|p| *p == [255; 4] || *p == [0, 0, 0, 255]));
    }

    #[test]
    fn half_the_size_is_the_mean_and_weights_are_whole() {
        let f = fit_into(&[0xff00_0000, 0xffff_ffff, 0xffff_ffff, 0xff00_0000], 2, 2, 1, 1);
        assert_eq!(f, [128, 128, 128, 255]);
        for (from, to) in [(1920, 1024), (1080, 576), (720, 1280), (3, 1000), (1000, 3), (1, 7)] {
            let s = spans(from, to);
            assert!(s.iter().all(|(first, w)| w.iter().sum::<u32>() == 256 && first + w.len() <= from), "{from} to {to}");
        }
    }

    #[test]
    fn yuyv_comes_back_as_its_colours() {
        let mut out = Vec::new();
        for (yuyv, rgb) in [([235, 128, 16, 128], [0xffff_ffffu32, 0xff00_0000]), ([82, 90, 82, 240], [0xffff_0000; 2])] {
            yuyv_to_argb(&yuyv, false, &mut out);
            for (got, want) in out.iter().zip(rgb) {
                let off = (0..4).map(|b| (got >> (b * 8) & 255).abs_diff(want >> (b * 8) & 255)).max().unwrap();
                assert!(off <= 2, "{got:08x} for {want:08x}");
            }
        }
        // BT.709's red has less luma.
        yuyv_to_argb(&[63, 102, 63, 240], true, &mut out);
        assert_eq!((out.len(), out[0] >> 16 & 255), (2, 255));
    }

    /// One camera's pictures in two sizes, with a reader that keeps a frame of
    /// each: three buffers a size go round.
    #[test]
    fn every_size_asked_for_is_made_in_buffers_that_go_round() {
        let shared = Mutex::new(Shared::empty(super::super::Fit::Letterbox));
        shared.lock().whole = Some(Frames::default());
        let ask = |size| shared.lock().whole.as_mut().unwrap().ask(size);
        let sizes = [(64, 64), (128, 72)];
        assert!(sizes.iter().all(|s| ask(*s).is_err()), "none before the first picture");
        let (mut held, mut used) = ([const { None }; 2], [const { Vec::new() }; 2]);
        for n in 1..=12u32 {
            assert_eq!(publish(&shared, &vec![0xff00_0000 | n; 32 * 18], 32, 18), n as u64);
            for (i, &size) in sizes.iter().enumerate() {
                let (number, frame) = ask(size).unwrap();
                assert_eq!((number, frame.len()), (n as u64, (size.0 * size.1 * 4) as usize));
                let middle = ((size.1 / 2 * size.0 + size.0 / 2) * 4) as usize;
                assert_eq!(frame[middle..][..4], [0, 0, n as u8, 255]);
                used[i].push(Arc::as_ptr(&frame));
                // The reader is slow: it takes every third.
                if n % 3 == 0 {
                    held[i] = Some(frame);
                }
            }
        }
        for u in &mut used {
            u.sort();
            u.dedup();
            assert_eq!(u.len(), 3);
        }
        // A fifth size takes the place of the one asked for longest ago.
        for w in [2, 4, 6] {
            let _ = ask((w, 2));
        }
        assert!(ask((128, 72)).is_ok());
        assert!(ask((64, 64)).is_err());
    }
}
