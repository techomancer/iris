//! Whole frames for programs in the guest that take the host's video directly
//! (`host_video`), with no broadcast standard between: square pixels, every
//! line, R, G, B, A bytes.

use std::sync::Arc;

use parking_lot::Mutex;

use super::Shared;

/// Packed YUYV to 0xAARRGGBB.
pub(super) fn yuyv_to_argb(yuyv: &[u8], bt709: bool) -> Vec<u32> {
    // 16.16 fixed point, video range to full range.
    let (rv, gu, gv, bu) = if bt709 { (117489, 13975, 34925, 138438) } else { (104597, 25675, 53279, 132201) };
    let mut out = Vec::with_capacity(yuyv.len() / 2);
    for p in yuyv.chunks_exact(4) {
        let (u, v) = (p[1] as i32 - 128, p[3] as i32 - 128);
        let (r, g, b) = (rv * v, -gu * u - gv * v, bu * u);
        for y in [p[0], p[2]] {
            let y = 76309 * (y as i32 - 16) + (1 << 15);
            let c = |add: i32| ((y + add) >> 16).clamp(0, 255) as u32;
            out.push(0xff00_0000 | c(r) << 16 | c(g) << 8 | c(b));
        }
    }
    out
}

/// What of the source each of `to` pixels is made of: the first pixel, and
/// the weights of it and those after it, 256 in all. Down, the area it covers;
/// up, between the two nearest.
fn spans(from: usize, to: usize) -> Vec<(usize, Vec<u32>)> {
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
fn inside(sw: usize, sh: usize, w: usize, h: usize) -> (usize, usize, usize, usize) {
    let (pw, ph) = if sw * h >= sh * w { (w, (w * sh + sw / 2) / sw) } else { ((h * sw + sh / 2) / sh, h) };
    let (pw, ph) = (pw.clamp(1, w), ph.clamp(1, h));
    ((w - pw) / 2, (h - ph) / 2, pw, ph)
}

/// `src` in a `w`x`h` frame, black where it does not reach.
fn fit_into(src: &[u32], sw: usize, sh: usize, w: usize, h: usize) -> Vec<u8> {
    let mut out = [0, 0, 0, 255].repeat(w * h);
    let (x, y, pw, ph) = inside(sw, sh, w, h);
    let (across, down) = (spans(sw, pw), spans(sh, ph));
    let mut sum = vec![[0u32; 3]; pw];
    // The source line last scaled across, as two of the frame's can share one.
    let mut line = vec![[0u32; 3]; pw];
    let mut have = usize::MAX;
    for (j, (first, weights)) in down.iter().enumerate() {
        sum.fill([0; 3]);
        for (k, &wy) in weights.iter().enumerate() {
            if have != first + k {
                have = first + k;
                let row = &src[have * sw..][..sw];
                for (to, (first, weights)) in line.iter_mut().zip(&across) {
                    let mut c = [0u32; 3];
                    for (p, w) in row[*first..].iter().zip(weights) {
                        c[0] += (p >> 16 & 255) * w;
                        c[1] += (p >> 8 & 255) * w;
                        c[2] += (p & 255) * w;
                    }
                    *to = c;
                }
            }
            for (s, l) in sum.iter_mut().zip(&line) {
                for c in 0..3 {
                    s[c] += l[c] * wy;
                }
            }
        }
        for (to, s) in out[((y + j) * w + x) * 4..][..pw * 4].chunks_exact_mut(4).zip(&sum) {
            for c in 0..3 {
                to[c] = ((s[c] + (1 << 15)) >> 16) as u8;
            }
        }
    }
    out
}

/// Fit a picture into the frame and make it the newest.
pub(super) fn publish(shared: &Mutex<Shared>, src: &[u32], sw: u32, sh: u32, w: u32, h: u32) -> u64 {
    if sw == 0 || sh == 0 || src.len() < sw as usize * sh as usize {
        return shared.lock().frame_count;
    }
    let frame = Arc::new(fit_into(src, sw as usize, sh as usize, w as usize, h as usize));
    let mut s = shared.lock();
    s.whole = Some(frame);
    s.frame_count += 1;
    s.frame_count
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_picture_keeps_its_shape_colour_and_brightness() {
        // 1920x1080 fills 1024x576; every pixel stays what it is.
        let f = fit_into(&vec![0xff11_8bfe; 1920 * 1080], 1920, 1080, 1024, 576);
        assert_eq!(f.len(), 1024 * 576 * 4);
        assert!(f.chunks_exact(4).all(|p| p == [0x11, 0x8b, 0xfe, 255]));
        // A 4:3 one has bars at its sides, a small one is enlarged.
        let f = fit_into(&vec![0xffff_ffff; 320 * 240], 320, 240, 1024, 576);
        let row = &f[300 * 1024 * 4..][..1024 * 4];
        assert_eq!(row.chunks_exact(4).filter(|p| p[0] == 255).count(), 768);
        assert_eq!((row[0], row[3], row[512 * 4]), (0, 255, 255));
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
        for (yuyv, rgb) in [([235, 128, 16, 128], [0xffff_ffffu32, 0xff00_0000]), ([82, 90, 82, 240], [0xffff_0000; 2])] {
            for (got, want) in yuyv_to_argb(&yuyv, false).iter().zip(rgb) {
                let off = (0..4).map(|b| (got >> (b * 8) & 255).abs_diff(want >> (b * 8) & 255)).max().unwrap();
                assert!(off <= 2, "{got:08x} for {want:08x}");
            }
        }
        // BT.709's red has less luma.
        assert_eq!(yuyv_to_argb(&[63, 102, 63, 240], true)[0] >> 16 & 255, 255);
    }
}
