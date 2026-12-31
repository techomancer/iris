//! The images DIVO moves: how a field of digital video lies in memory.

use super::ctrl;
use crate::video_source::{Field, VideoStandard};

/// How the driver's controls and the packer's program lay an image out.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Format {
    pub width: usize,
    pub height: usize,
    /// Bytes from one line to the next.
    pub stride: usize,
    /// An image has both fields, their lines in turn. The driver gives the lines of one.
    pub frames: bool,
    pub space: Space,
    pub layout: Layout,
}

/// What the numbers of a pixel are.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Space {
    /// Red, green and blue, and whether black is 16.
    Rgb { video_levels: bool },
    /// Luma and colour difference, and whether black is 16.
    Yuv { video_levels: bool },
}

/// The order of a pixel's bytes in memory. In YUV, V is where red is, Y where
/// green is and U where blue is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Layout {
    /// U Y V Y, a byte each.
    Yuv422,
    /// V Y U Y.
    Yuv422Reversed,
    /// The same, each in the top of 16 bits.
    Yuv422In16,
    /// R G B.
    Rgb,
    /// B G R.
    Bgr,
    /// R G B A.
    Rgba,
    /// A B G R.
    Abgr,
}

/// What `tools/irix/divo/setup.sh` writes as a packer: this, and a number.
const OWN: &[u8] = b"IRIS";

/// The programs IRIX brings that put 8-bit pixels out, by their FNV-1a hash.
const KNOWN: [(u32, Layout); 12] = [
    (0x93a5_77cb, Layout::Rgba),
    (0xb231_761f, Layout::Rgba),
    (0xaff8_8fbf, Layout::Rgba),
    (0xc45e_4104, Layout::Rgba),
    (0x8d16_4835, Layout::Rgb),
    (0xb084_1013, Layout::Rgb),
    (0x7a77_3c11, Layout::Abgr),
    (0x5a38_bd39, Layout::Abgr),
    (0x08fe_834b, Layout::Abgr),
    (0xe96e_97bc, Layout::Abgr),
    (0xbecc_c865, Layout::Bgr),
    (0xd5b9_7567, Layout::Bgr),
];

/// The layout a packer's program is for, if it is one of these.
fn packer_layout(program: &[u8]) -> Option<Layout> {
    if let Some(n) = program.strip_prefix(OWN) {
        return Some(match n.first()? {
            1 => Layout::Yuv422Reversed,
            2 => Layout::Yuv422,
            3 => Layout::Rgb,
            4 => Layout::Bgr,
            5 | 7 => Layout::Rgba,
            6 => Layout::Abgr,
            _ => return None,
        });
    }
    let hash = program.iter().fold(0x811c_9dc5, |h: u32, &b| (h ^ b as u32).wrapping_mul(0x0100_0193));
    KNOWN.iter().find(|k| k.0 == hash).map(|k| k.1)
}

/// The longest line and most lines a driver may ask for, against a wrong one.
const MOST: usize = 4096;

impl Format {
    pub fn of(controls: &[u64; ctrl::COUNT], packer: &[u8]) -> Self {
        // The driver leaves what was on its stack in the bits above.
        let value = |n: usize| controls[n] as usize & 0xffff;
        let size = |n: usize| value(n).min(MOST);
        let frames = value(ctrl::CAPTURE_TYPE) == 1;
        let (width, height) = (size(ctrl::WIDTH), size(ctrl::HEIGHT) * if frames { 2 } else { 1 });
        let stride = value(ctrl::WORDS_PER_LINE).min(2 * MOST) * 4;
        let space = match value(ctrl::COLOR_SPACE) {
            1 => Space::Rgb { video_levels: false },
            3 => Space::Rgb { video_levels: true },
            4 => Space::Yuv { video_levels: false },
            _ => Space::Yuv { video_levels: true },
        };
        let guess = || match stride / width.max(1) {
            0..=2 => Layout::Yuv422,
            3 => Layout::Rgb,
            _ if matches!(space, Space::Rgb { .. }) => Layout::Rgba,
            _ => Layout::Yuv422In16,
        };
        let layout = packer_layout(packer).unwrap_or_else(guess);
        Format { width, height, stride, frames, space, layout }
    }
}

fn level(v: i32) -> u8 {
    (v >> 8).clamp(0, 255) as u8
}

/// Studio-level Y, U, V to the space's three numbers, in the order R, G, B or V, Y, U.
fn from_video(space: Space, [y, u, v]: [u8; 3]) -> [u8; 3] {
    let (l, cb, cr) = (298 * (y as i32 - 16) + 128, u as i32 - 128, v as i32 - 128);
    match space {
        Space::Yuv { video_levels: true } => [v, y, u],
        Space::Yuv { video_levels: false } => [level(291 * cr + 0x8080), level(l), level(291 * cb + 0x8080)],
        Space::Rgb { video_levels } => {
            let rgb = [level(l + 409 * cr), level(l - 100 * cb - 208 * cr), level(l + 516 * cb)];
            if video_levels { rgb.map(|c| (16 + c as u32 * 219 / 255) as u8) } else { rgb }
        }
    }
}

/// The reverse, to what a display shows.
fn to_shown(space: Space, [a, b, c]: [u8; 3]) -> u32 {
    let [r, g, b] = match space {
        Space::Rgb { video_levels: false } => [a, b, c],
        Space::Rgb { video_levels: true } => [a, b, c].map(|c| level(298 * (c as i32 - 16) + 128)),
        Space::Yuv { video_levels } => {
            let (cr, cb) = (a as i32 - 128, c as i32 - 128);
            if video_levels {
                let l = 298 * (b as i32 - 16) + 128;
                [level(l + 409 * cr), level(l - 100 * cb - 208 * cr), level(l + 516 * cb)]
            } else {
                let l = ((b as i32) << 8) + 128;
                [level(l + 359 * cr), level(l - 88 * cb - 183 * cr), level(l + 454 * cb)]
            }
        }
    };
    u32::from_le_bytes([r, g, b, 0xff])
}

/// An image on its way, and the picture at the output.
#[derive(Default)]
pub struct Frame {
    pub bytes: Vec<u8>,
    /// Its first field has come.
    pub began: bool,
    /// The output, two fields woven, as 0xAABBGGRR pixels.
    pub pixels: Vec<u32>,
    pub width: usize,
    pub height: usize,
}

impl Frame {
    /// Make room for an image.
    pub fn begin(&mut self, f: &Format) {
        self.bytes.clear();
        self.bytes.resize(f.stride * f.height, 0);
        self.began = true;
    }

    /// Put a field from the input in the image.
    pub fn pack(&mut self, field: &Field, second: bool, f: &Format) {
        let (from_width, from_height) = (field.width as usize, field.height as usize);
        if f.stride == 0 || f.width == 0 || from_width == 0 {
            return;
        }
        let (skip, step) = if f.frames { (second as usize, 2) } else { (0, 1) };
        let lines = self.bytes.chunks_exact_mut(f.stride).skip(skip).step_by(step);
        for (line, from) in lines.zip(field.pixels.chunks_exact(from_width * 2)).take(from_height) {
            let yuv = |x: usize| {
                let x = x * from_width / f.width;
                let pair = 4 * (x / 2);
                [from[2 * x + 1], from[pair], from[pair + 2]]
            };
            let put = |x: usize| from_video(f.space, yuv(x));
            match f.layout {
                Layout::Yuv422 => for (n, p) in line.as_chunks_mut::<4>().0.iter_mut().enumerate().take(f.width / 2) {
                    let ([v, y0, u], [_, y1, _]) = (put(2 * n), put(2 * n + 1));
                    *p = [u, y0, v, y1];
                },
                Layout::Yuv422Reversed => for (n, p) in line.as_chunks_mut::<4>().0.iter_mut().enumerate().take(f.width / 2) {
                    let ([v, y0, u], [_, y1, _]) = (put(2 * n), put(2 * n + 1));
                    *p = [v, y0, u, y1];
                },
                Layout::Yuv422In16 => for (n, p) in line.as_chunks_mut::<8>().0.iter_mut().enumerate().take(f.width / 2) {
                    let ([v, y0, u], [_, y1, _]) = (put(2 * n), put(2 * n + 1));
                    *p = [u, 0, y0, 0, v, 0, y1, 0];
                },
                Layout::Rgb => for (x, p) in line.as_chunks_mut::<3>().0.iter_mut().enumerate().take(f.width) {
                    *p = put(x);
                },
                Layout::Bgr => for (x, p) in line.as_chunks_mut::<3>().0.iter_mut().enumerate().take(f.width) {
                    let [r, g, b] = put(x);
                    *p = [b, g, r];
                },
                Layout::Rgba => for (x, p) in line.as_chunks_mut::<4>().0.iter_mut().enumerate().take(f.width) {
                    let [r, g, b] = put(x);
                    *p = [r, g, b, 0xff];
                },
                Layout::Abgr => for (x, p) in line.as_chunks_mut::<4>().0.iter_mut().enumerate().take(f.width) {
                    let [r, g, b] = put(x);
                    *p = [0xff, b, g, r];
                },
            }
        }
    }

    /// Show the image, all of it or one field, at the output.
    pub fn show(&mut self, second: bool, f: &Format, standard: VideoStandard) {
        let height = standard.field_size().1 as usize * 2;
        if f.stride == 0 || f.width == 0 {
            return;
        }
        if (self.width, self.height) != (f.width, height) {
            (self.width, self.height) = (f.width, height);
            self.pixels = vec![0xff00_0000; f.width * height];
        }
        let (skip, step) = if f.frames { (0, 1) } else { (second as usize, 2) };
        let rows = self.pixels.chunks_exact_mut(f.width).skip(skip).step_by(step);
        for (row, line) in rows.zip(self.bytes.chunks_exact(f.stride)) {
            let shown = |p: [u8; 3]| to_shown(f.space, p);
            match f.layout {
                Layout::Yuv422 => for (to, &[u, y0, v, y1]) in row.as_chunks_mut::<2>().0.iter_mut().zip(line.as_chunks().0) {
                    *to = [shown([v, y0, u]), shown([v, y1, u])];
                },
                Layout::Yuv422Reversed => for (to, &[v, y0, u, y1]) in row.as_chunks_mut::<2>().0.iter_mut().zip(line.as_chunks().0) {
                    *to = [shown([v, y0, u]), shown([v, y1, u])];
                },
                Layout::Yuv422In16 => for (to, &[u, _, y0, _, v, _, y1, _]) in row.as_chunks_mut::<2>().0.iter_mut().zip(line.as_chunks().0) {
                    *to = [shown([v, y0, u]), shown([v, y1, u])];
                },
                Layout::Rgb => row.iter_mut().zip(line.as_chunks().0).for_each(|(to, &p)| *to = shown(p)),
                Layout::Bgr => row.iter_mut().zip(line.as_chunks().0).for_each(|(to, &[b, g, r])| *to = shown([r, g, b])),
                Layout::Rgba => row.iter_mut().zip(line.as_chunks().0).for_each(|(to, &[r, g, b, _])| *to = shown([r, g, b])),
                Layout::Abgr => row.iter_mut().zip(line.as_chunks().0).for_each(|(to, &[_, b, g, r])| *to = shown([r, g, b])),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_controls_low_bits_count() {
        let mut clean = [0; ctrl::COUNT];
        for (n, v) in [(ctrl::WIDTH, 720), (ctrl::HEIGHT, 243), (ctrl::WORDS_PER_LINE, 540), (ctrl::CAPTURE_TYPE, 1), (ctrl::COLOR_SPACE, 1)] {
            clean[n] = v;
        }
        let f = Format::of(&clean, &[]);
        assert_eq!((f.frames, f.height), (true, 486));
        assert_eq!(Format::of(&clean.map(|v| v | 0x8028_0fb5_0000), &[]), f);
    }

    #[test]
    fn every_layout_comes_back_as_it_went() {
        let pixels: Vec<u8> = (0..360 * 243).flat_map(|i| [118, 60 + (i % 120) as u8, 140, 60 + (i % 110) as u8]).collect();
        let field = Field { parity: crate::video_source::FieldParity::Even, width: 720, height: 243, pixels: pixels.into() };
        let mut first = None;
        for n in 1..=7u8 {
            let mut packer = OWN.to_vec();
            packer.push(n);
            let mut controls = [0; ctrl::COUNT];
            controls[ctrl::WIDTH] = 720;
            controls[ctrl::HEIGHT] = 243;
            controls[ctrl::WORDS_PER_LINE] = if n < 3 { 360 } else if n < 5 { 540 } else { 720 };
            controls[ctrl::COLOR_SPACE] = if n < 3 { 0 } else { 1 };
            let f = Format::of(&controls, &packer);
            let mut frame = Frame::default();
            frame.begin(&f);
            frame.pack(&field, false, &f);
            frame.show(false, &f, VideoStandard::Ntsc);
            let first = first.get_or_insert_with(|| frame.pixels.clone());
            let off = |a: u32, b: u32| a.to_le_bytes().iter().zip(b.to_le_bytes()).map(|(a, b)| a.abs_diff(b)).max().unwrap();
            assert!(frame.pixels.iter().zip(first.iter()).all(|(&a, &b)| off(a, b) < 4), "{:?}", f.layout);
        }
    }
}
