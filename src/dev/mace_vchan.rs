//! One of MACE's three video DMA channels: its registers, what a field's
//! start and end do to them, and the way from a field to memory.
//!
//! The register layout is the MACE specification's (section 2.3); what IRIX's
//! `mvp` driver relies on beyond it is in
//! `clanker/devices/o2-mace-video-av1.md`.
//!
//! The chip's filters are approximated: every resize averages what each
//! output sample covers. Sizes come out as the chip's do. Of a mipmap only
//! the first level is written.

use crate::dev::crime_mem::RamWindow;
use crate::snapshot::{field_u64, field_u64s, StateTable};
use crate::video_source::{Field, VideoStandard};

/// Register offsets.
pub mod reg {
    pub const CONTROL: u32 = 0x00;
    pub const STATUS: u32 = 0x08;
    pub const CONFIG: u32 = 0x10;
    pub const NEXT_DESC: u32 = 0x18;
    pub const FIELD_OFFSET: u32 = 0x20;
    /// Input: bytes in a line. Output: the field's size.
    pub const LINE_WIDTH: u32 = 0x28;
    /// Input: the odd field's clipping; the even field's is 0x18 on.
    pub const HCLIP: u32 = 0x30;
    pub const VCLIP: u32 = 0x38;
    pub const ALPHA: u32 = 0x40;
    pub const EVEN: u32 = 0x18;
    /// Output channel only: the board's port multiplexers and MACE's revision.
    pub const HARDWARE: u32 = 0x58;
    pub const DESCRIPTORS: u32 = 0x80;
    pub const END: u32 = 0xc0;
}

/// Bits of CONTROL (as enables) and STATUS (as events).
pub mod event {
    pub const DMA: u64 = 1 << 0;
    pub const VSYNC: u64 = 1 << 1;
    pub const DMA_DONE: u64 = 1 << 2;
    pub const BUFFER_OVERFLOW: u64 = 1 << 4;
    /// What a read of STATUS clears and CONTROL enables.
    pub const ALL: u64 = 0x3fe;
    /// STATUS only: there is a signal.
    pub const SYNC: u64 = 1 << 10;
}

const DESC_VALID: u64 = 1 << 2;
pub const TILE_WIDTH: usize = 512;
const TILE_LINES: usize = 128;
const PAGE: usize = 0x1_0000;
/// The page number in a page list entry; bit 15 is a valid flag.
const PAGE_NUMBER: u16 = 0x7fff;

/// A field on its way to memory: the double-buffered registers and the page
/// list as they stood when it began.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transfer {
    pub config: u64,
    offset: usize,
    line_width: usize,
    hclip: u64,
    vclip: u64,
    alpha: u8,
    pages: [u16; 32],
    even: bool,
}

/// The double-buffered registers' other half: the buffer for the next field
/// of its kind. NEXT_DESC with its valid bit set moves here, and the bit
/// clears, once this is empty and no field is being moved; so a guest that has
/// just enabled DMA can queue two buffers at once, as IRIX does.
#[derive(Clone, Copy)]
struct Queued {
    next: u64,
    offset: u64,
    line_width: u64,
}

pub struct Channel {
    regs: [u64; (reg::END / 8) as usize],
    /// Memory to video: fields are timed and their buffers consumed, and
    /// nothing is made of the pixels.
    output: bool,
    queued: Option<Queued>,
    moving: Option<Transfer>,
    /// The last field was an even one.
    even: bool,
    /// The timer block's register for the channel: the last field's number in
    /// the upper half (odd fields even numbers), and when it began.
    ust: u32,
    msc: u32,
}

impl Channel {
    pub fn new(output: bool) -> Self {
        Self { regs: [0; (reg::END / 8) as usize], output, queued: None, moving: None, even: true, ust: 0, msc: 1 }
    }

    pub fn get(&self, off: u32) -> u64 {
        self.regs[(off / 8) as usize]
    }

    /// A read as the guest makes it; `signal` is whether the channel's source
    /// has one.
    pub fn read(&mut self, off: u32, signal: bool) -> u64 {
        if off != reg::STATUS {
            return self.get(off);
        }
        let latched = std::mem::take(&mut self.regs[(reg::STATUS / 8) as usize]);
        latched | if self.moving.is_some() { event::DMA } else { 0 } | if signal { event::SYNC } else { 0 }
    }

    /// Whether the write stopped a field that was being moved.
    pub fn write(&mut self, off: u32, val: u64) -> bool {
        if off == reg::STATUS {
            return false;
        }
        self.regs[(off / 8) as usize] = val;
        if self.get(reg::CONTROL) & event::DMA == 0 {
            self.queued = None;
            return self.moving.take().is_some();
        }
        if matches!(off, reg::CONTROL | reg::NEXT_DESC) {
            self.queue();
        }
        false
    }

    fn queue(&mut self) {
        let next = self.get(reg::NEXT_DESC);
        if next & DESC_VALID != 0 && self.queued.is_none() && self.moving.is_none() {
            self.regs[(reg::NEXT_DESC / 8) as usize] = next & !DESC_VALID;
            self.queued = Some(Queued { next, offset: self.get(reg::FIELD_OFFSET), line_width: self.get(reg::LINE_WIDTH) });
        }
    }

    pub fn msc_ust(&self) -> u64 {
        (self.msc as u64) << 32 | self.ust as u64
    }

    pub fn set_msc_ust(&mut self, v: u64) {
        (self.msc, self.ust) = ((v >> 32) as u32, v as u32);
    }

    pub fn interrupting(&self) -> bool {
        self.get(reg::STATUS) & self.get(reg::CONTROL) & event::ALL != 0
    }

    /// Enabled, and with something to do at a field.
    pub fn in_use(&self) -> bool {
        self.get(reg::CONFIG) & 1 != 0 && self.get(reg::CONTROL) & (event::DMA | event::VSYNC) != 0
    }

    /// The guest has a field's interrupt still to take.
    pub fn waiting(&self) -> bool {
        self.get(reg::STATUS) & self.get(reg::CONTROL) & event::VSYNC != 0
    }

    pub fn moving(&self) -> Option<Transfer> {
        self.moving
    }

    fn event(&mut self, bits: u64) {
        self.regs[(reg::STATUS / 8) as usize] |= bits;
    }

    /// A field begins at `ust`. `pages` reads a page list.
    pub fn begin(&mut self, even: bool, ust: u32, pages: impl FnOnce(u32) -> [u16; 32]) {
        // Odd and even fields by turns, whatever was missed; and a guest held
        // up by its host sees the signal wait, not a lost field.
        if self.waiting() || self.moving.is_some() || self.even == even {
            return;
        }
        self.even = even;
        self.ust = ust;
        self.msc = self.msc.wrapping_add(1);
        if self.msc & 1 != even as u32 {
            self.msc = self.msc.wrapping_add(1);
        }
        self.event(event::VSYNC);
        let Some(Queued { next, offset, line_width }) = self.queued else { return };
        let wanted = match (self.output, next & 3) {
            (true, n) => n & 1 == even as u64,
            (false, 0 | 1) => true,
            (false, n) => n & 1 == even as u64,
        };
        if !wanted {
            return;
        }
        self.queued = None;
        let pages = pages(next as u32 & !0x3f);
        for (r, p) in self.regs[(reg::DESCRIPTORS / 8) as usize..].iter_mut().zip(pages.chunks_exact(4)) {
            *r = p.iter().fold(0, |v, &p| v << 16 | p as u64);
        }
        let side = if even { reg::EVEN } else { 0 };
        self.moving = Some(Transfer {
            config: self.get(reg::CONFIG),
            offset: offset as usize & 0xfff8,
            line_width: line_width as usize & 0xff8,
            hclip: self.get(reg::HCLIP + side),
            vclip: self.get(reg::VCLIP + side),
            alpha: self.get(reg::ALPHA + side) as u8,
            pages,
            even,
        });
    }

    /// The field being moved, if there is one, is done; `overflow`: it did
    /// not fit its pages.
    pub fn finish(&mut self, overflow: bool) {
        if self.moving.take().is_some() {
            self.event(event::DMA_DONE | if overflow { event::BUFFER_OVERFLOW } else { 0 });
            self.queue();
        }
    }

    pub fn save(&self) -> toml::Value {
        let mut t = StateTable::new();
        t.u64s("regs", &self.regs).u64("msc_ust", self.msc_ust()).bool("even", self.even);
        if let Some(q) = self.queued {
            t.u64s("queued", &[q.next, q.offset, q.line_width]);
        }
        t.build()
    }

    /// A machine is saved stopped, with no field under way.
    pub fn load(&mut self, v: &toml::Value) -> Result<(), String> {
        self.regs = field_u64s(v, "regs")?;
        self.set_msc_ust(field_u64(v, "msc_ust")?);
        self.even = crate::snapshot::field_bool(v, "even")?;
        self.queued = match v.get("queued") {
            Some(_) => {
                let [next, offset, line_width] = field_u64s(v, "queued")?;
                Some(Queued { next, offset, line_width })
            }
            None => None,
        };
        self.moving = None;
        Ok(())
    }
}

/// Samples and lines before the picture: from the end of the last line's
/// active part, and from each field's start as IRIX sets the channel's
/// start-of-field count (odd, then even).
fn blanking(standard: VideoStandard) -> (i32, [i32; 2]) {
    match standard {
        VideoStandard::Ntsc => (138, [17, 16]),
        VideoStandard::Pal => (144, [22, 23]),
    }
}

fn bits(r: u64, at: u32, n: u32) -> i32 {
    (r >> at & ((1 << n) - 1)) as i32
}

/// How many samples the down-scaler makes of `n` at ratio `r`/256.
fn scaled(n: i32, r: i32) -> i32 {
    if n < 2 { n } else { (r / 2 + (n - 2) * r) / 256 + 1 }
}

/// For each output sample, the first input sample it covers and how much of
/// each from there on, in 1/256.
#[derive(Default)]
struct Cover {
    key: (i32, i32, i32),
    spans: Vec<(i32, usize, usize)>,
    weights: Vec<u32>,
}

impl Cover {
    /// `out` samples from `n` starting at `from`.
    fn set(&mut self, from: i32, n: i32, out: i32) {
        if self.key == (from, n, out) {
            return;
        }
        self.key = (from, n, out);
        self.spans.clear();
        self.weights.clear();
        let (n, total) = (n as i64, out as i64);
        for i in 0..total {
            let (a, b) = (i * n, (i + 1) * n);
            let (first, last) = (a / total, (b - 1) / total);
            let at = self.weights.len();
            let mut left = 256;
            for k in first..=last {
                let part = (b.min((k + 1) * total) - a.max(k * total)) * 256 / n;
                let w = if k == last { left } else { part };
                left -= w;
                self.weights.push(w as u32);
            }
            self.spans.push((from + first as i32, at, self.weights.len()));
        }
    }

    fn sample(&self, i: usize, get: impl Fn(i32) -> u32) -> u8 {
        let (first, a, b) = self.spans[i];
        let sum: u32 = self.weights[a..b].iter().enumerate().map(|(k, w)| w * get(first + k as i32)).sum();
        (sum + 128 >> 8) as u8
    }
}

/// What a transfer works in, kept by the video thread so that moving a field
/// allocates nothing once the first has grown it.
#[derive(Default)]
pub struct Scratch {
    luma: Cover,
    chroma: Cover,
    lines: Cover,
    /// Lines of the output's width, U Y V Y.
    rows: Vec<u8>,
    row: Vec<u8>,
    bytes: Vec<u8>,
}

/// Black in U Y V Y.
const BLACK: [u8; 4] = [128, 16, 128, 16];

/// The chip's YUV to RGB (section 2.2.2.5.2.2).
fn to_rgb(y: u8, u: u8, v: u8) -> [u8; 3] {
    let (y, u, v) = (y as i32, u as i32, v as i32);
    [1192 * y + 1634 * v - 227_712, 1192 * y - 832 * v - 401 * u + 139_264, 1192 * y + 2066 * u - 283_008].map(|c| (c >> 10).clamp(0, 255) as u8)
}

const DITHER: [[i32; 4]; 4] = [[12, 7, 11, 0], [10, 1, 13, 6], [5, 14, 2, 9], [3, 8, 4, 15]];

/// An 8-bit component in five, rounded up where what is lost passes the
/// matrix's value.
fn to_5(c: u8, threshold: Option<i32>) -> u16 {
    let Some(threshold) = threshold else { return c as u16 >> 3 };
    let v = c as i32 * 31 * 16 / 255;
    ((v >> 4) + (v & 15 > threshold) as i32) as u16
}

impl Transfer {
    fn format(&self) -> i32 {
        bits(self.config, 10, 3)
    }

    /// The size of the picture in memory.
    pub fn size(&self) -> (i32, i32) {
        let taken = bits(self.hclip, 10, 10) - bits(self.hclip, 0, 10) + 1;
        let square = match bits(self.hclip, 39, 2) {
            0 => taken,
            3 => taken / 2,
            _ => bits(self.hclip, 20, 10) + 1,
        };
        let pairs = square / 2;
        let width = 2 * if self.hclip >> 38 & 1 != 0 { scaled(pairs, bits(self.hclip, 30, 8)) } else { pairs };
        let lines = bits(self.vclip, 20, 10) - bits(self.vclip, 0, 10) + 1;
        (width, if self.vclip >> 38 & 1 != 0 { scaled(lines, bits(self.vclip, 30, 8)) } else { lines })
    }

    /// Move `field` to memory. False: it did not fit.
    pub fn run(&self, field: &Field, standard: VideoStandard, ram: &mut RamWindow, s: &mut Scratch) -> bool {
        let (width, height) = self.size();
        let taken = bits(self.hclip, 10, 10) - bits(self.hclip, 0, 10) + 1;
        // The square-pixel filter has a width of its own, whatever is taken.
        if width <= 0 || height <= 0 || taken < 2 {
            return true;
        }
        let (blank, first) = blanking(standard);
        let left = bits(self.hclip, 0, 10) + 2 - blank;
        let (vstart, vend) = (bits(self.vclip, 0, 10), bits(self.vclip, 20, 10));
        let top = first[self.even as usize];
        // Padding is asked for by an end past the start.
        let black_to = bits(self.vclip, 10, 10);
        s.luma.set(left, taken, width);
        s.chroma.set(left.div_euclid(2), taken / 2, width / 2);
        s.lines.set(vstart, vend - vstart + 1, height);

        // Across, for the lines taken; then down.
        let stride = width as usize * 2;
        let taken_lines = (vend - vstart + 1) as usize;
        s.rows.clear();
        s.rows.resize(taken_lines * stride, 0);
        for (n, row) in s.rows.chunks_exact_mut(stride).enumerate() {
            let line = vstart + n as i32;
            let y = line - top;
            if y < 0 || y >= field.height as i32 || (black_to > vstart && line < black_to) {
                row.chunks_exact_mut(4).for_each(|p| p.copy_from_slice(&BLACK));
                continue;
            }
            let from = &field.pixels[(y as u32 * field.width * 2) as usize..][..field.width as usize * 2];
            let w = field.width as i32;
            let luma = |x: i32| if (0..w).contains(&x) { from[x as usize * 2 + 1] as u32 } else { 16 };
            let chroma = |x: i32, c: usize| if (0..w / 2).contains(&x) { from[x as usize * 4 + c] as u32 } else { 128 };
            for (i, p) in row.chunks_exact_mut(4).enumerate() {
                p[0] = s.chroma.sample(i, |x| chroma(x, 0));
                p[1] = s.luma.sample(2 * i, luma);
                p[2] = s.chroma.sample(i, |x| chroma(x, 2));
                p[3] = s.luma.sample(2 * i + 1, luma);
            }
        }
        let interleaved = self.config >> 16 & 1 != 0;
        let mut out = Buffer { pages: &self.pages, tiled: bits(self.config, 14, 2) != 0, interleaved, line_width: self.line_width, at: self.offset };
        for y in 0..height as usize {
            let (a, b) = (s.lines.spans[y].1, s.lines.spans[y].2);
            if b - a == 1 {
                let n = (s.lines.spans[y].0 - vstart) as usize;
                s.row.clear();
                s.row.extend_from_slice(&s.rows[n * stride..][..stride]);
            } else {
                s.row.clear();
                s.row.extend((0..stride).map(|x| s.lines.sample(y, |line| s.rows[(line - vstart) as usize * stride + x] as u32)));
            }
            self.pack(&s.row, y, &mut s.bytes);
            if !out.line(y, &s.bytes, ram) {
                return false;
            }
        }
        true
    }

    /// A line as its format has it in memory.
    fn pack(&self, row: &[u8], y: usize, out: &mut Vec<u8>) {
        out.clear();
        let format = self.format();
        match format {
            2 => return out.extend_from_slice(row),
            3 => return out.extend(row.iter().flat_map(|&c| [c, 0])),
            5 => return out.extend(row.chunks_exact(4).flat_map(|p| [p[2], p[1], p[0], self.alpha, p[2], p[3], p[0], self.alpha])),
            _ => {}
        }
        let dither = self.config >> 13 & 1 != 0;
        let pairs = row.len() / 4;
        for i in 0..row.len() / 2 {
            let p = &row[i / 2 * 4..][..4];
            // The chroma of an odd sample is the mean of its neighbours'.
            let (u, v) = match i & 1 != 0 && i / 2 + 1 < pairs {
                true => ((p[0] as u16 + row[i / 2 * 4 + 4] as u16 >> 1) as u8, (p[2] as u16 + row[i / 2 * 4 + 6] as u16 >> 1) as u8),
                false => (p[0], p[2]),
            };
            let [r, g, b] = to_rgb(p[1 + (i & 1) * 2], u, v);
            match format {
                1 => {
                    let t = dither.then(|| DITHER[y & 3][i & 3]);
                    out.extend(((self.alpha as u16 >> 7) << 15 | to_5(r, t) << 10 | to_5(g, t) << 5 | to_5(b, t)).to_be_bytes());
                }
                4 => out.extend([self.alpha, b, g, r]),
                _ => out.extend([r, g, b, self.alpha]),
            }
        }
    }
}

/// The memory a page list names, a line at a time.
struct Buffer<'a> {
    pages: &'a [u16; 32],
    tiled: bool,
    interleaved: bool,
    line_width: usize,
    at: usize,
}

impl Buffer<'_> {
    /// Line `y` of the field. False: there is no page for it.
    fn line(&mut self, y: usize, bytes: &[u8], ram: &mut RamWindow) -> bool {
        if self.tiled {
            let across = bytes.len().div_ceil(TILE_WIDTH);
            let row = self.at / TILE_WIDTH + if self.interleaved { 2 * y } else { y };
            for (n, part) in bytes.chunks(TILE_WIDTH).enumerate() {
                // A tile with no page is not wanted.
                self.put(row / TILE_LINES * across + n, row % TILE_LINES * TILE_WIDTH, part, ram);
            }
            return true;
        }
        let mut left = bytes;
        while !left.is_empty() {
            let n = left.len().min(PAGE - self.at % PAGE);
            if !self.put(self.at / PAGE, self.at % PAGE, &left[..n], ram) {
                return false;
            }
            self.at += n;
            left = &left[n..];
        }
        if self.interleaved {
            self.at += self.line_width;
        }
        true
    }

    fn put(&self, page: usize, at: usize, bytes: &[u8], ram: &mut RamWindow) -> bool {
        let Some(&page) = self.pages.get(page).filter(|&&p| p != 0) else { return false };
        // IRIX marks a tile's entry valid in bit 15, as in CRIME's tile
        // tables; the page number is the rest. A page that is not memory
        // takes the bytes, as the bus does.
        if let Some(p) = ram.dma_offset((((page & PAGE_NUMBER) as usize) << 16 | at) as u32) {
            ram.write(p, bytes);
        }
        true
    }
}
