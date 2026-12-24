//! The Personal Video board's VGI1 chips: two video DMA channels each, here
//! as far as capture goes. Memory-to-video channels take interrupts for their
//! fields and move nothing.
//!
//! As with the rest of the board, this is what IRIX's driver relies on.
//!
//! # A channel
//!
//! | offset | register |
//! |--------|----------|
//! | 0x000 | setup: bits 4:0 the layout, bit 45 its three-byte form, bit 5 RGB, bit 6 memory to video |
//! | 0x010 | interrupt enables, as the low bits of the status |
//! | 0x020 | horizontal: start 10:0 and length 26:16 in clocks, two a pixel |
//! | 0x030 | vertical, in lines: field 1's start 8:0 and length 24:16, field 2's 40:32 and 56:48 |
//! | 0x040 | stride: bytes skipped after each line |
//! | 0x200 | trigger: 1 takes the fields that follow, 0 none after this one, 2 aborts |
//! | 0x210 | byte offset of the picture in its first page |
//! | 0x220 | bus address of the page list, bit 48 to start a line down |
//! | 0x300 | status, below |
//!
//! The page list is doublewords with a 16 KB page number in bits 19:0 and
//! bits 35:32 all set in the last. Both its registers are a stage deep: a
//! field takes what they hold and frees them for the next one's.
//!
//! | status bit | |
//! |------------|-|
//! | 0 | a field began |
//! | 1 | the field took the page list, and the next can be written |
//! | 3 | the field is in memory |
//! | 5 | a field is being moved (a level) |
//! | 26:16 | lines since the field began |
//! | 32 | the field is the second |
//! | 47:33 | fields counted |
//!
//! Bits 13:8 are errors, which do not happen here.
//!
//! # Time
//!
//! The source paces the fields. One that begins while the guest has not yet
//! taken the last one's interrupt would be a lost field, on which the driver
//! gives the transfer up, so a guest held up by its host sees the signal wait
//! instead.

use std::time::{Duration, Instant};

use crate::pci::PciDma;
use crate::snapshot::{field_u64, field_u64_vec, StateTable};
use crate::video_source::{Field, FieldParity, VideoStandard};

pub const SIZE: usize = 0x3000;
pub const PRODUCT: u64 = 0x11;
const GIO_ID: usize = 0x00;
const CHIP_ID: usize = 0x20;

/// Offsets in a channel's page.
pub mod reg {
    pub const SETUP: usize = 0x000;
    pub const INT_ENABLE: usize = 0x010;
    pub const HORIZONTAL: usize = 0x020;
    pub const VERTICAL: usize = 0x030;
    pub const STRIDE: usize = 0x040;
    pub const TRIGGER: usize = 0x200;
    pub const DATA: usize = 0x210;
    pub const PAGES: usize = 0x220;
    pub const STATUS: usize = 0x300;
}

pub mod status {
    pub const FIELD: u64 = 1 << 0;
    pub const PAGES_TAKEN: u64 = 1 << 1;
    pub const DONE: u64 = 1 << 3;
    pub const MOVING: u64 = 1 << 5;
    pub const SECOND: u64 = 1 << 32;
    /// What a write clears and an enable bit covers.
    pub const EVENTS: u64 = 0x3fdf;
    /// The enables of a channel set up to move fields; the driver leaves
    /// others without them.
    pub const IN_USE: u64 = FIELD | PAGES_TAKEN | DONE;
}

const SETUP_TO_VIDEO: u64 = 1 << 6;
const TRIGGER_ON: u64 = 1;
const TRIGGER_ABORT: u64 = 2;
const PAGE: u64 = 0x4000;
const PAGES_LINE_DOWN: u64 = 1 << 48;
const PAGES_ADDRESS: u64 = (1 << 40) - 1;
/// More pages than the largest frame has: a list without its end is not
/// followed for ever.
const MAX_PAGES: usize = 256;
const FIELD_COUNT: u32 = 0x7fff;

/// A field on its way to memory.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transfer {
    setup: u64,
    horizontal: u64,
    vertical: u64,
    stride: u64,
    data: u64,
    pages: u64,
    second: bool,
}

struct Channel {
    regs: Vec<u64>,
    /// The page list register holds a list no field has taken.
    armed: bool,
    moving: Option<Transfer>,
    second: bool,
    fields: u32,
    began: Instant,
    line: Duration,
}

impl Channel {
    fn new() -> Self {
        Self { regs: vec![0; 0x200], armed: false, moving: None, second: true, fields: 0, began: Instant::now(), line: Duration::from_nanos(63_556) }
    }

    fn r(&self, off: usize) -> u64 {
        self.regs[off / 8]
    }

    fn event(&mut self, bits: u64) {
        self.regs[reg::STATUS / 8] |= bits;
    }

    fn in_use(&self) -> bool {
        self.r(reg::INT_ENABLE) & status::IN_USE != 0
    }

    /// The guest has a field's interrupt still to take.
    fn waiting(&self) -> bool {
        self.r(reg::STATUS) & self.r(reg::INT_ENABLE) & status::FIELD != 0
    }

    fn status(&self) -> u64 {
        let lines = (self.began.elapsed().as_nanos() / self.line.as_nanos().max(1)).min(0x7ff) as u64;
        self.r(reg::STATUS) & status::EVENTS
            | if self.moving.is_some() { status::MOVING } else { 0 }
            | lines << 16
            | if self.second { status::SECOND } else { 0 }
            | (self.fields as u64) << 33
    }

    fn write(&mut self, off: usize, val: u64, mask: u64) {
        let r = &mut self.regs[off / 8];
        if off == reg::STATUS {
            *r &= !(val & mask);
            return;
        }
        *r = *r & !mask | val & mask;
        match off {
            // The low word completes a register written in halves.
            reg::PAGES if mask & 1 != 0 => self.armed = true,
            reg::TRIGGER if val & mask & TRIGGER_ABORT != 0 => {
                self.armed = false;
                self.moving = None;
            }
            _ => {}
        }
    }
}

/// One VGI1.
pub struct Vgi1 {
    globals: Vec<u64>,
    channels: [Channel; 2],
}

impl Vgi1 {
    pub fn new() -> Self {
        Self { globals: vec![0; 0x200], channels: [Channel::new(), Channel::new()] }
    }

    pub fn read(&self, off: usize) -> u64 {
        match (off >> 12, off & 0xff8) {
            (0, GIO_ID) => PRODUCT,
            (0, CHIP_ID) => 0,
            (0, off) => self.globals[off / 8],
            (n, reg::STATUS) => self.channels[n - 1].status(),
            (n, off) => self.channels[n - 1].r(off),
        }
    }

    /// The bits of `mask` are written.
    pub fn write(&mut self, off: usize, val: u64, mask: u64) {
        match off >> 12 {
            0 => {
                let r = &mut self.globals[(off & 0xff8) / 8];
                *r = *r & !mask | val & mask;
            }
            n => self.channels[n - 1].write(off & 0xff8, val, mask),
        }
    }

    /// The interrupt line.
    pub fn interrupting(&self) -> bool {
        self.channels.iter().any(|c| c.r(reg::STATUS) & c.r(reg::INT_ENABLE) & status::EVENTS != 0)
    }

    pub fn in_use(&self) -> bool {
        self.channels.iter().any(Channel::in_use)
    }

    /// The guest has seen the beginning of every field that has begun.
    pub fn caught_up(&self) -> bool {
        !self.channels.iter().any(Channel::waiting)
    }

    /// A field begins on every channel in use that has done with the last.
    /// Each channel sees first and second fields by turns, whatever it missed.
    pub fn begin(&mut self, second: bool, line: Duration) {
        for c in &mut self.channels {
            if !c.in_use() || c.waiting() || c.moving.is_some() || c.second == second {
                continue;
            }
            c.second = second;
            c.fields = c.fields + 1 & FIELD_COUNT;
            (c.began, c.line) = (Instant::now(), line);
            c.event(status::FIELD);
            if c.r(reg::TRIGGER) & TRIGGER_ON != 0 && c.armed {
                c.armed = false;
                c.moving = Some(Transfer {
                    setup: c.r(reg::SETUP),
                    horizontal: c.r(reg::HORIZONTAL),
                    vertical: c.r(reg::VERTICAL),
                    stride: c.r(reg::STRIDE),
                    data: c.r(reg::DATA),
                    pages: c.r(reg::PAGES),
                    second,
                });
                c.event(status::PAGES_TAKEN);
            }
        }
    }

    pub fn transfers(&self) -> [Option<Transfer>; 2] {
        [self.channels[0].moving, self.channels[1].moving]
    }

    /// The fields being moved are in memory.
    pub fn finish(&mut self) {
        for c in &mut self.channels {
            if c.moving.take().is_some() {
                c.event(status::DONE);
            }
        }
    }

    pub fn save(&self) -> toml::Value {
        let mut t = StateTable::new();
        t.u64s("globals", &self.globals);
        for (n, c) in self.channels.iter().enumerate() {
            t.u64s(&format!("channel{n}"), &c.regs);
            t.u64(&format!("fields{n}"), (c.fields as u64) << 2 | (c.second as u64) << 1 | c.armed as u64);
        }
        t.build()
    }

    /// A machine is saved stopped, with no field under way.
    pub fn load(v: &toml::Value) -> Result<Self, String> {
        let regs = |key: &str| field_u64_vec(v, key).and_then(|r| if r.len() == 0x200 { Ok(r) } else { Err(format!("{key}: {} registers", r.len())) });
        let mut chip = Self::new();
        chip.globals = regs("globals")?;
        for (n, c) in chip.channels.iter_mut().enumerate() {
            c.regs = regs(&format!("channel{n}"))?;
            let bits = field_u64(v, &format!("fields{n}"))?;
            (c.fields, c.second, c.armed) = ((bits >> 2) as u32 & FIELD_COUNT, bits & 2 != 0, bits & 1 != 0);
        }
        Ok(chip)
    }
}

/// Which field of its standard's frame `parity`'s lines are: the first field
/// has the upper line of each pair in 625-line video, the lower in 525.
pub fn is_second(standard: VideoStandard, parity: FieldParity) -> bool {
    match standard {
        VideoStandard::Ntsc => parity == FieldParity::Even,
        VideoStandard::Pal => parity == FieldParity::Odd,
    }
}

/// The size the board's scaler makes of a field on its way to a VGI1.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scale {
    /// Pixels in and out.
    pub width: (u32, u32),
    /// Lines in and out.
    pub lines: (u32, u32),
}

impl Scale {
    /// Where the picture's first pixel, in clocks, and each field's first
    /// line are, as IRIX counts them for the signal: 625 lines, 525 with 640
    /// square pixels from a digital camera, or 525 with 720. It clips by
    /// starting later.
    fn origin(&self) -> (u32, [u32; 2]) {
        match (self.lines.0, self.width.0) {
            (288.., _) => (0x11c, [0x16, 0x17]),
            (_, 640) => (0x114, [0x11, 0x11]),
            _ => (0x110, [0x11, 0x11]),
        }
    }
}

/// How samples lie in memory, from the lowest address. The names are those
/// of SGI's packings, whose Table 3-7 gives the bytes.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Layout {
    /// U Y V Y.
    Yvyu422,
    /// The same, each in the high bits of 16.
    Yvyu422In16,
    /// R G B A, or V Y U A.
    Forward,
    /// The first three of those.
    Forward3,
    /// A B G R, or A U Y V.
    Reverse,
}

/// A picture element: Y, U, V.
type Pixel = [u8; 3];

impl Layout {
    fn of(setup: u64) -> Option<Layout> {
        const PACKED: u64 = 1 << 45;
        match (setup & 0x1f, setup & PACKED != 0) {
            (0 | 2, _) => Some(Layout::Yvyu422),
            (1 | 3, _) => Some(Layout::Yvyu422In16),
            (0x4 | 0x6, false) => Some(Layout::Forward),
            (0x4 | 0x6, true) => Some(Layout::Forward3),
            (0xc | 0xe, _) => Some(Layout::Reverse),
            _ => None,
        }
    }

    /// `line` packed into `out`, which keeps its capacity from line to line.
    fn pack(self, line: &[Pixel], rgb: bool, out: &mut Vec<u8>) {
        const ALPHA: u8 = 0xff;
        // The samples in SGI's order, V or R first.
        let samples = |&[y, u, v]: &Pixel| if rgb { to_rgb(y, u, v) } else { [v, y, u] };
        out.clear();
        match self {
            Layout::Yvyu422 => out.extend(line.chunks_exact(2).flat_map(|p| [p[0][1], p[0][0], p[0][2], p[1][0]])),
            Layout::Yvyu422In16 => out.extend(line.chunks_exact(2).flat_map(|p| [p[0][1], 0, p[0][0], 0, p[0][2], 0, p[1][0], 0])),
            Layout::Forward => out.extend(line.iter().map(samples).flat_map(|[a, b, c]| [a, b, c, ALPHA])),
            Layout::Forward3 => out.extend(line.iter().flat_map(samples)),
            Layout::Reverse => out.extend(line.iter().map(samples).flat_map(|[a, b, c]| [ALPHA, c, b, a])),
        }
    }
}

/// BT.601 video levels to full-range RGB.
fn to_rgb(y: u8, u: u8, v: u8) -> [u8; 3] {
    let (y, u, v) = (298 * (y as i32 - 16) + 128, u as i32 - 128, v as i32 - 128);
    [y + 409 * v, y - 100 * u - 208 * v, y + 516 * u].map(|c| (c >> 8).clamp(0, 255) as u8)
}

/// Line `y` of `field` scaled to `width`x`lines`, from pixel `from` on:
/// `count` of them, each the average of what it covers, into `out`.
fn scaled_line(field: &Field, width: u32, lines: u32, y: u32, from: u32, count: u32, out: &mut Vec<Pixel>) {
    let (w, h) = (field.width, field.height);
    let span = |n: u32, of: u32, size: u32| {
        let start = (n as u64 * size as u64 / of as u64).min(size as u64 - 1) as u32;
        let end = ((n as u64 + 1) * size as u64 / of as u64).min(size as u64) as u32;
        start..end.max(start + 1)
    };
    let rows = span(y, lines, h);
    out.clear();
    out.extend((from..from + count).map(|x| {
        let columns = span(x, width, w);
        let mut sum = [0u32; 3];
        for row in rows.clone() {
            for x in columns.clone() {
                let pair = (row * w + (x & !1)) as usize * 2;
                sum[0] += field.pixels[pair + 1 + (x & 1) as usize * 2] as u32;
                sum[1] += field.pixels[pair] as u32;
                sum[2] += field.pixels[pair + 2] as u32;
            }
        }
        let n = rows.len() as u32 * columns.len() as u32;
        sum.map(|s| ((s + n / 2) / n) as u8)
    }));
}

/// What a transfer works in, kept by the capture thread so that moving a
/// field allocates nothing once the first has grown it.
#[derive(Default)]
pub struct Scratch {
    line: Vec<Pixel>,
    bytes: Vec<u8>,
    pages: Vec<u64>,
}

impl Transfer {
    /// Move `field`, as `scale` has it, to memory.
    pub fn run(&self, field: &Field, scale: &Scale, dma: &dyn PciDma, scratch: &mut Scratch) -> Result<(), String> {
        const SETUP_RGB: u64 = 1 << 5;
        if self.setup & SETUP_TO_VIDEO != 0 {
            return Ok(());
        }
        let layout = Layout::of(self.setup).ok_or_else(|| format!("pixel format {:#x} is not known", self.setup & 0x1f))?;
        let part = |r: u64, at: u32, bits: u32| (r >> at) as u32 & ((1 << bits) - 1);
        let (first_clock, first_line) = scale.origin();
        let (left, count) = (part(self.horizontal, 0, 11).saturating_sub(first_clock) / 2, part(self.horizontal, 16, 11) / 2);
        let vertical = self.vertical >> if self.second { 32 } else { 0 };
        let (top, lines) = (part(vertical, 0, 9).saturating_sub(first_line[self.second as usize]), part(vertical, 16, 9));
        // The signal's active part fills what the scaler takes in, whatever
        // the pixels' shape. Lines are only in the ratio: for 243 the driver
        // counts 244 in and out.
        let width = scale.width.1;
        let height = (field.height * scale.lines.1).div_ceil(scale.lines.0.max(1));
        let Scratch { line, bytes, pages } = scratch;
        let mut out = Pages::new(dma, self.pages & PAGES_ADDRESS, pages);
        let mut at = self.data;
        for y in 0..lines {
            scaled_line(field, width.max(1), height.max(1), top + y, left, count, line);
            layout.pack(line, self.setup & SETUP_RGB != 0, bytes);
            if y == 0 && self.pages & PAGES_LINE_DOWN != 0 {
                at += bytes.len() as u64;
            }
            out.write(at, bytes)?;
            at += bytes.len() as u64 + self.stride;
        }
        Ok(())
    }
}

/// The memory a page list names, by offset from the first page's start.
struct Pages<'a> {
    dma: &'a dyn PciDma,
    list: u64,
    /// The pages read from the list so far, in the capture thread's scratch.
    pages: &'a mut Vec<u64>,
    complete: bool,
}

impl<'a> Pages<'a> {
    fn new(dma: &'a dyn PciDma, list: u64, pages: &'a mut Vec<u64>) -> Self {
        pages.clear();
        pages.reserve(MAX_PAGES);
        Self { dma, list, pages, complete: false }
    }

    fn page(&mut self, n: usize) -> Result<u64, String> {
        while self.pages.len() <= n {
            if self.complete || self.pages.len() == MAX_PAGES {
                return Err(format!("the page list at {:#x} ends after {} pages", self.list, self.pages.len()));
            }
            let mut b = [0; 8];
            let at = self.list + 8 * self.pages.len() as u64;
            if !self.dma.dma_read(at, &mut b).is_ok() {
                return Err(format!("no page list at {at:#x}"));
            }
            let d = u64::from_be_bytes(b);
            self.pages.push((d & 0xf_ffff) * PAGE);
            self.complete = d >> 32 & 0xf == 0xf;
        }
        Ok(self.pages[n])
    }

    fn write(&mut self, mut at: u64, mut data: &[u8]) -> Result<(), String> {
        while !data.is_empty() {
            let n = data.len().min((PAGE - at % PAGE) as usize);
            let to = self.page((at / PAGE) as usize)? + at % PAGE;
            if !self.dma.dma_write(to, &data[..n]).is_ok() {
                return Err(format!("nothing at {to:#x}"));
            }
            at += n as u64;
            data = &data[n..];
        }
        Ok(())
    }
}
