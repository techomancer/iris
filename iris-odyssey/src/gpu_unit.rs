//! The GPU raster unit as the board sees it (`wgpu/`, behind the `wgpu`
//! feature): the unit, a draw's slot on it, and the refusal a plane the
//! kernels cannot address gets. Without the feature the types are
//! uninhabited, so the board's dispatch compiles to the CPU path alone.

use super::view::View;

/// Why GPU-owned board memory is made visible to the CPU mirror.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(feature = "wgpu"), allow(dead_code))]
pub(crate) enum Observation {
    Frontend,
    DmaRead,
    CopySource,
    Snapshot,
    Monitor,
    StateHash,
    Validation,
}

#[cfg_attr(not(feature = "wgpu"), allow(dead_code))]
impl Observation {
    pub const COUNT: usize = 7;
    pub const ALL: [Observation; Self::COUNT] = [
        Observation::Frontend,
        Observation::DmaRead,
        Observation::CopySource,
        Observation::Snapshot,
        Observation::Monitor,
        Observation::StateHash,
        Observation::Validation,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Observation::Frontend => "frontend",
            Observation::DmaRead => "dma-read",
            Observation::CopySource => "copy-source",
            Observation::Snapshot => "snapshot",
            Observation::Monitor => "monitor",
            Observation::StateHash => "state-hash",
            Observation::Validation => "validation",
        }
    }
}

/// Which view a blit stores into: one of its slot's, or one of its own
/// (a DMA put's surface).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(feature = "wgpu"), allow(dead_code, reason = "own-view blits are made only with the unit"))]
pub(crate) enum BlitView {
    Slot(u32),
    Own([u32; 4]),
}

/// An aliased line's own words on the GPU unit (`shaders/vpro.wgsl`
/// `line`): the walk Draw::line_projected() makes, in window subpixels and
/// window pixels. The rest of its record is its triangle (a, b, a).
#[derive(Clone, Copy, Debug)]
pub(crate) struct LineWords {
    pub x_major: bool,
    /// a's major coordinate, and its minor one shifted for the width.
    pub la: i32,
    pub na: i32,
    /// b - a along the major and the minor axis.
    pub du: i32,
    pub dn: i32,
    /// The major pixels walked and the minor pixels allowed, inclusive.
    pub major: (i32, i32),
    pub minor: (i32, i32),
    pub width: i32,
    /// 1 / du as the walk forms it, in single.
    pub inv: f32,
}

/// How a run of blit pixels stores: the view, the bits stored (`mask`,
/// all ones for a plain store), the window's tests, and a logical
/// operation (`op`, 0 none, else 0x100 | the GL code) whose result is
/// masked and or-ed (`and`, `or`) before the store, as Board::paint_integer
/// does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BlitKey {
    pub view: BlitView,
    pub mask: u32,
    pub window: bool,
    pub op: u32,
    pub and: u32,
    pub or: u32,
}

impl BlitKey {
    /// A plain store into slot view `view`.
    pub fn store(view: u32, mask: u32) -> BlitKey {
        BlitKey { view: BlitView::Slot(view), mask, window: false, op: 0, and: u32::MAX, or: 0 }
    }
}


/// A pixel-map lookup table applied on a copy (`copy.rs` `Board::copy_block`).
#[derive(Clone, Debug)]
#[cfg_attr(not(feature = "wgpu"), allow(dead_code, reason = "made only with the unit"))]
pub(crate) enum CopyLut {
    /// Mode 1: 256-entry colour table (`0x3e00`/`0x3e10`), `(rgb, alpha)`.
    Table256 { rgb: bool, alpha: bool, table: Box<[[u32; 256]; 2]> },
    /// Mode 2: 4096-entry VRAM table (block `0x042`), byte base in VRAM.
    Table4096 { base: u32, src_index: bool, dst_index: bool },
}

/// A copy (block 0x2031) as the GPU unit takes it (`copy.rs`
/// `Board::copy_block`, `GpuRaster::copy`): the views, the rectangles, and
/// what the copy does to each pixel on the way.
#[derive(Clone, Debug)]
#[cfg_attr(not(feature = "wgpu"), allow(dead_code, reason = "made only with the unit"))]
pub(crate) struct CopyOp {
    /// The source's A and B views (both the one view where it has one).
    pub src: [View; 2],
    pub select: CopySelect,
    pub dst: View,
    pub size: (u32, u32),
    /// The source's and destination's first pixel, in plane pixels.
    pub src_xy: (i32, i32),
    pub dst_xy: (i32, i32),
    /// Whether the copy mirrors along x and along y.
    pub mirror: (bool, bool),
    /// Bytes move as they are.
    pub raw: bool,
    /// A raw store under this mask of the field's bytes (as they lie in
    /// a 64-bit load, the lowest address highest).
    pub byte_mask: Option<u64>,
    /// Index-plane write enable (block 0x052 bits 11:0) for an index window.
    pub index_mask: Option<u32>,
    /// Scale and bias pairs for R, G, B, A, signed 3.12, and whether the
    /// source bytes are read as signed.
    pub filter: Option<([i32; 8], bool)>,
    /// Pixel-map lookup table (Mode 1 `0x3e00`/`0x3e10` or Mode 2 `0x042`).
    pub lut: Option<CopyLut>,
    /// The destination is a window: its pixels pass these tests.
    pub window: Option<CopyWindow>,
}

/// Which source view holds a pixel (`Board::read_buffer`).
#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(feature = "wgpu"), allow(dead_code, reason = "made only with the unit"))]
pub(crate) enum CopySelect {
    Fixed(usize),
    /// Per pixel, from the window-id plane: the buffer the pixel's window
    /// shows (`front`) or the other, `displayed` being the display's
    /// shown-buffer bits by window id.
    PerPixel { did: View, displayed: u32, front: bool },
}

/// `Board::pixel_allowed` for a copy's destination window.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(feature = "wgpu"), allow(dead_code, reason = "made only with the unit"))]
pub(crate) struct CopyWindow {
    pub width: u32,
    pub clip: [[i32; 4]; 4],
    pub clip_kept: u32,
    pub id_compare: u32,
    pub did: View,
}

#[cfg(feature = "wgpu")]
pub(super) use super::wgpu::scanout::VproScanout as GpuScanout;
#[cfg(feature = "wgpu")]
pub(super) use super::wgpu::{GpuRaster, Slot, TexSlot};

#[cfg(not(feature = "wgpu"))]
mod stub {
    use super::super::pipe::backend::{ClearDraw, DestMem};
    use super::super::pipe::ring::BackQuad;
    use super::super::pipe::setup::Tri;
    use super::super::pipe::state::{BackendWords, RasterWords};

    pub(crate) enum GpuRaster {}

    #[derive(Clone, Copy, Debug)]
    pub(crate) enum Slot {}

    #[derive(Clone, Copy, Debug)]
    pub(crate) enum TexSlot {}

    /// A plane the kernels cannot address (here: no kernels at all).
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub(crate) struct Unsupported(pub String);

    impl GpuRaster {
        pub fn copy(&mut self, _op: &super::CopyOp) -> Result<(), Unsupported> {
            match *self {}
        }

        pub fn read_back_now(&mut self, _reason: super::Observation) -> Result<(), String> {
            match *self {}
        }

        pub fn wait(&mut self) -> Result<(), String> {
            match *self {}
        }

        #[allow(clippy::too_many_arguments, reason = "the record's sources")]
        pub fn push_tri(&mut self, _t: &Tri, _ox: i32, _oy: i32, _bounds: (i32, i32, i32, i32), _steps: i64, _depth_range: [f64; 2], _depth_slack: f64, _mode: u32, _alpha: u32, _slot: &Slot, _tex: Option<(&TexSlot, u64)>, _specular: bool) {
            match *self {}
        }

        #[allow(clippy::too_many_arguments, reason = "the record's sources")]
        pub fn push_line(&mut self, _t: &Tri, _l: &super::LineWords, _ox: i32, _oy: i32, _bounds: (i32, i32, i32, i32), _steps: i64, _depth_range: [f64; 2], _depth_slack: f64, _mode: u32, _alpha: u32, _slot: &Slot, _tex: Option<(&TexSlot, u64)>, _specular: bool) {
            match *self {}
        }

        pub fn push_frag(&mut self, _q: &BackQuad, _slot: &Slot) {
            match *self {}
        }

        pub fn push_rect(&mut self, _x0: i32, _y0: i32, _x1: i32, _y1: i32, _c: &ClearDraw, _slot: &Slot) {
            match *self {}
        }

        pub fn clear_all(&mut self) {
            match *self {}
        }

        pub fn blit_pixel(&mut self, _s: &Slot, _key: &super::BlitKey, _x: i32, _y: i32, _word: u32) {
            match *self {}
        }

        #[allow(clippy::too_many_arguments, reason = "a box, its word, its key and slot")]
        pub fn blit_fill(&mut self, _s: &Slot, _key: &super::BlitKey, _x0: i32, _y0: i32, _x1: i32, _y1: i32, _word: u32) {
            match *self {}
        }

        pub fn note_region(&mut self, _v: &super::super::view::View, _x: i32, _y: i32) {
            match *self {}
        }

        pub fn tick(&mut self, _idle: bool, _retired: u64) {
            match *self {}
        }


        pub fn trace_waits(&mut self, _on: bool) {
            match *self {}
        }

        pub fn report(&self) -> String {
            match *self {}
        }

        pub fn read_back_view(&mut self, _v: &super::super::view::View, _x0: i32, _y0: i32, _x1: i32, _y1: i32, _reason: super::Observation) -> Result<(), String> {
            match *self {}
        }

        pub fn reject(&mut self, _operation: &str, _reason: String) {
            match *self {}
        }

        pub fn upload_region(&mut self, _v: &super::super::view::View, _x0: i32, _y0: i32, _x1: i32, _y1: i32) {
            match *self {}
        }

        pub fn reseed_from_mirror(&mut self) -> Result<(), String> {
            match *self {}
        }
    }

    #[allow(dead_code, reason = "the own-view blit paths are compiled with the wgpu feature only")]
    impl Slot {
        pub fn new(_w: &BackendWords, _planes: &DestMem, _index: bool, _to_aux: bool, _raster: &RasterWords, _stipple: Option<&[u32; 32]>, _background: Option<[f64; 4]>) -> Result<Slot, Unsupported> {
            Err(Unsupported("built without the wgpu feature".into()))
        }

        pub fn clear(_planes: &DestMem, _raster: &RasterWords) -> Result<Slot, Unsupported> {
            Err(Unsupported("built without the wgpu feature".into()))
        }

        pub fn none() -> Slot {
            unreachable!("built without the wgpu feature")
        }

        pub fn own_view(_rows: &super::super::view::Rows) -> Result<[u32; 4], Unsupported> {
            Err(Unsupported("built without the wgpu feature".into()))
        }
    }
}

#[cfg(not(feature = "wgpu"))]
mod stub_scanout {
    /// The display thread's scan-out on the GPU.
    pub(crate) enum GpuScanout {}

    impl GpuScanout {
        pub fn run(&mut self, _frame: &super::super::frame::Frame, _regs: &super::super::reader::DisplayRegs, _width: u32, _height: u32, _out: &mut [u32]) -> Result<(), String> {
            match *self {}
        }
    }
}

#[cfg(not(feature = "wgpu"))]
pub(super) use stub::{GpuRaster, Slot, TexSlot};
#[cfg(not(feature = "wgpu"))]
pub(super) use stub_scanout::GpuScanout;
