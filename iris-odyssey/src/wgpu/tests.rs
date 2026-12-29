//! The GPU raster unit against the CPU pipeline, word for word: the same
//! triangles, shaded quads and clears through `pipe::raster`,
//! `pipe::interp`, `pipe::fixed` and `pipe::backend` into a `Vram`, and
//! through `GpuRaster` into its GPU memory, then both memories compared.
//! They need a GPU (or lavapipe) and skip without one.

use std::sync::Arc;

use super::super::clip::ClipRect;
use super::super::consts::{gl_cmd, mode, write, ODSY_DEPTH24_MAX};
use super::super::depth_word::word_for_fraction;
use super::super::pipe::backend::{colour12, BackendState, ClearDraw, DestMem};
use super::super::pipe::aux_targets;
use super::super::pipe::fixed;
use super::super::pipe::interp::{self, TriTex};
use super::super::pipe::raster::{triangle_quads, walk_bounds, Quad, RasterState, RasterVertex, Triangle};
use super::super::pipe::ring::BackQuad;
use super::super::pipe::setup::Tri;
use super::super::pipe::shader::ShaderState;
use super::super::pipe::state::{BackendWords, Compare, RasterWords, ShaderWords};
use super::super::pipe::texture::{Latch, TexRegs, Unit, Wrap};
use super::super::consts::tex;
use super::super::view::DestViews;
use super::super::vram::Vram;
use super::{GpuRaster, Observation, Rec, Slot, TexSlot, DIRTY_BLOCK_SHIFT};
use iris_display::wgpu::Gpu;

/// The test memory: 4 MB, a power of two.
const VRAM_BYTES: u64 = 1 << 22;
/// The plane the batch grid covers.
const GRID: u32 = 512;
/// The RGBA destination: 16-byte pixels, 256 wide, from byte 0x1000
/// (the pixel mode Board::test_screen() uses, narrowed), and the
/// window-id surface at 2 MB with 2-byte pixels.
const RGBA_MODE: [u32; 4] = [0x100, 16, 0x0040_6d50, 0];
const WID_BASE: u32 = 0x20000;
const WID_STRIDE: u32 = 16;
/// The overlay as a destination: an index visual of 2-byte pixels over
/// the window-id surface (vram.rs tests' OVERLAY select).
const OVERLAY_MODE: [u32; 4] = [WID_BASE, WID_STRIDE, 0x2008_0080, 0];

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }

    fn below(&mut self, n: u32) -> u32 {
        self.next() % n
    }

    fn range(&mut self, lo: i32, hi: i32) -> i32 {
        lo + self.below((hi - lo) as u32) as i32
    }

    fn unit(&mut self) -> f64 {
        self.next() as f64 / 4294967296.0
    }

    fn f(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }

    fn chance(&mut self, n: u32) -> bool {
        self.below(n) == 0
    }
}

use iris_display::wgpu::test_gpu::gpu;

#[test]
fn readback_observations_count_calls_and_bytes() {
    let Some(gpu) = gpu() else { return };
    let mut mirror = Vram::new(VRAM_BYTES);
    let mut raster = GpuRaster::new(&gpu, VRAM_BYTES, GRID, GRID).expect("raster");
    raster.attach_mirror(mirror.ptr());
    raster.gpu_dirty[0] = 1;
    raster.gpu_dirty_any = true;

    raster.read_back_now(Observation::DmaRead).expect("readback");

    let counts: Vec<_> = raster.observation_counts().collect();
    assert_eq!(
        counts.iter().copied().find(|(name, _, _)| *name == "dma-read"),
        Some(("dma-read", 1, 1 << DIRTY_BLOCK_SHIFT))
    );
    assert!(counts.iter().filter(|(name, _, _)| *name != "dma-read").all(|(_, calls, bytes)| *calls == 0 && *bytes == 0));
}

#[test]
fn device_loss_keeps_dirty_readback_metadata_and_sets_fault() {
    let Some(gpu) = gpu() else { return };
    let mut mirror = Vram::new(VRAM_BYTES);
    let mut raster = GpuRaster::new(&gpu, VRAM_BYTES, GRID, GRID).expect("raster");
    raster.attach_mirror(mirror.ptr());
    raster.gpu_dirty[0] = 1;
    raster.gpu_dirty_any = true;
    gpu.inject_device_loss("dirty readback");

    let error = raster.read_back_now(Observation::Validation).expect_err("device loss");

    assert!(error.contains("device lost"), "{error}");
    assert_eq!(raster.gpu_dirty[0], 1);
    assert!(raster.gpu_dirty_any);
    assert!(raster.fault().is_some());
    assert_eq!(raster.faults, 1);
}

/// Both memories and the destination they share.
struct Pair {
    cpu: Vram,
    gpu: GpuRaster,
    dv: DestViews,
    /// The clip list (plane coordinates), the window origin.
    raster: RasterWords,
    ox: i32,
    oy: i32,
}

impl Pair {
    fn new(gpu: &Arc<Gpu>, rng: &mut Lcg, pixel_mode: &[u32; 4]) -> Pair {
        let mut cpu = Vram::new(VRAM_BYTES);
        for w in cpu.words_mut().iter_mut() {
            *w = (rng.next() as u64) << 32 | rng.next() as u64;
        }
        let mut g = GpuRaster::new(gpu, VRAM_BYTES, GRID, GRID).unwrap_or_else(|e| panic!("{e}"));
        g.write_words(0, cpu.words_mut());
        let dv = DestViews::of(pixel_mode, WID_BASE, WID_STRIDE);
        let mut raster = RasterWords::default();
        // Two clip rectangles over the 256-pixel plane, a window origin
        // near the corner.
        raster.clip_kept = 2;
        raster.clip_rect[0] = ClipRect { x0: rng.range(0, 40), y0: rng.range(0, 40), x1: rng.range(120, 255), y1: rng.range(120, 255) };
        raster.clip_rect[1] = ClipRect { x0: rng.range(100, 200), y0: rng.range(0, 100), x1: 255, y1: rng.range(150, 255) };
        raster.origin = [rng.range(-30, 30), rng.range(-30, 30)];
        let (ox, oy) = (raster.origin[0], raster.origin[1]);
        Pair { cpu, gpu: g, dv, raster, ox, oy }
    }

    fn planes(&mut self) -> DestMem {
        DestMem::of(self.cpu.ptr(), &self.dv)
    }

    /// The depth plane at its far value in both memories. The random
    /// memory holds depths about half as far as the test triangles' (near
    /// 0.97), so under GL_LESS or GL_LEQUAL nothing at all was drawn.
    fn clear_depth(&mut self) {
        let planes = self.planes();
        for y in 0..GRID as i32 {
            for x in 0..GRID as i32 {
                planes.depth.store_word(x, y, ODSY_DEPTH24_MAX);
            }
        }
        self.gpu.write_words(0, self.cpu.words_mut());
    }

    /// A raster state over the destination: the clip list, no scissor
    /// beyond the plane, the pipeline's 32-bit depth, no pre-test.
    fn raster_state(&mut self, words: &RasterWords, depth_range: [f64; 2]) -> RasterState {
        let planes = self.planes();
        let mut st = RasterState::of(words, self.dv.colour[0].width, planes.did, depth_range, gl_cmd::DEPTH_SLACK, word_for_fraction, None, false);
        st.scissor = Some((-100_000, -100_000, 100_000, 100_000));
        st.depth32 = true;
        st
    }

    /// Both memories equal, or the first differences.
    fn check(&mut self, what: &str) {
        let got = self.gpu.read_words().unwrap_or_else(|e| panic!("{what}: {e}"));
        let want = self.cpu.words_mut();
        assert_eq!(got.len(), want.len());
        let mut diffs = 0;
        let mut msg = String::new();
        let (base, pitch, log2, _) = self.dv.colour[0].parts();
        let fields = [("colour0", self.dv.colour[0]), ("colour1", self.dv.colour[1]), ("depth", self.dv.depth), ("stencil", self.dv.stencil)];
        for (i, (g, w)) in got.iter().zip(want.iter()).enumerate() {
            if g != w {
                diffs += 1;
                if diffs <= 12 {
                    msg += &format!("\n  word {i:#x} (byte {:#x}): gpu {g:#018x} cpu {w:#018x}", i * 8);
                    // The pixel of the destination it falls in, and its fields.
                    let a = i as u64 * 8;
                    if a >= base {
                        let p = (a - base) >> log2;
                        let (tile, inner) = (p >> 8, p & 255);
                        let (x, y) = ((tile % pitch as u64) * 16 + (inner & 15), (tile / pitch as u64) * 16 + (inner >> 4));
                        msg += &format!(" = pixel ({x}, {y}) byte {}", a & ((1 << log2) - 1));
                        for (name, v) in &fields {
                            let (_, _, _, at) = v.parts();
                            msg += &format!(" {name}@{at}");
                        }
                    }
                }
            }
        }
        assert_eq!(diffs, 0, "{what}: {diffs} words differ{msg}");
    }
}

/// A random triangle in window subpixels around the plane, with depth
/// over w, its divisor and 1/w as a perspective draw has them, and
/// colours.
fn vertex(rng: &mut Lcg, cx: i32, cy: i32, size: i32, ox: i32, oy: i32) -> RasterVertex {
    let w = rng.f(0.5, 20.0);
    let inv_w = 1.0 / w;
    let fraction = rng.f(-0.05, 1.05);
    RasterVertex {
        x: ((cx + rng.range(-size, size + 1) - ox) as i64) * 256 + rng.range(0, 256) as i64,
        y: ((cy + rng.range(-size, size + 1) - oy) as i64) * 256 + rng.range(0, 256) as i64,
        z: fraction * inv_w,
        inv_w,
        depth_w: inv_w,
        rgba: [rng.unit(), rng.unit(), rng.unit(), rng.unit()],
        spec: [rng.unit(), rng.unit(), rng.unit()],
        tex: [rng.f(-2.0, 3.0), rng.f(-2.0, 3.0), rng.f(0.0, 1.0), 1.0],
        ..Default::default()
    }
}

fn tri_of(rng: &mut Lcg, st: &RasterState, smooth: bool, ox: i32, oy: i32, size: i32) -> Option<Tri> {
    tri_textured(rng, st, smooth, ox, oy, size, None)
}

fn tri_textured(rng: &mut Lcg, st: &RasterState, smooth: bool, ox: i32, oy: i32, size: i32, regs: Option<&TexRegs>) -> Option<Tri> {
    let (cx, cy) = (rng.range(-40, 300), rng.range(-40, 300));
    let v = [vertex(rng, cx, cy, size, ox, oy), vertex(rng, cx, cy, size, ox, oy), vertex(rng, cx, cy, size, ox, oy)];
    let mut area = v[0].edge(&v[1], v[2].x, v[2].y);
    if area == 0 {
        return None;
    }
    let (front, culled) = st.facing(area);
    if culled {
        return None;
    }
    let mut v = v;
    if area < 0 {
        v.swap(1, 2);
        area = -area;
    }
    let provoking = rng.below(3) as usize;
    let flat = v[provoking].rgba;
    let tex = match regs {
        Some(r) => TriTex::setup(&v.map(|r| super::super::pipe::setup::texture_values(&r)), [r.wrap(0) == Wrap::Repeat, r.wrap(1) == Wrap::Repeat]),
        None => TriTex::default(),
    };
    Some(Tri {
        tri: Triangle::setup(v.map(|r| (r.x, r.y)), v.map(|r| r.z), v.map(|r| r.depth_w), area, front),
        live: std::ptr::null(),
        rgba12: [0, 1, 2].map(|i| v[i].rgba.map(fixed::from_f64)),
        flat12: flat.map(fixed::from_f64),
        spec12: [0, 1, 2].map(|i| v[i].spec.map(fixed::from_f64)),
        flat_spec12: v[provoking].spec.map(fixed::from_f64),
        smooth,
        tex,
        inv_w: v.map(|r| r.inv_w),
        clip: [[0.0; 6]; 3],
        planes: false,
    })
}

/// What a draw shades with, besides the triangle: the alpha test and the
/// polygon stipple.
#[derive(Clone, Copy, Default)]
struct Shade {
    alpha: Option<(Compare, u32)>,
    stipple: Option<[u32; 32]>,
    background: Option<[f64; 4]>,
}

impl Shade {
    fn words(&self) -> (u32, u32) {
        match self.alpha {
            Some((f, r)) => (mode::ALPHA_TEST, (compare_code(f) << 12) | r),
            None => (0, 0),
        }
    }
}

fn compare_code(c: Compare) -> u32 {
    (0..8).find(|&k| Compare::of(k) == c).unwrap()
}

/// Draw::shade_quad without fog or user planes: the stipple, the colour
/// and specular weights, the texture unit, then the shader stage.
fn cpu_shade(t: &Tri, q: &Quad, sh: &Shade, unit: Option<&Unit>, shader: &ShaderState) -> BackQuad {
    let mut cov = q.cov;
    let mut background = 0u8;
    for i in 0..4usize {
        if cov & (1 << i) == 0 {
            continue;
        }
        let (px, py) = (q.x + (i & 1) as i32, q.y + (i >> 1) as i32);
        if let Some(rows) = &sh.stipple {
            if rows[((py as u32) & 31) as usize] & (1u32 << ((px as u32) & 31)) == 0 {
                if sh.background.is_some() {
                    background |= 1 << i;
                } else {
                    cov &= !(1 << i);
                }
            }
        }
    }
    background &= cov;
    let mut c = t.flat12.map(|v| [v; 4]);
    let mut s = t.flat_spec12.map(|v| [v; 4]);
    if t.smooth {
        let iw = t.inv_w.map(|w| w as f32);
        let (w, kept) = interp::weights4(&q.l1, &q.l2, &iw);
        let lanes = |v: [i32; 3]| -> [i32; 4] { std::array::from_fn(|i| fixed::interpolate(&[w[0][i], w[1][i], w[2][i]], v)) };
        cov &= kept | background;
        c = std::array::from_fn(|k| lanes([t.rgba12[0][k], t.rgba12[1][k], t.rgba12[2][k]]));
        if shader.specular {
            s = std::array::from_fn(|k| lanes([t.spec12[0][k], t.spec12[1][k], t.spec12[2][k]]));
        }
    }
    if background != 0 {
        let bg = sh.background.expect("an opaque stipple").map(fixed::from_f64);
        for i in (0..4).filter(|i| background & (1 << i) != 0) {
            for k in 0..4 {
                c[k][i] = bg[k];
            }
            for sk in s.iter_mut() {
                sk[i] = 0;
            }
        }
    }
    let mut texel = [[0i32; 4]; 4];
    if let Some(u) = unit {
        u.sample_quad(&t.tex.quad(&q.l1, &q.l2), q.cov, &mut texel);
    }
    cov &= shader.shade12x4(unit.is_some(), &mut c, &s, &texel, |_| 0.0);
    let mut out = BackQuad { cov, ..BackQuad::default() };
    for i in (0..4).filter(|i| cov & (1 << i) != 0) {
        out.zq[i] = q.zq[i];
        out.rgba[i] = std::array::from_fn(|k| colour12(c[k][i]) as u16);
    }
    out
}

/// One draw's state on both sides.
struct DrawState {
    words: BackendWords,
    index: bool,
    to_aux: bool,
    depth_range: [f64; 2],
    steps: i64,
    shade: Shade,
    /// The draw's texture registers and their latch, when it textures.
    tex: Option<Box<(TexRegs, Latch)>>,
    specular: bool,
}

impl DrawState {
    fn plain() -> DrawState {
        DrawState {
            words: BackendWords { write_mask: write::DEPTH | (0xf << write::COLOUR_SHIFT) | (0xff << write::STENCIL_SHIFT), draw_mask: 1, ..Default::default() },
            index: false,
            to_aux: false,
            depth_range: [0.0, 1.0],
            steps: 0,
            shade: Shade::default(),
            tex: None,
            specular: false,
        }
    }

    fn depth(mut self, func: u32) -> DrawState {
        self.words.mode |= mode::DEPTH_TEST;
        self.words.depth_func = func;
        self
    }
}

/// The codes of the blend factors the board knows.
const FACTOR_CODES: [u32; 13] = [0x00, 0x08, 0x10, 0x18, 0x20, 0x28, 0x30, 0x38, 0x39, 0x3a, 0x3b, 0x3c, 0x40];

fn random_state(rng: &mut Lcg) -> DrawState {
    let mut d = DrawState::plain();
    if rng.chance(2) {
        d = d.depth(rng.below(8));
        if rng.chance(4) {
            d.words.write_mask &= !write::DEPTH;
        }
    }
    if rng.chance(3) {
        d.words.mode |= mode::BLEND;
        let (src, dst) = (FACTOR_CODES[rng.below(13) as usize], FACTOR_CODES[rng.below(12) as usize]);
        let eq = [0u32, 1, 2, 6, 7][rng.below(5) as usize];
        d.words.blend = [(eq << 13) | (src << 6) | dst, rng.next() & 0x00ff_ffff, rng.next() & 0x00ff_ffff];
    } else if rng.chance(4) {
        d.words.mode |= mode::COLOR_LOGIC_OP;
        d.words.logic_op = rng.below(16);
    }
    if rng.chance(4) {
        d.words.write_mask = (d.words.write_mask & !(0xf << write::COLOUR_SHIFT)) | (rng.below(16) << write::COLOUR_SHIFT);
    }
    if rng.chance(3) {
        d.words.mode |= mode::STENCIL_TEST;
        d.words.stencil = (rng.below(8) << 25) | (rng.below(6) << 22) | (rng.below(6) << 19) | (rng.below(6) << 16) | ((rng.next() & 0xff) << 8) | (rng.next() & 0xff);
        if rng.chance(2) {
            d.words.write_mask = (d.words.write_mask & !(0xff << write::STENCIL_SHIFT)) | ((rng.next() & 0xff) << write::STENCIL_SHIFT);
        }
    }
    d.words.draw_mask = [1, 4, 5][rng.below(3) as usize];
    if rng.chance(3) {
        d.depth_range = [rng.f(-0.1, 0.4), rng.f(0.5, 1.1)];
    }
    if rng.chance(3) {
        d.steps = [0, 1, -1, 1000, -1000, 1 << 24, -(1 << 24), 1 << 30][rng.below(8) as usize];
    }
    if rng.chance(3) {
        d.shade.alpha = Some((Compare::of(rng.below(8)), rng.below(4096)));
    }
    d
}

/// Draw `tris` under `d` on both sides.
fn draw(p: &mut Pair, d: &DrawState, smooth: bool, tris: &[Tri]) {
    let planes = p.planes();
    let mut st = BackendState::of(&d.words, planes.stencil.v.kind != super::super::view::Kind::None, !d.index);
    if d.to_aux {
        st.targets = aux_targets(st.targets, d.index);
    }
    st.store = st.select(&planes);
    let raster_words = RasterWords { mode: if smooth { 0 } else { mode::FLAT_SHADE }, ..p.raster };
    let mut rst = p.raster_state(&raster_words, d.depth_range);
    rst.offset_fill = true;
    rst.offset_steps = d.steps;
    let slot = Slot::new(&d.words, &planes, d.index, d.to_aux, &raster_words, d.shade.stipple.as_ref(), d.shade.background).unwrap_or_else(|e| panic!("{e:?}"));
    let (mode_word, alpha_word) = d.shade.words();
    let (ox, oy) = (p.ox, p.oy);
    let default_regs = TexRegs::default();
    let regs = d.tex.as_ref().map_or(&default_regs, |t| &t.0);
    let shader = ShaderState::of(&ShaderWords { mode: mode_word, alpha: alpha_word, ..Default::default() }, regs);
    let mem = p.cpu.ptr();
    let unit = d.tex.as_ref().map(|t| Unit { regs: &t.0, latch: &t.1, mem, index_mode: d.index });
    let tex_slot = d.tex.as_ref().map(|t| TexSlot::new(&t.0, &t.1));
    for t in tris {
        // The CPU walk and store.
        triangle_quads(&rst, &t.tri, None, |q| {
            let mut out = cpu_shade(t, q, &d.shade, unit.as_ref(), &shader);
            out.x = ox.wrapping_add(q.x);
            out.y = oy.wrapping_add(q.y);
            if out.cov != 0 {
                (st.store)(&st, &planes, &out);
            }
        });
        // The GPU record.
        if let Some((x0, y0, x1, y1)) = walk_bounds(&rst, &t.tri, None) {
            p.gpu.push_tri(t, ox, oy, (x0 + ox, y0 + oy, x1 + ox, y1 + oy), d.steps, d.depth_range, gl_cmd::DEPTH_SLACK, mode_word, alpha_word, &slot, tex_slot.as_ref().map(|t| (t, 0)), shader.specular);
        }
    }
}

/// Random texture registers: a 1D, 2D or 3D target of a few levels in
/// memory away from the destination, any wrap, filter, class and
/// environment, sometimes a border, a detail image, LOD limits, clamps,
/// a scale and bias or a colour table.
fn random_texture(rng: &mut Lcg, specular: bool) -> (TexRegs, Latch) {
    let mut r = TexRegs::default();
    let target = [tex::MODE_2D, tex::MODE_2D, tex::MODE_2D, tex::MODE_1D, tex::MODE_3D][rng.below(5) as usize];
    r.path = target | if specular { tex::MODE_SEPARATE_SPECULAR } else { 0 };
    let (ls, lt, lr) = (rng.range(1, 7) as u32, rng.range(1, 7) as u32, if target == tex::MODE_3D { rng.range(1, 4) as u32 } else { 0 });
    let detail = rng.chance(5);
    let k = rng.range(1, 4) as u32;
    r.sampler[0] = (ls << 10) | (lt << 5) | lr;
    if detail {
        r.sampler[0] |= (k << 25) | ((ls + k).min(31) << 20) | ((lt + k).min(31) << 15) | if rng.chance(2) { 0x8000_0000 } else { 0 };
    }
    let min = rng.below(6);
    let mag = if detail { 2 + rng.below(3) } else { rng.below(2) };
    let class = 1 + rng.below(6);
    let table = rng.chance(6);
    r.sampler[4] = (class << 23) | (if table { [20, 24][rng.below(2) as usize] } else { 0 } << 18) | (rng.below(4) << 12) | (rng.below(4) << 10) | (rng.below(4) << 8) | (min << 5) | (mag << 1) | table as u32;
    for a in 0..3 {
        r.sampler[1 + a] = if rng.chance(3) { rng.below(1 << 7) } else { 0x1ffff };
    }
    r.sampler[5] = rng.next() & 0x00ff_ffff;
    r.sampler[6] = (rng.next() & 0x00ff_ffff) | if rng.chance(4) { 1 << 24 } else { 0 };
    r.env[0] = 1 + rng.below(5);
    r.env[1] = rng.next() & 0x00ff_ffff;
    r.env[2] = rng.next() & 0x00ff_ffff;
    // LOD: a small bias, the limits around the chain.
    r.lod[0] = (rng.range(-512, 512) as u32) & 0x3fff;
    r.lod[1] = (rng.range(-512, 512) as u32) & 0x3fff;
    r.lod[2] = (rng.range(-15 << 8, 1 << 8) as u32) & 0x3fff;
    r.lod[3] = (rng.range(0, 15 << 8) as u32) & 0x3fff;
    // Levels: entries 0.. in two memory regions the destination never
    // reaches, a storage from the table, the pitch mostly automatic.
    let formats = [0u32, 11, 12, 13, 16, 17, 18, 32];
    let format = formats[rng.below(8) as usize];
    for i in 0..super::super::pipe::texture::LEVEL_ENTRIES as u32 {
        let base = [0x18000u32, 0x30000][rng.below(2) as usize] + rng.below(0x6000);
        let pitch = if rng.chance(4) { rng.range(1, 6) as u32 } else { 0 };
        let e = (i as usize) * 3;
        r.levels[e] = base;
        r.levels[e + 1] = (format << 20) | pitch | if target == tex::MODE_3D { rng.below(4) << 30 } else { 0 };
        r.levels[e + 2] = if target == tex::MODE_3D { rng.below(3) } else { 0 };
    }
    r.level0 = rng.below(4);
    if rng.chance(4) {
        for c in 0..4 {
            r.scale_bias[c * 2] = (rng.range(-8192, 8192) as u32) & 0xffff;
            r.scale_bias[c * 2 + 1] = (rng.range(-4096, 4096) as u32) & 0xffff;
        }
    }
    for t in 0..2 {
        for i in 0..256 {
            r.colour_table[t][i] = rng.next() & 0x00ff_ffff;
        }
    }
    for i in 0..256 {
        r.detail[i] = rng.next() & 0x00ff_f000;
    }
    let l = Latch::of(&r);
    (r, l)
}

#[test]
fn textured_triangles_sample_as_the_cpu_unit() {
    let Some(gpu) = gpu() else { return };
    let mut rng = Lcg(20);
    let mut p = Pair::new(&gpu, &mut rng, &RGBA_MODE);
    for round in 0..40 {
        let mut d = DrawState::plain().depth(7);
        if round % 3 == 0 {
            d = random_state(&mut rng);
        }
        d.specular = rng.chance(3);
        let (regs, latch) = random_texture(&mut rng, d.specular);
        d.tex = Some(Box::new((regs, latch)));
        let smooth = rng.chance(2);
        let st = p.raster_state(&p.raster.clone(), [0.0, 1.0]);
        let (ox, oy) = (p.ox, p.oy);
        let regs = &d.tex.as_ref().unwrap().0;
        let size = [12, 40, 150][rng.below(3) as usize];
        let t: Vec<Tri> = (0..15).filter_map(|_| tri_textured(&mut rng, &st, smooth, ox, oy, size, Some(regs))).collect();
        draw(&mut p, &d, smooth, &t);
    }
    p.check("textured triangles");
    let (_, prims) = p.gpu.counts();
    assert!(prims > 300, "{prims} textured records");
}


fn tris(rng: &mut Lcg, p: &mut Pair, smooth: bool, n: usize, size: i32) -> Vec<Tri> {
    let st = p.raster_state(&p.raster.clone(), [0.0, 1.0]);
    let (ox, oy) = (p.ox, p.oy);
    (0..n).filter_map(|_| tri_of(rng, &st, smooth, ox, oy, size)).collect()
}

#[test]
fn flat_triangles_store_as_the_cpu_pipeline() {
    let Some(gpu) = gpu() else { return };
    let mut rng = Lcg(1);
    let mut p = Pair::new(&gpu, &mut rng, &RGBA_MODE);
    p.clear_depth();
    let d = DrawState::plain().depth(1);
    for &size in &[6, 40, 300, 3000] {
        let t = tris(&mut rng, &mut p, false, 150, size);
        draw(&mut p, &d, false, &t);
    }
    p.check("flat triangles");
    let (flushes, prims) = p.gpu.counts();
    assert!(prims > 200 && flushes >= 1, "{prims} records in {flushes} batches");
}

#[test]
fn smooth_triangles_and_the_alpha_test() {
    let Some(gpu) = gpu() else { return };
    let mut rng = Lcg(2);
    let mut p = Pair::new(&gpu, &mut rng, &RGBA_MODE);
    p.clear_depth();
    for round in 0..6 {
        let mut d = DrawState::plain().depth(3);
        if round % 2 == 1 {
            d.shade.alpha = Some((Compare::of(rng.below(8)), rng.below(4096)));
        }
        if round >= 4 {
            d.depth_range = [0.2, 0.8];
            d.steps = -500;
        }
        let t = tris(&mut rng, &mut p, true, 120, [30, 200][round % 2]);
        draw(&mut p, &d, true, &t);
    }
    p.check("smooth triangles");
}

#[test]
fn blends_logic_ops_masks_and_stencil() {
    let Some(gpu) = gpu() else { return };
    let mut rng = Lcg(3);
    let mut p = Pair::new(&gpu, &mut rng, &RGBA_MODE);
    for _ in 0..40 {
        let d = random_state(&mut rng);
        let smooth = rng.chance(2);
        let size = [20, 120][rng.below(2) as usize];
        let t = tris(&mut rng, &mut p, smooth, 25, size);
        draw(&mut p, &d, smooth, &t);
    }
    p.check("random back-end states");
}

#[test]
fn polygon_stipples_with_and_without_a_background() {
    let Some(gpu) = gpu() else { return };
    let mut rng = Lcg(4);
    let mut p = Pair::new(&gpu, &mut rng, &RGBA_MODE);
    p.clear_depth();
    for round in 0..4 {
        let mut d = DrawState::plain().depth(1);
        d.shade.stipple = Some(std::array::from_fn(|_| rng.next()));
        if round % 2 == 1 {
            d.shade.background = Some([rng.unit(), rng.unit(), rng.unit(), rng.unit()]);
        }
        let smooth = round >= 2;
        let t = tris(&mut rng, &mut p, smooth, 60, 80);
        draw(&mut p, &d, smooth, &t);
    }
    p.check("stipples");
}

/// A clear on both sides: the CPU as gl_raster_ops() runs it without a
/// ring, the GPU as the ring's rectangles.
fn clear(p: &mut Pair, c: &ClearDraw, x0: i32, y0: i32, x1: i32, y1: i32) {
    let slot = Slot::clear(&c.planes, &p.raster).unwrap_or_else(|e| panic!("{e:?}"));
    let n = p.raster.clip_kept as usize;
    for r in &p.raster.clip_rect[..n] {
        let (rx0, ry0, rx1, ry1) = (x0.max(r.x0), y0.max(r.y0), x1.min(r.x1), y1.min(r.y1));
        if rx0 > rx1 || ry0 > ry1 {
            continue;
        }
        for y in ry0..=ry1 {
            c.span(y, rx0, rx1);
        }
        p.gpu.push(Rec::rect(rx0, ry0, rx1, ry1, c), &slot);
    }
}

#[test]
fn clears_and_cpu_shaded_quads_keep_the_order() {
    let Some(gpu) = gpu() else { return };
    let mut rng = Lcg(5);
    let mut p = Pair::new(&gpu, &mut rng, &RGBA_MODE);
    for round in 0..30 {
        let planes = p.planes();
        // A clear of some planes, under a colour mask and an id test now
        // and then.
        let full = rng.chance(2);
        let c = ClearDraw {
            planes,
            targets: [rng.chance(2) || round == 0, rng.chance(2)],
            colour: rng.chance(3).then(|| rng.next()),
            colour_mask: if full { u32::MAX } else { rng.next() },
            depth: rng.chance(2).then(|| rng.next() & ODSY_DEPTH24_MAX),
            stencil: rng.chance(2).then(|| ((rng.next() & 0xff) as u8, (rng.next() & 0xff) as u8)),
            id_value: (rng.next() & 0xff) as u8,
            id_mask: if rng.chance(3) { (rng.next() & 0xff) as u8 } else { 0 },
        };
        let (x0, y0) = (rng.range(-10, 200), rng.range(-10, 200));
        clear(&mut p, &c, x0, y0, x0 + rng.range(1, 200), y0 + rng.range(1, 200));
        // Triangles over it.
        let d = random_state(&mut rng);
        let t = tris(&mut rng, &mut p, false, 10, 60);
        draw(&mut p, &d, false, &t);
        // Quads shaded on the CPU, stored through the same state.
        let mut st = BackendState::of(&d.words, true, true);
        st.store = st.select(&planes);
        let raster_words = RasterWords { mode: mode::FLAT_SHADE, ..p.raster };
        let slot = Slot::new(&d.words, &planes, false, false, &raster_words, None, None).unwrap();
        for _ in 0..40 {
            let q = BackQuad {
                x: rng.range(0, 256) & !1,
                y: rng.range(0, 256) & !1,
                cov: (rng.next() & 0xf) as u8,
                zq: std::array::from_fn(|_| rng.next() & ODSY_DEPTH24_MAX),
                rgba: std::array::from_fn(|_| std::array::from_fn(|_| (rng.next() & 0xfff) as u16)),
                ..BackQuad::default()
            };
            (st.store)(&st, &planes, &q);
            p.gpu.push(Rec::frag(&q), &slot);
        }
    }
    p.check("clears, triangles and shaded quads");
}

#[test]
fn index_draws_share_words_between_pixels() {
    let Some(gpu) = gpu() else { return };
    let mut rng = Lcg(6);
    let mut p = Pair::new(&gpu, &mut rng, &OVERLAY_MODE);
    assert_eq!(p.dv.colour[1].kind, super::super::view::Kind::Byte);
    for round in 0..12 {
        let mut d = DrawState::plain();
        d.index = true;
        d.to_aux = round % 2 == 0;
        d.words.draw_mask = [4, 5][rng.below(2) as usize];
        d.words.write_mask = (d.words.write_mask & !write::INDEX_MASK) | if rng.chance(2) { write::INDEX_MASK } else { rng.next() & write::INDEX_MASK };
        if rng.chance(2) {
            d.words.mode |= mode::INDEX_LOGIC_OP;
            d.words.logic_op = rng.below(16);
        }
        let t = tris(&mut rng, &mut p, false, 40, 50);
        draw(&mut p, &d, false, &t);
        // A clear of the index plane under an id test.
        let planes = p.planes();
        let c = ClearDraw {
            planes,
            targets: [false, true],
            colour: Some(rng.next() & 0xff),
            colour_mask: if rng.chance(2) { u32::MAX } else { rng.next() & 0xff },
            depth: None,
            stencil: None,
            id_value: (rng.next() & 0xff) as u8,
            id_mask: if rng.chance(2) { 0x0f } else { 0 },
        };
        let (x0, y0) = (rng.range(0, 200), rng.range(0, 200));
        clear(&mut p, &c, x0, y0, x0 + rng.range(1, 60), y0 + rng.range(1, 60));
    }
    p.check("index draws into byte planes");
}

/// The depth word under depth ranges other than [0, 1] and with polygon
/// offsets, state by state, so a divergence names its range.
#[test]
fn depth_ranges_and_offsets() {
    let Some(gpu) = gpu() else { return };
    let mut rng = Lcg(7);
    let mut p = Pair::new(&gpu, &mut rng, &RGBA_MODE);
    let mut failed = vec![];
    for round in 0..24 {
        let mut d = DrawState::plain().depth(7);
        match round % 4 {
            0 => d.depth_range = [0.0, 1.0],
            1 => d.depth_range = [rng.f(-0.1, 0.4), rng.f(0.5, 1.1)],
            2 => d.depth_range = [rng.f(0.0, 0.4), 1.0],
            _ => d.depth_range = [0.0, rng.f(0.5, 1.1)],
        }
        if round >= 12 {
            d.steps = [0, 1, -1, 1000, -1000, 1 << 24, -(1 << 24), 1 << 30][rng.below(8) as usize];
        }
        let t = tris(&mut rng, &mut p, false, 30, 60);
        draw(&mut p, &d, false, &t);
        let got = p.gpu.read_words().unwrap();
        let n = got.iter().zip(p.cpu.words_mut().iter()).filter(|(g, w)| g != w).count();
        if n != 0 {
            failed.push(format!("round {round}: range {:?} steps {}: {n} words", d.depth_range, d.steps));
            // Resync so the next round stands alone.
            p.gpu.write_words(0, p.cpu.words_mut());
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// The coded colour fields: 10:10:10:2 and 4:4:4:4 and 5:5:5:1 texels, the
/// 12-bit lanes, two-byte indices, under random states, clears and shaded
/// quads, each pixel mode on its own board.
#[test]
fn coded_colour_fields_convert_as_the_cpu_codecs() {
    use super::super::view::Kind;
    let Some(gpu) = gpu() else { return };
    // Status words: 4-byte 10:10:10:2 in an 8-byte window of a 16-byte
    // pixel with depth; 12-bit lanes (16-byte window); 2-byte 4:4:4:4;
    // 2-byte 5:5:5:1; 2-byte index.
    let modes: [(u32, &str); 5] = [(0x6960, "packed10"), (0x6cd0, "lanes"), (0x65d0, "4444"), (0x65e0, "5551"), (0x8_65d0, "index16")];
    for (round, (status, name)) in modes.iter().enumerate() {
        let mut rng = Lcg(10 + round as u64);
        let pixel_mode = [RGBA_MODE[0], RGBA_MODE[1], *status, 0];
        let mut p = Pair::new(&gpu, &mut rng, &pixel_mode);
        assert!(matches!(p.dv.colour[0].kind, Kind::Coded(_)), "{name}: {:?}", p.dv.colour[0].kind);
        let index = *name == "index16";
        for _ in 0..12 {
            let mut d = random_state(&mut rng);
            d.index = index;
            if index {
                d.words.write_mask = (d.words.write_mask & !write::INDEX_MASK) | if rng.chance(2) { write::INDEX_MASK } else { rng.next() & write::INDEX_MASK };
            }
            let smooth = rng.chance(2);
            let t = tris(&mut rng, &mut p, smooth, 20, 70);
            draw(&mut p, &d, smooth, &t);
            let planes = p.planes();
            let c = ClearDraw {
                planes,
                targets: [rng.chance(2), rng.chance(2)],
                colour: Some(rng.next()),
                colour_mask: if rng.chance(2) { u32::MAX } else { rng.next() },
                depth: rng.chance(2).then(|| rng.next() & ODSY_DEPTH24_MAX),
                stencil: None,
                id_value: 0,
                id_mask: 0,
            };
            let (x0, y0) = (rng.range(0, 200), rng.range(0, 200));
            clear(&mut p, &c, x0, y0, x0 + rng.range(1, 60), y0 + rng.range(1, 60));
        }
        p.check(name);
    }
}

/// Blit runs: rows of pixels through `blit_pixel`, into RGBA and byte
/// planes under masks, with and without the window's tests, interleaved
/// with triangles, against the CPU's stores in the same order.
#[test]
fn blit_runs_store_as_the_cpu_paint_path() {
    use super::super::view::Kind;
    let Some(gpu) = gpu() else { return };
    for (round, mode) in [RGBA_MODE, OVERLAY_MODE].iter().enumerate() {
        let mut rng = Lcg(30 + round as u64);
        let mut p = Pair::new(&gpu, &mut rng, mode);
        let byte = p.dv.colour[0].kind == Kind::Byte;
        for _ in 0..30 {
            // A triangle or two between the runs.
            let d = random_state(&mut rng);
            let t = tris(&mut rng, &mut p, false, 2, 60);
            draw(&mut p, &d, false, &t);
            // Rows of pixels: some consecutive, some broken, into one or
            // both buffers, a byte plane under a mask.
            let planes = p.planes();
            let words = RasterWords { clip_rect: p.raster.clip_rect, clip_kept: p.raster.clip_kept, id_compare: p.raster.id_compare, ..Default::default() };
            let slot = Slot::clear(&planes, &words).unwrap();
            let window = rng.chance(2);
            let buffers = 1 + rng.below(3);
            let mask = if byte { rng.next() & 0xff } else { u32::MAX };
            // A logical operation now and then, with the index or RGB
            // result masks of paint_integer.
            let op = rng.chance(3).then(|| rng.below(16) as u8);
            let (and, or) = if rng.chance(2) { (0xfff, 0) } else { (u32::MAX, 0xff) };
            let own = rng.chance(4);
            let y = rng.range(-5, 260);
            let mut x = rng.range(-5, 240);
            for _ in 0..rng.range(1, 80) {
                if rng.chance(10) {
                    x += rng.range(2, 9);
                }
                let word = rng.next();
                let owned = !window || (x >= 0 && y >= 0 && (x as u32) < p.dv.colour[0].width && p.raster.clip_rect[..p.raster.clip_kept as usize].iter().any(|r| x >= r.x0 && x <= r.x1 && y >= r.y0 && y <= r.y1));
                for b in 0..2u32 {
                    if buffers & (1 << b) == 0 {
                        continue;
                    }
                    let rows = planes.colour[b as usize];
                    if owned {
                        let old = rows.load_word(x, y);
                        let val = match (op, old) {
                            (Some(o), Some(old)) => (super::super::logic::logic_op(o, word, old) & and) | or,
                            (Some(_), None) => u32::MAX, // nothing stored: the GPU returns too
                            (None, _) => word,
                        };
                        if op.is_some() && old.is_none() {
                        } else if byte {
                            if let Some(old) = rows.load1(x, y) {
                                rows.store1(x, y, (old & !(mask as u8)) | (val as u8 & mask as u8));
                            }
                        } else {
                            rows.store_word(x, y, val);
                        }
                    }
                    let view = if own { super::super::gpu_unit::BlitView::Own(Slot::own_view(&rows).unwrap()) } else { super::super::gpu_unit::BlitView::Slot(b) };
                    let key = super::super::gpu_unit::BlitKey { view, mask, window, op: op.map_or(0, |o| 0x100 | o as u32), and, or };
                    p.gpu.blit_pixel(&slot, &key, x, y, word);
                }
                x += 1;
            }
        }
        p.check(if byte { "blits into byte planes" } else { "blits" });
    }
}

/// The scan-out on the GPU against `Frame::compose`: random display
/// modes, lookup RAM, overlay modes and cursor over random memory, whole
/// frames compared.
#[test]
fn scanout_composes_as_the_cpu_frame() {
    use super::super::consts::{cursor, ODSY_GAMMA_GROUP};
    use super::super::frame::{pbj, Frame};
    use super::super::reader::DisplayRegs;
    use super::scanout::VproScanout;
    let Some(gpu) = gpu() else { return };
    let mut rng = Lcg(40);
    let mut p = Pair::new(&gpu, &mut rng, &RGBA_MODE);
    let (buf, words) = p.gpu.vram_buffer();
    let mut scan = VproScanout::new(&gpu, &buf, words).unwrap_or_else(|e| panic!("{e}"));
    for round in 0..24 {
        let mut regs = DisplayRegs::default();
        // The window-id and frame buffers of the test destination: 128 x 96
        // of 16-byte pixels (or 8 and 4 now and then), stride 16 tiles.
        let depth = [3u32, 3, 2, 1][rng.below(4) as usize];
        regs.pbj[pbj::OVERLAY_BASE] = WID_BASE;
        regs.pbj[pbj::PIXEL_BASE] = RGBA_MODE[0];
        regs.pbj[pbj::WIDTH] = [128, 97, 256][rng.below(3) as usize];
        regs.pbj[pbj::HEIGHT] = [96, 61, 128][rng.below(3) as usize];
        regs.pbj[pbj::STRIDE] = 16;
        regs.pbj[pbj::DEPTH] = depth;
        for id in 0..32 {
            // A mode word with naturally aligned colour fields, as the X
            // server programs them (a field across an 8-byte word is one
            // the model does not load); every fourth is RGB through the
            // gamma group.
            use super::super::frame::mode;
            // No 12-bit lanes in a 4-byte pixel: the model's guard lets a
            // 6-byte field across the pixel through.
            let (format, bytes) = [(mode::RGB4, 2u32), (mode::RGB5, 2), (mode::RGB8, 4), (mode::RGB10, 4), (mode::RGB12, 8), (0, 2), (1, 4)][rng.below(if depth >= 2 { 7 } else { 4 }) as usize];
            let units = if format == 1 { 2 } else if format == 0 { 1 } else { rng.below(8) };
            let at = |rng: &mut Lcg| (rng.below(16 / bytes) * bytes / 2) & 7;
            let group = if rng.chance(4) { ODSY_GAMMA_GROUP } else { rng.below(32) };
            let m = (units << mode::FIELD_UNITS_SHIFT) | (at(&mut rng) << mode::A_SHIFT) | (at(&mut rng) << mode::B_SHIFT) | (format << mode::FORMAT_SHIFT) | (group << 4) | (rng.next() & 0xf) | (rng.next() & 0xfc00_0000);
            regs.dispmode[id] = m;
        }
        for o in 0..8 {
            regs.overlay_mode[o] = rng.next();
        }
        for e in regs.lut.iter_mut() {
            *e = rng.next();
        }
        for c in regs.cursor.iter_mut() {
            *c = rng.next();
        }
        regs.cursor[cursor::POSITION as usize] = ((rng.range(-40, 140) as u32 & 0xffff) << 16) | (rng.range(-40, 110) as u32 & 0xffff);
        regs.cursor[cursor::CONTROL as usize] = match round % 4 {
            0 => 0,
            1 => cursor::CTL_ENABLE,
            2 => cursor::CTL_ENABLE | cursor::CTL_CROSSHAIR,
            _ => cursor::CTL_ENABLE | cursor::CTL_CHANNEL1,
        };
        let displayed = rng.next();
        let frame = Frame::snapshot(&regs, displayed).expect("a frame");
        let (w, h) = (frame.width as usize, frame.height as usize);
        let mut want = vec![0u32; w * h];
        frame.compose(p.cpu.ptr(), &regs, &mut want, w, h);
        let mut got = vec![0u32; w * h];
        scan.run(&frame, &regs, w as u32, h as u32, &mut got).unwrap_or_else(|e| panic!("{e}"));
        let diffs = want.iter().zip(&got).filter(|(a, b)| a != b).count();
        if diffs != 0 {
            let (i, (a, b)) = want.iter().zip(&got).enumerate().find(|(_, (a, b))| a != b).unwrap();
            panic!("round {round}: {diffs} pixels differ, first at ({}, {}): cpu {a:#08x} gpu {b:#08x}", i % w, i / w);
        }
    }
}

/// 10-bit (RGB10) and 12-bit (RGB12/lanes) scanout feed full channel
/// precision directly into the 1,536-entry gamma ramp, distinguishing
/// sub-8-bit values that 8-bit truncation would collapse, identically on
/// CPU (`Frame::compose`, `Frame::pixel`) and GPU (`VproScanout`).
#[test]
fn scanout_10bit_and_12bit_gamma_match_cpu_and_preserve_low_bits() {
    use super::super::consts::{ODSY_DID_MAIN_SHIFT, ODSY_GAMMA_BASE, ODSY_GAMMA_GROUP};
    use super::super::field::lanes_value;
    use super::super::frame::{mode, pbj, Frame};
    use super::super::reader::{gamma12_index, DisplayRegs};
    use super::super::vram::Surface;
    use super::scanout::VproScanout;

    let Some(gpu) = gpu() else { return };
    let mut rng = Lcg(901);
    let mut p = Pair::new(&gpu, &mut rng, &RGBA_MODE);
    let (buf, words) = p.gpu.vram_buffer();
    let mut scan = VproScanout::new(&gpu, &buf, words).unwrap_or_else(|e| panic!("{e}"));

    let mut regs = DisplayRegs::default();
    regs.pbj[pbj::OVERLAY_BASE] = WID_BASE;
    regs.pbj[pbj::PIXEL_BASE] = RGBA_MODE[0];
    regs.pbj[pbj::WIDTH] = 32;
    regs.pbj[pbj::HEIGHT] = 16;
    regs.pbj[pbj::STRIDE] = 16;
    regs.pbj[pbj::DEPTH] = 3; // 16-byte pixels
    // Window 1: RGB10 at offset 0 (4 bytes); Window 2: RGB12 lanes at offset 0 (8 bytes).
    regs.dispmode[1] = (2 << mode::FIELD_UNITS_SHIFT) | (mode::RGB10 << mode::FORMAT_SHIFT) | (ODSY_GAMMA_GROUP << 4);
    regs.dispmode[2] = (4 << mode::FIELD_UNITS_SHIFT) | (mode::RGB12 << mode::FORMAT_SHIFT) | (ODSY_GAMMA_GROUP << 4);

    // Distinct non-linear 1,536-entry gamma ramp where every entry has a unique
    // (R, G, B) triple so sub-8-bit differences are directly observable.
    for t in 0..0x600u32 {
        let r = ((t * 7 + 13) & 0xff) << 22;
        let g = ((t * 11 + 29) & 0xff) << 12;
        let b = ((t * 17 + 43) & 0xff) << 2;
        regs.lut[(ODSY_GAMMA_BASE + t) as usize] = r | g | b;
    }

    let fb = Surface::new(RGBA_MODE[0], 16, 4);
    let wid = Surface::new(WID_BASE, 16, 1);
    let mem = p.cpu.ptr();
    // RGB10 pixels with identical top 8 bits (0) but distinct bottom 2 bits: 0, 1, 2, 3.
    let rgb10_samples: [(u32, u32, u32); 4] = [(0, 1, 2), (1, 2, 3), (2, 3, 0), (0x3fd, 0x3fe, 0x3ff)];
    for (x, &(r10, g10, b10)) in rgb10_samples.iter().enumerate() {
        let packed = (r10 << 22) | (g10 << 12) | (b10 << 2) | 3;
        mem.store(fb.offset(x as u32, 0), 4, packed as u64);
        mem.store(wid.offset(x as u32, 0), 1, 1 << ODSY_DID_MAIN_SHIFT);
    }
    // RGB12 lane pixels covering all three piecewise ranges (<0x200, 0x200..0x400, >=0x400).
    let rgb12_samples: [[u16; 4]; 4] = [
        [0x000, 0x001, 0x002, 0xfff],
        [0x003, 0x007, 0x1ff, 0xfff],
        [0x200, 0x202, 0x3fe, 0xfff],
        [0x400, 0x804, 0xffc, 0xfff],
    ];
    for (x, &lanes) in rgb12_samples.iter().enumerate() {
        mem.store(fb.offset(x as u32, 1), 6, lanes_value(lanes));
        mem.store(wid.offset(x as u32, 1), 1, 2 << ODSY_DID_MAIN_SHIFT);
    }
    p.gpu.write_words(0, p.cpu.words_mut());

    let frame = Frame::snapshot(&regs, 0).expect("a frame");
    let mut cpu_out = vec![0u32; 32 * 16];
    frame.compose(mem, &regs, &mut cpu_out, 32, 16);
    let mut gpu_out = vec![0u32; 32 * 16];
    scan.run(&frame, &regs, 32, 16, &mut gpu_out).unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(cpu_out, gpu_out, "CPU and GPU scanout disagree on RGB10/RGB12 gamma");

    // Verify sub-8-bit channels actually reached distinct gamma ramp entries.
    let expect_gamma = |r12: u32, g12: u32, b12: u32| {
        let lr = regs.lut_rgb(ODSY_GAMMA_BASE + gamma12_index(r12)) & 0x00ff_0000;
        let lg = regs.lut_rgb(ODSY_GAMMA_BASE + gamma12_index(g12)) & 0x0000_ff00;
        let lb = regs.lut_rgb(ODSY_GAMMA_BASE + gamma12_index(b12)) & 0x0000_00ff;
        lr | lg | lb
    };
    for (x, &(r10, g10, b10)) in rgb10_samples.iter().enumerate() {
        let w10 = |c: u32| (c << 2) | (c >> 8);
        let want = expect_gamma(w10(r10), w10(g10), w10(b10));
        assert_eq!(cpu_out[x], want, "RGB10 pixel {x}");
        assert_eq!(frame.pixel(mem, x as u32, 0), want, "RGB10 Frame::pixel {x}");
    }
    assert_ne!(cpu_out[0], cpu_out[1], "RGB10 low 2 bits must not collapse");
    for (x, &lanes) in rgb12_samples.iter().enumerate() {
        let want = expect_gamma(lanes[0] as u32, lanes[1] as u32, lanes[2] as u32);
        assert_eq!(cpu_out[32 + x], want, "RGB12 pixel {x}");
        assert_eq!(frame.pixel(mem, x as u32, 1), want, "RGB12 Frame::pixel {x}");
    }
    assert_ne!(cpu_out[32], cpu_out[33], "RGB12 low 4 bits must not collapse");
}

/// Zoomed `GL_COLOR_INDEX` draws sample a 2-byte `FIELD_ONE` (format index 10)
/// scratch texture in colour-index mode (`index = true`), delivering the exact
/// 12-bit index through `glIndexMask` identically on CPU and GPU.
#[test]
fn zoomed_color_index_texture_draw_matches_cpu() {
    use super::super::consts::{tex, write};
    use super::super::vram::Surface;

    let Some(gpu) = gpu() else { return };
    let mut rng = Lcg(902);
    // 2-byte colour-index destination window (`index16`).
    let pixel_mode = [RGBA_MODE[0], RGBA_MODE[1], 0x8_65d0, 0];
    let mut p = Pair::new(&gpu, &mut rng, &pixel_mode);

    // 4x4 class-17 index scratch texture at TEX_BASE_UNITS (2-byte pixels, pitch 2 tiles).
    const TEX_BASE_UNITS: u32 = 0x2000;
    let src_surf = Surface::new(TEX_BASE_UNITS, 2, 1);
    let indices: [u32; 16] = [
        0x000, 0x001, 0x0ff, 0x100, 0x123, 0x456, 0x789, 0xabc,
        0xdef, 0xf00, 0x0f0, 0x00f, 0x807, 0x555, 0xaaa, 0xfff,
    ];
    for y in 0..4u32 {
        for x in 0..4u32 {
            p.cpu.ptr().store(src_surf.offset(x, y), 2, indices[(y * 4 + x) as usize] as u64);
        }
    }
    p.gpu.write_words(0, p.cpu.words_mut());

    // Format index 10 (L12 -> 2B FIELD_ONE), 2D 4x4 (log2=2,2), NEAREST, CLAMP_TO_EDGE, REPLACE.
    let mut r = TexRegs::default();
    r.path = tex::MODE_2D;
    r.sampler[0] = (2 << 10) | (2 << 5);
    r.sampler[4] = (2 << 23) | (1 << 12) | (1 << 10); // CLASS_LUMINANCE, clamp-to-edge, nearest
    r.env[0] = 1; // ENV_REPLACE
    r.levels[0] = TEX_BASE_UNITS;
    r.levels[1] = (10 << 20) | 2; // format index 10, pitch 2
    let l = Latch::of(&r);

    // Draw a 3x zoomed quad (12x12) over window pixels (16..28, 16..28), first unmasked, then masked.
    for (mask, y_off) in [(write::INDEX_MASK, 16.0f32), (0x807, 40.0f32)] {
        let d = DrawState {
            words: BackendWords { write_mask: mask, draw_mask: 3, ..Default::default() },
            index: true,
            tex: Some(Box::new((r.clone(), l.clone()))),
            ..DrawState::plain()
        };
        let qv = |x: f32, y: f32, s: f32, t: f32| RasterVertex {
            x: (x * 256.0) as i64,
            y: (y * 256.0) as i64,
            z: 0.5,
            depth_w: 1.0,
            inv_w: 1.0,
            rgba: [0.0, 0.0, 0.0, 1.0],
            tex: [s as f64, t as f64, 0.0, 1.0],
            ..Default::default()
        };
        let (x0, y0, x1, y1) = (16.0, y_off, 28.0, y_off + 12.0);
        let quad = [qv(x0, y0, 0.0, 0.0), qv(x1, y0, 1.0, 0.0), qv(x1, y1, 1.0, 1.0), qv(x0, y1, 0.0, 1.0)];
        let tri_of = |a: RasterVertex, b: RasterVertex, c: RasterVertex| {
            let v = [a, b, c];
            let area = v[0].edge(&v[1], v[2].x, v[2].y);
            Tri {
                tri: Triangle::setup(v.map(|r| (r.x, r.y)), v.map(|r| r.z), v.map(|r| r.depth_w), area, true),
                live: std::ptr::null(),
                rgba12: [[0, 0, 0, fixed::MAX]; 3],
                flat12: [0, 0, 0, fixed::MAX],
                spec12: [[0; 3]; 3],
                flat_spec12: [0; 3],
                smooth: false,
                tex: TriTex::setup(&v.map(|r| [r.tex[0], r.tex[1], 0.0, 1.0]), [false, false]),
                inv_w: [1.0; 3],
                clip: [[0.0; 6]; 3],
                planes: false,
            }
        };
        let t0 = tri_of(quad[0], quad[1], quad[2]);
        let t1 = tri_of(quad[0], quad[2], quad[3]);
        draw(&mut p, &d, false, &[t0, t1]);
        // Check that unmasked pixels landed with the exact 12-bit source index.
        if mask == write::INDEX_MASK {
            let planes = p.planes();
            for sy in 0..4usize {
                for sx in 0..4usize {
                    let px = p.ox + 16 + (sx * 3 + 1) as i32;
                    let py = p.oy + 16 + (sy * 3 + 1) as i32;
                    assert_eq!(planes.colour[0].load_word(px, py), Some(indices[sy * 4 + sx]), "zoomed index ({sx},{sy})");
                }
            }
        }
    }
    p.check("zoomed COLOR_INDEX texture draw");
}

/// Mode 1 (`0x3e00`/`0x3e10`) and Mode 2 (`0x042` + `0x005` bit 6) pixel-map
/// LUTs on `copy_block` (`0x2031`), plus `glIndexMask` (`0x052` bits 11:0) on
/// both `copy_block` and `paint_pixel`, match bit-for-bit between CPU and GPU.
#[test]
fn pixel_map_luts_and_index_mask_match_cpu_and_gpu() {
    use super::super::board::Board;
    use super::super::clip::ClipRect;
    use super::super::consts::{reg, tex, write};
    use super::super::field::{Codec, Field, FIELD_FOUR, FIELD_INDEX};
    use super::super::gfx_display::RasterUnit;
    use super::super::vram::Surface;

    let make_board = |unit: RasterUnit| -> Result<Box<Board>, String> {
        let mut b = Board::new("v12", 11).unwrap();
        b.allocate().unwrap();
        if unit == RasterUnit::Wgpu {
            b.enable_gpu(&iris_display::wgpu::GpuOptions::default())?;
        }
        b.win.clip_rect[0] = ClipRect { x0: 0, y0: 0, x1: 255, y1: 255 };
        b.win.clip_kept = 1;
        b.draw_mask = 1;
        Ok(b)
    };

    // No GPU, or one on a backend VPro refuses (GL), is a skip.
    let Some(mut wgpu_b) = iris_display::wgpu::test_gpu::or_skip(make_board(RasterUnit::Wgpu)) else { return };
    let mut cpu = make_board(RasterUnit::Cpu).unwrap();

    // Write Mode 2 4096-entry LUT at VRAM unit base 0x4000 (256x16x8B surface)
    // using the exact texel bijection from ignore/odsy pixel-paths.md.
    const LUT2_BASE: u32 = 0x4000;
    const SRC_RGBA_BASE: u32 = 0x1000;
    const SRC_IDX_BASE: u32 = 0x1800;
    const DST_RGBA_BASE: u32 = 0x2000;
    const DST_IDX_BASE: u32 = 0x2800;

    let populate = |b: &mut Board| {
        let mem = b.vram.ptr();
        let lut_surf = Surface::new(LUT2_BASE, 16, 3);
        for entry in 0..4096u32 {
            let lanes12 = [
                ((entry * 5 + 17) & 0xfff),
                ((entry * 13 + 73) & 0xfff),
                ((entry * 29 + 191) & 0xfff),
                ((entry * 3 + 0x800) & 0xfff),
            ];
            for lane in 0..4u32 {
                let tx = (((entry >> 7) & 0xf) << 4) | (((entry >> 2) & 7) << 1) | (lane & 1);
                let tr = (((entry >> 5) & 3) << 2) | (((entry >> 11) & 1) << 1) | ((lane >> 1) & 1);
                let tc = entry & 3;
                mem.store(lut_surf.offset(tx, tr) + 2 * tc as u64, 2, ((lanes12[lane as usize] << 4) & 0xffff) as u64);
            }
        }
        let src_rgba = Surface::new(SRC_RGBA_BASE, 2, 2);
        let src_idx = Surface::new(SRC_IDX_BASE, 2, 1);
        for y in 0..4u32 {
            for x in 0..4u32 {
                let i = y * 4 + x;
                let rgba = ((i * 17) << 24) | (((i * 23 + 11) & 0xff) << 16) | (((i * 31 + 5) & 0xff) << 8) | ((i * 13 + 7) & 0xff);
                mem.store(src_rgba.offset(x, y), 4, rgba as u64);
                let idx = (i * 257 + 0x15) & 0xfff;
                mem.store(src_idx.offset(x, y), 2, idx as u64);
            }
        }
        // Seed destination index buffer with 0x5a5 so masked writes visibly preserve unmasked bits.
        let dst_idx = Surface::new(DST_IDX_BASE, 2, 1);
        for y in 0..8u32 {
            for x in 0..8u32 {
                mem.store(dst_idx.offset(x, y), 2, 0x5a5);
            }
        }
        // Load Mode 1 256-entry colour table.
        for i in 0..256usize {
            let r12 = ((255 - i) as u32) << 4;
            let g12 = (((i * 3 + 7) & 0xff) as u32) << 4;
            let b12 = (((i ^ 0x5a) & 0xff) as u32) << 4;
            let a12 = (((i + 0x40) & 0xff) as u32) << 4;
            let t = b.tex_mut();
            t.colour_table[0][i] = (r12 << 12) | g12;
            t.colour_table[1][i] = (b12 << 12) | a12;
        }
    };
    populate(&mut cpu);
    populate(&mut wgpu_b);

    let run_ops = |b: &mut Board| {
        let do_copy = |b: &mut Board, ops: [u32; 8]| {
            b.cmd.operand[..8].copy_from_slice(&ops);
            b.copy_block();
        };

        // 1) Mode 1 (256-entry colour table) copy: RGBA8 memory -> RGBA8 memory, transform bit 27 set.
        b.pixel_mode = [DST_RGBA_BASE, 2, 0x0800_24d0, 0];
        b.tex_mut().sampler[4] = (6 << 20) | 1; // RGBA colour table enabled
        do_copy(b, [
            SRC_RGBA_BASE,
            0,
            (2 << 16) | 2,
            (4 << 16) | 4,
            (1 << 16) | (1 << 13) | 0x42, // 4B pixel, 4B field, RGBA8
            DST_RGBA_BASE,
            0,
            (1 << 27) | (1 << 16) | (1 << 13) | 0x4b,
        ]);
        b.tex_mut().sampler[4] = 0;

        // 2) Mode 2 (4096-entry 0x042 VRAM table): COLOR_INDEX scratch (0x08 / FIELD_ONE) -> RGBA8 at (8, 0).
        b.pixel_map_lut = [LUT2_BASE, 6];
        b.tex_mut().path = tex::MODE_PIXEL_MAP_LUT;
        do_copy(b, [
            SRC_IDX_BASE,
            0,
            (2 << 16) | 2,
            (4 << 16) | 4,
            0x08, // 2B pixel, 2B field, FIELD_ONE (class 17 index scratch)
            DST_RGBA_BASE,
            8,
            (1 << 27) | (1 << 16) | (1 << 13) | 0x4b,
        ]);

        // 3) Mode 2 (4096-entry 0x042 VRAM table): COLOR_INDEX scratch (0x71 / FIELD_INDEX) -> 12-bit index drawable under glIndexMask = 0x807.
        b.pixel_mode = [DST_IDX_BASE, 2, 0x0008_0400, 0]; // 2B index surface
        b.draw_word = DST_IDX_BASE;
        b.gl_write_mask = (b.gl_write_mask & !write::INDEX_MASK) | 0x807;
        do_copy(b, [
            SRC_IDX_BASE,
            0,
            (2 << 16) | 2,
            (4 << 16) | 4,
            0x71, // 2B pixel, 2B field, FIELD_INDEX
            super::super::vram::DRAWABLE | 0x10,
            0,
            (1 << 27) | 0x01, // transform + WRITE_FORMAT_COLOR_INDEX
        ]);

        // 4) Raw COLOR_INDEX copy into index drawable at (4, 0) under glIndexMask = 0x0f0.
        b.tex_mut().path = 0;
        b.gl_write_mask = (b.gl_write_mask & !write::INDEX_MASK) | 0x0f0;
        do_copy(b, [
            SRC_IDX_BASE,
            0,
            (2 << 16) | 2,
            (4 << 16) | 4,
            0x71,
            super::super::vram::DRAWABLE | 0x10,
            4,
            0x01, // raw index copy
        ]);

        // 5) paint_pixel into index drawable at (0..4, 4) under glIndexMask = 0xf03.
        b.gl_write_mask = (b.gl_write_mask & !write::INDEX_MASK) | 0xf03;
        for x in 0..4i64 {
            b.paint_pixel(x, 4, 0xabc);
        }
        // Force a reg::PIXEL_MAP_LUT command write path check too.
        b.cmd.operand[0] = 0x1234;
        b.cmd.operand[1] = 6;
        b.cmd_dispatch(reg::PIXEL_MAP_LUT);
        assert_eq!(b.pixel_map_lut, [0x1234, 6]);
    };

    run_ops(&mut cpu);
    run_ops(&mut wgpu_b);
    wgpu_b.gpu_sync_for(Observation::Validation);

    // Compare RGBA8 destination (Mode 1 at x=0..4, Mode 2 at x=8..12).
    let dst_rgba = Surface::new(DST_RGBA_BASE, 2, 2);
    let f_rgba = Field { at: 0, codec: Codec::Texel { bytes: 4, field: FIELD_FOUR } };
    for y in 0..4u32 {
        for x in (0..4u32).chain(8..12u32) {
            let cw = f_rgba.load(cpu.vram.ptr().load(dst_rgba.offset(x, y), 4));
            let gw = f_rgba.load(wgpu_b.vram.ptr().load(dst_rgba.offset(x, y), 4));
            assert_eq!(cw, gw, "RGBA8 mismatch at ({x},{y}): cpu {cw:#010x} gpu {gw:#010x}");
            assert_ne!(cw, 0, "expected non-zero LUT output at ({x},{y})");
        }
    }
    // Compare 12-bit index destination (Mode 2 + mask at x=0..4 y=0..4, raw + mask at x=4..8 y=0..4, paint_pixel + mask at x=0..4 y=4).
    let dst_idx = Surface::new(DST_IDX_BASE, 2, 1);
    let f_idx = Field { at: 0, codec: Codec::Texel { bytes: 2, field: FIELD_INDEX } };
    for y in 0..5u32 {
        for x in 0..8u32 {
            let cw = f_idx.load(cpu.vram.ptr().load(dst_idx.offset(x, y), 2));
            let gw = f_idx.load(wgpu_b.vram.ptr().load(dst_idx.offset(x, y), 2));
            assert_eq!(cw, gw, "index mismatch at ({x},{y}): cpu {cw:#05x} gpu {gw:#05x}");
        }
    }
    // Verify paint_pixel masked 0xabc into seeded 0x5a5 under 0xf03 -> (0x5a5 & !0xf03) | (0xabc & 0xf03) = 0xaa4.
    assert_eq!(f_idx.load(cpu.vram.ptr().load(dst_idx.offset(0, 4), 2)), (0x5a5 & !0xf03) | (0xabc & 0xf03));
}
