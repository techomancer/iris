//! The fragment kernels: the engine's block kernels, one function per
//! pipeline key, built into the binary for the common keys (`native.rs`,
//! `shapes.rs`, in every build) and compiled with Cranelift for the rest
//! (`crm-jit`), as the IMPACT raster JIT does (`mgras::rss_jit`). Triangles (`TriFrag::block`), GL lines and shaded
//! points (`LineFrag::block`) and register-colour primitives, the X
//! server's points, lines and fills (`PaintFrag::block`), each have one.
//!
//! The interpreter decides at every pixel what each stage does, from the
//! decoded fragment state. A compiled kernel decides it once: what shapes
//! the pipeline (pixel format and where a narrow pixel sits, shading,
//! texturing, dithering, fog, the alpha, stencil and depth tests, blending,
//! the logic op, plane mask and byte lanes) is a `Key`, and the kernel for
//! that key is straight-line code for exactly that pipeline. What the
//! pipeline only reads (planes, reference colours, test references, masks,
//! constant colours, the texture's size and where its levels are) is a
//! `Ctx`, built once per primitive.
//!
//! A kernel draws one 8x8 block: `f(ctx, base, colour, depth, bx, by,
//! mask, extra)`, `base` the memory window and `colour` / `depth` the guest
//! offsets of the block's top-left pixel in each buffer. It evaluates the
//! interpreter's integer expressions, so its memory is identical
//! (`tests.rs` sweeps keys against the interpreter). It makes no calls.
//! Triangle kernels step their planes across the block instead of
//! evaluating each at every pixel (`kernels.rs`).
//!
//! Blocks whose tiles are not mapped stay with the interpreter, as do
//! copies, which run on the raster thread.
//!
//! Kernels are compiled on one background thread and kept for the life of
//! the process; a primitive whose kernel is not ready yet, or that a build
//! without a compiler has no kernel for, runs in the interpreter.
//! `IRIS_CRM_JIT=off|async|sync` picks the mode (`re jit` changes it);
//! `IRIS_NO_JIT` stops the compiling and leaves the built-in kernels.

#[cfg(feature = "crm-jit")]
#[macro_use]
mod compiler;
#[cfg(feature = "crm-jit")]
mod kernels;
#[macro_use]
mod native;
mod shapes;
#[cfg(feature = "crm-jit")]
mod tex;
#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
#[cfg(feature = "crm-jit")]
use std::sync::mpsc::{self, SyncSender};
use std::sync::{Mutex, OnceLock, RwLock};

use crate::dev::crime::mem::RamWindow;

/// The kernel ABI: state and primitive contexts, memory base, colour and depth block offsets,
/// block origin, mask, and the FG mask or coverage array (`Compiled::run`).
pub(in crate::dev::crime::re) type KernelFn = unsafe extern "C" fn(*const SCtx, *const Ctx, *mut u8, u64, u64, u64, u64, u64, u64);

/// The ordered dither matrix (`CrimeRe::dither_to`), entry (x & 3, y & 3)
/// in nibble 4 (y & 3) + (x & 3).
pub(in crate::dev::crime::re) const DITHER_NIBBLES: u64 = {
    const M: [[u64; 4]; 4] = [[1, 9, 5, 13], [11, 3, 15, 7], [4, 12, 0, 8], [14, 6, 10, 2]];
    let mut v = 0u64;
    let mut y = 0;
    while y < 4 {
        let mut x = 0;
        while x < 4 {
            v |= M[y][x] << (4 * (4 * y + x));
            x += 1;
        }
        y += 1;
    }
    v
};

/// Interpreter only.
pub(in crate::dev::crime::re) const MODE_OFF: u32 = 1;
/// Compile in the background; the interpreter draws until a kernel is ready.
pub(in crate::dev::crime::re) const MODE_ASYNC: u32 = 0;
/// Compile on first use and wait (tests, comparisons).
pub(in crate::dev::crime::re) const MODE_SYNC: u32 = 2;

static MODE: OnceLock<AtomicU32> = OnceLock::new();

fn mode_cell() -> &'static AtomicU32 {
    MODE.get_or_init(|| {
        let m = match std::env::var("IRIS_CRM_JIT").as_deref() {
            Ok("off") | Ok("0") => MODE_OFF,
            Ok("sync") => MODE_SYNC,
            Ok("async") | Ok("on") | Ok("1") => MODE_ASYNC,
            // Unit tests stay on the interpreter unless asked.
            _ if cfg!(test) => MODE_OFF,
            _ => MODE_ASYNC,
        };
        AtomicU32::new(m)
    })
}

pub(in crate::dev::crime::re) fn mode() -> u32 {
    mode_cell().load(Relaxed)
}

/// Set the mode (`re jit`).
pub(in crate::dev::crime::re) fn set_mode(m: u32) {
    mode_cell().store(m, Relaxed);
}

/// Whether keys the binary has no kernel for are compiled: only with
/// Cranelift built in (`crm-jit`) and the host allowing JIT code
/// (`IRIS_NO_JIT` unset). The built-in kernels are ordinary code and run
/// either way.
fn may_compile() -> bool {
    static MAY: OnceLock<bool> = OnceLock::new();
    *MAY.get_or_init(|| cfg!(feature = "crm-jit") && std::env::var_os("IRIS_NO_JIT").is_none())
}

/// Primitives drawn by a kernel / by the interpreter while theirs compiled /
/// that no kernel covers.
pub(in crate::dev::crime::re) static HITS: AtomicU64 = AtomicU64::new(0);
pub(in crate::dev::crime::re) static MISSES: AtomicU64 = AtomicU64::new(0);
pub(in crate::dev::crime::re) static DECLINED: AtomicU64 = AtomicU64::new(0);
/// Lines and register-colour primitives of `SMALL` pixels or fewer, left to
/// the interpreter: setting a kernel up costs more than they draw.
pub(in crate::dev::crime::re) static SMALL_PRIMS: AtomicU64 = AtomicU64::new(0);
/// Store lookups that found a built-in kernel (each primitive's lookup
/// after the first of a run hits the thread's last kernel instead).
pub(in crate::dev::crime::re) static NATIVE_HITS: AtomicU64 = AtomicU64::new(0);
pub(in crate::dev::crime::re) const SMALL: u64 = 16;

/// Where a pixel narrower than its word sits (`pipe::Narrow`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub(in crate::dev::crime::re) enum Nar {
    #[default]
    Word,
    /// A1R5G5B5 at this byte offset.
    Half(u8),
    /// RG3B2 at this byte offset.
    Byte332(u8),
}

/// How a kernel writes its pixels: the destination's format and
/// `CrimeRe::put`'s stages.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub(in crate::dev::crime::re) struct OutKey {
    /// Bytes per pixel word of the destination (1, 2 or 4).
    pub bd: u8,
    /// BufMode pixel type (7:4).
    pub ptype: u8,
    pub nar: Nar,
    pub logic: Option<u8>,
    pub plane_mask: bool,
    /// Some byte lanes disabled (draw mode 6:3 not 0xf): `Ctx::lanes`.
    pub lanes: bool,
}

/// What shapes texturing (`Texture::sample`, `CrimeRe::tex_env`); the map's
/// size and where its levels are come from the context.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub(in crate::dev::crime::re) struct TexKey {
    /// Texture.mode 23:20.
    pub typ: u8,
    /// Bytes a texel, 2 or 4.
    pub bpt: u8,
    pub repeat_s: bool,
    pub repeat_t: bool,
    /// Magnification filter linear.
    pub mag_linear: bool,
    /// Minification filter (Texture.mode 9:7).
    pub min_filter: u8,
    pub subtiled: bool,
    /// Texture function (Texture.mode 1:0).
    pub env: u8,
    /// `TEX_TRUNC`, `TEX_ENV_TRUNC`, `TEX_WEIGHT_BITS`.
    pub trunc: u8,
    pub env_trunc: bool,
    pub wbits: u8,
    /// Whether the level of detail can change the sample (else it is not
    /// computed: it has no other effect).
    pub lod: bool,
}

/// What shapes a triangle's fragment pipeline: everything the
/// interpreter's `TriFrag::fragment` branches on.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub(in crate::dev::crime::re) struct TriKey {
    pub out: OutKey,
    pub smooth: bool,
    pub shaded: bool,
    pub dither: bool,
    pub fog: bool,
    /// The alpha test's function.
    pub atest: Option<u8>,
    /// Blend register (op 11:8, factors 7:0).
    pub blend: Option<u16>,
    /// Depth test: function and whether it writes.
    pub depth: Option<(u8, bool)>,
    /// Stencil test: function, and the fail, depth-fail and pass ops.
    pub stencil: Option<[u8; 4]>,
    pub tex: Option<TexKey>,
}

impl TriKey {
    /// Whether a pixel needs its colour as RGBA before the depth test
    /// (`TriFrag::needs_rgba`).
    pub fn needs_rgba(&self) -> bool {
        self.atest.is_some() || self.blend.is_some() || self.dither || self.fog
    }
}

/// What shapes a GL line's (or shaded point's) pipeline: `LineFrag::block`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub(in crate::dev::crime::re) struct LineKey {
    pub out: OutKey,
    pub smooth: bool,
    /// Major axis y.
    pub steep: bool,
    pub dither: bool,
    pub blend: Option<u16>,
    pub depth: Option<(u8, bool)>,
    pub aa: bool,
    pub tex: Option<TexKey>,
}

/// A register-colour primitive (`PaintFrag`): X points, lines, fills.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub(in crate::dev::crime::re) struct PaintKey {
    pub out: OutKey,
    pub dither: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(in crate::dev::crime::re) enum Key {
    Tri(TriKey),
    Line(LineKey),
    Paint(PaintKey),
    /// Test only: the texture coordinates of `Ctx::sqp`, `tqp` and `qp`'s
    /// starts, as two i64 at the colour offset (`compiler::E::st_probe`).
    #[cfg(test)]
    StProbe,
}

impl Key {
    fn out(&self) -> OutKey {
        match self {
            Key::Tri(k) => k.out,
            Key::Line(k) => k.out,
            Key::Paint(k) => k.out,
            #[cfg(test)]
            Key::StProbe => OutKey::default(),
        }
    }

    /// Whether the kernel reads the depth/stencil block.
    fn zbuf(&self) -> bool {
        match self {
            Key::Tri(k) => k.depth.is_some() || k.stencil.is_some(),
            Key::Line(k) => k.depth.is_some(),
            Key::Paint(_) => false,
            #[cfg(test)]
            Key::StProbe => false,
        }
    }
}

/// A plane in register units (`tri::Plane`).
#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub(in crate::dev::crime::re) struct CtxPlane {
    pub v0: i64,
    pub dx: i64,
    pub dy: i64,
}

/// What a kernel reads of its primitive: one per primitive, in the pool
/// slot. A line keeps its first major pixel in `rx`, and its colour,
/// depth and texture starts and slopes along the major axis in the planes'
/// `v0` and `dx`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub(in crate::dev::crime::re) struct Ctx {
    pub rx: i64,
    pub ry: i64,
    pub shade: [CtxPlane; 4],
    pub zp: CtxPlane,
    pub fogp: CtxPlane,
    pub sqp: CtxPlane,
    pub tqp: CtxPlane,
    pub qp: CtxPlane,
    /// The texture coordinate scale shifts (0 or 4).
    pub ks: i64,
    pub kt: i64,
    pub cref: [u32; 4],
    pub flat: u32,
    /// A line's end coverage (Antialias.cov).
    pub ends: u32,
    /// A line's last major pixel.
    pub s1: i64,
    /// Register colours: FG and BG as pixels, and as RGBA for dithering.
    pub fgv: u32,
    pub bgv: u32,
    pub fgc: [u32; 4],
    pub bgc: [u32; 4],
}

/// What a kernel reads of the render state: one per render-state version
/// (`state.rs`), filled the first time a kernel is set up under it
/// (`fill_sctx`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(in crate::dev::crime::re) struct SCtx {
    /// Filled for this version.
    pub built: bool,
    pub aref: u32,
    /// The blend constant's channels, R first.
    pub bconst: [u32; 4],
    /// The fog colour's channels, R first.
    pub fogc: [u32; 4],
    pub sref: u32,
    pub svmask: u32,
    pub swmask: u32,
    /// The plane mask as `put` applies it to this destination's pixels.
    pub cmask: u32,
    /// `put`'s byte-lane mask for a pixel at address & 3.
    pub lanes: [u32; 4],
    /// Texturing: the texture TLB's tile bases (`Tiles`, 128 entries,
    /// `usize::MAX` invalid), the base level's log2 size, the last level,
    /// the environment colour, and each level's start and tile-grid stride.
    pub tex_tiles: *const usize,
    pub uw: i64,
    pub vw: i64,
    pub max_level: i64,
    pub envc: [u32; 4],
    pub lvl_start: [u32; 16],
    pub lvl_stride: [u32; 16],
    /// Always zero: what an unmapped texel reads.
    pub zero: u64,
}

// SAFETY: `tex_tiles` points into the engine's tile tables, which change
// only with nothing queued; it is only read.
unsafe impl Send for SCtx {}
unsafe impl Sync for SCtx {}

impl Default for SCtx {
    fn default() -> Self {
        SCtx {
            built: false,
            aref: 0,
            bconst: [0; 4],
            fogc: [0; 4],
            sref: 0,
            svmask: 0,
            swmask: 0,
            cmask: 0,
            lanes: [0; 4],
            tex_tiles: std::ptr::null(),
            uw: 0,
            vw: 0,
            max_level: 0,
            envc: [0; 4],
            lvl_start: [0; 16],
            lvl_stride: [0; 16],
            zero: 0,
        }
    }
}

/// Fill a version's state context from registers `r` (whose render-state
/// words are the version's) and the engine's tile tables.
pub(in crate::dev::crime::re) fn fill_sctx(re: &super::CrimeRe, r: &super::tiles::PipeRegs, s: &mut SCtx) {
    use super::re_reg::*;
    let g = |off: u32| r[(off / 4) as usize];
    let bytes = |v: u32| [v >> 24, (v >> 16) & 0xff, (v >> 8) & 0xff, v & 0xff];
    *s = SCtx::default();
    let dmode = g(BUFMODE_DST);
    let bd = 1u32 << ((dmode >> 8) & 3).min(2);
    let n = match super::CrimeRe::narrow(dmode, bd) {
        super::pipe::Narrow::Byte332(_) => 1,
        super::pipe::Narrow::Half(_) => 2,
        super::pipe::Narrow::Word => bd,
    };
    s.lanes = lane_masks((g(DRAWMODE) >> 3) & 0xf, n);
    s.cmask = g(COLOR_MASK);
    s.aref = g(ALPHA_TEST) & 0xff;
    s.bconst = bytes(g(BLEND_CONST));
    s.fogc = bytes(g(FOG_COLOR));
    let smode = g(STENCIL_MODE);
    s.sref = smode >> 24;
    s.svmask = (smode >> 16) & 0xff;
    s.swmask = g(STENCIL_MASK) & 0xff;
    if g(DRAWMODE) & super::draw::TEXTURE != 0 {
        if let Some(t) = super::texture::Texture::from_regs(r) {
            t.fill_sctx(r, r.tiles(), s);
        }
    }
    let _ = re;
    s.built = true;
}

/// The engine's own kernel context, for a primitive drawn on the raster
/// thread alone.
pub(in crate::dev::crime::re) struct SoloCtx(pub std::cell::UnsafeCell<Ctx>);

// SAFETY: only the raster thread writes or reads it, one primitive at a time.
unsafe impl Sync for SoloCtx {}

// SAFETY: the contexts are read only, by the one thread drawing a block,
// while the primitive is queued (see `Compiled::ctx`).
unsafe impl Send for Compiled {}
unsafe impl Sync for Compiled {}

/// `put`'s byte-lane masks (`CrimeRe::put`) for an `n`-byte pixel at each
/// address & 3, from draw mode lanes 6:3.
pub(in crate::dev::crime::re) fn lane_masks(lanes: u32, n: u32) -> [u32; 4] {
    std::array::from_fn(|a| {
        let mut m = 0u32;
        for k in 0..n as usize {
            if lanes & (1 << (3 - ((a + k) & 3))) != 0 {
                m |= 0xff << (8 * (n as usize - 1 - k));
            }
        }
        m
    })
}

/// The output stage's key: draw mode `dm`, LogicOp `logic`, destination
/// word `bd` and BufMode `dmode`, the pixel where `nar` puts it.
pub(in crate::dev::crime::re) fn out_key(dm: u32, logic: u32, bd: u32, dmode: u32, nar: super::pipe::Narrow) -> OutKey {
    use super::draw;
    let lanes = (dm >> 3) & 0xf;
    OutKey {
        bd: bd as u8,
        ptype: ((dmode >> 4) & 0xf) as u8,
        nar: match nar {
            super::pipe::Narrow::Word => Nar::Word,
            super::pipe::Narrow::Half(o) => Nar::Half(o as u8),
            super::pipe::Narrow::Byte332(o) => Nar::Byte332(o as u8),
        },
        logic: (dm & draw::LOGIC_OP != 0).then_some((logic & 0xf) as u8),
        plane_mask: dm & draw::PLANE_MASK != 0,
        lanes: lanes != 0xf,
    }
}

/// A primitive's kernel: its context built at `at` by `parts` (a
/// `jit_parts`), the render state's at `sat` (filled once per version),
/// counted; None where no kernel covers it or it is still compiling, or
/// there is nowhere to build a context.
pub(in crate::dev::crime::re) fn compile_for(re: &super::CrimeRe, r: &super::tiles::PipeRegs, sat: *mut SCtx, at: *mut Ctx, parts: impl FnOnce(&mut Ctx) -> Option<Key>) -> Option<Compiled> {
    if at.is_null() || sat.is_null() {
        return None;
    }
    // SAFETY: `at` is the engine's or the next pool slot's context and
    // `sat` the current version's, which nothing else reaches until this
    // primitive is queued.
    let (ctx, sctx) = unsafe { (&mut *at, &mut *sat) };
    if !sctx.built {
        fill_sctx(re, r, sctx);
    }
    match parts(ctx) {
        Some(key) => Compiled::new(key, sat, at),
        None => {
            DECLINED.fetch_add(1, Relaxed);
            None
        }
    }
}

/// A primitive's compiled kernel and its context.
pub(in crate::dev::crime::re) struct Compiled {
    pub(super) f: KernelFn,
    /// In the primitive's pool slot and its render-state version (or the
    /// engine's own, or, in tests, `own`): they live as long as the
    /// primitive is queued.
    sctx: *const SCtx,
    ctx: *const Ctx,
    #[cfg(test)]
    own: Option<Box<(SCtx, Ctx)>>,
    /// Bytes per pixel word of the destination, and whether the depth
    /// buffer is read.
    bd: u32,
    zbuf: bool,
}

impl Compiled {
    /// The kernel for `key` if there is one (now, or after compiling, in
    /// sync mode), counted.
    pub fn new(key: Key, sctx: *const SCtx, ctx: *const Ctx) -> Option<Compiled> {
        match mode() {
            MODE_OFF => None,
            m => match Self::lookup(key, m == MODE_SYNC) {
                Some(f) => {
                    HITS.fetch_add(1, Relaxed);
                    Some(Self::make(f, key, sctx, ctx))
                }
                None => {
                    MISSES.fetch_add(1, Relaxed);
                    None
                }
            },
        }
    }

    /// The kernel for `key`: the one this thread last found if the key is
    /// the same (a run of primitives usually is), else from the store.
    fn lookup(key: Key, sync: bool) -> Option<KernelFn> {
        thread_local! {
            static LAST: std::cell::Cell<Option<(Key, KernelFn)>> = const { std::cell::Cell::new(None) };
        }
        if let Some((k, f)) = LAST.get() {
            if k == key {
                return Some(f);
            }
        }
        let f = store().get(key, sync)?;
        LAST.set(Some((key, f)));
        Some(f)
    }

    fn make(f: KernelFn, key: Key, sctx: *const SCtx, ctx: *const Ctx) -> Compiled {
        Compiled {
            f,
            sctx,
            ctx,
            #[cfg(test)]
            own: None,
            bd: key.out().bd as u32,
            zbuf: key.zbuf(),
        }
    }

    /// Kernel `f` for `key`, with its own contexts.
    #[cfg(test)]
    pub fn with(f: KernelFn, key: Key, sctx: SCtx, ctx: Ctx) -> Compiled {
        let own = Box::new((sctx, ctx));
        let mut c = Self::make(f, key, &own.0, &own.1);
        c.own = Some(own);
        c
    }

    /// The kernel for `key`, compiled now if need be, whatever the mode.
    #[cfg(test)]
    pub fn sync(key: Key, sctx: SCtx, ctx: Ctx) -> Option<Compiled> {
        let f = store().get(key, true)?;
        let own = Box::new((sctx, ctx));
        let mut c = Self::make(f, key, &own.0, &own.1);
        c.own = Some(own);
        Some(c)
    }

    /// Whether the kernel needs the depth buffer's block.
    pub fn zbuf(&self) -> bool {
        self.zbuf
    }

    /// Draw block (bx, by)'s `mask`, its colour at guest offset `co` and its
    /// depth at `zo` (any value when the kernel reads no depth). Both are
    /// block bases from `block_base`, whose tiles lie whole in `mem`.
    /// `extra` is the FG mask of a register-colour kernel, the coverage
    /// array of a line kernel.
    #[inline]
    pub fn run(&self, mem: &mut RamWindow, co: usize, zo: usize, bx: u32, by: u32, mask: u64, extra: u64) {
        // SAFETY: a block lies inside one 64 KB tile of each buffer, and
        // `block_base` gave tiles that are all in mapped memory; the kernel
        // writes only the block's pixels (rows 512 bytes apart) and reads
        // texels only from mapped texture tiles.
        unsafe { (self.f)(self.sctx, self.ctx, mem.base_ptr(), co as u64, zo as u64, bx as u64, by as u64, mask, extra) };
        // Rows 0..7 of the block: 7 * 512 + 8 pixel words.
        mem.wrote(co, 7 * 512 + 8 * self.bd as usize);
        if self.zbuf {
            mem.wrote(zo, 7 * 512 + 32);
        }
    }
}

/// The mode, the kernels and the counts, for `re jit` and the replay test.
pub(in crate::dev::crime::re) fn report() -> String {
    let (ready, queued, failed, bytes, native) = store().summary();
    let mode = match mode() {
        MODE_OFF => "off",
        MODE_SYNC => "sync",
        _ => "on",
    };
    format!(
        "fragment JIT {mode}: {native} kernels built in, {ready} compiled ({bytes} bytes), {queued} compiling, {failed} failed; primitives: {} drawn by a kernel ({} of them looked up built in), {} waited for a kernel, {} not covered, {} too small to compile",
        HITS.load(Relaxed),
        NATIVE_HITS.load(Relaxed),
        MISSES.load(Relaxed),
        DECLINED.load(Relaxed),
        SMALL_PRIMS.load(Relaxed)
    )
}

// ── kernel store and compiler thread ─────────────────────────────────────────

/// A multiply-rotate hash: the store's keys are small and trusted, and
/// SipHash on every primitive's key showed in profiles.
#[derive(Default)]
struct Fx(u64);

impl std::hash::Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(b as u64);
        }
    }
    fn write_u8(&mut self, v: u8) {
        self.write_u64(v as u64);
    }
    fn write_u16(&mut self, v: u16) {
        self.write_u64(v as u64);
    }
    fn write_u32(&mut self, v: u32) {
        self.write_u64(v as u64);
    }
    fn write_usize(&mut self, v: usize) {
        self.write_u64(v as u64);
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x51_7cc1_b727_220a_95);
    }
}

#[cfg_attr(not(feature = "crm-jit"), allow(dead_code))]
enum Entry {
    Queued,
    Ready(KernelFn, u32),
    Failed,
    /// Compiled by rustc into the binary (`shapes.rs`).
    Native(KernelFn),
}

#[cfg(feature = "crm-jit")]
struct Request {
    key: Key,
    /// Signalled when the key is settled (sync requests).
    done: Option<SyncSender<()>>,
}

/// The process-wide kernel map: kernels depend only on their key.
pub(in crate::dev::crime::re) struct Store {
    map: RwLock<HashMap<Key, Entry, std::hash::BuildHasherDefault<Fx>>>,
    #[cfg(feature = "crm-jit")]
    tx: Mutex<Option<SyncSender<Request>>>,
}

pub(in crate::dev::crime::re) fn store() -> &'static Store {
    static STORE: OnceLock<Store> = OnceLock::new();
    STORE.get_or_init(|| {
        let mut map: HashMap<Key, Entry, _> = HashMap::default();
        if native_on() {
            for &(key, f) in shapes::KERNELS {
                map.insert(key, Entry::Native(f));
            }
        }
        Store {
            map: RwLock::new(map),
            #[cfg(feature = "crm-jit")]
            tx: Mutex::new(None),
        }
    })
}

/// Whether the kernels built into the binary are used: `IRIS_CRM_NATIVE=off`
/// leaves every key to Cranelift, for comparing the two.
fn native_on() -> bool {
    !matches!(std::env::var("IRIS_CRM_NATIVE").as_deref(), Ok("off") | Ok("0"))
}

impl Store {
    #[cfg(feature = "crm-jit")]
    fn sender(&self) -> SyncSender<Request> {
        let mut tx = self.tx.lock().unwrap();
        tx.get_or_insert_with(|| {
            let (tx, rx) = mpsc::sync_channel::<Request>(256);
            std::thread::Builder::new()
                .name("crm-jit".into())
                .spawn(move || {
                    let mut comp = compiler::Compiler::new();
                    for req in rx {
                        let s = store();
                        let settled = matches!(s.map.read().unwrap().get(&req.key), Some(Entry::Ready(..) | Entry::Failed));
                        if !settled {
                            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| comp.compile(&req.key)));
                            let entry = match r {
                                Ok(Some((f, bytes))) => Entry::Ready(f, bytes),
                                Ok(None) => Entry::Failed,
                                Err(_) => {
                                    eprintln!("CRIME JIT: compiler panicked on {:?}", req.key);
                                    comp = compiler::Compiler::new();
                                    Entry::Failed
                                }
                            };
                            s.map.write().unwrap().insert(req.key, entry);
                        }
                        if let Some(done) = req.done {
                            let _ = done.send(());
                        }
                    }
                })
                .expect("spawn crm-jit thread");
            tx
        })
        .clone()
    }

    /// The kernel for a key. Async: None until it is compiled (the first
    /// miss queues it). Sync: compile now if need be and wait.
    pub fn get(&self, key: Key, sync: bool) -> Option<KernelFn> {
        match self.map.read().unwrap().get(&key) {
            Some(Entry::Ready(f, _)) => return Some(*f),
            Some(Entry::Native(f)) => {
                NATIVE_HITS.fetch_add(1, Relaxed);
                return Some(*f);
            }
            Some(Entry::Failed) => return None,
            Some(Entry::Queued) if !sync => return None,
            _ => {}
        }
        if !may_compile() {
            return None;
        }
        #[cfg(feature = "crm-jit")]
        if sync {
            let (dtx, drx) = mpsc::sync_channel(1);
            self.sender().send(Request { key, done: Some(dtx) }).ok()?;
            drx.recv().ok()?;
            return match self.map.read().unwrap().get(&key) {
                Some(Entry::Ready(f, _)) => Some(*f),
                _ => None,
            };
        }
        #[cfg(feature = "crm-jit")]
        {
            {
                let mut map = self.map.write().unwrap();
                if map.contains_key(&key) {
                    return None;
                }
                map.insert(key, Entry::Queued);
            }
            // Never block the engine: a full queue drops the request, and a
            // later primitive asks again.
            if self.sender().try_send(Request { key, done: None }).is_err() {
                self.map.write().unwrap().remove(&key);
            }
        }
        #[cfg(not(feature = "crm-jit"))]
        let _ = sync;
        None
    }

    /// Every key with a kernel, built in or compiled, as `Debug` prints it:
    /// the lines `tools/gen_crm_kernels.py` reads (`re jit keys`).
    pub fn keys(&self) -> Vec<String> {
        let map = self.map.read().unwrap();
        let mut v: Vec<String> = map.iter().filter(|(_, e)| matches!(e, Entry::Ready(..) | Entry::Native(_))).map(|(k, _)| format!("{k:?}")).collect();
        v.sort();
        v
    }

    /// (compiled, queued, failed, code bytes, built in), for `re jit`.
    pub fn summary(&self) -> (usize, usize, usize, u64, usize) {
        let map = self.map.read().unwrap();
        let mut s = (0, 0, 0, 0u64, 0);
        for e in map.values() {
            match e {
                Entry::Native(_) => s.4 += 1,
                Entry::Ready(_, b) => {
                    s.0 += 1;
                    s.3 += *b as u64;
                }
                Entry::Queued => s.1 += 1,
                Entry::Failed => s.2 += 1,
            }
        }
        s
    }
}
