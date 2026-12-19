//! Newport graphics (NG1: Indy XL / Indigo2 XL).
//!
//!   rex3.rs          REX3 raster engine: registers, GFIFO, VRAM, drawing
//!   rex3_generic.rs  generic draw path (interpreter, JIT fallback)
//!   rex3_shape.rs    canonical DrawMode decoding
//!   rex3_shaders.rs  generated, precompiled draw functions
//!   rex3_profile.rs  draw-shape corpus persistence
//!   rex3_rec.rs      replayable bus recording (`rex rec`), replay tests
//!   rex3_trace.rs    annotated GFIFO/CPU trace (`rex trace`)
//!                    (both are submodules of rex3.rs, for its private state)
//!   rex3_plane.rs    page-isolated CPU plane shadows for the resident tests
//!                    (submodule of rex3.rs; test-only)
//!   rex3_frame.rs    resident frame cuts, direct presentation, capture
//!   rex3_lifecycle.rs resident snapshot, reset and failure lifecycle
//!                    (submodules of rex3.rs; `wgpu`)
//!   rex3_dirty.rs    per-tile damage tracking of the planes
//!   rex3_flat_fill.rs flat fills the GPU raster paths share (`wgpu`)
//!   rex3_jit/        Cranelift shader JIT (`rex-jit`)
//!   rex3_jit_queue.rs its priority compile queue, free of Cranelift types
//!   wgpu/            the display composed on the host GPU (`wgpu`), and the
//!                    GPU-authoritative resident raster (`raster = "wgpu"`)
//!   vc2.rs           VC2 video controller (+ vc2_timings.rs presets)
//!   xmap9.rs         XMAP9 cross-map
//!   cmap.rs          CMAP colour map
//!   bt445.rs         Bt445 RAMDAC

#![allow(dead_code, unused_variables, unused_imports)]
// The resident-GPU items `iris` and the shared test fixtures reach are
// public; the types inside them stay crate-private.
#![allow(private_interfaces, private_bounds)]

#[macro_use]
extern crate iris_base;

// The modules here were written as part of `iris` and name the layers
// below through `crate::`; these keep those paths. The board has its own
// `wgpu` and `vc2` modules, so the lower crates' modules of those names are
// spelled out where used.
pub(crate) use iris_base::{devlog, gfifo, host_simd, irq, locks, state_toml, thread_affinity, trace_sink, trace_writer, traits};
#[cfg(any(test, feature = "test-support"))]
pub(crate) use iris_base::test_board;
#[cfg(feature = "perfetto")]
pub(crate) use iris_base::perfetto;
pub(crate) use iris_base::{dlog, dlog_dev, notice, pf_begin, pf_counter, pf_end, pf_instant, pf_level, pf_scope, pf_value, PfBits, PfLevel, PfValue};
pub(crate) use iris_display::{disp, display, gfx_display, status, vga_font};

/// The repository's root: the REX3 corpus and its I/O checks resolve their
/// paths against it.
pub(crate) fn repo_root() -> &'static std::path::Path {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().expect("the crate sits in the repository")
}

/// Fixtures the board's tests and `iris`'s machine-level Newport tests share.
#[cfg(all(any(test, feature = "test-support"), feature = "wgpu"))]
pub mod testing;

pub mod rex3;
pub mod screen;
pub mod compositor;
pub mod overlay;
pub(crate) mod rex3_dirty;
#[cfg(feature = "wgpu")]
pub(crate) mod rex3_flat_fill;
pub mod rex3_generic;
pub mod rex3_shaders;
pub mod rex3_shape;
/// Draw-shape corpus persistence. Deliberately NOT behind `rex-jit`: the corpus
/// records what the guest draws, and the generated shader table serves draws in
/// builds with no Cranelift at all.
pub mod rex3_profile;
/// Priority compile queue for the REX3 JIT. Split out of `rex3_jit` so it
/// carries no Cranelift types: it is compiled (and unit-tested) without the
/// `rex-jit` feature.
#[cfg(any(feature = "rex-jit", test))]
pub mod rex3_jit_queue;
#[cfg(feature = "rex-jit")]
pub mod rex3_jit;
pub mod vc2;
/// The display composed on the host GPU (the wgpu window renderer).
#[cfg(feature = "wgpu")]
// Resident parity tests retain the existing unsafe Box-style plane indexing.
#[cfg_attr(any(test, feature = "test-support"), allow(dangerous_implicit_autorefs))]
pub mod wgpu;
pub mod vc2_timings;
pub mod xmap9;
pub mod cmap;
pub mod bt445;
