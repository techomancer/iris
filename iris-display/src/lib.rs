//! The display stack: the refresh thread (`display`), the finished screen
//! (`disp`), the status bar (`status`), the window renderer interface
//! (`gfx_display`, `display::Renderer`) and the common wgpu layer (`wgpu`).
//! Every graphics board presents through it; `iris` re-exports each module
//! under its old path.

// The modules here were written as part of `iris` and name the bottom
// layer through `crate::`; these keep those paths.
pub use iris_base::{devlog, gpu_fault, hptimer, jit_feedback, platform, smp, sync, thread_affinity, traits};
#[cfg(feature = "perfetto")]
pub use iris_base::perfetto;
pub use iris_base::{pf_begin, pf_bits, pf_counter, pf_end, pf_instant, pf_level, pf_scope, pf_value};
pub use iris_base::{dlog, dlog_dev, dlog_unconditional, notice};

pub mod disp;
pub mod display;
pub mod gfx_display;
pub mod status;
pub mod vc2;
pub mod vga_font;
#[cfg(feature = "wgpu")]
pub mod wgpu;
