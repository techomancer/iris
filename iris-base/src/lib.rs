//! The bottom layer of IRIS: what every device, board and CPU crate builds on.
//!
//! Nothing here knows about a machine, a board or the CPU's internals. The
//! `iris` crate re-exports each module under its old path (`crate::traits`,
//! `crate::cpu::smp`, `crate::dev::gl`, ...), so code there did not change
//! when these moved.
#![allow(dead_code, unused_variables, unused_imports)]

#[macro_use]
mod perfetto_macros;
pub use perfetto_macros::{PfBits, PfLevel, PfValue};
#[cfg(feature = "perfetto")]
pub mod perfetto;

pub mod traits;
pub mod gpu_fault;
pub mod platform;
pub mod clock;
pub mod locks;
pub mod host_simd;
pub mod sync;
pub mod worker_sleep;
pub mod irq;
pub mod gfifo;
pub mod trace_sink;
pub mod trace_writer;
pub mod chunk_store;
pub mod hptimer;
pub mod hptimer_tests;
pub mod select_pattern;
pub mod mips_isa;
pub mod mips_dis;
pub mod exp;
pub mod elf;
pub mod devlog;
pub mod jit_feedback;
pub mod thread_affinity;
pub mod state_toml;
pub mod rgb_pack;
pub mod w1;
pub mod widget;
#[cfg(any(test, feature = "test-support"))]
pub mod test_temp;
/// The CPU rendezvous (`World`, park holds) and parked-thread wakeups, which
/// devices use as well as the CPU. `iris` re-exports it as `cpu::smp`.
pub mod smp;
/// GL math shared by the graphics boards (vertex, lighting, texgen, clipping).
/// `iris` re-exports it as `dev::gl`.
pub mod gl;

/// A running device owned by one test, for this crate's tests and, through
/// the `test-support` feature, for the tests of the crates above it.
#[cfg(any(test, feature = "test-support"))]
pub mod test_board;
