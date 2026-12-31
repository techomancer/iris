//! The emulated MIPS CPU: core state, TLB, caches, the interpreter, the jitv2
//! compiler, and the CPU thread's supporting pieces (idle parking, execution
//! trace, JIT status feedback).

#![allow(dead_code, unused_variables, unused_imports)]

#[macro_use]
extern crate iris_base;

// The modules here were written as part of `iris` and name the layers below
// through `crate::`; these keep those paths.
pub(crate) use iris_base::{
    devlog, elf, host_simd, hptimer, locks, platform, state_toml, sync, thread_affinity, traits,
};
#[cfg(any(test, feature = "test-support"))]
pub(crate) use iris_base::test_temp;
#[cfg(feature = "perfetto")]
pub(crate) use iris_base::perfetto;
pub(crate) use iris_base::{dlog, dlog_dev, dlog_unconditional, notice, pf_begin, pf_counter, pf_end, pf_instant, pf_level, pf_scope, pf_value, PfBits, PfLevel, PfValue};
pub(crate) use iris_mem::{memory_map, order, physical, ppmem};
#[cfg(any(test, feature = "test-support"))]
pub(crate) use iris_mem::mem;

pub mod exp;
pub mod cpu_debug;

/// Where jitv2 compiles a region it has just found hot.
///
/// - `async`: on the compile pool's threads, while the CPU keeps interpreting
///   the page until the compiled code is published. Fastest wall clock, but
///   when a region switches from interpreted to compiled depends on thread
///   timing, so no two runs execute the same host code.
/// - `sync`: on the CPU thread, at the instruction that asked for it, and the
///   compiled code runs at once. Slower to warm up, and the same every run.
///   One CPU only: several share the pool's threads.
#[derive(Debug, Clone, Copy, serde::Serialize, serde::Deserialize, PartialEq, Eq, Default, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
#[clap(rename_all = "lower")]
pub enum JitCompile {
    #[default]
    Async,
    Sync,
}

/// The cheritest device's dump register, which a write to CP0 26 triggers
/// (`MipsExecutor::cheritest_dump_hook`). `iris::dev::testdev` decodes it.
pub mod testdev {
    /// GIO64 expansion slot 0. 64 KB is decoded; registers repeat every 16 bytes.
    pub const TEST_DEV_BASE: u32 = 0x1F400000;
    pub const REG_DUMP: u32 = 0x08;
}

pub use iris_base::mips_isa;
pub use iris_base::mips_dis;
pub mod mips_core;
pub mod compare_rate;
pub mod mips_tlb;
pub mod mips_cache_v2;
pub mod mips_cache_shadow;
#[cfg(test)]
mod cache_models_tests;
pub mod build;
pub mod parts;
pub mod decode_cache;
pub mod mips_exec;
pub mod cpu_monitor;
pub use iris_base::smp;
pub mod mips_exec_test;
pub mod mips_instr_stats;
pub mod trace;
#[cfg(feature = "idle-pause")]
pub mod idle_park;
#[cfg(feature = "jitv2")]
pub mod jitv2;
#[cfg(feature = "jitv2")]
pub mod jitv2_html_j2wp;
pub use iris_base::jit_feedback;

/// Give a processor a cached view of this bus's ppmem window, which the
/// shadow cache and the JIT read RAM through. With `lines` the cache also
/// keeps its own lines in the view, as the IP35 PROM needs for its stack
/// before memory is configured.
pub fn connect_cpu(physical: &crate::physical::Physical, cpu: &dyn mips_exec::CpuDevice, lines: bool) -> Result<(), String> {
    let Some(sp) = physical.ppmem_space() else { return Ok(()) };
    let v = sp
        .add_cached_view(&[cpu.ppmem_bitmap_ptr(), cpu.tcache_bitmap_ptr()])
        .map_err(|e| format!("ppmem: a CPU's cached view: {e}"))?;
    // SAFETY: the view, fine table and counter window belong to the space, which
    // `physical` owns; the machine releases tables only after processors stop.
    unsafe {
        cpu.set_tcache_window(sp.view_base(v));
        if lines {
            cpu.set_cached_view(sp, v);
        }
        cpu.set_tcache_shift(sp.region_shift());
        let (fine, regions) = sp.fine_table();
        cpu.set_tcache_fine(fine, regions);
        sp.add_key_sink(v, cpu.tcache_key_ptr());
        #[cfg(feature = "jitv2")]
        {
            use crate::ppmem::MappedMemory;
            cpu.set_tcache_gen_window(sp.gen_window_base());
        }
    }
    Ok(())
}

