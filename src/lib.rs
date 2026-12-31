#![allow(dead_code, unused_variables, unused_imports)]
// `regs!` recurses once per constant, and the Hub register file has 133.
#![recursion_limit = "256"]

#[cfg(all(feature = "lightning", feature = "developer"))]
compile_error!(
    "features `lightning` and `developer` are mutually exclusive: lightning strips \
     debuggability for speed (fixed jitv2 dispatch, no jitcheck/inline-compile \
     switching, etc.) while developer exists specifically to add it back — pick one"
);

#[cfg(all(feature = "jitv2_lockstep", feature = "lightning"))]
compile_error!(
    "features `jitv2_lockstep` and `lightning` are mutually exclusive: lockstep \
     verifies every JIT instruction against a real interpreter run and breaks \
     into the monitor on divergence, which needs the debuggability lightning \
     strips (it also implies `opcodefusion`, refused below for its own \
     reasons). lockstep already pulls in `developer`, which lightning \
     separately conflicts with — build lockstep without lightning"
);

#[cfg(all(feature = "jitv2_lockstep", feature = "opcodefusion"))]
compile_error!(
    "features `jitv2_lockstep` and `opcodefusion` are mutually exclusive: a \
     fused pair's second instruction is never independently fetched, decoded \
     or dispatched, so lockstep's per-instruction interpreter reference run \
     has nothing to bracket it against — the JIT would execute it while the \
     comparison silently skipped it. Build lockstep without opcodefusion \
     (note `lightning` implies opcodefusion)"
);

#[cfg(all(feature = "jitv2_lockstep", feature = "jitv2_opcodefusion"))]
compile_error!(
    "features `jitv2_lockstep` and `jitv2_opcodefusion` are mutually \
     exclusive, for the same reason as `opcodefusion`: codegen's fusion sites \
     (`try_emit_fused_nop_slot`, `try_emit_fused_lui`) already disable \
     themselves under lockstep because a fused instruction cannot be \
     individually step-bracketed — enabling the feature would be a silent \
     no-op that misrepresents what was built. Build lockstep without it"
);

#[cfg(all(feature = "instr_stats", feature = "jitv2"))]
compile_error!(
    "features `instr_stats` and `jitv2` together are meaningless: instr_stats' \
     execution counters are interpreter-path only (see its own Cargo.toml doc \
     comment) and a jitv2 build routes the vast majority of instructions \
     through compiled code, bypassing them entirely — the resulting counts \
     would silently undercount almost everything rather than erroring. Build \
     instr_stats without jitv2 to get real interpreter-only counts."
);

#[cfg(feature = "r5ksc_triton")]
compile_error!(
    "`r5ksc_triton` is an unfinished O2/Triton R5000 secondary-cache model. \
     It is not the cache used by the supported O2 profile and cannot be \
     enabled: cache_op_index_inv_l1i fails with this model. The separate \
     external R5000 secondary-cache model (`r5ksc`) is also disabled. See \
     iris-cpu/src/mips_cache_v2.rs and clanker/cpu/r5k-l1i-cache-bugs.md."
);

#[cfg(feature = "r5ksc")]
compile_error!(
    "`r5ksc` (external R4600SC-style secondary cache — what a real Indy \
     R5000 board has) does not currently work: `cargo test --features \
     r5ksc` fails mips_cache_v2's L1I tests. There is currently no working \
     R5000 secondary-cache configuration. Refusing to build rather than silently \
     shipping a broken cache model. See iris-cpu/src/mips_cache_v2.rs and \
     clanker/cpu/r5k-l1i-cache-bugs.md. The R5000 without a secondary \
     cache (`--cpu r5000`) is unaffected."
);

/// The version this binary was built as: `RELEASE_VERSION` from the
/// distribution build (`nightly.YYYY.MM.DD` or `X.Y.Z`, see
/// scripts/dist/version.sh), or the crate version for a plain `cargo build`.
/// Cargo tracks `option_env!`, so changing it rebuilds this crate.
pub const VERSION: &str = match option_env!("RELEASE_VERSION") {
    Some(v) if !v.is_empty() => v,
    _ => env!("CARGO_PKG_VERSION"),
};

/// Compile-time feature flags exposed for tooling (e.g. iris-gui) so it can
/// surface "rebuild with ..." hints without duplicating the cargo feature set.
pub mod build_features {
    pub const PCAP:      bool = cfg!(feature = "pcap");
    pub const JITV2:     bool = cfg!(feature = "jitv2");
    pub const REX_JIT:   bool = cfg!(feature = "rex-jit");
    pub const GR4_JIT:   bool = cfg!(feature = "gr4-jit");
    pub const GR2_JIT:   bool = cfg!(feature = "gr2-jit");
    /// Lightning build strips breakpoint checks and the traceback buffer
    /// from the MIPS executor hot path. Interactive debugging (GDB stub,
    /// monitor breakpoints) is non-functional in this build.
    pub const LIGHTNING: bool = cfg!(feature = "lightning");
    pub const IDLE_PAUSE: bool = cfg!(feature = "idle-pause");
    /// Host services for IRIX programs (private syscalls 3000-3009,
    /// `iris-hostcall`). No per-machine config — a guest either gets the trap
    /// or doesn't, decided at build time.
    pub const HOSTCALL: bool = cfg!(feature = "hostcall");
    /// Host OpenGL for IRIX programs over host call 3000 (`iris-hostgl`).
    /// Implies `hostcall`. macOS (CGL) and Linux (EGL) have backends —
    /// `hostgl` can be built elsewhere, but `register()` then has nothing to
    /// register, so this is `false` there even in a `--features hostgl` build.
    pub const HOSTGL: bool = cfg!(feature = "hostgl") && cfg!(any(target_os = "macos", target_os = "linux"));
    // There is deliberately no `CPU` constant here any more. The emulated CPU
    // stopped being a build-time property: all three CPU/cache models are
    // monomorphised into every binary and `Machine::new` picks between them
    // from `cfg.machine.cpu`. A constant derived from cargo features could only
    // report how the binary was compiled, which is no longer the same question
    // as which CPU is running — and it was being displayed to users as though
    // it were. Ask the config (`MachineConfig::machine.cpu`), or the guest,
    // which reads PRId.

    /// Every compile-time flag this binary was built with, in a fixed order.
    ///
    /// Execution-engine flags come first: these change what the guest sees,
    /// not just how fast it sees it, and a benchmark result is meaningless
    /// without them. The CPU model is not here — it is a runtime setting.
    ///
    /// In the library rather than in `main.rs` because a saved benchmark result
    /// records this list, and the in-process runner has no startup banner to
    /// read it back out of.
    pub fn enabled() -> Vec<&'static str> {
        const FEATURES: &[(&str, bool)] = &[
            ("r5ksc", cfg!(feature = "r5ksc")),
            ("r5ksc_triton", cfg!(feature = "r5ksc_triton")),
            ("jitv2", cfg!(feature = "jitv2")),
            ("jitv2_opcodefusion", cfg!(feature = "jitv2_opcodefusion")),
            ("opcodefusion", cfg!(feature = "opcodefusion")),
            ("idle-pause", cfg!(feature = "idle-pause")),
            ("rex-jit", cfg!(feature = "rex-jit")),
            ("gr4-jit", cfg!(feature = "gr4-jit")),
            ("gr2-jit", cfg!(feature = "gr2-jit")),
            ("lightning", cfg!(feature = "lightning")),
            ("hostcall", cfg!(feature = "hostcall")),
            ("hostgl", cfg!(feature = "hostgl")),
            ("tcache", cfg!(feature = "tcache")),
            ("tlbvmap", cfg!(feature = "tlbvmap")),
            ("tlbstats", cfg!(feature = "tlbstats")),
            ("tlbcheck", cfg!(feature = "tlbcheck")),
            ("instr_stats", cfg!(feature = "instr_stats")),
            ("pcap", cfg!(feature = "pcap")),
            ("ci_clock", cfg!(feature = "ci_clock")),
            ("developer", cfg!(feature = "developer")),
            ("jitv2_lockstep", cfg!(feature = "jitv2_lockstep")),
            ("jitv2_smc_check", cfg!(feature = "jitv2_smc_check")),
            ("fetchverify", cfg!(feature = "fetchverify")),
            ("j2wp", cfg!(feature = "j2wp")),
            ("llstats", cfg!(feature = "llstats")),
            ("perfetto", cfg!(feature = "perfetto")),
        ];
        FEATURES.iter().filter(|(_, e)| *e).map(|(n, _)| *n).collect()
    }

    /// `enabled()` as the emulator prints it at startup.
    pub fn banner() -> String {
        let on = enabled();
        if on.is_empty() { "(none)".to_string() } else { on.join(" ") }
    }
}

// The bottom layer lives in iris-base; these keep its modules at their old
// paths (`crate::traits`, `crate::cpu::smp`, `crate::dev::gl`, ...).
#[macro_use]
extern crate iris_base;
pub use iris_base::{
    chunk_store, clock, gfifo, gpu_fault, host_simd, hptimer, hptimer_tests, irq, locks,
    platform, select_pattern, sync, trace_sink, trace_writer, traits,
};
#[cfg(feature = "perfetto")]
pub use iris_base::perfetto;
pub use iris_base::{PfBits, PfLevel, PfValue};
pub use iris_base::{pf_begin, pf_bits, pf_counter, pf_end, pf_instant, pf_level, pf_scope, pf_value};
pub use iris_base::{dlog, dlog_dev, dlog_unconditional, notice};
#[cfg(test)]
pub(crate) use iris_base::test_board;

pub mod validate_config;
pub mod config;
pub mod backend;
pub mod devices;
pub mod slot_path;
pub mod topology;
pub mod tree;
pub mod identity;
#[macro_use]
pub mod devlog;
pub use iris_mem::ppmem;
pub mod memory_map;
pub mod machine;
pub mod workstation;
pub mod video_switch;
#[cfg(feature = "hostcall")]
pub mod host_video;
pub mod audio_input;
pub mod audio_output;
/// The SGI O2 (IP32): its bus and devices -- see `docs/o2-ip32.md` (and, for how it was built, `clanker/devices/ip32-o2-bringup-log.md`).
/// Not yet wired into `Physical`; `ip32_machine` drives the CPU against it.
pub mod ip32;
pub mod ip32_machine;
/// The SGI Octane (IP30): its bus and machine -- see `docs/octane-ip30-address-map.md`.
pub mod ip30;
pub mod ip30_machine;
/// The IP27 node: its processor bus, memory and uncached views. The Origin 200 and
/// the Origin 2000 and Onyx2 desksides are built from it.
pub mod ip27;
pub mod ip27_machine;
pub mod ip29_machine;
/// Fuel has an IP34 board and uses the IP35 software platform and processor views.
pub mod ip35;
pub mod ip34_machine;
pub mod ip35_machine;
pub mod ip53_machine;
/// Bounded MMIO windows and the sparse map of them the SN machines place in
/// an address map, and the physical address masks they share.
pub mod window_map;
/// The Scalable Node (SN) layer both IP27 and IP35 boards build on: nodes, their memory and uncached views.
pub mod sn;
pub mod machine_state;
pub use iris_mem::physical;
pub mod ip22_bus;
pub mod monitor;
pub mod console_edit;
#[cfg(feature = "tui")]
pub mod tui;
pub mod net;
pub mod bench_report;
pub mod benchsuite;
pub mod bench_runner;
pub mod junit;
pub mod guest_steps;
pub mod cow_disk;
pub mod chd_disk;
pub mod block_node;
pub mod http_disk;
pub mod scsi;
pub mod scsi_monitor;
pub mod host_audio;
pub mod pci;
pub mod xtalk;
// The emulator's own window; on iOS and Android the app around it draws the picture.
#[cfg(not(any(target_os = "ios", target_os = "android")))]
pub mod ui;
pub use iris_cpu as cpu;
pub use iris_cpu::with_cpu;
/// The environment-variable registry, for hosts that embed iris (iris-gui
/// turns `IRIS_EXIT_ON_POWEROFF` and `IRIS_GFX_JIT` off through it).
pub use iris_env as env_vars;
pub mod dev;
#[cfg(feature = "wgpu")]
pub use iris_display::wgpu;
pub use iris_display::{disp, display, gfx_display, status, vga_font};
pub mod hostinput;
pub mod keysym;
pub mod vnc;
pub mod ports;
pub use iris_cpu::exp;
pub mod gdb_stub;
pub mod snapshot;
pub mod sgi_vh;
pub use iris_base::elf;
pub mod validate;
pub mod registry;
pub use iris_base::thread_affinity;
pub mod perf_monitor;
pub mod ci;
pub mod syphon_out;
pub mod video_source;
pub mod ultra_proto;
pub mod crash_diag;
mod nv_storage;

#[cfg(test)]
mod display_stop_tests;
#[cfg(test)]
mod platform_profile_tests;
#[cfg(test)]
mod vpro_attach_tests;
#[cfg(all(test, feature = "wgpu"))]
mod newport_tests;
#[cfg(test)]
mod exit_persistence_tests;
#[cfg(test)]
mod chime_tests;
#[cfg(test)]
mod block_node_sync_bench;
#[cfg(test)]
pub(crate) mod test_temp;
