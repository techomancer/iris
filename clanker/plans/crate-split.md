# Splitting `iris` into crates

Status: done 2026-12-19 on branch `crate-split`: steps 1-5 (base, mem, display,
every board, CPU) and step 6 (release profile: thin LTO, `iris` at 16 codegen
units). Results under step 6.

## Why

Measured 2026-12-17 on the 2990WX at cd6fbc9be, `cargo build --release
--features lightning,rex-jit,gr4-jit,gr2-jit --bin iris`, dependencies already
built:

| Profile | Wall | Peak RSS |
|---|---|---|
| `lto = "fat"`, `codegen-units = 1` (the release profile) | 12m48s | 6.8 GB |
| `lto = "off"`, `codegen-units = 1` | 9m50s | 7.4 GB |
| `lto = "off"`, `codegen-units = 16` | 4m38s | 5.8 GB |

The fat build is two serial halves of about 6.3 minutes each: the `iris` lib
(front end ~2 min, then LLVM on one codegen unit) and the binary's fat LTO.
`cargo check` of the lib is ~2 min. So LTO itself costs ~3 minutes; the rest is
567k lines going through LLVM as one module. Splitting into crates runs those
modules in parallel and stops an edit in machine code from recompiling the
boards.

Runtime cost of dropping cross-crate LTO (fat vs off, both one codegen unit,
`iris-bench ab`, 15 rounds, lightning interpreter): suite +1.1% slower,
interval [-0.3%, +3.6%], inconclusive. Single kernels swing ±15-20% both ways
(histogram +21%, llsc +14% slower; crc32 -15%, scalar_s -14% faster): code
layout, not a trend. The split adds crate boundaries on top of that, so rerun
the A/B after each step that puts a boundary in a hot path.

Not measured: `lto = "off"` with 16 codegen units at runtime.

## What Gemini's analysis got right and wrong

Right: Cargo refuses per-package `lto`; per-package `codegen-units` works;
`lto = false` is crate-local thin LTO (only with more than one unit); bus
dispatch is `*const dyn BusDevice` per 4 KB page (`ppmem/devmap.rs`), which no
LTO devirtualises; the ppmem fast paths are already `#[inline(always)]`.

Wrong: "the only upward couplings are tiny". The would-be core reaches up:
`traits` into `cpu::smp` and the EXEC codes, `status`/`perfetto`/`clock`/
`gfx_display` into `cpu::mips_core` (CyclesPtr), `ppmem` into jitv2's
`PAGE_SIZE`/`GEN_HELD`, `devlog`'s module table into every device's `EVENTS`
and into `config`/`topology`, `snapshot` into `workstation`/`machine_state`/
`scsi`, `disp.rs` (Newport-specific) into `dev::ng1`, `wgpu/batch.rs` into
REX3. Its import scan also missed `use crate::{...}` groups and the macros.

## Step 1 (done): iris-base

Moved: traits, sync, irq, gfifo, locks, host_simd, platform, trace_writer,
trace_sink, gpu_fault, clock, hptimer (+ tests), chunk_store, test_board,
perfetto + perfetto_macros, cpu::smp -> smp, dev::gl -> gl, and devlog's
pattern parser -> select_pattern. `iris` re-exports each under its old path.

Changes it needed:
- `CyclesPtr`, `DEFAULT_COUNT_HZ`, `NS_PER_GUEST_CYCLE` moved to `traits`
  (re-exported from `mips_core`).
- `idle_park`'s `PARKER`, `PARKED`, `wake()` moved to `smp` (devices call
  `wake`; re-exported from `idle_park`).
- The BUS_* == EXEC_* asserts moved to `mips_exec.rs`.
- Orphan rule: `impl BusDevice for Arc<PpMemory>` / `Arc<Memory>` replaced by a
  blanket `impl<T: BusDevice + ?Sized> BusDevice for Arc<T>` in traits that
  forwards every method (the old PpMemory one skipped `describe_fault`, the
  `dma_*` and `write_narrow_from`). `impl Saveable for Mutex<Eeprom93c56>`
  became `SaveableMut` + a blanket `Saveable for parking_lot::Mutex<T:
  SaveableMut>`.
- `pub(crate)` in the moved files became `pub`; `#[cfg(test)]` helpers other
  crates' tests use became `cfg(any(test, feature = "test-support"))`.
- loom is a `cfg(loom)` normal dependency of iris-base (sync.rs is lib code).
- The exit and dlog source scanners walk `iris-base/src` too.

## Step 2 (done): devlog, the disassembler, iris-mem

Into iris-base:
- `devlog` (catalogue, sink, `dlog!`/`dlog_dev!`/`dlog_unconditional!`/
  `notice!`). Event tables moved into `devlog::events` (MIPS, CACHE, PDMA,
  NVME, SERDEV); each device's `EVENTS` const now names its table there.
  Slot patterns: `set_slot_expander(Box<dyn Fn>)` hook; `iris::devlog` keeps
  `slots_of`/`set_slots`/`with_slots`, `start(cfg)` (was `DEVLOG.start(cfg)`,
  one call in iris-gui-core changed) and `LogDevice`. Tests split: the five
  that need config/monitor/LogDevice/the source scan stay in iris.
- `mips_isa`, `mips_dis`, `exp` (no deps besides each other). `exp` reads
  registers through a `Registers` trait; `MipsCore` implements it in
  `iris::exp`, which keeps `read_reg_target`/`write_reg_target`.
- `traits::CODE_PAGE_SIZE` and `traits::GEN_HELD`; jitv2 re-exports them.

New crate `iris-mem`: `ppmem/`, `physical.rs`, `dev/mem.rs` -> `mem.rs`.
- `Physical::connect_cpu` became `cpu::connect_cpu(physical, cpu, lines)`
  (callers ip27.rs, ip35/node.rs).
- Test-only `mem::Memory`, `Physical::kept_len`, devmap `page_slots`/
  `is_mapped` behind iris-mem's `test-support`.
- Features: `jitv2`, `developer` (physical's `dlog_dev!` sites), `test-support`.
- The CPU reaches memory through `Arc<dyn BusDevice>` and raw window pointers
  only, so the boundary adds no call on the access path. The ppmem calls the
  CPU makes directly (`hold_line_page` etc.) are cache-fill rate, not
  per-access.

## Step 3a (done 2026-12-18): Newport composes its own frame

The display stack could not leave the main crate while Newport kept its own
presentation path: `Rex3Screen` held VC2/XMAP/CMAP/DID state for the window
to compose with (`GlCompositor`, `SwCompositor`, or `Ng1Scanout` inside the
wgpu window), `Head::overlay`/`live_planes` and the `Renderer` signature
existed for it alone, and `prebuilt` told the renderers which kind of frame
they had. The user decided: retire the GL compositor, Newport composes in
software like the other boards; the window moves to wgpu next, GL window
kept as a fallback for now.

- `disp::Screen` is generic (`width/height/fb_rgb/rgba/status_bar_only/frame_seq`).
- Newport state: `dev/ng1/screen.rs` (`Ng1Screen`, VC2 decode, `Ng1Display {screen, overlay}`
  behind `Rex3::display`; lock order head screen -> `rex.display`).
  `dev/ng1/compositor.rs` (software compose), `dev/ng1/overlay.rs` (CPU blend, `blend_into`).
- `Renderer::present(&Screen, bar)`, `present_gpu_frame(buf,w,h,bar)`, `status()`.
  GL window = one frame texture (`FrameTexture`); wgpu Presenter lost its overlay layer.
- Overlays: blended in software on CPU and compatibility-resident frames; direct resident
  mode never had them.
- Gone: `gl_compositor.rs`, `headless_gl.rs`, `disp compositor`, `rex-dirty-upload`
  (+ `tests/rex3_dirty.rs`, `REX3_FORCE_FULL_UPLOAD`), iris-gui `GlCaptureRenderer`
  (`debug.gui_gl_capture` still parses, ignored).

Step 3a, second part (2026-12-18, user's direction: "everyone who has a wgpu compositor composes on
wgpu when wgpu renders the window; iris-gui keeps the software fallback; overlay a separate layer"):
- `Want.gpu` is now `Option<Arc<Gpu>>`: the device the window presents from (`Renderer::gpu`).
  GPU-raster boards answer `Composed::Gpu` only when it is their own (`Want::gpu_is`); CPU-raster
  Newport composes on it with `Ng1Scanout` (`Ng1Display::compose_on`, planes uploaded only when
  capture copied them). IMPACT/VPro CPU raster stay on software: their GPU scan-outs read
  GPU-resident memory, uploading all VRAM a frame is not worth it.
- Overlay: `Screen::overlay`/`overlay_on`, `Head::overlay(&mut Screen) -> bool` per presented
  frame; wgpu Presenter overlay layer (blended pipeline) back, GL window `overlay` FrameTexture,
  iris-gui blends with `disp::blend_overlay`. Not in screenshots/VNC. Direct resident Newport: none.
- Software compose: runs of one DID a row, gamma'd CMAP once a frame, cursor as a post-pass;
  `compose_reference` (per-pixel, cfg(test)) + `run_compositor_matches_the_per_pixel_model`.

Known failure, not from the split: `resident_lifecycle_machine_head1_checkpoint_round_trip`
(`--features wgpu`) fails on main at cd6fbc9be too: the primary head's VC2 decodes
(0,0) after `machine.start/stop`, expected the 1024x768 preset.

## Next steps, in order

3b. **wgpu window by default**, GL window as fallback when wgpu cannot start. Done 2026-12-18:
    `UiRenderer` defaults to `Wgpu` when built with `wgpu`, and `wgpu` is a default feature.
    Found on the way: since 3a the display thread took the size of a `Composed::Gpu` frame
    from `Screen`, which a GPU frame never fills, so Newport's resident direct mode showed
    nothing (the ignored direct_tests caught it). The thread now takes the size from the frame.
3. **Display stack**, done 2026-12-18: crate `iris-display` (display, disp, status,
   gfx_display, vga_font, wgpu; ~11k). `jit_feedback` and `thread_affinity` (own
   `PerfConfig`, filled in `Machine::new`) went to base; `WgpuPresent` moved into
   gfx_display (config re-exports); the status bar's GFIFO gauge uses
   `status::GFIFO_GAUGE_FULL` (const-asserted equal to `rex3::GFIFO_DEPTH`).
   The Newport compositor and overlay had already moved into ng1 in 3a.
   batch.rs's `full_retry_keeps_prepared_fill...` test split: the Recording half was
   already covered by `slot_and_record_are_transactional_at_each_limit`; the REX3 half
   is `rex3_flat_fill::a_retried_fill_is_prepared_once_and_advances_the_context_once`.
   Test helpers (`wgpu::test_gpu`, `gfx_display::testing`, `inject_device_loss`,
   `frame_now_as`, ...) behind `iris-display/test-support`. CI's GPU unit job runs
   `-p iris -p iris-display`.
4. **Board crates**: gr2 done 2026-12-18 (`iris-gr2`; `rex3_generic`'s colour
   packing -> `iris_base::rgb_pack`, snapshot's TOML helpers -> `iris_base::state_toml`;
   `crate::dev::gr2` is `pub use iris_gr2 as gr2`; GR2 replays now need `-p iris-gr2`).
   kona done 2026-12-18 (`iris-kona`; `dev::w1` and `TempPath` -> base, `nvram_in` stays in
   iris's `test_temp`; `save_png` -> `disp`; the manifest-keeps-kona-chunks test moved to
   `snapshot.rs` with hand-built `KonaChunk`s; its replay filters are now `-p iris-kona back::replay`).
   crime done 2026-12-18 (`iris-crime`; the 7 ip32 constants it decodes -> `crime::addr`,
   re-exported by ip32; `mace_ust` moved in as `crime::ust` (CRIME's TIME counts from it;
   `dev::mace_ust` re-exports); own `lightning` feature for the first-touch log; O2 replay
   is now `-p iris-crime replay_a_recorded_trace`).
   mgras done 2026-12-18 (`iris-mgras`; `GraphicsBoard`/`RasterUnit` -> `gfx_display`,
   `.kona()` -> `KonaProduct::of_board`; VC2 decode -> `iris_display::vc2`; `BinValue` ->
   `state_toml`; `LAST_PC` -> `smp`; widget windows -> `iris_base::widget`; own `hostgl`
   feature with optional `iris-hostcall`; mgras's own `gl`/`disp`/`wgpu` modules shadow
   the lower ones, so those are spelled `iris_base::gl`, `iris_display::{disp,wgpu}`;
   replays and JIT tests need `-p iris-mgras`). Kona's own `#![warn(dead_code,
   unused_imports)]` restored (the crate-wide allow had overridden it).
   odyssey done 2026-12-19 (`iris-odyssey`; needed no config fields after all, only
   `RasterUnit`, the widget windows and `WIDGET_HEART` (-> `iris_base::widget`); its tests
   that built a Heart and HeartRam use the board's `Recorder` and `Ram` (`tests::octane_board`);
   the Heart vector, Crossbow and profile-offer checks moved to `src/vpro_attach_tests.rs`;
   own `display`/`gl`/`wgpu` modules shadow the lower ones; test filters drop the `odyssey::`
   prefix and need `-p iris-odyssey`, CI's GPU board step runs it as a second command).
   ng1 done 2026-12-19 (`iris-ng1`; runtime needed only `state_toml`; five tests that
   need the machine, Workstation, the window UI, VNC or host input moved to
   `src/newport_tests.rs`, sharing the board's fixtures through `iris_ng1::testing`
   (probes, `wgpu/direct_fixtures.rs`); `test-support` also selects what `cfg(test)` did
   for iris's tests before (instrumented `CpuPlane`, no seeded shaders, no warm-up
   profile); `rec::tests` (the replay engine) is public under `test-support` for
   `display_stop_tests`; the resident-GPU items iris uses became `pub`, and the crate
   allows `private_interfaces`/`private_bounds`; corpus paths resolve against
   `repo_root()` (the manifest dir's parent); Newport test filters need `-p iris-ng1`
   and drop `dev::ng1::`). Every board is now its own crate. `[profile.release]` already sets
   `codegen-units = 1` for every crate, so the board crates need no profile entries.
5. **CPU** (86k), done 2026-12-19 (`iris-cpu`, all of `src/cpu` plus `exp`; `iris` has
   `pub use iris_cpu as cpu` and re-exports `with_cpu!`). What it reached up for:
   `MemoryMap` -> `iris_mem::memory_map`, with the Indy map and its address constants as
   `memory_map::ip22` (the CPU's default configuration and its tests use it; `ip22_bus`
   re-exports); the ELF reader -> `iris_base::elf`; `config::JitCompile` -> `iris_cpu::JitCompile`;
   `CpuDebug`/`StopReason` -> `cpu::cpu_debug` (`StopReason::to_gdb` became a local trait in
   `gdb_stub`); `CPU_PHYS_MASK` -> `cpu::build`; the cheritest dump address -> `cpu::testdev`;
   the one jitv2 test that used the Octane map builds it inline. Every CPU feature
   (`lightning`, `tlbvmap`, `tcache`, `jitv2*`, `idle-pause`, ...) is an `iris-cpu` feature the
   `iris` one turns on. `cargo loom` now names `-p iris -p iris-base -p iris-cpu`: since step 1
   it had run only `iris`'s models, missing the GFIFO and irq ones in `iris-base`.
6. **Release profile**, done 2026-12-19. Measured on the 2990WX, `--features lightning`
   unless noted, base = cd6fbc9be (one crate, fat LTO, one codegen unit):

   | Build | clean `iris` | one-file edit | suite vs base (2 runs, geomean) |
   |---|---|---|---|
   | base, fat | 12m42s | 12m32s | - |
   | split, fat | 13m04s | - | +8.5% |
   | split, thin | 8m03s | ~6m10s | +3.6% |
   | split, off | 6m25s | ~5m20s | -2.1% |
   | split, thin, `iris` cgu 16 (chosen) | 2m17s | 2m20s | +9.7% |

   With `lightning,jitv2`: base 20m05s clean, chosen 4m04s clean and 3m11s after an
   edit in `iris-cpu`. "Clean" is `iris` and the crates above it, dependencies built.
   LTO off is not enough: `iris-bench ab` (20 rounds) puts the interpreter 25-35%
   behind on mem/latency_l1/l2, 16-20% on bitops, histogram and cache_flush. The
   profiles show the same hot functions; the losses went away with thin LTO.
   The interpreter was then monomorphised in `iris` (the machines picked the cache type),
   so `iris`'s codegen units set both the CPU's code and the edit time; 16 was no
   slower than 1. jitv2, chosen vs base: `ab` at full kernel length (8 rounds) suite
   +1.7% [-2.3%, +5.0%], no kernel flagged. At the default short length (20 rounds)
   sys/uncached showed +27% and cache_flush +10% slower, but a full-length run had
   uncached at -4%: short runs mostly measure JIT compile latency there.
   The `iris-checks` hot-path tests pass on lto off and thin (GOT calls resolve).
   No separate fat `dist` profile: split+fat measured no faster than the chosen one.
   `cargo loom` runs all 11 models (iris 3, iris-base 4, iris-cpu 4); iris-cpu needed loom
   as a normal `cfg(loom)` dependency, since its library code uses it.

7. **CPU construction through `iris_cpu::build`**, done 2026-12-19. Machines describe
   their processor with `build::CpuSpec` (plain fields, a `core` closure for `MipsCore`
   settings, a `BatchHook` taking `&mut dyn BatchCtx`) and call `build::build`, which
   expands `with_cpu!`. Tests still use the generic `build_cpu::<C>` / `build_exec::<C>`.
   Tried compiling the interpreter in iris-cpu (`build` not inline, so `step_int` was
   emitted there): edits got only a little faster (machine file 140 -> 118 s, iris-cpu
   file 145 -> 130 s; the `iris` lib went 81 -> 68 s, the thin-LTO link stays ~50 s),
   and the interpreter got slower: `ab` suite +9.7% [+7.6%, +12.0%] with iris-cpu at one
   codegen unit, +3.9% [+1.5%, +5.6%] at 16. So `build` is `#[inline]`, which makes
   `iris` compile it and the interpreter with it, as before: suite -0.6% [-3.5%, +3.1%]
   against step 6, edits 132 s / 126 s. Why the interpreter runs faster when compiled in
   `iris`'s 16 units was not found; the old single-crate fat build (one unit) was
   ~10% behind too.
