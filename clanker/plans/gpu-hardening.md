# GPU raster: hardening across the boards

Status update, 2026-12-22 (branch `apple-wgpu-display`): Metal is admitted
for Newport, IMPACT and VPro after an Apple M1 run of every suite and a PROM
screen per board; the Mac, iPad and iPhone shells present directly through
`DirectHead`. What that run did not cover (an IRIX workload, performance,
iOS devices) is in `clanker/wgpu/metal-is-admitted-for-the-raster-units.md`.
The Metal lines below describe the state before it.

Status, 2026-12-15: rebased onto upstream main `3ec0f7dd` (after
v2026.12.12). Phase 0 done. Phase 1 done except Newport's own fault latch
(see "Phase 1 results"). Phase 2: the IMPACT transfer-read bug fixed,
`IRIS_TEST_GPU` and the CI job written. The job has lavapipe and, since
the redistributable WARP 1.0.23 passes every test, WARP again. The branch has
not been pushed, so the job has never run on a runner; that is the next step.
New in phase 2: GPU coverage for Newport's RGB24 RWPACKED decode (see
"Upstream since 2026-12-01"). Phases 3-7 open.

Follows `GPUTodo.md` (Newport, M0-M16, merged), `wgpu-raster.md` (the common
layer and the VPro and IMPACT raster units) and `wgpu-ui.md` (the plain
`iris` window on wgpu). Started from an outside review of the merged
Newport work; the review was audited against the tree and the corrections
below are folded in.

## Where things stand

| Board | GPU raster | Framebuffer owner in wgpu mode | Backend gate | Direct present (`iris`) | Direct present (iris-gui) | End-to-end guest measurement |
|---|---|---|---|---|---|---|
| Newport (REX3) | `iris-ng1/src/wgpu/` (resident) | GPU; CPU sees only attributed readback | Vulkan, D3D12 only (`iris-display/src/wgpu/gate.rs`) | yes, default | no; `gpu_present = "readback"` only | Atlantis, Showcase, desktop (TESTING.md) |
| IMPACT (MGRAS) | `iris-mgras/src/wgpu/` | GPU pages plus a CPU mirror for readers | Vulkan, D3D12 only (`iris-display/src/wgpu/gate.rs`) | yes (`renderer = "wgpu"`) | no; `gpu_present = "readback"` only | none; parity tests only |
| VPro (Odyssey) | `iris-odyssey/src/wgpu/` | GPU at every framebuffer boundary (M13) | Vulkan, D3D12 only (`iris-display/src/wgpu/gate.rs`) | yes (`wgpu-ui.md`) | no; `gpu_present = "readback"` only | none; parity tests and replay only |
| Express (GR2) | none; `gr2-jit` (M16 no-go) | CPU | n/a | no | no | span benchmarks only |
| O2 (CRIME/GBE) | none; binned multithreaded CPU raster with built-in and `crm-jit` kernels (`d2388417`) | guest RAM | n/a | no | no | Quake replay, desktop (CPU raster) |
| InfiniteReality (KONA) | none | CPU pixel store | n/a | no | no | none |

Facts behind the gaps:

- CI has never run a GPU test. The `gpu` job in `.github/workflows/rust.yml`
  (lavapipe gating, Metal not gating) exists only on this branch, which has
  not been pushed. All Newport resident evidence is from one RTX 5070
  (Vulkan, D3D12). The VPro common layer was first checked on an RX 6600 XT;
  there is no repeat.
- Metal and GL are refused on all three GPU boards (phase 1). The new iPad
  app (`iris-gui/frontends/uikit`, upstream `7453c95c`) is Metal-only, so
  no GPU raster reaches it. (2026-12-22, branch `apple-wgpu-display`: its
  display is wgpu on Metal through `DirectHead`; rasters are still refused.) Until phase 4
  admits Metal, the iPad (and the Mac) draw every board on the CPU.
- `iris-display/src/wgpu/device.rs` requests the adapter's own buffer limits. Lower
  limits on integrated or software adapters are untested against full
  Newport planes and 128 MiB VPro boards.
- IMPACT restore breadth left open in M12: guest context eviction, a
  textured scene, a guest-programmed resolution. The raw-RDRAM swizzle stays
  a recorded blocker.

## Upstream since 2026-12-01

What the 35 upstream commits up to `3ec0f7dd` change for this plan:

- **Newport RGB24 decode reaches the GPU state** (`0bcb206c`, then
  `84762b86`). With DRAWMODE1 RWPACKED set (NetBSD's Xorg), WRMASK and
  fast-clear COLORVRAM are physical planes and are decoded to BGR. Without it
  (IRIX's NG1 X server) they are packed BGR already. The decode lives in
  `rex3_generic::framebuffer_write_mask` and `fastclear_color`, which the
  interpreter, flat fills, the JIT and the GPU state (`wgpu/command.rs`
  `RexStateSlot`, `wgpu/line.rs`) all call. The first commit decoded every
  RGB24 draw and broke IRIX 6.5's login screen. Only the release-run 6.5.22
  boot golden caught it. On the GPU side, only
  `rgb24_state_masks_preserve_physical_plane_selection` (a state-slot unit
  test) pins this. The drawing tests (`rex3_tests.rs`, the NetBSD RGB24 fill
  matrix and `irix_rgb24_fastclear_keeps_packed_colorvram_and_wrmask`) run
  on the interpreter and the JIT, not on the resident raster. Added to
  phase 2.
- **The O2's CRIME is rebuilt** (`d2388417`): primitives binned into 8x8
  blocks, drawn by `[graphics] threads` workers, fragment kernels built in
  (260 keys) or compiled by `crm-jit`. `[graphics] threads` and `tile` are
  now shared by the O2, VPro and InfiniteReality, and
  `GraphicsSection::threads(default)` takes the board's default (O2 3,
  VPro 2). The rebase kept that and replaced `newport_wgpu_mode` with
  `wgpu_present`. This strengthens phase 6's O2 verdict: a fast CPU raster
  now exists, so a GPU raster has even less to gain.
- **iPad app** (`7453c95c`, interpreter only, no `wgpu`): see "Facts behind
  the gaps". Phase 3's shell list does not include UIKit until phase 4
  admits Metal.
- **Unchanged by upstream**: `iris-display/src/wgpu/`, `iris-mgras/src/wgpu/`,
  `iris-odyssey/src/wgpu/` and the CI workflow. The rebase conflicts were all
  in configuration and docs (`config.rs`, `main.rs`'s iOS `cfg` around the
  window, `ip30_machine.rs`'s board threads, `FEATURES.md`, `CHANGELOG.md`).

## Phases

### 0. Make the records match the code (done)

- `resident.rs`, `direct.rs`, `ng1/mod.rs`: production modules, not
  test-only. `rex3_frame.rs` and `rex3_lifecycle.rs` build with `wgpu`;
  only `rex3_plane.rs` is test-only.
- `GPUTodo.md`: status says merged; the pre-merge delivery and coordination
  sections are a short history.

### 1. One contract for the three GPU boards

Write the contract once and check each board against it:

- which copy is authoritative, and when a CPU copy may be read;
- no routine readback: zero bytes during ordinary drawing and presentation;
- every observation attributed with reason and bytes;
- first-error sticky fault, `BUS_ERR` on the bus, `NotReady` from display,
  cleared only at power-on reset;
- snapshot save syncs, restore reseeds; device-loss fault injection tests on
  each board;
- allowed backends.

Then:

- Apply Newport's Vulkan/D3D12 gate to IMPACT and VPro, or record a
  deliberate exception with the evidence for it. Prefer moving the gate into
  one place that all three boards call.
- Decide whether IMPACT keeps its CPU mirror. If it does, state which
  readers use it and what keeps it current, and count its sync bytes the way
  Newport and VPro count theirs.

  Status 2026-12-19: kept, as a readback target only. With the unit every
  drawing path is a record (the host GL composite became store records), the
  scan-out composes on the GPU, and nothing on the CPU writes the planes
  (`write_pix`/`write_cid` are test-only now, for seeding the unit). The mirror is written
  only by `sync`/`sync_box`, for these readers: guest DMA and PIO pixel reads
  (`gpu_sync_transfer`, the read's box only), snapshots, state hashes,
  `mgras shot`/fbdump and test validation; each counts its bytes under its
  `Observation`. glCopyPixels and glCopyTexImage cannot stay on the GPU: the
  driver round-trips them through host memory (a read DMA, then a draw or a
  texture load from RAM), so the guest sees the bytes. TRAM's one writer is
  the CPU texture loader (its data come from host DMA); dirty 16 KiB pages go
  up before the next textured batch, and glGetTexImage reads the CPU copy,
  which is authoritative. Dropping the mirror would only save memory: the
  readers would then read the box into a scratch buffer instead.

Done when the board table above has no "none" in the backend column and
every row passes the same lifecycle test list.

#### Phase 1 results (2026-12-01)

Decisions (user): Newport's fault policy for all three boards; per-frame
readback only by explicit opt-in; no Metal override (no macOS host to test);
the gate lives in `iris-display/src/wgpu/gate.rs`.

The contract as it now stands:

| Item | Newport | IMPACT | VPro |
|---|---|---|---|
| Backend gate | `gate::open_raster_gpu` (`machine.rs`) | same (`mgras/mod.rs` `with_raster_at`) | same (`odyssey/board.rs` `enable_gpu`) |
| Config gate | `MachineConfig::validate_gpu_raster_gate`: names, and direct needs `renderer = "wgpu"` unless `gpu_present = "readback"` | same | same |
| Sticky fault | `ResidentRaster` latch, `MachineFatal` | `crate::gpu_fault::GpuFault` | `GpuFault` |
| `BUS_ERR` / `NotReady` | yes | yes | yes |
| Machine stops, refuses start/reset | Indigo2 `Machine` | Indigo2 `Machine`, `OctaneMachine` | `OctaneMachine`, `sn::Machine` (Fuel, Tezro, Onyx 3000) |
| Board power-on | clears lesser faults, not device loss | no board reset (nothing to clear: all faults are device faults) | clears a rejection, not a device failure |
| Device-loss injection test | `rex3_tests.rs`, `resident_tests.rs` | `mgras_tests.rs` `wgpu_device_loss_closes_the_board_and_reaches_the_machine` | `odyssey/tests/fault.rs` `injected_device_loss_closes_the_gpu_board_for_good` |
| Machine-level fatal test | `machine.rs` `fatal_device_event_stops_machine_and_blocks_restart` | (Indigo2 path shared) | `ip30_machine.rs` `a_gpu_board_fault_stops_the_octane_for_good` |

On Newport every resident fault (including an unsupported-operation
rejection) is sent to the machine, so the board-level "lesser faults clear
at reset" path is reached only without a machine. `GpuFault` copies that.

Audit corrections: VPro's scan-out already counts composed frames and
readback bytes (`odyssey/wgpu/scanout.rs` `counts`, printed by `odyssey/debug.rs` `gpu_text`).
IMPACT's scan-out has the same `counts` but nothing showed it; the board
now keeps `gpu_frame_bytes` beside `gpu_frames` and the monitor prints it.

Done since (2026-12-01):

- Zero-readback tests for an ordinary workload in direct mode: IMPACT
  `mgras_tests.rs` `wgpu_direct_frames_read_nothing_back`, VPro
  `odyssey/tests/present.rs` `direct_frames_read_nothing_back`. Three
  frames drawn and composed for a same-device renderer: no frame readback,
  no unit observation; then one explicit observation is counted and shows
  the GPU drew.
- No silent fallback to readback in direct mode on any board.
  `gfx_display::needs_board_presenter` (Newport's own flag, or `direct`
  with a board GPU) is checked by the `iris` window (`ui.rs` `open`: a GL
  renderer or a failed same-device presenter fails startup) and by iris-gui
  (`core/src/model/handle.rs`: refused before the capture renderer goes in).
  The window learns `gpu_present` from `main.rs`.

- IMPACT host GL composite syncs only its rows (superseded 2026-12-19:
  the composite is now drawn on the unit as store records, with no
  readback and no page upload; `clanker/plans/wgpu-raster.md`, test
  `wgpu_host_composite_is_drawn_on_the_gpu`).
- IMPACT uploads split by cause (`wgpu::Upload`: planes, transfer, TRAM,
  composite (the staged frame pixels since 2026-12-19); `upload_counts`, printed by `mgras stats`). Staged transfer
  pixels were not counted at all before.

Open in phase 1:

- Newport keeps its own `ResidentError` latch rather than `GpuFault`.

Closed into phase 2 (2026-12-01):

- `transfer_reads_see_the_drawing` (step 64, line 4): a real bug, not a test
  artefact. `Rss::gpu_sync_transfer` synced the block's corners, but a read
  line is `XFRSIZE` pixels from the start column (may pass `xe`) and HQ3's
  DMA loop reads as many lines as the guest asks (may pass `ye`); those
  pixels came from a stale mirror. It now takes the line read (`Some(line)`
  for DMA, None for PIO's `rd_line`) and syncs the block's rows through that
  line across the transfer's columns. The drawing itself always matched.
- Silent skips: every GPU test opens its device through
  `iris-display/src/wgpu/test_gpu.rs` (`gpu`, `or_skip`), including the IMPACT board
  tests, which used to panic with no adapter (`record::tests::gpu_board`).

### 2. GPU tests in CI

Progress (2026-12-01): `IRIS_TEST_GPU=require` turns a no-adapter skip
into a failure; `software` also asks the unit tests for wgpu's fallback
adapter. `.github/workflows/rust.yml` job `gpu`: lavapipe on ready pull
requests and main, Metal (unit tests only, not gating) on main;
`cargo check --features wgpu` now runs on Linux too. Not yet run on a
runner: nothing in the job gates. Lavapipe gates once it has passed there.

WARP on this host (`IRIS_TEST_GPU=software WGPU_BACKEND=dx12`, debug test
binary, one test per process, 2026-12-01):

- IMPACT unit (`mgras/wgpu/tests.rs`): 10 of 13 kill the process inside
  WARP (0xC0000005, two 0xC0000374 heap corruption), with DXC and static
  DXC alike; FXC refuses the uber-shader (D3DCompile 0x80004005). The 3 that
  pass draw no raster primitives. The same tests pass on the RTX 5070's
  D3D12. Not yet isolated: a WARP fault, or undefined behaviour in our
  shader that hardware tolerates. Lavapipe running the same shader would
  tell the two apart.
- Newport compose: passes (about 25 s).
- VPro unit: `blends_logic_ops_masks_and_stencil` fails an assertion
  (exit 101, message not captured); `blit_runs_store_as_the_cpu_paint_path`
  ran for many minutes at full CPU with no output and was stopped. As
  written, the VPro unit set is too slow for a WARP job; it needs a smaller
  size or a step count for software adapters.
- Common layer and board tests: not reached.

So the job has no WARP leg (dropped 2026-12-01, reason in a comment above
the job).

WARP again, 2026-12-15, with the redistributable WARP 1.0.23 (NuGet
`Microsoft.Direct3D.WARP`, released 2026-12-01, the first build licensed to
ship with applications). That NuGet build is loaded with `IRIS_WGPU_WARP_DLL` (by
full path, before the first instance; D3D12 then reports driver `1.0.23.0`
instead of the system's `10.0.26100.10248`). Each test ran in its own
process, with `RUST_MIN_STACK=67108864`:

- **All 82 CI-selected tests pass** (`wgpu::` and the board set), in about
  25 minutes in all. IMPACT unit tests take about 2 minutes each. VPro units
  take 13 tests in 60 s, and Newport takes 25 in 130 s.
- The IMPACT crash was the system WARP, not our shader. On the system WARP,
  even with the large stack, 10 of 13 IMPACT units still die (9 with
  0xC0000005, `textured_triangles_` with 0xC0000094, an integer divide by
  zero). WARP 1.0.23 passes all 13.
- Under 1.0.23 the IMPACT units need more than the default 2 MiB test-thread
  stack: they overflow (0xC00000FD) at 2 MiB and pass at 4 MiB. Hardware
  D3D12 passes at 2 MiB. Open risk, not tried: the IMPACT board opens its
  GPU and builds its raster unit (`Mgras::with_raster_at`) during machine
  construction, not on one of the 64 MiB machine threads, so `iris` on a
  WARP-only host might overflow the same way.
- The VPro slowness was the system WARP too. `blit_runs_store_as_the_cpu_paint_path`
  takes 6 s and `blends_logic_ops_masks_and_stencil` takes 4 s on 1.0.23.
  Both pass the 300 s cap without finishing on the system WARP. No
  software-adapter size is needed.

So the WARP leg is back (2026-12-15), pinned to the NuGet build. On
`windows-latest` the job downloads `Microsoft.Direct3D.WARP` 1.0.23 (checked
by SHA-256), unpacks it under `RUNNER_TEMP` (outside the test binary's
directory), and sets `IRIS_WGPU_WARP_DLL`, `IRIS_WGPU_ADAPTER=Microsoft Basic
Render Driver` (so the boards' `auto` opens WARP too), `IRIS_TEST_GPU=software`,
`WGPU_BACKEND=dx12` and `RUST_MIN_STACK=8388608`. The DLL loads only if it is
newer than the runner's own WARP. Should it not load, D3D12 falls back to
the runner's WARP without an error, so a last step fails the job unless every
adapter the tests opened reports driver `1.0.23.`. Not gating, like
lavapipe, and not yet run on a runner.
`dev::odyssey::golden::vertices::the_vertex_side_gives_the_golden_numbers`
fails on this Windows checkout with and without `wgpu` and zero numeric
difference: unrelated, not investigated.

- Push the branch and open the pull request as ready (the job skips
  drafts), so lavapipe and Metal run once. Record the results here. Lavapipe
  gates only after it has passed.
- Newport RGB24 on the resident raster: run the NetBSD RGB24 fill matrix
  (RWPACKED: fast and slow block, span, shaded line, XOR, screen-to-screen
  against physical colours and masks) and IRIX's packed fast clear (no
  RWPACKED) on the GPU, and compare each with the interpreter pixel for
  pixel. A GPU copy of the state that drops RWPACKED, or decodes it twice,
  would otherwise show up only in a boot golden.
- Run the wgpu test sets on a software adapter: WARP (D3D12) on the Windows
  runner (dropped for now, see above), lavapipe (Vulkan) on Linux. They supplement the hardware gate
  rather than replace it (`GPUTodo.md`, Validation).
- Add `cargo check --features wgpu` on Linux.
- A macOS Metal job that runs the tests but does not gate, to collect
  evidence for phase 4.
- Expect some tests to need adapter-aware skips (timing, latency bounds).
  Skip with a printed reason, never pass silently; a test must still assert
  that the GPU engine actually ran.

### 3. Direct presentation in iris-gui

iris-gui ignores `renderer`, so all three GPU boards present through
readback there. Design question first: device ownership. Either eframe's
wgpu renderer adopts the board's `Gpu` (adapter, device, queue), or the
board is created on the device eframe made. Both need the same-device check
the standalone window already does. Do the egui shell first; GTK4, AppKit
and Win32 shells after (UIKit only once Metal passes phase 4; AppKit's
Metal view needs the same). Once it works, `gpu_present = "direct"` becomes
valid in iris-gui and the FEATURES.md and iris-gui-README.md caveats go.

### 4. Hardware and OS matrix (gates any default change)

Done 2026-12-15 on this host's AMD Radeon integrated GPU (driver
32.0.21042.62, picked with `IRIS_WGPU_ADAPTER=amd`), Vulkan and D3D12 each:
the `wgpu::` units (69), the board set (13), Newport's resident (24) and
direct scan-out (10) hardware tests all pass. On the RTX 5070 the same sets
pass on the rebased tree. A guest workload on the iGPU has not been run.

AMD and Intel (integrated) on Windows; Linux with Mesa radv and anv;
macOS Metal; a lower-limit adapter. For each: the resident gate, the
lifecycle matrix and one guest workload per board. Metal joins a board's
allowed backends only after it passes that board's completion, teardown and
device-loss tests.

### 5. IMPACT and VPro breadth

- The IMPACT restore tests M12 left open.
- An end-to-end guest measurement for each, in the Atlantis style (same
  disk, CPU raster against each GPU backend, warm-up, measured interval,
  throughput, host CPU, presentation latency), on Octane IMPACT and VPro.
  Pick a workload where the board is the bottleneck, not the guest CPU.

### 6. Boards with no GPU path (evidence first)

- GR2: the M16 no-go for a resident RE3 raster stands. The cheaper step is
  CPU raster with GPU presentation, which removes the 1,310,720-pixel host
  scan per frame that failed the no-readback gate, without reopening the
  raster decision. Measure before building.
- O2: poor fit, and since `d2388417` not needed for speed. CRIME draws
  into guest RAM, which the CPU reads directly, so a GPU-authoritative
  framebuffer fights the unified memory. The binned multithreaded CPU raster
  now draws textured GL about 2.5 times faster and flat fills about 8 times
  faster per pixel with its kernels. At most, compose the GBE display on the
  GPU, and only if a profile shows GBE scan-out on the host is the cost.
- KONA: needs a workload and a bottleneck profile first.

### 7. Defaults

Decide per board, only after phases 2 and 4. Newport, IMPACT and VPro need
not move together.

## Order

0 → 1 → 2 → 3, then 4 and 5 in parallel, then 6 as evidence allows, then 7.
CI comes before the GUI presenter: without it, changes across three boards
are only tested on one machine.

Next (2026-12-15): push and open the pull request so the `gpu` job runs
(lavapipe and WARP; Metal on main). Then add the Newport RGB24 resident tests, and check the IMPACT
construction-thread stack on a WARP-only host. Newport's `ResidentError`
latch can go to `GpuFault` at any point.
