# GPU raster: hardening across the boards

Status, 2026-12-01: Phase 0 done (stale "test-only" module headers in
`src/dev/ng1/`, the `GPUTodo.md` status and delivery sections). Phase 1's
shared gate, fault policy and present opt-in done (see "Phase 1 results");
zero-readback tests, the direct-mode fallback, the IMPACT composite sync
and upload split closed the same day; Newport's own fault latch open. Phase 2:
the IMPACT transfer-read bug fixed, `IRIS_GPU_TESTS` and the CI job written
(not yet run on a runner). Phases 3-7 open.

Follows `GPUTodo.md` (Newport, M0-M16, merged), `wgpu-raster.md` (the common
layer and the VPro and IMPACT raster units) and `wgpu-ui.md` (the plain
`iris` window on wgpu). Started from an outside review of the merged
Newport work; the review was audited against the tree and the corrections
below are folded in.

## Where things stand

| Board | GPU raster | Framebuffer owner in wgpu mode | Backend gate | Direct present (`iris`) | Direct present (iris-gui) | End-to-end guest measurement |
|---|---|---|---|---|---|---|
| Newport (REX3) | `src/dev/ng1/wgpu/` (resident) | GPU; CPU sees only attributed readback | Vulkan, D3D12 only (`src/wgpu/gate.rs`) | yes, default | no; `newport_mode = "readback"` only | Atlantis, Showcase, desktop (TESTING.md) |
| IMPACT (MGRAS) | `src/dev/mgras/wgpu/` | GPU pages plus a CPU mirror for readers | Vulkan, D3D12 only (`src/wgpu/gate.rs`) | yes (`renderer = "wgpu"`) | no; iris-gui ignores `renderer` | none; parity tests only |
| VPro (Odyssey) | `src/dev/odyssey/wgpu/` | GPU at every framebuffer boundary (M13) | Vulkan, D3D12 only (`src/wgpu/gate.rs`) | yes (`wgpu-ui.md`) | no | none; parity tests and replay only |
| Express (GR2) | none; `gr2-jit` (M16 no-go) | CPU | n/a | no | no | span benchmarks only |
| O2 (CRIME/GBE) | none | guest RAM | n/a | no | no | none |
| InfiniteReality (KONA) | none | CPU pixel store | n/a | no | no | none |

Facts behind the gaps:

- CI never runs a GPU test. `.github/workflows/rust.yml` only runs
  `cargo check -p iris --lib --features wgpu`, and not on Linux. All
  Newport resident evidence is from one RTX 5070 (Vulkan, D3D12). The VPro
  common layer was first checked on an RX 6600 XT; there is no repeat.
- Metal is rejected for Newport but reachable for IMPACT and VPro without
  the completion, teardown and device-loss gate Newport was held to.
- `src/wgpu/device.rs` requests the adapter's own buffer limits. Lower
  limits on integrated or software adapters are untested against full
  Newport planes and 128 MiB VPro boards.
- IMPACT restore breadth left open in M12: guest context eviction, a
  textured scene, a guest-programmed resolution. The raw-RDRAM swizzle stays
  a recorded blocker.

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

Done when the board table above has no "none" in the backend column and
every row passes the same lifecycle test list.

#### Phase 1 results (2026-12-01)

Decisions (user): Newport's fault policy for all three boards; per-frame
readback only by explicit opt-in; no Metal override (no macOS host to test);
the gate lives in `src/wgpu/gate.rs`.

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

- IMPACT host GL composite syncs only its rows: `Mgras::composite` and
  `composite_index` call `mirror_sync_screen_rows`, a `sync_box` over the
  displayed buffers' full-width rows that `gpu_upload_screen_rows` sends
  back (`screen_rows` gives both the same box). Test
  `wgpu_host_composite_syncs_only_its_rows`: GPU drawing beside the frame
  in its rows survives the upload; drawing elsewhere stays marked.
- IMPACT uploads split by cause (`wgpu::Upload`: planes, transfer, TRAM,
  composite; `upload_counts`, printed by `mgras stats`). Staged transfer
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
  `src/wgpu/test_gpu.rs` (`gpu`, `or_skip`), including the IMPACT board
  tests, which used to panic with no adapter (`record::tests::gpu_board`).

### 2. GPU tests in CI

Progress (2026-12-01): `IRIS_GPU_TESTS=require` turns a no-adapter skip
into a failure; `software` also asks the unit tests for wgpu's fallback
adapter. `.github/workflows/rust.yml` job `gpu`: lavapipe on ready pull
requests and main, Metal (unit tests only, not gating) on main;
`cargo check --features wgpu` now runs on Linux too. Not yet run on a
runner: nothing in the job gates. Lavapipe gates once it has passed there.

WARP on this host (`IRIS_GPU_TESTS=software WGPU_BACKEND=dx12`, debug test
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
the job). Bring it back once the IMPACT crash is explained and fixed or
excluded with that reason, and the VPro unit tests take a size or step count
a software adapter finishes in minutes. If lavapipe shows the same VPro
slowness, the same change serves both.
`dev::odyssey::golden::vertices::the_vertex_side_gives_the_golden_numbers`
fails on this Windows checkout with and without `wgpu` and zero numeric
difference: unrelated, not investigated.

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
and Win32 shells after. Once it works, `newport_mode = "direct"` becomes
valid in iris-gui and the FEATURES.md and iris-gui-README.md caveats go.

### 4. Hardware and OS matrix (gates any default change)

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
- O2: poor fit. CRIME draws into guest RAM, which the CPU reads directly, so
  a GPU-authoritative framebuffer fights the unified memory. At most, compose
  the GBE display on the GPU.
- KONA: needs a workload and a bottleneck profile first.

### 7. Defaults

Decide per board, only after phases 2 and 4. Newport, IMPACT and VPro need
not move together.

## Order

0 → 1 → 2 → 3, then 4 and 5 in parallel, then 6 as evidence allows, then 7.
CI comes before the GUI presenter: without it, changes across three boards
are only tested on one machine.
