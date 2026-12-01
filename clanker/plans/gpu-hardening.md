# GPU raster: hardening across the boards

Status, 2026-12-01: plan. Phase 0 done (stale "test-only" module headers in
`src/dev/ng1/`, the `GPUTodo.md` status and delivery sections). Phases 1-7
open.

Follows `GPUTodo.md` (Newport, M0-M16, merged), `wgpu-raster.md` (the common
layer and the VPro and IMPACT raster units) and `wgpu-ui.md` (the plain
`iris` window on wgpu). Started from an outside review of the merged
Newport work; the review was audited against the tree and the corrections
below are folded in.

## Where things stand

| Board | GPU raster | Framebuffer owner in wgpu mode | Backend gate | Direct present (`iris`) | Direct present (iris-gui) | End-to-end guest measurement |
|---|---|---|---|---|---|---|
| Newport (REX3) | `src/dev/ng1/wgpu/` (resident) | GPU; CPU sees only attributed readback | Vulkan, D3D12 only (`validate_newport_raster_gate`, `src/config.rs`) | yes, default | no; `newport_mode = "readback"` only | Atlantis, Showcase, desktop (TESTING.md) |
| IMPACT (MGRAS) | `src/dev/mgras/wgpu/` | GPU pages plus a CPU mirror for readers | none: any `gpu_backend` | yes (`renderer = "wgpu"`) | no; iris-gui ignores `renderer` | none; parity tests only |
| VPro (Odyssey) | `src/dev/odyssey/wgpu/` | GPU at every framebuffer boundary (M13) | none: any `gpu_backend` | yes (`wgpu-ui.md`) | no | none; parity tests and replay only |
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

### 2. GPU tests in CI

- Run the wgpu test sets on a software adapter: WARP (D3D12) on the Windows
  runner, lavapipe (Vulkan) on Linux. They supplement the hardware gate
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
