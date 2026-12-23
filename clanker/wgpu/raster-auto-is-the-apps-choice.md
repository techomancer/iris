# `raster = "auto"` is the apps' choice, and `cpu` everywhere else

Status: added 2026-12-22 (branch `apple-wgpu-display`).

`RasterUnit::Auto` (`iris-display/src/gfx_display.rs`). The core never
resolves it: every test in the core is `== RasterUnit::Wgpu`, so `auto` is the
CPU raster in standalone `iris`, headless, CI and the shells that read frames
back. Do not add a core-side resolution without deciding what standalone
users on Vulkan and D3D12 should get.

**Where it becomes the GPU.** `iris-gui/core/src/model/handle.rs`, at start:
when the shell presents directly (`frame_sink.direct()`) and
`MachineConfig::auto_raster_prefers_gpu()` (every GPU-raster board in the
machine is an IMPACT or a VPro), it builds a copy of the config with
`raster = "wgpu"` and `renderer = "wgpu"`. If that build fails for any reason
it builds the config as written (CPU) and sends `Evt::Notice`
(`emu-raster-on-cpu`). The file keeps `auto`.

**A refusal is remembered for the run of the app.** `GPU_RASTER_REFUSED`
(`handle.rs`, `gpu_raster_refused()`): set when the GPU build fails, and when
a machine that took the GPU through `auto` latches a fatal device fault
(`Workstation::fatal_fault`, polled on the status tick). After it, `auto`
machines build on the CPU without trying, the notice is not repeated, and the
switch reads off. One flag for every board kind, not saved between runs.

**No live fallback.** A GPU that fails under a running board still stops the
machine for good: the board's state was on the GPU. The app only says so
(`emu-raster-gpu-failed`) and uses the CPU at the next power on. The fault
path was not exercised: there is no hook to inject a GPU fault.

**`gpu_present` with `auto`** is accepted by `validate_gpu_raster_gate` and
unused where `auto` is the CPU.

**Why not Newport.** Its 2D work was no faster on the Metal raster than on
the CPU (`a-workgroup-costs-a-microsecond-bin-with-fewer.md`).

**Who gets it.** `NewMachine::build` writes `auto`. Existing machine files
have `raster = "cpu"` written out (the GUI saves every key), so they cannot
be told from a user's own choice and are left alone.

**The switch.** "Draw on the GPU" shows on for `wgpu`, and for `auto` where
`auto` would take the GPU. Either click writes `wgpu` or `cpu`: an explicit
`wgpu` has no fallback and refuses to start on a GPU that cannot run it.

**Seen (M1, 2026-12-22).** Mac app: Indigo2 Solid IMPACT with `auto` logs
"raster engine on the GPU: Metal"; Octane V12 has its GPU unit up and the CPU
raster thread stopped. iPhone simulator: the IMPACT machine starts on the
CPU with the notice (the simulator GPU has no indirect dispatch), also with
`gpu_present = "readback"` in its file; a second power on gives no notice and
makes no GPU attempt, and the switch then reads off. The first, failed build
left nothing behind that stopped the second.
