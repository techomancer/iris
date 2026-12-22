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
CPU with the notice (the simulator GPU has no indirect dispatch). The first,
failed build left nothing behind that stopped the second.
