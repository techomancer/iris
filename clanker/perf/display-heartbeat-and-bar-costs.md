# Display heartbeat: the wgpu presenter does not re-take an unchanged picture

Status: current (2026-12-28), branch `perf/display-pass`.

`Screen::status_bar_only` already told the GL window to skip its frame
upload on a heartbeat (see `window-presents-only-what-changed.md`), but the
wgpu `Presenter` had no such signal: every present — heartbeat included —
uploaded the whole CPU frame (`queue.write_texture`) or re-dispatched the
full-frame unpack compute for a device frame, then uploaded the status
texture. On a 2-core i3 that is a 1280x1024 RGBA upload plus an unpack pass
at 10 Hz for a bar redraw.

The signal now travels with the present: `Presenter::present(..., unchanged)`
and `Renderer::present_gpu_frame(..., unchanged)`, set by the display
thread's `Slot` exactly where `status_bar_only` is set (no new frame, one
already shown). The presenter skips the upload/unpack only when the layers
hold that size already (`shown` matches; for a device frame the unpacked
buffer and size must match too), and still uploads the overlay and status
bar and draws. iris-gui's direct renderer early-returns its GPU present on
`unchanged` like its CPU one. Tests:
`an_unchanged_present_keeps_the_held_picture`,
`an_unchanged_gpu_present_skips_the_unpack`.

Same pass, smaller items on the refresh thread:

- The status bar is rendered only when a renderer is installed to show it
  (`Slot::frame`); a headless run no longer draws it at the 10 Hz heartbeat
  (the activity lights clear at the first present instead).
- `StatusBar` drawing allocates nothing: the fastest-MIPS text goes through
  a stack buffer (`StackText`, same `{:6.1}` formatting), SCSI digits are
  one glyph (`Pen::text1`), rectangles are row slice fills, and glyphs
  write only lit pixels (the strip is pre-filled `BAR_BG` and text never
  overlaps a gauge). Measured on an i3-4130, release: 8.9 -> 5.0 us per
  1280-wide render, full-strip hash unchanged at 300/1280/2048 px.
- A screenshot copied the whole `FB_STRIDE x FB_MAX_H` rgba buffer
  (16 MiB); it now copies the rows the PNG reads.

Tried and reverted on measurement: GR2's compositor (`gr2comp::compose`)
with a cycling xmap index instead of `dx % 5` and a per-run decoded mode
word measured ~19% slower (9.1 vs 7.7 ms per 1280x1024 frame on the i3):
the constant-divisor modulo compiles to a multiply trick the loop
unrolls around, while the index counter is a serial dependency. Pixel
output was identical (same checksum); the change was dropped rather than
shipped slower.

Also checked and left alone: MGRAS raster engine counts are not auto-capped
by host size, because a snapshot records the count and refuses to restore
under a different one (`meta.raster_engines != self.nrss` is an error) —
capping by host would make snapshots non-portable between machines.
`HeadHandle::beam` has no production callers (boards use vblank/line
events), so its `u128` divisions are not a hot path.
