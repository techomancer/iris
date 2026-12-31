# The screen follows the board's resolution; boards report it with fit

Status: design, 2026-12-31 (branch hires, on top of PR #782's idea).

`Screen` (iris-display/src/disp.rs) no longer has a fixed 2048 x 2048
layout. It starts there (`FB_STRIDE` x `FB_MAX_H`) and grows when a head
calls `fit(w, h)` / `set_size(w, h)` with a larger mode, up to
`SCREEN_MAX` (8192). It never shrinks. `layout()` bumps on each growth.

Rules when touching display code:
- Read and write the buffers with `screen.stride()`, never `FB_STRIDE`.
  `FB_STRIDE` is now only the smallest layout (and Newport's own plane
  stride inside iris-ng1, which is a different thing).
- A head that composes into `fb_rgb` must `fit`/`set_size` before writing
  a mode that may be wider than 2048. Setting `screen.width` directly is
  still allowed for modes known to fit; the display thread clamps the
  size to the buffers as a guard.
- Newport's overlay (`overlay.rs`) and IMPACT's frame code
  (`iris-mgras/src/frame.rs`, `OUT_STRIDE`) still write rows of 2048.
  That holds because neither board asks for more than 2048 wide; both
  `debug_assert` the screen's stride. Converting them is mechanical if
  that ever changes.
- The wgpu presenter grows its frame, overlay and status layers on a
  larger frame (`Presenter::fit`); the GL window remakes its frame,
  overlay and bar textures when `(stride, rows)` changes. The status strip
  is `STRIP_STRIDE` = `SCREEN_MAX` wide (512 KB), not resized.
- `Renderer::present_gpu_frame` takes the overlay's stride.

VPro limits are all tied to `ODSY_MAX_WIDTH` x `ODSY_MAX_HEIGHT`
(2560 x 2048): the polygon marks, the GPU batch grid (`PLANE_SPAN`), the
GPU scan-out's frame buffer and the copy kernel's scratch. The marks are
in snapshots: a snapshot from a 2048-wide build is laid out again on
restore (`ODSY_OLD_MARK_WIDTH`). Raising the maximum again needs the same
conversion from the previous width.

The guest side: IRIX's VPro formats stop at 1920 x 1200; 2560 x 1440 needs
a `vfc` timing (50 Hz, about 200 MHz, under the board's 202.6 MHz clock)
and `setmon`. No `.vfo` is in the repo yet.
