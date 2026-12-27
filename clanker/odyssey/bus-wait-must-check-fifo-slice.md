# Waiting bus accesses must check `fifo.slice` after `fifo.pending()`

## Symptom

On `--raster wgpu`, live GL applications (such as `ioquake3`) showed wrong
textures bound to quads, corrupted UI/billboards, and dropped quads (causing
cursor trails), while `--raster cpu` and single-threaded offline replays
rendered cleanly.

## Cause

`worker.rs:work_run` sets `fifo.slice = true`, borrows `&mut *board.get()`,
runs `work_step()` (which calls `fifo.retire()`, making `fifo.pending()`
become `false`), and then runs `gpu_upload_tick(!behind)` ->
`GpuRaster::flush()` before dropping `&mut Board` and clearing `fifo.slice = false`.

`BoardLocks::quiesce` already waited on `!fifo.pending() && !fifo.slice`, but
`BoardLocks::bus_read` and `BoardLocks::bus_write` only checked `fifo.pending()`
(and `raster.pending() != 0`, which is always `0` on `--raster wgpu`). Any
waiting MMIO access arriving in the post-retire window while `odyssey-work` was
inside `gpu_upload_tick()` took a second `&mut Board` on the CPU thread and ran
`GpuRaster::flush()` concurrently with `odyssey-work`, corrupting `tex_slots`,
`tex_map`, and the active batch.

Additionally, `ODSY_PATCH_CMD_READ` (`0x120004`) is a read-and-discard bus
flush issued after FIFO tag writes; classifying it as a waiting register forced
a full `GpuRaster::wait()` every frame and hit the `fifo.slice` window
continuously.

## Rule

- Every waiting path in `BoardLocks::bus_read` and `BoardLocks::bus_write` must
  check `self.fifo.pending() || self.fifo.slice.load(Ordering::SeqCst)` in that
  exact order (`pending` first, then `slice`, matching `quiesce`) before
  borrowing `BoardCell`.
- Keep `ODSY_PATCH_CMD_READ` (`0x120004`) in `access_waits`'s non-waiting set
  and serve it directly from `HostInterface` (`front_register`), never stalling
  the pipeline.
