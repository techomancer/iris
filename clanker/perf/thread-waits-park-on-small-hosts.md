# Producer waits park after spin+yield instead of yield-spinning (KONA, Newport)

**Status: current (2026-12-24).**

**Keywords:** perf,threads,park,yield,kona,newport,rex3,small-host,2-core

## Symptom

Several producer threads waited for their worker threads by
yield-spinning forever once a spin budget ran out (KONA's hip thread
in `state`/`submit`/`drain`, Newport's REX3 processor parking only
2 ms at a time = ~500 wakeups/s when idle). On a 2-core host the
spinning producer takes cores from the very workers it waits on, and
the 500 Hz wakeups keep the box out of deep idle states. The same
shape was already fixed in Odyssey's ring wait and CRIME's bin wait.

## Fix

- KONA (`iris-kona/src/back/tiles.rs`): the three producer waits go
  through `wait_step` — spin, then yield, then `park_timeout(50us)`
  slices, rechecking (and retiring) each slice.
- Newport (`iris-ng1` REX3 processor): the park backstop is 2 ms only
  while a wgpu resident batch is open and ageing toward its flush
  (`ResidentGpu::batch_pending`, exposed through `ResidentRaster` and
  the `ResidentBackend` trait); with no batch pending — the CPU
  raster and every idle desktop — it is 50 ms of pure paranoia
  backstop. Pushes still unpark at once, so drawing latency is
  unchanged; device-health polling drops to 20/s only while idle,
  when there is nothing to poll about.

Already right, verified this round: GR2/MGRAS/Odyssey-work engine
sleeps (50 ms backstops on the two-phase park protocol), CRIME
workers (backoff, then 100us idle spin, then condvar), SCSI/NIC
threads (condvar/Wake), the crm-jit and gr4-jit compile threads
(channel-blocked), ISP/NVMe ring threads (Wake), and the display
refresh thread (parks to its next deadline).

Left alone deliberately: the hptimer's 50us spin margin (measured,
audio pacing), the REX3 linger (measured producer slowdown without
it), Odyssey's 100us `GAP` (hurry-unparked; the wait is the design),
and `idle-pause`'s compile-time opt-in (release GUI builds ship it;
the CLI default is the maintainer's documented choice).
