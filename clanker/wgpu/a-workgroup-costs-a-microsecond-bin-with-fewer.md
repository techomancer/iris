# A workgroup costs about a microsecond: the bin pass runs a quarter as many

Status: rule and measure, 2026-12-22 (branch `apple-wgpu-display`), an Apple
M1 on Metal. The pass is the common one (`iris-display/src/wgpu/shaders/
bin.wgsl`), so Newport, IMPACT and VPro all changed; verified on Metal only.

**Symptom.** After Newport's raster kernel stopped copying its state slot,
the bin pass was the largest piece of a text scroll (1.0 s of 2.7 s of GPU
time). IMPACT's PROM showed why: a batch of **one** primitive covering the
screen spent 1.65 ms binning.

**Cause.** The pass ran one workgroup for every 4 x 4 tiles of the batch's
cover: 1,280 for a full screen. On the M1 a 64-lane workgroup with barriers
costs about 1.3 microseconds whatever it does, so the floor was the count of
workgroups, not the primitives. (Each also tested every primitive's box,
about 425 x 4,096 tests a batch for a window of text. Taking that away
alone, with a pass in which each primitive marks its coarse tiles, bought
only 10%.)

**What it is now.**

- `COARSE` is 8: a workgroup bins 8 x 8 tiles (64 x 64 pixels), one lane a
  tile. A quarter as many workgroups.
- `mark`, a first dispatch in the same compute pass: one lane a primitive
  sets its bit in the mask of each coarse tile its box touches
  (`coarse_masks`, one buffer a `Batch`, `MASK_WORDS` words a coarse tile).
- `bin` takes its coarse tile's mask with `atomicExchange`, so the buffer is
  all zeroes between batches and no pass clears it. Each lane finds its
  tile's primitives twice, to count and then to write, and keeps no mask:
  workgroup memory went from about 8.7 KB to under 1 KB.
- What the raster pass reads is unchanged: per busy tile one run of
  primitive indices in primitive order. Only the order of the busy entries
  moved, which was never fixed (they are handed out by `atomicAdd`).

`bin_accept` is asked of 8 x 8 tile rectangles at the coarse step where it
was asked of 4 x 4. It only has to be conservative for both.

**Measured** (pass timing; the recordings are in
[pass-the-state-slots-index-not-the-slot.md](pass-the-state-slots-index-not-the-slot.md)):

| Load | Bin before | Bin after |
|---|---|---|
| Newport, recorded xterm scroll | 1.00 s | 0.39 s |
| VPro V12 PROM, 9 batches | 19 ms | 6 ms |
| Solid IMPACT PROM, 16 batches | 20 ms | 5 ms |

The scroll's replay went from 1.85 s to 1.52 s (the JIT: 1.33 s).

**Checked on Metal:** `iris-display` 18, `iris-odyssey` 32 and its 90 golden
scenes on the GPU unit, `iris-mgras` 25, `iris-ng1` 84 with the
hardware-gated tests, the machine-level Newport tests, the scroll's five
checkpoints, and both PROM replays (same memory hash and final state).
**Not checked:** Vulkan and D3D12. `atomicExchange` on a storage buffer and
two dispatches in one compute pass are new to this code there.

**Tried and dropped:** `zero_initialize_workgroup_memory: false` for the bin
pipeline was worth 12% of the old pass; the new one has almost no workgroup
memory, so it stays at wgpu's default.
