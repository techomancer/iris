# Memory measurements: block copies, cache-model defaults, dispatch

**Status: current (2026-12-25). Host: i3-4130 (2 physical cores, 4 logical).**

**Keywords:** perf,ppmem,memory,cache,shadow,tlb,bench,devmap

## PpMemory block traffic is memcpy-class

`bench_block` (ignored test in `iris-mem/src/ppmem/ppmem.rs`): over a
64 MiB bank, one 1 MiB call at a time reads 16.4 GB/s and writes
16.4 GB/s; a page (4 KiB) at a time reads 31.7 GB/s, writes 24.6 GB/s.
LLVM vectorises the half-swap rotate loop; there is nothing to gain
from a hand-written SIMD copy, and the bench stays as the regression
guard for DMA bulk, cache fills and snapshot copies that ride these.

## Shadow vs full cache in the interpreter: keep `auto = full`

Re-measured with `iris-bench run --quick` (lightning interpreter
build, no jitv2), two pairs, `--cache full` vs `--cache shadow`:

- Pair 1: aggregate 79.6 vs 73.4 MIPS (full ahead); per-kernel median
  ratio (shadow/full) 1.032, geomean 0.970, shadow wins 14/46.
- Pair 2: aggregate 79.6 vs 74.2 MIPS; median 1.023, geomean 0.952,
  wins 18/46.

Shadow wins the streaming kernels hugely (mem/copy ×0.41,
stream_copy ×0.53, stream_scale ×0.30, stream_triad ×0.38) and loses
most compute kernels by ~×1.25-1.3 (crc32, adler32, motion_est,
sharpen, dct). Aggregate and median both favour full, so `auto`
stays full for interpreter builds. (The October note measured the
opposite aggregate on a different build mix; the paired numbers
above are the current ones.) Users who stream can still select
`[machine] cache = "shadow"` per machine.

## Already minimal, verified by reading

- Guest TLB: vmap is direct-indexed by VA[31:13] (no hash, no
  division); nutlb/nanotlb in front of it answer its misses.
- Physical dispatch: one indexed load from the devmap plus the
  device call; a direct-window shortcut would trade that for the
  bitmap's two dependent loads plus the same call — no win.
- PpMemory scalar accessors: one relaxed mask load, one shift, one
  load/store, all `#[inline(always)]`.
- Full-cache hit paths are specialised per model (R4K direct index,
  R5K way encoding) and fills copy via `copy_from_slice`.

## Rule

Measure the memory model choice on the build that ships it before
moving a default: the October shadow result did not survive the
lightning interpreter build, and aggregate MIPS here hides a
median/kernel split that geomean alone would misread.
