# Live ioquake3 (Octane IP30 / VPro V12) profile — 2026-12-26

Measured on a dual-R10000 Octane (`ignore/ip30-ody/iris.toml`, `[graphics]
threads = 4`, `[jitv2] threads = 4`, `--features lightning,jitv2,gpujit,gputrace,vprodiag`)
on an AMD Threadripper 2990WX (4 NUMA nodes; nodes 1 and 3 have 0 MB local RAM)
running stormy's `ioquake3-bin` (`r_bakeLight 1`, `timedemo 1 +demo four`).

## Hotspots found and fixed

1. **`MipsExecutor::step_jit` 10 KiB stack frame (`iris-cpu/src/mips_exec.rs`)**:
   Inlining `jitv2_compile_inline` (and `handle_exception` /
   `step_int_pretranslated`) gave `step_jit` a 10,120-byte stack frame with
   three stack probes (`sub $0x1000, %rsp` x2 + `sub $0x788`), costing 18.5% of
   `step_jit`. Marking them `#[inline(never)]` (and `#[cold]` on the cold paths)
   shrunk the frame to 40 bytes (`sub $0x28, %rsp`) with zero stack probes.
2. **`CommandFifo` lock & cache-line contention (`iris-base/src/gfifo.rs`,
   `iris-odyssey/src/fifo.rs`, `iris-odyssey/src/mmio.rs`)**:
   `BoardLocks::bus_write` already holds `submit.lock()`, yet `CommandFifo::push`
   took `GFifo`'s inner spinlock and ran four `LOCK` instructions on a single
   shared `Levels` cache line. Adding `has_space_exclusive` /
   `try_push_exclusive` on `GFifo`, splitting `ProducerCounts` and
   `ConsumerCounts` into `CachePadded` structs (dropping the redundant `stores`
   atomic), and raising `RUN_MAX` from 32 to 128 cut `CommandFifo::retire` from
   14.5% to 5.0% of `odyssey-work` and `Odyssey::write + push` from 13.6% to
   10.0% of `MIPS-CPU`.
3. **Per-draw `TexSlot` alloc/copy/hash (`iris-odyssey/src/pipe/slot.rs`,
   `iris-odyssey/src/wgpu/mod.rs`)**:
   Every textured draw allocated and copied a 4.8 KiB `TexSlot` and ran a 4.8
   KiB hash + `bcmp` per triangle. Caching `Box<TexSlot>` + monotonic `tex_gen`
   in `DrawState` (rebuilt only when `dirty`) and adding a `last_tex:
   Option<(u64, u32)>` fast path in `GpuRaster::tex_index` removed `TexSlot`
   from the profile.

## Results

15-second `demo four` (`r_smp 1`, `--raster wgpu`, default `IRIS_JIT_PAGES=4096`):

| Mode | Before (draw / wait ms) | After (draw / wait ms) | Delta |
|---|---|---|---|
| 800x600 `r_noSwap 0` | 56.2 / 49.4 ms | 44.1 / 35.1 ms | -21.5% draw ms |
| 800x600 `r_noSwap 1` | 51.8 / 42.3 ms | 40.0 / 30.5 ms | -22.8% draw ms |
| 1280x1024 `r_noSwap 0` | 60.3 / 53.0 ms | 45.6 / 37.8 ms | -24.4% draw ms |
| 1280x1024 `r_noSwap 1` | 54.8 / 45.8 ms | 38.8 / 30.0 ms | -29.2% draw ms |

Full `demo four` (1260 frames, 800x600) on the optimized build:

| Configuration | FPS | Wall time | Notes |
|---|---|---|---|
| `--raster wgpu`, `r_smp 1`, default `IRIS_JIT_PAGES=4096` | 16.6 fps | 75.8 s | 4096/4096 pages, 744 slots recycled |
| `--raster wgpu`, `r_smp 0`, default `IRIS_JIT_PAGES=4096` | 16.8 fps | 74.9 s | main thread waits 46 ms for render thread |
| `--raster wgpu`, classic `ioquake3.mipspro` | 14.6 fps | 86.3 s | multi-pass lightmaps |
| `--raster wgpu`, `r_smp 1`, `IRIS_JIT_PAGES=16384` | 18.4 fps | 68.3 s | 4712/16384 pages, 0 recycled (+10.8%) |
| `--raster wgpu`, `r_smp 1`, `IRIS_JIT_PAGES=16384`, node 0 pin | 18.6 fps | 67.6 s | `taskset -a -cp 0-7,32-39` |
| `--raster cpu` (4 pool threads), `r_smp 1`, `IRIS_JIT_PAGES=16384` | 7.3 fps | 173.4 s | raster-bound (56.8% CPU in 5 raster threads); 1280x1024 drops to ~3.7 fps (269 ms/frame) |

## Remaining bottlenecks

- With `--raster wgpu`, `odyssey-work` uses only 12.9% of total host CPU; the
  workload is strictly guest-CPU-bound (`MIPS-CPU` + `MIPS-CPU1` = 68.6%,
  `jitv2-compile-0..3` = 15.0%).
- Default `JITV2_INITIAL_PAGE_CAPACITY = 4096` is smaller than IRIX + X +
  `ioquake3`'s working set (~4,712 pages), causing continuous page-slot
  recycling and recompilation churn (`IRIS_JIT_PAGES=16384` removes slot
  recycling; guest page writes still trigger ~25k recompiles across a run).
- Inside `MIPS-CPU`, the remaining non-JIT overhead is `step_jit` page dispatch
  (12.4%), `Odyssey::write` (`submit` mutex + `push_exclusive`, 10.0%), and
  TLB lookup/write (~6-8%).
