# A picture read back is one GPU wait, and for a program that reads every frame the CPU raster is faster

Status: measured 2026-12-31, M2 Pro, 2xR14000, an OpenGL program that draws and
reads back every frame at 1024x576, its own timings after a settling minute.

- `glReadPixels` of the picture arrives as about 13 DMA reads of a few rows.
  On the GPU unit each waited for the GPU (about 3 ms): 1,920 waits and 6.0 s
  in 10 s.
- `ReadStrips` (dma.rs) remembers the rows of the last run of strips and
  brings them all into the mirror at the first strip of the next picture. A
  draw in between marks its blocks again, so nothing stale is returned.
- `dma_read_pack` has a direct path for whole colour bytes from one buffer.

| raster | ms a picture | host CPU |
|---|---|---|
| wgpu, before | 79 | 182% |
| wgpu, after | 67 | 238% |
| cpu, 6 threads, after | 39.5 | 443% |

- What is left of the GPU's wait (about 40 ms) is mostly its drawing: with
  `IRIS_WGPU_BATCH_TIMING=1`, which waits after each batch, the read wait falls
  to 0.7 ms and the time moves to one of the drawing steps. Which pass costs it: open.
