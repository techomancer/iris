# SIMD/vectorization audit: fills vectorize, gathers and filters already do

**Status: current (2026-12-25). Host: i3-4130 (2 physical cores, 4 logical).**

**Keywords:** perf,simd,avx,odyssey,clear,fill,compose,bench

## Win: Odyssey row fills are slice stores now

`Rows::fill` stored per pixel (`store_quiet` read-modify-write plus a
tile-address computation per pixel). It now segments by tile row (16
pixels) and stores runs: contiguous u32 fills, strided u64 merges for
16-byte pixels, and the 3-byte depth merge, all through
`VramPtr::fill_words_step`/`fill_halves` with dirty marking preserved
and a per-pixel fallback when a run wraps memory or the field shape
is unusual. `raster_bench` Clear: 109 -> 215 Mpix/s. The first cut
only matched fields at word offset 0 and measured *slower* (segment
overhead, then fallback) — the bench scene's colour field sits at
byte 12 and depth at stride 16, which is why the arms key on the
field's position within its word.

Gotcha: a word's lower address is its **high** half, so a run of 4-byte
pixels is not a `[u32]` slice of host memory: on a little-endian host that
swaps each pair, and a run with an odd end stores the neighbouring pixel.
`fill_halves` stores whole words and merges the odd pixel at each end.
`view.rs` `a_fill_is_its_pixels_stores` checks every field position, start
and length against single stores. The 12-bit lanes (6 bytes) and 2-byte
fields still store a pixel at a time.

## Measured not-worth-it (stub experiments, reverted)

- Odyssey texture filter blend: skipping it entirely gains ~5%
  (noise-level) — the bilinear muls already autovectorize.
- Odyssey display compose identity-gamma shortcut (GBE's Plain
  trick): never fires — Odyssey's gamma() widening + range mapping
  makes byte-identity nearly impossible to satisfy, bench included
  (plain8=false). Removed before landing; GBE keeps its Plain path
  because its gamma bypass makes identity common there.
- PpMemory block copies: 16-32 GB/s already (previous PR).
- Gather-style loops (compose Tables, texture taps): fearless_simd
  0.4 has no gather, and AVX2 gathers are not faster than overlapped
  scalar L1 loads on this class of core; the tap loads in crm-jit and
  Odyssey's sampler are already single loads per texel.

## Already vectorized by design

Odyssey's walk/depth/shade/taps run on fearless_simd lanes (the
places LLVM scalarized); MGRAS/CRIME JITs are scalar Cranelift by
design (per-fragment branches) and already 3-10x their interpreters;
interpreter colour/filter loops are short fixed-count `[u32; 4]`
operations LLVM autovectorizes. The remaining texture costs are
divisions (perspective) and dependent loads, which SIMD does not
remove bit-exactly.

## Rule

Vectorize stores and arithmetic the compiler already proves
independent; do not chase gathers or division-shaped work with
wider types — measure with a stub first, because on this codebase
the autovectorizer has usually beaten us to it.
