# IMPACT/VPro raster opts: row-run fills, stepped planes, paired stores

**Status: current (2026-12-24). Measured on a 2-core/4-thread i3 host.**

**Keywords:** perf,mgras,rss,odyssey,vpro,fill,triangle,texture,small-host,bench

## IMPACT (iris-mgras)

Interpreter block fills were ~34 Mpix/s: every pixel went through
`put`/`put_in` with its per-pixel register reads, mask merges and
`locate` divisions. `Rss::fill_span` now takes the plain cases (no
logic op except copy, full or masked plane merges, Wide buffers, whole
block visible, no clip/cid test) and stores row runs at tile
granularity (`PixMem::put_span_wide[_masked]`, the masked form merging
in u32 exactly as put_in does), with put's second buffer handled.
Measured with the ignored `bench_block_fill` (x_server setup,
1280x1024 fills): CI12 (mask 0xFFF) 34 -> 878 Mpix/s, RGBA8 full-mask
34 -> 779 Mpix/s. The gr4 JIT still gets first pick when compiled in.

The interpreter triangle loop stepped its colour/texture/depth planes
with `fixed::at`/`at64`/`zat` multiplies per pixel; it now seeds each
row and adds the plane's dx step per pixel (wrapping adds — identical
values), and reads the fog registers once per primitive (`fog_params`)
instead of per fragment. All 225 iris-mgras tests pass unchanged.

## VPro (iris-odyssey)

Measured with `raster_bench` (single-thread lib_draw path, best of):

| Scene | Before | After |
|---|---|---|
| FlatFill | 18.55 | 19.90 Mpix/s |
| SmoothDepth | 14.72 | 15.15 |
| MidSmooth | 19.77 | 20.51 |
| TexBilinearDepth | 8.05 | 8.23 |

Stub bisection (temporary env-gated stubs, reverted): texture sampling
is ~45% of TexBilinearDepth, backend stores ~5ns/px, depth4 ~20%.
Changes, all bit-exact:

- `store_quad`: depth verdicts for the quad first (its own plane), then
  colour; a replaced RGBA8 pair side by side in one word stores once
  (8 bytes) instead of two read-modify-writes.
- Triangle walk: edge values step across a quad row instead of
  `edges_at` per quad; the per-pixel `owned()` test is skipped when one
  clip rectangle is kept and no id test is on (walk_bounds already
  clamped to that rectangle and the plane).
- Texture taps: the wrap match hoisted out of `pos()` (const-generic
  per axis) instead of matching per tap.
- `QuadRing::wait`: after spin+yield slices it parks 50us instead of
  yield-spinning forever while workers make room — on a 2-core host
  the spinning raster thread was taking cores from those workers.

Tried and reverted: pair-loading two texels per word in `gather`
(measured neutral — the loads are L1-hot and cheap).

## Rule

For the interpreter paths: hoist every per-fragment register read and
every per-pixel multiply that a per-primitive or per-row seed can
carry, and store runs where the plane layout allows — but never change
the arithmetic's rounding to get there.
