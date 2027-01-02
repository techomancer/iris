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

## VPro: the X server's copies and colour-index fills (2027-01-01)

Status: current. Apple M2 Pro, V12 on the CPU unit, IRIX 6.5.30's desktop.

While an `xterm` scrolled, `odyssey-work` was on a core 98 % of the time and
both guest processors were being refused stores (`Odyssey::write`,
`RefusalStats::note` on their threads): 40 % in `Rows::fill`, 28 % in
`copy_block` and `Rows::store_raw`.

- **The fill.** `Rows::fill` stores slice runs for a 3- or 4-byte field at
  the start of a word's half and went a pixel at a time for everything else.
  The X server's colour-index windows are a 2-byte field at byte 6 of a
  16-byte pixel. Now any field that lies in one 64-bit word of a pixel of
  whole words takes `fill_words_step` with a mask made from where the field
  is; the older arms are cases of it. `a_fill_is_its_pixels_stores` already
  compared every position with the per-pixel stores.
- **The copy.** What the X server sends for a scroll (traced: 295 copies in a
  second, 256 x 256 to 1235 x 256): memory to memory, raw, no drawable on
  either side, no mask, no mirror in x, 2-byte fields at byte 6 and 4-byte at
  byte 4. `copy_block` read each pixel through `load_raw` (bounds, address)
  into a vector and stored it through `store_raw` (the same, and the written
  mark), after zeroing a second vector it did not use. That case now reads and
  writes rows (`Rows::load_raw_row`, `store_raw_row`: bounds once a row, the
  address once a tile's sixteen pixels, one mark). Every other copy (a
  drawable side, the id and index masks, mirrors, filters, LUTs, fragments)
  is as before. `a_row_is_its_pixels_loads_and_stores` compares the two.

In the guest: `xterm` scrolling 24,000 lines 0.77-0.92 s to 0.63-0.70 s;
`odyssey-work` 98 % to 78 % in a long scroll. What is left is `Rows::fill`
(28 %): a row of a fill is sixteen pixels in each tile it crosses, 4 KB apart,
one word of every pixel. Filling a box tile by tile instead of row by row would
keep it in one page at a time; not tried.

The same pattern by reading, not measured (no IRIX installed for them here):

- **IMPACT.** The board has no copy: a scroll is `get_line` and `put_line`
  through the host. `get_line` (`rss.rs`) calls `pixel_bytes` a pixel (register
  reads, format matches, `locate`) in every build; `put_line` without
  `gr4-jit` tests visibility twice a pixel.
- **Newport.** `pixel_scr2scr` (`rex3_generic.rs`): address, up to five screen
  masks, the CID test and a read-modify-write a pixel. The const kernels fold
  the mode away and keep the loop.
- **GR2.** `copy_rect` (`re3.rs`): bounds, `clip()` and a masked merge a pixel,
  with no fast path for a full mask.
- **KONA's** X path is rows already (`x/pixel.rs` `copy_rows`).

None of these has a copy bench. One like `tiled_copy_speed` for each comes
before any change.
