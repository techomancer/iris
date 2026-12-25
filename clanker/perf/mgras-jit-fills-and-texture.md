# MGRAS JIT fills lose to the interpreter span; JIT/interpreter texture trims

**Status: current (2026-12-24). Measured on a 2-core/4-thread i3 host.**

**Keywords:** perf,mgras,rss-jit,gr4-jit,te1,texture,fill,bench

## Findings (`bench_interpreter_vs_jit`, ignored test)

- Fills: JIT 3.01 ns/px vs interpreter (row-run `fill_span`) 0.83 ns/px
  on the 1024x768 clear — the JIT fill is a per-pixel loop with
  `locate` address math per pixel, the interpreter stores memset runs.
  Fix: `fill_span` runs before the JIT in `Rss::fill`, and now covers
  deep36 too (36-bit value/mask via `put_span_wide_merged`, fast and
  non-fast colour selection as `put_in36`).
- JIT triangle/gl_line emitters multiplied plane steps per pixel
  (`p[1] * di`). They now seed accumulators per row from the value at
  the first pixel and add the step per pixel (wrapping, bit-identical;
  advanced before any branch-out, and in gl_line's `next` block which
  every path meets). GL shaded-z triangle JIT 11.61 -> 10.49 ns/px,
  textured trilinear ~neutral (texture sampling dominates there).
- Interpreter texture: `Sampler::texel` loaded each component nibble
  by nibble (a TRAM word index, shift and modulo per nibble). It now
  loads the whole cell once (`Te1::cell`, cells are tn-aligned and
  never wrap TRAM) and extracts components from it, exactly as the
  JIT's texel fetch does. `TEXMODE1`/TXENV now ride in `Sampler`
  instead of three register reads per fragment. Interpreter textured
  trilinear 448 -> 361 ns/px, bilinear 278 -> 226 ns/px.
- Per-primitive JIT dispatch overhead is ~46 ns vs interpreter ~41 ns
  (`bench_overhead`) — key derivation was already memoised; not a
  lever at glyph sizes and up.

## Not done, deliberately

- SIMD in the JIT emitters: Cranelift code here is scalar per pixel by
  design (branches per fragment for tests/stipple); a 4-wide lane
  rewrite of `textured`/`sample` would risk the bit-exactness the
  sweep tests prove, for the path that is already 3-6x the
  interpreter. The interpreter's remaining texture cost is the
  i64/i128 reciprocal-and-derivative arithmetic, which does not
  vectorise cleanly either.
- Odyssey: the quad pipeline already runs its walk/depth/shade/taps
  on fearless_simd lanes; display compose is gather-bound at
  ~300 Mpix/s. No change this round.
