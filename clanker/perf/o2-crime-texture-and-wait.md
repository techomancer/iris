# O2 interpreter texture trims; raster wait parks; GBE scan-out already lean

**Status: current (2026-12-24). Measured on a 2-core/4-thread i3 host.**

**Keywords:** perf,o2,crime,gbe,crm-jit,texture,scanout,bench,small-host

## Interpreter texture (`kernel_speed`, ignored bench)

Textured interpreter was 216-326 ns/px. Three bit-exact trims in
`re/texture.rs`:

- Repeat wrapping used `rem_euclid` — an i64 division per tap per
  axis — for a divisor that is always a power of two. Now a mask
  (`c & (n - 1)`, identical for pow2 n).
- Texels were fetched byte by byte through `RamWindow`'s checked
  index. A texel is aligned to its size in its tile, so one
  `get_be` load covers it (4-byte and 2-byte alike).
- `tex_coord` did two i64 divisions per pixel. It now estimates the
  floor quotient from the double reciprocal and corrects in integers
  (the JIT's algorithm, with the exact division past 2^50), so
  interpreter and kernel still agree exactly. `TEX_WEIGHT_BITS` /
  `TEX_TRUNC` are captured into `Texture` per primitive (the JIT key
  already did) instead of atomic loads per fragment.

Result: bilinear+depth 216.6 -> 185.6, mipmapped 220.1 -> 187.4,
trilinear dithered 326.5 -> 276.1 ns/px. Kernels unchanged (70.7 /
103.6 / 152.0).

Tried and reverted: stepping all planes across a block row in
`TriFrag::block` (like the MGRAS JIT). The multiplies are cheap and
the row loop + seed overhead ate the gain (flat regressed
13.3 -> 21.9 ns/px before gating to used planes, and textured was
neutral). The MGRAS *JIT* emitter keeps its stepping — Cranelift
does not strength-reduce there the way LLVM does here.

## Threads

- `Pool::wait` (raster thread, bins.rs) yield-spun forever once its
  spin budget ran out, on the very cores its workers need to free
  tile room — the same shape fixed in Odyssey's ring wait. It now
  parks in 50us slices after spin+yield (rechecking and helping bins
  each slice, spin budget reset on a helped bin).
- Workers already back off to a 100us idle spin then a condvar; the
  crm-jit compile thread blocks on its channel. Config thread counts
  for the O2 already shed on small hosts (#997: 3 total -> 2 on
  4-logical-CPU hosts, 1 on 2).

## GBE scan-out

`scanout_speed` baseline is already the design working: whole frame
2.62 ms, unchanged frame 0.56 ms (the band hash is the change
detection — there is no write tracking to lean on), and the 0.21 ms
"one line" figure is the bench forcing `forget()` (table rebuilds),
not a per-frame cost in production. No change.

## Kernel texture, honestly

crm-jit textured kernels (71-152 ns/px) are divider-bound: `tex_st`
per pixel does a double reciprocal + correction, times two fresh
neighbour evaluations for LOD. The estimator must stay within ±2 of
the true quotient for the fixed corrections to land exact, which
rules out cheaper reciprocal approximations; and taps must re-resolve
their TLB entry because a bilinear quad can cross a tile entry.
Left as is.
