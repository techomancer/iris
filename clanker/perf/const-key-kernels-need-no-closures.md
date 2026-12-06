# Const-key kernels must not use closures on the pixel path

Applies to any kernel specialised by calling an `#[inline(always)]`
function with a `const` key (CRIME `jit/native.rs` + `shapes.rs`; the same
holds for REX3's `ConstMode` path).

**Symptom.** The first CRIME built-in kernels were slower than the
Cranelift ones. `perf` showed `native::tri_pixel::{closure#1}` at 31% of
all cycles and `blend::{closure#1}` (inside `array::from_fn`) at 4.5%, as
single shared symbols, while the `shapes::kN_tri` entry points were small.

**Cause.** `#[inline(always)]` covers the function it is on, not the
closures written inside it. LLVM left a large closure (the colour stage,
called from two places) out of line; out of line, the key it captured is
an ordinary value again, so every stage the key turns off was compiled in
and branched on per pixel. `array::from_fn(|i| ..)` and `[..].map(|v| ..)`
put their bodies in closures too.

**Rule.** On the pixel path write each stage as an `#[inline(always)]`
function taking the key (or its fields) as an argument; write per-channel
code out (`[f(c[0]), f(c[1]), f(c[2]), f(c[3])]`) instead of `from_fn` or
`map`. Tiny one-line closures did inline, but nothing guarantees it. Check
with `perf report --sort sym`: only the `kN_*` kernels (and nothing named
`native::...`) should carry kernel time.
