# nutlb: two ways per set, branchless both-way probe

**Status:** implemented 2026-11-30, awaiting guest measurement.

## Symptom / motivation

`docs/nutlb-design.md` §8/§9 measured 95–100% of nutlb misses as same-set
conflicts and §10 listed 2-way associativity as "still the obvious next move".
The one-way structure's cheap probe had already beaten a 4-way/AVX2 nanotlb
once, so the added tag compare had to be kept minimal.

## Design

- `MipsCore::nutlb` and `nutlb_valid` gain a **way** dimension:
  `[Read|Write][way][set]`, `NUM_NUTLB_WAYS = 2`. `nutlb_lru[arr][word]` holds
  one next-victim bit per set. Total arrays 16 KiB (was 8 KiB).
- `nutlb_translate` loads **both** ways' `virttag`, ANDs each with its valid
  bit, ORs the two results (bitwise, branchless). On a hit it selects the
  matching way's `phys`; on a miss it fills the set's victim way and flips
  that bit. **No LRU store on a hit**, so the hot path is one extra tag load
  and one extra valid-bit probe, plus a select.
- `nutlb_fill` takes the way chosen by the caller; `nutlb_clear` clears both
  ways' valid bits and the LRU words; `nutlb_is_valid`/`nutlb_set_valid` take
  a `way`.
- **JIT mirror** (`jitv2/codegen.rs::emit_inline_mem_guard`) computes way 1
  as `way0 + NUM_NUTLB_ENTRIES * 16`, reads both valid words
  (`nutlb_valid[arr][way][idx >> 6]`), ORs the two hits and `select`s `e_phys`.
  It does **not** update the victim bit (fills are Rust-only), so the emitted
  probe stays two loads + two bit tests + one select.
- `tlbstats` conflict counting now checks either way for a valid foreign tag.

## Why correct on SMP

nutlb is per CPU; both ways are probed before any result is used, and the
valid bit still gates every tag. Flushing at all the existing barriers still
clears both ways. The JIT probe selects the same physical address the Rust
path would. The only new shared state is `nutlb_lru`, per-CPU and written
only on a fill, never on the hot hit path.

## Verification

`cargo check -p iris --features jitv2` clean; also `jitv2_lockstep`.
`cargo test -p iris --lib --features jitv2`: `jitv2::` 523 passed,
`mips_exec_test::` 218 passed, `nutlb` 2 passed,
`--features jitv2,jitv2_lockstep lockstep` 15 passed.

## Caveats

- 16 KiB host D-cache footprint (was 8 KiB). §0's warning stands: on this hot
  path a cheaper probe has beaten a smarter structure twice before; this
  needs live-IRIX + `iris-bench` measurement before believing it.
- `IRIS_*` no new config; no feature flag; `docs/nutlb-design.md` updated.
- If it regresses, revert the whole commit (the struct layout, the Rust
  probe and the JIT mirror must stay in lockstep).
