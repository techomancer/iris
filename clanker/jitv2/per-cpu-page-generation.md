# per-CPU page generation counters remove the per-store shared RMW

**Status:** implemented, awaiting guest measurement. 2026-11-30.

## Symptom

A jitv2 build with no code compiling was ~10% slower than a `tcache` build
without jitv2. The tax was `PpMemory::bump_gen` / `Memory::bump_gen` /
`tc_bump_gen` / `mips_cache_shadow::bump_gen` / the JIT inline store bump:
`gen[phys >> 12].fetch_add(1, Release)` on a **shared** `AtomicU64` for every
guest store, on all four vCPUs plus the compile workers touching the same
cache lines.

## Rule / design

- Each 4KB page gets **`GEN_SLOTS = 16` counters**: slot 0 is the **external**
  counter (bus writes with no guest CPU: DMA, devices, monitor), slots 1..=8
  are **per guest CPU** (`MAX_CPUS = 8`).
- **A store from a CPU thread bumps only its own slot**, with a plain
  `load(Relaxed) + store(Release)` — one writer, so **no atomic RMW** and no
  shared-line ping-pong. Device/DMA writes keep `fetch_add(Release)` on slot 0.
- `PhysicalCodePage::current_gen()` reads **all** `gen_slots` counters with
  `Acquire` and returns their **max**. Any CPU's write, or a device's, is
  therefore observed before a snapshot publishes — SMP-correct. The Acquire
  pairs with the store's Release so the compile sees the preceding bytes.
- `CodePage::gen_slots` says how many counters follow `gen`: 16 from
  `CodeBank::page` (RAM), 1 from `CodeKey::flat_page` / a device with no bank
  (ROM/MMIO). `PhysicalCodePage::gen_slots` bounds the read so a single
  device counter is never read out of bounds. `NEVER_COMPILABLE_GEN` is an
  array of 16 counters.
- `bump_gen_all()` (snapshot restore / power-on) bumps **every** slot of every
  page, so all CPUs see the invalidation.
- ppMem layout: `GEN_RATIO = 4096 / 16 / 8 = 32` bytes of gen window per 32
  bytes of guest RAM, so `GEN_WINDOW_SIZE = 128 MB`. The counter *index* for
  physical `p` is `(p >> 12) * GEN_SLOTS` (pointer `.add()` multiplies by 8).
  All window mapping/scrub/mark sites are scaled accordingly.
- The JIT inline store now loads `MipsCore::cpu_id`, computes
  `(phys >> 12) << GEN_SHIFT | (cpu + 1)`, and does a plain store; `atomic_gen`
  is no longer used for the generation bump (`emit_sync` still uses it).

## Why it is safe on SMP

The per-CPU slots are single-writer (one guest CPU thread per `cpu_id`), so
there is no data race; the cross-thread visibility the JIT needs is supplied
by Release-store / Acquire-load. `current_gen()`'s max means a write by CPU 3
is seen by a compile triggered on CPU 0. Device writes on external slot 0 are
also included. No per-page generation counter is reset by a CPU store.

## Caveats / gotchas

- `current_gen()` now issues up to **16 relaxed/Acquire loads** on any dispatch
  that asks `is_runnable()` (each compiled-page arrival). This is a new cost
  that must be measured against the removed atomic RMW on stores. Store-heavy
  guests should win; dispatch-heavy ones may lose. If needed, reduce slots to
  `MAX_CPUS + 1 = 9` (keeping a power-of-two window by padding to 16 but
  reading only 9).
- `GEN_RATIO` changed from 512 to 32: **do not** revert it without reverting
  all window mapping/scrub/mark scalings and the ppMem tests
  (`gen_window_sizing`).
- `gen_ptr()` returns slot 0 (external). A device's `code_page()` with one
  never-bumped counter sets `gen_slots = 1`; `current_gen()` then reads only
  that counter.
- `PpMemory::bump_gen_cpu` is currently unused: CPU stores reach the slots
  through the gen window pointer (`tc_gen`) already published into the cache
  and into `MipsCore::jit_tc_gen`. Do not add a duplicate bump.

## Verification

- `cargo check -p iris --features jitv2` clean; also with
  `rex-jit,gr4-jit,gr2-jit,wgpu,gputrace`.
- `cargo test -p iris --lib --features jitv2 ppmem::` — 51 passed.
- `cargo test -p iris --lib --features jitv2 jitv2::` — 523 passed.
- Not measured on a guest yet (the user's Tezro / impact profile).
