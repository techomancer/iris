# translation-status-flush-filter

**rule.** A CP0 Status (`write_cp0` reg 12) write must not pay the full
untagged-TLB barrier (`nanotlb_invalidate`: clear `nanotlb[0..3]` + `nutlb_clear`
(8 stores) + `clear_pcp`) when nothing that a cached translation depends on
changed.

## Symptom

On SMP IRIX (Fuel/Tezro, 4 vCPUs) `MTC0 Status` is hot. Kernels routinely do
read-modify-write on `Status` to toggle `STATUS_IE`, `IM*`, `STATUS_FR`,
`STATUS_CU1`, `STATUS_BEV`, `STATUS_DE`, `STATUS_CE`, etc. Every such write
used to:

1. fire `status_changed_cb` even when `old == new`, and
2. unconditionally call `MipsExecutor::resync_privilege_state`, which always
   calls `nanotlb_invalidate`.

So a pure interrupt-mask or FR toggle discarded up to 256 live nutlb
translations per CPU and re-translated on the next touches. nutlb-design §12
chose flush-over-tagging, but the flush only needs to fire on the events that
can invalidate a cached translation, not on every Status write.

## Cause

`mips_core::write_cp0` reg-12 fires `cb(ctx, old, self.cp0_status)`
unconditionally; `mips_executor_status_cb` ignored `old`/`new` and called
`resync_privilege_state`; `resync_privilege_state` always `nanotlb_invalidate`.

## Fix / rule

- `mips_core::write_cp0` reg-12: only invoke `status_changed_cb` when
  `old != self.cp0_status`.
- `mips_core::TRANSLATION_STATUS_MASK = STATUS_EXL | STATUS_ERL |
  STATUS_KSU_MASK | STATUS_UX | STATUS_SX | STATUS_KX` — the only Status bits
  that feed `get_privilege_mode`, `is_64bit_mode`, or `nutlb_fill`.
- `mips_executor_status_cb`: still re-derive `translate_fn` + FPR mode
  (`update_translate_fn`/`update_fpr_mode`) **always**, but call the new
  `MipsExecutor::resync_privilege_state_filtered(tlb_flush)` with
  `tlb_flush = (old ^ new) & TRANSLATION_STATUS_MASK != 0`. Only then run
  `nanotlb_invalidate`.
- `MipsExecutor::resync_privilege_state` (all other callers: ERET, exception
  delivery, reset, `set_cp0_status`, gdb/snapshot) is **unchanged**:
  `resync_privilege_state_filtered(true)`.
- `sync_cache_error_control` (cache-ecc) still runs always; `STATUS_CE` /
  `STATUS_DE` / `STATUS_ERL` are not translation bits (`ERL` *is*, and its
  change also sets `tlb_flush`).

## Why it is correct

nutlb/nanotlb are untagged and per-CPU; correctness relies on flushing at
every event that can change a translation's meaning. Such an event on this
path is exactly a change to a `TRANSLATION_STATUS_MASK` bit, or an ASID
change (CP0 EntryHi, flushed separately in `handle_cp0_side_effects`), or a
TLB write (`TLBWI`/`TLBWR`, flushed separately). If none of `old^new`
touches `TRANSLATION_STATUS_MASK`, every cached VA->PA still holds, privilege
is unchanged, mode is unchanged, `translate_fn` re-derivation is a no-op, and
`pcp` (jitv2 current page) still points at the still-correct page. A no-op
`old==new` write is the degenerate case of the same. `STATUS_RE` is
unimplemented. No shared state touched; **SMP-safe** (nanotlb + nutlb are
per-core; jitv2 `pcp` is per-executor). No `Ordering` change. No change to
`emit_inline_mem_guard`'s JIT mirror of `nutlb_translate` (nutlb layout and
hit test unchanged).

## Caveats

- Relies on `TRANSLATION_STATUS_MASK` being exhaustive for translation. The
  only Status bits read on the translate path today are EXL/ERL/KSU/KX/SX/UX.
  If a future change makes translation read another Status bit, add it to the
  mask. `STATUS_FR`, `STATUS_IE`, `STATUS_IM*`, `STATUS_BEV`, `STATUS_CU*`,
  `STATUS_DE`, `STATUS_CE`, `STATUS_RE`, `STATUS_SR/TS/CH/RP` do not affect
  translation.
- `docs/nutlb-design.md` §1a documents separate ASID handling (MTC0 EntryHi
  reg 10 flush, `exec_tlbr` flush). Unchanged.
- The pre-existing `resync_privilege_state` doc says "unconditional by
  design". That remains true for every caller except `mips_executor_status_cb`,
  which can prove `tlb_flush=false`; re-derivation stays unconditional.
- Tested: `test_mtc0_status_flushes_nutlb_only_on_translation_bits` pins the
  filter (an IE/IM/FR write and a same-value write keep the nutlb, a KX write
  flushes it; it fails on the code before this change), and
  `test_nutlb_kernel_entry_unreachable_from_user` still holds: dropping to
  user mode via `MTC0 Status` changes `STATUS_KSU_MASK` -> `tlb_flush=true`.

## Measured (2026-11-29)

4-CPU Tezro (R16000, IRIX 6.5 to telnet, then four parallel fork/exec +
`find | xargs cat` loops, ~190 s per run), `lightning,jitv2,jitv2_opcodefusion,gpujit`,
per-CPU counters in a throwaway probe build, same probe on both sides:

| | before | after |
|---|---|---|
| Status writes / CPU / s | ~111k | ~117k |
| of them, no translation bit moved | 94.7% (same value: ~1%) | 94.8% |
| flushes / CPU / s | 129k | 24k (-81%) |
| nutlb refills, 4 CPUs, / s | 4.95M | ~2.45M (-50%) |

Before this change almost every flush on a running IRIX came from an
interrupt-mask write, not from exceptions or ERET. Wall time of the guest
workload moved ~5% in this change's favour but within host noise (a busy
host; the same build ranged 9.6-11.3 s); boot-to-telnet (~80 s) is
timer-bound and did not move. At an assumed 20-50 ns per refill the saving
is 1-3% of each CPU thread on kernel-heavy work.

## Investigation note (this session)

The guest memory/TLB path was read end to end (nanotlb + 256-entry 2-array
nutlb, `nanotlb_translate`/`nutlb_translate`, `read_data_impl`/
`write_data_impl`, shadow `MipsCacheShadow::read`/`write` + `ram`, `tc_read`/
`tc_write`, `MipsTlb::translate` + vmap, `decode_cache::fetch`, `step_int`/
`step_jit`, `emit_inline_mem_guard`/`emit_tagless_tail`/`emit_mem_write_fast`,
`resync_privilege_state`, `nanotlb_invalidate`). It is already heavily tuned:
branchless hit test, minimal tag, 16B entries, per-event flush vs tagged
re-derivation trade measured in `docs/nutlb-design.md`, tagless shadow cache
reading ppmem directly, inlined JIT probe, reused fetch translation
(`step_int_pretranslated`), `Ordering::Relaxed`. nutlb 2-way associativity
(docs §10, "still the obvious next move", 95-100% conflict misses) and
narrowing other `nanotlb_invalidate` sites are ranked candidates **not**
implemented here. The per-store shared generation tax (`tc_bump_gen`/
`bump_gen`, Release `fetch_add`) was explicitly out of scope. This change is
the smallest provable reduction in per-event flush work.
