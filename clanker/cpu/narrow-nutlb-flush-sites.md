# narrow the untagged-TLB barrier to the events that can change a translation

**Status:** implemented 2026-11-30, awaiting guest measurement. Follows the CP0-Status filtering rule (same `TRANSLATION_STATUS_MASK`).

## Symptom

`nanotlb_invalidate()` clears `nanotlb[0..3]`, the `nutlb_valid` bitmask, and the jitv2 `pcp`, on every barrier. Several hotspots fired it when nothing a cached translation depends on could have moved.

## Narrowed sites

1. **`MTC0/DMTC0 EntryHi` (reg 10).** `handle_cp0_side_effects` now takes the previous `cp0_entryhi` from `exec_mtc0`/`exec_dmtc0` and flushes only when `(old ^ new) & 0xFF != 0`. VPN2/region bits are not in a nutlb tag, so a refill write that keeps the ASID is not a barrier. IRIX writes EntryHi on every refill, so this is hot.
2. **`TLBR`.** `exec_tlbr` captures the old EntryHi before overwriting it and flushes only if the ASID bits changed. The TLB itself was not written by TLBR.
3. **All three exception paths** (`handle_exception`, `handle_exception_at`, `handle_exception_syscall`). Capture `cp0_status` before `deliver_exception[_at]`, then call `resync_privilege_state_filtered((old ^ new) & TRANSLATION_STATUS_MASK != 0)`. A **nested** exception arriving with EXL already set changes neither EXL/ERL nor privilege/mode — EPC/Cause/vector do not feed translation — so the per-CPU nutlb working set survives. A first exception (EXL 0→1) or a cache error (ERL set) still flushes.

**Unchanged:** `exec_eret` (clears EXL/ERL → privilege/mode change), `TLBWI`/`TLBWR` (the cached TLB entry changed), `CP0 Config` K0 write, `jitv2_layout_changed`/geometry change, snapshot/restore, soft reset.

## Why correct

The untagged nutlb is valid only while the VA→PA meaning of its tags holds. That meaning changes on privilege/mode (`TRANSLATION_STATUS_MASK`), ASID, a TLB write, or a memory remap. None of the narrowed sites changes any of those, so stale entries cannot be reached. `translate_fn`/FPR mode are still **always** re-derived in the exception paths (`resync_privilege_state_filtered`). jitv2 `pcp` stays valid for the same reason: PC moves to a vector in another page, which makes the fetch nanotlb miss and re-derive `pcp`.

SMP-safe: everything touched is per-CPU; no shared state or ordering changes.

## Verification

`cargo check -p iris --features jitv2` clean. `mips_exec_test` 218 passed, `jitv2` 523 passed, and new `test_mtc0_entryhi_with_same_asid_keeps_the_nutlb` (with `tlbstats`) passed. Not guest-measured.
