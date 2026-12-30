# LL/SC fallbacks reload only `rt`, and a uniprocessor SC translates once

Status: current (2026-12-30), branch `perf/cpu-perf-clanker-opts`.

Guest RMWs (LL/SC pairs: kernel locks, the IP28 idle CAS) paid two taxes
that had nothing to do with the store itself.

## The reload

An interpreter-fallback head that continues in-region reloaded *every*
cached GPR (`emit_reload_gpr_cache`, up to 6 loads on x86-64), because the
interpreter might have written any of them. The admitted families write
far less:

- `ll`/`lld`/`sc`/`scd` and `mfc0`/`dmfc0` write only `rt`;
- the other admitted COP0 words and `cache` write no GPR at all.

The cache is write-through, so a variable that was not written still
matches memory. The head now reloads only `rt` for the first group and
nothing for the second (`emit_reload_gpr_one`, `cop0::writes_rt`); the
generic fallback (`j2 fallback on`) still reloads everything, and any
exception status out of the head still returns without reloading, as
before. Entry stubs are unchanged.

## The second translation

`exec_sc`/`exec_scd` translated the operand once to compare physical
addresses for the SMP compare-exchange, then translated it again inside
the store. The compare only exists on SMP, so an aligned uniprocessor SC
now goes straight to the store, whose own translation raises the
identical exceptions (`finish_status` clears the LLBit on any of them,
exactly as the removed check did). An *unaligned* operand keeps the
translate-first order: its TLB fault wins over the store's address error,
as it does today.

## Measured

`iris-bench ab --rounds 21 --time-pct 50` on an i3-4130 (both binaries
pinned to two logical CPUs; the suite medians scatter ±20% on this
desktop, hence the rounds):

| kernel | base | candidate | paired |
|---|---|---|---|
| sys/llsc | 115.8 MIPS | 125.8 MIPS | **−7.6% [−10.2%, −5.8%] → faster** |

The rest of the suite was inconclusive (no kernel judged slower). The
reload half alone measured inconclusive at 11 rounds; the combined
change is what the interval above covers.

## Tried and dropped in the same pass

- Hit invalidate/writeback CACHE ops as fallback heads (extending
  `jitv2::cacheop`): judged **slower** on `sys/cache_flush` (+15.0%
  [+9.3%, +19.5%]). The index-op win came from the noop shortcut, and hit
  ops cannot take it — they translate, and skipping the translation would
  swallow TLB/address faults. Without the shortcut a callout plus exit
  loses to ending the region before the op.
- Demoting jitv2 compile workers to `SCHED_IDLE` on hosts with at most
  four usable CPUs: no measurable change on the cold-pass kernels
  (dhrystone/transcend/whetstone within noise at `time_pct=25`). The
  cold-pass deficit vs the interpreter is first-pass effects (interpret
  until compiled, gate tax while waiting), not core contention — the
  workers and the guest mostly land on different physical cores.
