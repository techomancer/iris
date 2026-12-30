# TLBP, TLBWR and TLBWI stay in a region; a write ends it at a mapped address

**Status: current (2026-12-30).**

IRIX's refill handler is 24 words with a `tlbp` and a `tlbwr`. Both used to end
the region, so one refill was three dispatches and two interpreted steps.

**Rule** (`jitv2::cop0`). They are interpreter-fallback heads like the other CP0
words: `exec_tlb*` still does the work. TLBP writes Index only. A TLB write may
map the running code elsewhere, so `emit_interp_fallback_head` goes on after it
only at a kseg0/kseg1 address (`writes_tlb`) and returns to the dispatcher
otherwise. TLBR stays out: it loads EntryHi, and with it the ASID.

`MipsTlb::probe` asks the map first (`vmap`). A slot with one owner, or none,
settles it; duplicates, slot 0 and PageMasks that are not a run of ones take the
old walk (`probe_all`). `a_probe_by_the_map_matches_a_walk_of_every_entry`
compares them.

`j2 cop0 off` puts the old behaviour back.

**Measured.** `iris-bench ab`, 15 paired rounds each on R5000, R4400 and R12000,
busy M2 Pro: no kernel changed measurably (`sys/tlb_miss` -4.4% [-12.0, +1.4] on
the R5000, +0.5% and -1.5% on the others). The suite's handler has no `tlbp`;
IRIX's was not measured.
