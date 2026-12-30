# The primary index CACHE operations stay in a region, and may cost nothing

**Symptom.** On an O2 (R5000) drawing with several GL contexts, about 22% of
`o2 pc` samples fell in two five-instruction kernel loops, `cache 1,0(rX)` and
`cache 0,0(rX)` over a whole primary cache. `cache` was `Excluded`, so each one
ended its region: an exit, one interpreted instruction, a new dispatch. Those samples count CPU
steps, not time: the loops got 36 times faster in isolation and the picture rate
did not measurably change. Judge such a change by a host profile.

**Rule** (`jitv2::cacheop`). Only operations 0 and 1 (Index Invalidate I, Index
Writeback Invalidate D) stay in a region, as interpreter-fallback heads. Where
`JitDcGeometry::cache_noops` has their bit, the head has a short way: kernel
mode and not in a delay slot, then on to the next word with no call. Only the
shadow R4400/R5000 set the bits. The R10000 family ends held lines on these.

**Do not lose the barrier.** Operation 0 is how a guest makes code it has just
written visible. Ending the region did that by accident: the next dispatch
compares the page generation. The short way therefore also compares it with the
value read at region entry (`MipsCore::cur_code_gen`), and any other way past
operation 0 ends the region. Test:
`a_changed_page_ends_the_region_at_an_instruction_cache_operation`.

`developer` and `jitv2_lockstep` builds never take the short way, so `dt` and
lockstep see every instruction. `j2 loadstore off` puts the old behaviour back
(with everything else in that category).

A new `InstrKind` kept in a region must also be in `has_jitv2_support`, or the
enable table starts it off and nothing changes.
