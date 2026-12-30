# `mfc0 Cause` must read the interrupt lines, not `cp0_cause`

**Rule.** IP2..IP7 of a Cause read come from `hot.interrupts`
(`MipsCore::cause_now`). `cp0_cause` holds them only as the interpreter's step
preamble last merged them.

**Symptom.** O2, jitv2, 2026-12-29: IRIX hung as a video program was being
closed. The screen stood still, the MIPS-CPU thread ran at 100%, and the clock
still ticked. `cop0` showed Cause IP2 up while `crime status` showed nothing
pending, in every sample; Status had no IM bits; the PC stayed in the CRIME
dispatcher (0x8001ab..0x8001af.., reached again and again from one EPC).

**Cause.** Compiled code polls `hot.interrupts` and enters the interpreter only
when it is not zero. That is also the only place that merges it into `cp0_cause`.
So when the last line drops, `cp0_cause` keeps it, and a compiled `mfc0 Cause`
(a fallback call, which skips the preamble) reads it as up. IRIX's dispatcher
saves CRIME's pending bits once and then loops until Cause is clear: after a
software interrupt (CRIME bit 29) it went round until the next clock tick merged
the word, about 1 ms, and then entered it again for the interrupt that tick
posted. The loop count in s3 started over every tick.

It looks like the older O2 input stall, where IP2 itself was left up by two
threads crossing (fixed by driving it under CRIME's lock). Tell them apart by
`hot.interrupts`: here it is clear.

**Test.** `cause_reads_the_lines_as_they_are_now` in `mips_core.rs`.
See also [software-interrupts-must-show-in-the-pending-word.md](software-interrupts-must-show-in-the-pending-word.md),
the same gap the other way round.
