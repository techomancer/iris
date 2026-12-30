# IRIX swaps the TLB refill handler in place, so a page keeps its last functions

Status: **rule**, written 2026-12-30. Code: `Snapshots::shelf`,
`install_shelved` in `iris-cpu/src/jitv2/jitv2.rs`.

## Symptom

O2 (R5000), IRIX 6.5, X and one busy OpenGL program: `jitv2-compile-0` nearly
always busy, about 120 compiles/s with no new code. A `jit` Perfetto trace put
431 of 445 compile requests, and all but 3 hot requests, on one page,
0x80000000.

## Cause

IRIX has two refill handlers of 24 words and copies the one the next process
wants over 0x80000000 and 0x80000080 at a process switch (26 words of the page
change, nothing else does). The bytes really differ, so the redundant-compile
skip (compile-churn-avoidance-snapshot.md) refuses, although the page had a
function for the same bytes a few milliseconds before.

## Rule

A page keeps the last 3 functions it had for other bytes, each with its whole
record. A request whose words match one installs it. What has to hold:

- The record carries `func` and its arena epoch. `retire_code` drops shelved
  records of the arena whether or not the installed function is there.
- Publish and commit are two steps. Between them `committed` describes the
  function before, and on a page written back and forth its bytes can match
  again: compare `func` with the record before re-validating.
- `denied` comes back with the function, so its words must be in `used`
  (`note_denied`); otherwise a denial outlives the code that earned it.

## Measured

Switched on and off within one run, five times each, 7 s, on a busy host:

- pictures/s of the program: 17.2 without, 17.2 with. **No gain there.**
- `jitv2-compile-0` idle: 23 % and 66 % without, 78 % and 87 % with.
- interpreter share of `MIPS-CPU`: 11 % before, 4 % once warm (separate runs).

## Found on the way

- After each swap IRIX flushes both primary caches by index, line by line
  (0x800179c0 data, 0x80017a08 instruction, called at 0x80026930): 2048
  `cache` instructions, each run by the interpreter. `j2 fallback on` keeps
  them in compiled code: 17.6 against 18.0 pictures/s, within the noise.
- `o2 pc` sampled quickly counts steps, not time: it showed 72 % in the kernel
  and 25 % in those loops because interpreted instructions are a step each. Use
  a host profile for time.
- `j2 intrun 8` against 1: 19.2 against 18.0, but 19.4 against 19.1 in the
  quieter half. Not a result.
- MIPS is no measure for such a program: 45 to 155 at much the same pictures/s.
- Compare settings within one run, alternating, and count frames (Syphon
  client). Host load alone moved the same build between 10.7 and 19.7.
