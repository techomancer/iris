# The CRIME engine's register lock wants its own cache line, and its threads one CCX

Status: 2026-12-05, current; idle workers sleep sooner since 2026-12-31
(`wake-a-worker-only-when-those-awake-fall-behind.md`), not measured again on
the 2990WX.

## False sharing halved the desktop replay

Symptom: after M3 added fields to `CrimeRe`, the one-thread replay of a
desktop recording (3.7 M tiny primitives) ran 10% slower than before, with
`CrimeRe::run` at 6% of the engine thread, all of it on the `lock cmpxchg`
and `xchg` of the register mutex taken for every interface-buffer entry.

Cause: the mutex shared a cache line with `polled_busy`, which
`cpu_write` stored on every CPU write. The engine's lock then waited for the
line on every entry. It had been there before M3 at a smaller cost, as the
layout happened to fall.

Fix: `regs` is `CachePadded`, and `cpu_write` stores `polled_busy` only when
it is set. The desktop replay went from 3.4 s to 1.7 s on one thread, perfly
6.1 to 5.7 s; memory identical.

Rule: anything the CPU's store path writes per store stays off the lines the
engine's thread writes per entry (see also
`gfifo-consumer-that-catches-up-slows-the-producer.md`).

## More workers than a CCX holds is slower on the 2990WX

With the replay's producer, the raster thread and 2 workers (3 threads) both
recordings were at their best; a third worker made the desktop replay 3x
slower (1.6 to 4.5-5 s) and perfly 30% slower. Backing the idle workers'
polling off changed nothing. Pinned to one CCX (`taskset -c 0-3`), 8
threads ran as fast as 3; pinned to one die (0-7), close. Free, the
scheduler spreads the threads over the dies and every primitive's slot, bin
queue and pixels cross them.

So: keep the default at 3. On a multi-die host, more threads help only if
they share an L3; a single-CCD desktop part should not show the cliff.
Thread affinity is not set by the emulator.
