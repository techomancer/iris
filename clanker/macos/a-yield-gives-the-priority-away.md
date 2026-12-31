# On macOS a yield drops the thread to priority 0 for up to 10 ms

Status: fixed on the VPro's drawing path and in the timer thread (2026-12-31).

**Symptom.** Beside programs that keep the cores busy the guest lost almost a third of its frame
rate, even with its threads at priority 46 and everything else at 31 or in the background. Nice
values of the other programs made no difference.

**Cause.** `sched_yield` is `swtch_pri(0)`: when any thread waits for a core, the caller is
depressed to priority 0 until the depression runs out (10 ms) or a core is idle. IRIS yields far
more often than its own source says: a contended `parking_lot` lock yields up to seven times before
it sleeps, and so do crossbeam's `Backoff` and `ArrayQueue`.

**Who yielded** while an OpenGL program drew on a V12 (a counter in place of `sched_yield`, by
caller), per second: the timer thread on the last stretch to a deadline, 200000 to 290000; the
raster thread waking a pool worker, 840 to 1070, because the worker it had just woken held the
lock; the raster thread waiting for the pool, 75 to 3500; the front end waking the raster thread,
140 to 180, for the same reason. All others together: about 45.

**The O2's processor** waits up to 100 us for the drawing engine at a status read, with crossbeam's
`Backoff`. Beside 12 busy threads 2 % of these waits took over 1 ms, the longest 10.3 ms; with
`sync::snooze`, which only spins on macOS, 0.1 % and 2.0 ms.

**Rule.** A thread the picture or a deadline waits for does not yield on macOS
(`sync::YIELD_KEEPS_PRIORITY`): it parks, naps or spins. Wake a thread with `unpark`, or after
letting go of the lock it takes next. A wait that already sleeps on a condition variable is fine
as long as its lock is not contended.

**How to see it.** `ps -M PID` shows threads with PRI `0T` instead of their own, and `sample`
shows them in `swtch_pri`. To try a change without a build, load a dylib that interposes
`sched_yield` with `DYLD_INSERT_LIBRARIES`.

**Measured** (M2 Pro, 8 + 4 cores; Octane, two R12000, V12 drawn by six CPU threads; an OpenGL
program sending 1024x576 to another; N threads that only compute beside it at priority 31):

| N | before | `sched_yield` replaced for the whole process | the four waits changed |
|---|---|---|---|
| 0 | 30.1 fps, longest wait 45 ms | 30.1 fps, 49 ms | 30.5 fps, 44 ms |
| 8 | 27.8 fps, 69 ms | 29.8 fps, 43 ms | 28.8 fps, 58 ms |
| 12 | 21.4 fps, 114 ms | 28.1 fps, 65 ms | 27.5 fps, 66 ms |

Replacing `sched_yield` with a `#[no_mangle]` function of our own (Mach's `swtch()`) works too, but
it changes every library in the process.
