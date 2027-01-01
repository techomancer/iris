# On macOS a frame-length wait ends milliseconds late unless the thread has the time-constraint policy

Status: fixed for the refresh thread 2026-12-29 and for the timer thread 2026-12-31
(`iris-base/src/thread_affinity.rs`, `keep_time`).

**Symptom.** An O2 programmed for 59.6 Hz made 52.3 retraces a second (`gbe status`, the count
over a timed interval). A guest program that swaps buffers and draws in 2 ms was held at 52/s.

**Cause.** `Display-Refresh` waits for each retrace with `park_timeout`. macOS defers an ordinary
thread's timers in proportion to the wait. A retrace more than a sixteenth of a field late moves
the schedule (`LATE_TOLERANCE_DIV`), so every late wake-up lengthened the frame.

**Measured** (macOS 27, Apple silicon, load average about 20 from a build; ms late):

| a 15 ms wait | median | p90 | p99 |
|---|---|---|---|
| `park_timeout` | 3.61 | 4.99 | 7.84 |
| the same, `USER_INTERACTIVE` QoS | 3.56 | 4.87 | - |
| three quarters of what is left, repeated | 0.20 | 2.01 | 4.45 |
| `park_timeout`, time-constraint policy | 0.008 | 0.011 | 0.015 |

The refresh thread alone, five seconds, twice each: 52.15 and 52.16 retraces a second without the
policy, 59.94 with it (`cargo test -p iris-display --lib -- --ignored the_thread_keeps`). In IRIX on the O2, a program
drawing live video in a double-buffered window went from 52.3 to 59.6 frames a second.

**The timer thread** (`hptimer`) carries the sound cards' clocks. IRIX has the RAD complete a status
slot every 0.25 ms, and the sound goes to the host with each. Beside busy programs these came late,
and the host's stream ran dry. What followed was worse than the gap: the card makes up the time it
was held up at 3 % (`CardClock::absorb_stall`), so the stream, which starts again with its usual
25 ms, then grew by as much as had been missed, to 90 ms, and drains at 5 ms a second.

Octane, two R12000, started as an app, a held chord on the AES3 output beside threads that only
compute:

| | beside | measured for | more than 1 ms late | longest | the 20 ms in reserve ran dry | host's queue |
|---|---|---|---|---|---|---|
| ordinary thread, `USER_INTERACTIVE` | 16 | 21 s | 119 times | 10.2 ms | 5 times | 10 to 71 ms |
| the same, with a `sched_yield` that keeps the priority | 16 | 21 s | 70 | 7.5 ms | 1 | 18 to 48 ms |
| time-constraint policy | 16 | 238 s | 83 | 10.2 ms | 0 | 21 to 32 ms |
| time-constraint policy | 8 | 113 s | 58 | 10.2 ms | 0 | 17 to 30 ms |

What is left comes and goes: a run of 26 s had between 2 and 25, and two of 10 s none at all, so measure
for minutes. It is not the sleeps, which end within 0.01 ms (the test below). The thread waits for a
lock whose holder has lost its processor, and a contended lock yields
([a-yield-gives-the-priority-away.md](a-yield-gives-the-priority-away.md)). A probe found it waiting
for the Bridge's lock in a DMA of the card, for the guest processor's in the Compare timer, and for the
timers' own. Open: a lock that lends its holder the waiter's priority (`os_unfair_lock`) might end it.
Until then a reserve much under 20 ms is not safe beside busy programs.

Sleeps that end on time no longer run into the stretch that is spun before a deadline, so with the
50 us of before the thread took 27 % of a core. With 20 us it is the 13 % it was, and still on time.
`cargo test --release -p iris-base --lib -- --ignored --nocapture a_short_timer` shows it without a
guest: 1.6 to 2.5 ms late at worst before, 0.008 ms after.

**Rule.** A thread that wakes to a schedule calls `keep_time`. Not looked at: `mace-video`, whose
field rate measured right (59.9).

**Measuring sound.** Print from another thread: a `println!` on the timer thread now and then took
5 to 10 ms of its own beside busy programs, and looked like what was being measured.
