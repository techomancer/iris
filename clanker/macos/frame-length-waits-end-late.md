# On macOS a frame-length wait ends milliseconds late unless the thread has the time-constraint policy

Status: fixed for the refresh thread 2026-12-29 (`iris-base/src/thread_affinity.rs`, `keep_time`).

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

**Rule.** A thread that wakes to a schedule calls `keep_time`. Not looked at: the `hptimer`
worker's longer waits, and `mace-video`, whose field rate measured right (59.9).
