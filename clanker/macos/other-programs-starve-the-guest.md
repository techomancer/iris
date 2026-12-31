# Busy programs beside IRIS starve the guest unless its threads ask for priority

Status: fixed 2026-12-31 (`iris-base/src/thread_affinity.rs`, `favour`).

**Symptom.** On an Octane that otherwise runs smoothly the whole emulator "froze for a second", and
frame rates that were good one day were half the next. Nothing in the guest's SYSLOG or IRIS's log.

**Cause.** The guest's processors, the drawing threads and the timer thread were ordinary threads
(priority 31), like those of every other program. With more runnable threads than cores each waits
its turn, and one picture needs a dozen of ours in sequence.

**Measured** (M2 Pro, 8 + 4 cores; Octane, two R12000, V12 drawn by six CPU threads; an OpenGL
program sending 1024x576 pictures to the Mac; N other threads that only compute, of ordinary priority; 8 s each):

| other threads | ordinary: fps, longest wait | asked for priority: fps, longest wait |
|---|---|---|
| 0 | 28.9, 43 ms | 29.0, 40 ms |
| 8 | 6.6, 560 ms | 22.5, 129 ms |
| 12 | 4.6, 1493 ms | 13.6, 277 ms |

**Rule.** A thread the guest's picture or clock waits for calls `favour()` first thing:
the class `USER_INTERACTIVE`, priority 46. `IRIS_CPU_FAVOUR=0` turns it off. The compile workers do
not: they may wait. A thread that wakes to a schedule calls `keep_time` as well
(frame-length-waits-end-late.md).

**Measuring it.** macOS grants the class only to a program started as an app is. From a terminal or a
tool's shell the call returns 0, `pthread_get_qos_class_np` even says 0x21, and `ps -M` goes on
showing `31T`. Put the binary in a bundle (a shell script that ends in `exec` will do; `LSUIElement`,
`LSAppNapIsDisabled`) and start it with `open -g -n`. `ps -M` must show `46T`.
