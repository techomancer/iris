# Spare cores compile, guest RAM gets huge pages

Status: current (2026-12-30), branch `perf/multicore-host`.

## The compile pool on a big host

`auto_jitv2_threads` tied the pool to the guest: one worker per guest CPU,
capped at four, capped again by the host minus the device reserve. On a
32-thread host a one-CPU Indy got **one** compile worker while 31 threads
idled through the compile-bound boot and first-run phases — the measured
12-19% login gain of four workers over one (see the
`AUTO_JITV2_THREADS_MAX` comment) was unreachable there.

Revision: when the host's usable CPUs exceed the cap, the pool runs at the
cap whatever the guest size. At or below the cap the rule is unchanged
(guest-tied, device reserve held back). On the i3-4130 used for the
measurements below (usable = 3) nothing changes; a 16-thread host's
one-CPU guest goes 1 → 4 workers.

Raising the count on the small host instead was measured and rejected
(`iris-bench ab --time-pct 25`, 21 rounds, i3-4130): dhrystone went
36 → 181 MIPS cold, but steady compute kernels slowed 30-100% — the extra
workers' compile churn (demand expands to fill them, recompiles included)
shares the guest's memory bandwidth and 3 MiB L3, which no scheduling
priority fixes: demoting the workers to `SCHED_IDLE` in the same
experiment left the compute kernels just as slow. The guest-tied size on
small hosts is a measured balance, not an oversight.

## Guest RAM on hugepages

ppmem maps guest banks from a POSIX shm object at several addresses. shm
mappings get transparent huge pages only when asked
(`shmem_enabled=advise`, the common distro setting), so the banks faulted
in as 4 KiB pages and every guest load/store through them spent host TLB
reach (an i3's STLB covers ~6 MiB at 4 KiB; machines carry hundreds of MiB
to GiBs). `AddrSpace::map` now `madvise(MADV_HUGEPAGE)`s each window
mapping on Linux, best effort: a kernel without THP, or a range it cannot
align, faults in small pages exactly as before. Verified engaged: the
running emulator reported 47 MiB of `AnonHugePages` under the bench suite.

Measured (`iris-bench ab --time-pct 50`, 11 rounds, i3-4130, jitv2):
`mem/latency_dram` −6.0% [−10.1%, −2.1%] → faster; stream/copy/random
inconclusive-neutral; no kernel judged slower. The latency kernel is the
one whose working set outlives the STLB, which is where reach pays.

## Also tried, no effect

`tcmalloc` via `LD_PRELOAD` on the same binary (cold AB, 21 rounds):
dhrystone −0.2%, suite +0.3%, both inconclusive. With one worker there is
no allocator contention to win back; glibc's arenas already scale.
