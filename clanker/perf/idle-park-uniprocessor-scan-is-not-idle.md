# On a uniprocessor, park only a kernel loop whose saved registers repeat

Status: rule, confirmed 2026-12-30 on a one-CPU Octane (R12000, IRIX 6.5.30,
`jitv2,idle-pause`, M2 Pro host).

**Symptom.** The Octane sometimes sat for a minute or more after "The system is
coming up." or, in a shutdown, after `emgrlogger: EMGR daemon is not running!`.
`speed` said 1.4 to 2.1 MIPS, the PC was in `melf_findaddr`/`strcmp`, and
`idle off` took it to 370 to 540 MIPS at once.

**Cause.** The kernel relocates a loadable module by scanning its symbols:
kernel mode, interrupts on, one cluster of 12 or more PCs. The detector took it
for the idle loop and slept it to the next tick after every 1000 instructions.
The shared-loop rule (`idle-park-smp-run-queue-polling.md`) covers only
multiprocessors. Boots shorter than the 60 s warm-up rarely show it.

**Rule.** `IdleParkState::state_repeats`: the commonest set of s0-s7 must cover a
quarter of the ring's kernel samples. IRIX 6.5's idle loop has 85% of its
samples in two sets; the scan has a new set each pass. Rejected windows count in
`alone`. The stack page separates them as well (the idle stack against a
thread's), but needs the idle stack to be learned first.
