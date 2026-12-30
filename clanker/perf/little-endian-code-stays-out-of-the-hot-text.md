# A second byte order must leave the big-endian step and handlers as they were

The interpreter takes the byte order as a const generic, so an R4400 has two
copies of every load and store handler, of the fetch and of the step. A
big-endian guest never runs the second copy, yet it can still pay for it.

**Symptom.** In the first version of the little-endian series a big-endian guest
retired the same host instructions as `main`, and the default build took 4.6%
more cycles on an EPYC 7663 (James Braid, bench suite, 27 of 30 rounds above 1).
The interpreter's code had grown by 40% (576 KB to 805 KB on aarch64), in all
thirteen CPU types, among the handlers that run. A `lightning` build with that
version's reset path in the step lost 9% of its guest MIPS on an Apple M1.

**Two causes, two rules.**

1. *The copies.* Gate them by model: `CpuModel::LITTLE_ENDIAN` is true for the
   R4400 types only, full and shadow (set both: a jitv2 build uses the shadow
   one). Reach them only through `#[cold] #[inline(never)]` functions:
   `exec_le::<OP>` for a handler, `run_batch_le` for the CPU thread's loop,
   `step_int_le` for a single step. ELF puts those in `.text.unlikely`; Mach-O
   has no such split.
2. *The step.* What the step inlines is part of the hot path even where it never
   runs. `step_preamble!` inlines `MipsCore::reset(true)` for the soft reset, and
   a change to `reset` that folds to the same work was enough for LLVM to put the
   nanotlb miss block in the hit's way: one more taken branch and register move
   per guest instruction, 5% of `lightning` speed on the M1. So the cold reset
   lives beside `reset` (`MipsCore::cold_reset`), and is taken between
   instructions by whoever drives the CPU (`take_cold_reset`), not in the step,
   which only stops retiring for it as it does for `HOST_PARK_BIT`.

`main`'s step is at a lucky optimum there. Moving the fetch's nanotlb miss into a
cold function, which should have made the good layout the only one, cost plain
`main` 5% as well. Do not "clean up" the step without measuring `lightning`.

**Measuring it.** `iris-bench ab` rates were too coarse and slow. Cycles over
instructions retired (`/usr/bin/time -l iris-bench run --quick` on macOS, `perf
stat` on Linux) repeats to 0.5% in a minute, two builds side by side, with a copy
of the base as a control. It misses a change in instructions per guest
instruction, so read the guest MIPS too. Then compare the step's disassembly with
`main`'s: the first forty instructions show the layout.

| Apple M1, nightly 2026-11, R4400, against `main` | cycles per host instruction | guest MIPS |
|---|---|---|
| default build | 0.993 | 121.9 / 120.8 |
| `lightning` | 1.005 | 161.5 / 162.0 |
| `jitv2` | 1.002 | 705 / 704 |

On a Core i7-8700K (nightly 2026-07, three rounds, both builds at once on their
own cores, median of the paired ratios) the default build ran at 1.033 of `main`
and `lightning` at 1.026, every round above 1.

Placement also moves a whole build: one source gave 0.994 in `iris-bench` and
1.025 in `iris` with another compiler. Under about 3%, compare two binaries or
two toolchains before believing a number. `-Zmin-function-alignment=64` on
`iris-cpu` made no difference on the M1 (0.998 to 1.003). James measured 4% from
`-align-all-functions=6` on the EPYC, which is open.
