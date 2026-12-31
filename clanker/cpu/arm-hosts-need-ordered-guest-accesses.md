# On an ARM host, guest loads and stores must be ordered accesses

Status: fixed 2026-12-31 (`iris-mem/src/order.rs`; `emit_guest_load` and
`emit_guest_store` in `iris-cpu/src/jitv2/codegen.rs`).

## Symptom

An R10000 multiprocessor is sequentially consistent: every CPU sees the
others' loads and stores in program order, without `SYNC`. IRIX and its
libraries use that (a queue's entry, then its index; an unlock is a plain
store). On an Apple M2 a two-CPU Octane broke it. `tools/irix/order.c`, a few
seconds a test on an otherwise idle guest, with jitv2:

| Test | Before | After |
|---|---|---|
| a value, then its flag | 115 wrong in 260 million | 0 in 1.2 billion |
| store own flag, read the other's | 1,679 wrong in 44 million | 0 in 94 million |
| a ring and its index | 0 in 1.8 million | 0 in 50 million |
| a counter under an LL/SC lock | 0 in 29 million | 0 in 25 million |

Rare enough that everything seems to work. No program is known to have failed
visibly because of it.

## Cause

Compiled loads and stores, the interpreter's and the bus's were plain host
accesses, which an ARM host reorders freely. Only `SYNC` and the `SC`
compare-exchange were ordered.

## Rule

- Guest RAM is read with `order::load` and written with `order::store`:
  `ldar` and `stlr` on ARM. Use `SeqCst`, not `Acquire`: with `Acquire` Rust
  emits `ldapr`, which may pass an earlier `stlr` (the second test above).
- A block copy is plain inside, with `before_block_write` or
  `after_block_read` at its edge.
- jitv2 emits the ordered forms when `JitDcGeometry::atomic_gen` is set (the
  machine has several CPUs). x86 keeps plain accesses: it reorders only a load
  with an earlier store to another address, and closing that costs a locked
  instruction a store.

## Cost

`iris-bench` with `IRIS_JIT_ATOMIC_GEN=1` (multiprocessor code on its one CPU),
R12000, M2 Pro, the best of three full runs: 2 % slower over 46 kernels, the
memory kernels 4 %. The worst are pointer chasing (`mem/latency_l1` 14 %) and
`codec/crc32` (10 %). Without the switch compiled code is plain and as fast as
before, and so is the interpreter, which uses the ordered forms always. A
video program on the two-CPU Octane: 29.0 pictures a second without, 28.7 with,
six runs each. A quick run (`--quick`) is too short to tell: `crc32` came out
5.6 times as fast.

## Testing

`iris-mem`'s `order::tests` do the first two tests between host threads; with
plain accesses the second fails every time on an M2 and the first in one run
of three. `a_multiprocessors_loads_and_stores_are_ordered_on_arm` looks for
the instructions in compiled code. In IRIX: `cc -n32 -mips4 -O2 -o order
order.c; ./order 10`.
