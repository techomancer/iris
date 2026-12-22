# Pass the state slot's index, not the slot

Status: rule, 2026-12-22 (branch `apple-wgpu-display`). Measured on an Apple
M1 (Metal); the same WGSL runs on every backend.

**Symptom.** On Newport's GPU raster, an `xterm` scrolling text was 2.6 times
slower than on the CPU raster. The GFIFO sat full and the guest retried
hundreds of millions of busy writes while the raster thread waited on batch
sets; the raster pass took about a microsecond a busy tile.

**Cause.** `resident_flat.wgsl` loaded a command's state with
`let state = states[command.state_slot]` and handed `state: RexStateSlot`
(64 words, 256 bytes) by value to some forty helper functions. Metal's
compiler copied it at the calls. A tile's 64 lanes run in step, so the copies
are paid once for each primitive a tile holds whatever the lanes then do: a
test of the destination box before the load, for the lanes outside it,
changed nothing.

**Rule.** A kernel function that needs a command's state takes the slot's
index and reads the words it uses in place, `states[state].words[..]`. The
same holds for any large record in a storage buffer (see
[read-storage-in-place.md](read-storage-in-place.md), where a 4.8 KB VPro
struct by value was a correctness bug on RADV). The 64-byte `RexCommand` is
the other way round: read in place it measured slightly slower (2.08 s
against 1.91 s), so it stays by value.

**Measured** (the recorded scroll, 3,971,706 bus records, `rex3_replay_file`;
every checkpoint equal before and after):

| | Replay | Live `xterm` scroll, 11,128 lines |
|---|---|---|
| CPU raster (JIT) | 1.33 s | 2.0 s |
| Metal before | 6.03 s | 5.1 to 5.4 s |
| Metal after | 1.91 s | 2.2 to 2.7 s |

Power-on to `login:` went from 2 min 56 s to 2 min 30 s (CPU raster
2 min 48 s). The kernel's floor on this recording, with every primitive
skipped, is about 0.9 s.

**How it was found.** `IRIS_WGPU_DUMP=<dir>` writes the assembled WGSL and
`IRIS_WGPU_LOAD=<dir>` runs an edited copy, so a kernel is bisected with no
rebuild: return early at successive points of `arch_prim` and replay. Returning
after `commands[p]` gave 0.86 s, after the state load 3.5 s, the whole
kernel 6.0 s.

**What is left on Newport** (the same recording, after the fix). The replay
is still GPU-bound: 1.85 s of wall time, 1.25 s of it `wait_ns` over 1,106
batches. With pass timing (which caps a batch at 4,096 commands):

| Pass | Time | What it is |
|---|---|---|
| bin | 1.00 s, 0.67 ms a batch | one workgroup a coarse tile of the batch's cover, each testing every command's box: about 425 coarse tiles x 4,096 commands for a window of text |
| raster, full text batches | 1.07 s, 1.7 ms each | about 320 ns a busy tile |
| raster, batches under 64 busy tiles | 0.32 s, 1.1 ms each | work one lane does alone (`host_fill`, the serial copies) |
| raster, the window's copies | 0.26 s, 1.4 ms each | about 220 ns a tile |

So the bin pass is now the largest single piece, and it is the common one
(`iris-display/src/wgpu/shaders/bin.wgsl`), shared with IMPACT and VPro. Not
changed: it wants a design, not an edit.

**IMPACT and VPro have no such copy.** Both kernels read their slots in
place already (`slots[si].w[k]`, `slots[si].flags`); the structs they pass
by value are small decoded ones (`Buf`, 16 bytes; VPro's `Backend`). On
Metal, from their PROM start-ups (the only load to hand):

| Board | Batches | Raster | Notes |
|---|---|---|---|
| Solid IMPACT (Indigo2 IP28 PROM, 21,768 primitives) | 16 | 50 ms, 3.1 ms a batch | a clear of all 20,480 tiles is 2.4 ms, 119 ns a tile |
| VPro V12 (Octane PROM, 27,961 records) | 9 | 55 ms, 6.1 ms a batch | 4,096 primitives over 20,480 tiles with 335,531 pairs is 13.7 ms: 41 ns a pair |

Whole replays: IMPACT 0.25 s on its CPU engine and 0.24 s on Metal; VPro
0.052 s of drawing on the CPU and 0.088 s on Metal. Too small to rank
anything inside the kernels.

**Why there is no IRIX profile for them.** The one IRIX disk to hand is an
Indy install. On an emulated Indigo2 with a Solid IMPACT it boots and
rebuilds its kernel, but has no IMPACT driver: `hinv -c graphics` is empty
and Xsgi finds no screen. There is no Octane install, and the VPro replay
recordings the tests name are not in the tree. `mgras rec` and `vpro rec`
from power-on (`--startup "mgras rec <file>"`, a `gputrace` build) with
`IRIS_WGPU_BATCH_TIMING=1 IRIS_WGPU_BATCH_LOG=<file>` on the replay give the
per-batch lines used above (primitives, busy tiles, pairs, bin ns, raster
ns), so a recording of a real program is all that is missing.

**Not looked at.** Vulkan and D3D12: their compilers may already avoid the
copy; CI's lavapipe and WARP jobs will at least say it is still right.
