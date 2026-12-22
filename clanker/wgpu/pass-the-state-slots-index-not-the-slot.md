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

**Not looked at.** Vulkan and D3D12 (their compilers may already avoid the
copy; CI's lavapipe and WARP jobs will at least say it is still right), and
the IMPACT and VPro kernels, which have not been profiled on Metal at all.
