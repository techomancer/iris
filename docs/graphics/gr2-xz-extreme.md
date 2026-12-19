# GR2 XZ and Extreme graphics

IRIS implements the Express-family graphics path in `iris-gr2/src/` for the Indy
XZ, both Indigo2 XZ boards and the Indigo2 Extreme.

## Boards

| Machine | Sold as | `hinv` names it | GE7 | RE3 | `model` |
|---|---|---|---|---|---|
| Indy | XZ | GR3-XZ | 4 | 1 | `xz` |
| Indigo2 | XZ (early) | GR3-XZ | 2 | 1 | `xz` |
| Indigo2 | XZ (late) | GR3-Elan | 4 | 1 | `elan` |
| Indigo2 | Extreme | GU1-Extreme | 8 | 2 | `extreme` |

All four have 24 bitplanes and a 24-bit Z-buffer. `xz` is the Indy's only Express
board, and it has the four geometry engines of the late Indigo2 XZ. `elan` and
`extreme` are Indigo2 only. The board reports its family through its revision
register: GR3 for `xz` and `elan`, GU1 for `extreme`.

The Extreme has two RE3 raster engines; iris models one, which draws the whole
frame. The original Indigo's Express boards (XS, XS8, XS24 with and without Z,
XZ and Elan) are not modelled, since iris has no Indigo machine.

## Select a board

```toml
[machine]
profile = "indigo2_ip22"    # indy_ip24 also supports xz

[[devices]]
type  = "express"
model = "xz"               # xz, elan or extreme; elan and extreme are Indigo2 only
```

Select **GR2 XZ**, **GR2 Elan** or **GR2 Extreme** in iris-gui's General tab. No graphics
Cargo feature is needed; `gr2-jit` adds an optional span JIT (see [Express (GR2)](gr2.md)). Non-Newport boards require one head and Guest
resolution; Newport resolution presets do not apply. Each board presents the
GE7 count in the table above to the guest. The model shares rendering code rather than reproducing
the physical engines' timing.

## Implementation

The board owns the 4 MB GIO graphics slot at `0x1F000000`:

| Board offset | Block |
|---|---|
| `0x00000–0x1FFFF` | Shared RAM |
| `0x40000–0x5FFFF` | Command FIFO |
| `0x60000–0x67FFF` | HQ2 microcode storage |
| `0x68000–0x69FFF` | GE7 diagnostic windows |
| `0x6A000` | HQ2 registers |
| `0x6C000` | Board version |
| `0x6C040` | VC1 display controller |
| `0x6C0A0` | Bt457 RAMDAC |
| `0x6C100` | XMAP5 |
| `0x6C200–0x6C2FF` | RE3 raster registers |
| `0x6C600–0x6C603` | RE3 read/write data port |

HQ2 interprets textport and irisGL command tokens. Geometry, lighting,
homogeneous clipping, polygons, glyphs, context state, and pixel DMA are
implemented in software; uploaded GE7 microcode is stored for diagnostics
rather than executed. The RE3 thread owns VRAM and draws from its FIFO.
VC1, XMAP5, and Bt457 feed a software compositor and a display thread.

Both frontends obtain frames through `Machine::get_display()` and `GfxDisplay`.
Graphics do not require HostGL; `hostgl` is a separate optional service for
programs using the replacement guest libGL.

## Snapshots and reset

Snapshot schema 10 stores XZ and Extreme as exact named `state`, `vram` and
`zbuf` content-addressed parts. State includes all board registers, SRAM and
microcode, display devices, complete HQ2 parser/GL continuation, RE3 context,
FIN2 waits and unread GEDMA output. Disk snapshots, CI rollback and live
debugger checkpoints use the same representation. Restore rejects malformed
parts and XZ/Extreme or board-presence mismatches before changing live state.

Stop drains accepted HQ2 and RE3 work before the workers exit. Power-on clears
the complete architectural board state; it retains only the configured
`gr2-jit` mode and rebuilds runtime threads, queues, traces, presentation
objects, telemetry and JIT memoization.

## Inspect and trace

Use `gr2 help` for the full command list:

```text
gr2 status
gr2 hq
gr2 metrics
re3 regs
gr2 trace gr2.log hq,re3,cpu    # needs a build with the gputrace feature
gr2 trace flush
gr2 trace off
gr2 fbdump gr2dump
```

`gr2 metrics` reports span-size buckets, consecutive spans with the same
pipeline shape, synchronization boundaries, candidate framebuffer/Z traffic,
host reads, presentation scans and, with `gr2-jit`, JIT hits and misses. The
counters are runtime diagnostics and reset on power-on or snapshot restore.
Ordinary presentation currently composes from host VRAM; there is no resident
RE3 GPU raster or scanout path.

Coverage and synchronization rules are in
[GR2 design](../../clanker/gr2/DESIGN.md),
[bring-up notes](../../clanker/gr2/bringup.md), and the individual notes under
`clanker/gr2/`. Treat those recorded workloads as validation of specific paths,
not a claim that every Express application or diagnostic is implemented.
