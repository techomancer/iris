# HPC3 PDMA moves runs, not bytes; graphics pools shed a worker on small hosts

**Status: current (2026-12-24).**

**Keywords:** perf,pdma,hpc3,wd33c93a,scsi,seeq,enet,dma,bulk,small-host,2-core,graphics-threads

## Symptom

On the Indy/Indigo2 (the primary machines) every SCSI disk transfer and
every Ethernet frame crossed the HPC3 PDMA one byte at a time: the
WD33C93A worker and the SEEQ pumps called `DmaClient::read`/`write` per
byte, and each call took the channel mutex and dispatched one byte
through `Physical`. A 128 KiB disk read was 131072 lock acquisitions
plus bus dispatches on the SCSI thread, competing with the guest CPU
thread for a core on a 2-core/i3 host — exactly when the guest is doing
file I/O. The PCI machines' engines (AIC-7880, ISP1040, NVMe) already
moved whole buffers through `PciDma`.

Separately, `[graphics] threads` unset always gave the board default
(2 VPro/KONA workers, 3 O2 threads in all) whatever the host: on a
4-logical-CPU i3 the draw threads plus the guest CPU and the refresh
thread oversubscribe the host while a frame draws.

## Fix

- `DmaClient` gained `read_bulk`/`write_bulk` (iris-base `traits.rs`)
  with scalar defaults: a bulk read stops after an EOP/EOX/OVERFLOW
  unit, a bulk write stops after EOX/OVERFLOW and does not count a
  NOT_ACTIVE unit. `PdmaClientImpl` overrides both.
- `PdmaChannel::dma_read_bulk`/`dma_write_bulk` (byte-wide GIO channels
  8-11 without DMA16, no PDMA dump running) copy each descriptor run
  with `physical::read_bytes`/`write_bytes` under the one channel lock
  the client already took, then fold the run through `advance` once.
  A run is clamped to the descriptor's remaining count, so only its
  last unit can end the descriptor and the folded advance lands where
  the per-unit advances did — RX/TX writebacks, EOX stops and the RX
  overflow included. A run the bus refuses is redone unit by unit from
  its first byte (writes are idempotent), keeping the scalar outcome
  on an error path. PBUS channels, DMA16 and dumps keep the per-unit
  path under the same single lock.
- The WD33C93A (`send_data_chunked`, `receive_data_chunked_from`,
  `send_data`, `receive_data`) and the SEEQ TX/RX pumps call the bulk
  forms; their pause-on-EOX, wait-for-arming and partial-frame rules
  are unchanged, applied per run. One trap the conversion exposed: a
  short bulk read (channel ran dry after some bytes) ends a SEEQ TX
  poll exactly as `None` did — calling again in the same poll would
  consume the next poll's frame bytes.
- `auto_graphics_threads(default, host_cpus)` (config.rs, beside
  `auto_jitv2_threads`): unset `[graphics] threads` gives the board
  default, less one on a host with at most four usable CPUs, and one
  on a host with at most two. An explicit count is never reduced.
  IMPACT's engine count stays model/env driven (`IRIS_MGRAS_ENGINES`):
  a host-dependent default there would flip a 2-engine routing test
  by CI machine and couple snapshot engine counts to the host.

## Rule

A DMA engine that hands bytes to a channel one at a time is paying a
lock and a bus dispatch per byte; move the run in one call and keep
the per-unit stops (EOP/EOX/OVERFLOW, refused-first-unit) as the
call's contract. And never let a bulk loop re-call after a short read
when the scalar loop would have stopped at `None` — a short read is
the dry point.
