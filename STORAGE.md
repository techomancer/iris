# Storage, snapshots, and automation

Disk images, overlays, snapshots, the CI control interface, and scratch-volume
workflows. The full configuration inventory is in [FEATURES.md](FEATURES.md);
[HELP.md](HELP.md) covers image preparation and [debug.md](debug.md) the monitor commands.

## Disk images

### CD-ROM images over HTTP

A CD-ROM (`path`, `discs`, `--cdrom4`, `--cdrom4-extra`, the monitor's
`scsi add`) can be an `http://` or `https://` URL instead of a
file, as with QEMU's `-drive file=http://...`. The media is read-only and is
fetched with HTTP `Range` requests in 512 KiB pieces, with the last 16 MiB
kept in memory, so the image is never downloaded whole. The server must honour
ranges (answer `206` with `Content-Range`); the attach fails with a clear
message if it does not. Redirects are followed and HTTPS certificates are
checked against the bundled Mozilla roots. A failed request is retried twice.
Hard disks cannot be served this way, and CHD files must be local.

```toml
[[devices]]
type = "cdrom"
at   = "scsi0/t4"
path = "https://example.org/irix-6.5.30-overlays-1.iso"
discs = ["https://example.org/irix-6.5.30-overlays-2.iso"]
```

The client is the default Cargo feature `http-media`. A build without it
(`--no-default-features` without adding it back) refuses such a URL when the
disc is opened.

### CHD image support

IRIS mounts `.chd` hard-disk and CD-ROM images directly without first
extracting to raw. Compressed parent CHDs stay untouched — writes go to a
MAME-style `.diff.chd` sidecar.

The CHD backend (`libchdman-rs` >= 0.288.8) and the MAME CHD core it vendors
are BSD-3-Clause licensed, so IRIS stays fully BSD-3-Clause (see
`LICENSE-libchdman-rs.txt`).


## Disk write cache

Each hard disk has a `write_cache` setting in its `hdd` device. It is the
WCE bit of the SCSI caching page: whether the disk may tell the guest a write
is done before the write is on the host's disk. An `nvme` device (as the
volatile write cache feature) and a Fibre Channel loop disk (an `hdd` at
`CARD/loopN`) take the same key. `--no-write-cache` sets it to `false` for every
`hdd` and `nvme` device.

```toml
[[devices]]
type = "hdd"
at   = "scsi0/t1"
path = "irix.img"
write_cache = false   # default true
```

- `true` (the default): a write is done once the host has it. A thread syncs
  it to the host's disk about 5 s later. This is no slower than before the
  setting existed.
- `false`: every write is on the host's disk before the guest is told it is
  done, as on a drive with its cache off. It costs speed: in an IRIX 6.5.30
  guest on an Octane, diskperf's direct-I/O writes ran at 28 MB/s against 49
  MB/s (two runs each). Large `dd` runs and reads were unaffected.

**The risk of `true`:** a host crash or power loss can lose up to about 5 s of
the writes the guest was told were done, in any order, and that can damage the
guest's filesystem. Nothing synced a disk before this setting existed except
SYNCHRONIZE CACHE and a clean stop, so the default is no less safe than what
it replaced. Set `write_cache = false` for a disk you cannot rebuild, or an
installed system you keep. Stop iris cleanly before shutting the host down.

### What survives

A clean stop (Ctrl-C, SIGTERM, SIGHUP), a WRITE(10) with FUA, and
SYNCHRONIZE CACHE lose nothing in any mode. These cases differ:

| | `true` | `false` |
|---|---|---|
| iris killed (`kill -9`) or crashes | nothing lost | nothing lost |
| Host crashes or loses power | up to about 5 s lost | nothing lost |

A guest's `sync` or `fsync` does not change this: IRIX sends nothing the disk
acts on. A thread syncs a disk about 5 s after the first write that follows a
sync, so treat 5 s as typical, not as a bound. Measured on an Octane with
IRIX 6.5.30 on CHD disks: four kills, each during a loop that copied a file
and ran `sync`, lost none of the 58 files the loop had finished, and the root
filesystem stayed sound. A real host crash has not been tried; its window
follows from how the sync works.

A guest can switch the bit with MODE SELECT (clearing it stores what was
written so far at once). A bus reset puts it back to the configured value: on
the AIC-7880 and the ISP1040 a bus reset, on the WD33C93A a reset of the chip.

### SGI context

SGI shipped its drives with the write cache off (inferred, not measured), and
IRIX never flushes a disk. Its 6.5.30 kernels do not read the caching page,
set FUA or send SYNCHRONIZE CACHE. That is established for IP27 (Origin 2000,
Onyx2) and IP35 (Origin 350) and only reported for IP30 (Octane) and IP32
(O2). So with a cache, `sync`, `fsync` and XFS log writes cannot force
anything out, and after a crash the XFS log and the metadata it describes can
disagree. `write_cache = false` is the faithful mode: GOOD means stored, which
is what IRIX assumes. NetBSD and Linux send SYNCHRONIZE CACHE to a disk that
reports a cache, so `true` is safer for them.

### CHD disks

A write to a hunk the CHD already holds is stored in place. A write to a new
hunk appends it to the file, and the hunk's map entry waits in memory until a
sync has stored the data, so after a host crash the map only points at data
that reached the disk. In either mode the write then syncs the data, writes
the entry and syncs again, before the guest is told it is done. Left to
the background sync, the entry would be lost to a kill while later writes to
hunks already held were kept, and a filesystem cannot recover from losing an
earlier write but keeping a later one. Writes to a hunk the CHD already holds
cost one sync with `write_cache = false` and none with `true`, as on a raw
image, so the extra cost falls on a fresh `.diff.chd` filling up.

### For developers

- The interval is `BACKGROUND_FLUSH_INTERVAL` (5 s) in `src/block_node.rs`.
  `Background` is the flag and thread. `ScsiDevice::new` starts it for each
  writable disk and a node's `write` calls `Background::mark`.
- The default is `default_write_cache` in `src/config.rs`.
  `ScsiDevice::with_write_cache` applies it; a bare `ScsiDevice` has no cache.
  `perform_write` in `src/scsi.rs` calls `flush_data` before GOOD for a
  WRITE(10) with FUA and, when WCE is 0, for every write. SYNCHRONIZE CACHE
  (10) and (16) call `flush_data` on the whole disk and ignore the range and
  IMMED. They skip the housekeeping `flush` adds, which an overlay's record
  needs only at a clean stop.

What a `BlockNode` promises (the `block_node.rs` module docs say the same):

- `write` has put the data where a killed iris leaves it, the host's file,
  before it returns. Data held only in memory dies with `kill -9`, so a
  backend that holds part of a write back (the CHD's map entry for a new
  hunk) syncs before `write` returns.
- `flush_data` returns only when every write accepted so far is on the host's
  disk and the file would open after a crash and read back as the guest wrote
  it. An on-disk index must never point at data that is not there. It may
  skip work only a clean stop needs, such as compacting an overlay's record.
  `write_cache = false` and FUA depend on it.
- `flush` is `flush_data` plus that housekeeping.
- `background` returns the node's `Background`. A backend whose syncs must go
  in an order supplies a `Durable`; its `sync_data` does what `flush_data`
  does, and the thread calls it holding no node or SCSI lock. A failed sync
  leaves the writes pending, so the thread retries.

A new backend, a qcow2 image for instance, has to: write guest data to the
host's file before `write` returns; make `flush_data` sync data clusters
before the tables that point at them, then the tables; have the thread sync in
that order through `Durable`; call `mark` after every write; and add a column
to the table above if it holds accepted writes in memory. Tests to copy, in
`src/scsi.rs`: `a_disk_without_a_write_cache_stores_every_write_before_good`,
`write_10_with_fua_syncs_before_good` and
`synchronize_cache_flushes_in_both_cdb_sizes`. For a kill test, see the
ignored `kill_mid_write_leaves_a_chd_that_opens` in
`src/block_node_sync_bench.rs`.

## Copy-on-write disk overlay

Protects disk images from corruption during development and testing. The base
`.raw` file is opened read-only and writes go to a sparse overlay file, with a
`.overlay.dirty` record beside it of which sectors the overlay holds. Delete
both to reset to the clean base.

The record grows as each write lands, so ending iris any way at all (Ctrl-C,
`kill`, `kill -9`, a crash of iris itself) keeps every write the guest had
made. To the guest that is a power cut: its filesystem recovers as it would on
real hardware, from its log.

A crash or power loss of the host is different: see
[Disk write cache](#disk-write-cache) for what each `write_cache` setting
loses.

An older iris reads only what the last flush recorded, so after a kill it
sees the disk as it was before the appended writes, torn as before. Open an
overlay that a newer iris left that way with a newer iris first.

Enable in `iris.toml`:
```toml
[[devices]]
type = "hdd"
at   = "scsi0/t1"
path = "scsi1.raw"
overlay = true
```

Writes go to `scsi1.raw.overlay`. One emulator can use an overlay at a time: a
second is refused at start-up, with `... is in use by another iris`, because two
writers ruin the filesystem in it. The lock is on `scsi1.raw.overlay.lock`, an
empty file that stays behind and can be ignored; the lock itself goes with the
process, however it ends. A `--ci` run keeps its own overlay in the temporary
directory (`$TMPDIR`, else `/tmp`), so any number can run beside an interactive
iris.

Monitor commands:
- `cow status` - show dirty sector count
- `cow commit [id]` - merge overlay into base image (permanent)
- `cow reset [id]` - discard all overlay writes

A compressed CHD gets the same protection automatically: writes go to a
`.diff.chd` sidecar. `iris-ci chd-sync` (or `iris-ci quit --sync-chd`, or the
GUI's "Commit changes to disk") folds the diff back into the base. An
uncompressed CHD is written in place unless `overlay = true`, which puts its
writes in a diff too; that diff is kept apart until `cow commit`, and the
folds above leave it alone.

While a fold runs, the guest must be stopped and each disk being folded
answers as a drive with its tray empty. When the fold ends every disk is
attached again, whether or not it was folded. A disk that was folded is
reopened on its new base when the guest next uses it, and a compressed base
gets its empty diff then, not before. One whose fold failed or was
cancelled is reopened on its base and diff as they were, so a guest
resumed afterwards still has its disks and its writes.


## Snapshots and rollback

Graphics snapshots include Newport framebuffers, complete XZ/Extreme GR2
command and drawing state, IMPACT, and VPro V6/V8/V10/V12. See
[TODO.md](clanker/TODO.md) for remaining device and restore work.

Capture RAM, supported device state, and the COW overlay into
`saves/<name>/`, and restore it later. CPU, MC, IOC, HPC3, REX3, RTC, EEPROM,
SCSI controller, and the Seeq Ethernet chip all round-trip. The current schema
version is 10: postcard-encoded binary device state plus content-addressable
chunked RAM under `saves/.cas/`. A second snapshot taken from the same parent
adds **zero bytes** to disk for any RAM region that didn't change — same
storage model as Docker layers. A snapshot records which CPU it was taken on
(R4400/R5000/R10000) and refuses to restore onto a different CPU model.

Snapshots work on the Indy, Indigo2 (IP22 and IP28), O2, Octane, Origin 200,
Fuel, Tezro, a one-node Origin 2000 or Onyx2 without an InfiniteReality pipe,
and an Origin 3200 or Onyx 3000 with one C-brick and no InfiniteReality pipe,
and so does `iris-ci rollback`. A machine with more than one node, and an Onyx2
or Onyx 3000 with an InfiniteReality pipe, refuse a save or load with the
reason: their node links or pipe have no saved state yet. The O2 and the Octane save in this format too.
An Octane snapshot covers one or two processors and may include IMPACT or VPro
V6/V8/V10/V12 graphics; it loads only into an Octane with the same number of
processors. With virtio-serial, a save or load is refused with the reason.
An Origin 200, Origin 2000 or Onyx2 snapshot covers one or two processors the
same way, with the node's memory, the Hub, the node flash, the module
controller and its store, the Timekeeper and the I/O devices (on the
desksides also the Crossbow, the BaseIO flash and the Onyx2's MediaIO);
loading it rewrites the configured `flash`, `controller_store` and NVRAM files
with what it holds.
A Fuel, Tezro, Origin 3200 or Onyx 3000 snapshot covers the node's processors
(up to four on a Tezro), memory, the Bedrock, the 16 MB node flash, the L1,
the clock/NVRAM chip and the I/O devices: the IOC3 or IOC4, the Ethernet, the
SCSI or Fibre Channel controller, USB, the XBridge or PIC, and a VPro board.
Loading it rewrites the configured `flash` and NVRAM files. A save is refused
for a moment while the PROM holds a processor waiting for its partner during
power-on, and while a USB frame is being processed; try again.

A save is refused while a processor runs from its cache, as a PROM does early
in power-on before it has started memory: a snapshot does not carry cache
contents. Save again once the PROM has reached its menu or loaded the OS.

Schema 10 stores XZ and Extreme as exact named `state`, `vram` and `zbuf`
parts. The state includes partial HQ2/GL commands, RE3 continuation, FIN2
waits and unread GEDMA output. Disk restore, CI rollback and live debugger
checkpoints validate and restore the same parts; XZ/Extreme and board-presence
mismatches are errors. Runtime threads, traces, JIT code and telemetry are
rebuilt or reset rather than serialized.

From the interactive monitor (`telnet 127.0.0.1 8888`):
```
save base/desktop          # writes saves/base/desktop/
load base/desktop          # restore saved RAM, device state, and disk overlay
```

From `iris-ci` (the wrapper; see "CI control socket and `iris-ci`"):
```bash
iris-ci save base/desktop
iris-ci restore base/desktop          # full disk-backed reload (~150 ms cold)
iris-ci rollback                      # in-memory rewind to last restore (~40 ms)
iris-ci diff base/desktop tests/grep  # what changed: devices, RAM chunks, COW sectors
iris-ci validate base/desktop -n 1000000  # bit-deterministic re-execution check (build with --features ci_clock)
iris-ci tree                          # snapshot parent-chain hierarchy
iris-ci gc                            # sweep CAS chunks no kept snapshot references
iris-ci pull http://reg/snapshots/base   # fetch a snapshot from another machine
```

Two restore tiers:
- **`restore <name>`** — full disk-backed reload. ~150 ms. Use after a hard
  reset or to switch to a different snapshot.
- **`rollback`** — in-memory rewind to the last `restore` checkpoint. ~40 ms,
  no disk I/O. Use this in tight inner test loops where you keep returning to
  the same starting state.

Reflinks are used on APFS / btrfs / xfs so capturing a snapshot of a 4 GB disk
image takes <10 ms and uses ~18 MB of actual disk. Where the filesystem cannot
reflink (NFS, ext4, NTFS, or a copy between two filesystems), a snapshot copies
only the sectors the guest wrote and leaves the rest of the overlay sparse, so
its cost follows the written size, not the disk size.

See [CHANGELOG.md](CHANGELOG.md) for the full feature set, and `clanker/snapshot/`
for the format and its gotchas.


## CI control socket and `iris-ci`

`--ci` enables a control socket for headless automation, plus a
small in-process serial backend so the harness can drive the IRIX console
directly. The default is the Unix socket `iris.sock` in the temporary
directory (`$TMPDIR`, else `/tmp`); on Windows it is TCP `127.0.0.1:19851`.
`iris` and `iris-ci` (and `tools/iris-test`) find each other through the
default only when they run with the same `TMPDIR`; otherwise give both the
path, `--ci-socket` to iris and `--socket` or `$IRIS_CI_SOCKET` to iris-ci.
`--ci` hides the host window unless you add `--ci-display`, while keeping
offscreen graphics alive for screenshots. Use `--serial-log FILE` to keep a
transcript of the IRIX console.

```
cargo run --release --features lightning -- --ci
```

`cargo build` produces a companion binary, `iris-ci`, that's the **canonical
way** to drive the socket. Don't bother with raw `nc` + JSON unless you're
debugging the wrapper itself.

```bash
# In one terminal: launch iris (Newport window opens; --ci adds a control channel)
./target/release/iris --ci

# In another terminal: drive it
./target/release/iris-ci status --wait-ready 60   # guest state + monitor readiness
./target/release/iris-ci boot          # PROM menu (if shown) → login prompt (one cmd)
./target/release/iris-ci login         # send root + dismiss vt100 prompt + wait #
./target/release/iris-ci run 'ls /'    # send shell command, get stdout + exit code
./target/release/iris-ci save base/multiuser
./target/release/iris-ci put localfile.tar   # copy file into guest, no bs=512 math
./target/release/iris-ci get /tmp/out --to ./out.tar
./target/release/iris-ci diff base mutated   # per-device + chunk + cow-sector deltas
./target/release/iris-ci tree
./target/release/iris-ci script tests/scenario.iris   # batch-run a sequence of cmds
./target/release/iris-ci cdrom-load scsi0/t4 disc2.iso # swap a CD at runtime
./target/release/iris-ci rtc-save                     # persist NVRAM
./target/release/iris-ci quit --sync-chd              # fold CHD diffs, then exit
```

Run `iris-ci --help` for the full list, or `iris-ci <subcmd> --help` for any
subcommand. Every operation has a typed clap arg — no JSON quoting, no
hand-managed timeouts.

### Waiting for a fresh machine

The control socket is created only after `Machine::start` has bound the monitor,
so a successful connection (or `iris-ci ping`) also means the monitor is
listening. A harness that launches iris should poll, not sleep:
`iris-ci status --wait-ready 60` retries until `monitor_ready` is true and then
prints the guest state (`idle`, `starting`, `running`, `halted`) and the
monitor address. `--json` emits the same fields as one object. A `--ci` machine
sits in `starting` with the CPU parked until `iris-ci start` (or the monitor's
`machine-start`), whose reply acknowledges the transition; repeating it is a
no-op. See [debug.md](debug.md#machine) for `machine-status` on the monitor
side.

`script FILE` (also spelled `batch FILE`) runs one command per line through a
single control-socket connection, so a multi-step scenario costs one connect
rather than one per line. It prints per-step status and stops at the first
failure; `--keep-going` runs the remaining steps and still exits non-zero.

For automation that doesn't want to depend on `iris-ci`, the underlying socket
protocol is newline-delimited JSON; `cmd` and `args` per request, `{ok, data,
error}` per response. See `src/ci.rs` for the dispatch table.


## Scratch volume — file injection without networking

A SCSI device with `scratch = true` is a host-controlled raw block device for
pushing files into the guest (and pulling artifacts back out) without bringing
up NFS or anything else. iris pre-formats the underlying file with a minimal
SGI Volume Header on first run, and exposes it inside IRIX as
`/dev/rdsk/dks0d2s0`.

Enable in `iris.toml`:
```toml
[[devices]]
type = "hdd"
at   = "scsi0/t2"
path    = "scratch.raw"
overlay = false
scratch = true
size_mb = 64
```

With `iris-ci` (recommended):
```bash
iris-ci put localfile.tar                 # copies host file into the guest
iris-ci get /tmp/output.log --to ./out.log  # pulls a guest file out
```

`iris-ci put`/`get` handle the IRIX `dd bs=512` sector-alignment quirk
transparently — they compute the right block count from the host file size,
issue the right `dd` recipe to the guest, and truncate to the original byte
length on the receiving end.

Manual/raw paths (if you want to drive `dd` yourself):
- Reads MUST use `bs=512` (or any 512-multiple); `bs=64` returns "I/O error".
- Writes must be padded to `bs`; add `conv=sync` for short inputs.
- Inside IRIX: `dd if=/dev/rdsk/dks0d2s0 bs=512 | tar xf -`
