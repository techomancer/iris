# Positioned IO everywhere, CHD reads without the round trip

Status: current (2026-12-30), branch `perf/io-perf-gains-clanker`.

The disk paths were already bulk-oriented (WD33C93A moves descriptor runs
in one call, COW runs are batched, chunk-store fsyncs are not per chunk).
What was left was per-transfer overhead in the node layer:

- `RawNode` (the plain image backend) did `seek` + `read_exact` /
  `seek` + `write_all`: two syscalls per transfer where one positioned
  call does. The COW overlay already used `read_exact_at`/`write_all_at`
  (`chd_disk`'s helpers); the raw node and the COW base-commit loop now
  use them too. Semantics are unchanged: `read_exact_at` keeps the
  `UnexpectedEof` on a short file, both helpers retry `Interrupted` as
  `read_exact`/`write_all` do (they did not at first, so keep that when
  touching them), and the node lock already serialised the file position,
  which nothing else used.
- `ChdNode::read` went through `ChdHd::read_blocks`, which allocates a
  zeroed `Vec`, fills it, and copies it into the caller's buffer — an
  allocation, a memset and a memcpy per SCSI read from a CHD disk.
  `read_blocks_into` reads straight into the caller's buffer for
  whole-sector reads (every guest read); the unaligned path (front-end
  browsing) keeps the allocating one. CHD writes are unchanged, and so
  are CD CHDs: `ChdCdNode` already read into the caller's buffer.

Measured on this host (page-cache resident 256 MiB file, random 4 KiB
reads, 30k ops, release): seek+read_exact ~840 ns/op, read_exact_at
~743 ns/op (−11%, the lseek), alloc+memset+copy+read ~930 ns/op. The
last is the shape of the old CHD path on a plain file, not a CHD: a real
one also decompresses hunks, so its relative gain is smaller and has not
been measured. These are host-side transfer overheads on top of the
storage itself; the win shows up where transfers are small and frequent
(4 KiB random disk IO, sector reads from a raw CD image), not on bulk
streaming.

The AIC7880 gather (`gather`/`gather_segs`) and the ISP1040/ISP2200
payload gathers (`run_job`) had the same shape one level up: a scratch
`vec![0; n]` per scatter-gather segment, filled by DMA, then copied into
the payload buffer. They now extend the (already reserved) output and
DMA straight into the extension, which saves the allocation and the copy;
`resize` still zeroes each segment first. The ISP1040 code also serves the
ISP12160. Zero-fill behaviour on a refused DMA is
unchanged; the ISP loops stop the command on refusal either way.
