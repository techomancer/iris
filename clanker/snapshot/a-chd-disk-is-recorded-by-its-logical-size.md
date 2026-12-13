# A CHD disk is recorded by its logical size, not its file length

Status: rule, 2026-12-13.

Symptom: resuming a suspended machine on the iPad, on an IRIX disk converted
to an uncompressed CHD, failed with "snapshot provenance mismatch: disk at
hpc3/c0/t1 ('irix65.chd') size differs: snapshot 2883837952 bytes vs current
2902487040".

Cause: a snapshot records each SCSI disk's size (`scsi::attach::TableRef::
size_bytes`, measured when the machine starts) and a restore refuses a disk
whose size changed. It used the file's length. An uncompressed CHD is written
in place, and a write to a hunk the file does not hold yet appends it, so the
guest's first writes to fresh areas grow the file. Every state saved during
that run then no longer matched the file the next start measured. A
compressed CHD keeps its writes in the diff and a raw image never grows,
which is why it showed only after a convert to Uncompressed.

Rule: `image_size` records a CHD's logical size (`chd_disk::logical_size`,
the header's), which writes never change; other images keep the file length.
Snapshots made before this recorded the file length, so `check_provenance`
also accepts a CHD whose file is still that long (`chd_file_still`).

Test: `writes_grow_an_uncompressed_chd_but_not_its_logical_size`.
