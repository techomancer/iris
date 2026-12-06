# O2: the X server needs IntfBuf.ctl bit 0 to use the clip-ID plane

Status: rule, 2026-12-04.

**Symptom.** A GL window under more than five small windows drew only the
first five gaps of its first row (cidtest.sh). The real O2 drew the whole
window, clipped. The context restore loaded ClipMode 0x3ff and five
12x12 rectangles.

**Cause.**

- The kernel's clip validation loads screen masks for 1 to 5 rectangles. It
  uses the clip-ID test (ClipMode bit 11) only when it is given 0
  rectangles and the clip-ID flag. Given 6 or more it enables mask 0
  alone.
- The X server's `crmValidateClip` chooses the list. It tests byte 0x29 of
  the board info record. With 1 it cuts a list of 6 or more rectangles to 5
  and sets the flag, which the kernel ignores. Otherwise it passes 0
  rectangles and the flag.
- The kernel fills byte 0x29 at init: CRIME ID's revision nibble (1 for
  0xa1), plus 1 if bit 0 of the RE's IntfBuf.ctl (0x15000400) reads set.
  The spec has that register write-only. The model read it as 0.
- `bdinfo` on both machines: bytes 0x28 0x29 are 02 02 on the real O2 and
  were 01 01 here. 0x28 is GBE's board revision from the ctrlstat straps
  (bits 12/14/16/18). It is not changed here: it is per board, and nothing
  found uses it.

**Fix.** A read of IntfBuf.ctl returns 1
(`the_interface_buffer_control_reads_as_a_later_chip`).
