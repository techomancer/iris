# O2: the clip-ID plane is one bit per pixel in TLB.cid's tiles

Status: rule, 2026-12-03 (many rectangles: 2026-12-04).

**Symptom.** `re notes` showed `mte buffers src 0 dst 6` at every boot.
ClipMode bit 11 (clip-ID test) was ignored.

**Layout**, read off `crmDrawCID` in the X server (`crm.so`, IRIX 6.5.22,
the copy on the real O2) and IRIX's own TLB load:

- **The TLB.** TLB.cid (`0x16e0`, 4 registers) holds 16 tile entries with
  the valid bit 15, like the other tile TLBs. IRIX loads 8 for a 1024-line
  screen (`0x8106...` in the emulator). Entry n is rows 128n to 128n + 127.
  The rows are 512 bytes, so the TLB is one tile wide.
- **Bits.** One bit per screen pixel, eight to a byte column (x / 8), the
  leftmost pixel in bit 7.
- **Maps.** There are two. Map 0 is byte columns 0-255; map 1
  (ClipMode bit 10) is 256-511.
- **Drawing it.** The plane is drawn with MTE clears into buffer 6, 8-bit,
  byte mask all ones. FG is all ones for whole byte columns, and a table value
  for the partial ends: `0x01010101 * (2^k - 1)` for the right k pixels of
  the first column and `0x80808080...` for the left pixels of the last.
  `crmInitHW` clears both maps (columns 0-511) at start-up.
- **The test.** A pixel passes where its bit is set (`CidMap::ok`). Through
  an invalid entry the pixel is drawn.

**Many rectangles.** A GL window under a grid of small windows
(`test/gltest/cidtest.sh`, `xcover`) used to draw only the first five
pieces of its first row. That was the X server taking an early chip's
path, because IntfBuf.ctl read 0: see
`o2-x-server-reads-ib-control-for-clip-id.md`.
