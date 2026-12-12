# Fastclear packs COLORVRAM to the plane depth in RGB mode

Status: rule, found 2026-11-26.

Symptom: in an 8-bit TrueColor X window (visual 0x25, R 0x07 G 0x38 B 0xc0)
every XFillRectangle stored the colour's red byte: pixel 0x01 read back 0x24,
0x38 read 0x00, 0xc0 read 0x00. XPutImage into the same window was right.

Xsgi clears and fills these windows by fastclear. Each fill writes
DRAWMODE1 = RGB, 8bpp (`0x3000f109`), then COLORVRAM with a 24-bit BGR
colour (`0x00000024`, `0x0000ff00`, `0x00ff0000`), then sets FASTCLR and
draws a block. The spec says COLORVRAM is loaded after RGBMODE and DRAWDEPTH,
that is, its meaning depends on them.

Rule: in RGB mode a fastclear packs COLORVRAM like any other RGB write,
without dither: `rgb24_to_rgb4/8/12`. CI mode uses it as the index. On 24-bit RGB planes
with RWPACKED set, COLORVRAM and WRMASK use the physical plane layout from RB2 table 4.4;
with RWPACKED clear they are packed BGR (see below). `fastclear_color` (interpreter, precompiled shaders, and the GPU
raster, which takes its fastclear colour from it on the host) and the JIT's
inline copy in `rex3_jit/compiler.rs` agree. 12bpp already did this; 4 and 8
took the low bits.

Tests: `fastclear_packs_colorvram_to_the_rgb_plane_depth` pins the stored
values; `jit_fastclear_rgb_packed_depths` compares the JIT at 4/8/12bpp.
The JIT equivalence tests alone could not catch it, since both engines
shared the bug.

## 24-bit: plane order only with RWPACKED (2026-12-12)

0bcb206c decoded 24-bit WRMASK and fast-clear COLORVRAM as physical planes
for every RGB24 draw, for NetBSD's Xorg. That broke IRIX 6.5: the 6.5.22
boot golden failed on every platform, with the login's user labels green and
the icon shadows teal. Traced on `x65.chd`: Xsgi's fast clears use DRAWMODE1
`0x3002f319` (RWPACKED clear) with COLORVRAM `0x00c1c1c1` and `0x00555555`,
packed greys; it never wrote a partial WRMASK at login.

The two drivers differ in RWPACKED (DRAWMODE1 bit 7). NetBSD's
`NewportModeInit` puts RWPCKD in every 24-bit DRAWMODE1 (fills `0x3002f399`)
and runs colours and masks through `NewportColor2Planes24RGB`. IRIX's NG1
server (`/usr/gfx/arch/IP22NG1/Xsgi`, disassembled) stores the same pixel to
COLORI (`0x224`) and COLORVRAM (`0x1c`) in its rectangle fill, and ORs `0x80`
into DRAWMODE1 only around host transfers. Its plane-interleave code
(`0x49249249` masks) is in image conversion, not on any register path. MAME
never reorders, which also matches IRIX.

Rule: decode only when RWPACKED is set (`uses_rgb24_planes` in
`rex3_generic.rs` and the JIT compiler). This is inferred from the two
drivers, not stated by the datasheets. `rex3_shape::unpack` keeps RWPACKED
for RGB24 draws (it used to fold it away for non-host draws), so the
interpreter, flat fills and GPU state see it. Tests:
`irix_rgb24_fastclear_keeps_packed_colorvram_and_wrmask`, and the NetBSD
cases now set RWPACKED.

