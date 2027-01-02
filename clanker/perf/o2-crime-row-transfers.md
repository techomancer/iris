# CRIME linear transfers move a row at a time

**Status: current (2026-12-30). Apple M2 Pro.**

A rectangle transfer between a tiled and a linear buffer (glReadPixels,
glDrawPixels, X pixmaps) did two TLB lookups, a clip test, a conversion and a
register read per pixel, all on the engine's thread, after draining the workers.
With an OpenGL video program drawing, that was about a quarter of that thread's time, while the CPU
waited for idle for about a fifth of its own.

`re/runs.rs` handles whole 32-bit words with no blend, logic op, plane mask or
byte lanes: one lookup and one clip decision per run (tile row or 4 KB page),
then a word copy. `transfer_speed` (ignored bench), ns a pixel:

| | per pixel | rows |
|---|---|---|
| tiled to linear | 8.4-9.6 | 0.34 |
| linear to tiled | 12.7-13.7 | 0.51 |

`row_transfers_match_the_per_pixel_code` compares memory after 1500 random
transfers. Everything else keeps the per-pixel code. Tiled-to-tiled copies
(`pipe.rs`) do too: they were not in the profile.

## Copies between tiled buffers, and the X server's text (2027-01-01)

Status: current. Apple M2 Pro.

The sentence above was true of an OpenGL video program and not of the desktop.
A recording of an `xterm` scrolling, a window dragged and an Icon Catalog page
(`re rec`, 5 M register writes) holds:

| What IRIX sends | Count | Size |
|---|---|---|
| Pixel-pipe copy, screen to screen, DrawMode `0x200208`: the logic op enabled (GXcopy) and byte lane 0 only, the 8-bit visual in the low byte of each 32-bit pixel | 61 | 23.6 M pixels |
| MTE fill, mode 0, byte mask `0x11111111` | 680 | 446 M bytes |
| MTE stippled span, mode `0x600` (32-bit pixels), byte mask `0x11111111`: a row of a glyph | 1.61 M | 146 M bytes |
| MTE fill, mode `0x200` | 17,179 | 146 M bytes |

No MTE copy at all. The copies went through `banded_copy`'s closures: two tile
lookups, a clip test and `put` (DrawMode read, logic op, lane merge) a pixel,
45 % of the engine's thread while the `xterm` scrolled, with the interface
buffer a quarter full behind it.

- `runs.rs` `word_copy`, `read_tiled_row`, `merge_tiled_row`, `Merge`: a copy
  between tiled buffers of 32-bit pixels, neither narrower than its word and
  not blended, goes a tile's row at a time. The logic op, the plane mask and
  the lanes are the same for every word of a 32-bit buffer (a pixel is a word,
  so lane bit n is byte n of each), which makes them one mask and one
  expression: `old ^ ((old ^ f(src, old)) & keep)`. GL copies
  (`glCopyPixels`) keep the per-pixel code.
- `mte.rs`: a stippled span of whole 32-bit pixels under a byte mask that is
  the same in every word writes words (`RamWindow::fill_words_where`), the
  stipple bit taken once a pixel. Ragged spans and uneven masks keep the
  per-byte code.

`tiled_copy_speed` (ignored bench), ns a pixel, a 512 x 240 scroll:

| | per pixel | rows |
|---|---|---|
| low byte, GXcopy (what IRIX sends) | 17.6 | 0.42 |
| whole pixel, no logic op | 13.5 | 0.32 |
| low byte, xor | 17.5 | 1.29 |

`tiled_copies_by_rows_match_the_per_pixel_code` and
`stippled_spans_by_words_match_the_per_byte_code` compare memory after 600 and
800 random cases with the row paths on and off (`runs::ENABLED`; the tests that
switch it hold `runs::SWITCHING`, since every engine in the process reads it).

In the guest (IRIX 6.5.30, R5000, the desktop of `guest`): `xterm` scrolling
24,000 lines 1.32 s to 0.69-0.78 s; the engine's thread 78 % to 37 % of a core
in a longer scroll, its buffer empty. What is left on that thread is the MTE's
own loop (15 %) and the masked fills (5 %); the guest's CPU thread is the limit
now.
