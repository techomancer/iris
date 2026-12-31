# The image header's first-burst count of 15 means fifteen

**Symptom** (Octane, V12, CPU and GPU raster alike): Motif slider handles were
drawn as diagonal scraps. Any X picture whose row is 15 bytes past a multiple
of 16 (31, 47, ...) leaned one pixel to the right a row.

**Cause.** Bits 23:20 of the `0x4570` header count the pixels in the group's
first burst. The model read 15 as 16, so it painted the row's pad byte and
every later row began a pixel late.

**Rule.** The count is literal; 0 is the full burst of 16. Traced from the X
server: rows of 31 and 47 bytes send `0x0ff31041`, rows of 32 send
`0x0f001041`, and the other widths send their remainder.

Both raster units share the command decoder, so comparing one with the other
does not show this. A recording must start at power-on
(`--startup "vpro rec <file>"`) for the replay to draw the screen.

Test: `a_row_of_thirty_one_bytes_skips_its_pad_byte`.
