# O2: line stipple repeats and carries on; fog mixes by /255

Status: rule, real O2 sweep 2026-12-04.

**Line stipple** (Stipple.mode, spec table 7-12: index 28:24, maxIndex
20:16, repeatCnt 15:8, maxRepeat 7:0):

- Each pattern bit (bit 31 first) holds for maxRepeat + 1 pixels; the index
  wraps after maxIndex.
- The driver loads glLineStipple's factor - 1 into maxRepeat and the 16-bit
  pattern, bit-reversed, into both halves of the pattern.
- It loads the mode once per strip. The engine leaves index and count where
  the line stopped, so the next segment carries on. `pixel_pipe` writes them
  back (`LineStipple`, `line_stipple_repeats_and_carries_on`).

**Fog.** result = Fc + f8 (C - Fc) / 255, truncated, f8 = clamp(f >> 12,
0, 255). The real O2's white-to-green fog ramp reads back f8 in every
column. The earlier `>> 8` with a step past 128 was one low in half of them.

**Dither inputs (open).** A shaded colour now enters dithering with its
stepped fraction (4 bits below the 8). That cut the 5,5,5 triangle's
differences from 330 pixels to 248 and the 3,3,2 one's from 267 to 186, but
it is not the rule:

- On glprim's 5,5,5 quadrants ramp (dR/dx 0x4e76, start -2.452 at
  x 4163), no single formula floor(s v + t M + b) fits every pixel, with v
  exact, truncated or in sixteenths.
- Fitted per screen position, the offsets that fit are not the flat-colour
  matrix. Positions (0,0) and (0,2) behave alike, and so do (3,1) and (3,2).
  Shaded fragments seem to dither with another matrix or phase than flat
  ones.

Next step: shaded ramps at known window phases on the real O2, read back as
in `o2-dither-matrix-measured.md`.
