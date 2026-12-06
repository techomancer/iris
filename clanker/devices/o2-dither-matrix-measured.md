# O2: the engine's dither matrix and arithmetic, measured

Status: rule, measured on the real O2 2026-12-03.

**Rule** (`CrimeRe::dither_to`):
`level = floor(v * (2^n - 1) / 255 + M[y & 3][x & 3] / 16)`, with x, y in
screen pixels and

```
 1  9  5 13
11  3 15  7
 4 12  0  8
14  6 10  2
```

- **v** is the channel in 8-bit units with its fraction. A shaded colour
  enters at its stepped value. A flat FG colour enters at c + 1/2.
- **It is not IRIX's software matrix.** That one is
  `[[0,8,2,10],[12,4,14,6],[3,11,1,9],[15,7,13,5]]`, and the model used it
  until now, with `(c + m/2) >> 3` for 5 bits.

**How it was measured.**

- **3,3,2 clears.** Clear a 16x16 window to green c/255 for c = 0..37 and
  note the first c at which each pixel of a 4x4 cell reaches level 1. All 16
  thresholds differ and rank the matrix. Pairs (x, y) and (x+2, y+2) differ by
  one, as in any Bayer matrix.
- **5,5,5 quads.** Flat-coloured quads of green c + 0.25 for c = 0..9 into a
  32x32 window. All 16 first-c values match the formula with v = c + 0.25.
- **The half step.** The 3,3,2 clear of (255, 128, 191) puts B's level 3 on
  4 of 16 pixels. That needs v = 191.5, which is how a flat FG colour gets its
  half step.

Window origins were multiples of 32, so window and screen phases agree. The
scripts were `dmat2.sh` and `dmat5.sh` (glprim `--visual`, `--clear`, `--mono
--rgb`, `--readout`) on the NAS relay; see
`clanker/testing/o2-image-sweep-against-the-real-o2.md`.

**Consequences.**

- A colour is "on the grid" when v (2^n - 1) / 255 is within 1/16 above an
  integer. FG 82 is on the grid at 5 bits, not 80.
- The desktop's dithered panels change pattern
  (`o2-icon-backdrop-crosshatch.md`).
