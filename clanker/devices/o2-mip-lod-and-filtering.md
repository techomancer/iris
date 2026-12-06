# O2: level of detail from rho in 1/512 texel; 4-bit bilinear weights

Status: rule, measured on the real O2 2026-12-03 and 2026-12-05. It
supersedes "the level of detail has 4 fraction bits, truncated". Open:
glprim's `tex` scene blends one sixteenth lower than the rule.

**How it was measured.** `test/gltest/lodtest.c` draws a 64x64 map whose
level n is solid grey (255 >> n), on orthographic quads with a known
texel-to-pixel ratio rho, and reads back the centre pixel. Options:

- `--steps 64`: 64 ratios an octave;
- `--other R`: the second axis held at R;
- `--offset D`: the texture coordinates moved by D;
- `--dither`.

Real results are on the NAS relay (`lod*-real*.txt`, `lodo-real/`).

**Level of detail** (`CrimeRe::tex_lod`, `Texture::sample`), in sixteenths:

- **rho** is taken in 1/512 texel, truncated (rho9), and is the larger
  axis. A second axis held at 0.5 to 2 changes nothing until it is the
  larger. Neither the size of the coordinates nor dithering moves it.
- **The octave** e is rho9's top bit less 9.
- **The sixteenths** within the octave are (rho9 + 31) >> (5 + e), less 16.
  That is rho moved up by 31/32 of a 1/2^e step, then cut. The fraction is
  not log2's:
  - 1.0109 texels a pixel is already 1/16, but 2.0218 is still exactly
    level 1;
  - 1.4142 is 7/16 where log2 gives 8/16;
  - 1.9571 is a whole level.

  A per-octave fit of floor(16 rho / 2^e + d) gave d in [0.952, 0.972),
  [0.474, 0.502), [0.232, 0.251) and [0.114, 0.126) for e = 0 to 3.
- **Magnification** when rho is at most 1.
- **NEAREST levels** switch at (lod + 8) / 16. Level 1 first appears at
  1.4768 (8/16 by this rule); at 5.9 the real O2 still shows level 2.
- **MIPMAP_LINEAR** blends the levels either side by the sixteenths:
  255, 247, 239 ... from a 255 level towards a 127 one.

Against every real lodtest file this matches:

- 387 of 387 lines for each `*_MIPMAP_NEAREST`;
- 385 of 387 for each `*_MIPMAP_LINEAR`;
- 1525 of 1539 for the 64-step run.

The misses are one level at rho above 40, between the 7 and 3 levels.

The earlier rule, log2 truncated to sixteenths with a 1/256 fudge, matched
the 2^(n/16) ratios of a 16-step run only. It went wrong in between, and
above rho 2.

**Filtering** (`Texture::sample_level`; `re texbits` and `re texenv` vary
these for comparison):

- **Bilinear weights** keep 4 bits of the sample point's fraction. With 4,
  all 26 texwrap cases match the real O2; with 5 to 8, only 12 do.
- **A filtered texel** is cut to 8 bits, truncated, before the texture env.
  Rounding was one level high on every pixel of the LINEAR cases (texfilt
  18 of 48 identical, 30 truncated). Truncating each level before the mip
  blend gives the same.
- **The texture env's** divisions by 255 round. Truncating them changed no
  case.
- **Nearest** takes the texel the coordinate falls in (floor). The old
  `f64` `round(u - 0.5)` picked the one below at exact boundaries with
  negative coordinates.

**Open.** glprim's `tex` scene with `--texsize 64` has rho 1.4286 on its
quad (ds/dx from the registers: 365.74 in 1.14 for 64 texels) and 2.857
on its triangle. The real O2 blends both at 6/16. lodtest at 1.4296 gives
7/16, as the rule does (rho9 731 gives 7). Neither the texture mode, the format, the
coordinates' size, the second axis nor dithering explains it. The
remaining differences are sub-pixel vertex positions and the window. All
MIPMAP_LINEAR sweep cases (and texenv's texmod scene) differ by this.
