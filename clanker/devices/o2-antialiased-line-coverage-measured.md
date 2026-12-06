# O2: antialiased-line coverage, measured on the real O2

Status: rule, measured 2026-12-04 (test/gltest/aatest.c, aasweep.sh).

**What the driver sends.** libGLcore draws GL_LINE_SMOOTH lines in hardware
(DrawMode bit 12) with two registers the spec documents only by name:

- `Antialias.line` (0x2190): slope 31:16 and the ideal line's minor start
  15:0, both 2.14.
- `Antialias.cov` (0x2194): the first fragment's coverage 15:8 and the
  last's 7:0, in 1/64 pixel along the major axis (0x40 is whole).

The line goes from the second vertex to the first. Skip-last is set, but both
ends are drawn. Antialiased points are done in software: the driver sends
ordinary points with the coverage in FG's alpha.

**The rule** (`AA_COVERAGE` and the `aa` arm of `CrimeRe::gl_line`):

- Pixel centres are on integers, the GL coordinate minus 0.5.
- e = pixel's minor coordinate minus the ideal line's, at that major step,
  in screen coordinates (y down), whatever the line's direction.
- q = floor(16 e); k = q + 1 for q >= 0, -q - 1 for q < 0, at most 15. No
  coverage once |q| >= 16.
- Coverage = table[top 3 bits of |slope|][k], 0..255; 198 on the line.
- At the first and last fragments, coverage times the end value / 64,
  truncated. The product is truncated again when it scales the fragment's
  alpha.

The spec's "128x8 ROM" is the 8 x 16 table in `AA_COVERAGE`, read from
white lines blended (SRC_ALPHA, ZERO) onto black with dithering off. It
fits 8960 of 8960 pixels of positive-slope lines, x- and y-major. Negative
slopes fit too, except where GL clips a line at the window edge and the
driver recomputes its ends.

**Gotcha.** Cells in aatest are 16 pixels tall, so the steep slopes run into
the next row's cell. Fit only each line's first 8 pixels.
