# O2: GL points take FG and the floor of their position

Status: rule, real O2 sweep 2026-12-04.

- libGLcore puts a point's colour in FG (with SHADE still set in DrawMode
  and the shade starts at zero), and the real O2 draws the FG colour. The
  model had taken the shade starts, which drew every glprim point the same
  colour (the stale start).
- A size-1 point covers the pixel its coordinates fall in: GL_V0 4191.984
  is row 4191 (window row 95, GL row 32). Line ends round, points floor.
- Wide and antialiased points are the driver's. Wide points are
  rectangles (primitive 0x03020000). Antialiased points are one point per
  pixel with the coverage in FG's alpha and BLEND set (no SHADE). Those must
  blend, so any GL point with SHADE, depth or BLEND goes through `gl_line`
  (`a_blended_gl_point_uses_fg_s_alpha`).

`a_shaded_gl_point_takes_fg` and `a_gl_point_floors_its_position` pin it.
The old test claimed bz needed the shade colour, and nothing measured backed
that. If bz's world goes black, look at why FG is stale (the driver skips
the FG write when the colour has not changed).
