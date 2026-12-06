# O2: the texture divider drops the steppers' low 12 bits

Status: rule, real O2 sweep 2026-12-04.

**Symptom.**

- glprim's textured lines sat one texel low in t.
- Textured triangles picked the texel before the real O2's along lines of
  constant s, about 7 pixels per image across ~190 near-miss cases.

**Cause.** The driver's s/q, t/q and q starts all end in 0x800: half an
LSB of 12 extra fraction bits, added for rounding. For example, t at 1/8 of
a 32-texel map is tq 0x90000000800 over q 0x20000800. Divided as stored,
that is 3.9984 texels and floors to texel 3. The engine drops those 12 bits
of each stepper's value first, which makes it exactly 4.

**Rule.** `CrimeRe::persp_q`: divide floor(sq / 4096) by floor(q / 4096),
for triangles and lines alike. A synthetic test must give q some headroom
above 4096: the old tests used q = 1.

The sweep went from 170 to 274 identical colour readbacks of 370 with this
and the other 2026-12-04 fixes. It caused no regressions.
