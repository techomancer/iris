# O2: stencil op numbering, and 5,5,5 and 3,3,2 visuals in 32-bit words

Status: rule, 2026-12-03 (real-O2 image sweep).

## Stencil

- **Op numbering.** Stencil.mode ops are libGLcore's numbering
  (`__glCrmPassStencilMode`): KEEP 0, ZERO 1, REPLACE 2, INCR 3, DECR 4,
  INVERT 5. The model had read 3 as REPLACE, because mirrors' floor mark
  (ALWAYS, ref 1, op 3) into a cleared buffer gives the same result. Real
  REPLACEs (2) were dropped, so glprim's stencil scene drew nothing.
- **The compare** is GL's: `(ref & mask) FUNC (stored & mask)`. It had been
  stored against ref.

## Narrow visuals

IRIX's GL draws its 5,5,5 and 3,3,2 visuals into 32-bit words:

- **BufMode `0x224`** is RGBA, 16-bit pixel, not double-pix: A1R5G5B5 in the
  low half (bit 0 picks the high one). The window clear is an MTE clear with
  byte mask `0x33333333`.
- **BufMode `0x210`** is RGB, 8-bit pixel: RG3B2 in the low byte. The real O2
  dithers it everywhere, its clear rectangle included (4x4 ordered dither to
  3/3/2 bits, `dither_to`).

`CrimeRe::narrow` classifies the BufMode. Rectangles, triangles, GL lines and
transfers (`convert`, `put_px`) store only the half or byte. Before this, a
5,5,5 readback returned the other half's bytes, which showed as the screen
behind the window.
