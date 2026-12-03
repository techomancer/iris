# IRIX 4.0.5's IRIS GL reads its answers at shram 0x3C00, not 0x4022

Status: rule (2026-12-02). Implemented as `Hq2Engine::readback_shram`.

Symptom (IRIX 4.0.5H, Indigo2 XZ): gr_osview opened an empty grey window;
its bars went through matrices of NaNs (0x7FBFFFFF, the MIPS default quiet
NaN, computed by the guest). jot's `getcolor` reads came back 0.

Cause: every small GL answer (getcpos, getgpos, getcolor, the readpixels /
lrectread mailbox) is read by 4.0.5's libgl from shram word 0x3C00 after the
FIN3 spin. 5.3 and 6.5 read word 0x4022. The HLE wrote 0x4022 only, so
4.0.5 read zeros: gr_osview builds its text-placement matrix from a getcpos
of (0, 0, 0) and divides by zero.

Rule: under `ucode_405` the readback base is 0x3C00 (`READBACK_SHRAM_405`).

Also found with test/gltest/irisstep.c (one IRIS GL call family a step,
markers `cmov2i(7777, n)` = ITOF V3 0x4866 words 0x1E61, n):
- getgpos is 4.0.5 token 0x0CF (0x0CE in later numbering, between
  getorigin 0x0CD and getcolor 0x0CF): four floats, the current graphics
  position in clip coordinates (the last move / draw point).
- getmatrix needs no readback: libgl keeps the matrices and sends whole
  ones on 0x036.
- The bare token 0x05D (no V3 bit) is draw with four words, x y z w,
  divided by w. 4.0.5's curve demo sends its curve points this way (after
  0x036 matrix, 0x05B move, first point on V3 0x85D). The IRIX 5.3 GR2
  libgl does the same: curveit, crv/crvn, rcrv/rcrvn, patch and every
  rmv*/rdr* write it. libGLcore (6.5) never does. Not gated on 4.0.5.
- `rectfi(0, 0, 7, 0)` (zero height) fills nothing in the HLE; whether a
  real GR2 fills that row is not known (no hardware to compare).
