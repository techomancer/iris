# Howto: compare the emulated O2's GL against the real one

Status: howto, 2026-12-03.

The real O2 is 192.168.86.5. Telnet as root works without a password, and
MIPSpro and X are running there.

**Moving files to it.** It mounts the NAS NFS export
`192.168.86.10:/share` (`mount -o vers=3 ... /nas`, then
`ln -s /nas/iris-o2-test /shared`). On the host the same directory is
`/mnt/files.nfs/share/iris-o2-test`.

**Commands.** In the emulator the built-in NFS share is `/shared`. Use
`tools/irix-sh.py mount-shared`: the image has a local `/shared` directory
that hides a failed mount.

```sh
# both machines, from /usr/tmp/gltest (sh irix.sh glprim lodtest xcover)
DISPLAY=:0 nohup sh imgsweep.sh /shared/img-TAG > /shared/img-TAG.log 2>&1 &
# host
test/gltest/imgsweep-compare.sh /mnt/files.nfs/share/iris-o2-test/img-real shared/img-TAG DIFFDIR
```

**What the sweep covers.** `imgsweep.sh` (about 360 glprim cases, one GL
readback each):

- texture formats, sizes, filters, wraps, envs and misc, each also with
  `GLCRMTEXUSEONCE`;
- logic ops, colour masks, primitives, alpha, blend, depth and stencil;
- visuals, pbuffers and double buffering.

`DIFFDIR` gets reference | candidate | difference images.

**Other tests.**

- `lodtest` measures level selection. Its output compares line for line.
- `cidtest.sh` covers a GL window with a grid of small windows (clip-ID
  clipping) and saves the screen with `scrsave`. Crop the window's origin
  from both machines and compare.

**Gotchas.**

- **Jobs get killed.** irix-sh kills a backgrounded job when its session
  closes too quickly. Add a `sleep 5` command after the `nohup ... &` one.
- **Too many cover windows.** About 2000 override-redirect windows stop
  glprim's window from showing on the real O2. Keep the grid to the window's
  area, as `cidtest.sh` does.
- **Speed.** The real O2 runs the sweep in about 10 minutes, the emulator
  (R10000, jitv2) in 30-60.

**Where it stood on 2026-12-04.** Colour readbacks identical to the real O2,
of 370 (stencil buffers counted separately):

| Build | Identical |
|---|---|
| before any of this work | ~110 |
| issue 951, clip-ID, stencil, BLEND, fog, smooth lines, scissor, copy, LOD, dither, wide lines | 170 |
| + points, stipple, AA lines, textured lines, fog /255, texture divider, IntfBuf.ctl | 274 |

The stencil group (37 cases, buffers included) and the fog scenes are all
identical.

Still differing grossly:

- the 3,3,2 visual (186 pixels, one 3-bit step), and 5,5,5 by one 5-bit
  step. Shaded colours dither differently from flat ones
  (`devices/o2-line-stipple-repeat-and-fog-mix.md`);
- the `_once` DECAL rgba pair, which differs on the hardware itself
  (`devices/o2-texture-mode-bit-24-picks-subtiled-texels.md`);
- one column at the min/mag switch with LINEAR mag
  (texfilt_nearest_mipmap_nearest_linear);
- glprim's first textured line: its GO precedes the driver's DQDX and
  y-slope writes, so it draws with whatever the previous context left.
  That cannot be matched deterministically.

Near-misses (one or two levels):

- blending (SRC_ALPHA/ONE_MINUS_SRC_ALPHA, DST_COLOR/ZERO): no integer
  formula on the 8-bit source fits. The engine probably blends the shaded
  colour with its fraction;
- bilinear, mipmap-linear and wrap weights, texenv rounding, textured fog.

AA lines (`aatest`, `aasweep.sh`) match the real O2 pixel for pixel, except
for lines GL clips at the window edge.

Real results: `/mnt/files.nfs/share/iris-o2-test/img-real` (and
`img-real-st` for the newer stencil cases), `aa-real` for aatest.
