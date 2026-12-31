# Wide VPro modes: check the scan-out against X's and GL's own readbacks

Status: measure, 2026-12-31 (branch hires / PR #782, Tezro V12, IRIX 6.5.30).

The formats in `data/vfs/` compile with the guest's `vfc` and run: 2560x1440
and 2560x1600 desktops come up with `setmon -x` and an X restart. 2560x2048
does not: `setmon -x` writes `/var/X11/Xvc/Odyssey0_TimingTable`, X restarts
at the previous size, nothing in SYSLOG or xdm-errors. Unexplained (frame
buffer allocation for the default visuals is a guess).

## Method (no reference images needed)

- `/usr/sbin/gamma 1.0` in the guest first, so `screen shot` pixels equal the
  raw values X and GL read back. With the default gamma, xwd's (0,44,192) is
  the screen's (0,90,216): every pixel "differs".
- X: `xwd -root` over NFS, `xwdtopnm` on the host, compare with `screen shot`.
- GL: `glprim --fullscreen` (override-redirect window covering the root at
  0,0) with `--read front --readout PREFIX`: the `.ppm` is top row first, so it
  lines up with the screen shot taken during `--hold`. The only difference
  should be the 16x16 pointer block.
- Past 2048: the default geometry stays left of x 2048. Draw the scene with
  `--viewport 0,0,1280,1440` and `--viewport 1280,0,1280,1440`; the right half
  must equal the left half shifted by 1280.

Results, CPU raster and `raster = "wgpu"` (`gpu_present = "readback"`,
headless): smooth, double-buffered, 8,8,8,8, depth and mipmapped texture
scenes all match pixel for pixel; the two engines give the same readback
sums. `xsetroot -bitmap granite` matches the bitmap over the whole 2560x1440.

## Not bugs

- A speckled teal/grey desktop: root's `.Sgiresources` sets
  `4DWm*Desk 1.backgroundDescription: -bitmap .../granite -bg #555555
  -fg #388e8e`, a 256x256 bitmap. Whether 4Dwm applies it varies by session
  (some sessions keep xdm's blue root); the tile is exact when it does.
- An all-black screen with the pointer showing after ~10 idle minutes: the X
  saver blanking (`prefer blanking: yes`). `xset s off` does not end an active
  blank; `xset s reset` does. The pointer stays visible on our screen while
  blanked; whether real hardware hides it is not checked.

## Seen once, open

A Tezro booted with the NVRAM and flash a previous clean shutdown had saved
(scratch copies) hung in the PROM before the maintenance menu, both CPUs
looping around 0x1fc6b7xx; fresh copies of the originals booted.
