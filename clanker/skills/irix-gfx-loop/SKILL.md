---
name: irix-gfx-loop
description: >-
  Debug and test emulated SGI graphics through the real IRIX stack: Newport
  (REX3, XL/XGE on Indy and Indigo2), GR2 (XZ/Extreme), IMPACT (MGRAS:
  Solid/High/Maximum) and the Octane's VPro (Odyssey V6-V12). Boot IRIS, log
  in to a desktop, build and run the
  test/gltest programs in the guest, capture board traces and recordings from
  the monitor around each run, check rendered pixels, replay captures
  offline as unit tests, and inject mouse/keyboard input. Use for any
  graphics bug, board bring-up, GL/X coverage work or graphics performance
  investigation.
---

# Graphics debugging loop (REX3, GR2, IMPACT, VPro)

The loop: put one known drawing through the guest's real graphics stack,
capture what the board saw, compare the pixels with what the drawing should
produce, fix, replay the capture offline, repeat. Guest restarts cost
minutes, so capture once and iterate on replays wherever possible.

Read first: the `irix-guest-loop` skill (booting, telnet, NFS, autologin,
shutdown), `debug.md` (every monitor command) and the board's notes in
`clanker/rex3/`, `clanker/gr2/`, `clanker/mgras/` or `clanker/odyssey/`.

## 1. Pick the board

| Board | Config | Monitor prefix | Model |
|---|---|---|---|
| Newport (REX3) | `newport` entry (Indy, Indigo2 IP22) | `rex`, plus `vc2`, `xmap`, `cmap`, `bt445`, `disp` | register-level REX3 (`iris-ng1/src/`), optional `rex-jit` |
| GR2 XZ / Extreme | `express` entry, `model = "xz"` or `"extreme"` (Extreme on IP22 only) | `gr2`, `re3` | HQ2 command HLE + RE3 raster (`iris-gr2/src/`), optional `gr2-jit` |
| IMPACT (MGRAS) | `impact` entry, `model = "solid"`, `"high"` or `"max"` (IP28) | `mgras`, `rss` | HQ3/GE HLE + RSS raster (`iris-mgras/src/`), optional `gr4-jit` |
| O2 (CRIME RE, GBE) | `[machine] profile = "o2_ip32"` (the board is built in) | `re`, `gbe`, `crime`, `o2` | register-level engine on its own thread, memory through the tile TLBs (`iris-crime/src/`) |
| VPro V6/V8/V10/V12 (Odyssey) | `vpro` entry, `model = "v12"` and so on (Octane, IRIX 6.5.10+ with the VPro driver) | `vpro` | command-FIFO interpreter + software rasteriser on a front-end and a raster thread (`iris-odyssey/src/`); `vpro pix`, `raw`, `fbdump`, `hash` for pixels, `vpro state|tex|win|mem` for state |

On IMPACT, `[machine] profile = "indigo2_ip28"` and `cpu = "r10000"` (see
`docs/indigo2-ip28.md`). GR2 and IMPACT need one head and
`resolution = "guest"`.

Build with `developer` (monitor tooling, `gputrace`; the CPU starts paused,
`start` it), or add `--features gputrace` to a `lightning` build when speed
matters. `developer` and `lightning` cannot be combined. Add the board's JIT
feature (`rex-jit`, `gr2-jit`, `gr4-jit`, or `gpujit` for all three) to test
the compiled path. If the user has a build they use, build into your own
`--target-dir` instead of overwriting it.

## 2. Bring up a desktop

1. Boot and wait for telnet (`irix-guest-loop` §2).
2. Make sure autologin is armed (`irix-guest-loop` §4): GL and X clients need
   a logged-in session, not xdm's login window.
3. Wait for `4Dwm` and `toolchest` in `ps -ef`, then ~15 s more.
4. `xset s off`, or the screen saver turns every probe black after 10 min.

## 3. Build the test programs in the guest

`test/gltest` holds board-neutral GL/X programs: `glprim` (one primitive per
run, `--help` lists every option), `gltest` (scenes and `--bench`),
`pixtest`, `blendtest` (`-a` lists every cell), `glstate`, `seltest`
(selection hit records), `dettex` (detail textures; `--impact` on IMPACT,
`--fill`/`--dump` and `dettexsweep.sh` to measure a board), `rdist` (the
raster distance query), plus helpers `xgetpix` (read root-window pixels
through XGetImage), `xclick`, `xresize`, `gepeek` (IMPACT GE words and user
registers), `bdinfo` (the board-info record gfxinfo reads), `lodtest` (which
mip level or blend a board picks per texel-to-pixel ratio), `aatest` (the
coverage a board gives antialiased lines, by slope and sub-pixel offset;
`aasweep.sh`) and `xcover` (a grid of small windows over a GL window, for
many-rectangle clipping; `cidtest.sh`), `readdraw` (reads and copies
from another drawable through glXMakeCurrentReadSGI: a second window or
a pbuffer, front and back, across swap phases). `arrcopy va|ct|sh` checks vertex arrays,
copies from the frame buffer into a texture, and a texture shared by two
contexts. `vaprobe` sends 48 combinations of vertex arrays, each after a
marker colour, for a recording of the command stream. `pbprobe` draws in a
pbuffer, copies it into a texture and shows that in a window through a
second context; `pblist` tries a pbuffer of every config. `imgsweep.sh` saves one GL readback per glprim case for
comparing two machines (`imgsweep-compare.sh`; the O2 against the real one:
`clanker/testing/o2-image-sweep-against-the-real-o2.md`). `irix.sh`
builds them with MIPSpro. A real IMPACT to compare with:
`clanker/mgras/real-high-impact.md`.

```sh
mkdir -p shared/gltest && cp test/gltest/* shared/gltest/
tools/irix-sh.py run 'mkdir -p /tmp/gltest && cp /shared/gltest/* /tmp/gltest/' \
                     'cd /tmp/gltest && sh irix.sh glprim xgetpix 2>&1'
```

`/tmp` is emptied at boot: redo this every boot.

## 4. One test case

### GR2 and IMPACT: `tools/glprim-case.py`

```sh
tools/glprim-case.py CASE [--probe gx,gy[=rrggbb]]... [--notrace] -- <glprim options>
```

It detects the board from the monitor (`--board gr2|mgras` overrides),
starts the board trace, runs glprim, reads its real window origin, probes
pixels in GL window coordinates with `<board> pix`, dumps the framebuffer,
crops the window to `$GLPRIM_OUT/CASE.png`, stops the trace and exits with
the number of failed probes. It talks to the monitor on 127.0.0.1:8888
directly and works alongside the MCP server.

### By hand (any board)

```
<board> trace /tmp/case.log all                  # gr2 / mgras / rex / vpro (gputrace builds)
tools/irix-sh.py run 'cd /tmp/gltest && ./glprim <options> --hold 4000'
<board> pix <x> <y>                              # gr2 / mgras: one display pixel, decoded
<board> fbdump /tmp/case                         # planes + composed screen as PNG
<board> trace off
```

Run the captures while `--hold` keeps the window up (background the guest
command with `&` if you need to sample during the hold). On every board,
`screen pix <x> <y>` reads one composed display pixel and `screen shot
<file.png> [x y w h]` saves the composed screen (or a crop); Newport has no
`rex pix`, so use these there. The MCP `screenshot` tool returns the image
directly.

glprim prints its **real window origin** (`window origin OX,OY size WxH`);
the window manager moves windows. GL window pixel (gx, gy) is display pixel
`(OX + gx, OY + H - 1 - gy)`.

Default geometry: the unit square scaled to the viewport (glOrtho 0..w,
0..h); triangle (0.2w,0.2h) red, (0.8w,0.2h) green, (0.5w,0.8h) blue. Flat
shading uses the provoking vertex (the last vertex for
triangles/strips/fans/quads, the FIRST for GL_POLYGON). Default clear is
pink (1, 0.5, 0.75) = `ff80bf`.

## 5. Verify

- Compute expected values from the GL spec: pixel centres at +0.5, the
  top-left-style fill rule, flat = provoking vertex colour, smooth =
  barycentric interpolation (allow ±2 per channel). Check the interior, the
  first pixel in and out on each edge, and one pixel just outside the window,
  which must be untouched.
- IMPACT's scanout applies the DAC gamma (SGI default 1.7): mid-level
  colours read back brighter than on GR2 (the pink clear reads `ffaad7`).
  Probe saturated colours, or compare raw values with glprim
  `--read ... --check`.
- IMPACT: glprim picks the deepest visual by default (12,12,12), which the
  raster JIT leaves to the interpreter. Use `--visual 8,8,8,8` to exercise
  the JIT.
- Read `fbdump` PNGs with your image viewer tool; compare against a known
  good dump rather than by eye where you can.

Change one option at a time. A useful order: clear only (`-p none`), flat
triangle, `--smooth`, `--mono`, every `-p` primitive, `--vtx
2f/4f/2i/3i/2s/3d`, `--color 4f/3ub/4ub/once`, `--viewport`, `--scissor`,
`--cull`/`--cw`, `--polymode`, `--persp`, `--depth`, `--db`. `--scene
depth|stencil|alphatest|blend` draws small multi-primitive scenes with known
images (see `draw_scene` in glprim.c).

## 6. Reading traces

- **REX3**: `rex trace FILE [gfifo,cpu|all]` logs register writes as the
  GFIFO consumer sees them, decoded. `rex status` dumps the drawing
  registers; `rex jit list` shows compiled shaders and failures.
- **GR2**: `HQ exec` lines are the HLE's view: `VERTEX (...) -> window
  (...)`, `GL triangle ...`, `GL_CLEAR ... rect`. Unknown tokens show as
  `tokNNN` / `(N words, not implemented)` with their modifier bits decoded.
- **O2**: `re trace FILE [re,cpu,gbe,crime,irq|all]` shares one file between
  the engine, GBE and CRIME. `RE` lines are interface buffer entries; a start
  decodes the whole primitive (vertices, offset, draw mode, buffer mode, colour).
  `o2 pixel X Y` decodes a pixel on screen (raw word, DID, WID, type, gamma).
  Headless boots take the serial console (no keyboard), so X never starts: run
  with a window or VNC for desktop work.
- **IMPACT**: `mgras trace FILE hq,rss,cpu,tex`; `rss regs` decodes the IR
  and shows each raster engine's backlog; `mgras stats` counts commands and
  DMAs; `locks` shows who holds what if the board seems stuck.
- **VPro**: `vpro trace FILE [fifo,draw,cpu,dma|all]`. `FIFO` lines are the
  command words as the parser completes them, named (`DEST_SELECT`,
  `VERTEX_3F`, `PROG class 0x27`, `unmodelled word ...`) with their operands
  as words and as floats where the word carries floats; `DRAW` lines are the
  assembled primitives sent to the raster unit (`draw TRIANGLES n=3 ctx=1
  textured depth queued cost 96`) and the clears; `CPU` lines are the
  register accesses with polls collapsed (`(x218)`); `DMA` lines the
  descriptors. `vpro state|tex|win` give the state the lines were applied
  to; `vpro tex` shows the texture registers and what the next draw latches
  from them (level addresses, LOD clamps).

New hardware facts for GR2/IMPACT belong in the board headers if you have
the local, unpublished `ignore/gr2` or `ignore/gr4` trees (ask the user);
emulator behaviour and gotchas go in `clanker/<board>/`.

## 7. Capture once, replay offline

| Board | Capture | Replay as a unit test |
|---|---|---|
| REX3 | `rex rec FILE` ... `rex rec off` (`rex rec mark` adds a checkpoint) | `IRIS_REX_REPLAY=FILE cargo test -p iris-ng1 --lib --features gputrace rex3_replay_file -- --ignored --nocapture` (`IRIS_REX_REPLAY_ENGINE=interp\|jit\|resident`, the last with `--features wgpu,gputrace` for the GPU raster; `IRIS_REX_REPLAY_NOCHECK`; record on the CPU raster) |
| GR2 | `gr2 trace` of the case, cut to the HQ2 FIFO writes from the window setup (`0x1e5`) to the `GL_FINISH` after the draw | `IRIS_GR2_REPLAY=FILE cargo test --release -p iris-gr2 --lib gr2_replay_file -- --ignored` (`IRIS_GR2_REPLAY_OUT`); pinned cases use `replay_trace()` in `iris-gr2/src/hq2_tests.rs` |
| O2 | `re rec FILE` ... `re rec off` (registers and engine writes; textures and pixmaps come from `o2 peek` and `IRIS_CRIME_REPLAY_PRELOAD`) | `IRIS_CRIME_REPLAY=FILE IRIS_CRIME_REPLAY_PNG=out.png cargo test --release -p iris-crime --lib replay_a_recorded_trace -- --ignored --nocapture` (`IRIS_CRIME_REPLAY_HALF=lo\|hi` for a double-pix window; the replay has 256 MB, so tiles above that in a larger guest draw nothing) |
| IMPACT | `mgras rec FILE` ... `mgras rec off` | `IRIS_MGRAS_REPLAY=FILE cargo test --release -p iris-mgras --lib --features gr4-jit mgras_replay_file -- --nocapture` (`IRIS_MGRAS_REPLAY_BOARD=high\|max`, `IRIS_MGRAS_REPLAY_NOCHECK=1`) |
| VPro | `vpro rec FILE` ... `vpro rec off` (`vpro rec mark` adds a checkpoint; `--startup "vpro rec FILE"` from power-on for one that reproduces the screen) | `IRIS_VPRO_REPLAY=FILE cargo test --release -p iris-odyssey --lib golden::replay -- --nocapture` (`IRIS_VPRO_REPLAY_OUT=out.png`; a mid-session recording replays deterministically but its marks are informational, see `iris-odyssey/src/testdata/README.md`) |

`tools/rex3-rec.py` and `tools/mgras-rec.py` inspect and slice recordings.
Small captures that pin a fix go in the board's `testdata/` as regression
tests. Record the commit a capture was made at: a recording made before a
fix can stop matching after it. For REX3 use the independently generated,
redistributable corpus described in `iris-ng1/src/testdata/README.md`; private
captures and derived pixels must not be copied there.

Guest-side benchmarks lie when the board is the bottleneck: board-bound
runs slow the guest clock (`clanker/mgras/guest-gl-benchmarks-miss-board-time.md`).
Time replays on the host instead.

## 8. Driving input

- **Monitor, any machine and board**: `ptr click <x> <y> [left|middle|right]
  [count]`, `ptr move`, `ptr drag`, `ptr down|up`, `key <chord>` (`Return`,
  `ctrl+c`, `F1`), `key type <text>`, `screen wait [quiet_ms]` (until the
  screen settles), `screen info` (where the pointer is, whether the guest
  has enabled the mouse). Coordinates are screen pixels. `ptr` steers the
  relative PS/2 mouse by reading back the hardware cursor, so X's
  acceleration does not matter; the first move pins the pointer in the
  top-left corner once to learn the cursor's hotspot. MCP: `click`, `drag`,
  `type_text`, `press_key`, `wait_screen`.
- Windows on the IRIX desktop take keyboard focus on a click, not when the
  pointer enters them: click into a winterm before `key type`.
- `ptr` errors with "the hardware cursor is off" before X is up, and "the
  guest is not reading the mouse" while it is busy (desktop start-up):
  `screen wait`, then retry.
- Raw PS/2 is still there: `ps2 mouse <dx> <dy> [buttons]`, `ps2 type`.
- **VNC**: start iris with `--vnc` to watch or drive the guest from a VNC
  viewer; `tools/vnc-check.py shot|watch|click|key` exercises the server
  from scripts.
- **In the guest, XTest**: `xclick NAME [BUTTON [X Y]]` or `xclick NAME key
  KEYSYM` clicks at exact window coordinates in the first window whose name
  starts with NAME; `xresize NAME W1 H1 W2 H2 [COUNT] [DELAY_MS]` resizes
  repeatedly. Build them with `sh irix.sh xclick xresize`.

Demos live in `/usr/demos/General_Demos/<name>/<name>`. Some wait for input
(`ideas` sits on its title screen until clicked). Their sources were
published on opengl.org: read them before guessing what a demo sends. Test
demos one at a time.

## 9. Gotchas

- GL state lives per context; a trace that starts mid-session has no context
  switch for the running client.
- A GR2 client spinning on `version` bit 0 waits for a FIN3 (Finish) we did
  not answer; bit 1 is FIN2 (kernel context switch). See `clanker/gr2/`.
- GR2 window clipping arrives as `0x1E5` only when switching into a context
  whose clip changed: start the trace before moving the covering window.
- Several GL clients share IMPACT texture memory through the texture
  manager's page saves and restores; a bug there damages every client.
- Board-specific notes: `clanker/rex3/`, `clanker/gr2/`, `clanker/mgras/`.
  Check them before re-deriving anything.
