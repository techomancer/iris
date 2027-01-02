# A frame can catch X between an erase and its redraw

Status: measured 2026-12-30/31. Holding the frame was tried and does not help; not fixed. Octane, V12, IRIX 6.5.

**Symptom.** While a winterm scrolls, single frames show one blank text row in
the middle of the window. The rows above have moved and those below have not:
the frame is mid-repaint, no text is lost. Fits a user's report of brief
glitches in winterm and button text; button text itself was not caught.

**Measured** (30 s of scrolling text, frames with a blank row / frames seen):

| CPU | GPU raster | CPU raster |
| --- | --- | --- |
| 2 x R14000 | 1 / 1715 | 10 / 666 |
| 1 x R12000 | 9 / 1733 | 1 / 610 |

One run each: neither the CPU model nor the raster unit decides it.

**Tried, no help.** Before composing, wait until the command FIFO and the
raster queue are empty and no store has come for a while, up to a limit (one
boot, 1 x R12000, GPU raster, settings alternated every 20 s):

| Quiet / limit | Bad / frames |
| --- | --- |
| no wait | 8 / 3238 |
| 0.3 ms / 4 ms | 21 / 3238 |
| 1 ms / 8 ms | 11 / 3218 |

The limit was reached in about 1 % of frames, so the board was idle in most
bad frames: they are not caught in the middle of a burst of drawing. One gap
lasted 10 frames.

**Cause (inferred, not proven).** The row differs from gap to gap, the rows
above it have scrolled and those below have not, and the text stands still
while it lasts. That fits winterm moving its lines piece by piece and losing
the processor part way, which a real machine would show too. To prove it,
record the command stream and the guest's scheduling across one gap.

**Rule.** Do not add a display hold for this. One long enough to hide a gap
(over 100 ms) would lag everything on the screen.

## Update, 2026-12-31: the display waits for a pause (`Scan::settle`)

Supersedes "do not add a display hold" above, which was measured on scrolling
text with one CPU only.

- winterm wipes its rows and draws them again; X gets the pieces 8 to 14 ms
  apart, so a half-finished state can really be in board memory at a retrace.
- Before composing, the refresh thread waits until the FIFO and raster are
  empty and no store came for 400 us, for half a refresh at most; not after a
  swap, nor when nothing was drawn since the last frame.
- Wipe-and-redraw test (`blink`, 2xR14000, GPU raster), bad frames of all:
  no wait 7/2160 and 8/2159; 200 us/4 ms 3/2159 and 2/2160; 400 us/8 ms
  11/2140 and 0/2140 (that last run changed only 12 frames, so it says
  little); the finished version 2/3461. Rarer, not gone. Few events and noisy.
- One CPU, scrolling: no gain (8/3238 without, 21/3238 and 11/3218 with).
- The frame rate of an OpenGL program that draws all the time did not change measurably.
