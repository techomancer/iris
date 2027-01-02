# What a video effects program needs of the pipe, probed on a live guest

Status: history, 2027-01-02 (Onyx 3000, InfiniteReality3, one RM, IRIX 6.5.30,
the app's features; renderer string `IRD/S/1/256/4`). The table is the state
before; all five are fixed in the tree since (see the end).

A program that takes live video, draws effects over it into a pbuffer and
shows the result in a window needs framebuffer-to-texture copies, a pbuffer, textures shared by two contexts and a video input. The
first three and two neighbours were run as small self-checking programs:
`test/gltest`'s `glprim` and `readdraw`, built on an Octane guest (the Onyx
disk has no compiler; n32 binaries carry over), and `arrcopy`, written for
this, whose checks all pass on the Octane's V12.

| What | Result | What the pipe saw |
|---|---|---|
| A double-buffered GL window, `glprim --scene quadrants --db --read back --check` | passes | |
| `glDrawElements`, `glArrayElement` | pass | libGL sends them as plain vertices |
| `glDrawArrays` (quad, colour array, 200 triangles) | nothing drawn | 1,023 dropped words: the arrays themselves, in line as floats, each vertex's colour before its position when there is a colour array |
| `glCopyTexSubImage2D`, `glCopyTexImage2D` | texture unchanged | libGL sends token `0xfd` for both, never `0x101`; 34 dropped words for five copies. Arguments that happen to be token numbers were run as commands (`not taken 0x64`), and later `glGetError` calls answered `0xffff`: an unframed command puts the stream out of step |
| A texture made in context A, drawn in B (`glXCreateContext` with a share list) | white in B, right in A | one bind refused |
| `glXCreateGLXPbufferSGIX` | X error 11 (BadAlloc) from the server | no drawing command is sent. The server lists pbuffer fbconfigs with a maximum of 1280x1024, and `gfxinfo` reports a managed area of 1280x1024, all of it on screen; that there is no room left is my reading, not shown |
| `readdraw -v 12,12,12` (`GLX_SGI_make_current_read`, windows) | 18 of 32 | after an odd number of swaps a read of the other window's front comes from its back, and `glCopyPixels` from it takes the wrong pixels |

`readdraw` finds no 8,8,8 visual through its exact match on this board; 12,12,12
is the one to ask for. On the Octane clone the same `readdraw` fails 4 of 32
in windows and 29 with `-p`, so it is not a clean reference there either.

**How to see more.** `log kona file F` names every dropped word (they come out
as "textport expected a sync word"), `kona counters` counts them and `kona gl`
has the rest. What it does not give is the whole command with the words that
were taken for tokens: the layout of `0xfd` needs the raw stream recorded.

**Getting a desktop on this machine** took an install made elsewhere:
see [the note](../irix/a-headless-install-needs-its-graphics-files-reinstalled.md).

## After the fixes (same day)

| What | Before | After |
|---|---|---|
| `arrcopy va` (vertex arrays) | 3 of 7 | 7 of 7; `vaprobe`'s 48 combinations leave no dropped word |
| `arrcopy ct` (copies into a texture) | 0 of 5 | 5 of 5 |
| `arrcopy sh` (a share group) | 1 of 2 | 2 of 2 |
| `readdraw -v 12,12,12` | 18 of 32 | 32 of 32 |
| `readdraw -p -s` (a single-buffered pbuffer) | X error | 20 of 20 |
| `pbprobe` (pbuffer, copy to a texture, shown in a window by a sharing context) | X error | 11 of 11, on the second config it is given |

The same on an Onyx2 with an InfiniteReality2 and two RMs (IRIX 6.5.30
installed on it from the CDs; `IRL/L/2/64/4`, large pixel depth): every row
passes as above, and `pbprobe` gets its pbuffer on the first config, since at
the large depth all seven can be made. The back end has no code that depends
on the product.

What each needed, all from the guest's own stream (a temporary trace of every
command word, and of the kernel's commands with the context current):

- **Vertex arrays**: `back/gl/arrays.rs` has the wire format. Two families:
  the table and loop tokens (0x180 to 0x1a3), and packed vertex tokens (0x1ab,
  0x1af between 0x1b7 and 0x1cf) for three floats alone or with two of
  texture coordinate.
- **Copies**: token 0xfd, seventeen words, for the whole-image and the
  sub-image call alike.
- **Share groups**: nothing tells the pipe of one. The kernel places the first
  context's texture region (`PIPE_MEMORY_RESERVE`, class 3) again at each of
  its activations and places none for the second, which binds the first one's
  addresses.
- **Read drawable**: the kernel sends `WINDOW_CLIP_SETUP`,
  `WINDOW_READ_CLIP_SET_UP` (the read drawable's origin) and
  `DISPLAY_BANK_SET_UP` (the window's shown buffer, the read drawable's) as
  one group after every change. The model had taken the second for a move of
  the window. The first word of the third corrects a shown buffer the display
  tables had stale for a reused display ID: without it a new window at the
  place of an old one read the old one's picture.
- **Pbuffers**: the X server sends the pipe nothing when it refuses one. The
  pipe said "small pixel depth" while holding a medium one; told the truth,
  the server makes pbuffers. `pblist` shows which configs: with one RM, 5 of
  the 7 with 8-bit colour and depth, not the first (12-bit, single, with an
  accumulation buffer). A program that takes only the first config it is given
  still gets none.

Not done: the ten packed vertex forms that were not seen, colour-index and
edge-flag arrays beyond taking their words, 1D copies, and a double-buffered
pbuffer's swaps (`readdraw -p`: 12 of 32; the Octane's V12 passes 3).
The recorded-stream tests (ignored, 18) need recordings that are not here and
were not run.

