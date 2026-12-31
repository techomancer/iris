# A DMA image write runs from Y1 of its box to Y2

Status: rule, 2026-12-31. IRIX 6.5.30, V12, traced and tested in the guest.

**Symptom.** `videoin` showed its picture upside down, from either video board,
with the captured frame in memory the right way up. Any `glDrawPixels` under
`glPixelZoom(1, -1)` big enough to go by DMA was mirrored in place. In a window with
depth and stencil planes the ones at zoom 1, 1 were.

**What the library sends.** The image box, `GL_BEGIN 0xa`, then one transfer a
strip (dest `0x30000010`). Bit 27 of word 7 (`DRAW_TRANSFORM`) selects the transform
path. It says nothing about the direction:

| Image | Word 4 | Word 7 | Box y |
|---|---|---|---|
| colour, zoom 1, 1 | `0x80035000` | `0x7201016c` | none sent |
| colour, zoom 1, -1 | `0x80035000` | `0x7a01016c` | 140 to 300 |
| colour, zoom 1, 1, window with depth and stencil | `0x82233000` | `0x7a01004c` | 308 to 148 |
| the same with a red scale or bias | `0x82233000` | `0x7a01004c` | 308 to 148 |
| the same at zoom 1, -1 | `0x82233000` | `0x7a01004c` | 148 to 308 |
| `dmplay`, 480 rows | `0x82233000` | `0x7a01004c` | 0 to 480 |
| depth, zoom 1, 1 (a box for each strip) | `0x80033000` | `0x7a010080` | 308 to 244 |
| depth, zoom 1, -1 | `0x80033000` | `0x7a010080` | 148 to 212 |

So the first row goes to Y1 and the last to Y2, in window rows counted from the top
(INFERRED from the pictures). The strips are placed as for a bottom-up image either
way: the first strip, with the first rows, is at the box's far end. Where Y1 < Y2, row
r of a strip at y goes to `y1 + y2 - y - h + r`.

**Traps.**
- `GL_BEGIN` clears `image.y1`/`y2`; the box came before it. Use `box_words`.
- `dmplay`'s frames had a rule of their own (word 4 `0x82233000`, code `0x4c`: always
  down). Every image to a window with depth and stencil has that form.
- A zoom other than 1 or -1 does not come here: the library uploads the image off
  screen and draws it as a texture.

**Tests.** `an_image_write_runs_the_way_its_box_does`,
`a_depth_image_by_dma_runs_the_way_its_boxes_do`.
