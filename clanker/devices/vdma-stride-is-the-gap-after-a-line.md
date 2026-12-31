# A VDMA stride is the gap after a line, so only 0 means contiguous

`GIO_STRIDE` is added to the address the line *ended* at, not to the one it
started at (`docs/datasheets/indy/vdma.pdf`, GIO STRIDE: "Zero stride means that
the lines are contiguous in memory"). A stride equal to the line width is every
other line: a part exactly half as wide as its image.

## Symptom

`XShmPutImage` of a part half as wide as the image showed every second row from
the other half of the image, stretched to twice its height. Every other width was
right, and so was `XPutImage`. On a readback of that shape the engine wrote the
lines without gaps, over memory outside the rectangle.

## Cause

`VdmaJob::flat_run` took `stride == line_width` for "no gaps", as if the stride
were the distance between line starts, and sent the block to the flat qword path.
Three unit tests built "contiguous" jobs the same way, so they asked for the bug.

## Rule

- Contiguous lines are `stride: 0`, in the gate and in tests.
- The engine comparisons that call `dma_lines_bulk` directly cannot see a wrong
  choice of path. Test a shape through `dma_dispatch` against
  `dma_generic_bytes`, as
  `upload_with_a_stride_equal_to_the_line_width` does.
