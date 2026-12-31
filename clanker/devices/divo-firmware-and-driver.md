# DIVO: the message mask names what the driver wants, and video off keeps the queue

`src/dev/divo.rs` plays the board's firmware for IRIX's `divo` driver. No manual;
everything is from the driver's and firmware's object code.

## What cost time

- **The interrupt mask is a set of wanted messages, not of blocked ones.** The
  firmware sends a message if its bit is in the driver's mask or in a fixed one,
  0xef038882 (ends of transfers, answers to commands). Read the other way round,
  no TRANSFERRED arrives and a capture waits for ever.
- **Video off is not abort.** For a counted transfer the driver turns video off as
  soon as it has handed over the last image, then waits for each queued one. Only
  command 0x26 drops the queue.
- **The first two starts burn the flash**, one pipe each, and `videod` gives up on
  the board both times. Keep the `flash` file; from the third start `DIVO_0` is
  there. Restarting `videod` alone counts as a start.
- **Only the low 16 bits of a control count.** The driver leaves its stack in the
  rest: capture type came as 0x0fb50001 on one boot and 1 on another.
- **The driver gives the lines of one field even for frames** (capture type 1): the
  image has twice as many.
- "packer file doesn't exist!": the 6.5.30 package is an update without the 8-bit
  `.pb`/`.ub` layout files, `rpc_in.mcs` and the ioconfig line.
  `tools/irix/divo/setup.sh` makes them; its layouts hold "IRIS" and a number
  that `divo_image.rs` knows. The 64-byte header matters to `vlGetTransferSize`:
  242_8 is 2 pixels in 1 word ("transfer size doesn't match format" otherwise).
- If `DIVO_0` is missing, `divo_vidtomem` quietly uses Personal Video and fails with
  "VL_SDTI_MODE Bad control".

## Testing in the guest

`PATH=$PATH:/usr/dmedia/bin/DIVO`; `divo_vidtomem -c 2 -F 3 -f name` (RGBA frames)
and `-F 5` (4:2:2 frames); the test pattern's bars come back as the standard 100%
values (80eb, 10d292, a6aa10, ...). `divo_memtovid -c 4 -F 1 -f name -l` plays
`name_0000N.rgb`. A headless build announces its Syphon server once: start the
viewer before the first playback after a boot.

Both ways at once, 2026-12-31, DIVO as the only video board, two VL paths in one
program for 15 s on a loaded host: 29.4 frames/s in, 27.9 out (the program's
drawing was the limit), 419 pictures at the Syphon client, none torn, one skip.

## Left

- Origin and Onyx2: no slot takes the board yet.
- Sound, DV/DVCPRO/SDTI/Rice, 10- and 12-bit layouts, GPI triggers, VITC.
