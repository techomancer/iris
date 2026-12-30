# O2 video: MACE's channels and the Analog A/V board, as IRIX's mvp drives them

Status: open. Model: `src/dev/mace_video.rs` (I2C, UST/MSC, interrupts, the
field clock), `src/dev/mace_vchan.rs` (channel registers, scaling, packing) and
`src/dev/video_board.rs` (chips and picture, shared with the Octane's Personal
Video). Registers are from the MACE specification; the rest is from
disassembly of the `mvp` kernel object.

## What the driver needs

- Detection is by I2C address (8-bit): SAA7111 0x48 and SAA7185 0x88 make it the
  AV1 board. 0x56 (O2Cam), 0x68, 0xb6 and 0x70 must not answer, nor 0x40 (AV2).
- An address that does not acknowledge is polled 200 times, then `mvp` logs "wait for ack
  timeout" and, if its trigger pointer is set, stores 0xbabecafe at physical 0x1ffffff0: a
  logic-analyser marker in the PROM's space past the flash. The pointer was set in the panicked
  kernel of 2026-12-29, where our bus error on that store was a panic (PC in `mvp`, "Data Bus
  Error"). The PROM's 4 MB now drop writes past the flash. That hardware does so is inferred
  from the driver, not measured; with it the same guest boots clean (2026-12-29). Why the 6.5.30 guest below never hit it is not known.
- A page list for the graphics layout (tiles) has bit 15 of every entry set, a valid flag as in
  CRIME's tile tables; the page number is bits 14:0. Taken as part of the address it put every
  tile outside memory: DM pbuffer textures came out black (fixed 2026-12-29; IRIX then showed the picture).
- The output channel's hardware register, bits 35:32, is MACE's revision; 0
  or all ones fails the probe.
- Channels interrupt on CRIME 0, 1 and 2. The handler loops until CRIME shows
  none of them, so a read of STATUS has to drop the line at once.
- It enables the start-of-field interrupt and DMA alone, and at each start looks
  whether DMA-done is set for the field before. Done must therefore never be
  set before the guest has taken that field's start, and always by the next.
  `MaceVideo::field` holds the end for a guest that is behind.
- MSC/UST pairs (field number in the upper half) for the three channels are in the timer block at +0x38, +0x40
  and +0x48, after audio's. MSC steps by one a field, bit 0 the field (0 odd).
- The next-buffer register takes the field wanted in bits 1:0 (2 odd, 3 even,
  0 and 1 either) and valid in bit 2.
- SAA7111 register 0x1f: bit 6 no lock (the driver retries), bit 5 60 Hz.
- NEXT_DESC, the field offset and the line width are shadow registers. A valid
  NEXT_DESC moves on, and its valid bit clears, as soon as the active set is free:
  at DMA enable, else at a field's end. A capture starts with the odd field's
  buffer, DMA enable and the even field's buffer in one go; a model that took
  the register only at a field's start lost the odd field.
- I2C: a data write goes out whatever control bit 0 says. The driver idles the
  bus by writing HOLD alone (4) and then writes the address.
- A read of the SAA7185 gives only its status byte; 0x80 there and revision 1
  in MACE make `hinv` print what a real O2 does: "MVP unit 0 version 1.4", "AV1
  Card version 1, Camera not connected."

## What IRIX programs

| timing | HCLIP | VCLIP odd, even |
|---|---|---|
| 525 | start 136, end 855 | 17 to 259, 16 to 258 |
| 625 | start 142, end 861 | 22 to 309, 23 to 310 |

525-line frames have the odd field on the lower line of each pair, 625-line ones
on the upper. Zoom is the scaler, with the vertical clip a line longer at 1/2.

## Testing in the guest

No daemon is needed (`videod` is for other boards). `vlinfo`; `vidtomem -f name`,
with `-r` 1, 2, 5, 22, 23, 27 or 31 for each format, `-s 320x240`, `-z 1/2`,
`-c 5`; `videoin` with a login on the desktop. Node 1, the O2Cam, is refused.

2026-12-26, IRIX 6.5.30: all of these work in 525 lines, `vidtomem` in 625 too,
and `videoin` ran at 59.4 fields/s with no number skipped.

`mediarecorder` with `compression=Uncompressed Video` and `droppedframeserror=true`
(give up at the first dropped frame) recorded a minute of 525-line video with sound:
1802 frames of 720x486 at 29.97, 60.16 s, 1.27 GB, every field number one after the
last. Its options are in its man page; put a long command in a script, since a
terminal line stops at 256 characters. `vidtomem` keeps its frames in memory, so it
cannot take a minute. `dmrecord` wants the ICE JPEG compressor, which is not modelled.

### `avcapture` hangs IRIX: the driver, not the model

`avcapture` fails here ("cannot set path packing") and, run over and over, sooner or
later stops all of user space. `mvpclose` holds `mvpmutex` while it closes the path;
if that ends in `mvpcontrol_check_output`, it goes on through `mvpreg_setpassthru`,
`mvpavio_select_genlock` and `mvpav1_wiggle_ccen` to `mvpi2c_read_reg`, which takes
`mvpmutex` again. The mutex's owner is the thread waiting for it, which yields for
ever at a high priority. Seen in the hung machine's stack and in the driver's code;
nothing on the way reads a register, so a real O2 with the board should do it too.
`vidtomem` killed with INT, KILL or PIPE does not get there.

## Left

Video out's picture, the digital ports, an O2Cam, the decoder's picture controls
and input choice, mipmap levels past the first.
