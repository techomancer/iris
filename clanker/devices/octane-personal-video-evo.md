# Octane Personal Video: detection, capture and video out work

Status: open. 2026-12-22: IRIX 6.5.30 attaches the driver with no console
warnings, `hinv` lists the board, `videod` opens it, `vlinfo` shows 11 nodes and
214 controls. Capture works: `vidtomem` in every packing and zoom, 525 and 625
lines, and `videoin` live from a 3840x2160 host camera, 1,197 fields in 20 s with
none lost. Model: `src/dev/evo.rs` and `src/dev/evo_vgi1.rs` (registers, status
bits and page lists are in their headers). Everything here is from disassembly of the `evo`, `giobr` and `gioio`
kernel objects; there is no public hardware manual.

## Traps met

- 2026-12-30, on a 6.5.30f + V12 install: `evo_6530m` alone leaves no
  `/var/sysgen/system/evo.sm` (no `USE: evo`, so `evo_*` is absent from
  `nm /unix` and the board shows only as `/hw/node/xtalk/N/gio`) and no
  `/usr/lib32/dmedia/video/evo.so` (videod opens `%s/%s.so` there; the module
  is in `mips3/` and `mips4/`). With both added: hinv, vlinfo's 11 nodes and a
  `vidtomem` frame. With a V12 the board goes in `slot_c` (`slot_b` is the
  VPro's); evodd then prints "Couldn't find gfx! Default to IMPACT", effect on
  screen capture unknown.

- `giobr` and `xbridge` share the Bridge's widget ID. Status bit 0x20 (PCI mode)
  clear sends it to `giobr`; it must survive a link reset (`Bridge::attach_gio`).
- The miscellaneous block's read helper loads a word and shifts it right 16, its
  write helper stores the value in the low half. Reads with the value in the low
  half alone make every FPGA load fail with `evo_FPGA_config: TIMEOUT`.
- The FPGA port takes bitstream bytes as byte stores. Word stores to the same
  addresses are the loaded FPGA's own registers.
- `videod` runs in the foreground when started by hand from a shell.
- Opening `/dev/evo` resets the board and loads all nine FPGAs again.

- `giobr` programs the Bridge's interrupt destination pair, probes the GIO
  slots, then resets the link (`do_giobr_link_reset`) and does not write the pair
  again. Clearing it there sent every VGI1 interrupt to widget 0. The Bridge
  specification has the link reset reset the core, so this is inferred from a
  driver that worked; `Bridge::link_reset` keeps the pair on GIO Bridges alone.
- The driver aborts a channel if its field count moves by more than one between
  interrupts, or if a field's end comes without its beginning. `Vgi1::begin`
  therefore holds the signal for a guest that is behind, and keeps first and
  second fields alternating.
- A camera takes a moment to start: without `VideoSource::ready` a one-frame
  capture was black.

## What IRIX programs

| timing | horizontal | vertical | scaler in, out (pixels; lines) |
|---|---|---|---|
| 525 CCIR601 | 0x5a00110 | 0xf3001100f30011 | 720, 720; 244, 244 |
| 525 square, analog | 0x5000120 | same | 720, 654; 244, 244: the middle 640 is taken |
| 525 square, digital camera | 0x5000114 | same | 640, 640; 244, 244 |
| 625 CCIR601 | 0x5a0011c | 0x120001701200016 | 720, 720; 288, 288 |
| 625 square, analog | 0x5780128 | same | 720, 720; 288, 288 |

The last asks for 700 pixels a line while VL reports 768; whether a real board's
picture was right there is not known. Setup is 0x9fff00401080 plus the layout in
bits 4:0 (0 YVYU_422_8, 1 its 10-bit form, 4 ABGR/AUYV, 0xc RGBA/YUVA, 0xe what
`vidtomem` uses for its .rgb files, same bytes as 0xc), 0x20 for RGB and bit 45
for three-byte pixels. Layouts from 4 up pair both channels of a chip; the second
gets a setup and trigger but no page list.

## Testing in the guest

`videod` running, `vidtomem -v 2 -r <packing> -f name` with packings 1, 2, 5, 19,
22, 23, 27, 32, 33; `-z 1/3`; `-s 320x240`. Timing: feed `vlcmd` `openvideo`,
`getnode 0 source video 2`, `getnode 1 drain memory 1`, `createpath 0 0 0 1`,
`setuppaths 0 share share`, `setcontrol 1 0 0 <timing> 1`, `setcontrol 1 0 1
<timing> 1`, and keep it open while `vidtomem` runs. `videoin` needs a login on
the desktop first: `clogin` holds the display.

## Left

- Muxes (0x6000, 0x6800): all channels see the one source, the screen's too.
- Video out: memory-to-video channels (setup bit 6) are read and shown as the
  Syphon server `Personal Video`; `memtovid` and a VL program played whole
  frames through it. Which scaler and mux feed the output, and the origins of its
  window, are assumed to be those of capture.
- The SAA7111's picture controls, `freeze`, the VOC interrupt (channel status
  bit 4), and the alpha a real board writes (0xff here).
- The driver polls the SAA7111 status register (0x1f) about once a second: bit 6
  set is no signal, bit 5 is 60 Hz.
