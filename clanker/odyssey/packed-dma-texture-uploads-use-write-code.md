# Packed DMA texture uploads decode and pack from the write code

## Symptom

Stormy's `ioquake3` port with `r_bakeLight 1` rendered black walls/floors and
garbled blue/green texture blocks on VPro (Odyssey V12). Setting `r_bakeLight 2`
(32-bit `GL_RGB8`/`GL_UNSIGNED_BYTE`) rendered cleanly.

## Cause

For 16-bit baked lightmap textures (`glTexImage2D(..., GL_RGB5_A1, ..., GL_RGBA,
GL_UNSIGNED_SHORT_5_5_5_1, ...)`), `libGLcore` sends mip levels 0 (512x512) and
1 (256x256) as direct DMA uploads (`DMA_DESC_UPLOAD`) **without** a preceding
`DEST_SELECT`:

- `fmt` (word 4) = `0x80001000` (2-byte pixel, 2-byte field, format byte `0`).
- `ctl` (word 7) = `0x320000eb` (`bpp = 2`, write code `0x0eb` = RGBA
  `UNSIGNED_SHORT_5_5_5_1`).

Two places disagreed with that stream:

1. `Board::dma_to_buffer` (`iris-odyssey/src/dma.rs`) rejected 2-byte DMA
   uploads whose write code was not `texel12`, `lum_alpha`, `raw`, or `ci16`
   without consulting `write_form(control & write::CODE_MASK)`. Levels 0 and 1
   were dropped, leaving VRAM zeroed or holding stale 32-bit texels.
2. `Board::dma_fields` fell back to `source_codec(2, 0)` = `FIELD_FOUR`
   (4:4:4:4) when no `DEST_SELECT` had been issued, whereas level descriptors
   sample 5:5:5:1 as `FIELD_PACKED` (format index 13).

## Rule / Fix

- `copy::write_codec(bytes, word)` (`iris-odyssey/src/copy.rs`) maps RGBA-family
  packed types `US_4_4_4_4` -> `FIELD_FOUR`, `US_5_5_5_1` (2B) and
  `UI_10_10_10_2` (4B) -> `FIELD_PACKED`, plus `COLOR_INDEX`.
- `Board::dma_fields` uses `write_codec` for unselected uploads (keeping
  non-expanded `bit 9 == 0` 1-/2-channel luminance uploads as raw bytes).
- `Board::dma_to_buffer` decodes arbitrary pixel-path write codes via
  `write_form(control & write::CODE_MASK)`, honouring `image::HEADER_SWAP`.
- Verified with `vprodiag` (`1045 levels checked against the upload that wrote
  them, 0 disagree`) and unit tests in `iris-odyssey/src/tests/dma.rs`.
