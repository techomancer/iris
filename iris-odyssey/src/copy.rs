//! The copy, block 0x2031: eight operands that name both rectangles in
//! full, so one operation moves pixels between any two places in board
//! memory: the X server's scrolls and window-id copies, GL's pixel copies,
//! and the library's texture conversions through scratch images.
//!
//! The operand layout is where the GL library's copy builder packs its
//! fields, checked against a raw recording of a signed-texture upload
//! (`ignore/odsy/docs/measured.md` section 10):
//!
//! | word | bits | |
//! |---|---|---|
//! | 0 | 28:0 | source address; bit 28 with the low bits 0x19: the read drawable |
//! | 1 | | source x (15:0), y (31:16) |
//! | 2 | 31 | destination front |
//! | 2 | 27:16, 11:0 | destination and source stride, in tiles |
//! | 2 | 15:12 | the destination field's offset |
//! | 3 | | width (15:0), height (31:16) |
//! | 4 | 31, 27:24, 23:20 | source front, B and A field offsets |
//! | 4 | 19:16, 15:13 | source pixel size and field size, 2 << code bytes |
//! | 4 | 7:0 | the source field's code (7:3) and class (2:0) |
//! | 5 | 28:0 | destination address; bit 28 with 0x10: the draw drawable |
//! | 6 | | destination x, y |
//! | 7 | 23:20 | another field offset, not used (see below) |
//! | 7 | 19:16, 15:13 | destination pixel size and field size |
//!
//! Field offsets count 2-byte units from the start of the pixel. For the
//! source, word 4 bit 31 picks A (front) or B. The destination's field is
//! word 2 bits 15:12, whatever word 2 bit 31 says (INFERRED from two traces
//! that agree on nothing else): the X server's window moves copy a 16-byte
//! pixel as two 8-byte halves, the second with bit 31 set, word 2 at 4 and
//! word 7's bits 23:20 at 0; a glCopyPixels into the back buffer of a
//! double-buffered 8:8:8:8 window has bit 31 clear, word 2 at 2 (the back
//! field) and word 7 at 6 (the front field).
//! Before a copy the library points the pixel mode (block 0x017) at the
//! destination, whose layout gives the destination's packing.
//!
//! Word 7 bits 31 and 30 say the source is walked in decreasing x and y,
//! and a BEGIN-0xa image open around the copy says which way the
//! destination is walked: its box, reversed where x2 < x1 or y2 < y1. On
//! an axis where the two disagree the copy mirrors (traced with pixtest
//! on the GL library's copies: glCopyPixels at zoom 1, -1 sends a box
//! reversed in both axes with bit 31 alone, so x is straight and y
//! mirrored; an overlapping copy whose destination lies right of its
//! source sends a box reversed in x with bit 31, so nothing mirrors and the
//! walk clears the overlap; glCopyTexImage sends a box reversed in y with
//! neither bit, so the texture is flipped). With no image open (the X
//! server's window moves, which set the bits for their overlapping walks)
//! nothing mirrors but a copy between a drawable and memory, whose rows the
//! library lists bottom first. The model reads the whole source before it
//! writes, so the walk's order itself does not matter.
//!
//! A destination the drawable bit names is a window: its pixels pass the
//! window clip and id test, as a GL pixel copy's. A destination given by
//! address is not tested: the X server's window moves copy outside the clip
//! rectangles in force (traced), as screen-to-screen copies do.

use super::gpu_unit::{CopyLut, CopyOp, CopySelect, CopyWindow};
use super::pipe::backend::{widen8, DestMem};
use super::pipe::ring::BackQuad;
use super::bits::sextract32;
use super::board::Board;
use super::consts::{tex, write, ODSY_DID_MAIN_SHIFT, ODSY_PLANE_MASK_SHIFT};
use super::field::{Codec, Field, Layout, FIELD_FOUR, FIELD_INDEX, FIELD_ONE, FIELD_PACKED, FIELD_TWO};
use super::view::{Rows, View, MAX_DIM};
use super::vram::{Format, Surface, VramPtr, ADDR_MASK, DRAWABLE, PITCH_MASK, UNIT};

/// One rectangle of a copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Side {
    /// In 16-byte units; for a drawable, the drawable register's.
    pub base: u32,
    pub drawable: bool,
    pub x: u32,
    pub y: u32,
    pub stride: u32,
    pub pixel_log2: u8,
    /// The field's first byte in the pixel, and its size.
    pub at: u8,
    pub bytes: u8,
    /// The field's code and class (word 4 bits 7:0; the destination's are
    /// not decoded and read 0).
    pub format: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CopyOperands {
    pub w: [u32; 8],
}

/// Word 7 bits 4:0, the format the copy writes (the Odyssey RE notes).
const WRITE_FORMAT_MASK: u32 = 0x1f;
const WRITE_FORMAT_COLOR_INDEX: u32 = 1;
/// Word 7 bit 27.
const COPY_TRANSFORM: u32 = 1 << 27;
/// Word 7's write formats for RGBA-family packed types (bits 4:0) and packed type codes (bits 8:5).
const WRITE_FORMAT_RGBA: u32 = 0xb;
const WRITE_FORMAT_ABGR: u32 = 0xc;
const WRITE_FORMAT_BGRA_REV: u32 = 0x10;
const WRITE_FORMAT_BGRA: u32 = 0x11;
const WRITE_TYPE_SHIFT: u32 = 5;
const WRITE_TYPE_MASK: u32 = 0xf;
const WRITE_TYPE_US_4444: u32 = 6;
const WRITE_TYPE_US_5551: u32 = 7;
const WRITE_TYPE_UI_10_10_10_2: u32 = 8;

/// How the board stores into a colour field of `bytes` bytes, by the write
/// format and type in the low bits of `word` (a copy's word 7, a DMA
/// header's control word), where they name the packing whole: a colour
/// index, 4:4:4:4 or 5:5:5:1 in 2 bytes, or 10:10:10:2 in 4 bytes. The
/// library picks the write pair from the destination's pixel class
/// (`ignore/odsy`, devices/buzz/pixel-paths.md, the host-to-board table), so
/// it names the field as the window or texture level holds it. The selected
/// pixel mode can belong to another window or level by then (traced: Icon
/// Catalog on a 12-bit visual; ioquake3's direct-DMA RGB5_A1 baked pages).
/// None leaves the packing to the mode.
pub(super) fn write_codec(bytes: u8, word: u32) -> Option<Codec> {
    let (format, kind) = (word & WRITE_FORMAT_MASK, (word >> WRITE_TYPE_SHIFT) & WRITE_TYPE_MASK);
    let rgba_order = matches!(format, WRITE_FORMAT_RGBA | WRITE_FORMAT_ABGR | WRITE_FORMAT_BGRA_REV | WRITE_FORMAT_BGRA);
    match (bytes, format, kind) {
        (2 | 4, WRITE_FORMAT_COLOR_INDEX, _) => Some(Codec::Texel { bytes, field: FIELD_INDEX }),
        (2, _, WRITE_TYPE_US_4444) if rgba_order => Some(Codec::Texel { bytes: 2, field: FIELD_FOUR }),
        (2, _, WRITE_TYPE_US_5551) if rgba_order => Some(Codec::Texel { bytes: 2, field: FIELD_PACKED }),
        (4, _, WRITE_TYPE_UI_10_10_10_2) if rgba_order => Some(Codec::Texel { bytes: 4, field: FIELD_PACKED }),
        _ => None,
    }
}

impl CopyOperands {
    pub fn decode(op: &[u32]) -> CopyOperands {
        let mut w = [0; 8];
        w.copy_from_slice(&op[..8]);
        CopyOperands { w }
    }

    pub fn size(&self) -> (u32, u32) {
        (self.w[3] & 0xffff, self.w[3] >> 16)
    }

    pub fn src(&self) -> Side {
        let w = &self.w;
        let front = w[4] >> 31 != 0;
        Side {
            base: w[0] & ADDR_MASK,
            drawable: w[0] & DRAWABLE != 0,
            x: w[1] & 0xffff,
            y: w[1] >> 16,
            stride: w[2] & PITCH_MASK,
            pixel_log2: ((w[4] >> 16) & 0xf) as u8 + 1,
            at: 2 * (if front { (w[4] >> 20) & 0xf } else { (w[4] >> 24) & 0xf }) as u8,
            bytes: 2 << ((w[4] >> 13) & 7),
            format: w[4] & 0xff,
        }
    }

    /// Word 7's write format, bits 4:0 (the Odyssey RE notes; not checked
    /// against a board). Its type, bits 8:5, runs into bit 8: do not mask a
    /// byte.
    pub fn write_format(&self) -> u32 {
        self.w[7] & WRITE_FORMAT_MASK
    }

    /// Word 7 bit 27: the copy is a textured rectangle (a zoom sets it too)
    /// and not the short copy path.
    pub fn transform(&self) -> bool {
        self.w[7] & COPY_TRANSFORM != 0
    }

    /// The read and write field sizes, bits 15:13 of words 4 and 7.
    pub fn same_width(&self) -> bool {
        (self.w[4] >> 13) & 7 == (self.w[7] >> 13) & 7
    }

    pub fn dst(&self) -> Side {
        let w = &self.w;
        Side {
            base: w[5] & ADDR_MASK,
            drawable: w[5] & DRAWABLE != 0,
            x: w[6] & 0xffff,
            y: w[6] >> 16,
            stride: (w[2] >> 16) & PITCH_MASK,
            pixel_log2: ((w[7] >> 16) & 0xf) as u8 + 1,
            at: 2 * ((w[2] >> 12) & 0xf) as u8,
            bytes: 2 << ((w[7] >> 13) & 7),
            format: 0,
        }
    }
}

/// How a field of `bytes` bytes with code and class `format` holds a word:
/// the pairs the library's reads name (measured.md section 6), four equal
/// components otherwise.
/// Bytes a field of codec c holds.
pub(super) fn codec_bytes(c: Codec) -> u8 {
    match c {
        Codec::Lanes => 8,
        Codec::Byte => 1,
        Codec::Texel { bytes, .. } => bytes,
    }
}

pub(super) fn source_codec(bytes: u8, format: u32) -> Codec {
    let (class, code) = (format & 7, (format >> 3) & 0x1f);
    match (bytes, class, code) {
        (2, 0, 1) => Codec::Texel { bytes: 2, field: FIELD_ONE },
        (2, 1, 0) => Codec::Texel { bytes: 2, field: FIELD_TWO },
        (2, 1, 1) => Codec::Texel { bytes: 2, field: FIELD_PACKED },
        (2, 1, 14) => Codec::Texel { bytes: 2, field: FIELD_INDEX },
        (4, 2, 5) => Codec::Texel { bytes: 4, field: FIELD_TWO },
        (8.., _, _) => Codec::Lanes,
        (b, _, _) => Codec::Texel { bytes: b, field: FIELD_FOUR },
    }
}

impl Board {
    /// How the read drawable's field at offset `at` holds a colour at plane
    /// pixel (x, y): as the display mode of the window the pixel belongs to
    /// (0x2900 + its main id) says, as the scan-out reads it. The pixel mode
    /// names the copy's destination by then, and the copy's own format byte
    /// is the packing it asks for, not the window's. None where the mode
    /// names no field there.
    pub fn drawable_codec(&self, x: i32, y: i32, at: u8) -> Option<Codec> {
        // The id bytes are the front end's own: no wait (Board::id_compare_passes).
        let did = DestMem::of(self.vram_ptr(), &self.dest_views()).did.load1(x, y)? as u32;
        let mode = self.regs().dispmode((did >> ODSY_DID_MAIN_SHIFT) as usize);
        super::frame::mode_fields(mode).into_iter().find(|f| f.at == at).map(|f| f.codec)
    }

    /// Block 0x2031 (see the module).
    pub fn copy_block(&mut self) {
        let c = CopyOperands::decode(&self.cmd.operand);
        let (w, h) = c.size();
        let (src, dst) = (c.src(), c.dst());

        if w == 0 || h == 0 {
            return;
        }
        // The copy's own rectangles come back below; the CPU unit waits
        // for everything.
        let gpu = self.gpu_unit();
        if !gpu {
            self.raster_wait();
        }
        // The destination's format is the pixel mode's field at the offset
        // the copy names; word 7's field size is the unit moved, the colour
        // as the source holds it (INFERRED from the traces: the library's
        // reads copy a 4-byte colour into the 8-byte lanes or 2-byte 4:4:4:4
        // of a scratch image, converting it). The window-id buffer is the
        // exception: its two 1-byte fields are one 2-byte pixel to the X
        // server's copies, which move it whole, under the masks.
        let mode = Format::decode(self.pixel_mode[2]);
        let layout = Layout::of(mode);
        let whole_wid = layout.front.codec == Codec::Byte && dst.at == 0 && dst.bytes == 2;
        let dst_codec = [layout.front, layout.back]
            .into_iter()
            .find(|f| f.at == dst.at && !whole_wid)
            .map_or_else(|| source_codec(dst.bytes, 0), |f| f.codec);
        // Word 7's write pair, where it names the packing, over the mode's
        // (write_codec); the window-id buffer's bytes stay whole.
        let dst_codec = match write_codec(dst.bytes, c.w[7]) {
            Some(w) if !whole_wid && (!c.transform() || c.write_format() == WRITE_FORMAT_COLOR_INDEX) => w,
            _ => dst_codec,
        };
        let mem = self.vram.ptr();
        let side_rows = |s: &Side, codec: Codec, base: u32| {
            let surface = Surface::new(base, s.stride, s.pixel_log2);
            Rows::new(mem, View::colour(&surface, Field { at: s.at, codec }, MAX_DIM))
        };
        let src_base = if src.drawable { self.read_word & ADDR_MASK } else { src.base };
        let dst_base = if dst.drawable { self.draw_word & ADDR_MASK } else { dst.base };
        // Mode 2 pixel-map LUT (4096-entry 256x16x8B VRAM table, block 0x042 +
        // block 0x005 bit 6) and Mode 1 pixel-map LUT (256-entry 0x3e00/0x3e10
        // colour table, sampler word 4 bit 0).
        let lut2 = c.transform()
            && (self.tex_regs().path & tex::MODE_PIXEL_MAP_LUT) != 0
            && self.pixel_map_lut[1] == 6;
        let (ct_rgb, ct_alpha) = self.tex_regs().colour_table();
        let lut1 = c.transform() && !lut2 && (ct_rgb || ct_alpha);
        // A drawable source holds its colour as its window's display mode
        // says; memory as the copy's format byte names. Under a Mode 2 LUT on a
        // 2-byte one-component index scratch object, read raw 16-bit indices
        // rather than luminance.
        let src_codec = |at: u8| {
            let named = source_codec(src.bytes, src.format);
            let c = if !src.drawable {
                named
            } else {
                let (x, y) = ((src.x as i32).wrapping_add(self.win.read_origin[0]), (src.y as i32).wrapping_add(self.win.read_origin[1]));
                self.drawable_codec(x, y, at).filter(|c| codec_bytes(*c) == src.bytes).unwrap_or(named)
            };
            if lut2 && c == (Codec::Texel { bytes: 2, field: FIELD_ONE }) {
                Codec::Texel { bytes: 2, field: FIELD_INDEX }
            } else {
                c
            }
        };
        let from = side_rows(&src, src_codec(src.at), src_base);
        // A drawable source's front is the buffer its window shows, as a
        // DMA read's is (Board::read_buffer()): buffer 0 the A field, 1 the B.
        let w4 = c.w[4];
        let ab = src.drawable.then(|| {
            [(w4 >> 20) & 0xf, (w4 >> 24) & 0xf].map(|u| side_rows(&Side { at: 2 * u as u8, ..src }, src_codec(2 * u as u8), src_base))
        });
        let front = w4 >> 31 != 0;
        let to = side_rows(&dst, dst_codec, dst_base);
        let (ox, oy) = if src.drawable { (self.win.read_origin[0], self.win.read_origin[1]) } else { (0, 0) };
        let (dx0, dy0) = if dst.drawable { (self.win.origin[0], self.win.origin[1]) } else { (0, 0) };
        // Which axes the copy mirrors (see the module): inside a BEGIN-0xa
        // image, those where word 7's walk bits and the box's direction
        // disagree; outside one, the rows of a copy between a drawable and
        // memory.
        let (mirror_x, mirror_y) = if self.image.active {
            let reversed = |a: u32, b: u32| b < a;
            (
                (c.w[7] >> 31 != 0) != reversed(self.image.x1, self.image.x2),
                ((c.w[7] >> 30) & 1 != 0) != reversed(self.image.y1, self.image.y2),
            )
        } else {
            (false, src.drawable != dst.drawable)
        };
        // A copy of whole window-id pixels writes the id and overlay bytes
        // the drawing mask selects, under the plane mask, as Board::paint_aux()
        // does: the X server fills a menu's overlay by copying a tile under
        // mask 0xc (traced), and the id bytes it passes over keep their ids.
        let byte_masks = whole_wid.then(|| {
            let m = (self.plane_write_mask >> ODSY_PLANE_MASK_SHIFT) as u8;
            let b = self.draw_buffers();
            [if b & 1 != 0 { m } else { 0 }, if b & 2 != 0 { m } else { 0 }]
        });
        let dst_is_index = matches!(dst_codec, Codec::Texel { field: FIELD_INDEX, .. });
        let index_mask = (dst.drawable && dst_is_index)
            .then_some(self.gl_write_mask & write::INDEX_MASK)
            .filter(|&m| m != write::INDEX_MASK);
        let filter = {
            let sb = &self.tex_regs().scale_bias;
            (0..4).any(|c| sb[c * 2] != tex::SCALE_BIAS_ONE || sb[c * 2 + 1] != 0)
        };
        let lut2_src_index = matches!(src_codec(src.at), Codec::Texel { field: FIELD_INDEX, .. });
        let lut2_base_units = self.pixel_map_lut[0] & ADDR_MASK;
        let lut = if lut2 {
            Some(CopyLut::Table4096 {
                base: (lut2_base_units as u64 * UNIT) as u32,
                src_index: lut2_src_index,
                dst_index: dst_is_index,
            })
        } else if lut1 {
            Some(CopyLut::Table256 {
                rgb: ct_rgb,
                alpha: ct_alpha,
                table: Box::new(self.tex_regs().colour_table),
            })
        } else {
            None
        };
        // A colour index is not a colour. The X server tiles a colour-index
        // root window by copying a seed block across the screen with read
        // byte 0x08 (traced), the read that names one component in a 2-byte
        // field; the same read serves luminance and alpha, so the index
        // meaning comes from the write side. Unpacked as a luminance texel
        // the 8-bit index, held as 0x00nn, came out as its top byte, 0,
        // twice: a black background. The field moves as it is when all hold
        // (the Odyssey RE notes, not checked against a board):
        //  - the short copy path: word 7 bit 27 clear; a textured rectangle,
        //    a zoom included, keeps converting;
        //  - the copy writes COLOR_INDEX (word 7 bits 4:0);
        //  - read and write fields are the same size (bits 15:13 of words 4
        //    and 7), here the 2-byte one;
        //  - the read is the one-component 2-byte one above;
        //  - the scale and bias (block 0x203b, separate state, not in these
        //    words) are the identity.
        // Known limitation: what a non-identity scale or bias does to an
        // index copy is unknown, so that case converts as before.
        // The seed's own DMA upload names the same format word and already
        // lands as an index, because `dma_fields` takes the pixel-mode
        // surface's layout over the format byte; the copy is the one place
        // that read the byte differently.
        let one_component = Codec::Texel { bytes: 2, field: FIELD_ONE };
        let index = !filter
            && lut.is_none()
            && !c.transform()
            && c.write_format() == WRITE_FORMAT_COLOR_INDEX
            && c.same_width()
            && src_codec(src.at) == one_component
            && matches!(dst_codec, Codec::Texel { field: FIELD_INDEX, bytes: 2 });
        // A copy inside a depth-tested image (glCopyPixels under the depth
        // test, traced: the copy comes inside a BEGIN-0xa image whose box
        // carries the raster depth) goes through the fragment back end
        // pixel by pixel, as the image's own pixels do (Board::image_put).
        // It needs the decoded words, so it is never a raw move.
        let fragment = self.image.active && dst.drawable && self.image.fragment.is_some();
        // Bytes move as they are when both sides hold a word the same way.
        let raw = !fragment && lut.is_none() && (index || (src_codec(src.at) == dst_codec && !filter));

        if gpu {
            // The unit copies within its own memory, in order with the
            // records and with no readback, when it can take the copy.
            if !fragment {
                let op = self.copy_op(&c, &src, &dst, &from, ab.as_ref(), &to, (ox, oy), (dx0, dy0), (mirror_x, mirror_y), raw, byte_masks, index_mask, filter, lut);
                match self.raster.run_now(|ctx| ctx.gpu.as_mut().expect("the unit").copy(&op)) {
                    Ok(()) => return,
                    Err(error) => {
                        self.raster.run_now(|ctx| ctx.gpu.as_mut().expect("the unit").reject("GPU framebuffer copy", error.0));
                        return;
                    }
                }
            }
            // Otherwise the source and destination rectangles come back,
            // current in the mirror, and the CPU copies.
            let region = |rows: &Rows, x: i32, y: i32| {
                self.raster.run_now(|ctx| {
                    if let Some(g) = &mut ctx.gpu {
                        if let Err(e) = g.read_back_view(
                            &rows.v,
                            x,
                            y,
                            x.wrapping_add(w as i32 - 1),
                            y.wrapping_add(h as i32 - 1),
                            super::gpu_unit::Observation::CopySource,
                        ) {
                            crate::dlog!(crate::devlog::LogModule::Odyssey, "sgi-odyssey: gpu readback: {e}");
                        }
                    }
                });
            };
            let (sx, sy) = ((src.x as i32).wrapping_add(ox), (src.y as i32).wrapping_add(oy));
            region(&from, sx, sy);
            if let Some(f) = &ab {
                region(&f[0], sx, sy);
                region(&f[1], sx, sy);
            }
            if lut2 {
                let tbl = View::colour(&Surface::new(lut2_base_units, 16, 3), Field { at: 0, codec: Codec::Lanes }, 16);
                self.raster.run_now(|ctx| {
                    if let Some(g) = &mut ctx.gpu {
                        let _ = g.read_back_view(&tbl, 0, 0, 255, 15, super::gpu_unit::Observation::CopySource);
                    }
                });
            }
            region(&to, (dst.x as i32).wrapping_add(dx0), (dst.y as i32).wrapping_add(dy0));
        }
        // The whole source first, so an overlapping copy reads what was there.
        let n = w as usize * h as usize;
        // Memory to memory, bytes as they are, under no mask: the X server's
        // scrolls and window moves. A row at a time (Rows::load_raw_row).
        if raw && ab.is_none() && !dst.drawable && byte_masks.is_none() && index_mask.is_none() && !mirror_x {
            let mut raws = vec![0u64; n];
            for (y, row) in raws.chunks_exact_mut(w as usize).enumerate() {
                from.load_raw_row((src.y + y as u32) as i32 + oy, src.x as i32 + ox, row);
            }
            for (y, row) in raws.chunks_exact(w as usize).enumerate() {
                let to_row = if mirror_y { h - 1 - y as u32 } else { y as u32 };
                to.store_raw_row((dst.y + to_row) as i32 + dy0, dst.x as i32 + dx0, row);
            }
            return;
        }
        let mut words = vec![0u32; if raw { 0 } else { n }];
        let mut raws = vec![0u64; if raw { n } else { 0 }];
        for y in 0..h {
            for x in 0..w {
                let (sx, sy) = ((src.x + x) as i32 + ox, (src.y + y) as i32 + oy);
                let i = (y * w + x) as usize;
                let from = match &ab {
                    Some(f) => &f[self.read_buffer(front, sx as i64, sy as i64) as usize & 1],
                    None => &from,
                };
                if raw {
                    raws[i] = from.load_raw(sx, sy);
                } else {
                    words[i] = from.load_word(sx, sy).unwrap_or(0);
                }
            }
        }
        if filter && !raw {
            self.copy_post_filter(&mut words, !src.drawable);
        }
        if !raw {
            match &lut {
                Some(CopyLut::Table256 { rgb, alpha, table }) => apply_lut1(table, *rgb, *alpha, &mut words),
                Some(CopyLut::Table4096 { src_index, dst_index, .. }) => {
                    apply_lut2(mem, lut2_base_units, *src_index, *dst_index, &mut words);
                }
                None => {}
            }
        }
        for y in 0..h {
            let row = if mirror_y { h - 1 - y } else { y };
            for x in 0..w {
                let col = if mirror_x { w - 1 - x } else { x };
                let (px, py) = ((dst.x + col) as i32 + dx0, (dst.y + row) as i32 + dy0);
                if dst.drawable && !self.pixel_allowed(px as i64, py as i64) {
                    continue;
                }
                let i = (y * w + x) as usize;
                if fragment {
                    let Some(f) = self.image.fragment.as_deref() else { continue };
                    let word = words[i];
                    let src4 = [word >> 24, word >> 16, word >> 8, word].map(|c| widen8(c & 0xff));
                    let zq = f.1;
                    match self.image.gpu_slot {
                        // The unit tests and stores it in order, as a fragment.
                        Some(slot) => {
                            let q = BackQuad { x: px, y: py, cov: 1, zq: [zq, 0, 0, 0], rgba: [src4.map(|c| c as u16), [0; 4], [0; 4], [0; 4]], ..Default::default() };
                            self.raster.run_now(|ctx| ctx.gpu.as_mut().expect("the unit").push_frag(&q, &slot));
                        }
                        None if gpu => {}
                        None => f.0.fragment_q(&self.dest_mem(), px, py, zq, src4),
                    }
                } else if let (true, Some(m)) = (raw, byte_masks) {
                    // The id byte, then the overlay byte: the field's top two.
                    let n = to.v.len();
                    let mask = (m[0] as u64) << (8 * (n - 1)) | (m[1] as u64) << (8 * (n.max(2) - 2));
                    let v = to.load_raw(px, py);
                    to.store_raw(px, py, (v & !mask) | (raws[i] & mask));
                } else if raw {
                    if let Some(im) = index_mask {
                        let m = im as u64;
                        let v = to.load_raw(px, py);
                        to.store_raw(px, py, (v & !m) | (raws[i] & m));
                    } else {
                        to.store_raw(px, py, raws[i]);
                    }
                } else if let Some(im) = index_mask {
                    let v = to.load_word(px, py).unwrap_or(0);
                    to.store_word(px, py, (v & !im) | (words[i] & im));
                } else {
                    to.store_word(px, py, words[i]);
                }
            }
        }
    }

    /// The copy as the GPU unit takes it (`GpuRaster::copy`): the sides as
    /// views, the per-pixel buffer choice, the masks, the filter's words and
    /// the destination window's tests.
    #[allow(clippy::too_many_arguments, reason = "the copy's decoded sides")]
    fn copy_op(&mut self, c: &CopyOperands, src: &Side, dst: &Side, from: &Rows, ab: Option<&[Rows; 2]>, to: &Rows, (ox, oy): (i32, i32), (dx0, dy0): (i32, i32), mirror: (bool, bool), raw: bool, byte_masks: Option<[u8; 2]>, index_mask: Option<u32>, filter: bool, lut: Option<CopyLut>) -> CopyOp {
        let did = DestMem::of(self.vram_ptr(), &self.dest_views()).did.v;
        let (views, select) = match ab {
            None => ([from.v, from.v], CopySelect::Fixed(0)),
            Some(f) => {
                let front = c.w[4] >> 31 != 0;
                let select = if self.read_drawable_offscreen() {
                    CopySelect::Fixed(self.read_buffer(front, 0, 0) as usize & 1)
                } else {
                    CopySelect::PerPixel { did, displayed: self.front.lock().displayed_buffer, front }
                };
                ([f[0].v, f[1].v], select)
            }
        };
        let byte_mask = byte_masks.map(|m| {
            let n = to.v.len() as usize;
            (m[0] as u64) << (8 * (n - 1)) | (m[1] as u64) << (8 * (n.max(2) - 2))
        });
        let filter = filter.then(|| {
            let sb = &self.tex_regs().scale_bias;
            (std::array::from_fn(|i| sextract32(sb[i], 0, tex::SCALE_BIAS_BITS)), !src.drawable)
        });
        let window = dst.drawable.then(|| {
            let mut clip = [[0i32; 4]; 4];
            for (i, r) in self.win.clip_rect.iter().enumerate().take(4) {
                clip[i] = [r.x0, r.y0, r.x1, r.y1];
            }
            CopyWindow { width: self.dest_views().colour[0].width, clip, clip_kept: self.win.clip_kept, id_compare: self.win.id_compare, did }
        });
        CopyOp {
            src: views,
            select,
            dst: to.v,
            size: c.size(),
            src_xy: ((src.x as i32).wrapping_add(ox), (src.y as i32).wrapping_add(oy)),
            dst_xy: ((dst.x as i32).wrapping_add(dx0), (dst.y as i32).wrapping_add(dy0)),
            mirror,
            raw,
            byte_mask,
            index_mask,
            filter,
            lut,
            window,
        }
    }

    /// Whether the board reads the bytes of a copy's source as signed values
    /// when it filters them. INFERRED, and nothing board-visible establishes
    /// it: the library sends a signed type's burst and write code as the
    /// unsigned type's, and programs the final pass as ordinary scale and
    /// bias words. The pass the library builds for a signed type is 2x + 1/4096
    /// from memory the burst filled, which gives GL's result only if the bits
    /// are read as signed. So the model reads memory as signed and a
    /// drawable as unsigned.
    ///
    /// The post-filter (block 0x203b) on a copy's words, lane by lane in R,
    /// G, B, A order: byte b of a lane becomes b / 255 * scale + bias as a
    /// byte (signed: the byte as a signed value over 255), scale and bias
    /// signed 3.12 fixed point (ESTABLISHED as the layout), clamped to the
    /// byte and rounded to the nearest, ties up; computed exactly in
    /// integers, the same on both raster units. An alpha lane whose bias is full scale (0x1000) is the
    /// library's opaque overwrite for a source without alpha: 1.0.
    /// glPixelTransfer's scale and bias on an image pixel drawn into a
    /// window: the library programs block 0x203b before the image (traced,
    /// pixtest draw/RGBA/UNSIGNED_BYTE/scale-bias) and the board applies it
    /// on the way, as for a copy (the V10 passes the case). A colour index
    /// passes as it is.
    pub fn image_transfer(&self, word: u32, is_index: bool) -> u32 {
        let sb = &self.tex_regs().scale_bias;
        if is_index || (0..4).all(|c| sb[c * 2] == tex::SCALE_BIAS_ONE && sb[c * 2 + 1] == 0) {
            return word;
        }
        let mut w = [word];
        self.copy_post_filter(&mut w, false);
        w[0]
    }

    pub fn copy_post_filter(&self, words: &mut [u32], signed: bool) {
        let sb = &self.tex_regs().scale_bias;
        let lane = |c: usize| (sextract32(sb[c * 2], 0, tex::SCALE_BIAS_BITS) as i64, sextract32(sb[c * 2 + 1], 0, tex::SCALE_BIAS_BITS) as i64);

        for word in words.iter_mut() {
            let mut out = *word;

            for c in 0..4usize {
                let (scale, bias) = lane(c);
                let shift = 24 - 8 * c as u32;
                let byte = (*word >> shift) as u8;
                let x = if signed { byte as i8 as i64 } else { byte as i64 };
                // x / 255 * scale + bias, times 255 and 4096: the byte times
                // the scale plus 255 times the bias, exact.
                let v = if c == 3 && bias >= tex::SCALE_BIAS_ONE as i64 { 255 } else { ((x * scale + 255 * bias).clamp(0, 255 * 4096) + 2048) >> 12 };

                out = (out & !(0xff << shift)) | ((v as u32) << shift);
            }
            *word = out;
        }
    }
}

/// Mode 1 pixel-map LUT (256-entry colour table `0x3e00`/`0x3e10`): each
/// enabled 8-bit channel indexes the table and narrows its 12-bit result to 8.
fn apply_lut1(table: &[[u32; 256]; 2], rgb: bool, alpha: bool, words: &mut [u32]) {
    for word in words.iter_mut() {
        let w = *word;
        let r = if rgb { ((table[0][(w >> 24) as usize & 0xff] >> 12) & 0xfff) >> 4 } else { (w >> 24) & 0xff };
        let g = if rgb { (table[0][(w >> 16) as usize & 0xff] & 0xfff) >> 4 } else { (w >> 16) & 0xff };
        let b = if rgb { ((table[1][(w >> 8) as usize & 0xff] >> 12) & 0xfff) >> 4 } else { (w >> 8) & 0xff };
        let a = if alpha { (table[1][w as usize & 0xff] & 0xfff) >> 4 } else { w & 0xff };
        *word = (r << 24) | (g << 16) | (b << 8) | a;
    }
}

/// Mode 2 pixel-map LUT (4096-entry 256x16x8B VRAM table, block 0x042):
/// texel x of row r holds lane `2*(r&1) + (x&1)` of entry
/// `2048*((r>>1)&1) + 128*(x>>4) + 32*(r>>2) + 4*((x>>1)&7) + c` in halfword c.
fn apply_lut2(mem: VramPtr, base_units: u32, src_index: bool, dst_index: bool, words: &mut [u32]) {
    let table = Surface::new(base_units, 16, 3);
    let lookup = |entry: u32, lane: u32| -> u32 {
        let idx = entry & 0xfff;
        let tx = (((idx >> 7) & 0xf) << 4) | (((idx >> 2) & 7) << 1) | (lane & 1);
        let tr = (((idx >> 5) & 3) << 2) | (((idx >> 11) & 1) << 1) | ((lane >> 1) & 1);
        let tc = idx & 3;
        let half = mem.load(table.offset(tx, tr) + 2 * tc as u64, 2) as u32;
        (half >> 4) & 0xfff
    };
    for word in words.iter_mut() {
        let w = *word;
        if src_index {
            let idx = w & 0xfff;
            *word = if dst_index {
                lookup(idx, 0)
            } else {
                let r = lookup(idx, 0) >> 4;
                let g = lookup(idx, 1) >> 4;
                let b = lookup(idx, 2) >> 4;
                let a = lookup(idx, 3) >> 4;
                (r << 24) | (g << 16) | (b << 8) | a
            };
        } else {
            let mut out = 0u32;
            for lane in 0..4u32 {
                let ch = (w >> (24 - 8 * lane)) & 0xff;
                let idx = (ch << 4) | (ch >> 4);
                let v8 = lookup(idx, lane) >> 4;
                out |= v8 << (24 - 8 * lane);
            }
            *word = out;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The signed upload's copy, from the raw recording.
    const SIGNED: [u32; 8] = [0x0016b800, 0, 0x80020020, 0x00040004, 0x8002500b, 0x0016f800, 0, 0xb801204b];

    #[test]
    fn a_window_move_copies_the_second_half_onto_the_second_half() {
        let c = CopyOperands::decode(&[0x2000, 0x019e0110, 0x80504050, 0x00680272, 0x84435004, 0x2000, 0x01cc01ca, 0xf2034000]);
        let (s, d) = (c.src(), c.dst());
        assert_eq!((s.at, s.bytes, 1u32 << s.pixel_log2), (8, 8, 16));
        assert_eq!((d.at, d.bytes, 1u32 << d.pixel_log2), (8, 8, 16));
    }

    #[test]
    fn a_gl_copy_into_the_back_buffer_lands_in_the_back_field() {
        let c = CopyOperands::decode(&[0x3000_0019, 0x00bb_003c, 0x0050_2050, 0x0009_0015, 0x1263_3042, 0x3000_0010, 0x00a2_0064, 0x3863_204b]);
        let (s, d) = (c.src(), c.dst());
        assert!(s.drawable && d.drawable);
        assert_eq!((s.at, d.at, d.bytes), (4, 4, 4), "back to back: field B, bytes 4-7");
    }

    #[test]
    fn the_recorded_copy_decodes() {
        let c = CopyOperands::decode(&SIGNED);
        let (s, d) = (c.src(), c.dst());
        assert_eq!((s.base, s.stride, 1u32 << s.pixel_log2, s.at, s.bytes, s.drawable), (0x16b800, 0x20, 8, 0, 8, false));
        assert_eq!((d.base, d.stride, 1u32 << d.pixel_log2, d.at, d.bytes), (0x16f800, 2, 4, 0, 4));
        assert_eq!(c.size(), (4, 4));
        assert_eq!(source_codec(s.bytes, s.format), Codec::Lanes);
    }
}
