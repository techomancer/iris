//! Pixel DMA, queries, colour conversions and the texture level build.
//!
//! Ported from hw/misc/sgi-odyssey.c and the shared SGI graphics code in jamesbraid/qemu-sgi-origami.

use super::field::Field;
use super::view::{Kind, Rows, View, MAX_DIM};
use super::vram::{Format, Surface, ADDR_MASK, PITCH_MASK};
use super::bits::{be32, be64};
use crate::devlog::LogModule;
use super::board::{Board, ODSY_CMD_OPERANDS_MAX};
use super::consts::{
    clip, cmd_arity, dma, gl_cmd, image, intr, mode, query, route, tex, write,
    ODSY_DEPTH24_MAX, ODSY_DRAW_WORD_STATE, ODSY_F32_ONE, ODSY_F32_SCALE_16, ODSY_F32_SCALE_32,
    ODSY_F32_SCALE_8, ODSY_GAMMA_GROUP, ODSY_BURST_STENCIL_SHIFT,
};
use super::context::{
    ODSY_QUERY_COLOUR, ODSY_QUERY_EDGE, ODSY_QUERY_INDEX, ODSY_QUERY_NORMAL, ODSY_QUERY_TEXCOORD,
};
use super::draw::{code_is_index, decode_texel12, pixel_bytes, texel12_components};
use super::geometry::{f32_bits, odyssey_f32};
use super::pixel_dma::{guest_value, put_guest_value, write_guest, DmaBus, DmaDirection, DmaError, DmaMap, DmaPageList};
use super::pixel_write::{write_form, WriteForm};
#[derive(Clone, Copy, Default)]
pub(super) struct DmaEntry {
    pub addr: u64,
    pub len: u32,
}

/// One field of a packed pixel word: channel `chan` (0 red, 1 green, 2 blue,
/// 3 alpha) narrowed to `width` bits and placed at bit `shift`. Width 0 ends
/// the list.
#[derive(Clone, Copy, Default)]
pub(super) struct DmaField {
    pub chan: u8,
    pub width: u8,
    pub shift: u8,
}

#[derive(Clone, Copy, Default)]
pub(super) struct DmaLayout {
    pub code: u8,
    pub bytes: u8,
    /// Host bytes, each a channel of the plane word or one of the
    /// dma::BYTE_* sources. Unused when `fields` is not empty.
    pub from: [u8; 8],
    /// A packed big-endian word of `bytes` bytes, most significant field
    /// listed by its shift. Empty for a layout of whole bytes.
    pub fields: [DmaField; 4],
    /// Which plane the read takes its pixels from.
    pub plane: ReadPlane,
}

/// The plane a read comes from and the form of its word.
#[derive(Clone, Copy, Default, PartialEq)]
pub(super) enum ReadPlane {
    #[default]
    Colour,
    /// The depth word's 16-bit form: exponent and top ten mantissa bits.
    Depth16,
    /// The depth word as a 32-bit word, bits 31:24 zero.
    Depth32,
    /// The stencil byte.
    Stencil,
}

#[derive(Clone, Copy, Default)]
pub(super) struct DmaSource {
    /// The header's A and B fields of its surface (Board::dma_fields()), and
    /// its depth and stencil, read through the A field's place.
    pub fields: [Rows; 2],
    pub depth: Rows,
    pub stencil: Rows,
    /// Word 0 names the read drawable, not an address.
    pub drawable: bool,
    pub front: bool,
    pub x: i64,
    pub y: i64,
}

/// A host read of a picture comes as transfers of a few rows each, and with
/// the GPU unit every one would wait for the GPU. The rows the last such run
/// of transfers covered are kept, so the first transfer of the next picture
/// brings them all into the mirror in one wait. Only what is copied early
/// changes: a draw between two transfers marks its blocks again, and the
/// next transfer fetches those.
#[derive(Clone, Copy, Default)]
pub(super) struct ReadStrips {
    /// The colour fields, first column and width of the run.
    of: Option<([super::view::View; 2], i64, u32)>,
    /// Rows of the run so far, and of the one before it (y0 to y1).
    run: (i64, i64),
    last: (i64, i64),
}

impl ReadStrips {
    /// The rows to bring in for a transfer of rows y0 to y1.
    pub fn rows(&mut self, views: [super::view::View; 2], x: i64, w: u32, y0: i64, y1: i64) -> (i64, i64) {
        let of = Some((views, x, w));
        if self.of != of {
            *self = ReadStrips { of, run: (y0, y1), last: (y0, y1) };
        } else if y0 == self.run.1 + 1 || y1 + 1 == self.run.0 {
            self.run = (self.run.0.min(y0), self.run.1.max(y1));
        } else {
            self.last = self.run;
            self.run = (y0, y1);
        }
        if y0 >= self.last.0 && y1 <= self.last.1 { self.last } else { (y0, y1) }
    }
}

#[derive(Clone, Default)]
pub(super) struct DmaPiece {
    pub map: DmaMap,
    pub at: u64,
    pub src: u64,
    pub len: u32,
}

// Anonymous enum: command-interpreter states.
pub(super) const ODSY_CMD_IDLE: u32 = 0;
pub(super) const ODSY_CMD_OPERANDS: u32 = 1;
pub(super) const ODSY_CMD_COPY_RECT: u32 = 2;
pub(super) const ODSY_CMD_PATTERN_LOAD: u32 = 3;
pub(super) const ODSY_CMD_IMAGE_BOX_LOAD: u32 = 4;
pub(super) const ODSY_CMD_IMAGE_BURST: u32 = 5;
pub(super) const ODSY_CMD_MATRIX_LOAD: u32 = 6;
pub(super) const ODSY_CMD_GL_RECT: u32 = 7;
pub(super) const ODSY_CMD_SKIP: u32 = 8;

/// The table's physical address half, unpacked from a descriptor word.
pub(super) fn dma_desc_half(word: u32) -> u64 {
    ((word & dma::DESC_ADDR_LOW_MASK) as u64)
        | ((((word >> dma::DESC_ADDR_HIGH_SHIFT) & dma::DESC_ADDR_HIGH_MASK) as u64) << 17)
}

pub(super) fn dma_table_address(w1: u32, w3: u32) -> u64 {
    (dma_desc_half(w1) << 24) | dma_desc_half(w3)
}

impl Board {
    /// The hard DMA-done interrupt: the routed source whose vector is byte 15:8
    /// of the route-vectors register. A DMA the driver asks to be told about
    /// completes on two events, the fence and this interrupt; the model raises it
    /// for exactly the descriptors whose header word 7 bit 31 asks for it, once
    /// the transfer is finished. Nothing is delivered before the driver routes it.
    pub fn dma_done(&mut self) {
        let mut f = self.front.lock();
        crate::pf_instant!(crate::perfetto::events::ODSY_DMA_DONE);
        f.intr_flags |= intr::DMA_DONE;
        f.update_irq();
        if f.routed() {
            f.deliver_routed(route::VECTOR_DMA_SHIFT, "DMA-done", true);
        }
    }
}

/// Bytes per pixel, indexed by word 7's bits 18:16.
pub(super) static DMA_BPP: [u8; (dma::BPP_MASK + 1) as usize] = [2, 4, 8, 16, 12, 1, 6, 3];

impl DmaBus {
    /// The entry's page pairs, up to a zero pair or the twelfth, into e[].
    /// Returns how many, or a bus error when a read fails.
    pub fn entries(&self, table: u64, seq: u64, e: &mut [DmaEntry]) -> Result<usize, DmaError> {
        let mut n: usize = 0;

        while n < dma::MAX_PAGES {
            let mut raw = [0u8; 8];

            if !self.read(table + dma::TABLE_HEADER + (n as u64) * 8, &mut raw, true, seq) {
                return Err(DmaError::Bus);
            }
            let pte = be64(&raw[..8]);
            if pte & (dma::PTE_LEN_MASK as u64) == 0 {
                return Ok(n);
            }
            e[n].addr = pte >> dma::PTE_ADDR_SHIFT;
            e[n].len = (pte & (dma::PTE_LEN_MASK as u64)) as u32;
            n += 1;
        }
        Ok(n)
    }
}

impl Board {
    /// One pixel of a transfer at (x, y) of the colour buffers the drawing
    /// mask selects, decoded by the header's source format as an image
    /// transfer's pixel is. Clipped to the plane only.
    /// One pixel of a DMA to an address: stored with no window clip or id
    /// test (the X server's screen DMA puts land outside the clip rectangles
    /// in force, traced: the icon catalog's tab strip). The drawable-relative
    /// form (dma_draw_sentinel_short()) is window-tested.
    pub fn dma_put(&mut self, to: &Rows, x: i64, y: i64, src: &[u8], code: u32) {
        let pixel = self.decode_pixel(code, src).unwrap_or(0);
        self.dma_put_word(to, x, y, pixel, code_is_index(code));
    }

    fn dma_put_word(&mut self, to: &Rows, x: i64, y: i64, pixel: u32, index: bool) {
        let word = if index { pixel } else { (pixel & !0xffu32) | 0xff };
        let word = self.image_transfer(word, index);
        #[cfg(feature = "wgpu")]
        if self.gpu_unit() {
            // A blit into the put's own surface, in order, no wait.
            match super::gpu_unit::Slot::own_view(to) {
                Ok(view) => {
                    let key = super::gpu_unit::BlitKey { view: super::gpu_unit::BlitView::Own(view), ..super::gpu_unit::BlitKey::store(0, u32::MAX) };
                    let slot = super::gpu_unit::Slot::none();
                    self.raster.run_now(|ctx| ctx.gpu.as_mut().expect("the unit").blit_pixel(&slot, &key, x as i32, y as i32, word));
                }
                Err(error) => {
                    self.raster.run_now(|ctx| ctx.gpu.as_mut().expect("the unit").reject("GPU DMA destination", error.0));
                }
            }
            return;
        }
        to.store_word(x as i32, y as i32, word);
    }

    /// The A and B fields of the surface a DMA header names: word 0's
    /// address (with the drawable bit, the read or draw register's), word
    /// 2's stride in tiles, word 4's pixel size (19:16), field size (15:13)
    /// and field offsets (23:20 A, 27:24 B, in 2-byte units), the field's
    /// code and class (7:0) for its packing.
    /// With `wait`, after the raster unit's queued work; a put into memory
    /// no drawing touches skips it on the GPU unit (`dma_to_buffer`).
    pub fn dma_fields(&self, hdr: &[u32], read: bool, wait: bool) -> ([Rows; 2], bool) {
        if wait {
            self.raster_wait();
        }
        let base = hdr[dma::HDR_DEST];
        let fmt = hdr[dma::HDR_FORMAT];
        let drawable = base & dma::SENTINEL != 0;
        let addr = if drawable { if read { self.read_word } else { self.draw_word } } else { base } & ADDR_MASK;
        let surface = Surface::new(addr, hdr[dma::HDR_WIDTH] & PITCH_MASK, ((fmt >> 16) & 0xf) as u8 + 1);
        let bytes = 2u8 << ((fmt >> 13) & 7);
        // The field's packing: the pixel mode's when the transfer goes to the
        // surface it selects (the library selects a level before it uploads
        // to it) and the mode's field there is word 4's size, else what word
        // 4's code and class name. The X server puts a TrueColor window's
        // image straight after drawing in an index window, with the index
        // mode still selected (traced: 4Dwm's icons): its word 4 names
        // 4-byte fields in the 16-byte frame-buffer pixel. A texture level
        // upload's word 4 can name a field wider than its own pixel
        // (traced: sgiquake1's RGBA4 and RGB5_A1 levels, word 4 0x80003000,
        // 4-byte fields in a 2-byte pixel): that size is not the level's
        // storage, and the selected level's packing applies.
        let fits = (bytes as u32) <= 1u32 << (((fmt >> 16) & 0xf) + 1);
        let mode = Format::decode(self.pixel_mode[2]);
        let layout = super::field::Layout::of(mode);
        let selected = !drawable && addr == self.pixel_mode[0] & ADDR_MASK;
        // A drawable read holds its colour as its window's display mode
        // says, as the scan-out reads it (Board::drawable_codec()); the
        // format byte is the packing the read asks for, as for a copy.
        let origin = (
            ((hdr[dma::HDR_ORIGIN] & 0xffff) as i32).wrapping_add(self.win.read_origin[0]),
            ((hdr[dma::HDR_ORIGIN] >> 16) as i32).wrapping_add(self.win.read_origin[1]),
        );
        // A texture uploaded by address with no level selected sends word 4
        // format byte 0, which source_codec() would read as four equal
        // components. Packed write types (5:5:5:1, 4:4:4:4, 10:10:10:2) and
        // colour indices name their destination packing in word 7
        // (copy::write_codec); unexpanded luminance, intensity, alpha and
        // luminance-alpha (word 7 bit 9 clear) keep their 1- or 2-channel
        // layout (traced: buttonfly's font 0x48, glprim's LUMINANCE 0x42,
        // ioquake3's RGB5_A1 baked pages 0xeb).
        let write_named = if read || drawable {
            None
        } else {
            let ctl = hdr[dma::HDR_CONTROL];
            let expand = ctl & (1 << 9) != 0;
            let format = ctl & 0x1f;
            super::copy::write_codec(bytes, ctl).or_else(|| {
                if expand {
                    return None;
                }
                match (bytes, format) {
                    (2, 2 | 3 | 7) => Some(super::field::Codec::Texel { bytes: 2, field: super::field::FIELD_ONE }),
                    (2 | 4, 8) => Some(super::field::Codec::Texel { bytes, field: super::field::FIELD_TWO }),
                    _ => None,
                }
            })
        };
        let codec = |at: u8| {
            let named = write_named.unwrap_or_else(|| super::copy::source_codec(bytes, fmt & 0xff));
            if drawable && read {
                return self.drawable_codec(origin.0, origin.1, at).filter(|c| super::copy::codec_bytes(*c) == bytes).unwrap_or(named);
            }
            match [layout.front, layout.back].into_iter().find(|f| selected && f.at == at && (super::copy::codec_bytes(f.codec) == bytes || !fits)) {
                Some(f) => f.codec,
                None => named,
            }
        };
        let mem = self.vram_ptr();
        let field = |at: u32| {
            let at = 2 * at as u8;
            Rows::new(mem, View::colour(&surface, Field { at, codec: codec(at) }, MAX_DIM))
        };
        ([field((fmt >> 20) & 0xf), field((fmt >> 24) & 0xf)], drawable)
    }

    /// The source format of a DMA: word 7's low byte, the same code as an image
    /// transfer header's. Another code keeps the earlier rule (4 bytes as
    /// 0x00RRGGBB, 1 byte as a colour index), reported once.
    pub fn dma_code(&mut self, hdr: &[u32], bpp: u32) -> u32 {
        let code = hdr[dma::HDR_CONTROL] & image::CODE_MASK;

        if pixel_bytes(code) == bpp {
            return code;
        }
        if !self.diag.dma_code_reported {
            self.diag.dma_code_reported = true;
            crate::dlog!(LogModule::Odyssey, "sgi-odyssey: DMA source format {:#x} at {} bytes a pixel is not modeled", code, bpp);
        }
        if bpp == 4 { image::CODE_FALLBACK_XRGB } else { image::CODE_CI }
    }
}

/// True when hdr is a backing-store page the model copies, bpp a texel.
pub(super) fn dma_raw(hdr: &[u32], bpp: u32) -> bool {
    let fmt = hdr[dma::HDR_FORMAT];

    (hdr[dma::HDR_CONTROL] & image::CODE_MASK) == 0
        && ((fmt == dma::FMT_RAW16 && bpp == 2) || (fmt == dma::FMT_RAW32 && bpp == 4))
}

/// True when hdr is an 8-byte backing-store page.
pub(super) fn dma_raw64(hdr: &[u32], bpp: u32) -> bool {
    hdr[dma::HDR_FORMAT] == dma::FMT_RAW64 && bpp == 8 && (hdr[dma::HDR_CONTROL] & image::CODE_MASK) == 0
}

impl Board {
    /// A transfer into the colour buffer the screen shows (obj -1) or into
    /// board-memory object obj: paint the header's rectangle from the source.
    /// The source is a stream of pixel bytes spread over the entries: each row
    /// takes rowbytes bytes, moving to the next entry whenever the current one's
    /// count runs out, then the cursor steps over skip uncounted bytes. No byte
    /// outside the entries is read.
    pub fn dma_to_buffer(&mut self, bus: &DmaBus, table: u64, seq: u64, hdr: &[u32]) {
        // Memory, not the screen: a scratch surface the pixel mode selects,
        // or any address but the frame buffer the scan-out shows. Its texels
        // keep the source's alpha and pass no window tests. The library
        // uploads a texture or a zoomed image's scratch while the window is
        // still the pixel mode (traced), so the select alone does not say.
        let drawable = hdr[dma::HDR_DEST] & dma::SENTINEL != 0;
        let screen = self.pbj(super::frame::pbj::PIXEL_BASE);
        let memory = Format::decode(self.pixel_mode[2]).scratch || (!drawable && hdr[dma::HDR_DEST] & ADDR_MASK != screen);
        // On the GPU unit a put into memory the drawing does not touch
        // need not wait for it: the texels go into the mirror and up with
        // the next batch, and the draws that sample them have already run
        // inside their submit.
        let direct = memory && self.gpu_unit();
        let ([a, b], drawable) = self.dma_fields(hdr, false, !direct);
        // Word 4 bit 31: the front (A) field, else the back (B).
        let mut to = if hdr[dma::HDR_FORMAT] & dma::FMT_FRONT != 0 { a } else { b };
        if direct {
            // Stored into the mirror untracked and uploaded as the pixels
            // written (GpuRaster::upload_region), below.
            to = Rows::new(to.mem().untracked(), to.v);
        }
        // Into the screen, the control word's write pair says how the field
        // holds the pixel where it names the packing (copy::write_codec):
        // the pixel mode can still be another window's.
        if !memory {
            let bytes = 2u8 << ((hdr[dma::HDR_FORMAT] >> 13) & 7);
            if let (Some(c), super::view::Kind::Coded(_) | super::view::Kind::Rgba8) = (super::copy::write_codec(bytes, hdr[dma::HDR_CONTROL]), to.v.kind) {
                to = Rows::new(to.mem(), to.v.with_codec(c));
            }
        }
        let obj = memory.then_some(());
        // The texture packing check: a backing-store page (dma_raw) is
        // no texture and is not checked.
        #[cfg(feature = "vprodiag")]
        let fmt = hdr[dma::HDR_FORMAT];
        #[cfg(feature = "vprodiag")]
        let page = hdr[dma::HDR_CONTROL] & image::CODE_MASK == 0 && matches!(fmt, dma::FMT_RAW16 | dma::FMT_RAW32 | dma::FMT_RAW64);
        #[cfg(feature = "vprodiag")]
        if memory && !page {
            use super::packing::{kind_codec, UploadPacking};
            if let Some(codec) = kind_codec(to.v.kind) {
                // The surface dma_fields() wrote through.
                self.note_upload(UploadPacking {
                    base: if drawable { self.draw_word } else { hdr[dma::HDR_DEST] } & ADDR_MASK,
                    pitch: hdr[dma::HDR_WIDTH] & PITCH_MASK,
                    log2: ((fmt >> 16) & 0xf) as u8 + 1,
                    codec,
                    word4: fmt,
                    code: hdr[dma::HDR_CONTROL] & write::CODE_MASK,
                    how: "DMA",
                    checked: false,
                });
            }
        }
        let mut e = [DmaEntry::default(); dma::MAX_PAGES];
        let x = hdr[dma::HDR_ORIGIN] & 0xffff;
        let y = hdr[dma::HDR_ORIGIN] >> 16;
        let w = hdr[dma::HDR_SIZE] & 0xffff;
        let h = if hdr[dma::HDR_SIZE] >> 16 != 0 { hdr[dma::HDR_SIZE] >> 16 } else { 0x10000 };
        let skip = hdr[dma::HDR_SKIP];
        let rowbytes = hdr[dma::HDR_ROWBYTES] & dma::ROWBYTES_MASK;
        let control = hdr[dma::HDR_CONTROL];
        let bpp = DMA_BPP[((control >> dma::BPP_SHIFT) & dma::BPP_MASK) as usize] as u32;
        let write_code = control & write::CODE_MASK;
        let swap = control & image::HEADER_SWAP != 0;
        let comps = texel12_components(control & image::CODE_MASK);
        // A 12-bit texture source into a scratch surface: a byte or two a component.
        let texel12 = obj.is_some() && comps != 0 && (bpp == comps || bpp == 2 * comps);
        // An 8-bit luminance-alpha source into a scratch surface, two bytes a pixel.
        let lum_alpha = obj.is_some() && bpp == 2 && (control & image::CODE_MASK) == image::CODE_LUM_ALPHA;
        let raw = obj.is_some() && dma_raw(hdr, bpp);
        let mut payload: u64 = 0;
        let mut pos: u64 = 0;

        let raw = raw || (obj.is_some() && dma_raw64(hdr, bpp));
        // A 16-bit colour index, two bytes a pixel: the X server's PutImage
        // of a colour-index image (traced: LightWave's software-drawn
        // viewports, into the screen with an index pixel mode selected).
        let ci16 = bpp == 2 && (control & image::CODE_MASK) == image::CODE_CI16;
        // Any pixel format in the library's write table (packed types such as
        // 5_5_5_1, 4_4_4_4, 5_6_5, 10_10_10_2, BGRA, or GL_UNPACK_SWAP_BYTES)
        // whose pixel width matches the header's bpp.
        let form = (!raw && (!texel12 || swap) && (swap || write_code > image::CODE_MASK || pixel_bytes(control & image::CODE_MASK) != bpp))
            .then(|| write_form(write_code).filter(|f| f.bytes == bpp))
            .flatten();
        if bpp != 4 && bpp != 3 && bpp != 1 && !texel12 && !lum_alpha && !raw && !ci16 && form.is_none() {
            if !self.diag.dma_bpp_reported {
                self.diag.dma_bpp_reported = true;
                crate::dlog!(
                    LogModule::Odyssey,
                    "sgi-odyssey: DMA to buffer {:#x} at {} bytes a pixel is not modeled",
                    hdr[dma::HDR_DEST],
                    bpp
                );
            }
            return;
        }
        let code = if texel12 || raw || form.is_some() {
            control & image::CODE_MASK
        } else {
            self.dma_code(hdr, bpp)
        };
        let Ok(n) = bus.entries(table, seq, &mut e) else {
            return;
        };
        payload += e[..n].iter().map(|e| e.len as u64).sum::<u64>();
        if rowbytes as u64 != (w as u64) * (bpp as u64) || payload != (rowbytes as u64) * (h as u64) {
            crate::dlog!(
                LogModule::Odyssey,
                "sgi-odyssey: DMA header at {:#x} disagrees with itself: {}x{} at {} bytes a pixel, {} bytes a row, {} bytes in its entries",
                table, w, h, bpp, rowbytes, payload
            );
            return;
        }
        let mut row = vec![0u8; rowbytes as usize];
        let mut i: usize = 0;
        let mut left: u32 = if n > 0 { e[0].len } else { 0 };
        'done: {
            for r in 0..h {
                let mut got: u32 = 0;

                while got < rowbytes {
                    if left == 0 {
                        // Checked above: the entries hold exactly h rows.
                        i += 1;
                        pos = 0;
                        left = e[i].len;
                    }
                    let take = left.min(rowbytes - got);
                    if !bus.read(
                        e[i].addr.wrapping_add(pos),
                        &mut row[got as usize..(got + take) as usize],
                        true,
                        seq,
                    ) {
                        break 'done;
                    }
                    got += take;
                    pos += take as u64;
                    left -= take;
                }
                if left != 0 {
                    pos += skip as u64;
                }
                for c in 0..w {
                    let px = &row[(c * bpp) as usize..];
                    let (ox, oy) = (x.wrapping_add(c) as i32, y.wrapping_add(r) as i32);
                    if raw {
                        // The kernel's page-in: the stored value as it was,
                        // its first bytes the pixel's, the rest zero.
                        let n = (bpp as usize).min(8);
                        let top = guest_value(&px[..n]) << (8 * (8 - n));
                        to.store_raw(ox, oy, top.checked_shr(8 * (8 - to.v.len())).unwrap_or(0));
                        continue;
                    }
                    if let Some(ref f) = form {
                        let word = if swap {
                            let mut buf = [0u8; 16];
                            let n = (bpp as usize).min(buf.len());
                            buf[..n].copy_from_slice(&px[..n]);
                            f.swap_bytes(&mut buf[..n]);
                            f.decode(&buf[..n])
                        } else {
                            f.decode(px)
                        };
                        if obj.is_some() {
                            to.store_word(ox, oy, word);
                        } else {
                            self.dma_put_word(&to, ox as i64, oy as i64, word, f.is_index());
                        }
                        continue;
                    }
                    if let (true, Some(())) = (texel12, obj) {
                        to.store_word(ox, oy, decode_texel12(code, px, bpp != comps));
                        continue;
                    }
                    if obj.is_some() {
                        to.store_word(ox, oy, self.decode_pixel(code, px).unwrap_or(0));
                        continue;
                    }
                    self.dma_put(&to, ox as i64, oy as i64, px, code);
                }
            }
        }
        if direct {
            let (x0, y0) = (x as i32, y as i32);
            self.raster.run_now(|ctx| {
                if let Some(g) = &mut ctx.gpu {
                    g.upload_region(&to.v, x0, y0, x0.wrapping_add(w as i32 - 1), y0.wrapping_add(h as i32 - 1));
                }
            });
        }
    }
}

// Source format code 0x6c: a GL DMA image write of A, B, G, R bytes, one
// pixel a 4-byte word. ESTABLISHED from a model run: the software's payload
// carries the bytes in that order. INFERRED: that the board decodes the word
// in that order, from the image coming out right. Word 7 of the two observed
// writes differs in bits 29:25, which are ignored; every other bit must
// match, so an unseen form stays reported.
//
// Movie frames: the same A, B, G, R bytes under source format code 0x4c,
// with word 4 0x82233000. OBSERVED on the model: each 320x240 frame arrives
// as nine tiles covering it exactly, rows of 4 * width bytes with the rest
// of each source row skipped, first tile sent holding the first source rows.
// INFERRED from the picture: the byte order, that the source's first row is
// the top of the picture, and that the header's y counts up from the bottom
// of the window. What tells the board the rows run top down, and the window
// height its bottom-up y needs, remain unknown.

/// What a depth or stencil image write names (see dma_depth_stencil_write()).
#[derive(Clone, Copy, PartialEq)]
pub(super) enum DepthStencil {
    Depth,
    Stencil,
}

/// Whether hdr is the library's depth or stencil image write: format 0 and
/// type 4 (word 7 low bits 0x080, four bytes a pixel) with word 4's size
/// field 1 for depth and 0 for stencil.
///
/// ESTABLISHED as the library's request. How the board takes the words is unknown, so the model's
/// choices, each pinned by a test, are:
/// - stencil lives in a plane of its own, so a stencil write leaves the
///   colour and the depth word alone;
/// - a write passes the same clip-rectangle and window-ID tests as a GL
///   fragment;
/// - a write ignores the write mask (register 0x0452). The library sends a
///   full stencil mask before a stencil image, whatever glStencilMask says
///   (traced), so the choice shows only under glDepthMask(GL_FALSE);
/// - a depth write is always the 24-bit word, bits 23:0 of each value.
///
/// The library packs the stencil index at bits 23:16, as for the burst: one
/// image's strips go by DMA and its last rows by burst (traced).
pub(super) fn dma_depth_stencil_write(hdr: &[u32]) -> Option<DepthStencil> {
    if hdr[dma::HDR_CONTROL] & write::CODE_MASK != image::CODE_DEPTH_STENCIL {
        return None;
    }
    match (hdr[dma::HDR_FORMAT] >> dma::FMT_SIZE_SHIFT) & dma::FMT_SIZE_MASK {
        dma::FMT_SIZE_DEPTH => Some(DepthStencil::Depth),
        dma::FMT_SIZE_STENCIL => Some(DepthStencil::Stencil),
        _ => None,
    }
}

/// The draw-sentinel upload's pixel form: word 7's format and type through
/// the write table (pixel_write.rs), at the bytes a pixel its bpp field
/// names. None for a form the table does not take. Word 4's low byte is zero
/// in every write the library builds. The movie write (dmplay's frames:
/// code 0x4c under its own word 4) also sets *top_down.
///
/// The movie's picture is OBSERVED on the model: each 320x240 frame arrives
/// as nine tiles covering it exactly, rows of 4 * width bytes with the rest
/// of each source row skipped, first tile sent holding the first source
/// rows. INFERRED from the picture: the byte order, that the source's first
/// row is the top of the picture, and that the header's y counts up from
/// the bottom of the window. What tells the board the rows run top down,
/// and the window height its bottom-up y needs, remain unknown.
pub(super) fn dma_draw_sentinel_form(hdr: &[u32], top_down: &mut bool) -> Option<WriteForm> {
    let control = hdr[dma::HDR_CONTROL];
    let bpp = DMA_BPP[((control >> dma::BPP_SHIFT) & dma::BPP_MASK) as usize] as u32;

    *top_down = hdr[dma::HDR_FORMAT] == dma::MOVIE_FORMAT
        && (control & !dma::ABGR_CONTROL_IGNORED) == dma::MOVIE_CONTROL;
    if hdr[dma::HDR_FORMAT] & 0xff != 0 {
        return None;
    }
    write_form(control & write::CODE_MASK).filter(|form| form.bytes == bpp)
}

impl Board {
#[cfg(test)]
    /// The depth plane's word at plane pixel (x, y), which is in the plane.
    /// The destination's depth and stencil fields (Board::planes_in()).
    pub fn depth_load(&mut self, x: i64, y: i64) -> u32 {
        self.planes_in(x, y, x, y).depth.load_word(x as i32, y as i32).unwrap_or(0)
    }

    pub fn depth_store(&mut self, x: i64, y: i64, word: u32) {
        if self.gpu_blit_view(2, x, y, word, u32::MAX) {
            return;
        }
        self.planes_in(x, y, x, y).depth.store_word(x as i32, y as i32, word);
    }

    pub fn stencil_load(&mut self, x: i64, y: i64) -> u32 {
        self.planes_in(x, y, x, y).stencil.load1(x as i32, y as i32).unwrap_or(0) as u32
    }

    pub fn stencil_store(&mut self, x: i64, y: i64, value: u8) {
        if self.gpu_blit_view(3, x, y, value as u32, u32::MAX) {
            return;
        }
        self.planes_in(x, y, x, y).stencil.store1(x as i32, y as i32, value);
    }

    /// Stage the pixel bytes first so a failed source read cannot leave a
    /// partially painted rectangle. Entry lengths count pixels; row gaps advance
    /// the address cursor only while the current entry has bytes remaining.
    pub fn dma_draw_sentinel_short(&mut self, bus: &DmaBus, table: u64, seq: u64, hdr: &[u32]) {
        let mut e = [DmaEntry::default(); dma::MAX_PAGES];
        let x = hdr[dma::HDR_ORIGIN] & 0xffff;
        let y = hdr[dma::HDR_ORIGIN] >> 16;
        let w = hdr[dma::HDR_SIZE] & 0xffff;
        let h = if hdr[dma::HDR_SIZE] >> 16 != 0 { hdr[dma::HDR_SIZE] >> 16 } else { 0x10000 };
        let skip = hdr[dma::HDR_SKIP];
        let rowbytes = hdr[dma::HDR_ROWBYTES] & dma::ROWBYTES_MASK;
        let mut payload_len: u64 = 0;
        let mut pos: u64 = 0;
        let mut out: u64 = 0;
        let mut top_down = false;
        let depth_stencil = dma_depth_stencil_write(hdr);
        let form = dma_draw_sentinel_form(hdr, &mut top_down);
        let psize = if depth_stencil.is_some() { 4 } else { form.as_ref().map_or(0, |f| f.bytes) };
        // APPROXIMATION: the window's height, for a top-down write's bottom-up y,
        // taken from the clip box's last row; the header carries no height. A
        // capture with a scissor box smaller than the window would tell this
        // rule from the board's own.
        let rows: i64 = (self.gl_clip_box[1] & clip::BOX_FIELD_MASK) as i64 + 1;

        if psize == 0 {
            if self.dma_report(dma::REPORT_UPLOAD_SENTINEL) {
                crate::dlog!(
                    LogModule::Odyssey,
                    "sgi-odyssey: DMA upload to sentinel {:#x} with format {:#x} and control {:#x} is not modeled",
                    hdr[dma::HDR_DEST],
                    hdr[dma::HDR_FORMAT],
                    hdr[dma::HDR_CONTROL]
                );
            }
            return;
        }

        let Ok(n) = bus.entries(table, seq, &mut e) else {
            return;
        };
        payload_len += e[..n].iter().map(|e| e.len as u64).sum::<u64>();
        if w == 0
            || h == 0
            || rowbytes as u64 != (w as u64) * (psize as u64)
            || payload_len != (rowbytes as u64) * (h as u64)
        {
            crate::dlog!(LogModule::Odyssey, "sgi-odyssey: draw-sentinel DMA header at {:#x} disagrees with its payload", table);
            return;
        }

        let mut payload = vec![0u8; payload_len as usize];
        let mut i: usize = 0;
        let mut left: u32 = if n > 0 { e[0].len } else { 0 };
        for _r in 0..h {
            let mut got: u32 = 0;

            while got < rowbytes {
                if left == 0 {
                    i += 1;
                    pos = 0;
                    left = e[i].len;
                }
                let take = left.min(rowbytes - got);
                let at = (out + got as u64) as usize;
                if pos > u64::MAX - e[i].addr
                    || !bus.read(e[i].addr + pos, &mut payload[at..at + take as usize], true, seq)
                {
                    return;
                }
                got += take;
                pos += take as u64;
                left -= take;
            }
            if left != 0 {
                pos += skip as u64;
            }
            out += rowbytes as u64;
        }

        let swap = hdr[dma::HDR_CONTROL] & image::HEADER_SWAP != 0;
        for r in 0..h {
            for c in 0..w {
                let off = ((r as u64) * (rowbytes as u64) + (c as u64) * (psize as u64)) as usize;
                let src = &payload[off..];
                let px = (x as i64) + (c as i64) + self.win.origin[0] as i64;
                let py = (if top_down {
                    rows - (y as i64) - (h as i64) + (r as i64)
                } else {
                    (y as i64) + (h as i64) - 1 - (r as i64)
                }) + self.win.origin[1] as i64;
                if let Some(plane) = depth_stencil {
                    let value = be32(&src[..4]);

                    if self.pixel_allowed(px, py) {
                        if plane == DepthStencil::Depth {
                            self.depth_store(px, py, value & ODSY_DEPTH24_MAX);
                        } else {
                            self.stencil_store(px, py, (value >> ODSY_BURST_STENCIL_SHIFT) as u8);
                        }
                    }
                    continue;
                }
                let f = form.as_ref().expect("a form when not depth or stencil");
                let rgba = if swap {
                    let mut buf = [0u8; 16];
                    let n = (f.bytes as usize).min(buf.len());
                    buf[..n].copy_from_slice(&src[..n]);
                    f.swap_bytes(&mut buf);
                    f.decode(&buf[..n])
                } else {
                    f.decode(src)
                };
                let word = self.image_transfer(rgba, f.is_index());
                self.paint_pixel(px, py, word);
            }
        }
    }

    /// True the first time reason (dma::REPORT_*) comes up: report it then.
    pub fn dma_report(&mut self, reason: u32) -> bool {
        if self.diag.dma_read_reported & reason != 0 {
            return false;
        }
        self.diag.dma_read_reported |= reason;
        true
    }
}

const fn lay(code: u32, bytes: u8, from: [u8; 8]) -> DmaLayout {
    DmaLayout { code: code as u8, bytes, from, fields: [DmaField { chan: 0, width: 0, shift: 0 }; 4], plane: ReadPlane::Colour }
}

const fn fld(chan: u8, width: u8, shift: u8) -> DmaField {
    DmaField { chan, width, shift }
}

/// A packed layout: the fields of a `bytes`-byte big-endian word.
const fn pack(code: u32, bytes: u8, fields: [DmaField; 4]) -> DmaLayout {
    DmaLayout { code: code as u8, bytes, from: [0; 8], fields, plane: ReadPlane::Colour }
}

const NF: DmaField = fld(0, 0, 0);
const BZ: u8 = dma::BYTE_ZERO as u8;
const BI: u8 = dma::BYTE_INDEX as u8;
const BH: u8 = dma::BYTE_INDEX_HIGH as u8;
const BR: u8 = dma::BYTE_INDEX_OR_RED as u8;

/// Which sources a GL read header row applies to.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum ReadFrom {
    Any,
    /// A texture object, named by its board address.
    Object,
}

#[derive(Clone, Copy)]
pub(super) struct GlRead {
    pub class: u8,
    pub code: u8,
    pub from: ReadFrom,
    pub layout: DmaLayout,
}

const fn row(class: u8, code: u8, layout: DmaLayout) -> GlRead {
    GlRead { class, code, from: ReadFrom::Any, layout }
}

const fn object_row(class: u8, code: u8, layout: DmaLayout) -> GlRead {
    GlRead { class, code, from: ReadFrom::Object, layout }
}

/// GL reads by word 4's class and code (established as the library's
/// request; that the board returns the GL packing of the named format and
/// type is inferred). A row lists every format and type whose bytes are the
/// same under one header.
///
/// Packed rows quantise each channel of the plane word to the field's width
/// by keeping its top bits, which is how the model shows a narrow visual at
/// scanout (display_channel()). APPROXIMATION: the planes keep the byte that
/// was drawn, so for a 4/4/4/4 or 5/5/5/1 visual the stored value narrows
/// only here, and 10-bit fields repeat the byte's top bits into the low two;
/// how the board stores and widens a narrow pixel is unknown. A byte read
/// from a narrow visual (class 1 code 1, class 2 code 8) returns the plane's
/// byte as drawn, for the same reason.
///
/// A one- or two-channel luminance, alpha or red texture is stored with the
/// value in red, green and blue, so those rows return the red byte.
///
/// Class 0 code 0 and class 2 code 2 from a drawable are shared with stencil
/// and depth reads and are told apart by the field codes
/// (dma_read_layout()).
pub(super) static DMA_GL_READS: &[GlRead] = &[
    // Header class 0: one byte a pixel. A pixel the display shows as an
    // index returns its index, any other its red byte.
    row(0, 1, lay(1, 1, [BR, 0, 0, 0, 0, 0, 0, 0])),
    // Code 0: a texture's alpha, and a colour read when a drawable's field
    // codes call it one (dma_read_layout()). The red byte, as for any single
    // channel.
    row(0, 0, lay(0, 1, [BR, 0, 0, 0, 0, 0, 0, 0])),
    // Header class 1: two bytes a pixel, but code 1 is four.
    object_row(1, 0, lay(0, 2, [0, 3, 0, 0, 0, 0, 0, 0])), // LUMINANCE_ALPHA, UNSIGNED_BYTE
    row(1, 1, lay(1, 4, [0, 1, 2, 3, 0, 0, 0, 0])),        // RGBA, UNSIGNED_BYTE (5/5/5/1)
    row(1, 2, lay(2, 2, [0, 0, 0, 0, 0, 0, 0, 0])),        // ALPHA, LUMINANCE, RED: UNSIGNED_SHORT
    row(1, 3, pack(3, 2, [fld(3, 1, 15), fld(0, 5, 10), fld(1, 5, 5), fld(2, 5, 0)])), // BGRA, 1_5_5_5_REV
    row(1, 4, pack(4, 2, [fld(2, 5, 11), fld(1, 6, 5), fld(0, 5, 0), NF])),            // BGR, 5_6_5
    row(1, 5, pack(5, 2, [fld(2, 5, 11), fld(1, 5, 6), fld(0, 5, 1), fld(3, 1, 0)])), // BGRA, 5_5_5_1
    row(1, 6, pack(6, 2, [fld(3, 4, 12), fld(2, 4, 8), fld(1, 4, 4), fld(0, 4, 0)])), // RGBA, 4_4_4_4_REV
    row(1, 7, pack(7, 2, [fld(3, 4, 12), fld(0, 4, 8), fld(1, 4, 4), fld(2, 4, 0)])), // BGRA, 4_4_4_4_REV
    row(1, 8, pack(8, 2, [fld(2, 4, 12), fld(1, 4, 8), fld(0, 4, 4), fld(3, 4, 0)])), // BGRA, 4_4_4_4
    row(1, 9, pack(9, 2, [fld(3, 1, 15), fld(2, 5, 10), fld(1, 5, 5), fld(0, 5, 0)])), // RGBA, 1_5_5_5_REV
    row(1, 10, pack(10, 2, [fld(0, 5, 11), fld(1, 6, 5), fld(2, 5, 0), NF])),          // RGB, 5_6_5
    row(1, 12, pack(12, 2, [fld(0, 5, 11), fld(1, 5, 6), fld(2, 5, 1), fld(3, 1, 0)])), // RGBA, 5_5_5_1
    row(1, 13, pack(13, 2, [fld(0, 4, 12), fld(1, 4, 8), fld(2, 4, 4), fld(3, 4, 0)])), // RGBA, 4_4_4_4
    row(1, 14, lay(14, 2, [BH, BI, 0, 0, 0, 0, 0, 0])),                                  // COLOR_INDEX, UNSIGNED_SHORT
    // Header class 2: the RGBA 8/8/8/8 and 10/10/10/2 windows and
    // luminance-alpha 12 textures.
    row(2, 0, pack(0, 4, [fld(0, 10, 22), fld(1, 10, 12), fld(2, 10, 2), fld(3, 2, 0)])), // RGBA, 10_10_10_2
    row(2, 1, lay(1, 3, [0, 1, 2, 0, 0, 0, 0, 0])),                                       // RGB, UNSIGNED_BYTE
    row(2, 2, lay(2, 4, [3, 0, 1, 2, 0, 0, 0, 0])),                                       // BGRA, 8_8_8_8_REV
    row(2, 3, lay(3, 3, [2, 1, 0, 0, 0, 0, 0, 0])),                                       // BGR, UNSIGNED_BYTE
    row(2, 4, lay(4, 4, [2, 1, 0, 3, 0, 0, 0, 0])),                                       // BGRA, UNSIGNED_BYTE
    row(2, 5, lay(5, 4, [0, 0, 3, 3, 0, 0, 0, 0])),                                       // LUMINANCE_ALPHA, UNSIGNED_SHORT
    row(2, 6, lay(6, 2, [0, 3, 0, 0, 0, 0, 0, 0])),                                       // LUMINANCE_ALPHA, UNSIGNED_BYTE
    row(2, 8, lay(8, 4, [0, 1, 2, 3, 0, 0, 0, 0])),                                       // RGBA, UNSIGNED_BYTE
    row(2, 9, pack(9, 2, [fld(2, 5, 11), fld(1, 6, 5), fld(0, 5, 0), NF])),               // BGR, 5_6_5
    row(2, 10, pack(10, 2, [fld(0, 5, 11), fld(1, 6, 5), fld(2, 5, 0), NF])),             // RGB, 5_6_5
    row(2, 11, lay(11, 4, [3, 2, 1, 0, 0, 0, 0, 0])),                                     // ABGR, UNSIGNED_BYTE
    row(2, 12, pack(12, 4, [fld(3, 2, 30), fld(2, 10, 20), fld(1, 10, 10), fld(0, 10, 0)])), // RGBA, 2_10_10_10_REV
    // Header class 3: the RGBA 12/12/12/12 window. The model keeps eight
    // bits a channel, so a byte read returns them as stored and a 16-bit
    // read replicates each byte. APPROXIMATION: how the board narrows a
    // 12-bit channel to eight bits is unknown.
    row(3, 1, lay(1, 4, [0, 1, 2, 3, 0, 0, 0, 0])),  // RGBA, UNSIGNED_BYTE
    row(3, 2, lay(2, 3, [0, 1, 2, 0, 0, 0, 0, 0])),  // RGB, UNSIGNED_BYTE
    row(3, 3, pack(3, 4, [fld(3, 2, 30), fld(2, 10, 20), fld(1, 10, 10), fld(0, 10, 0)])), // RGBA, 2_10_10_10_REV
    row(3, 5, lay(5, 8, [3, 3, 2, 2, 1, 1, 0, 0])),  // ABGR, UNSIGNED_SHORT
    row(3, 6, lay(6, 4, [3, 2, 1, 0, 0, 0, 0, 0])),  // ABGR, UNSIGNED_BYTE
    row(3, 7, lay(7, 3, [2, 1, 0, 0, 0, 0, 0, 0])),  // BGR, UNSIGNED_BYTE
    row(3, 8, lay(8, 6, [0, 0, 1, 1, 2, 2, 0, 0])),  // RGB, UNSIGNED_SHORT
    row(3, 9, lay(9, 8, [0, 0, 1, 1, 2, 2, 3, 3])),  // RGBA, UNSIGNED_SHORT
    // Header class 4: RGBA textures of 13 channel bits.
    row(4, 0, lay(0, 8, [0, 0, 1, 1, 2, 2, 3, 3])),  // RGBA, UNSIGNED_SHORT
    row(4, 2, lay(2, 4, [0, 1, 2, 3, 0, 0, 0, 0])),  // RGBA, UNSIGNED_BYTE
];

/// A depth read from a drawable under header class 1 code 0, two bytes a
/// pixel (DEPTH_COMPONENT, UNSIGNED_SHORT). The library sends it for windows
/// whose visual is RGBA 12/12/12/12. The bytes are the 16-bit form of the
/// plane's depth word: exponent in bits 15:10, the top ten mantissa bits
/// below.
///
/// ESTABLISHED as the library's request; that the board returns the plane's own 16-bit form is INFERRED.
/// MODEL CHOICE: the plane holds a 24-bit word whatever the visual, so a
/// depth written by the 16-bit form (always stored as 24 bits, see
/// dma_depth_stencil_write()) reads back near zero, and that visual's depth
/// does not round-trip; the model does not identify those windows.
pub(super) static DMA_DEPTH16: DmaLayout =
    DmaLayout { code: 0, bytes: 2, from: [0; 8], fields: [NF; 4], plane: ReadPlane::Depth16 };

/// A depth read under class 2 code 2 with field codes (0,0) or (4,0), four
/// bytes a pixel (DEPTH_COMPONENT, UNSIGNED_INT): the plane's 24-bit word.
pub(super) static DMA_DEPTH32: DmaLayout =
    DmaLayout { code: 2, bytes: 4, from: [0; 8], fields: [NF; 4], plane: ReadPlane::Depth32 };

/// A stencil read under class 0 code 0 with field codes (4,0), one byte a
/// pixel (STENCIL_INDEX, UNSIGNED_BYTE). MODEL CHOICE: the stencil byte
/// comes from the model's own stencil plane; where the board keeps it inside
/// a stored pixel is unknown.
pub(super) static DMA_STENCIL: DmaLayout =
    DmaLayout { code: 0, bytes: 1, from: [0; 8], fields: [NF; 4], plane: ReadPlane::Stencil };

/// X reads, by word 7's format byte: the upload decode run backwards. The
/// luminance code is not invertible and no read of it has been seen.
pub(super) static DMA_X_LAYOUTS: [DmaLayout; 4] = [
    lay(image::CODE_ABGR, 4, [BZ, 2, 1, 0, 0, 0, 0, 0]),
    lay(image::CODE_RGBA, 4, [0, 1, 2, 3, 0, 0, 0, 0]),
    lay(image::CODE_RGB, 3, [0, 1, 2, 0, 0, 0, 0, 0]),
    lay(image::CODE_CI, 1, [BI, 0, 0, 0, 0, 0, 0, 0]),
];

/// X reads whose word 7 names a packed type (bits 8:5 nonzero beyond the
/// byte types), by the whole write code (write::CODE_MASK): the write
/// table's packing (pixel_write.rs) run backwards. The X server's 30-bit
/// TrueColor visual saves screen pixels as 0x10c, ABGR 2_10_10_10_REV
/// (traced: the Motif text cursor's save-under in nedit), and puts them
/// back under the same code.
pub(super) static DMA_X_PACKED: [(u32, DmaLayout); 2] = [
    (0x10c, pack(0x0c, 4, [fld(3, 2, 30), fld(2, 10, 20), fld(1, 10, 10), fld(0, 10, 0)])), // ABGR, 2_10_10_10_REV
    (0x10b, pack(0x0b, 4, [fld(0, 10, 22), fld(1, 10, 12), fld(2, 10, 2), fld(3, 2, 0)])),  // RGBA, 10_10_10_2
];

/// Whether a read header's class and code are sent both for a colour read
/// and for a depth or stencil read.
fn shared_depth_code(cls: u32, code: u32) -> bool {
    (cls == 0 && code == 0) || (cls == 2 && code == 2)
}

/// A one-byte colour index read: the plane word's low byte, refused for a
/// pixel shown as a colour.
pub(super) static DMA_GL_INDEX_BYTE: DmaLayout = lay(0, 1, [BI, 0, 0, 0, 0, 0, 0, 0]);

impl Board {
    /// The read's layout, or None (reported once) when it is not modeled.
    pub fn dma_read_layout(&mut self, hdr: &[u32], bpp: u32) -> Option<&'static DmaLayout> {
        let xcode = hdr[dma::HDR_CONTROL] & image::CODE_MASK;
        let fmt = hdr[dma::HDR_FORMAT];
        let cls = fmt & dma::FMT_CLASS_MASK;
        let code = (fmt >> dma::FMT_CODE_SHIFT) & dma::FMT_CODE_MASK;
        let drawable = hdr[dma::HDR_DEST] & dma::SENTINEL != 0;
        let mut l: Option<&'static DmaLayout> = None;

        let wide = hdr[dma::HDR_CONTROL] & write::CODE_MASK;

        if wide > image::CODE_MASK {
            l = DMA_X_PACKED.iter().find(|(c, _)| *c == wide).map(|(_, t)| t);
        } else if xcode != 0 {
            for t in DMA_X_LAYOUTS.iter() {
                if t.code as u32 == xcode {
                    l = Some(t);
                }
            }
        } else if drawable && shared_depth_code(cls, code) {
            // Class 0 code 0 and class 2 code 2 are each sent for a colour
            // read and for a stencil or 32-bit depth read. Word 4's two field
            // codes (bits 23:20, 27:24) tell them apart: (4,0) is a stencil byte or a depth word, (0,0) a depth
            // word, and the colour pairs are (6,2), (2,2), (3,2), (7,3) and
            // (2,0).
            let fields = ((fmt >> 20) & 0xf, (fmt >> 24) & 0xf);

            if cls == 2 && (fields == (4, 0) || fields == (0, 0)) {
                l = Some(&DMA_DEPTH32);
            } else if cls == 0 && fields == (4, 0) {
                l = Some(&DMA_STENCIL);
            } else if cls == 0 && fields == (0, 0) {
                // A stencil read of a storage-2 window or a colour index read
                // of a storage-0 window; the header alone does not separate
                // them. GL reads indices only from an index window, so the
                // display mode of the window at the read's origin does: an
                // RGB window's read is its stencil (piglit's
                // hiz-stencil-read-window tests pass on a V10).
                let x = (hdr[dma::HDR_ORIGIN] & 0xffff) as i32 + self.win.read_origin[0];
                let y = (hdr[dma::HDR_ORIGIN] >> 16) as i32 + self.win.read_origin[1];
                let id = self.main_id(x as u32, y as u32);
                l = Some(if self.display_group(id) < ODSY_GAMMA_GROUP { &DMA_GL_INDEX_BYTE } else { &DMA_STENCIL });
            } else {
                if !(cls == 2 && matches!(fields, (6, 2) | (2, 2) | (3, 2) | (7, 3) | (2, 0))) && self.dma_report(dma::REPORT_UNLISTED_FIELDS) {
                    crate::dlog!(
                        LogModule::Odyssey,
                        "sgi-odyssey: DMA read with word 4 {:#x} (class {}, code {}) has field codes that are not known; served as colour",
                        fmt, cls, code
                    );
                }
                l = DMA_GL_READS.iter().find(|t| t.class as u32 == cls && t.code as u32 == code).map(|t| &t.layout);
            }
        } else if drawable && cls == 1 && code == 0 {
            l = Some(&DMA_DEPTH16);
        } else {
            for t in DMA_GL_READS.iter() {
                if t.class as u32 == cls && t.code as u32 == code && (t.from == ReadFrom::Any || !drawable) {
                    l = Some(&t.layout);
                }
            }
        }
        if let Some(t) = l {
            if t.bytes as u32 == bpp {
                return Some(t);
            }
        }
        if self.dma_report(dma::REPORT_LAYOUT) {
            crate::dlog!(
                LogModule::Odyssey,
                "sgi-odyssey: DMA read with format byte {:#x}, word 4 {:#x} (class {}, code {}) at {} bytes a pixel is not modeled",
                xcode, fmt, cls, code, bpp
            );
        }
        None
    }

    /// Resolve word 0 to the read's source: the header's fields of its
    /// surface (Board::dma_fields()). False, reported once, for a drawable
    /// read the model does not know.
    pub fn dma_read_source(&mut self, hdr: &[u32], src: &mut DmaSource) -> bool {
        let base = hdr[dma::HDR_DEST];
        let fmt = hdr[dma::HDR_FORMAT];
        let selector = (fmt >> dma::FMT_SELECTOR_SHIFT) & dma::FMT_SELECTOR_MASK;

        if base & dma::SENTINEL != 0 && !(base == dma::SENTINEL_READ && selector == dma::FMT_SELECTOR_READ) && !(base == dma::SENTINEL_DRAW && selector == dma::FMT_SELECTOR_DRAW) {
            if self.dma_report(dma::REPORT_SENTINEL) {
                crate::dlog!(LogModule::Odyssey, "sgi-odyssey: DMA read of sentinel {:#x} with word 4 {:#x} is not modeled", base, fmt);
            }
            return false;
        }
        // On the GPU unit the read's own rectangle comes back below
        // (dma_from_board), not the whole drawing.
        let (fields, drawable) = self.dma_fields(hdr, true, !self.gpu_unit());
        let a = fields[0].v;
        // Depth and stencil through the A field's place: a 24-bit word and
        // its stencil byte (field.rs).
        let mem = self.vram_ptr();
        let depth_at = |kind: Kind, off: i64| {
            let mut v = a;
            v.kind = kind;
            Rows::new(mem, v.shifted(off))
        };
        src.fields = fields;
        src.depth = depth_at(Kind::Z24, 0);
        src.stencil = depth_at(Kind::Byte, 3);
        src.drawable = drawable;
        src.front = fmt & dma::FMT_FRONT != 0;
        src.x = (hdr[dma::HDR_ORIGIN] & 0xffff) as i64;
        src.y = (hdr[dma::HDR_ORIGIN] >> 16) as i64;
        if drawable {
            src.x += self.win.read_origin[0] as i64;
            src.y += self.win.read_origin[1] as i64;
        }
        true
    }

    /// Source pixel (x, y) as the model's word: from a drawable, the field of
    /// the buffer its window shows for a front read (the other for a back),
    /// otherwise the A field for front and B for back.
    pub fn dma_read_pixel(&mut self, src: &DmaSource, x: i64, y: i64) -> u32 {
        let b = if src.drawable { self.read_buffer(src.front, x, y) as usize } else { (!src.front) as usize };
        src.fields[b & 1].load_word(x as i32, y as i32).unwrap_or(0)
    }

    /// Whether the bound read drawable is off screen (a pixel buffer): the
    /// base 0x609 names is not the frame buffer the scan-out shows (PB&J
    /// entry 0x2801).
    pub fn read_drawable_offscreen(&self) -> bool {
        let base = self.read_word & !ODSY_DRAW_WORD_STATE;
        let screen = self.pbj(super::frame::pbj::PIXEL_BASE);

        screen != 0 && base != 0 && base != screen
    }

    /// The colour buffer, 0 or 1, that a GL read of pixel (x, y) names by
    /// its front bit (word 4 bit 31 of the read header). `front` is logical.
    ///
    /// A window's logical front is the buffer its id displays and its back
    /// the other: the draw mask the kernel sends is absolute, with front and
    /// back exchanged once the window has swapped, so a front draw lands in
    /// the displayed buffer.
    ///
    /// ESTABLISHED: the
    /// kernel alone writes bit 31 of the buffer registers 0x608 and 0x609, and
    /// sets it when the drawable's pane has a zero swap halfword; it sends the
    /// draw mask unchanged then, and with front and back exchanged (bit 31
    /// clear) once the halfword is nonzero. A pixel buffer's pane is an
    /// ordinary pane, so a double-buffered pixel buffer swaps like a window.
    /// INFERRED: a read with header bit 31 set returns the buffer a front draw
    /// mask writes, for a window and a pixel buffer alike. A pixel buffer has
    /// no on-screen id, so the model follows bit 31 of 0x609: set means front
    /// is buffer 0, clear means buffer 1, whatever the ids under the pixel
    /// buffer's plane coordinates display. UNKNOWN: how the board encodes bit
    /// 31 of 0x609 together with the header's bit 31. Windows keep the
    /// displayed-buffer rule, which gives the same buffer as the swap state
    /// does; the model has no swap state of its own.
    pub fn read_buffer(&mut self, front: bool, x: i64, y: i64) -> u32 {
        if self.read_drawable_offscreen() {
            let buffer_0_is_front = self.read_word & ODSY_DRAW_WORD_STATE != 0;

            return if front == buffer_0_is_front { 0 } else { 1 };
        }
        let id = self.main_id(x as u32, y as u32);
        let shown = self.front.lock().displayed_buffer.checked_shr(id).unwrap_or(0) & 1;

        if front { shown } else { shown ^ 1 }
    }
}

impl DmaBus {
    /// Map piece p at guest address addr: an entry is one physical extent, so
    /// the pages it runs over are consecutive.
    pub fn map_piece(&self, p: &mut DmaPiece, addr: u64) -> Result<(), DmaError> {
        let first = addr & !(dma::PAGE_SIZE - 1);
        let npages = (addr - first + p.len as u64).div_ceil(dma::PAGE_SIZE) as u32;
        let mut pages = vec![0u64; npages as usize];
        assert!(npages as usize <= dma::PIECE_PAGES);
        for (i, pg) in pages.iter_mut().enumerate() {
            *pg = first + (i as u64) * dma::PAGE_SIZE;
        }
        let pl = DmaPageList { addr: pages, npages, page_size: dma::PAGE_SIZE as u32 };
        p.at = addr - first;
        self.map(&mut p.map, &pl, p.at, p.len as u64, DmaDirection::FromDevice, false, 0)
    }
}

/// Channel `chan` of plane word 0xRRGGBBAA as a `width`-bit field: the top
/// bits for a narrower field, the byte's top bits repeated below for a wider
/// one (see DMA_GL_READS).
pub(super) fn field_value(word: u32, chan: u32, width: u32) -> u32 {
    let c = (word >> (24 - 8 * chan)) & 0xff;

    if width <= 8 { c >> (8 - width) } else { (c << (width - 8)) | (c >> (16 - width)) }
}

impl Board {
    /// Pack the read's rectangle into out, host row by host row, rowbytes each.
    /// A colour-index byte is the plane word itself. From a drawable it is
    /// taken only where scanout would take that word as an index: a
    /// colour-buffer pixel whose main drawable's display mode is an index
    /// group, with a word within eight bits; anything else refuses the whole
    /// read, reported once. From board memory named by address there is no
    /// window to ask, and the byte is the field's as it stands: the X server
    /// saves screen pixels this way (the text cursor's save-under) and puts
    /// them back with an image write. A colour layout over an index-mode
    /// pixel returns the raw index word's bytes as colour and is reported
    /// once: no inverse colormap is applied.
    pub fn dma_read_pack(&mut self, src: &DmaSource, l: &DmaLayout, w: u32, h: u32, bottom_up: bool, out: &mut [u8]) -> bool {
        let packed = l.fields[0].width != 0;
        let first = l.from[0] as u32;
        let index_read = !packed && (first == dma::BYTE_INDEX || first == dma::BYTE_INDEX_HIGH);
        let index_or_red = !packed && first == dma::BYTE_INDEX_OR_RED;
        let index_max: u32 = if first == dma::BYTE_INDEX_HIGH { 0xfff } else { 0xff };
        let mut o: usize = 0;

        // Whole colour bytes from one buffer for every pixel: no window to
        // ask, so no look at the pixel's id either.
        if l.plane == ReadPlane::Colour && !packed && !index_read && !index_or_red
            && l.from[..l.bytes as usize].iter().all(|&f| f as u32 <= dma::BYTE_ZERO)
            && (!src.drawable || self.read_drawable_offscreen())
        {
            let b = if src.drawable { self.read_buffer(src.front, src.x, src.y) as usize } else { (!src.front) as usize };
            let field = src.fields[b & 1];
            let n = l.bytes as usize;
            for r in 0..h {
                let y = src.y + if bottom_up { h - 1 - r } else { r } as i64;
                for c in 0..w {
                    let word = field.load_word((src.x + c as i64) as i32, y as i32).unwrap_or(0);
                    for (d, &from) in out[o..o + n].iter_mut().zip(&l.from[..n]) {
                        *d = if from as u32 == dma::BYTE_ZERO { 0 } else { (word >> (24 - 8 * from as u32)) as u8 };
                    }
                    o += n;
                }
            }
            return true;
        }

        for r in 0..h {
            let board_row = if bottom_up { h - 1 - r } else { r };

            for c in 0..w {
                let x = src.x + c as i64;
                let y = src.y + board_row as i64;
                if l.plane != ReadPlane::Colour {
                    let n = l.bytes as usize;
                    let (xi, yi) = (x as i32, y as i32);
                    let depth = src.depth.load_word(xi, yi).unwrap_or(0);
                    let word = match l.plane {
                        ReadPlane::Depth16 => super::depth_word::word16_from_word24(depth),
                        ReadPlane::Depth32 => depth & ODSY_DEPTH24_MAX,
                        _ => src.stencil.load1(xi, yi).unwrap_or(0) as u32,
                    };

                    out[o..o + n].copy_from_slice(&word.to_be_bytes()[4 - n..]);
                    o += n;
                    continue;
                }
                let word = self.dma_read_pixel(src, x, y);
                let mut group = ODSY_GAMMA_GROUP;

                if src.drawable {
                    let id = self.main_id(x as u32, y as u32);
                    group = self.display_group(id);
                }
                let indexed = index_read || (index_or_red && group < ODSY_GAMMA_GROUP);

                if indexed && src.drawable && (group >= ODSY_GAMMA_GROUP || word > index_max) {
                    if self.dma_report(dma::REPORT_INDEX) {
                        crate::dlog!(
                            LogModule::Odyssey,
                            "sgi-odyssey: DMA index read at ({}, {}) finds word {:#x} in display-mode group {}, not an eight-bit index",
                            x, y, word, group
                        );
                    }
                    return false;
                }
                if !indexed && group < ODSY_GAMMA_GROUP && self.dma_report(dma::REPORT_COLOUR_OVER_INDEX) {
                    crate::dlog!(
                        LogModule::Odyssey,
                        "sgi-odyssey: DMA colour read at ({}, {}) finds an index pixel (display-mode group {}); its word {:#x} is returned as colour",
                        x, y, group, word
                    );
                }
                if packed {
                    let mut v: u32 = 0;

                    for f in l.fields.iter().filter(|f| f.width != 0) {
                        v |= field_value(word, f.chan as u32, f.width as u32) << f.shift;
                    }
                    out[o..o + l.bytes as usize].copy_from_slice(&v.to_be_bytes()[4 - l.bytes as usize..]);
                    o += l.bytes as usize;
                    continue;
                }
                for &from in &l.from[..l.bytes as usize] {
                    let from = from as u32;

                    out[o] = if from == dma::BYTE_INDEX {
                        word as u8
                    } else if from == dma::BYTE_INDEX_HIGH {
                        (word >> 8) as u8
                    } else if from == dma::BYTE_INDEX_OR_RED {
                        if indexed { word as u8 } else { (word >> 24) as u8 }
                    } else if from == dma::BYTE_ZERO {
                        0
                    } else {
                        (word >> (24 - 8 * from)) as u8
                    };
                    o += 1;
                }
            }
        }
        true
    }

    /// Write the packed payload into the table's entries: rowbytes bytes a host
    /// row, moving to the next entry when one is used up, then skipping skip
    /// uncounted bytes, exactly as an upload reads its source. Every piece is
    /// mapped before any byte is written, so a table that fails to map writes
    /// nothing. No byte outside the pieces is touched.
    pub fn dma_read_write(&mut self, bus: &DmaBus, e: &[DmaEntry], rowbytes: u32, h: u32, skip: u32, payload: &mut [u8]) -> bool {
        let n = e.len();
        let mut pieces: Vec<DmaPiece> = Vec::new();
        let mut pos: u64 = 0;
        let mut done: u64 = 0;
        let mut left: u32 = if n > 0 { e[0].len } else { 0 };
        let mut ok = true;
        let mut i: usize = 0;

        let mut r: u32 = 0;
        while r < h && ok {
            let mut got: u32 = 0;

            while got < rowbytes {
                let mut p = DmaPiece::default();

                if left == 0 {
                    // Checked by the caller: the entries hold exactly h rows.
                    i += 1;
                    pos = 0;
                    left = e[i].len;
                }
                p.len = left.min(rowbytes - got);
                p.src = done;
                let plen = p.len;
                let mapped = bus.map_piece(&mut p, e[i].addr + pos);
                pieces.push(p);
                if mapped.is_err() {
                    ok = false;
                    break;
                }
                got += plen;
                done += plen as u64;
                pos += plen as u64;
                left -= plen;
            }
            if left != 0 {
                pos += skip as u64;
            }
            r += 1;
        }
        for p in pieces.iter_mut() {
            if ok {
                let a = p.src as usize;
                if !p.map.copy(p.at, &mut payload[a..a + p.len as usize], true) {
                    ok = false;
                }
            }
            p.map.unmap();
        }
        if !ok && self.dma_report(dma::REPORT_WRITE) {
            crate::dlog!(LogModule::Odyssey, "sgi-odyssey: DMA read's host pages could not all be written");
        }
        ok
    }

    /// A board-to-host transfer (word 7 bit 24): read the header's rectangle from
    /// its source and write it, laid out as the header says, into the table's
    /// entries. Any refusal is reported once and writes nothing to the guest; the
    /// caller still raises DMA-done when bit 31 asks for it. The payload is in
    /// guest memory before this returns.
    pub fn dma_from_board(&mut self, bus: &DmaBus, table: u64, seq: u64, hdr: &[u32]) {
        let mut e = [DmaEntry::default(); dma::MAX_PAGES];
        let w = hdr[dma::HDR_SIZE] & 0xffff;
        let h = if hdr[dma::HDR_SIZE] >> 16 != 0 { hdr[dma::HDR_SIZE] >> 16 } else { 0x10000 };
        let skip = hdr[dma::HDR_SKIP];
        let rowbytes = hdr[dma::HDR_ROWBYTES] & dma::ROWBYTES_MASK;
        let bpp = DMA_BPP[((hdr[dma::HDR_CONTROL] >> dma::BPP_SHIFT) & dma::BPP_MASK) as usize] as u32;
        let mut src = DmaSource::default();
        let mut total: u64 = 0;

        // The kernel's page-out reads the stored bytes as they are.
        let raw = dma_raw(hdr, bpp) || dma_raw64(hdr, bpp);

        let l = if raw { None } else { self.dma_read_layout(hdr, bpp) };
        if (!raw && l.is_none()) || !self.dma_read_source(hdr, &mut src) {
            return;
        }
        if self.gpu_unit() {
            // What the read covers, current in the mirror.
            let (x0, y0, x1, y1) = (src.x, src.y, src.x + w as i64 - 1, src.y + h as i64 - 1);
            let (y0, y1) = self.read_strips.rows([src.fields[0].v, src.fields[1].v], x0, w, y0, y1);
            let planes = super::pipe::backend::DestMem { colour: src.fields, depth: src.depth, stencil: src.stencil, did: src.fields[0], overlay: src.fields[1] };
            self.gpu_read_back(&planes, x0, y0, x1, y1, super::gpu_unit::Observation::DmaRead);
        }
        let Ok(n) = bus.entries(table, seq, &mut e) else {
            return;
        };
        total += e[..n].iter().map(|e| e.len as u64).sum::<u64>();
        if rowbytes as u64 != (w as u64) * (bpp as u64) || total != (rowbytes as u64) * (h as u64) {
            if self.dma_report(dma::REPORT_SHAPE) {
                crate::dlog!(
                    LogModule::Odyssey,
                    "sgi-odyssey: DMA read header at {:#x} disagrees with itself: {}x{} at {} bytes a pixel, {} bytes a row, {} bytes in its entries",
                    table, w, h, bpp, rowbytes, total
                );
            }
            return;
        }
        let mut payload = vec![0u8; total as usize];
        if raw {
            for r in 0..h {
                for c in 0..w {
                    let f = src.fields[(!src.front) as usize];
                    let v = f.load_raw((src.x + c as i64) as i32, (src.y + r as i64) as i32);
                    let off = ((r as u64) * (rowbytes as u64) + (c as u64) * (bpp as u64)) as usize;
                    // The field's bytes then zeros, as many as the pixel has.
                    let n = (bpp as usize).min(8);
                    let top = v.checked_shl(8 * (8 - f.v.len())).unwrap_or(0);
                    put_guest_value(top >> (8 * (8 - n)), &mut payload[off..off + n]);
                }
            }
            if self.dma_read_write(bus, &e[..n], rowbytes, h, skip, &mut payload) {
                crate::dlog!(LogModule::Odyssey, "sgi-odyssey: DMA read: seq {} source {:#x} at {},{} {}x{} wrote {} bytes", seq, hdr[dma::HDR_DEST], src.x, src.y, w, h, total);
            }
            return;
        }
        let l = l.unwrap();
        if !self.dma_read_pack(&src, l, w, h, hdr[dma::HDR_CONTROL] & dma::BOTTOM_UP != 0, &mut payload) {
            return;
        }
        if !self.dma_read_write(bus, &e[..n], rowbytes, h, skip, &mut payload) {
            return;
        }
        crate::dlog!(LogModule::Odyssey, "sgi-odyssey: DMA read: seq {} source {:#x} at {},{} {}x{} wrote {} bytes", seq, hdr[dma::HDR_DEST], src.x, src.y, w, h, total);
    }

    /// A 0xe01/0xe03 descriptor: read the table's header, move the pixels, and
    /// raise the DMA-done interrupt when the header asks for it. A header with
    /// word 7 bit 24 set is a read; any other names its destination in word 0:
    /// the colour buffer the screen shows, or an off-screen object whose row
    /// length is word 2's (16-pixel units), created when no select named it
    /// first. A zero word 0 names no buffer and is refused. An upload to a
    /// sentinel (GL's DMA image write) is accepted only by the draw-sentinel
    /// adapter. The 0xe03 opcode is reported and not performed.
    pub fn dma_descriptor(&mut self, readback: bool) {
        let table = dma_table_address(self.cmd.operand[0], self.cmd.operand[1]);
        crate::pf_scope!(crate::perfetto::events::ODSY_DMA, table);
        self.dma_seq += 1;
        let seq = self.dma_seq;
        let bus = DmaBus {
            mem: self.guest.clone(),
            trace_sequence: self.trace_sequence.wrapping_sub(1),
        };
        let mut raw = [0u8; dma::TABLE_HEADER as usize];
        let mut hdr = [0u32; dma::HDR_WORDS];

        if !bus.read(table, &mut raw, true, seq) {
            return;
        }
        for i in 0..dma::HDR_WORDS {
            hdr[i] = be32(&raw[i * 4..][..4]);
        }
        if self.trace.on(super::trace::TRACE_DMA) {
            let what = if readback {
                "readback"
            } else if hdr[dma::HDR_CONTROL] & dma::TO_HOST != 0 {
                "to host"
            } else if hdr[dma::HDR_DEST] & dma::SENTINEL != 0 {
                "sentinel"
            } else {
                "upload"
            };
            self.trace_dma(seq, what, table, &hdr);
        }
        if readback {
            if !self.diag.dma_readback_reported {
                self.diag.dma_readback_reported = true;
                crate::dlog!(LogModule::Odyssey, "sgi-odyssey: DMA opcode 0xe03 (buffer {:#x}) is not modeled", hdr[dma::HDR_DEST]);
            }
        } else if hdr[dma::HDR_CONTROL] & dma::TO_HOST != 0 {
            self.dma_from_board(&bus, table, seq, &hdr);
        } else if hdr[dma::HDR_DEST] & dma::SENTINEL != 0 {
            if hdr[dma::HDR_DEST] == dma::SENTINEL_DRAW {
                self.dma_draw_sentinel_short(&bus, table, seq, &hdr);
            } else if self.dma_report(dma::REPORT_UPLOAD_SENTINEL) {
                crate::dlog!(
                    LogModule::Odyssey,
                    "sgi-odyssey: DMA upload to sentinel {:#x} with word 4 {:#x} is not modeled",
                    hdr[dma::HDR_DEST],
                    hdr[dma::HDR_FORMAT]
                );
            }
        } else if hdr[dma::HDR_DEST] == 0 {
            crate::dlog!(LogModule::Odyssey, "sgi-odyssey: DMA header at {:#x} names no destination buffer", table);
        } else {
            self.dma_to_buffer(&bus, table, seq, &hdr);
        }
        if hdr[dma::HDR_CONTROL] & dma::IRQ_REQUEST != 0 {
            self.dma_done();
        }
    }
}

// The raster-position query: the library sends 0x4c0 + kind with the same
// count, fence and sequence as the current-value query (kind 0); kind 3 is
// glRasterPos's update. After it completes the library copies the record at
// query base + 0x93c into the raster colour (RGBA context) or the one at
// + 0x928 (colour-index context), and the record at + 0x950 into the raster
// texture coordinate.
//
// The raster index, colour and texture coordinate are a latch, taken when
// the last block (0x3cfb) of glRasterPos's position stream arrives, and
// kind 3 answers from the latch, not from the colour current when the
// query is processed: the library defers the query past later glColor
// calls. That the
// board latches, and at 0x3cfb, is INFERRED; the library's reliance on it
// is ESTABLISHED. Before any latch the records hold the GL initial values
// (colour white, index 1). Kind 0 answers the live records.
//
// APPROXIMATION: the lit case is UNKNOWN. The library computes a lit raster
// position on the host and sends the board nothing to light, so the latch
// takes the current colour unlit, and the texture coordinate untransformed.
// Kinds 1 and 2 are not modeled.

pub(super) static QUERY_OFFSET: [u32; 5] = [0x900, 0x914, 0x928, 0x950, 0x978];

/// Public initial values: index 1, colour white, normal +Z, edge true.
pub(super) static QUERY_DEFAULTS: [[u32; 5]; 5] = [
    [gl_cmd::COLOR_INDEX, 1, 0, 0, 0],
    [gl_cmd::COLOR_3F, ODSY_F32_ONE, ODSY_F32_ONE, ODSY_F32_ONE, 0],
    [gl_cmd::NORMAL_3F, 0, 0, ODSY_F32_ONE, 0],
    [gl_cmd::TEXCOORD_2F, 0, 0, 0, 0],
    [gl_cmd::EDGE_FLAG_TRUE, 0, 0, 0, 0],
];

impl Board {
    pub fn query_records_reset(&mut self) {
        self.query.current = QUERY_DEFAULTS;
        self.query.current_valid = 0x1f;
        self.query.latched = QUERY_DEFAULTS;
        self.query.latched_valid = 0x1f;
    }

    /// The raster position's stream has arrived: keep the current index,
    /// colour and texture coordinate for the kind-3 query.
    pub fn query_raster_latch(&mut self) {
        for rec in [ODSY_QUERY_INDEX, ODSY_QUERY_COLOUR, ODSY_QUERY_TEXCOORD] {
            self.query.latched[rec as usize] = self.query.current[rec as usize];
            let bit = 1u32 << rec;
            self.query.latched_valid = (self.query.latched_valid & !bit) | (self.query.current_valid & bit);
        }
    }

    pub fn query_cancel(&mut self) {
        if self.query.stage != 0 {
            crate::dlog!(LogModule::Odyssey, "sgi-odyssey: interrupted current-query sequence");
        }
        self.query.epoch += 1;
        self.query.stage = 0;
        self.query.count = 0;
        self.query.sync_index = 0;
        self.query.kind = 0;
        self.query.base = 0;
        self.query.sync_base = 0;
        self.query.captured_epoch = 0;
        self.query.captured_valid = 0;
        self.query.captured = [[0; 5]; 5];
        self.cmd.state = ODSY_CMD_IDLE;
        self.cmd.tag = 0;
        self.cmd.operand_count = 0;
        self.cmd.operand_index = 0;
        self.cmd.operand = [0; ODSY_CMD_OPERANDS_MAX as usize];
    }

    /// Retain a completed setter in its public record: the whole command word
    /// and its raw operands, never a converted value. The 0xce80 twins of the
    /// index and colour words set the same records as their 0xc580 siblings (a
    /// model choice). A byte colour operand above 255 has no defined answer: the
    /// record is retained for the context save but makes queries fail
    /// observably until the next colour setter. The current texture record
    /// admits the captured two- and four-float setters; other formats stay
    /// unsupported.
    pub fn query_update(&mut self, tag: u32) {
        let record: u32;
        let mut supported = true;

        match tag {
            gl_cmd::COLOR_INDEX | gl_cmd::REPLAY_INDEX | gl_cmd::COLOR_INDEX_F | gl_cmd::REPLAY_INDEX_F => {
                record = ODSY_QUERY_INDEX;
            }
            gl_cmd::COLOR_3UB | mode::INDEX_ZEROS => {
                record = ODSY_QUERY_COLOUR;
                supported &= self.cmd.operand[..3].iter().all(|&c| c <= 0xff);
            }
            gl_cmd::COLOR_4UB => {
                record = ODSY_QUERY_COLOUR;
                supported &= self.cmd.operand[..4].iter().all(|&c| c <= 0xff);
            }
            gl_cmd::COLOR_3I
            | gl_cmd::INDEX_MODE_COLOR_3I
            | gl_cmd::COLOR_3F
            | gl_cmd::INDEX_MODE_COLOR_3F
            | gl_cmd::COLOR_4F
            | gl_cmd::INDEX_MODE_COLOR_4F
            | gl_cmd::COLOR_3US
            | gl_cmd::COLOR_3UI
            | gl_cmd::COLOR_3B
            | gl_cmd::COLOR_3S
            | gl_cmd::COLOR_4US
            | gl_cmd::COLOR_4UI
            | gl_cmd::COLOR_4B
            | gl_cmd::COLOR_4S
            | gl_cmd::COLOR_4I => {
                record = ODSY_QUERY_COLOUR;
            }
            gl_cmd::NORMAL_3B | gl_cmd::NORMAL_3S | gl_cmd::NORMAL_3I | gl_cmd::NORMAL_3F => {
                record = ODSY_QUERY_NORMAL;
            }
            gl_cmd::TEXCOORD_1F | gl_cmd::TEXCOORD_2F | gl_cmd::TEXCOORD_3F | gl_cmd::TEXCOORD_4F => {
                record = ODSY_QUERY_TEXCOORD;
            }
            gl_cmd::EDGE_FLAG_TRUE | gl_cmd::EDGE_FLAG_FALSE => {
                record = ODSY_QUERY_EDGE;
            }
            // Kept raw like the float forms: the kernel replays the record
            // through the command FIFO at a context restore.
            gl_cmd::TEXCOORD_1I | gl_cmd::TEXCOORD_2I | gl_cmd::TEXCOORD_3I | gl_cmd::TEXCOORD_4I => {
                record = ODSY_QUERY_TEXCOORD;
            }
            _ => {
                if (tag & gl_cmd::TEXCOORD_SHAPE) != gl_cmd::TEXCOORD_TAG {
                    return;
                }
                record = ODSY_QUERY_TEXCOORD;
                supported = false;
            }
        }
        let rec = record as usize;
        self.query.current_valid &= !(1u32 << record);
        if record != ODSY_QUERY_TEXCOORD || supported {
            // Every word mapped to a record above has at most four operands.
            let arity = cmd_arity(tag) as usize;
            assert!(arity < self.query.current[rec].len());
            self.query.current[rec] = [0; 5];
            self.query.current[rec][0] = tag;
            for k in 0..arity {
                self.query.current[rec][1 + k] = self.cmd.operand[k];
            }
        }
        if supported {
            self.query.current_valid |= 1u32 << record;
        } else {
            crate::dlog!(LogModule::Odyssey, "sgi-odyssey: unsupported current-query record {} tag {:#010x}", record, tag);
        }
    }
}

impl DmaBus {
    /// A query's completion words must not report failure after changing guest
    /// memory. Admit only a whole aligned scalar, big-endian. Guest memory is
    /// written through the bus.
    pub fn publish_word(&self, addr: u64, value: u32, size: u32) -> Result<(), DmaError> {
        let size64 = size as u64;

        if (addr & (size64 - 1)) != 0 || addr > u64::MAX - size64 {
            crate::dlog!(LogModule::Odyssey, "sgi-odyssey: invalid publication address {:#x}", addr);
            return Err(DmaError::Bounds);
        }
        let written = if size == 2 {
            write_guest(&self.mem, addr, &(value as u16).to_be_bytes())
        } else {
            write_guest(&self.mem, addr, &value.to_be_bytes())
        };
        if !written {
            crate::dlog!(LogModule::Odyssey, "sgi-odyssey: publication at {:#x} is not aligned writable RAM", addr);
            return Err(DmaError::Bus);
        }
        Ok(())
    }

    pub fn publish_be16(&self, addr: u64, value: u16) -> Result<(), DmaError> {
        self.publish_word(addr, value as u32, 2)
    }

    pub fn publish_be32(&self, addr: u64, value: u32) -> Result<(), DmaError> {
        self.publish_word(addr, value, 4)
    }
}

impl Board {
    pub fn query_begin(&mut self) {
        self.query.stage = 1;
        self.query.base = (((self.widget.ctx_shadow_addr_upper & 0xffff) as u64) << 32) | self.widget.ctx_shadow_addr_lower as u64;
        self.query.sync_base = (((self.widget.host_write_addr_upper & 0xffff) as u64) << 32) | self.widget.host_write_addr_lower as u64;
        self.query.captured_epoch = self.query.epoch;
        self.query.captured_valid = self.query.current_valid;
        self.query.captured = self.query.current;
    }

    /// The query's last word: publish the snapshot query_begin() took,
    /// its counter and its sync word. The sync word completes like a fence,
    /// after the raster work before it, so the publication goes to the
    /// raster unit as a job behind that work and the front end goes on. It
    /// waited for the raster queue to empty instead, which in perfly held
    /// the front end up for most of a frame's drawing once a frame.
    pub fn query_finish(&mut self, sequence: u32) {
        let sync_offset: u64 = 2 * (self.query.sync_index & dma::FENCE_SLOT_MASK) as u64;
        let raster = self.query.kind == query::KIND_RASTER;
        // Kind 3 reads the raster records and the texture coordinate from the
        // latch; the rest of the page is the live snapshot.
        let mut page = self.query.captured;
        let mut page_valid = self.query.captured_valid;

        self.query.stage = 0;
        if raster {
            let tex = ODSY_QUERY_TEXCOORD as usize;

            page[tex] = self.query.latched[tex];
            page_valid = (page_valid & !(1u32 << tex)) | (self.query.latched_valid & (1u32 << tex));
        }
        for i in 0..QUERY_OFFSET.len() {
            if page_valid & (1u32 << i) == 0 {
                crate::dlog!(LogModule::Odyssey, "sgi-odyssey: unsupported current-query record {} in snapshot", i);
            }
        }
        if raster && self.query.latched_valid & 0b1011 != 0b1011 {
            crate::dlog!(LogModule::Odyssey, "sgi-odyssey: unsupported raster-position latch");
            return;
        }
        if self.query.base == 0
            || self.query.base > u64::MAX - 0x980
            || self.query.captured_epoch != self.query.epoch
            || page_valid != 0x1f
        {
            crate::dlog!(LogModule::Odyssey, "sgi-odyssey: unsupported current-query snapshot");
            return;
        }
        // Each word in publication order, with what a failed write reports.
        let mut words: Vec<(u64, u32, &'static str)> = Vec::new();
        for (record, &offset) in page.iter().zip(QUERY_OFFSET.iter()) {
            let n = 1 + cmd_arity(record[0]) as usize;

            for (j, &word) in record[..n].iter().enumerate() {
                let addr = self.query.base + offset as u64 + 4 * j as u64;
                words.push((addr, word, "sgi-odyssey: current-query payload failed"));
            }
        }
        let mut i = 0;
        while self.query.kind == query::KIND_RASTER && i < 2 {
            let rec = self.query.latched[if i != 0 { ODSY_QUERY_COLOUR } else { ODSY_QUERY_INDEX } as usize];
            let at = self.query.base + (if i != 0 { query::RASTER_COLOUR } else { query::RASTER_INDEX }) as u64;

            for (j, &word) in rec.iter().enumerate().take(1 + cmd_arity(rec[0]) as usize) {
                words.push((at + 4 * j as u64, word, "sgi-odyssey: raster query payload failed"));
            }
            i += 1;
        }
        words.push((self.query.base + 0x97c, self.query.count, "sgi-odyssey: current-query counter failed"));
        let sync = (self.query.sync_base <= u64::MAX - sync_offset).then(|| self.query.sync_base + sync_offset);
        let softsync = self.query.sync_index & dma::FENCE_INTERRUPT != 0;
        let bus = DmaBus {
            mem: self.guest.clone(),
            trace_sequence: self.trace_sequence.wrapping_sub(1),
        };
        let front = self.front.clone();

        self.raster.submit_completion(move || {
            for (addr, word, failed) in words {
                if bus.publish_be32(addr, word).is_err() {
                    crate::dlog!(LogModule::Odyssey, "{}", failed);
                    return;
                }
            }
            if sync.is_none_or(|at| bus.publish_be16(at, (sequence & 0xffff) as u16).is_err()) {
                crate::dlog!(LogModule::Odyssey, "sgi-odyssey: current-query sync failed");
                return;
            }
            if softsync {
                front.lock().deliver_softsync();
            }
        });
    }
}

/// Match the shared rasterizer's eight-bit channel conversion.
pub(super) fn float_channel(bits: u32) -> u32 {
    let c = f64::from(odyssey_f32(bits));

    if !(c > 0.0) {
        return 0;
    }
    if c >= 1.0 {
        return 255;
    }
    (c * 255.0 + 0.5) as u32
}

/// The GL library's conversion of a signed-integer colour or normal operand
/// to a float, in single precision as its query decoder does. The exact
/// scales are 1/255, 1/65535 and 1/(2^32 - 2304); ODSY_F32_SCALE_32 is the
/// single-precision quotient of the last, exactly 1/(2^32 - 2560). Formats
/// 22 and 23 form 2v + 1 in 32-bit integer arithmetic before converting; 13
/// and 24 convert v first, then form v * 2 + 1 with a fused multiply-add.
/// This is the software's expectation for what the current value means; the
/// board's own arithmetic is unknown.
pub(super) fn signed_to_float(word: u32, format: u32) -> u32 {
    let scale_bits: u32;
    let mut f: f32;

    match format {
        22 => {
            scale_bits = ODSY_F32_SCALE_8;
            f = word.wrapping_mul(2).wrapping_add(1) as i32 as f32;
        }
        23 => {
            scale_bits = ODSY_F32_SCALE_16;
            f = word.wrapping_mul(2).wrapping_add(1) as i32 as f32;
        }
        _ => {
            scale_bits = ODSY_F32_SCALE_32;
            f = (word as i32 as f32).mul_add(2.0, 1.0);
        }
    }
    f *= f32::from_bits(scale_bits);
    f.to_bits()
}

/// One component of an integer colour word as float bits. The operand is
/// taken to its type's width and converted by OpenGL's rule, c / (2^n - 1)
/// for an unsigned type and (2c + 1) / (2^n - 1) for a signed one; the int
/// type keeps glColor3i's existing conversion. INFERRED: that the board
/// converts by OpenGL's rule; the library sends the raw components.
pub(super) fn integer_colour(tag: u32, word: u32) -> u32 {
    let mut code = tag & gl_cmd::COLOR_TYPE_MASK;

    code = code.wrapping_sub(if code >= gl_cmd::COLOR_TYPE_4 { gl_cmd::COLOR_TYPE_4 } else { gl_cmd::COLOR_TYPE_3 });
    let c: f64 = match code {
        0 => (word as u8) as f64 / 255.0,
        1 => (word as u16) as f64 / 65535.0,
        2 => word as f64 / 4294967295.0,
        3 => (2.0 * ((word as u8 as i8) as f64) + 1.0) / 255.0,
        4 => (2.0 * ((word as u16 as i16) as f64) + 1.0) / 65535.0,
        _ => return signed_to_float(word, gl_cmd::COLOR_3I & gl_cmd::COLOR_TYPE_MASK),
    };
    f32_bits(c as f32)
}

/// True for the integer colour words other than glColor3ub and glColor3i.
pub(super) fn is_integer_colour(word: u32) -> bool {
    matches!(
        word,
        gl_cmd::COLOR_3US
            | gl_cmd::COLOR_3UI
            | gl_cmd::COLOR_3B
            | gl_cmd::COLOR_3S
            | gl_cmd::COLOR_4UB
            | gl_cmd::COLOR_4US
            | gl_cmd::COLOR_4UI
            | gl_cmd::COLOR_4B
            | gl_cmd::COLOR_4S
            | gl_cmd::COLOR_4I
    )
}

/// Level descriptor word 1 bits 31:30 and 25:20, the size code and format
/// index.
const LEVEL_FORMAT_MASK: u32 = 0xc3f00000;

impl Board {

    /// Build the next mipmap level from the level above by taking every second
    /// texel (a model policy), for the one construction template the model has
    /// seen. Sampler word 4 must be the builder's: the image path's context
    /// (bits 22:18 25, bit 0 clear) with bit 28 set and no wrap, filter or
    /// bit 17 (bits 17:1 clear); the words seen from it differ only in the
    /// class. The store keeps whole texel words whatever the level's format,
    /// so the copy is the same.
    pub fn texture_build_level(&mut self) -> bool {
        let p = self.cmd.operand;
        let t = self.tex_regs();
        let entry = t.entry(60);
        let sampler = t.sampler;
        let (path, level0) = (t.path, t.level0);
        let ws = sampler[1];
        let hs = sampler[2];
        let w4 = sampler[4];

        if (w4 >> 18) & 0x1f != 25 || w4 & 1 != 0 || w4 & (1 << 28) == 0 || w4 & 0x3fffe != 0 {
            return false;
        }
        if ws == 0 || hs == 0 || ws > i32::MAX as u32 || hs > i32::MAX as u32 || !(ws as u64).is_power_of_two() || !(hs as u64).is_power_of_two() {
            return false;
        }
        let wd = (ws / 2).max(1);
        let hd = (hs / 2).max(1);
        let source_units = (ws.div_ceil(16) + 1) & !1u32;
        let dest_units = (wd.div_ceil(16) + 1) & !1u32;
        if self.stream.primitive != gl_cmd::QUADS
            || (path & tex::MODE_2D) == 0
            || level0 != 60
            || (entry[1] & !LEVEL_FORMAT_MASK) != source_units
            || entry[2] != 0
            || sampler[0] != ((ws.trailing_zeros() << 10) | (hs.trailing_zeros() << 5))
            || sampler[3] != 0
            || sampler[5] != 0
            || sampler[6] != 0
            || p[0] != 0
            || p[1] != 0
            || p[2] != 0
            || p[3] != 0
            || p[4] != 0
            || p[5] != 0
            || p[6] != 0
            || p[7] != f32_bits(wd as f32)
            || p[8] != f32_bits(hd as f32)
            || p[9] != 0
            || p[10] != 0
            || p[11] != 0
            || p[12] != f32_bits(1.0f32 - 0.5f32 / wd as f32)
            || p[13] != f32_bits(1.0f32 - 0.5f32 / hd as f32)
        {
            return false;
        }
        let source_base = entry[0] & 0x1fffffff;
        if source_base == 0 || source_base == self.dest_base {
            return false;
        }
        // The source level from its descriptor, the destination the pixel
        // mode's: every second texel.
        let Some((surface, field)) = super::field::level_surface(entry[0], entry[1]) else {
            return false;
        };
        let mem = self.vram_ptr();
        let from = super::view::Rows::new(mem, super::view::View::colour(&surface, field, super::view::MAX_DIM));
        // The destination is a texture level: on the GPU unit it is stored
        // untracked and uploaded as a rectangle, with no wait (as a scratch
        // image through the FIFO, Board::image_put()).
        let gpu = self.gpu_unit();
        let to = if gpu { super::pipe::backend::DestMem::of(mem.untracked(), &self.dest_views()).colour[0] } else { self.dest_mem().colour[0] };
        #[cfg(feature = "vprodiag")]
        self.note_selected_upload("mip-level build", 0);
        for y in 0..hd {
            for x in 0..wd {
                let v = from.load_word(2 * x as i32, 2 * y as i32).unwrap_or(0);
                to.store_word(x as i32, y as i32, v);
            }
        }
        if gpu && wd > 0 && hd > 0 {
            self.raster.run_now(|ctx| {
                let g = ctx.gpu.as_mut().expect("the unit");
                g.note_region(&to.v, 0, 0);
                g.note_region(&to.v, wd as i32 - 1, hd as i32 - 1);
            });
        }
        true
    }

    /// One rectangle of the library's texture move drawn as a pixel zoom:
    /// fourteen floats, a constant colour (0, 0, 0, 1), the destination
    /// corners (x0, ya, z) and (x1, yb, z), then the source corners (s0, t0)
    /// and (s1, t1). The mip-level builder (texture_build_level()) sends
    /// the same word with an alpha of 0, so a word that is not one of those
    /// builds is a zoom rectangle when the colour is exactly (0, 0, 0, 1).
    ///
    /// The library sends the move as BEGIN of type 7 (quads), one such word per
    /// source row (per whole destination row under a y zoom), and END, after
    /// it has set the sampler, the level-60 descriptor and a stored raster
    /// state, all of which arrive as ordinary commands. ESTABLISHED: the word
    /// layout and the begin and end around it. INFERRED: the first four
    /// floats are a constant colour and the repeated z gives both corners'
    /// depth. UNKNOWN: the count-14 word's fields, and the magnification
    /// filter, since the move sends no filter word.
    ///
    /// The rectangle goes down the ordinary textured vertex path as four
    /// float vertices of a quad, so it takes the sampler, raster state and
    /// clip the guest sent. Returns whether the word was taken as a zoom
    /// rectangle. The colour words are not applied: with a replacing texture
    /// environment they do not reach the pixel, and the environment is the
    /// stored raster state's to say.
    pub fn texture_zoom_rect(&mut self) -> bool {
        let p = self.cmd.operand;

        if p[..3] != [0; 3] || p[3] != ODSY_F32_ONE || self.stream.primitive != gl_cmd::QUADS || !self.prim.begin_open {
            return false;
        }
        let (tag, operands) = (self.cmd.tag, self.cmd.operand);
        let (x0, ya, z, x1, yb) = (p[4], p[5], p[6], p[7], p[8]);
        let (s0, t0, s1, t1) = (p[10], p[11], p[12], p[13]);

        // The corners are window pixels, so the combined matrix is the
        // identity for the rectangle and the guest's comes back after.
        let identity = [1f32, 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1.];

        self.gl_load_combined(&identity);
        self.tex.coord_r = 0;
        self.tex.coord_q = ODSY_F32_ONE;
        for (x, y, s, t) in [(x0, ya, s0, t0), (x1, ya, s1, t0), (x1, yb, s1, t1), (x0, yb, s0, t1)] {
            self.tex.coord = [s, t];
            self.cmd.operand[..4].copy_from_slice(&[x, y, z, 0]);
            self.cmd.tag = gl_cmd::VERTEX_3F;
            self.cmd_dispatch(gl_cmd::VERTEX_3F);
        }
        self.gl_reload_combined();
        self.cmd.tag = tag;
        self.cmd.operand = operands;
        true
    }
}
