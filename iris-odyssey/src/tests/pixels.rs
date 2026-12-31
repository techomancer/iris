//! GL pixel transfers: image writes by burst and by DMA, reads, and the
//! copy block, against the headers the OpenGL library sends.

use crate::field::{Codec, Field};
use crate::view::{Rows, View, MAX_DIM};
use crate::vram::Surface;
use crate::board::{Board, ODSY_HEIGHT, ODSY_WIDTH};
use crate::consts::{
    dest, dispmode, dma, gl_cmd, image, reg, self, swap, tex, write, ODSY_DRAW_MASK_BUFFER0,
    ODSY_DRAW_MASK_BUFFER1, ODSY_GAMMA_GROUP, ODSY_PLANE_MASK_SHIFT, ODSY_USER_CMD_FIFO,
};
use crate::dma::DMA_BPP;
use crate::depth_word::word_for_fraction;
use crate::clip::ClipRect;
use crate::pixel_write::write_form;
use crate::tests::{aux_at, board_with_ram, cmd, cmd64, pixel, pixel_write, screen_field, screen_stencil, select, set_aux, Ram};
use std::sync::Arc;
use super::dma::{PAGE_A, TABLE, colour_destination, descriptor, pte, put_table};

/// A board with guest RAM whose one clip rectangle covers the screen, so
/// every in-plane pixel is the window's.
fn window() -> (Box<Board>, Arc<Ram>) {
    let (mut s, _, ram) = board_with_ram();
    s.win.clip_kept = 1;
    s.win.clip_rect[0] = ClipRect { x0: 0, y0: 0, x1: ODSY_WIDTH as i32 - 1, y1: ODSY_HEIGHT as i32 - 1 };
    (s, ram)
}

/// A GL image write by pixel burst, as the library sends a small
/// glDrawPixels: BEGIN with the image primitive, the raster box from
/// (x1, y1) to (x2, y2), the transfer header, then the data words under
/// the burst register for `fmt`, at most 16 a burst.
fn burst_image(s: &mut Board, bounds: (u32, u32, u32, u32), header: u32, fmt: u32, words: &[u32]) {
    burst_image_groups(s, bounds, &[(header, &[(fmt, words)])]);
}

/// The same for an image the library sends as several transfer headers,
/// each followed by its bursts (a tag and its words): the shape of a draw
/// wider than one burst, where a header finishes the previous row.
fn burst_image_groups(s: &mut Board, bounds: (u32, u32, u32, u32), groups: &[(u32, &[(u32, &[u32])])]) {
    burst_image_groups_at(s, bounds, 0.0, groups);
}

/// The same with the box's depth operands (6 and 9) set to z, as the
/// library sends them for a depth-tested image.
fn burst_image_groups_at(s: &mut Board, (x1, y1, x2, y2): (u32, u32, u32, u32), z: f32, groups: &[(u32, &[(u32, &[u32])])]) {
    cmd(s, select(reg::GL_BEGIN));
    cmd(s, gl_cmd::PRIMITIVE_IMAGE);
    cmd(s, consts::cmd::IMAGE_BOX);
    for i in 0..10 {
        let v = match i {
            image::BOX_X1_INDEX => x1 as f32,
            image::BOX_Y1_INDEX => y1 as f32,
            image::BOX_X2_INDEX => x2 as f32,
            image::BOX_Y2_INDEX => y2 as f32,
            6 | 9 => z,
            _ => 0.0,
        };
        cmd(s, v.to_bits());
    }
    for &(header, bursts) in groups {
        cmd(s, consts::cmd::IMAGE_HEADER);
        cmd(s, header);
        for &(fmt, words) in bursts {
            for chunk in words.chunks(16) {
                let n = if chunk.len() == 16 { consts::cmd::ARITY_MASK } else { chunk.len() as u32 };
                cmd(s, select(image::BURST_BASE | n << consts::cmd::ARITY_SHIFT | fmt));
                for &w in chunk {
                    cmd(s, w);
                }
            }
        }
    }
    cmd(s, select(reg::GL_END));
}

/// glDrawPixels of RGBA bytes, the header the library sends for a 2x1
/// image (count 2, source code 0x4b): the pixels keep the alpha they
/// carry. Established that the library sends the alpha, inferred that the
/// board stores it.
#[test]
fn a_gl_rgba_image_keeps_its_alpha() {
    let (mut s, _) = window();
    burst_image(&mut s, (40, 10, 42, 11), 0x0021_104b, image::FMT_RGB, &[0x116c_c722, 0x2233_4400]);
    assert_eq!(pixel(&s, 0, 40, 10), 0x116c_c722);
    assert_eq!(pixel(&s, 0, 41, 10), 0x2233_4400);
}

/// A depth-tested glDrawPixels: the box carries the raster depth as
/// normalised-device z on the depth row's scale, 2 * DEPTH_S per unit and
/// offset by one, and the pixels go through the depth test and write at
/// that depth mapped through the depth range. piglit's
/// gl-1.0-drawpixels-depth-test: two pixels at window depth 0.625 under
/// GL_ALWAYS, then one at 0.5 under GL_LESS (drawn) and one at 0.75
/// (discarded). Traced (box operands) and measured on a V10 (stored depths).
#[test]
fn a_depth_tested_image_takes_the_box_depth() {
    let (mut s, _) = window();
    let box_z = |window: f64| ((2.0 * window - 1.0 + 1.0) * gl_cmd::DEPTH_S) as f32;
    let image = |s: &mut Board, x: u32, z: f32, rgba: u32| {
        burst_image_groups_at(s, (x, 10, x + 1, 11), z, &[(0x0011_104b, &[(image::FMT_RGB, &[rgba])])]);
    };
    let set = |s: &mut Board, r: u32, v: u32| {
        cmd(s, select(r));
        cmd(s, v);
    };
    set(&mut s, reg::PATTERN_MODE, consts::mode::DEPTH_TEST);
    set(&mut s, reg::WRITE_MASK, 0x01f0_0000);
    let far = word_for_fraction(1.0);
    s.depth_store(40, 10, far);
    s.depth_store(42, 10, far);

    set(&mut s, reg::DEPTH_FUNC, 7);
    image(&mut s, 40, box_z(0.625), 0xffff_ffff);
    image(&mut s, 42, box_z(0.625), 0xffff_ffff);
    assert_eq!(s.depth_load(40, 10), word_for_fraction(0.625));

    set(&mut s, reg::DEPTH_FUNC, 1);
    image(&mut s, 40, box_z(0.5), 0xff00_00ff);
    image(&mut s, 42, box_z(0.75), 0x0000_ffff);
    assert_eq!(pixel(&s, 0, 40, 10), 0xff00_00ff, "nearer: drawn");
    assert_eq!(pixel(&s, 0, 42, 10), 0xffff_ffff, "farther: discarded");

    // With no depth in the box the image is stored as before, untested.
    image(&mut s, 42, 0.0, 0x0000_ffff);
    assert_eq!(pixel(&s, 0, 42, 10), 0x0000_ffff);
}

/// The nine-bit codes carry a type of 8 or more, and their low byte can be
/// another format's: 0x169 is R, G, B bytes and 0x16c A, B, G, R bytes, a
/// small zoomed image to its scratch surface (traced). 0x69 and 0x6c are
/// 16-bit components, which the RGB tag does not carry.
#[test]
fn a_burst_under_a_nine_bit_code_is_not_taken_for_its_low_byte() {
    let (mut s, _) = window();
    burst_image_groups(&mut s, (40, 20, 42, 21), &[(0x0f00_116c, &[(image::FMT_RGB, &[0xff30_2010, 0x8060_5040])])]);
    assert_eq!([40, 41].map(|x| pixel(&s, 0, x, 20)), [0x1020_30ff, 0x4050_6080]);
    burst_image_groups(&mut s, (40, 22, 42, 23), &[(0x0f00_1169, &[(image::FMT_RGB, &[0x1020_3040, 0x5060_5a5a])])]);
    assert_eq!([40, 41].map(|x| pixel(&s, 0, x, 22)), [0x1020_30ff, 0x4050_60ff]);
}

/// Luminance-alpha bytes (0x48) and A, B, G, R bytes (0x4c) keep their
/// alpha too; RGB bytes (0x49) carry none and store 255.
#[test]
fn luminance_alpha_and_abgr_images_keep_alpha_and_rgb_stores_255() {
    let (mut s, _) = window();
    burst_image(&mut s, (40, 10, 42, 11), 0x0021_1048, image::FMT_CI, &[0x116c_2233]);
    assert_eq!(pixel(&s, 0, 40, 10), 0x1111_116c);
    assert_eq!(pixel(&s, 0, 41, 10), 0x2222_2233);

    burst_image(&mut s, (40, 12, 41, 13), 0x0011_104c, image::FMT_RGB, &[0x11c7_6c22]);
    assert_eq!(pixel(&s, 0, 40, 12), 0x226c_c711);

    burst_image(&mut s, (40, 14, 41, 15), 0x0011_1049, image::FMT_RGB, &[0x1122_3300]);
    assert_eq!(pixel(&s, 0, 40, 14), 0x1122_33ff);
}

/// The X server's own 24-bit image, put by DMA into the colour buffer
/// under 0x4c, still stores 255: the alpha rule is for GL image writes.
#[test]
fn an_x_server_abgr_put_still_stores_255() {
    let (mut s, ram) = window();
    x_server_put(&mut s, &ram, 0x2000_6950, 0x8263_305a, (200, 300), [0x7f, 0x01, 0x9b, 0xfd]);
    assert_eq!(pixel(&s, 0, 200, 300), 0xfd9b_01ff);
}

/// 4Dwm's minimised-window icon, traced on the V12 desktop: the X server
/// draws the icon's frame in a colour-index window (select word
/// 0x20086a00, 2-byte index fields), then puts the 24-bit image into the
/// TrueColor icon window by DMA without selecting again. Word 4 names
/// 4-byte fields at unit 2, where the window's display mode (0x5215a6)
/// reads its colour. Packing the put as the index mode's 2-byte field kept
/// only blue and alpha, and the purple icon showed lime.
#[test]
fn an_x_server_put_after_an_index_select_keeps_its_own_field_size() {
    let (mut s, ram) = window();
    x_server_put(&mut s, &ram, 0x2008_6a00, 0x8223_305a, (210, 16), [0x00, 0x31, 0x0d, 0x1b]);
    s.gpu_sync();
    let shown = crate::frame::mode_fields(0x0052_15a6)[0];
    let rows = Rows::new(s.vram_ptr(), View::colour(&Surface::new(0x2000, 80, 4), shown, MAX_DIM));
    assert_eq!(rows.load_word(210, 16), Some(0x1b0d_31ff));
}

/// sgiquake1's texture uploads, traced on the V12: the library selects an
/// RGB5_A1 level (select words 0x16b800, 8, 0x08000060: 2-byte texels)
/// and puts 4-byte A, B, G, R pixels into it by DMA under word 4
/// 0x80003000, which names 4-byte fields in a 2-byte pixel. The level's own
/// packing applies: packed as a 4-byte field, each texel spilled into the
/// next and the game's textures turned to noise.
#[test]
fn a_texture_upload_naming_wider_fields_than_its_pixel_packs_as_the_level() {
    let (mut s, ram) = window();
    put_one(&mut s, &ram, (0x16b800, 8, 0x0800_0060), 0x8000_3000, 0x3a01_004c, (0, 0), [0xff, 0x08, 0x80, 0xf8]);
    let level = scratch(&s, 0x16b800, 8, 1, Codec::Texel { bytes: 2, field: 6 });
    assert_eq!(level.load_word(0, 0), Some(0xff84_08ff), "R 31, G 16, B 1, A 1 as 5:5:5:1");
    assert_eq!(level.load_word(1, 0), Some(0), "the next texel untouched");
}

/// The X server's one-pixel 24-bit put at (x, y) by DMA, A, B, G, R bytes
/// `abgr` under code 0x4c and word 4 `word4`, after it selected the screen
/// with third word `mode`.
fn x_server_put(s: &mut Board, ram: &Ram, mode: u32, word4: u32, (x, y): (u32, u32), abgr: [u8; 4]) {
    put_one(s, ram, (0x2000, 0x50, mode), word4, 0x3201_004c, (x, y), abgr);
}

/// A one-pixel DMA put of A, B, G, R bytes `abgr` at (x, y) of the surface
/// at `base` with `pitch` tiles a row, after selecting it with third word
/// `mode`, under word 4 `word4` and word 7 `word7`.
fn put_one(s: &mut Board, ram: &Ram, (base, pitch, mode): (u32, u32, u32), word4: u32, word7: u32, (x, y): (u32, u32), abgr: [u8; 4]) {
    for w in [select(reg::DEST_SELECT), base, pitch, mode, 0] {
        s.mmio_write(ODSY_USER_CMD_FIFO, w as u64, 4);
    }
    let table = 0xb80000u64;
    let page = 0xb84000u64;
    ram.put(page, &abgr);
    let header = [base, y << 16 | x, pitch, 0x10001, word4, 0, 4, word7];
    let mut t = vec![0u8; dma::TABLE_HEADER as usize + 16];
    for (i, w) in header.iter().enumerate() {
        t[i * 4..][..4].copy_from_slice(&w.to_be_bytes());
    }
    t[dma::TABLE_HEADER as usize..][..8].copy_from_slice(&(page << dma::PTE_ADDR_SHIFT | 4).to_be_bytes());
    ram.put(table, &t);
    let half = |h: u64| (h & 0x1ffff) as u32 | ((h & 0xfe_0000) << 6) as u32;
    cmd64(s, dma::DESC_UPLOAD, half(table >> 24));
    cmd64(s, half(table & 0xff_ffff), 0);
}

/// Word 4 of a GL read from the bound read drawable, as the library builds
/// it for the test screen: class and code, bit 12, 4-byte fields of
/// 16-byte pixels, the front and back fields (A at unit 6, B at unit 2),
/// the read selector and the front bit.
fn read_word4(class: u32, code: u32) -> u32 {
    0x9263_3000 | class | code << 3
}

/// Read the `w` x 1 pixels at (x, y) of the window by DMA with word 4
/// `word4` at `bytes` bytes a pixel, into a guest page pre-filled with
/// 0xa5 guard bytes. Returns the 64 bytes at the start of the page.
fn dma_read(s: &mut Board, ram: &Ram, (x, y, w): (u32, u32, u32), word4: u32, bytes: u32) -> Vec<u8> {
    let bpp_code = DMA_BPP.iter().position(|&b| b as u32 == bytes).expect("a size the header can name") as u32;

    ram.put(PAGE_A, &[0xa5; 64]);
    put_table(
        ram,
        TABLE,
        [dma::SENTINEL_READ, y << 16 | x, 0x50, 1 << 16 | w, word4, 0, w * bytes, dma::TO_HOST | bpp_code << 16],
        &[pte(PAGE_A, w * bytes)],
    );
    descriptor(s, TABLE);
    ram.get(PAGE_A, 64)
}

/// A drawn pixel as 0xRRGGBBAA.
const READ_PIXEL: u32 = 0xa55a_3cff;

fn read_window() -> (Box<Board>, Arc<Ram>) {
    let (mut s, ram) = window();
    pixel_write(&mut s, 30, 40, READ_PIXEL);
    // A colour-map-free RGB mode, so the pixel is a colour and not an index.
    s.regs().set_dispmode((0) as usize, ODSY_GAMMA_GROUP << dispmode::GROUP_SHIFT);
    (s, ram)
}

/// glReadPixels of a narrow window's packed types: the library asks for
/// each type's own header, and the board hands back that packing of the
/// pixel's top bits. Before the read table, none of these headers was
/// modelled and the guest buffer was left as it was.
///
/// Established as the library's request, the packing inferred.
/// The narrowing is an approximation, see DMA_GL_READS.
#[test]
fn a_read_of_a_packed_type_returns_that_packing_of_the_pixel() {
    let (mut s, ram) = read_window();
    // (class, code, bytes, the word a pixel packs to)
    let cases: [(u32, u32, u32, u32); 9] = [
        (1, 13, 2, 0xa53f),      // RGBA, 4_4_4_4
        (1, 6, 2, 0xf35a),       // RGBA, 4_4_4_4_REV
        (1, 12, 2, 0xa2cf),      // RGBA, 5_5_5_1
        (1, 9, 2, 0x9d74),       // RGBA, 1_5_5_5_REV
        (1, 3, 2, 0xd167),       // BGRA, 1_5_5_5_REV
        (1, 10, 2, 0xa2c7),      // RGB, 5_6_5
        (2, 0, 4, 0xa596_93c3),  // RGBA, 10_10_10_2
        (2, 12, 4, 0xcf05_a696), // RGBA, 2_10_10_10_REV
        (1, 5, 2, 0x3ae9),       // BGRA, 5_5_5_1
    ];

    for (class, code, bytes, want) in cases {
        let got = dma_read(&mut s, &ram, (30, 40, 1), read_word4(class, code), bytes);

        assert_eq!(got[..bytes as usize], want.to_be_bytes()[4 - bytes as usize..], "class {class} code {code}");
        assert_eq!(got[bytes as usize], 0xa5, "class {class} code {code} wrote past the pixel");
    }
}

/// The byte forms: RGB, BGR, BGRA, ABGR and RGBA bytes of an eight-bit
/// window and the 16-bit luminance-alpha of a texture.
#[test]
fn a_read_of_a_byte_type_returns_the_pixel_bytes_in_the_requested_order() {
    let (mut s, ram) = read_window();
    let cases: [(u32, u32, usize, &[u8]); 7] = [
        (2, 8, 4, &[0xa5, 0x5a, 0x3c, 0xff]),
        (2, 1, 3, &[0xa5, 0x5a, 0x3c]),
        (2, 3, 3, &[0x3c, 0x5a, 0xa5]),
        (2, 4, 4, &[0x3c, 0x5a, 0xa5, 0xff]),
        (2, 11, 4, &[0xff, 0x3c, 0x5a, 0xa5]),
        (1, 1, 4, &[0xa5, 0x5a, 0x3c, 0xff]),
        (2, 6, 2, &[0xa5, 0xff]),
    ];

    for (class, code, bytes, want) in cases {
        let got = dma_read(&mut s, &ram, (30, 40, 1), read_word4(class, code), bytes as u32);

        assert_eq!(&got[..bytes], want, "class {class} code {code}");
        assert_eq!(got[bytes], 0xa5, "class {class} code {code} wrote past the pixel");
    }
}

/// A read header with word 4's field codes (bits 23:20, then 27:24) set.
fn with_fields(word4: u32, first: u32, second: u32) -> u32 {
    (word4 & !0x0ff0_0000) | first << 20 | second << 24
}

/// Class 2 code 2 is BGRA/UNSIGNED_INT_8_8_8_8_REV colour and also a
/// 32-bit depth word; class 0 code 0 is a stencil byte and also a colour
/// index byte. Word 4's field codes name the place in the pixel: on the
/// test screen's 16-byte pixels the front colour is at unit 6 and depth at
/// unit 4, so (6,2) reads the colour and (4,0) the depth word or, under
/// class 0 code 0, the stencil byte. (0,0) is depth in an 8-byte window and
/// the stencil-or-index tie, which the window's display mode breaks: GL
/// reads indices only from an index window, so on an RGB window it is the
/// stencil (piglit's hiz-stencil-read-window tests pass on a V10).
#[test]
fn field_codes_separate_a_colour_read_from_a_depth_or_stencil_read() {
    let (mut s, ram) = read_window();
    let colour = [0xff, 0xa5, 0x5a, 0x3c];

    let got = dma_read(&mut s, &ram, (30, 40, 1), with_fields(read_word4(2, 2), 6, 2), 4);
    assert_eq!(got[..5], [0xff, 0xa5, 0x5a, 0x3c, 0xa5], "the front colour");
    let got = dma_read(&mut s, &ram, (30, 40, 1), with_fields(read_word4(2, 2), 4, 0), 4);
    assert_ne!(got[..4], colour, "a depth read");
    // Stencil (4,0) is the stencil byte, not a colour index.
    let got = dma_read(&mut s, &ram, (30, 40, 1), with_fields(read_word4(0, 0), 4, 0), 1);
    assert_eq!(got[..2], [0x00, 0xa5]);

    // The (0,0) tie on a window shown as colour is its stencil byte.
    let got = dma_read(&mut s, &ram, (30, 40, 1), with_fields(read_word4(0, 0), 0, 0), 1);
    assert_eq!(got[..2], [0x00, 0xa5], "the stencil of an RGB window");
}

/// A colour-index window reads back its index: one byte under class 0 code
/// 1, a big-endian short under class 1 code 14. A pixel the display shows
/// as a colour reads its red byte under class 0 code 1.
#[test]
fn a_colour_index_read_returns_the_index() {
    let (mut s, ram) = read_window();
    pixel_write(&mut s, 31, 40, 0x5a3);
    s.regs().set_dispmode((0) as usize, 0);

    let got = dma_read(&mut s, &ram, (31, 40, 1), read_word4(1, 14), 2);
    assert_eq!(got[..3], [0x05, 0xa3, 0xa5]);
    pixel_write(&mut s, 31, 40, 0x2a);
    let got = dma_read(&mut s, &ram, (31, 40, 1), read_word4(0, 1), 1);
    assert_eq!(got[..2], [0x2a, 0xa5]);

    s.regs().set_dispmode((0) as usize, ODSY_GAMMA_GROUP << dispmode::GROUP_SHIFT);
    let got = dma_read(&mut s, &ram, (30, 40, 1), read_word4(0, 1), 1);
    assert_eq!(got[..2], [0xa5, 0xa5], "the red byte of 0xa55a3cff");
}

/// A GL image write by DMA to the draw drawable: the table at `TABLE` names
/// `payload` for a `w` x 1 box at (x, y) under word 4 `word4` and word 7's
/// low bits `code`, four bytes a pixel, rows bottom-up.
fn dma_write(s: &mut Board, ram: &Ram, (x, y, w): (u32, u32, u32), word4: u32, code: u32, payload: &[u8]) {
    dma_write_sized(s, ram, (x, y, w), word4, code, payload.len() as u32 / w, payload);
}

/// The same at `bytes` bytes a pixel.
fn dma_write_sized(s: &mut Board, ram: &Ram, (x, y, w): (u32, u32, u32), word4: u32, code: u32, bytes: u32, payload: &[u8]) {
    let bpp_code = DMA_BPP.iter().position(|&b| b as u32 == bytes).expect("a size the header can name") as u32;

    ram.put(PAGE_A, payload);
    put_table(
        ram,
        TABLE,
        [dma::SENTINEL_DRAW, y << 16 | x, 0x50, 1 << 16 | w, word4, 0, w * bytes, 1 << 30 | bpp_code << 16 | code],
        &[pte(PAGE_A, w * bytes)],
    );
    descriptor(s, TABLE);
}

/// glDrawPixels by DMA, as traced: the box, GL_BEGIN, then a transfer a strip
/// `((box y1, y2), header y, payload)`, one box for all when only the first
/// names it. The first strip holds the first rows.
fn dma_image(s: &mut Board, ram: &Ram, (word4, control): (u32, u32), strips: &[(Option<(f32, f32)>, u32, &[u8])]) {
    for &(corners, y, payload) in strips {
        if let Some((y1, y2)) = corners {
            cmd(s, consts::cmd::IMAGE_BOX);
            for v in [1.0f32, 1.0, 1.0, 1.0, 30.0, y1, 0.0, 31.0, y2, 0.0] {
                cmd(s, v.to_bits());
            }
            cmd(s, select(reg::GL_BEGIN));
            cmd(s, gl_cmd::PRIMITIVE_IMAGE);
        }
        ram.put(PAGE_A, payload);
        let rows = payload.len() as u32 / 4;
        put_table(ram, TABLE, [dma::SENTINEL_DRAW, y << 16 | 30, 0x50, rows << 16 | 1, word4, 0, 4, control], &[pte(PAGE_A, rows * 4)]);
        descriptor(s, TABLE);
    }
    cmd(s, select(reg::GL_END));
}

/// The transform path draws an image's first row at Y1 of its box and its
/// last at Y2: down the window under glPixelZoom(1, -1), up it for a scale or
/// a bias and for any image to a window with depth and stencil planes. The
/// strips are placed as a bottom-up image's either way. The plain path sends
/// no box and runs up.
#[test]
fn an_image_write_runs_the_way_its_box_does() {
    let row = |r: u8| [0xff, 0x10, 0x20, r]; // A, B, G, R
    let (first, last) = ([row(1), row(2)].concat(), [row(3), row(4)].concat());
    let (down, up) = ([1, 2, 3, 4], [4, 3, 2, 1]);
    // A window without depth and stencil, and one with them.
    let (plain, deep) = ((0x8003_5000, 0x7201_016c), (0x8223_3000, 0x7201_004c));
    let transform = |(word4, control): (u32, u32)| (word4, control | dma::DRAW_TRANSFORM);

    for (form, corners, rows) in [
        (plain, None, up),
        (transform(plain), Some((40.0, 44.0)), down),
        (transform(plain), Some((44.0, 40.0)), up),
        (transform(deep), Some((40.0, 44.0)), down),
        (transform(deep), Some((44.0, 40.0)), up),
    ] {
        let (mut s, ram) = read_window();
        dma_image(&mut s, &ram, form, &[(corners, 42, &first), (None, 40, &last)]);
        let got = [40, 41, 42, 43].map(|y| pixel(&s, 0, 30, y) >> 24);
        assert_eq!(got, rows, "{form:x?} box {corners:?}");
    }
}

/// A depth image takes the transform path in both directions, with a box for
/// each strip.
#[test]
fn a_depth_image_by_dma_runs_the_way_its_boxes_do() {
    let (first, last) = ([0, 0, 0, 1, 0, 0, 0, 2], [0, 0, 0, 3, 0, 0, 0, 4]);
    let strips: [([(Option<(f32, f32)>, u32, &[u8]); 2], [u32; 4]); 2] = [
        ([(Some((40.0, 42.0)), 40, &first), (Some((42.0, 44.0)), 42, &last)], [1, 2, 3, 4]),
        ([(Some((44.0, 42.0)), 42, &first), (Some((42.0, 40.0)), 40, &last)], [4, 3, 2, 1]),
    ];
    for (strips, rows) in strips {
        let (mut s, ram) = read_window();
        dma_image(&mut s, &ram, (0x8003_3000, 0x7a01_0080), &strips);
        assert_eq!([40, 41, 42, 43].map(|y| s.depth_load(30, y)), rows);
    }
}

fn stencil_at(s: &Board, x: i32, y: i32) -> u32 {
    screen_stencil(s, x, y)
}

/// A depth read from a 12/12/12/12 window is class 1 code 0, two bytes a
/// pixel: the plane's 24-bit depth word in its 16-bit form (exponent and
/// the top ten mantissa bits).
///
/// The request is established; that the board hands back the plane's 16-bit
/// form is inferred.
#[test]
fn a_16_bit_depth_read_returns_the_planes_16_bit_form() {
    let (mut s, ram) = read_window();
    s.depth_store(30, 40, 0x002b_5a1f);

    // Depth is at unit 4 of the test screen's pixels.
    let got = dma_read(&mut s, &ram, (30, 40, 1), with_fields(read_word4(1, 0), 4, 0), 2);
    assert_eq!(got[..3], [0x2b, 0x5a, 0xa5]);
}

/// The field codes (0,0) and (4,0) on class 2 code 2 mark a depth read of
/// four bytes, the plane's 24-bit word; (4,0) on class 0 code 0 a stencil
/// read of one byte. The same header with a colour pair is colour, as the
/// test above has it. Nothing here is the colour planes.
///
/// Established that the field codes separate them; that the plane holds the
/// board's word is inferred; the stencil plane is a model choice.
#[test]
fn a_depth_or_stencil_read_returns_the_planes_word_or_byte() {
    let (mut s, ram) = read_window();
    s.depth_store(30, 40, 0x00d2_a45f);
    s.stencil_store(30, 40, 0xc7);

    // Depth and stencil at unit 4 of the test screen's pixels.
    let got = dma_read(&mut s, &ram, (30, 40, 1), with_fields(read_word4(2, 2), 4, 0), 4);
    assert_eq!(got[..5], [0x00, 0xd2, 0xa4, 0x5f, 0xa5], "depth");
    let got = dma_read(&mut s, &ram, (30, 40, 1), with_fields(read_word4(0, 0), 4, 0), 1);
    assert_eq!(got[..2], [0xc7, 0xa5]);
}

/// A depth image is format 0, type 4, word 4's size field 1, and a stencil
/// image the same with size 0. Each goes to its own plane, one four-byte
/// word a pixel, and the colour planes stay as they were.
///
/// Established as the library's request.
#[test]
fn a_depth_or_stencil_image_by_dma_writes_its_own_plane() {
    let (mut s, ram) = read_window();

    dma_write(&mut s, &ram, (30, 40, 2), 1 << 13 | 0x1000, 0x080, &[0xff, 0x12, 0x34, 0x56, 0x00, 0xab, 0xcd, 0xef]);
    assert_eq!(s.depth_load(30, 40), 0x0012_3456, "bits 31:24 are not depth");
    assert_eq!(s.depth_load(31, 40), 0x00ab_cdef);

    dma_write(&mut s, &ram, (30, 40, 2), 0x1000, 0x080, &[0, 0x11, 0, 0, 0, 0xc7, 0, 0]);
    assert_eq!(stencil_at(&s, 30, 40), 0x11);
    assert_eq!(stencil_at(&s, 31, 40), 0xc7);
    assert_eq!(s.depth_load(30, 40), 0x0012_3456, "a stencil write leaves depth");
    assert_eq!(pixel(&s, 0, 30, 40), READ_PIXEL, "and colour");
}

/// The burst carries no size field, so the plane comes from the write-mask
/// block (0x052) sent just before it. A burst writes depth when bit 24 is
/// set; stencil goes through bits 19:12 as `(data & mask) | (old & !mask)`.
/// Neither lands in the colour planes. The library's depth download clears
/// the stencil mask and its stencil download clears bit 24, so each leaves
/// the other plane alone.
///
/// ESTABLISHED: the burst has
/// no plane selector and the library sets block 0x052 as above; INFERRED:
/// the enables pick the part that changes; UNKNOWN: depth and stencil tests
/// on the burst, which the model does not apply).
#[test]
fn a_depth_or_stencil_burst_writes_the_plane_the_write_mask_names() {
    let (mut s, _) = window();
    let write_mask = |s: &mut Board, v: u32| {
        cmd(s, select(reg::WRITE_MASK));
        cmd(s, v);
    };
    // Depth download: bit 24 set, stencil mask clear.
    write_mask(&mut s, write::DEPTH);
    burst_image(&mut s, (40, 10, 42, 11), 0x0021_1080, image::FMT_RGB, &[0xff12_3456, 0x00ab_cdef]);
    assert_eq!(s.depth_load(40, 10), 0x0012_3456, "bits 31:24 are not depth");
    assert_eq!(s.depth_load(41, 10), 0x00ab_cdef);
    assert_eq!(stencil_at(&s, 40, 10), 0, "a depth download leaves stencil");

    // Stencil download: bit 24 clear, mask 0xf0 in bits 19:12.
    s.stencil_store(40, 10, 0x0f);
    s.stencil_store(41, 10, 0x0f);
    write_mask(&mut s, 0xf0 << 12);
    burst_image(&mut s, (40, 10, 42, 11), 0x0021_1080, image::FMT_RGB, &[0x00a5_0000, 0x005a_0000]);
    assert_eq!(stencil_at(&s, 40, 10), 0xaf, "the masked bits change, the rest keep");
    assert_eq!(stencil_at(&s, 41, 10), 0x5f);
    assert_eq!(s.depth_load(40, 10), 0x0012_3456, "a stencil download leaves depth");

    // The mask applies to the index in bits 23:16, not to the word as sent:
    // data in bits 19:12 (where the mask sits) is not the index.
    s.stencil_store(42, 10, 0x3c);
    write_mask(&mut s, 0xff << 12);
    burst_image(&mut s, (42, 10, 44, 11), 0x0021_1080, image::FMT_RGB, &[0x0000_f000, 0x0081_f0ff]);
    assert_eq!(stencil_at(&s, 42, 10), 0x00, "bits 19:12 alone are index 0");
    assert_eq!(stencil_at(&s, 43, 10), 0x81, "the index is bits 23:16");

    // A zero stencil mask and no depth bit: nothing is written.
    write_mask(&mut s, 0);
    burst_image(&mut s, (40, 10, 41, 11), 0x0011_1080, image::FMT_RGB, &[0x0099_0000]);
    assert_eq!(s.depth_load(40, 10), 0x0012_3456);
    assert_eq!(stencil_at(&s, 40, 10), 0xaf);
    for buffer in 0..2 {
        assert_eq!(pixel(&s, buffer, 40, 10), 0);
        assert_eq!(pixel(&s, buffer, 41, 10), 0);
    }
}

/// glDrawPixels of types the model once dropped or laid out by the burst
/// tag. The library names each pair as a format (word 7 bits 4:0) and a type
/// (bits 8:5); a packed type is under the format with its memory order.
/// Small images come as pixel bursts, so the pixels here are the bytes of
/// the stream: two 16-bit pixels a word, a pixel every byte, and so on.
///
/// Established as what the library sends; the widening of narrow fields to a
/// byte is inferred.
#[test]
fn a_burst_image_of_a_packed_or_single_channel_type_lands_as_that_pixel() {
    let (mut s, _) = window();

    // RGBA, 4_4_4_4 (format 0xb, type 6): two pixels in one word.
    burst_image(&mut s, (40, 10, 42, 11), 0x0021_10cb, image::FMT_RGB, &[0xa53f_1234]);
    assert_eq!(pixel(&s, 0, 40, 10), 0xaa55_33ff);
    assert_eq!(pixel(&s, 0, 41, 10), 0x1122_3344);

    // RGBA, 5_5_5_1 (type 7).
    burst_image(&mut s, (40, 11, 41, 12), 0x0011_10eb, image::FMT_RGB, &[0xa2cf_0000]);
    assert_eq!(pixel(&s, 0, 40, 11), 0xa55a_3aff);

    // RGBA, 10_10_10_2 (type 8): a word a pixel.
    burst_image(&mut s, (40, 12, 41, 13), 0x0011_110b, image::FMT_RGB, &[0xa596_93c3]);
    assert_eq!(pixel(&s, 0, 40, 12), 0xa55a_3cff);

    // RED, ALPHA and BGR bytes (formats 4, 7, 0xd; type 2): the channels
    // the source lacks are 0 and full alpha.
    burst_image(&mut s, (40, 13, 41, 14), 0x0111_1044, image::FMT_RGB, &[0x8000_0000]);
    assert_eq!(pixel(&s, 0, 40, 13), 0x8000_00ff);
    burst_image(&mut s, (40, 14, 41, 15), 0x0111_1047, image::FMT_RGB, &[0x4000_0000]);
    assert_eq!(pixel(&s, 0, 40, 14), 0x0000_0040);
    burst_image(&mut s, (40, 15, 41, 16), 0x0111_104d, image::FMT_RGB, &[0x3c5a_a500]);
    assert_eq!(pixel(&s, 0, 40, 15), 0xa55a_3cff);

    // RGBA, UNSIGNED_INT: four words a pixel, under either burst tag.
    for (i, fmt) in [image::FMT_RGB, image::FMT_RGBA16].into_iter().enumerate() {
        let (y, row) = (16 + i as u32, 16 + i as i32);

        burst_image(&mut s, (40, y, 42, y + 1), 0x0021_108b, fmt, &[0x8000_0000, 0xffff_ffff, 0, 0x4000_0000, 0xffff_ffff, 0, 0xffff_ffff, 0]);
        assert_eq!(pixel(&s, 0, 40, row), 0x80ff_0040);
        assert_eq!(pixel(&s, 0, 41, row), 0xff00_ff00);
    }
}

/// Image writes by DMA to the draw drawable of the types that came with a
/// larger image: unsigned-int components, 3_3_2 bytes, BGRA bytes and
/// 16-bit luminance.
#[test]
fn a_dma_image_of_an_int_or_packed_type_lands_as_that_pixel() {
    let (mut s, ram) = window();

    // RGBA, UNSIGNED_INT (format 0xb, type 4): 16 bytes a pixel.
    let mut word = vec![];
    for c in [0x8000_0000u32, 0xffff_ffff, 0, 0x4000_0000] {
        word.extend_from_slice(&c.to_be_bytes());
    }
    dma_write_sized(&mut s, &ram, (50, 20, 1), 0x1000, 0x08b, 16, &word);
    assert_eq!(pixel(&s, 0, 50, 20), 0x80ff_0040);

    // RGB, 3_3_2 (format 9, type 5): 0xe3 is red 7, green 0, blue 3.
    dma_write_sized(&mut s, &ram, (50, 21, 1), 0x1000, 0x0a9, 1, &[0xe3]);
    assert_eq!(pixel(&s, 0, 50, 21), 0xff00_ffff);

    // BGRA, UNSIGNED_BYTE (format 0x11, type 2).
    dma_write_sized(&mut s, &ram, (50, 22, 1), 0x1000, 0x051, 4, &[0x3c, 0x5a, 0xa5, 0x22]);
    assert_eq!(pixel(&s, 0, 50, 22), 0xa55a_3c22);

    // LUMINANCE, UNSIGNED_SHORT (format 2, type 3): spread over red, green
    // and blue.
    dma_write_sized(&mut s, &ram, (50, 23, 1), 0x1000, 0x062, 2, &[0x80, 0x80]);
    assert_eq!(pixel(&s, 0, 50, 23), 0x8080_80ff);
}

/// The table maps a few codes it should refuse: depth and stencil (format
/// 0) have their own planes, the 4:2:2 forms are not modelled, and a type
/// the format has no packing for is not a pixel.
#[test]
fn a_write_code_without_a_pixel_form_is_refused() {
    assert!(write_form(0x080).is_none(), "depth and stencil");
    assert!(write_form(0x04a).is_none(), "4:2:2");
    assert!(write_form(0x0c1).is_none(), "colour index in a packed type");
    assert_eq!(write_form(0x0eb).map(|f| f.bytes), Some(2));
    assert_eq!(write_form(0x16c).map(|f| f.bytes), Some(4));
    assert_eq!(write_form(0x06b).map(|f| f.bytes), Some(8));
}

/// One pixel copy, block 0x2031 with its eight operands.
/// A scratch surface at `base`: `pitch` tiles a row, 1 << `log2` bytes a
/// pixel, its field at byte 0 packed as `codec`.
fn scratch(s: &Board, base: u32, pitch: u32, log2: u8, codec: Codec) -> Rows {
    s.gpu_sync();
    Rows::new(s.vram_ptr(), View::colour(&Surface::new(base, pitch, log2), Field { at: 0, codec }, MAX_DIM))
}

/// The library's 8-byte scratch image (word 4 0x8002500b): 12-bit lanes.
fn scratch8(s: &Board, base: u32) -> Rows {
    scratch(s, base, 0x20, 3, Codec::Lanes)
}

/// An 8-byte scratch whose 4-byte field at byte 0 a window copy writes
/// (word 7 0x3802204b).
fn scratch8_rgba(s: &Board, base: u32) -> Rows {
    scratch(s, base, 0x20, 3, Codec::Texel { bytes: 4, field: 5 })
}

fn copy_block(s: &mut Board, ops: [u32; 8]) {
    cmd(s, consts::cmd::COPY_RECT_TRIGGER);
    for w in ops {
        cmd(s, w);
    }
}


/// A glCopyPixels from the read drawable to the draw drawable, front to
/// back by the draw mask, lands the rectangle at the destination, and a copy
/// onto itself, shifted, reads its source as it was before the copy.
///
/// The model stages the source, so the overlap
/// bits (inferred) need no direction of their own.
#[test]
fn a_gl_copy_between_the_drawables_moves_the_rectangle() {
    let (mut s, _) = window();
    for (i, w) in [0x1100_00ffu32, 0x2200_00ff, 0x3300_00ff, 0x4400_00ff].into_iter().enumerate() {
        pixel_write(&mut s, 30 + i as i32, 40, w);
    }
    // Front read (bit 31 of word 4), drawing mask: buffer 1.
    s.draw_mask = 4;
    copy_block(&mut s, [0x3000_0019, 40 << 16 | 30, 0x0050_2050, 1 << 16 | 4, 0x9263_3042, 0x3000_0010, 70 << 16 | 60, 0x3863_204b]);
    for (i, w) in [0x1100_00ffu32, 0x2200_00ff, 0x3300_00ff, 0x4400_00ff].into_iter().enumerate() {
        assert_eq!(pixel(&s, 1, 60 + i as i32, 70), w);
    }
    assert_eq!(pixel(&s, 0, 60, 70), 0, "buffer 0 is not drawn");

    // Into the front field (word 2 bits 15:12, unit 6).
    s.draw_mask = 1;
    copy_block(&mut s, [0x3000_0019, 40 << 16 | 30, 0x0050_6050, 1 << 16 | 4, 0x9263_3042, 0x3000_0010, 40 << 16 | 32, 0xf863_204b]);
    let got: Vec<u32> = (30..36).map(|x| pixel(&s, 0, x, 40)).collect();
    assert_eq!(got, [0x1100_00ff, 0x2200_00ff, 0x1100_00ff, 0x2200_00ff, 0x3300_00ff, 0x4400_00ff]);
}

/// TyrQuake's water and lava: it draws the warped liquid into its
/// 10:10:10:2 window and copies it into the liquid's 8:8:8:8 texture
/// (glCopyTexSubImage). The copy's source format byte 0x02 names the
/// window's 10:10:10:2 field, which converts on the way; moved raw, its
/// 10-bit components landed in the texture's 8-bit ones.
#[test]
fn a_copy_from_a_10_10_10_2_window_into_a_texture_converts_the_colour() {
    let (mut s, _) = window();
    let (x, y) = (130u32, 7u32);
    // The window's back colour, 10:10:10:2 in the B field (byte 4 of its
    // 16-byte pixels): word 4's bit 31 is clear, so the copy reads B, the
    // buffer TyrQuake has just drawn.
    let w10 = |c: u64| (c << 2) | (c >> 6);
    let v = w10(0xc0) << 22 | w10(0x40) << 12 | w10(0x20) << 2 | 3;
    let fb = Surface::new(0x2000, 0x50, 4);
    s.read_word = 0x2000;
    s.vram.ptr().store(fb.offset(x, y) + 4, 4, v);
    // The pixel belongs to window id 21, whose display mode (the value a
    // TyrQuake session had) says 10:10:10:2 with A at byte 12, B at 4.
    s.regs().set_dispmode(21, 0x0096_53a6);
    set_aux(&mut s, 0, y * ODSY_WIDTH + x, 21 << crate::consts::ODSY_DID_MAIN_SHIFT);
    // The texture the copy lands in, selected first as the library does.
    s.pixel_mode = [0x39_de80, 0x10, 0x0800_24d0, 0];
    copy_block(&mut s, [0x3000_0019, y << 16 | x, 0x8010_0050, 1 << 16 | 1, 0x1263_3002, 0x39_de80, 0, 0xf801_210b]);
    s.gpu_sync();
    let tex = Surface::new(0x39_de80, 0x10, 2);
    assert_eq!(s.vram.ptr_shared().load(tex.offset(0, 0), 4), 0xc040_20ff);
}

/// The id-plane destination as the X server selects it for a menu: the
/// overlay byte under drawing mask 0xc, every bit writable.
fn select_overlay_destination(s: &mut Board) {
    s.pixel_mode = [0x14_2000, 0x50, dest::ID_PLANES, 0];
    s.dest_buffer_word = dest::ID_PLANES;
    s.dest_base = 0x14_2000;
    s.draw_mask = ODSY_DRAW_MASK_BUFFER1;
    s.plane_write_mask = 0xff << ODSY_PLANE_MASK_SHIFT;
}

/// A rectangle copy between two points of the id-plane base. The operand
/// words are the ones a trace of a menu opening showed the X server sending
/// (no other source records them): both base words name the id planes.
fn overlay_copy(s: &mut Board, (sx, sy): (u32, u32), (w, h): (u32, u32), (dx, dy): (u32, u32)) {
    copy_block(s, [0x14_2000, sy << 16 | sx, 0x0050_0050, h << 16 | w, 0x8000_1000, 0x14_2000, dy << 16 | dx, 0x3a00_0041]);
}

fn overlay_at(s: &Board, x: u32, y: u32) -> u8 {
    aux_at(s, 1, y * ODSY_WIDTH + x)
}

/// A menu's pattern fill replicates a seed by copying the id-plane base onto
/// itself. The copy moves the overlay bytes and leaves the colour planes
/// alone: copying colour there smeared the window under every popup menu.
///
/// The menu is drawn at the id-plane base; that its copies stay there is
/// inferred.
#[test]
fn a_copy_at_the_id_plane_base_moves_overlay_bytes_not_colour() {
    let (mut s, _) = window();
    select_overlay_destination(&mut s);
    for x in 0..4u32 {
        set_aux(&mut s, 1, 40 * ODSY_WIDTH + 30 + x, 0x11 * (x as u8 + 1));
        pixel_write(&mut s, 30 + x as i32, 40, 0xaa00_00ff | x << 8);
    }
    let colour: Vec<u32> = (30..70).map(|x| pixel(&s, 0, x, 40)).collect();

    overlay_copy(&mut s, (30, 40), (4, 1), (60, 41));
    for x in 0..4u32 {
        assert_eq!(overlay_at(&s, 60 + x, 41), 0x11 * (x as u8 + 1), "overlay byte {x}");
    }
    let after: Vec<u32> = (30..70).map(|x| pixel(&s, 0, x, 40)).collect();
    assert_eq!(after, colour, "colour row 40 is untouched");
    assert!((60..64).all(|x| pixel(&s, 0, x, 41) == 0), "colour row 41 is untouched");
    assert!((0..2).all(|b| (0..4).all(|x| pixel(&s, b, 60 + x, 41) == 0)));
}

/// A copy of the overlay onto itself, shifted, reads its source as it was:
/// along a row (the shift is smaller than the width) and down a column.
#[test]
fn an_overlay_copy_onto_itself_reads_the_source_as_it_was() {
    let (mut s, _) = window();
    select_overlay_destination(&mut s);
    for x in 0..4u32 {
        set_aux(&mut s, 1, 40 * ODSY_WIDTH + 30 + x, x as u8 + 1);
    }
    overlay_copy(&mut s, (30, 40), (4, 1), (32, 40));
    let row: Vec<u8> = (30..36).map(|x| overlay_at(&s, x, 40)).collect();
    assert_eq!(row, [1, 2, 1, 2, 3, 4], "a copy to the right");

    overlay_copy(&mut s, (32, 40), (4, 1), (30, 40));
    let row: Vec<u8> = (30..36).map(|x| overlay_at(&s, x, 40)).collect();
    assert_eq!(row, [1, 2, 3, 4, 3, 4], "a copy to the left");

    for y in 0..4u32 {
        set_aux(&mut s, 1, (50 + y) * ODSY_WIDTH + 70, y as u8 + 1);
    }
    overlay_copy(&mut s, (70, 50), (1, 4), (70, 52));
    let column: Vec<u8> = (50..56).map(|y| overlay_at(&s, 70, y)).collect();
    assert_eq!(column, [1, 2, 1, 2, 3, 4], "a copy down");
}

/// The 0x1023 plane mask limits which overlay bits a copy changes, as it does
/// for every other write there.
#[test]
fn an_overlay_copy_changes_only_the_bits_of_the_plane_mask() {
    let (mut s, _) = window();
    select_overlay_destination(&mut s);
    s.plane_write_mask = 0x0f << ODSY_PLANE_MASK_SHIFT;
    set_aux(&mut s, 1, 40 * ODSY_WIDTH + 30, 0xa5);
    set_aux(&mut s, 1, 40 * ODSY_WIDTH + 60, 0xf0);
    overlay_copy(&mut s, (30, 40), (1, 1), (60, 40));
    assert_eq!(overlay_at(&s, 60, 40), 0xf5);
}

/// Seed the overlay, the id byte and colour buffer 0 at (30, 40) with three
/// distinct values, so a copy to (60, 41) shows which plane it moved.
fn seed_three_planes(s: &mut Board) {
    set_aux(s, 1, 40 * ODSY_WIDTH + 30, 0x77);
    set_aux(s, 0, 40 * ODSY_WIDTH + 30, 0x55);
    pixel_write(s, 30, 40, 0xaa00_00ff);
}

fn planes_at(s: &Board, x: u32, y: u32) -> (u8, u8, u32) {
    (overlay_at(s, x, y), aux_at(s, 0, y * ODSY_WIDTH + x), pixel(s, 0, x as i32, y as i32))
}

/// The drawing mask names the byte a copy moves, and the other byte stays.
#[test]
fn an_id_plane_copy_moves_the_byte_the_drawing_mask_names() {
    for (mask, want) in [(ODSY_DRAW_MASK_BUFFER1, (0x77, 0, 0)), (ODSY_DRAW_MASK_BUFFER0, (0, 0x55, 0)), (0, (0, 0, 0))] {
        let (mut s, _) = window();
        seed_three_planes(&mut s);
        select_overlay_destination(&mut s);
        s.draw_mask = mask;
        overlay_copy(&mut s, (30, 40), (1, 1), (60, 41));
        let (o, d, c) = planes_at(&s, 60, 41);
        assert_eq!((o, d, c), want, "drawing mask {mask:#x}");
    }
}

/// A copy up a column onto itself reads the rows as they were.
#[test]
fn an_overlay_copy_up_onto_itself_reads_the_source_as_it_was() {
    let (mut s, _) = window();
    select_overlay_destination(&mut s);
    for y in 0..4u32 {
        set_aux(&mut s, 1, (50 + y) * ODSY_WIDTH + 70, y as u8 + 1);
    }
    overlay_copy(&mut s, (70, 52), (1, 4), (70, 50));
    let column: Vec<u8> = (50..56).map(|y| overlay_at(&s, 70, y)).collect();
    assert_eq!(column, [3, 4, 0, 0, 0, 0], "rows 52 and 53 moved up; rows below keep their old bytes");
}

/// A copy running off the plane is clipped by its destination, and a source
/// pixel outside the plane reads as zero (model policy, as the colour copy
/// does), past the right edge or the bottom.
#[test]
fn an_overlay_copy_is_clipped_to_the_plane_at_both_ends() {
    let w = ODSY_WIDTH;
    let h = ODSY_HEIGHT;
    let (mut s, _) = window();
    select_overlay_destination(&mut s);
    for x in 0..8u32 {
        set_aux(&mut s, 1, 40 * w + w - 2 + x.min(1), 9);
        set_aux(&mut s, 1, 60 * w + 10 + x, x as u8 + 1);
    }
    // Source past the right edge: only its last two pixels exist, the rest
    // read as zero and overwrite what was there (made non-zero), and the next
    // row's first bytes (made distinct) are not read as if they followed.
    for x in 0..6u32 {
        set_aux(&mut s, 1, 41 * w + x, 5);
        set_aux(&mut s, 1, 41 * w + 12 + x, 6);
    }
    overlay_copy(&mut s, (w - 2, 40), (8, 1), (10, 41));
    let row: Vec<u8> = (8..18).map(|x| overlay_at(&s, x, 41)).collect();
    assert_eq!(row, [0, 0, 9, 9, 0, 0, 0, 0, 0, 0]);
    // Destination past the right edge: only two pixels land, and the next
    // row's first bytes are not written.
    overlay_copy(&mut s, (10, 60), (8, 1), (w - 2, 62));
    assert_eq!((overlay_at(&s, w - 2, 62), overlay_at(&s, w - 1, 62), overlay_at(&s, 0, 63)), (1, 2, 0));
    // Rows past the bottom, source or destination: source rows off the plane
    // read as zero.
    set_aux(&mut s, 1, 102 * w + 20, 3);
    set_aux(&mut s, 1, (h - 2) * w + 5, 7);
    set_aux(&mut s, 1, (h - 1) * w + 5, 8);
    overlay_copy(&mut s, (5, h - 2), (1, 6), (20, 100));
    assert_eq!((overlay_at(&s, 20, 100), overlay_at(&s, 20, 101), overlay_at(&s, 20, 102)), (7, 8, 0));
    overlay_copy(&mut s, (5, h - 2), (1, 6), (30, h - 1));
    assert_eq!((overlay_at(&s, 30, h - 1), overlay_at(&s, 30, 0)), (7, 0));
}

/// A scratch image copies to the draw drawable and back: the path the
/// library takes for the signed types, and for read-back conversions. Into
/// the window the copy writes the field its word 2 names (2: the back field,
/// bytes 4-7, buffer 1).
#[test]
fn a_gl_copy_moves_pixels_between_scratch_memory_and_the_drawables() {
    let (mut s, _) = window();
    let base = 0x16a800;
    for x in 0..3 {
        scratch8(&s, base).store_word(x, 0, 0x8000_0000 | (x as u32) << 8 | 0xff);
    }
    copy_block(&mut s, [base, 0, 0x0050_2020, 1 << 16 | 3, 0x8002_500b, 0x3000_0010, 20 << 16 | 50, 0x3863_204b]);
    for x in 0..3 {
        assert_eq!(pixel(&s, 1, 50 + x, 20), 0x8000_0000 | (x as u32) << 8 | 0xff);
    }

    // And from the window's front field into the scratch, at an offset.
    pixel_write(&mut s, 70, 21, 0x0a0b_0c0d);
    copy_block(&mut s, [0x3000_0019, 21 << 16 | 70, 0x8020_0050, 1 << 16 | 1, 0x9263_3042, base, 1 << 16 | 5, 0x3802_204b]);
    assert_eq!(scratch8_rgba(&s, base).load_word(5, 1), Some(0x0a0b_0c0d));
}

/// glReadPixels of a 16-bit type copies the window into a scratch image of
/// 12-bit lanes, which the library selects first (pixel mode 0x08004850:
/// 8-byte pixels, one 8-byte field, scratch), and reads that. Word 7 names a
/// 4-byte field, the colour as the window holds it; the scratch converts it
/// to lanes. Operands replayed from a guest trace of pixtest's
/// read/RGBA/UNSIGNED_SHORT.
#[test]
fn a_read_copy_into_a_lanes_scratch_converts_the_colour() {
    let (mut s, _) = window();
    let base = 0x16b800;
    pixel_write(&mut s, 20, 221, 0x116c_c722);
    s.pixel_mode = [base, 0x20, 0x0800_4850, 0];
    copy_block(&mut s, [0x3000_0019, 221 << 16 | 20, 0x8020_0050, 1 << 16 | 1, 0x9263_3042, base, 0, 0x3802_204b]);
    assert_eq!(scratch8(&s, base).load_word(0, 0), Some(0x116c_c722));
}

/// The same read for UNSIGNED_SHORT_4_4_4_4 copies into a scratch image of
/// 2-byte pixels (pixel mode 0x08000050), whose field packs the colour four
/// bits a component; word 7 still names a 4-byte field, the unit the copy
/// moves. Replayed from the same trace.
#[test]
fn a_read_copy_into_a_4444_scratch_packs_the_colour() {
    let (mut s, _) = window();
    let base = 0x16b800;
    pixel_write(&mut s, 20, 221, 0x116c_c722);
    s.pixel_mode = [base, 0x20, 0x0800_0050, 0];
    copy_block(&mut s, [0x3000_0019, 221 << 16 | 20, 0x8020_0050, 1 << 16 | 1, 0x9263_3042, base, 0, 0x3800_204b]);
    assert_eq!(scratch(&s, base, 0x20, 1, Codec::Texel { bytes: 2, field: 5 }).load_word(0, 0), Some(0x1166_cc22));
}

/// A copy from the window into an object lists the rectangle's rows
/// bottom first. glReadPixels and glCopyTexImage copy the window into an
/// object (block 0x2031 with the source at the rectangle's top row,
/// operands replayed from a guest trace) and then read the object top row
/// first, with no bottom-up bit, yet expect the lowest row of the
/// rectangle first. Before this the host got the top row where it wanted
/// the bottom one.
#[test]
fn a_copy_from_the_window_into_an_object_lists_the_rows_bottom_first() {
    let (mut s, _) = window();
    let base = 0x16b000;
    // A 2x3 rectangle at (20, 221) down: row n holds n in its low byte.
    for y in 0..3 {
        for x in 0..2 {
            pixel_write(&mut s, 20 + x, 221 + y, (x as u32) << 8 | y as u32);
        }
    }
    s.draw_mask = 4;
    copy_block(&mut s, [0x3000_0019, 221 << 16 | 20, 0x8020_0050, 3 << 16 | 2, 0x9263_3042, base, 0, 0x3802_204b]);
    for y in 0..3u32 {
        for x in 0..2u32 {
            assert_eq!(scratch8_rgba(&s, base).load_word(x as i32, y as i32), Some(x << 8 | (2 - y)), "scratch ({x}, {y})");
        }
    }
}

/// The copy that ends a signed-type glDrawPixels, replayed from a guest trace
/// (signed BYTE, RGBA, 1 pixel wide, 2 rows). The raw bursts reach an object
/// as the unsigned type's would: row 0 holds the bytes 0x91 0xec 0x47 0xa2
/// (signed -111, -20, 71, -94), row 1 0x05 0x60 0xbb 0x16. The library then
/// programs block 0x203b with 0x2000, 0x0001 in each of R, G, B and A and
/// copies the object to the window (operands as traced).
///
/// Two things must happen. The rows land bottom first (row 1 above row 0),
/// and the pass reads the bytes as signed: 2c + 1 of GL's conversion, clamped.
/// Before this the window held the raw bytes with the rows the wrong way up,
/// which a test pattern with 29 per row reads as raw + 0x74 for a 4-row image.
///
/// The expected bytes are INFERRED from the 3.12 words (2 * c / 255 + 1/4096,
/// rounded), one below GL's 2c + 1 where that is positive.
#[test]
fn a_signed_type_copy_lists_rows_bottom_first_and_applies_the_signed_pass() {
    let (mut s, _) = window();
    let base = 0x16b000;
    scratch8(&s, base).store_word(0, 0, 0x91ec_47a2);
    scratch8(&s, base).store_word(0, 1, 0x0560_bb16);

    // Identity filter first: raw bytes, only the rows move.
    copy_block(&mut s, [base, 0, 0x0050_2020, 2 << 16 | 1, 0x8002_500b, 0x3000_0010, 20 << 16 | 50, 0x3863_204b]);
    assert_eq!(pixel(&s, 1, 50, 20), 0x0560_bb16, "row 1 is the rectangle's top row");
    assert_eq!(pixel(&s, 1, 50, 21), 0x91ec_47a2);

    for c in 0..4 {
        s.tex_mut().scale_bias[c * 2] = 0x2000;
        s.tex_mut().scale_bias[c * 2 + 1] = 0x0001;
    }
    // A source without alpha programs the alpha bias 0x1000: alpha reads 1.0.
    s.tex_mut().scale_bias[7] = 0x1000;
    copy_block(&mut s, [base, 0, 0x0050_2020, 2 << 16 | 1, 0x8002_500b, 0x3000_0010, 20 << 16 | 50, 0x3863_204b]);
    assert_eq!(pixel(&s, 1, 50, 21) & 0xff, 0xff, "alpha lane");
    s.tex_mut().scale_bias[7] = 1;
    copy_block(&mut s, [base, 0, 0x0050_2020, 2 << 16 | 1, 0x8002_500b, 0x3000_0010, 20 << 16 | 50, 0x3863_204b]);
    assert_eq!(pixel(&s, 1, 50, 20), 0x0a_c0_00_2c, "5, 96, -69, 22");
    assert_eq!(pixel(&s, 1, 50, 21), 0x00_00_8e_00, "-111, -20, 71, -94");
}

/// A copy from the window through a non-identity scale and bias reads its
/// bytes as unsigned: scale 0.5 and bias 0.25 (3.12 words 0x0800, 0x0400)
/// give b / 2 + 63.75 per lane, rounded, and a lane the filter does not change
/// (scale 1.0, bias 0) keeps its byte. INFERRED arithmetic: the 3.12 words
/// are the only established part.
#[test]
fn a_copy_from_the_window_applies_the_programmed_scale_and_bias_unsigned() {
    let (mut s, _) = window();
    let base = 0x16b000;
    pixel_write(&mut s, 70, 21, 0x00ff_8010);
    s.draw_mask = 4;
    for c in [0, 1, 2] {
        s.tex_mut().scale_bias[c * 2] = 0x0800;
        s.tex_mut().scale_bias[c * 2 + 1] = 0x0400;
    }
    copy_block(&mut s, [0x3000_0019, 21 << 16 | 70, 0x8020_0050, 1 << 16 | 1, 0x9263_3042, base, 0, 0x3802_204b]);
    // 0x00 -> 64, 0xff -> 191, 0x80 -> 128, alpha lane untouched (0x10).
    assert_eq!(scratch8_rgba(&s, base).load_word(0, 0), Some(0x40bf_8010));
}

/// The read buffer register (0x609) names the drawable a read comes from.
fn bind_read_drawable(s: &mut Board, word: u32) {
    cmd(s, select(swap::SYNC_B));
    cmd(s, word);
}

/// A window's logical front is the buffer its id displays. A pixel buffer
/// has no id on screen, so its front is the buffer a front draw mask writes:
/// bit 31 of the read buffer register (0x609) set means the drawable's swap
/// state is zero and the mask is unexchanged, so front is buffer 0; clear
/// means front and back are exchanged, so front is buffer 1. The read
/// drawable is the off-screen object when 0x609 names one and not the
/// screen's colour buffer. A DMA read and a copy follow the same rule.
///
/// ESTABLISHED: the kernel
/// alone writes bit 31 of 0x609, from the drawable's swap halfword, and a
/// pixel buffer's pane swaps like a window's; INFERRED: a read's front is
/// the buffer a front draw mask writes.
#[test]
fn a_pixel_buffers_front_is_the_buffer_a_front_draw_mask_writes() {
    let (mut s, ram) = read_window();
    colour_destination(&mut s);
    s.gpu_sync();
    screen_field(&s, 1).store_word(30, 40, 0x0102_0304);
    let front = read_word4(2, 8);
    let back = front & !dma::FMT_FRONT;
    let in_buffer_0 = READ_PIXEL.to_be_bytes();
    let in_buffer_1 = 0x0102_0304u32.to_be_bytes();

    // The window's id displays buffer 1: its front is buffer 1.
    s.front.lock().displayed_buffer = 1;
    bind_read_drawable(&mut s, 0x8000_2000);
    assert_eq!(dma_read(&mut s, &ram, (30, 40, 1), front, 4)[..4], in_buffer_1, "window front: displayed");
    assert_eq!(dma_read(&mut s, &ram, (30, 40, 1), back, 4)[..4], in_buffer_0, "window back");

    // A pixel buffer, whichever buffer the ids under it display: its own
    // memory, laid out as the screen's.
    for (unit, word) in [(6, READ_PIXEL), (2, 0x0102_0304)] {
        let pb = Surface::new(0x16_a800, 0x50, 4);
        let codec = Codec::Texel { bytes: 4, field: 5 };
        Rows::new(s.vram_ptr(), View::colour(&pb, Field { at: 2 * unit, codec }, MAX_DIM)).store_word(30, 40, word);
    }
    for displayed in [0, 1] {
        s.front.lock().displayed_buffer = displayed;

        bind_read_drawable(&mut s, 0x8016_a800);
        assert_eq!(dma_read(&mut s, &ram, (30, 40, 1), front, 4)[..4], in_buffer_0, "unswapped front: buffer 0");
        assert_eq!(dma_read(&mut s, &ram, (30, 40, 1), back, 4)[..4], in_buffer_1, "unswapped back: buffer 1");

        bind_read_drawable(&mut s, 0x0016_a800);
        assert_eq!(dma_read(&mut s, &ram, (30, 40, 1), front, 4)[..4], in_buffer_1, "swapped front: buffer 1");
        assert_eq!(dma_read(&mut s, &ram, (30, 40, 1), back, 4)[..4], in_buffer_0, "swapped back: buffer 0");
    }

    // The copy into a scratch image takes the same buffer.
    let base = 0x16b000;
    copy_block(&mut s, [0x3000_0019, 40 << 16 | 30, 0x8020_0050, 1 << 16 | 1, front, base, 0, 0x3802_204b]);
    assert_eq!(scratch8_rgba(&s, base).load_word(0, 0), Some(0x0102_0304), "swapped front");
}



/// The library draws a pixel zoom as a texture move: the image sits in a
/// scratch object under level descriptor 60, BEGIN of type 7 opens quads,
/// one 14-float word per source row draws a rectangle, and END closes. The
/// floats are a constant colour (0, 0, 0, 1), the destination corners
/// (x0, ya, z) and (x1, yb, z) in window pixels, and the source corners
/// (s0, t0) and (s1, t1) as fractions of the object's power-of-two size,
/// which the image only partly fills. Here a 2x2 image is drawn at zoom 2 into a 4x4 square: each source texel fills a 2x2 block.
///
/// ESTABLISHED: the word sequence and layout; INFERRED: the colour floats
/// and that the corners are window pixels.
#[test]
fn a_pixel_zoom_rectangle_draws_the_scratch_texture_over_the_destination() {
    let s = zoom_2x2(0x0364_0000);

    for (x, y, want) in [(20, 10, 0x1100_00ffu32), (21, 11, 0x1100_00ff), (22, 10, 0x2200_00ff), (23, 11, 0x2200_00ff),
                         (20, 12, 0x3300_00ff), (23, 13, 0x4400_00ff)] {
        assert_eq!(pixel(&s, 0, x, y), want, "pixel ({x}, {y})");
    }
    assert_eq!(pixel(&s, 0, 24, 10), 0, "right of the rectangle");
    assert_eq!(pixel(&s, 0, 20, 14), 0, "below the rectangle");
}

/// The texture move writes no wrap or filter bit of the sampler's word 4
/// (bits 13:0), so they are the context's, and the zoom samples with the
/// filter the context holds: a linear magnification blends the neighbouring
/// texels where nearest copies one.
///
/// ESTABLISHED: the move sends no wrap or filter bit; INFERRED: magnification
/// is linear by default.
#[test]
fn a_pixel_zoom_samples_with_the_contexts_magnification_filter() {
    let nearest = zoom_2x2(0x0364_0000);
    let linear = zoom_2x2(0x0364_0002);

    assert_eq!(pixel(&nearest, 0, 21, 11), 0x1100_00ff, "nearest copies a texel");
    let blended = pixel(&linear, 0, 21, 11);
    assert_ne!(blended, 0, "the linear zoom still draws");
    assert_ne!(blended, pixel(&nearest, 0, 21, 11), "linear blends where nearest copies");
}

/// The size word's texture-offset code is 2 only when the scratch object's
/// two offset fields are both 2, and 0 otherwise; bit 27 is that code's
/// low bit, so a move whose size word has it set is the same zoom, and bit
/// 26 is never set.
///
/// ESTABLISHED.
#[test]
fn a_pixel_zoom_draws_with_the_offset_code_bit_set_or_clear() {
    let plain = zoom_2x2_sized(0x0364_0000, 0);
    let offset2 = zoom_2x2_sized(0x0364_0000, 0x0800_0000);

    for y in 10..14 {
        for x in 20..24 {
            assert_eq!(pixel(&offset2, 0, x, y), pixel(&plain, 0, x, y), "pixel ({x}, {y})");
        }
    }
    assert_eq!(pixel(&offset2, 0, 20, 10), 0x1100_00ff);
}

fn zoom_2x2(word4: u32) -> Box<Board> {
    zoom_2x2_sized(word4, 0)
}

/// Draws the 2x2 image at zoom 2 into the 4x4 square at (20, 10), with
/// `word4` as the sampler's word 4 and `size_bits` or-ed into its size
/// word, and returns the board.
fn zoom_2x2_sized(word4: u32, size_bits: u32) -> Box<Board> {
    let (mut s, _) = window();
    let base = 0x16b000;
    let texels = [[0x1100_00ffu32, 0x2200_00ff], [0x3300_00ff, 0x4400_00ff]];

    // Level 60 as its descriptor (word 1 0x8210_0020) places it: index 33,
    // 8 bytes a texel (12-bit lanes), 0x20 tiles a row.
    for (y, row) in texels.iter().enumerate() {
        for (x, &t) in row.iter().enumerate() {
            scratch8(&s, base).store_word(x as i32, y as i32, t);
        }
    }
    // The move's own raster state: 2D texturing, replace, nearest, level 60.
    s.tex_mut().path = tex::MODE_2D;
    s.tex_mut().level0 = 60;
    s.tex_mut().levels[180..183].copy_from_slice(&[base, 0x8210_0020, 0]);
    s.tex_mut().sampler = [(9 << 10) | (6 << 5) | size_bits, 512, 64, 0, word4, 0, 0];
    s.tex_mut().env = [1, 0, 0, 0, 0];

    cmd(&mut s, select(reg::GL_BEGIN));
    cmd(&mut s, gl_cmd::QUADS);
    for (ya, yb, t0, t1) in [(10.0f32, 12.0f32, 0.0f32, 1.0 / 64.0), (12.0, 14.0, 1.0 / 64.0, 2.0 / 64.0)] {
        cmd(&mut s, gl_cmd::TEX_RECT);
        for f in [0.0f32, 0.0, 0.0, 1.0, 20.0, ya, 0.0, 24.0, yb, 0.0, 0.0, t0, 2.0 / 512.0, t1] {
            cmd(&mut s, f.to_bits());
        }
    }
    cmd(&mut s, select(reg::GL_END));
    s
}

/// Luminance sources reach the board under tags the byte-stream tables did
/// not pair with them. Replayed from guest traces of the GL test suite's
/// 13x5 draws (box 40,206 to 53,201, the y range decreasing): 16-bit
/// luminance (0x62) arrives as two 16-bit values a word under tag 0x12,
/// 16-bit luminance-alpha (0x68) as a luminance and an alpha half a pixel,
/// and 8-bit luminance-alpha (0x48) as byte pairs under tag 0x11.
#[test]
fn luminance_images_land_under_the_tags_the_library_sends_them_with() {
    let (mut s, _) = window();

    // LUMINANCE/UNSIGNED_SHORT: eight pixels, then the five that finish the row.
    burst_image_groups(
        &mut s,
        (40, 206, 53, 205),
        &[
            (0x0f00_1262, &[(image::FMT_RGBA16, &[0x1111_4646, 0x7b7b_b0b0, 0xe5e5_1a1a, 0x4f4f_8484])]),
            (0x0fa5_1262, &[(image::FMT_RGBA16, &[0xb9b9_eeee, 0x2323_5858, 0x8d8d_5a5a])]),
        ],
    );
    for (x, l) in [0x11, 0x46, 0x7b, 0xb0, 0xe5, 0x1a, 0x4f, 0x84, 0xb9, 0xee, 0x23, 0x58, 0x8d].into_iter().enumerate() {
        assert_eq!(pixel(&s, 0, 40 + x as i32, 205), l << 24 | l << 16 | l << 8 | 0xff, "pixel {x}");
    }

    // LUMINANCE_ALPHA/UNSIGNED_SHORT: a luminance half then an alpha half.
    burst_image_groups(&mut s, (40, 210, 43, 211), &[(0x0f00_1268, &[(image::FMT_RGBA16, &[0x1111_6c6c, 0x4646_a1a1])])]);
    assert_eq!(pixel(&s, 0, 40, 210), 0x1111_116c);
    assert_eq!(pixel(&s, 0, 41, 210), 0x4646_46a1);

    // LUMINANCE_ALPHA/UNSIGNED_BYTE: a luminance and an alpha byte a pixel,
    // under the RGB tag; the last word of a 13-pixel row carries two pad bytes.
    burst_image_groups(
        &mut s,
        (40, 212, 53, 213),
        &[(0x0fd5_1248, &[(image::FMT_RGB, &[0x116c_46a1, 0x7bd6_b00b, 0xe540_1a75, 0x4faa_84df, 0xb914_ee49, 0x237e_58b3, 0x8de8_5a5a])])],
    );
    assert_eq!(pixel(&s, 0, 40, 212), 0x1111_116c);
    assert_eq!(pixel(&s, 0, 41, 212), 0x4646_46a1);
    assert_eq!(pixel(&s, 0, 52, 212), 0x8d8d_8de8);
}

/// A 16-bit luminance texture upload: the library writes the level into a
/// scratch object (box 0,0 to 16,8, destination base 0x100800 on the V6, the
/// first row's eight words in two four-word bursts under tag 0x12, replayed
/// from the guest trace of the GL test suite's tex/RGBA8/LUMINANCE/
/// UNSIGNED_SHORT case). The bursts must be taken: refused, they leave the level
/// holding whatever the object held before and the case failing on a board
/// whose object memory started out different.
#[test]
fn a_16_bit_luminance_texture_upload_lands_in_its_object() {
    let (mut s, _) = window();
    let base = 0x10_0800;
    // The pixel mode an RGBA8 level's upload selects (one tile a row).
    s.pixel_mode = [base, 1, 0x0800_24d0, 0];
    let level = scratch(&s, base, 1, 2, Codec::Texel { bytes: 4, field: 5 });
    for x in 0..16 {
        level.store_word(x, 0, 0xffff_ffff);
    }
    burst_image_groups(
        &mut s,
        (0, 0, 16, 8),
        &[(
            0x0f00_1262,
            &[
                (image::FMT_RGBA16, &[0x1111_4646, 0x7b7b_b0b0, 0xe5e5_1a1a, 0x4f4f_8484]),
                (image::FMT_RGBA16, &[0xb9b9_eeee, 0x2323_5858, 0x8d8d_c2c2, 0xf7f7_2c2c]),
            ],
        )],
    );
    let row = [0x11, 0x46, 0x7b, 0xb0, 0xe5, 0x1a, 0x4f, 0x84, 0xb9, 0xee, 0x23, 0x58, 0x8d, 0xc2, 0xf7, 0x2c];
    for (x, l) in row.into_iter().enumerate() {
        assert_eq!(level.load_word(x as i32, 0), Some(l << 24 | l << 16 | l << 8 | 0xff), "texel {x}");
    }
}

/// A row whose data does not fill its last word leaves pad in that word,
/// and the next row starts on a fresh word. Replayed from guest traces of
/// the GL test suite's draws (box 40,206 to 53,201, the y range
/// decreasing, so rows run from y 205 down). The pad is 0x5a; the row
/// that follows does not start with it.
#[test]
fn a_row_that_ends_inside_a_word_drops_the_rest_of_the_word() {
    let (mut s, _) = window();
    let tag = image::FMT_RGBA16;

    // RGB/UNSIGNED_SHORT (0x69): 13 pixels are 39 halves, so the 20th word
    // of the row carries one pad half.
    burst_image_groups(
        &mut s,
        (40, 206, 53, 204),
        &[
            (
                0x0f00_1069,
                &[(
                    tag,
                    &[
                        0x1111_6c6c, 0xc7c7_4646, 0xa1a1_fcfc, 0x7b7b_d6d6, 0x3131_b0b0, 0x0b0b_6666, 0xe5e5_4040, 0x9b9b_1a1a, 0x7575_d0d0, 0x4f4f_aaaa, 0x0505_8484,
                        0xdfdf_3a3a,
                    ],
                )],
            ),
            (
                0x0fa5_1069,
                &[
                    (tag, &[0xb9b9_1414, 0x6f6f_eeee, 0x4949_a4a4, 0x2323_7e7e, 0xd9d9_5858, 0xb3b3_0e0e, 0x8d8d_e8e8, 0x4343_5a5a]),
                    (
                        tag,
                        &[
                            0x2e2e_8989, 0xe4e4_6a6a, 0xc5c5_2020, 0xa6a6_0101, 0x5c5c_e2e2, 0x3d3d_9898, 0x1e1e_7979, 0xd4d4_5a5a, 0xb5b5_1010, 0x9696_f1f1, 0x4c4c_d2d2,
                            0x2d2d_8888,
                        ],
                    ),
                ],
            ),
        ],
    );
    assert_eq!(pixel(&s, 0, 40, 205), 0x116c_c7ff);
    assert_eq!(pixel(&s, 0, 52, 205), 0x8de8_43ff);
    assert_eq!(pixel(&s, 0, 40, 204), 0x2e89_e4ff);
    assert_eq!(pixel(&s, 0, 41, 204), 0x6ac5_20ff);

    // RED/UNSIGNED_SHORT (0x64): 13 halves, one pad half.
    burst_image_groups(
        &mut s,
        (40, 216, 53, 214),
        &[
            (0x0f00_1064, &[(tag, &[0x1111_4646, 0x7b7b_b0b0, 0xe5e5_1a1a, 0x4f4f_8484])]),
            (
                0x0fa5_1064,
                &[(tag, &[0xb9b9_eeee, 0x2323_5858, 0x8d8d_5a5a]), (tag, &[0x2e2e_6a6a, 0xa6a6_e2e2, 0x1e1e_5a5a, 0x9696_d2d2])],
            ),
        ],
    );
    assert_eq!(pixel(&s, 0, 52, 215), 0x8d00_00ff);
    assert_eq!(pixel(&s, 0, 40, 214), 0x2e00_00ff);
    assert_eq!(pixel(&s, 0, 41, 214), 0x6a00_00ff);

    // RGB/UNSIGNED_BYTE (0x49), 93 pixels a row: 279 bytes, one pad byte,
    // the row sent as five 12-word bursts and a 10-word one.
    let full: &[(u32, &[u32])] = &[
        (
            image::FMT_RGB,
            &[0x116c_c746, 0xa1fc_7bd6, 0x31b0_0b66, 0xe540_9b1a, 0x75d0_4faa, 0x0584_df3a, 0xb914_6fee, 0x49a4_237e, 0xd958_b30e, 0x8de8_43c2, 0x1d78_f752, 0xad2c_87e2],
        ),
        (
            image::FMT_RGB,
            &[0x61bc_1796, 0xf14c_cb26, 0x8100_5bb6, 0x3590_eb6a, 0xc520_9ffa, 0x55d4_2f8a, 0x0964_bf3e, 0x99f4_73ce, 0x29a8_035e, 0xdd38_9312, 0x6dc8_47a2, 0xfd7c_d732],
        ),
        (
            image::FMT_RGB,
            &[0xb10c_67e6, 0x419c_1b76, 0xd150_ab06, 0x85e0_3bba, 0x1570_ef4a, 0xa524_7fda, 0x59b4_0f8e, 0xe944_c31e, 0x79f8_53ae, 0x2d88_e362, 0xbd18_97f2, 0x4dcc_2782],
        ),
        (
            image::FMT_RGB,
            &[0x015c_b736, 0x91ec_6bc6, 0x21a0_fb56, 0xd530_8b0a, 0x65c0_3f9a, 0xf574_cf2a, 0xa904_5fde, 0x3994_136e, 0xc948_a3fe, 0x7dd8_33b2, 0x0d68_e742, 0x9d1c_77d2],
        ),
        (
            image::FMT_RGB,
            &[0x51ac_0786, 0xe13c_bb16, 0x71f0_4ba6, 0x2580_db5a, 0xb510_8fea, 0x45c4_1f7a, 0xf954_af2e, 0x89e4_63be, 0x1998_f34e, 0xcd28_8302, 0x5db8_3792, 0xed6c_c722],
        ),
    ];
    let tail: &[(u32, &[u32])] = &[
        (image::FMT_RGB, &[0xa1fc_57d6, 0x318c_0b66, 0xc140_9bf6, 0x75d0_2baa, 0x0560_df3a, 0x9514_6fca, 0x49a4_ff7e, 0xd934_b30e, 0x69e8_439e, 0x1d78_d35a]),
        (
            image::FMT_RGB,
            &[0x2e89_e46a, 0xc520_a601, 0x5ce2_3d98, 0x1e79_d45a, 0xb510_96f1, 0x4cd2_2d88, 0x0e69_c44a, 0xa500_86e1, 0x3cc2_1d78, 0xfe59_b43a, 0x95f0_76d1, 0x2cb2_0d68],
        ),
    ];
    burst_image_groups(&mut s, (40, 226, 133, 224), &[(0x0f00_1049, full), (0x0fd3_1049, tail)]);
    assert_eq!(pixel(&s, 0, 40, 225), 0x116c_c7ff);
    assert_eq!(pixel(&s, 0, 132, 225), 0x1d78_d3ff);
    assert_eq!(pixel(&s, 0, 40, 224), 0x2e89_e4ff);
    assert_eq!(pixel(&s, 0, 41, 224), 0x6ac5_20ff);
}

/// The X server moves a window by copying each 16-byte screen pixel as two
/// 8-byte halves (word 2 bit 31 and offset 4 for the second). Every byte of
/// both halves moves: an 8-byte unit is not cut to the 6 bytes 12-bit lanes
/// fill, which left the A field's blue and alpha behind at the window's old
/// place.
#[test]
fn a_window_move_copies_every_byte_of_both_halves() {
    let (mut s, _, _) = board_with_ram();
    s.gpu_sync();
    let screen = Surface::new(0x2000, 0x50, 4);
    s.pixel_mode = [0x2000, 0x50, 0x6950, 0];
    let src = screen.offset(10, 10);
    for k in 0..16 {
        s.vram.ptr().store(src + k, 1, 0x40 + k);
    }
    let (sx, sy, dx, dy) = (10u32, 10u32, 100u32, 12u32);
    for (w2, w4) in [(0x0050_0050u32, 0x0003_4000u32), (0x8050_4050, 0x8043_4000)] {
        copy_block(&mut s, [0x2000, sy << 16 | sx, w2, 1 << 16 | 1, w4, 0x2000, dy << 16 | dx, 0xc003_4000]);
    }
    s.gpu_sync();
    let dst = screen.offset(dx, dy);
    let got: Vec<u8> = (0..16).map(|k| s.vram.ptr_shared().load(dst + k, 1) as u8).collect();
    assert_eq!(got, (0..16).map(|k| 0x40 + k as u8).collect::<Vec<_>>());
}

/// A board with the pixel mode the X server selects for a colour-index
/// window (front field the 2 bytes at byte 6) and four distinct 16-byte
/// pixels at the left of a screen. Returns the screen and the 16 bytes at
/// x = 256, which the copies below overwrite.
fn index_window_board() -> (Box<Board>, Surface, Vec<u8>) {
    let (mut s, _, _) = board_with_ram();
    s.gpu_sync();
    let screen = Surface::new(0x2000, 0x50, 4);
    s.pixel_mode = [0x2000, 0x50, 0x2008_6a00, 0];
    for x in 0..4u32 {
        let p = screen.offset(x, 0);
        for k in 0..16 {
            s.vram.ptr().store(p + k, 1, 0x10 * x as u64 + k);
        }
    }
    let before = (0..16).map(|k| s.vram.ptr_shared().load(screen.offset(256, 0) + k, 1) as u8).collect();
    (s, screen, before)
}

fn assert_indices_moved(s: &Board, screen: &Surface, before: &[u8]) {
    for x in 0..4u32 {
        let d = screen.offset(256 + x, 0);
        let got: Vec<u8> = (0..16).map(|k| s.vram.ptr_shared().load(d + k, 1) as u8).collect();
        let mut want = before.to_vec();
        want[6] = (0x10 * x + 6) as u8;
        want[7] = (0x10 * x + 7) as u8;
        assert_eq!(got, want, "pixel {x}: the index moves, nothing else");
    }
}

/// The X server fills a colour-index root window by uploading a seed block
/// and copying it across the screen onto itself (operand words from a trace
/// of IRIX 6.5.30's desktop). Each 2-byte index lands unchanged: read as a
/// luminance texel it became its top byte twice, a black background.
#[test]
fn a_root_tile_copy_moves_colour_indices_unchanged() {
    let (mut s, screen, before) = index_window_board();
    copy_block(&mut s, [0x2000, 0, 0x8050_3050, 1 << 16 | 4, 0x8333_1008, 0x2000, 256, 0x3233_0041]);
    s.gpu_sync();
    assert_indices_moved(&s, &screen, &before);
}

/// Scale and bias act on the copy's colours. Whether the board applies them
/// to an index is unknown (INFERRED: it does not for a copy from the same
/// read), so with one in force the copy converts as it always did.
#[test]
fn an_index_copy_under_scale_and_bias_still_converts() {
    let (mut s, screen, before) = index_window_board();
    for c in 0..4 {
        s.tex_mut().scale_bias[c * 2] = 0x2000;
        s.tex_mut().scale_bias[c * 2 + 1] = 0x0001;
    }
    copy_block(&mut s, [0x2000, 0, 0x8050_3050, 1 << 16 | 4, 0x8333_1008, 0x2000, 256, 0x3233_0041]);
    s.gpu_sync();
    let d = screen.offset(256, 0);
    let got: Vec<u8> = (0..16).map(|k| s.vram.ptr_shared().load(d + k, 1) as u8).collect();
    assert_ne!(got[6..8], [0x06, 0x07], "converted, not moved");
    assert_eq!(got[..6], before[..6], "the other bytes stay");
}

/// Only the read that names one component in a 2-byte field is an index
/// (class 0, code 1: format byte 0x08). Another packing (here four 4-bit
/// components, format byte 0x00) into the same index field converts.
#[test]
fn a_four_component_copy_into_an_index_field_still_converts() {
    let (mut s, screen, _) = index_window_board();
    copy_block(&mut s, [0x2000, 0, 0x8050_3050, 1 << 16 | 4, 0x8333_1000, 0x2000, 256, 0x3233_0041]);
    s.gpu_sync();
    let d = screen.offset(256, 0);
    let got: Vec<u8> = (0..16).map(|k| s.vram.ptr_shared().load(d + k, 1) as u8).collect();
    assert_ne!(got[6..8], [0x06, 0x07], "converted, not moved");
}

/// The seed upload holds 8-bit indices, 0x00nn; the copy moves the field
/// whole, so an index above 0xff (0x012a) keeps its high byte too. That is
/// what the model does; INFERRED, no measurement of a real board.
#[test]
fn a_copied_index_keeps_both_bytes_of_the_field() {
    let (mut s, screen, _) = index_window_board();
    let p = screen.offset(0, 0);
    s.vram.ptr().store(p + 6, 1, 0x01);
    s.vram.ptr().store(p + 7, 1, 0x2a);
    copy_block(&mut s, [0x2000, 0, 0x8050_3050, 1 << 16 | 1, 0x8333_1008, 0x2000, 256, 0x3233_0041]);
    s.gpu_sync();
    let d = screen.offset(256, 0);
    assert_eq!(s.vram.ptr_shared().load(d + 6, 1), 0x01);
    assert_eq!(s.vram.ptr_shared().load(d + 7, 1), 0x2a);
}

/// The move needs the source to hold the index in the field's width. A
/// 4-byte source (word 4 bits 15:13 = 1) into the 2-byte index field still
/// converts: the word's low 16 bits land (bytes 2, 3 of the source field).
#[test]
fn a_copy_from_a_wider_source_into_an_index_field_still_converts() {
    let (mut s, screen, before) = index_window_board();
    copy_block(&mut s, [0x2000, 0, 0x8050_3050, 1 << 16 | 4, 0x8303_2008, 0x2000, 256, 0x3233_0041]);
    s.gpu_sync();
    let d = screen.offset(256, 0);
    let got: Vec<u8> = (0..16).map(|k| s.vram.ptr_shared().load(d + k, 1) as u8).collect();
    assert_eq!(got[6..8], [0x02, 0x03], "converted to the word's low 16 bits");
}

/// A copy that is a textured rectangle (word 7 bit 27; a zoom sets it too)
/// is not the short copy path, so it converts.
#[test]
fn a_transform_copy_into_an_index_field_still_converts() {
    let (mut s, screen, _) = index_window_board();
    copy_block(&mut s, [0x2000, 0, 0x8050_3050, 1 << 16 | 4, 0x8333_1008, 0x2000, 256, 0x3a33_0041]);
    s.gpu_sync();
    let d = screen.offset(256, 0);
    let got: Vec<u8> = (0..16).map(|k| s.vram.ptr_shared().load(d + k, 1) as u8).collect();
    assert_ne!(got[6..8], [0x06, 0x07], "converted, not moved");
}

/// Word 7's write format is bits 4:0; only COLOR_INDEX (1) moves the field.
/// 0x4b is format 0xb (RGBA), type 2: the same size and mode, so only the
/// write format keeps it converting.
#[test]
fn a_copy_that_writes_rgba_into_an_index_field_still_converts() {
    let (mut s, screen, _) = index_window_board();
    copy_block(&mut s, [0x2000, 0, 0x8050_3050, 1 << 16 | 4, 0x8333_1008, 0x2000, 256, 0x3233_004b]);
    s.gpu_sync();
    let d = screen.offset(256, 0);
    let got: Vec<u8> = (0..16).map(|k| s.vram.ptr_shared().load(d + k, 1) as u8).collect();
    assert_ne!(got[6..8], [0x06, 0x07], "converted, not moved");
}

fn scale_bias_block(s: &mut Board, ops: [u32; 8]) {
    cmd(s, consts::cmd::REGISTER_TAG | consts::reg::TEX_SCALE_BIAS);
    for w in ops {
        cmd(s, w);
    }
}

/// The scale and bias come from block 0x203b, run before the copy; the copy
/// words do not carry them. A non-identity pair set by that block keeps an
/// index copy converting; the identity pair (0x1000, 0) moves the field.
#[test]
fn a_scale_and_bias_block_before_an_index_copy_decides_the_path() {
    let words = [0x2000, 0, 0x8050_3050, 1 << 16 | 4, 0x8333_1008, 0x2000, 256, 0x3233_0041];
    let (mut s, screen, before) = index_window_board();
    scale_bias_block(&mut s, [0x1000, 0, 0x1000, 0, 0x1000, 0, 0x1000, 0]);
    copy_block(&mut s, words);
    s.gpu_sync();
    assert_indices_moved(&s, &screen, &before);

    let (mut s, screen, _) = index_window_board();
    scale_bias_block(&mut s, [0x2000, 1, 0x2000, 1, 0x2000, 1, 0x2000, 1]);
    copy_block(&mut s, words);
    s.gpu_sync();
    let d = screen.offset(256, 0);
    let got: Vec<u8> = (0..16).map(|k| s.vram.ptr_shared().load(d + k, 1) as u8).collect();
    assert_ne!(got[6..8], [0x06, 0x07], "converted, not moved");
}

/// The screen's 2-byte colour field at byte 6 of the 16-byte pixel (x, y),
/// as stored.
fn field6(s: &Board, x: u32, y: u32) -> u64 {
    s.gpu_sync();
    s.vram.ptr_shared().load(Surface::new(0x2000, 0x50, 4).offset(x, y) + 6, 2)
}

fn set_field6(s: &mut Board, x: u32, y: u32, v: u64) {
    s.gpu_sync();
    s.vram.ptr().store(Surface::new(0x2000, 0x50, 4).offset(x, y) + 6, 2, v);
}

/// Icon Catalog scrolls its 12-bit RGB window with copies that read the
/// field as RGBA 4:4:4:4 (word 4 0x83331069) and write RGBA/US_4_4_4_4
/// (word 7 0x323300cb), while the pixel mode selected is an index one
/// (0x20086a00). The write pair names the packing, so the bits move as
/// they are; packed through the index mode they came out pale and
/// scrambled. The rectangle overlaps itself, moving up 5 rows, as the
/// traced scrolls do (555x318 from (653, 624) to (653, 619)).
#[test]
fn a_4444_scroll_copy_with_an_index_mode_selected_moves_the_bits() {
    let (mut s, _) = window();
    s.pixel_mode = [0x2000, 0x50, 0x2008_6a00, 0];
    let v = |x: u32, y: u32| (0x1000 + y * 0x40 + x * 7) as u64 & 0xffff;
    for y in 0..12 {
        for x in 0..4 {
            set_field6(&mut s, 653 + x, 624 + y, v(x, y));
        }
    }
    copy_block(&mut s, [0x2000, 624 << 16 | 653, 0x8050_3050, 12 << 16 | 4, 0x8333_1069, 0x2000, 619 << 16 | 653, 0x3233_00cb]);
    for y in 0..12 {
        for x in 0..4 {
            assert_eq!(field6(&s, 653 + x, 619 + y), v(x, y), "({x}, {y})");
        }
    }
    assert_eq!(field6(&s, 657, 619), 0, "nothing right of the rectangle");
}

/// The X server puts Icon Catalog's 8-bit tab strip (control word
/// 0x32050041: COLOR_INDEX in bytes) right after a fill in a 4:4:4:4
/// window, whose pixel mode (0x000069d0) is still selected. The indices
/// land as indices; packed as 4:4:4:4 they showed red and green tabs.
#[test]
fn a_ci8_put_with_a_4444_mode_selected_lands_indices() {
    let (mut s, ram) = window();
    for w in [select(reg::DEST_SELECT), 0x2000, 0x50, 0x0000_69d0, 0] {
        cmd(&mut s, w);
    }
    ram.put(PAGE_A, &[0x07, 0x2c, 0xfe]);
    put_table(&ram, TABLE, [0x2000, 964 << 16 | 626, 0x50, 1 << 16 | 3, 0x8333_1008, 2, 3, 0x3205_0041], &[pte(PAGE_A, 3)]);
    descriptor(&mut s, TABLE);
    assert_eq!([field6(&s, 626, 964), field6(&s, 627, 964), field6(&s, 628, 964)], [0x07, 0x2c, 0xfe]);
    assert_eq!(field6(&s, 629, 964), 0);
}

/// The X server draws a checked menu toggle's check mark (traced:
/// powerflip's right-button menu) as a 16x8 quad through pattern shape 0,
/// its glyph replicated to 32x32 at its screen position: the pattern is
/// anchored at the plane, not at the quad. Shape 0 was taken for no
/// pattern and the quad filled solid, a black bar twice the box's width.
#[test]
fn a_shape_0_pattern_quad_paints_the_glyph_anchored_at_the_plane() {
    let (mut s, _) = window();
    colour_destination(&mut s);
    let rows = [0x01b8_01b8u32, 0x00f0_00f0, 0x00e0_00e0, 0x0040_0040, 0x0040_0040, 0x8007_8007, 0x030e_030e, 0x079c_079c];
    let words: Vec<u32> = rows.iter().cycle().take(32).copied().collect();
    cmd(&mut s, select(reg::PATTERN_MODE));
    cmd(&mut s, 0x0008_0018);
    cmd(&mut s, select(reg::PATTERN_SHAPE));
    cmd(&mut s, 0);
    for (r, half) in [(reg::PATTERN_LOW, &words[..16]), (reg::PATTERN_HIGH, &words[16..])] {
        cmd(&mut s, select(r));
        for &w in half {
            cmd(&mut s, w);
        }
    }
    cmd(&mut s, select(reg::GL_BEGIN));
    cmd(&mut s, gl_cmd::QUADS);
    cmd(&mut s, gl_cmd::COLOR_3UB);
    for c in [0xff, 0, 0] {
        cmd(&mut s, c);
    }
    for (x, y) in [(85u32, 117u32), (85, 125), (101, 125), (101, 117)] {
        cmd(&mut s, gl_cmd::VERTEX_2I);
        cmd(&mut s, x);
        cmd(&mut s, y);
    }
    cmd(&mut s, select(reg::GL_END));

    let check = [
        "........####....",
        ".##....###......",
        "####..###.......",
        "..##.###........",
        "...####.........",
        "...###..........",
        "....#...........",
        "....#...........",
    ];
    for (r, row) in check.iter().enumerate() {
        let got: String = (85..101).map(|x| if pixel(&s, 0, x, 117 + r as i32) == 0 { '.' } else { '#' }).collect();
        assert_eq!(&got, row, "row {r}");
    }
    assert_eq!(pixel(&s, 0, 88, 117 + 2), 0xff00_00ff);
}

/// A header count of 15 is fifteen pixels, not sixteen. The X server sends a
/// 31-byte row (a Motif slider's handle) as two full bursts, then for each
/// later row a header with count 15, a burst whose last byte is pad, and a
/// full burst. Traced on IRIX 6.5; as sixteen, each row began a pixel late.
#[test]
fn a_row_of_thirty_one_bytes_skips_its_pad_byte() {
    let (mut s, _) = window();
    let row = |r: u32| (0..31).map(move |x| r * 0x40 + x + 1);
    let words = |v: Vec<u32>| v.chunks(4).map(|c| c.iter().fold(0, |w, b| w << 8 | b)).collect::<Vec<u32>>();
    let (a, b, c) = (row(0).collect::<Vec<_>>(), row(1).collect::<Vec<_>>(), row(2).collect::<Vec<_>>());
    let pad = |v: &[u32]| words(v.iter().copied().chain([0xff]).collect());
    let first = words(a[..16].to_vec());
    let (end_a, start_b) = (pad(&a[16..]), words(b[..16].to_vec()));
    let (end_b, start_c) = (pad(&b[16..]), words(c[..16].to_vec()));
    let end_c = pad(&c[16..]);
    let code = image::CODE_LUM;
    burst_image_groups(
        &mut s,
        (40, 10, 71, 13),
        &[
            (0x0f00_1000 | code, &[(image::FMT_CI, &first)]),
            (0x0ff3_1000 | code, &[(image::FMT_CI, &end_a), (image::FMT_CI, &start_b)]),
            (0x0ff3_1000 | code, &[(image::FMT_CI, &end_b), (image::FMT_CI, &start_c)]),
            (0x0ff3_1000 | code, &[(image::FMT_CI, &end_c)]),
        ],
    );
    for r in 0..3 {
        for (x, l) in row(r).enumerate() {
            assert_eq!(pixel(&s, 0, 40 + x as i32, 10 + r as i32), l << 24 | l << 16 | l << 8 | 0xff, "row {r} pixel {x}");
        }
    }
}
