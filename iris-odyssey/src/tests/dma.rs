//! Completion words and pixel DMA: the host-write fence the driver waits
//! on, and the page-table transfers that move pixels between guest memory
//! and the board.

use crate::field::{Codec, Field};
use crate::view::{Rows, View, MAX_DIM};
use crate::vram::Surface;
use crate::board::Board;
use crate::consts::{self, ctx, dma, host, image, reg, ODSY_USER_CMD_FIFO};
use crate::tests::{
    board_with_ram, cmd, cmd64, pixel, pixel_write, reg_write, route_to_heart, select, DMA_VECTOR,
    FLAG_VECTOR, Ram, SOFTSYNC_VECTOR,
};
use std::sync::Arc;
use super::*;

const FENCE_BASE: u64 = 0xb70000;
pub(super) const TABLE: u64 = 0xb80000;
pub(super) const PAGE_A: u64 = 0xb84000;
const PAGE_B: u64 = 0xb88000;
/// A 16-pixel-wide RGBA8 object the transfers create.
const OBJECT: u32 = 0x0016_a800;

/// The way the driver's descriptor builder packs one 24-bit half of a
/// table address: bits 16:0 stay, bits 23:17 move to 29:23.
fn pack_half(half: u64) -> u32 {
    (half & 0x1ffff) as u32 | ((half & 0xfe_0000) << 6) as u32
}

/// Push a two-doubleword DMA descriptor the way the driver builds it: the
/// opcode over the packed high half of the table address, then the packed
/// low half over a zero word.
pub(super) fn descriptor(s: &mut Board, table: u64) {
    cmd64(s, dma::DESC_UPLOAD, pack_half(table >> 24));
    cmd64(s, pack_half(table & 0xff_ffff), 0);
}

/// An entry of the translation table: a page address over a byte count.
pub(super) fn pte(addr: u64, len: u32) -> u64 {
    addr << dma::PTE_ADDR_SHIFT | len as u64
}

pub(super) fn put_table(ram: &Ram, table: u64, header: [u32; 8], entries: &[u64]) {
    let mut t = vec![0u8; dma::TABLE_HEADER as usize + 16 * 8];
    for (i, w) in header.iter().enumerate() {
        t[i * 4..][..4].copy_from_slice(&w.to_be_bytes());
    }
    for (i, e) in entries.iter().enumerate() {
        t[dma::TABLE_HEADER as usize + i * 8..][..8].copy_from_slice(&e.to_be_bytes());
    }
    ram.put(table, &t);
}

/// A header naming a 16-pixel-wide RGBA8 surface at `OBJECT`: origin
/// (0, 0), one tile a row, word 4 the library's for 4-byte RGBA8 (pixel
/// and field 4 bytes), `rows` rows of 64 bytes, 4 bytes a pixel, source
/// format 0x4b, and the DMA-done request when `irq` is set.
fn object_header(rows: u32, irq: bool) -> [u32; 8] {
    [OBJECT, 0, 1, rows << 16 | 16, 0x8001_3042, 0, 64, if irq { dma::IRQ_REQUEST } else { 0 } | 1 << 16 | 0x4b]
}

/// Pixel (x, y) of the surface at `base` (`stride` tiles, 1 << `log2`
/// bytes a pixel) as the model's word, its field packed as `codec`.
fn mem_word(s: &Board, base: u32, stride: u32, log2: u8, codec: Codec, x: i32, y: i32) -> u32 {
    s.gpu_sync();
    let surface = Surface::new(base, stride, log2);
    Rows::new(s.vram_ptr(), View::colour(&surface, Field { at: 0, codec }, MAX_DIM)).load_word(x, y).unwrap()
}

/// Word `i` of the object, 16 texels a row.
fn object_word(s: &mut Board, i: u32) -> u32 {
    mem_word(s, OBJECT, 1, 2, Codec::Texel { bytes: 4, field: 5 }, (i % 16) as i32, (i / 16) as i32)
}

/// The colour destination select the X server sends: the test screen's
/// pixel mode (Board::test_screen()).
pub(super) fn colour_destination(s: &mut Board) {
    for w in [select(reg::DEST_SELECT), 0x2000, 0x50, 0x0040_6d50, 0] {
        s.mmio_write(ODSY_USER_CMD_FIFO, w as u64, 4);
    }
}

/// The pixel mode the library selects before it uploads to the object:
/// 4-byte pixels, one 4-byte RGBA8 field, a scratch surface.
fn object_destination(s: &mut Board) {
    for w in [select(reg::DEST_SELECT), OBJECT, 1, 0x0800_24d0, 0] {
        s.mmio_write(ODSY_USER_CMD_FIFO, w as u64, 4);
    }
}

/// A board with the fence slots at `FENCE_BASE` and the interrupts routed.
fn fenced_board() -> (Box<Board>, Arc<Recorder>, Arc<Ram>) {
    let (mut s, rec, ram) = board_with_ram();
    reg_write(&mut s, host::WRITE_ADDR_UPPER, 0);
    reg_write(&mut s, host::WRITE_ADDR_LOWER, FENCE_BASE as u32);
    route_to_heart(&mut s);
    (s, rec, ram)
}

/// The host-write/sync command the driver's DMA completion wait uses: a
/// write of the command's 16-bit token into guest RAM at the host-write
/// base plus twice its slot number, and, only when the command's interrupt
/// bit is set, a one-shot softsync packet. The interrupt handler is the
/// only place that polls the halfword, so both effects are needed to
/// unblock the driver.
///
/// QEMU: command-fifo-host-write-sync.
#[test]
fn a_host_write_fence_lands_in_its_slot_and_interrupts_only_when_asked() {
    let (mut s, rec, ram) = fenced_board();
    assert_eq!(ram.half(FENCE_BASE + 4), 0);

    // Slot 2, no interrupt bit: the write lands, nothing is sent.
    for w in [select(reg::HOST_WRITE), 2, 0x5a00] {
        cmd(&mut s, w);
    }
    assert_eq!(ram.half(FENCE_BASE + 4), 0x5a00);
    assert!(rec.silent());

    // Slot 3, interrupt bit set: a second write and the softsync packet.
    for w in [select(reg::HOST_WRITE), dma::FENCE_INTERRUPT | 3, 0xa5a5] {
        cmd(&mut s, w);
    }
    assert_eq!(ram.half(FENCE_BASE + 6), 0xa5a5);
    assert_eq!(rec.events(SOFTSYNC_VECTOR), [true]);
    assert_eq!(rec.events(FLAG_VECTOR), Vec::<bool>::new());
}

/// The page-table pixel DMA engine: a scatter-gather buffer and its
/// translation table laid in guest RAM, a 0xe01 descriptor pushed, and the
/// whole buffer lands, across the page boundary, in the off-screen object
/// the header names, 16 texels a row. The table address is packed as the
/// driver packs it, with bits 23:17 set and a table above 16 MiB so the
/// high half is non-zero. The first entry starts part-way into its page.
/// The descriptor writes no fence and raises the DMA-done interrupt.
///
/// QEMU: command-fifo-dma-page-table.
#[test]
fn a_page_table_transfer_lands_across_pages_and_raises_dma_done() {
    let table_high = 0x1fe5300u64; // high half 1, low half 0xfe5300
    let first_off = 0x3000u64;
    let first_len = dma::PAGE_SIZE as u32 - first_off as u32;
    let page1_len = 0x40u32;
    let (mut s, rec, ram) = fenced_board();
    assert_eq!(pack_half(TABLE >> 24), 0);
    assert_eq!(pack_half(TABLE & 0xff_ffff), 0x2e00_0000);

    // A distinct big-endian word per pixel, so a misordered fetch shows.
    let buf0: Vec<u8> = (0..first_len / 4).flat_map(|i| (0xaa00_0000u32 | i).to_be_bytes()).collect();
    let buf1: Vec<u8> = (0..page1_len / 4).flat_map(|i| (0xbb00_0000u32 | i).to_be_bytes()).collect();
    ram.put(PAGE_A + first_off, &buf0);
    ram.put(PAGE_B, &buf1);
    put_table(
        &ram,
        TABLE,
        object_header((first_len + page1_len) / 64, true),
        &[pte(PAGE_A + first_off, first_len), pte(PAGE_B, page1_len)],
    );

    object_destination(&mut s);
    descriptor(&mut s, TABLE);

    let words = first_len / 4;
    assert_eq!(object_word(&mut s, 0), 0xaa00_0000);
    assert_eq!(object_word(&mut s, 1), 0xaa00_0001);
    assert_eq!(object_word(&mut s, words - 1), 0xaa00_0000 | (words - 1));
    assert_eq!(object_word(&mut s, words), 0xbb00_0000, "the first pixel of the second page");
    assert_eq!(object_word(&mut s, words + page1_len / 4 - 1), 0xbb00_0000 | (page1_len / 4 - 1));
    assert_eq!(object_word(&mut s, words + page1_len / 4), 0, "one texel past the transfer holds nothing");
    assert_eq!(ram.half(FENCE_BASE), 0, "no fence");
    assert!(rec.events(SOFTSYNC_VECTOR).is_empty());
    assert_eq!(rec.events(DMA_VECTOR), [true]);

    // A table above 16 MiB, one row: the high half reaches the decode.
    put_table(&ram, table_high, object_header(1, false), &[pte(PAGE_B, page1_len)]);
    descriptor(&mut s, table_high);
    assert_eq!(object_word(&mut s, 0), 0xbb00_0000);
    assert_eq!(object_word(&mut s, page1_len / 4 - 1), 0xbb00_0000 | (page1_len / 4 - 1));
}

/// A descriptor whose entries disagree with its header, one entry
/// claiming more bytes than the header's rectangle, fails the transfer
/// before anything lands. The board still consumed the descriptor, so the
/// DMA-done source the header asks for fires. Before the driver programs
/// the routing, a consumed descriptor sends nothing.
///
/// QEMU: command-fifo-dma-page-table (the failing and unrouted cases).
#[test]
fn a_transfer_that_disagrees_with_its_header_lands_nothing_but_still_completes() {
    let (mut s, rec, ram) = fenced_board();
    put_table(&ram, TABLE, object_header(1, true), &[pte(PAGE_A, 0xffff)]);
    ram.put(PAGE_A, &[0x11; 0x40]);

    object_destination(&mut s);
    descriptor(&mut s, TABLE);

    assert_eq!(rec.events(DMA_VECTOR), [true]);
    assert_eq!(object_word(&mut s, 0), 0);

    let (mut s, rec, ram) = board_with_ram();
    put_table(&ram, TABLE, object_header(1, true), &[pte(PAGE_A, 0xffff)]);
    descriptor(&mut s, TABLE);
    assert!(rec.silent(), "no destination is programmed");
}

/// A texture or a zoomed image under a glPixelTransfer scale and bias, as
/// traced: block 0x203b, then the upload, large by DMA with word 7's
/// transform bit and small by burst. A transfer without the bit is stored as
/// it comes.
#[test]
fn an_upload_takes_the_pixel_transfer_scale_and_bias() {
    let (mut s, _, ram) = board_with_ram();
    let one = consts::tex::SCALE_BIAS_ONE;
    object_destination(&mut s);
    // Red halved, green a quarter up.
    for w in [select(reg::TEX_SCALE_BIAS), one / 2, 0, one, one / 4, one, 0, one, 0] {
        cmd(&mut s, w);
    }
    let (pixel, changed) = ([200, 80, 40, 255], 100 << 24 | 144 << 16 | 40 << 8 | 255);
    ram.put(PAGE_A, &pixel.repeat(16));
    for (bit, want) in [(0, u32::from_be_bytes(pixel)), (dma::DRAW_TRANSFORM, changed)] {
        let mut header = object_header(1, false);
        header[dma::HDR_CONTROL] |= bit;
        put_table(&ram, TABLE, header, &[pte(PAGE_A, 64)]);
        descriptor(&mut s, TABLE);
        assert_eq!(object_word(&mut s, 0), want, "bit {bit:#x}");
    }

    cmd(&mut s, select(reg::GL_BEGIN));
    cmd(&mut s, consts::gl_cmd::PRIMITIVE_IMAGE);
    cmd(&mut s, consts::cmd::IMAGE_BOX);
    for v in [1.0f32, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 2.0, 0.0] {
        cmd(&mut s, v.to_bits());
    }
    for w in [consts::cmd::IMAGE_HEADER, 0x0010_104b, select(image::BURST_BASE | 1 << consts::cmd::ARITY_SHIFT | image::FMT_RGB), u32::from_be_bytes(pixel), select(reg::GL_END)] {
        cmd(&mut s, w);
    }
    assert_eq!(object_word(&mut s, 16), changed, "a burst");
}

/// The library uploads a texture, or the scratch image a zoomed
/// glDrawPixels draws from, while the window is still the pixel mode
/// (traced: pixtest zoombig, a 200x60 RGBA image to 0x16b800). An address
/// that is not the frame buffer the scan-out shows is memory: its texels
/// keep the source's alpha, where a put to the screen stores 255.
#[test]
fn an_upload_to_memory_the_select_does_not_name_keeps_its_alpha() {
    let (mut s, _, ram) = board_with_ram();
    ram.put(PAGE_A, &[0x11, 0x6c, 0xc7, 0x22].repeat(16));
    put_table(&ram, TABLE, object_header(1, false), &[pte(PAGE_A, 64)]);
    descriptor(&mut s, TABLE);
    assert_eq!(object_word(&mut s, 0), 0x116c_c722, "the window is selected; the object keeps its alpha");
}

/// One kick names one 128-byte work-list entry: the 32-byte header and up
/// to 12 page pairs, with no terminator when all twelve are used; the next
/// entry's words follow at once. Twelve one-row pairs fill the entry and
/// the 2 KiB after it are nonzero, as a following entry would be. The
/// transfer takes exactly the twelve rows.
///
/// QEMU: command-fifo-dma-full-entry.
#[test]
fn a_full_work_list_entry_takes_exactly_twelve_pages() {
    let (mut s, _, ram) = board_with_ram();
    let source = 0xb90000u64;
    let mut entries = Vec::new();
    for k in 0..12u64 {
        let row: Vec<u8> = (0..16u32).flat_map(|i| (0xcc00_0000u32 | (k as u32) << 8 | i).to_be_bytes()).collect();
        ram.put(source + k * dma::PAGE_SIZE, &row);
        entries.push(pte(source + k * dma::PAGE_SIZE, 64));
    }
    put_table(&ram, TABLE, object_header(12, false), &entries);
    // What would be the next entry: nonzero, so a missing terminator is noticed.
    let after = TABLE + dma::TABLE_HEADER + 12 * 8;
    ram.put(after, &[0xff; 0x800]);

    object_destination(&mut s);
    descriptor(&mut s, TABLE);

    for k in 0..12u32 {
        assert_eq!(object_word(&mut s, k * 16), 0xcc00_0000 | k << 8, "row {k}");
        assert_eq!(object_word(&mut s, k * 16 + 15), 0xcc00_0000 | k << 8 | 15, "row {k}");
    }
}

/// A clipped pixel transfer arrives as several operations: block 0x258
/// ahead of each, one entry per chunk whose header carries that chunk's
/// rows, the interrupt request on the last chunk only, and a host-write
/// tag after the last. Each chunk draws its own rows. A failed
/// operation's drain, block 0x044 with operand 0 and then a host-write
/// with slot 0xd0a, is accepted and writes its tag.
///
/// QEMU: command-fifo-dma-chunks.
#[test]
fn a_clipped_transfer_draws_chunk_by_chunk_and_interrupts_on_the_last() {
    let (mut s, rec, ram) = fenced_board();
    colour_destination(&mut s);
    let tables = [0xb80000u64, 0xb81000];
    let pages = [0xb84000u64, 0xb88000];
    let rows = [300u32, 364];

    for c in 0..2usize {
        let header = [
            0x2000,
            rows[c] << 16 | 200,
            0x50,
            1 << 16 | 2,
            0x8263_305a,
            0,
            8,
            if c == 1 { dma::IRQ_REQUEST } else { 0 } | 0x3201_0000,
        ];
        let mut px = [0u8; 8];
        px[..4].copy_from_slice(&(0x0010_2030u32 + c as u32).to_be_bytes());
        px[4..].copy_from_slice(&(0x0040_5060u32 + c as u32).to_be_bytes());
        ram.put(pages[c], &px);
        put_table(&ram, tables[c], header, &[pte(pages[c], 8)]);
        cmd(&mut s, 0x0001_0658);
        cmd(&mut s, 0x0012_0000);
        descriptor(&mut s, tables[c]);
        assert_eq!(rec.events(DMA_VECTOR).len(), c, "only the last chunk asks for the interrupt");
    }
    for w in [select(reg::HOST_WRITE), 3, 0x5a01] {
        cmd(&mut s, w);
    }

    assert_eq!(pixel(&s, 0, 200, 300), 0x1020_30ff);
    assert_eq!(pixel(&s, 0, 201, 300), 0x4050_60ff);
    assert_eq!(pixel(&s, 0, 200, 364), 0x1020_31ff);
    assert_eq!(pixel(&s, 0, 201, 364), 0x4050_61ff);
    assert_eq!(pixel(&s, 0, 200, 301), 0);
    assert_eq!(ram.half(FENCE_BASE + 6), 0x5a01);

    cmd(&mut s, 0x0001_0444);
    cmd(&mut s, 0);
    for w in [select(reg::HOST_WRITE), 0xd0a, 0x5a02] {
        cmd(&mut s, w);
    }
    assert_eq!(ram.half(FENCE_BASE + 2 * 0xd0a), 0x5a02);
}

/// A 3x2 image of 4-byte pixels at (200, 300) with a 4-byte gap after each
/// row: row 0 starts 8 bytes before the end of page A and finishes in page
/// B, then the gap, then row 1. The gap is never a pixel, and the header
/// asks for no interrupt unless word 7 says so.
///
/// QEMU: command-fifo-dma-image.
#[test]
fn an_image_transfer_skips_the_row_gap_and_crosses_pages() {
    let (mut s, rec, ram) = fenced_board();
    colour_destination(&mut s);
    let mut header = [0x2000, 300 << 16 | 200, 0x50, 2 << 16 | 3, 0x8263_305a, 4, 12, 0x3201_0000];
    let entries = [pte(PAGE_A + 0x3ff8, 8), pte(PAGE_B, 16)];
    ram.put(PAGE_A + 0x3ff8, &[0x00, 0xff, 0x00, 0x00, 0x00, 0x00, 0xff, 0x00]);
    let b: Vec<u8> = [0x0000_00ffu32, 0xdead_beef, 0x0011_2233, 0x0044_5566, 0x0077_8899]
        .iter()
        .flat_map(|w| w.to_be_bytes())
        .collect();
    ram.put(PAGE_B, &b);
    put_table(&ram, TABLE, header, &entries);

    descriptor(&mut s, TABLE);

    assert_eq!(pixel(&s, 0, 200, 300), 0xff00_00ff);
    assert_eq!(pixel(&s, 0, 201, 300), 0x00ff_00ff);
    assert_eq!(pixel(&s, 0, 202, 300), 0x0000_ffff);
    assert_eq!(pixel(&s, 0, 200, 301), 0x1122_33ff);
    assert_eq!(pixel(&s, 0, 201, 301), 0x4455_66ff);
    assert_eq!(pixel(&s, 0, 202, 301), 0x7788_99ff);
    assert_eq!(pixel(&s, 0, 203, 300), 0);
    assert_eq!(pixel(&s, 0, 200, 302), 0);
    assert!(rec.events(DMA_VECTOR).is_empty(), "the header did not ask for the interrupt");

    // The same transfer asking for it: the pixels again, and the packet.
    header[7] |= dma::IRQ_REQUEST;
    put_table(&ram, TABLE, header, &entries);
    descriptor(&mut s, TABLE);
    assert_eq!(pixel(&s, 0, 200, 300), 0xff00_00ff);
    assert_eq!(rec.events(DMA_VECTOR), [true]);
}

/// A transfer to another destination, an off-screen surface, lands there
/// and leaves the screen alone. Its word 7 carries no format
/// code, so the 4-byte pixels keep the 0x00RRGGBB rule.
///
/// QEMU: command-fifo-dma-image (the object destination).
#[test]
fn an_image_transfer_to_an_object_leaves_the_plane_alone() {
    let (mut s, _, ram) = board_with_ram();
    colour_destination(&mut s);
    let b: Vec<u8> = [0x0000_00ffu32, 0xdead_beef, 0x0011_2233].iter().flat_map(|w| w.to_be_bytes()).collect();
    ram.put(PAGE_B, &b);
    let header = [0x16a000, 0, 0x10, 1 << 16 | 3, 0x8002_5000, 0, 12, 0x3201_0000];
    put_table(&ram, TABLE, header, &[pte(PAGE_B, 12)]);

    descriptor(&mut s, TABLE);

    // Word 4 0x80025000: 8-byte pixels and fields, which hold the word whole.
    let word = |x| mem_word(&s, 0x16a000, 0x10, 3, Codec::Lanes, x, 0);
    assert_eq!(word(0), 0x0000_ffff);
    assert_eq!(word(1), 0xadbe_efff);
    assert_eq!(word(2), 0x1122_33ff);
    assert_eq!(word(3), 0);
    assert_eq!(pixel(&s, 0, 0, 0), 0);
}

/// A guest page with a guard byte pattern, and the transfer table at
/// `TABLE` naming the 4 bytes at its offset 16 for one pixel.
fn readback_table(s: &mut Board, ram: &Ram, header: [u32; 8]) {
    put_table(ram, TABLE, header, &[pte(PAGE_A + 16, 4)]);
    descriptor(s, TABLE);
}

/// Direction is word 7 bit 24 alone. The X server's 24-bit visual header
/// with the 0x4c format byte reads a screen pixel back as the bytes A, B,
/// G, R with alpha zero, and leaves the plane alone. The same header with
/// bit 24 clear paints the host bytes and writes nothing to the guest.
/// With a zero format byte the GL vocabulary applies: this word 4 is
/// class 2 code 11, ABGR bytes, so the same pixel comes back A, B, G, R
/// with its own alpha.
///
/// QEMU: readback/direction.
#[test]
fn a_readback_sends_the_pixel_to_the_guest_as_abgr() {
    let (mut s, rec, ram) = fenced_board();
    colour_destination(&mut s);
    let mut header = [0x2000, 300 << 16 | 200, 0x50, 0x10001, 0x8263_305a, 0, 4, 0x3301_004c];
    pixel_write(&mut s, 200, 300, 0xc0ff_eeff);
    ram.put(PAGE_A, &[0xa5; 36]);
    let mut expect = [0xa5u8; 36];

    readback_table(&mut s, &ram, header);
    expect[16..20].copy_from_slice(&[0x00, 0xee, 0xff, 0xc0]);
    assert_eq!(ram.get(PAGE_A, 36), expect);
    assert_eq!(pixel(&s, 0, 200, 300), 0xc0ff_eeff, "the plane is left alone");
    assert!(rec.events(DMA_VECTOR).is_empty(), "bit 31 clear: no DMA-done");

    // Bit 24 clear: an upload of the seed, and the guest stays as it was.
    ram.put(PAGE_A + 16, &[0x00, 0x11, 0x22, 0x33]);
    expect[16..20].copy_from_slice(&[0x00, 0x11, 0x22, 0x33]);
    header[7] = 0x3201_004c;
    readback_table(&mut s, &ram, header);
    assert_eq!(pixel(&s, 0, 200, 300), 0x3322_11ff);
    assert_eq!(ram.get(PAGE_A, 36), expect);

    // A zero format byte with this word 4: the GL read of ABGR bytes.
    ram.put(PAGE_A, &[0xa5; 36]);
    header[7] = 0x3301_0000;
    readback_table(&mut s, &ram, header);
    expect[16..20].copy_from_slice(&[0xff, 0x11, 0x22, 0x33]);
    assert_eq!(ram.get(PAGE_A, 36), expect);
    assert_eq!(pixel(&s, 0, 200, 300), 0x3322_11ff);
}

/// The X server's colour-index save of screen pixels, as the Motif text
/// cursor's save-under sends it: the frame buffer named by address (not
/// the read drawable), word 4 class 0 code 1, the 0x41 format byte, one
/// byte a pixel. Board memory records no display mode, so the byte is the
/// field's as it stands. Refusing the read left the guest's buffer as it
/// was, and the cursor's restore then painted that (zero) back: a black
/// block wherever the cursor had been.
#[test]
fn an_index_read_of_board_memory_by_address_returns_the_field_byte() {
    let (mut s, _, ram) = fenced_board();
    colour_destination(&mut s);
    pixel_write(&mut s, 200, 300, 0x2a);
    ram.put(PAGE_A, &[0xa5; 36]);
    let mut expect = [0xa5u8; 36];

    put_table(&ram, TABLE, [0x2000, 300 << 16 | 200, 0x50, 0x10001, 0x8263_3008, 0, 1, 0x3305_0041], &[pte(PAGE_A + 16, 1)]);
    descriptor(&mut s, TABLE);

    expect[16] = 0x2a;
    assert_eq!(ram.get(PAGE_A, 36), expect);
    assert_eq!(pixel(&s, 0, 200, 300), 0x2a, "the plane is left alone");
}

/// The X server's 24-bit TrueColor visuals have red mask 0xff and blue
/// mask 0xff0000, so an XPutImage pixel is 0x00BBGGRR and the server's DMA
/// put names it with source code 0x4c, bytes A, B, G, R. An orange pixel
/// (red 0xfd, green 0x9b, blue 0x01) arrives as 00 01 9b fd and must land
/// orange, not blue.
///
/// QEMU: readback/put-abgr-x-image.
#[test]
fn an_xputimage_pixel_in_abgr_order_lands_orange_not_blue() {
    let (mut s, _, ram) = board_with_ram();
    colour_destination(&mut s);
    ram.put(PAGE_A + 16, &[0x00, 0x01, 0x9b, 0xfd]);

    readback_table(&mut s, &ram, [0x2000, 300 << 16 | 200, 0x50, 0x10001, 0x8263_305a, 0, 4, 0x3201_004c]);

    assert_eq!(pixel(&s, 0, 200, 300), 0xfd9b_01ff);
}

/// The kernel driver's context switch: one 8-byte store to the switch port
/// completes by writing a nonzero word into the shadow page the shadow
/// address registers name, at the offset the driver polls. No interrupt
/// and no command-FIFO words are involved.
///
/// QEMU: context-switch-completion.
#[test]
fn a_context_switch_writes_its_done_word_into_the_shadow_page() {
    let (mut s, rec, ram) = board_with_ram();
    let base = 0xb70000u64;
    reg_write(&mut s, ctx::SHADOW_ADDR_UPPER, 0);
    reg_write(&mut s, ctx::SHADOW_ADDR_LOWER, base as u32);
    let done = |ram: &Ram| ram.get(base + ctx::SWITCH_DONE_OFFSET, 4);
    assert_eq!(done(&ram), [0; 4]);

    s.mmio_write(ctx::SWITCH_PORT, 0x0000_0700_0001_0001, 8);

    assert_ne!(done(&ram), [0; 4]);
    assert!(rec.silent());
}

/// With no shadow address programmed, the reset value, the switch has
/// nowhere to complete into. It writes nothing rather than guess an
/// address.
///
/// QEMU: context-switch-without-shadow-address-is-a-guest-error.
#[test]
fn a_context_switch_with_no_shadow_address_writes_nothing() {
    let (mut s, _, ram) = board_with_ram();
    let before = ram.get(0, 0x2000);

    s.mmio_write(ctx::SWITCH_PORT, 0x0000_0700_0001_0001, 8);

    assert_eq!(ram.get(0, 0x2000), before);
}


/// The pixel mode the X server selects at the screen before it puts a
/// colour-index image (traced: LightWave Modeler's viewports).
const CI16_MODE: u32 = 0x2008_6980;

/// Index `(x, y)` of the screen's front field as CI16_MODE lays it out.
fn index_at(s: &Board, x: i32, y: i32) -> u32 {
    use crate::field::Layout;
    use crate::vram::Format;
    s.gpu_sync();
    let f = Format::decode(CI16_MODE);
    let field = Layout::of(f).field(false);
    Rows::new(s.vram_ptr(), View::colour(&Surface::new(0x2000, 0x50, f.fb_log2), field, MAX_DIM)).load_word(x, y).unwrap()
}

/// The X server puts a colour-index image as 2-byte big-endian indices,
/// source code 0x61 at bpp index 0, into the front field at byte 6 of the
/// 16-byte screen pixel (word 4 0x83331071, LightWave's header with a
/// smaller rectangle). Each index lands whole up to the board's 12 bits,
/// the row gap is skipped, and nothing outside the rectangle is touched.
///
/// QEMU: readback/put-ci16-x-image.
#[test]
fn a_ci16_image_put_lands_its_indices_in_the_index_field() {
    let (mut s, _, ram) = board_with_ram();
    for w in [select(reg::DEST_SELECT), 0x2000, 0x50, CI16_MODE, 0] {
        s.mmio_write(ODSY_USER_CMD_FIFO, w as u64, 4);
    }
    let src: Vec<u8> = [0x0123u16, 0x0456, 0x0fff, 0xdead, 0x0001, 0x0a5a, 0x1234]
        .iter()
        .flat_map(|v| v.to_be_bytes())
        .collect();
    ram.put(PAGE_A, &src);
    let header = [0x2000, 312 << 16 | 147, 0x50, 2 << 16 | 3, 0x8333_1071, 2, 6, 0x3200_0061];
    put_table(&ram, TABLE, header, &[pte(PAGE_A, 12)]);

    descriptor(&mut s, TABLE);

    assert_eq!(index_at(&s, 147, 312), 0x123);
    assert_eq!(index_at(&s, 148, 312), 0x456);
    assert_eq!(index_at(&s, 149, 312), 0xfff);
    assert_eq!(index_at(&s, 147, 313), 0x001);
    assert_eq!(index_at(&s, 148, 313), 0xa5a);
    assert_eq!(index_at(&s, 149, 313), 0x234, "indices keep the board's 12 bits");
    assert_eq!(index_at(&s, 150, 312), 0);
    assert_eq!(index_at(&s, 146, 313), 0);
    assert_eq!(index_at(&s, 147, 314), 0);
}

/// The X server's 30-bit TrueColor save of screen pixels, as the Motif text
/// cursor's save-under sends it in nedit's file dialog: the frame buffer
/// named by address with the window's pixel mode selected, word 7 write
/// code 0x10c (ABGR, 2_10_10_10_REV), four bytes a pixel. Refusing the
/// code left the guest's buffer as it was, and the cursor's restore then
/// painted that back: the glyph columns under the cursor vanished.
#[test]
fn a_30_bit_save_under_returns_abgr_2_10_10_10_rev() {
    use crate::field::Layout;
    use crate::vram::Format;
    const MODE: u32 = 0x2000_6960;
    let (mut s, _, ram) = fenced_board();
    for w in [select(reg::DEST_SELECT), 0x2000, 0x50, MODE, 0] {
        s.mmio_write(ODSY_USER_CMD_FIFO, w as u64, 4);
    }
    s.gpu_sync();
    let f = Format::decode(MODE);
    let rows = Rows::new(s.vram_ptr(), View::colour(&Surface::new(0x2000, 0x50, f.fb_log2), Layout::of(f).field(false), MAX_DIM));
    rows.store_word(200, 300, 0xffff_ffff);
    rows.store_word(201, 300, 0x4747_4700);
    ram.put(PAGE_A, &[0xa5; 40]);
    let mut expect = [0xa5u8; 40];

    put_table(&ram, TABLE, [0x2000, 300 << 16 | 200, 0x50, 0x10002, 0x8223_3062, 0, 8, 0xb301_010c], &[pte(PAGE_A + 16, 8)]);
    descriptor(&mut s, TABLE);

    // Ten bits a channel: 0x47 widens to 0x11d, as the plane holds it.
    expect[16..20].copy_from_slice(&0xffff_ffffu32.to_be_bytes());
    expect[20..24].copy_from_slice(&0x11d4_751du32.to_be_bytes());
    assert_eq!(ram.get(PAGE_A, 40), expect);
}

/// buttonfly's texture font: a luminance-alpha texture uploaded by address
/// with no level selected, word 4 0x80001000 (2-byte fields, format byte
/// 0) and source code 0x48, into the level its descriptor later names as
/// format 0xb, a luminance byte then an alpha byte. Each texel keeps its
/// two bytes. Stored as four 4-bit components, a clear texel (L 0xff, A 0)
/// read back with alpha 0xf0 and every glyph drew as an opaque box.
#[test]
fn a_luminance_alpha_texture_upload_keeps_its_alpha() {
    let (mut s, _, ram) = board_with_ram();
    colour_destination(&mut s);
    ram.put(PAGE_B, &[0xff, 0x00, 0x80, 0xff, 0x3c, 0x5a]);
    let header = [0x16d000, 0, 0x10, 1 << 16 | 3, 0x8000_1000, 0, 6, 0x3200_0048];
    put_table(&ram, TABLE, header, &[pte(PAGE_B, 6)]);

    descriptor(&mut s, TABLE);

    let lum_alpha = Codec::Texel { bytes: 2, field: crate::field::FIELD_TWO };
    let word = |x| mem_word(&s, 0x16d000, 0x10, 1, lum_alpha, x, 0);
    assert_eq!(word(0), 0xffff_ff00);
    assert_eq!(word(1), 0x8080_80ff);
    assert_eq!(word(2), 0x3c3c_3c5a);
}

/// Level descriptor `i`'s three words, as the library sends them.
fn tex_level(s: &mut Board, i: u32, word0: u32, word1: u32) {
    for w in [select(reg::TEX_LEVEL + i), word0, word1, 0] {
        s.mmio_write(ODSY_USER_CMD_FIFO, w as u64, 4);
    }
}

/// The board model checks each texture level the library names against
/// the upload that wrote its memory: buttonfly's luminance-alpha font
/// (format index 0xb over a 2-byte upload of code 0x48) agrees; the same
/// memory named as format index 0xc (four 4-bit components) does not, and
/// the disagreement is counted and kept for `vpro status`.
#[cfg(feature = "vprodiag")]
#[test]
fn a_level_is_checked_against_the_upload_that_wrote_it() {
    let (mut s, _, ram) = board_with_ram();
    colour_destination(&mut s);
    ram.put(PAGE_B, &[0xff, 0x00, 0x80, 0xff]);
    put_table(&ram, TABLE, [0x16d000, 0, 0x10, 1 << 16 | 2, 0x8000_1000, 0, 4, 0x3200_0048], &[pte(PAGE_B, 4)]);
    descriptor(&mut s, TABLE);

    tex_level(&mut s, 0, 0x16d000, 0x00b0_0010);
    s.gpu_sync();
    assert_eq!((s.diag.packing.checked, s.diag.packing.mismatch_count), (1, 0));

    // Each upload is checked once: a second draw's descriptor is not.
    tex_level(&mut s, 0, 0x16d000, 0x00c0_0010);
    s.gpu_sync();
    assert_eq!((s.diag.packing.checked, s.diag.packing.mismatch_count), (1, 0));

    descriptor(&mut s, TABLE);
    tex_level(&mut s, 0, 0x16d000, 0x00c0_0010);
    s.gpu_sync();
    assert_eq!((s.diag.packing.checked, s.diag.packing.mismatch_count), (2, 1));
    assert!(s.diag.packing.mismatches[0].contains("word 4 0x80001000"), "{}", s.diag.packing.mismatches[0]);
}

/// glprim's 256x256 LUMINANCE (and INTENSITY) texture: a one-byte source,
/// code 0x42, uploaded by address with no level selected under the same
/// word 4 as buttonfly's font, into the level its descriptor names as
/// format index 4, one byte a texel's value. The board model's packing
/// check found it stored as four 4-bit components.
#[test]
fn a_luminance_texture_upload_keeps_its_byte() {
    let (mut s, _, ram) = board_with_ram();
    colour_destination(&mut s);
    ram.put(PAGE_B, &[0x00, 0x80, 0xff, 0x5a]);
    put_table(&ram, TABLE, [0x16d000, 0, 0x10, 1 << 16 | 4, 0x8000_1000, 0, 4, 0x3205_0042], &[pte(PAGE_B, 4)]);

    descriptor(&mut s, TABLE);
    tex_level(&mut s, 0, 0x16d000, 0x0040_0010);
    s.gpu_sync();

    let one = Codec::Texel { bytes: 2, field: crate::field::FIELD_ONE };
    let word = |x| mem_word(&s, 0x16d000, 0x10, 1, one, x, 0);
    assert_eq!([word(0), word(1), word(2), word(3)], [0, 0x8080_8080, 0xffff_ffff, 0x5a5a_5a5a]);
    #[cfg(feature = "vprodiag")]
    assert_eq!((s.diag.packing.checked, s.diag.packing.mismatch_count), (1, 0));
}

/// An 8-byte level names format index 33 (four components) over an
/// upload stored as four 12-bit lanes: the same storage, not a
/// disagreement.
#[cfg(feature = "vprodiag")]
#[test]
fn an_eight_byte_level_over_lanes_is_the_same_packing() {
    let (mut s, _, ram) = board_with_ram();
    colour_destination(&mut s);
    ram.put(PAGE_B, &[0x11, 0x22, 0x33, 0x44]);
    put_table(&ram, TABLE, [0x16b000, 0, 0x10, 1 << 16 | 1, 0x8002_5000, 0, 4, 0x3201_004b], &[pte(PAGE_B, 4)]);

    descriptor(&mut s, TABLE);
    tex_level(&mut s, 0, 0x16b000, 0x8210_0010);
    s.gpu_sync();

    assert_eq!((s.diag.packing.checked, s.diag.packing.mismatch_count), (1, 0));
}

/// Direct-DMA upload of packed 5:5:5:1 texels (GL_RGBA,
/// GL_UNSIGNED_SHORT_5_5_5_1, control code 0xeb at 2 bytes/pixel, word 4
/// 0x80001000) into an unselected RGB5_A1 texture level: what ioquake3's
/// pre-lit wall baker sends for 512x512 and 256x256 mip levels while an
/// earlier 4-byte 1x1 texture is still selected. The DMA decodes the
/// packed 5:5:5:1 words and stores them in FIELD_PACKED so level format
/// index 13 agrees and every 5-bit channel round-trips intact.
#[test]
fn a_packed_5551_texture_dma_upload_lands_in_field_packed() {
    let (mut s, _, ram) = board_with_ram();
    // An unrelated 4-byte scratch texture stays selected, as in ioquake3.
    object_destination(&mut s);
    // Four big-endian 5:5:5:1 texels: red/opaque, green/opaque, blue/transparent, mid-grey/opaque.
    let raw: [u16; 4] = [
        (31 << 11) | 1,
        (31 << 6) | 1,
        (31 << 1),
        (16 << 11) | (8 << 6) | (4 << 1) | 1,
    ];
    let bytes: Vec<u8> = raw.iter().flat_map(|w| w.to_be_bytes()).collect();
    ram.put(PAGE_B, &bytes);
    put_table(&ram, TABLE, [0x213800, 0, 32, 1 << 16 | 4, 0x8000_1000, 0, 8, 0x3200_00eb], &[pte(PAGE_B, 8)]);

    descriptor(&mut s, TABLE);
    tex_level(&mut s, 0, 0x213800, 0x00d0_0020);
    s.gpu_sync();

    let packed = Codec::Texel { bytes: 2, field: crate::field::FIELD_PACKED };
    let word = |x| mem_word(&s, 0x213800, 32, 1, packed, x, 0);
    assert_eq!(word(0), 0xff00_00ff);
    assert_eq!(word(1), 0x00ff_00ff);
    assert_eq!(word(2), 0x0000_ff00);
    // 16 -> 0x84, 8 -> 0x42, 4 -> 0x21, 1 -> 0xff
    assert_eq!(word(3), 0x8442_21ff);
    assert!(!s.diag.dma_bpp_reported);
    assert!(!s.diag.dma_code_reported);
    #[cfg(feature = "vprodiag")]
    assert_eq!((s.diag.packing.checked, s.diag.packing.mismatch_count), (1, 0));
}

/// Direct-DMA uploads of packed 4:4:4:4 (0xcb), 10:10:10:2 (0x10b), 5:6:5
/// (0x149 into RGBA8) and byte-swapped 5:5:5:1 (0x4eb) decode through the
/// write table and pick the matching destination field packing.
#[test]
fn packed_and_swapped_texture_dma_uploads_decode_and_pack() {
    let (mut s, _, ram) = board_with_ram();
    colour_destination(&mut s);

    // 4:4:4:4 (0xcb) into 2-byte FIELD_FOUR (format index 12).
    ram.put(PAGE_A, &[0xf0, 0x84]);
    put_table(&ram, TABLE, [0x220000, 0, 16, 1 << 16 | 1, 0x8000_1000, 0, 2, 0x3200_00cb], &[pte(PAGE_A, 2)]);
    descriptor(&mut s, TABLE);
    tex_level(&mut s, 0, 0x220000, 0x00c0_0010);
    assert_eq!(mem_word(&s, 0x220000, 16, 1, Codec::Texel { bytes: 2, field: crate::field::FIELD_FOUR }, 0, 0), 0xff00_8844);

    // 10:10:10:2 (0x10b) into 4-byte FIELD_PACKED (format index 18).
    let p10 = (0x3ffu32 << 22) | (0x200u32 << 12) | (0x000u32 << 2) | 3;
    ram.put(PAGE_A, &p10.to_be_bytes());
    put_table(&ram, TABLE, [0x224000, 0, 16, 1 << 16 | 1, 0x8001_3000, 0, 4, 0x3201_010b], &[pte(PAGE_A, 4)]);
    descriptor(&mut s, TABLE);
    tex_level(&mut s, 1, 0x224000, 0x4120_0010);
    assert_eq!(mem_word(&s, 0x224000, 16, 2, Codec::Texel { bytes: 4, field: crate::field::FIELD_PACKED }, 0, 0), 0xff80_00ff);

    // 5:6:5 (0x149) into 4-byte RGBA8 (format index 17).
    ram.put(PAGE_A, &0xf800u16.to_be_bytes());
    put_table(&ram, TABLE, [0x228000, 0, 16, 1 << 16 | 1, 0x8001_3000, 0, 2, 0x3200_0149], &[pte(PAGE_A, 2)]);
    descriptor(&mut s, TABLE);
    tex_level(&mut s, 2, 0x228000, 0x4110_0010);
    assert_eq!(mem_word(&s, 0x228000, 16, 2, Codec::Texel { bytes: 4, field: crate::field::FIELD_FOUR }, 0, 0), 0xff00_00ff);

    // Byte-swapped 5:5:5:1 (bit 10 set: 0x4eb) into 2-byte FIELD_PACKED.
    let swapped = ((31u16 << 11) | 1).to_le_bytes();
    ram.put(PAGE_A, &swapped);
    put_table(&ram, TABLE, [0x22c000, 0, 16, 1 << 16 | 1, 0x8000_1000, 0, 2, 0x3200_04eb], &[pte(PAGE_A, 2)]);
    descriptor(&mut s, TABLE);
    tex_level(&mut s, 3, 0x22c000, 0x00d0_0010);
    assert_eq!(mem_word(&s, 0x22c000, 16, 1, Codec::Texel { bytes: 2, field: crate::field::FIELD_PACKED }, 0, 0), 0xff00_00ff);

    #[cfg(feature = "vprodiag")]
    assert_eq!((s.diag.packing.checked, s.diag.packing.mismatch_count), (4, 0));
}

/// Strips of a picture, top down or bottom up, are fetched as one from the
/// second picture on; another place, width or a stray row is fetched alone.
#[test]
fn the_strips_of_a_picture_are_fetched_together_from_the_second_picture_on() {
    use crate::dma::ReadStrips;
    use crate::view::View;
    let v = [View::default(); 2];
    for up in [false, true] {
        let mut s = ReadStrips::default();
        let strips: Vec<(i64, i64)> = (0..8).map(|i| if up { 7 - i } else { i }).map(|i| (i * 72, i * 72 + 71)).collect();
        for &(a, b) in &strips {
            assert_eq!(s.rows(v, 0, 1024, a, b), (a, b), "first picture");
        }
        for picture in 0..2 {
            for &(a, b) in &strips {
                assert_eq!(s.rows(v, 0, 1024, a, b), (0, 575), "picture {picture} after it");
            }
        }
        assert_eq!(s.rows(v, 0, 1024, 600, 610), (600, 610));
        assert_eq!(s.rows(v, 0, 512, 0, 71), (0, 71));
        assert_eq!(s.rows(v, 4, 512, 0, 71), (0, 71));
    }
}
