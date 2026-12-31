//! Register-contract tests for the Personal Video board, in the terms the
//! IRIX drivers use: the bus probe, the FPGA load and the I2C bus.

use super::*;
use crate::dev::bridge::reg;
use crate::dev::xtalk_test_doubles::{Heart, Memory};

fn board() -> EvoBoard {
    EvoBoard::new(11, Upstream::single(crate::ip30::HEART_HOST, Arc::new(Memory::new(&[(0, 0x1000)])), Arc::new(Heart::default())), None)
}

fn get(b: &EvoBoard, off: u64) -> u32 {
    let r = b.bridge().read32(off);
    assert!(r.is_ok());
    r.data
}

/// A miscellaneous register, as the driver reads one.
fn misc(b: &EvoBoard, n: usize) -> u32 {
    get(b, at(block::MISC, n)) >> 16
}

/// Register `n` of the block at `block`, as the driver addresses it.
fn at(block: usize, n: usize) -> u64 {
    BOARD_BASE + (block + n * 16) as u64 + 4
}

#[test]
fn the_probe_finds_a_gio_bridge_with_the_product_the_driver_wants() {
    let b = board();
    let status = || get(&b, u64::from(reg::STATUS) + 4);
    assert_eq!(status() & 0x20, 0, "GIO mode");
    b.power_on();
    assert_eq!(status() & 0x20, 0, "the strap survives a reset");
    let id = [(0x20_0000, 24), (0x60_0000, 16), (0x70_0000, 8), (0x80_0000, 0)].iter()
        .fold(0, |id, &(slot, shift)| id | (get(&b, slot + 4) & 0x7f) << shift);
    assert_eq!(id, 0x1111_4200);
    assert_eq!(b.bridge().read64(0x20_0000).data & 0x7f, 0x11, "the same chip by a doubleword read");
    assert_eq!(get(&b, at(block::REVISION, 0)) & 0xff, 2);
}

#[test]
fn an_fpga_is_done_with_the_last_byte_after_a_program_pulse() {
    let b = board();
    let program = at(block::MISC, MISC_PROGRAM);
    let done = || misc(&b, MISC_DONE);
    for (n, len) in BITSTREAMS.into_iter().enumerate() {
        let bit = 1 << n;
        for level in [0x1ff, 0x1ff & !bit, 0x1ff] {
            assert_eq!(b.bridge().write32(program, level), BUS_OK);
        }
        assert_ne!(misc(&b, MISC_PROGRAM) & bit, 0, "ready");
        for _ in 0..len {
            assert_eq!(done() & bit, 0, "FPGA {n} still loading");
            assert_eq!(b.bridge().write8(at(block::FPGA_CONFIG, n * 16), 0xa5), BUS_OK);
        }
        assert_ne!(done() & bit, 0, "FPGA {n} loaded");
    }
    assert_eq!(done(), 0x1ff);
    b.bridge().write32(program, 0x1fe);
    assert_eq!(done(), 0x1fe, "a pulse clears its own chip alone");
}

/// The driver's sequences against the controller: set it up, write a
/// register, and read one after a dummy read.
struct I2c<'a>(&'a EvoBoard);

impl I2c<'_> {
    fn out(&self, n: usize, v: u8) {
        assert_eq!(self.0.bridge().write8(at(block::I2C, n), v), BUS_OK);
    }

    fn inb(&self, n: usize) -> u8 {
        self.0.bridge().read8(at(block::I2C, n)).data
    }

    fn setup(&self) {
        for (n, v) in [(1, 0x80), (0, 0x55), (1, 0xa0), (0, 0x1f), (1, 0xc1)] {
            self.out(n, v);
        }
    }

    fn send(&self, addr: u8, bytes: &[u8]) {
        self.out(0, addr);
        self.out(1, 0xc5);
        for &b in bytes {
            assert_eq!(self.inb(1) & 0x80, 0, "byte done");
            self.out(0, b);
        }
        assert_eq!(self.inb(1) & 0x80, 0);
        self.out(1, 0xc3);
    }

    fn read(&self, addr: u8, reg: u8) -> Option<u8> {
        self.send(addr, &[reg]);
        self.out(0, addr | 1);
        self.out(1, 0xc5);
        let status = self.inb(1);
        assert_eq!(status & 0x80, 0);
        let v = (status & 0x08 == 0).then(|| {
            self.inb(0);
            self.out(1, 0x40);
            self.inb(0)
        });
        self.out(1, 0xc3);
        self.inb(0);
        v
    }
}

#[test]
fn the_decoder_answers_and_the_digital_inputs_do_not() {
    let b = board();
    let i2c = I2c(&b);
    i2c.setup();
    assert_eq!(i2c.read(0x48, 0x1f), Some(0x40), "the decoder has no signal");
    i2c.send(0x48, &[0x0a, 0x80]);
    i2c.send(0x88, &[0x3a, 0x13]);
    assert_eq!(i2c.read(0x48, 0x0a), Some(0x80));
    assert_eq!(i2c.read(0x88, 0x3a), Some(0x13));
    for absent in [0x56, 0x70, 0x68, 0xb6] {
        assert_eq!(i2c.read(absent, 2), None, "{absent:#x}");
    }
    assert_eq!(i2c.read(0x48, 0x1f), Some(0x40), "the bus works on after a refusal");
}

#[test]
fn a_vgi1_status_write_clears_the_bits_it_has() {
    let b = board();
    let status = || b.bridge().read64(0x60_2300).data & 0x3fff;
    b.bridge().write64(0x60_2010, vgi1::status::IN_USE);
    b.card().st.lock().vgi1[1].begin(false, Duration::from_micros(64));
    assert_eq!(status(), 1);
    b.bridge().write64(0x60_2300, 0x2);
    assert_eq!(status(), 1);
    b.bridge().write64(0x60_2300, 0x1);
    assert_eq!(status(), 0);
    b.bridge().write64(0x20_1210, 0x1234_5678_9abc_def0);
    assert_eq!((get(&b, 0x20_1210), get(&b, 0x20_1214)), (0x1234_5678, 0x9abc_def0));
}

#[test]
fn a_snapshot_round_trips() {
    let src = board();
    I2c(&src).setup();
    I2c(&src).send(0x48, &[0x0a, 0x80]);
    src.bridge().write8(at(block::FPGA_CONFIG, 16), 1);
    src.bridge().write32(at(0x4000, 3), 0x77);
    src.bridge().write64(0x20_0010, 0x1f);
    let dst = board();
    dst.load_state(&src.save_state()).unwrap();
    assert_eq!(dst.save_state(), src.save_state());
    assert_eq!(get(&dst, at(0x4000, 3)), 0x77);
    assert_eq!(I2c(&dst).read(0x48, 0x0a), Some(0x80));
}

/// Memory at bus addresses, with a page list at 0x100: page 2, then 5 and on.
struct Ram(Mutex<Vec<u8>>);

impl Ram {
    fn new() -> Self {
        Self::with_pages(90)
    }

    fn with_pages(count: u64) -> Self {
        let mut m = vec![0xee; 0x18_0000];
        for (n, d) in (0..count).map(|n| if n == 0 { 2 } else { 4 + n } | if n == count - 1 { 0xf << 32 } else { 0 }).enumerate() {
            m[0x100 + n * 8..][..8].copy_from_slice(&d.to_be_bytes());
        }
        Ram(Mutex::new(m))
    }

    fn at(&self, a: usize, n: usize) -> Vec<u8> {
        self.0.lock()[a..a + n].to_vec()
    }
}

impl PciDma for Ram {
    fn dma_read(&self, a: u64, b: &mut [u8]) -> crate::pci::PciDmaStatus {
        b.copy_from_slice(&self.at(a as usize, b.len()));
        crate::pci::PciDmaStatus::Ok
    }

    fn dma_write(&self, a: u64, d: &[u8]) -> crate::pci::PciDmaStatus {
        self.0.lock()[a as usize..a as usize + d.len()].copy_from_slice(d);
        crate::pci::PciDmaStatus::Ok
    }
}

/// A 720x243 field, white but for a red pair at the left of its top line.
fn red_corner() -> Field {
    let mut p = [128, 235, 128, 235].repeat(360 * 243);
    p[..4].copy_from_slice(&[90, 81, 240, 81]);
    Field { parity: crate::video_source::FieldParity::Odd, width: 720, height: 243, pixels: p.into() }
}

/// Program a channel as IRIX does and take a field through it.
fn captured(setup: u64, bytes_per_line: u64, down: bool, scaler: Option<(u16, u16)>, horizontal: u64, lines: u64) -> Ram {
    let mut chip = Vgi1::new();
    let down = if down { 1 << 48 } else { 0 };
    for (off, v) in [(0x1000, setup), (0x1040, bytes_per_line), (0x1010, 0x2f1b), (0x1020, horizontal), (0x1030, lines << 16 | 0x11), (0x1210, 0x20), (0x1220, 0x100 | down), (0x1200, 1)] {
        chip.write(off, v, u64::MAX);
    }
    chip.begin(false, Duration::from_micros(64));
    let mut s = Scaler::default();
    if let Some((w, h)) = scaler {
        for (i, v) in [244u16, 720, h, w].into_iter().flat_map(u16::to_le_bytes).enumerate() {
            s.write(0, i as u8);
            s.write(0x10, v);
        }
    }
    let ram = Ram::new();
    chip.transfers()[0].expect("taken").run(&red_corner(), &s.scale((720, 243)), &ram, &mut vgi1::Scratch::default()).unwrap();
    ram
}

/// The setup values IRIX writes for each packing, and the bytes SGI's
/// Programmer's Guide gives it.
#[test]
fn each_packing_has_the_bytes_the_guide_gives() {
    for (name, setup, bytes, red) in [
        ("YVYU_422_8", 0x9fff_0040_1080u64, 2u64, vec![90, 81, 240, 81]),
        ("YVYU_422_10", 0x9fff_0040_1081, 4, vec![90, 0, 81, 0, 240, 0, 81, 0]),
        ("ABGR_8", 0x9fff_0040_10a4, 4, vec![255, 0, 0, 255]),
        ("RGBA_8", 0x9fff_0040_10ac, 4, vec![255, 0, 0, 255]),
        ("BGR_8_P", 0xbfff_0040_10a4, 3, vec![255, 0, 0]),
        ("AUYV_4444_8", 0x9fff_0040_1084, 4, vec![240, 81, 90, 255]),
        ("YUVA_4444_8", 0x9fff_0040_108c, 4, vec![255, 90, 81, 240]),
        ("UYV_8_P", 0xbfff_0040_1084, 3, vec![240, 81, 90]),
    ] {
        let line = 720 * bytes;
        let ram = captured(setup, line, false, None, 0x5a0_0110, 243);
        assert_eq!(ram.at(0x8020, red.len()), red, "{name}");
        // Interleaved, the line below is the other field's.
        assert_eq!(ram.at(0x8020 + line as usize, 4), [0xee; 4], "{name}");
        assert_ne!(ram.at(0x8020 + 2 * line as usize, 4), [0xee; 4], "{name}");
        let down = captured(setup, line, true, None, 0x5a0_0110, 243);
        assert_eq!(down.at(0x8020 + line as usize, red.len()), red, "{name}");
        assert_eq!(down.at(0x8020, 4), [0xee; 4], "{name}");
    }
}

/// What was captured, sent out again, is the picture that came in.
#[test]
fn a_field_sent_to_the_output_is_the_one_captured() {
    const RED: u32 = 0xff00_00fe;
    let near = |a: u32, b: u32| a.to_le_bytes().iter().zip(b.to_le_bytes()).all(|(a, b)| a.abs_diff(b) <= 2);
    for (setup, bytes) in [(0x9fff_0040_1080u64, 2u64), (0x9fff_0040_1081, 4), (0x9fff_0040_10a4, 4), (0x9fff_0040_10ac, 4), (0xbfff_0040_10a4, 3), (0x9fff_0040_1084, 4), (0x9fff_0040_108c, 4)] {
        let line = 720 * bytes;
        let ram = captured(setup, line, false, None, 0x5a0_0110, 243);
        let mut chip = Vgi1::new();
        for (off, v) in [(0x1000, setup | 0x40), (0x1040, line), (0x1010, 0x2f1b), (0x1020, 0x5a0_0110), (0x1030, 243 << 16 | 0x11), (0x1210, 0x20), (0x1220, 0x100), (0x1200, 1)] {
            chip.write(off, v, u64::MAX);
        }
        chip.begin(false, Duration::from_micros(64));
        let t = chip.transfers()[0].expect("taken");
        assert!(t.to_video());
        let mut frame = Frame::new(VideoStandard::Ntsc);
        t.show(&Scaler::default().scale((720, 243)), VideoStandard::Ntsc, &ram, &mut vgi1::Scratch::default(), &mut frame).unwrap();
        // The first field of 525-line video has the lower line of each pair.
        let at = |x: usize, y: usize| frame.pixels[y * 720 + x];
        assert!(near(at(0, 1), RED) && near(at(1, 1), RED), "{setup:#x}: {:#x}", at(0, 1));
        assert!(near(at(2, 1), 0xffff_ffff) && near(at(719, 485), 0xffff_ffff), "{setup:#x}");
        assert_eq!((at(0, 0), at(0, 2)), (0xff00_0000, 0xff00_0000), "the other field's lines are left alone");
    }
}

/// The list's second page is not the one after its first.
#[test]
fn a_transfer_follows_the_page_list_and_stops_at_its_end() {
    let ram = captured(0x9fff_0040_1080, 0, false, None, 0x5a0_0110, 20);
    assert_eq!(ram.at(0xc000 - 4, 8), [128, 235, 128, 235, 0xee, 0xee, 0xee, 0xee]);
    assert_eq!(ram.at(0x5 * 0x4000, 4), [128, 235, 128, 235]);
    let mut chip = Vgi1::new();
    for (off, v) in [(0x1010, 1), (0x1020, 0x5a0_0110), (0x1030, 0xf3_0011), (0x1220, 0x100), (0x1200, 1)] {
        chip.write(off, v, u64::MAX);
    }
    chip.begin(false, Duration::from_micros(64));
    let e = chip.transfers()[0].unwrap().run(&red_corner(), &Scaler::default().scale((720, 243)), &Ram::with_pages(2), &mut vgi1::Scratch::default()).unwrap_err();
    assert!(e.contains("ends after 2 pages"), "{e}");
}

#[test]
fn scaling_and_clipping_pick_the_right_pixels() {
    let ram = captured(0x9fff_0040_10a4, 0, false, Some((360, 122)), 0x2d0_0110, 121);
    assert_eq!(ram.at(0x8024, 4), [255, 255, 255, 255], "half size: one pixel for the pair");
    assert_eq!(ram.at(0x8020, 4)[3], 255);
    assert_ne!(ram.at(0x8020, 4)[1], 255, "the red is averaged with the line below");
    // Full size is every line once: the red is gone from the second.
    let ram = captured(0x9fff_0040_10a4, 0, false, Some((720, 244)), 0x5a0_0110, 243);
    assert_eq!((ram.at(0x8020, 4), ram.at(0x8020 + 2880, 4)), (vec![255, 0, 0, 255], vec![255; 4]));
    // Starting two pixels in, past the red.
    let ram = captured(0x9fff_0040_10a4, 0, false, None, 0x280_0114, 10);
    assert_eq!(ram.at(0x8020, 4), [255; 4]);
}

/// The driver's bookkeeping needs: a field's beginning and its page list
/// taken together, the end after, and a field missed while an interrupt
/// waits, so that first and second fields still take turns.
#[test]
fn a_channel_reports_fields_as_the_driver_counts_them() {
    let mut chip = Vgi1::new();
    let line = Duration::from_micros(64);
    for (off, v) in [(0x1010, 0x2f1b), (0x1220, 0x100), (0x1200, 1)] {
        chip.write(off, v, u64::MAX);
    }
    let low = |c: &Vgi1| (c.read(0x1300) & 0x3fff, c.read(0x1300) >> 32 & 1, c.read(0x1300) >> 33);
    chip.begin(false, line);
    assert_eq!(low(&chip), (0x23, 0, 1));
    assert!(chip.interrupting() && !chip.caught_up());
    chip.write(0x1300, 0x23, u64::MAX);
    assert_eq!(low(&chip), (0x20, 0, 1), "still moving");
    chip.finish();
    assert_eq!(low(&chip), (0x08, 0, 1));
    chip.write(0x1300, 0x8, u64::MAX);
    chip.begin(true, line);
    assert_eq!(low(&chip), (0x01, 1, 2), "no page list, nothing to move");
    chip.begin(false, line);
    assert_eq!(low(&chip), (0x01, 1, 2), "missed");
    chip.write(0x1300, 0x1, u64::MAX);
    chip.begin(true, line);
    assert_eq!(low(&chip), (0, 1, 2), "a second field does not follow a second");
    chip.begin(false, line);
    assert_eq!(low(&chip), (0x01, 0, 3));
    // An abort drops what was to come.
    chip.write(0x1300, 0x1, u64::MAX);
    chip.write(0x1220, 0x100, u64::MAX);
    chip.write(0x1200, 2, u64::MAX);
    chip.write(0x1200, 1, u64::MAX);
    chip.begin(true, line);
    assert_eq!(low(&chip).0, 1);
}

/// The whole path: a test pattern, the thread, the Bridge and an interrupt.
#[test]
fn a_running_board_captures_its_input_and_interrupts() {
    let memory = Arc::new(Memory::new(&[(0, 0x20_0000)]));
    let heart = Arc::new(Heart::default());
    let camera = CameraDevice { backend: "test_pattern".into(), ..Default::default() };
    let b = EvoBoard::new(11, Upstream::single(crate::ip30::HEART_HOST, memory.clone(), heart.clone()), Some(camera));
    let w = |off: u32, v: u32| assert_eq!(b.bridge().write32(off as u64 + 4, v), BUS_OK);
    for (off, v) in [(reg::DIRECT_MAP, 8 << 20), (reg::INT_DEST_UPPER, 8 << 16), (reg::INT_DEST_LOWER, 0x80), (reg::INT_ENABLE, 1 << 4), (reg::int_host(4), 10)] {
        w(off, v);
    }
    b.bridge().link_reset();
    // What the driver puts back.
    for (off, v) in [(reg::DIRECT_MAP, 8 << 20), (reg::INT_ENABLE, 1 << 4), (reg::int_host(4), 10)] {
        w(off, v);
    }
    for n in 0..24u64 {
        memory.poke(0x100 + n * 8, &((0x8_0000 >> 14) + n | 0x2_0000).to_be_bytes());
    }
    let vgi1 = |off: u64, v: u64| assert_eq!(b.bridge().write64(0x20_0000 + off, v), BUS_OK);
    for (off, v) in [(0x1000, 0x9fff_0040_1080), (0x1010, 0x2f1b), (0x1020, 0x5a0_0110), (0x1030, 0xf3_0011_00f3_0011), (0x1220, 0x8000_0100), (0x1200, 1)] {
        vgi1(off, v);
    }
    b.card().start();
    let status = || b.bridge().read64(0x20_1300).data;
    let deadline = Instant::now() + Duration::from_secs(10);
    let mut seen = 0;
    while seen & 8 == 0 && Instant::now() < deadline {
        let s = status() & 0xb;
        seen |= s;
        vgi1(0x1300, s);
        std::thread::sleep(Duration::from_millis(1));
    }
    b.card().stop();
    assert_eq!(seen, 0xb);
    assert!(heart.take().contains(&(10, true)));
    assert_eq!(memory.peek(0x8_0000, 4), [128, 235, 128, 235], "the first bar, white, in bus order");
    assert_eq!(b.card().decoder.get(SAA7111_STATUS), 0x20, "locked at 60 Hz");
}

/// The registers IRIX writes for each timing put the picture's own first
/// pixel first, or cut the same from both sides of it.
#[test]
fn every_timings_picture_starts_at_its_first_pixel() {
    let field = |w: u32, h: u32| {
        // U is the pair's number, Y the line's.
        let pixels: Vec<u8> = (0..h).flat_map(|y| (0..w / 2).flat_map(move |x| [(x / 2) as u8, y as u8, 128, y as u8])).collect();
        Field { parity: crate::video_source::FieldParity::Odd, width: w, height: h, pixels: pixels.into() }
    };
    for (name, field, sizes, horizontal, vertical, first) in [
        ("525 lines, 720 pixels", field(720, 243), [244u16, 720, 244, 720], 0x5a0_0110u64, 0xf3_0011_00f3_0011u64, 0),
        ("525 lines, 640 of the scaler's 654", field(720, 243), [244, 720, 244, 654], 0x500_0120, 0xf3_0011_00f3_0011, 2),
        ("525 lines, a camera's 640", field(720, 243), [244, 640, 244, 640], 0x500_0114, 0xf3_0011_00f3_0011, 0),
        ("625 lines, 720 pixels", field(720, 288), [288, 720, 288, 720], 0x5a0_011c, 0x120_0017_0120_0016, 0),
    ] {
        let mut s = Scaler::default();
        for (i, v) in sizes.into_iter().flat_map(u16::to_le_bytes).enumerate() {
            s.write(0, i as u8);
            s.write(0x10, v);
        }
        for second in [false, true] {
            let mut chip = Vgi1::new();
            for (off, v) in [(0x1000, 0x9fff_0040_1080), (0x1010, 1), (0x1020, horizontal), (0x1030, vertical), (0x1200, 1)] {
                chip.write(off, v, u64::MAX);
            }
            chip.begin(!second, Duration::from_micros(64));
            chip.write(0x1300, 1, u64::MAX);
            chip.write(0x1220, 0x100, u64::MAX);
            chip.begin(second, Duration::from_micros(64));
            let ram = Ram::new();
            chip.transfers()[0].unwrap().run(&field, &s.scale((field.width, field.height)), &ram, &mut vgi1::Scratch::default()).unwrap();
            assert_eq!(ram.at(0x8000, 2), [first, 0], "{name}, second field {second}");
        }
    }
}
