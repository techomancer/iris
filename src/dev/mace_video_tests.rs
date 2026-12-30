//! The video block as IRIX's `mvp` driver uses it: the I2C probe, the
//! interrupts, and fields arriving where the page list says.

use super::*;
use crate::irq::InterruptController;
use crate::video_source::VideoStandard::{Ntsc, Pal};

const IN: u32 = CHANNELS[0];
const LIST: u32 = 0x1000;
const BUF: usize = 0x10_0000;

#[derive(Default)]
struct Lines(Mutex<u32>);

impl InterruptController for Lines {
    fn set_line(&self, line: u32, level: bool) {
        let mut l = self.0.lock();
        *l = if level { *l | 1 << line } else { *l & !(1 << line) };
    }
}

struct Rig {
    v: Arc<MaceVideo>,
    ram: Arc<O2Memory>,
    lines: Arc<Lines>,
}

fn camera(standard: crate::config::VinoStandard) -> CameraDevice {
    CameraDevice { backend: "test_pattern".into(), standard, ..Default::default() }
}

fn rig(board: Option<Option<CameraDevice>>) -> Rig {
    let ram = Arc::new(O2Memory::single(32 << 20));
    let v = MaceVideo::new(ram.clone(), Arc::new(MaceUst::new(crate::hptimer::TimerManager::new().clock().clone())));
    let lines = Arc::new(Lines::default());
    v.connect_irq([0, 1, 2].map(|n| IrqLine::new(lines.clone(), n)));
    if let Some(camera) = board {
        v.install_board(camera);
    }
    Rig { v, ram, lines }
}

fn ntsc() -> Rig {
    rig(Some(Some(camera(Default::default()))))
}

impl Rig {
    fn i2c_byte(&self, control: u64, data: u64) -> bool {
        self.v.write(I2C + 0x10, control);
        self.v.write(I2C + 0x18, data);
        self.v.read(I2C + 0x10) & 0x30 == 0
    }

    fn i2c_read(&self, chip: u64, sub: u64) -> Option<u8> {
        let ok = self.i2c_byte(5, chip) && self.i2c_byte(1, sub) && self.i2c_byte(5, chip | 1);
        self.v.write(I2C + 0x10, 3);
        let v = self.v.read(I2C + 0x18) as u8;
        self.v.write(I2C + 0x10, 0);
        ok.then_some(v)
    }

    /// Set channel 1 up for the whole field: `format` in CONFIG, `next` the low
    /// bits of the next-buffer register.
    fn arm(&self, standard: VideoStandard, config: u64, next: u64) {
        let (first, start, lines) = if standard == Ntsc { (136, 17, 243) } else { (142, 22, 288) };
        // IRIX's even fields start a line earlier in 525-line video, one later in 625.
        let start_of = |side| if side == 0 { start } else if standard == Ntsc { start - 1 } else { start + 1 };
        for (n, page) in (0..31u32).zip((BUF as u32 >> 16)..) {
            self.ram.write(LIST as usize + 2 * n as usize, &(page as u16).to_be_bytes());
        }
        self.v.write(CHANNELS[2] + reg::HARDWARE, 1);
        for side in [0, reg::EVEN] {
            self.v.write(IN + reg::HCLIP + side, first | (first + 719) << 10);
            self.v.write(IN + reg::VCLIP + side, start_of(side) | (start_of(side) + lines - 1) << 20);
            self.v.write(IN + reg::ALPHA + side, 0xff);
        }
        self.v.write(IN + reg::CONFIG, config | 1);
        self.v.write(IN + reg::NEXT_DESC, LIST as u64 | next);
        self.v.write(IN + reg::CONTROL, 3);
    }

    fn field(&self, standard: VideoStandard, f: &Field) {
        self.v.running.store(true, Ordering::Release);
        // A guest that takes the start of the field at once.
        std::thread::scope(|s| {
            s.spawn(|| self.v.field(standard, f, &mut self.ram.window(), &mut Scratch::default()));
            std::thread::sleep(Duration::from_millis(3));
            self.v.changed.notify_all();
        });
    }

    fn bytes(&self, at: usize, n: usize) -> Vec<u8> {
        self.ram.bytes(at, n).to_vec()
    }
}

/// A field whose every sample names where it is.
fn picture(standard: VideoStandard, parity: FieldParity) -> Field {
    let (width, height) = Input::field_size(standard);
    let pixels: Vec<u8> = (0..height).flat_map(|y| (0..width / 2).flat_map(move |x| [y as u8, x as u8, (y >> 1) as u8, !(x as u8)])).collect();
    Field { pixels: pixels.into(), width, height, parity }
}

fn plain(uyvy: [u8; 4]) -> Field {
    let f = picture(Ntsc, FieldParity::Odd);
    Field { pixels: uyvy.repeat(f.pixels.len() / 4).into(), ..f }
}

#[test]
fn the_probe_tells_the_analog_board_from_the_others_and_from_none() {
    let r = ntsc();
    assert_eq!(r.i2c_read(0x48, 0x1f), Some(0x20), "locked at 60 Hz");
    assert_eq!(r.i2c_read(0x88, 0), Some(0x80));
    for other in [0x56, 0x68, 0xb6, 0x70, 0x40] {
        assert_eq!(r.i2c_read(other, 0), None, "{other:#x}");
    }
    let pal = rig(Some(Some(camera(crate::config::VinoStandard::Pal))));
    assert_eq!(pal.i2c_read(0x48, 0x1f), Some(0));
    assert_eq!(rig(Some(None)).i2c_read(0x48, 0x1f), Some(0x40), "nothing plugged in");
    assert_eq!(rig(None).i2c_read(0x48, 0x1f), None);
}

#[test]
fn a_chip_register_reads_back_what_was_written() {
    let r = ntsc();
    assert!(r.i2c_byte(5, 0x48) && r.i2c_byte(5, 0x0a) && r.i2c_byte(1, 0x95));
    assert_eq!(r.i2c_read(0x48, 0x0a), Some(0x95));
    // As the driver sets the encoder up: the bus idled with only HOLD set.
    assert!(r.i2c_byte(4, 0x88));
    r.v.write(I2C + 0x18, 0x3a);
    assert!(r.i2c_byte(1, 0x1f));
    assert_eq!(r.v.board.get().unwrap().encoder.get(0x3a), 0x1f);
}

#[test]
fn the_revision_is_the_chips() {
    let r = rig(None);
    r.v.write(CHANNELS[2] + reg::HARDWARE, 1);
    assert_eq!(r.v.read(CHANNELS[2] + reg::HARDWARE), REVISION | 1);
    assert_eq!(r.v.read32(CHANNELS[2] + reg::HARDWARE), 1);
}

#[test]
fn a_field_raises_its_line_until_status_is_read_and_is_done_by_the_next() {
    let r = ntsc();
    r.arm(Ntsc, 2 << 10, 4);
    std::thread::scope(|s| {
        r.v.running.store(true, Ordering::Release);
        s.spawn(|| r.v.field(Ntsc, &picture(Ntsc, FieldParity::Odd), &mut r.ram.window(), &mut Scratch::default()));
        while *r.lines.0.lock() == 0 {
            std::thread::yield_now();
        }
        std::thread::sleep(Duration::from_millis(30));
        let taken = r.v.read(IN + reg::STATUS);
        assert_eq!(taken & (event::VSYNC | event::DMA_DONE | event::SYNC), event::VSYNC | event::SYNC, "not done before the guest looks");
        assert_eq!(*r.lines.0.lock(), 0);
    });
    assert_eq!(r.v.read(IN + reg::NEXT_DESC) & 4, 0, "the buffer was taken");
    assert_eq!(r.v.read(IN + reg::STATUS) & event::DMA_DONE, event::DMA_DONE);
    assert_eq!(*r.lines.0.lock(), 0, "that interrupt is not enabled");
    assert_eq!(r.v.read32(MSC_UST) & 1, 0, "an odd field");
}

#[test]
fn a_uyvy_field_lands_whole_across_its_pages() {
    let r = ntsc();
    r.arm(Ntsc, 2 << 10, 4);
    r.v.write(IN + reg::CONTROL, 1);
    let f = picture(Ntsc, FieldParity::Odd);
    r.field(Ntsc, &f);
    assert!(*r.bytes(BUF, f.pixels.len()) == *f.pixels);
    assert_eq!(r.bytes(BUF + f.pixels.len(), 8), [0; 8]);
}

#[test]
fn a_field_of_the_other_kind_waits() {
    let r = ntsc();
    r.arm(Ntsc, 2 << 10, 7);
    r.v.write(IN + reg::CONTROL, 1);
    r.field(Ntsc, &picture(Ntsc, FieldParity::Odd));
    assert_eq!(r.v.read(IN + reg::STATUS) & event::DMA_DONE, 0);
    r.field(Ntsc, &picture(Ntsc, FieldParity::Even));
    assert_ne!(r.v.read(IN + reg::STATUS) & event::DMA_DONE, 0);
    assert_eq!(r.v.read32(MSC_UST) & 1, 1, "an even field");
}

#[test]
fn interleaved_fields_make_a_frame() {
    let r = rig(Some(Some(camera(crate::config::VinoStandard::Pal))));
    let line = 1440;
    r.arm(Pal, 2 << 10 | 1 << 16, 4);
    r.v.write(IN + reg::CONTROL, 0);
    r.v.write(IN + reg::LINE_WIDTH, line as u64);
    r.v.write(IN + reg::NEXT_DESC, LIST as u64 | 6);
    r.v.write(IN + reg::CONTROL, 1);
    let (first, second) = (picture(Pal, FieldParity::Even), picture(Pal, FieldParity::Odd));
    // Both are queued before the first field, as IRIX does it.
    r.v.write(IN + reg::FIELD_OFFSET, line as u64);
    r.v.write(IN + reg::NEXT_DESC, LIST as u64 | 7);
    assert_eq!(r.v.read(IN + reg::NEXT_DESC) & 4, 4, "waiting for the first to go");
    r.field(Pal, &first);
    assert_eq!(r.v.read(IN + reg::NEXT_DESC) & 4, 0);
    r.field(Pal, &second);
    for y in [0, 1, 45, 287] {
        assert!(r.bytes(BUF + 2 * y * line, line) == first.pixels[y * line..][..line], "first field, line {y}");
        assert!(r.bytes(BUF + (2 * y + 1) * line, line) == second.pixels[y * line..][..line], "second field, line {y}");
    }
}

#[test]
fn tiles_hold_512_bytes_of_each_line() {
    let r = ntsc();
    r.arm(Ntsc, 1 << 14, 4);
    r.v.write(IN + reg::CONTROL, 1);
    let f = plain([128, 235, 128, 235]);
    r.field(Ntsc, &f);
    // 720 RGBA pixels are 5.6 tiles: line 128 starts the seventh.
    for at in [0, 5 << 16, (5 << 16) + 319, 6 << 16, (11 << 16) + 114 * 512] {
        assert_eq!(r.bytes(BUF + at, 1), [255], "{at:#x}");
    }
    assert_eq!(r.bytes(BUF + (5 << 16) + 320, 4), [0; 4], "past the line's end");
}

/// IRIX sets bit 15 of each entry for a buffer in the graphics layout.
#[test]
fn a_tile_entrys_valid_bit_is_not_part_of_its_page_number() {
    let r = ntsc();
    r.arm(Ntsc, 1 << 14, 4);
    for n in 0..12 {
        let at = LIST as usize + 2 * n;
        let entry = r.bytes(at, 2);
        r.ram.write(at, &[entry[0] | 0x80, entry[1]]);
    }
    r.v.write(IN + reg::CONTROL, 1);
    r.field(Ntsc, &plain([128, 235, 128, 235]));
    for at in [0, 5 << 16, (11 << 16) + 114 * 512] {
        assert_eq!(r.bytes(BUF + at, 1), [255], "{at:#x}");
    }
}

#[test]
fn a_list_too_short_overflows() {
    let r = ntsc();
    r.arm(Ntsc, 2 << 10, 4);
    r.v.write(IN + reg::CONTROL, 1);
    r.ram.write(LIST as usize + 4, &[0, 0]);
    r.field(Ntsc, &picture(Ntsc, FieldParity::Odd));
    assert_ne!(r.v.read(IN + reg::STATUS) & event::BUFFER_OVERFLOW, 0);
    assert_eq!(r.bytes(BUF + 0x2_0000, 8), [0; 8]);
}

#[test]
fn the_square_pixel_filter_and_the_scaler_give_the_sizes_the_registers_ask() {
    let r = ntsc();
    r.arm(Ntsc, 0, 4);
    let size = |h: u64, v: u64| {
        r.v.write(IN + reg::HCLIP, 136 | 855 << 10 | h);
        r.v.write(IN + reg::VCLIP, 17 | 256 << 20 | v);
        let mut st = r.v.st.lock();
        st.channels[0].write(reg::CONTROL, 0);
        st.channels[0].write(reg::CONTROL, 1);
        // The even field finds no buffer; the odd one does.
        st.channels[0].write(reg::NEXT_DESC, 0);
        st.channels[0].begin(true, 0, |_| [1; 32]);
        st.channels[0].write(reg::NEXT_DESC, LIST as u64 | 4);
        st.channels[0].begin(false, 0, |_| [1; 32]);
        let t = st.channels[0].moving();
        st.channels[0].finish(false);
        t.map(|t| t.size())
    };
    assert_eq!(size(0, 0), Some((720, 240)));
    assert_eq!(size(653 << 20 | 2 << 39, 0), Some((654, 240)));
    assert_eq!(size(3 << 39, 0), Some((360, 240)));
    assert_eq!(size(1 << 38 | 128 << 30, 1 << 38 | 128 << 30), Some((360, 120)));
}

/// The square-pixel filter's width is a register, so clipping can leave it
/// nothing to work from.
#[test]
fn clipping_everything_away_writes_nothing() {
    for end in [100, 135, 136] {
        let r = ntsc();
        r.arm(Ntsc, 2 << 10, 4);
        r.v.write(IN + reg::CONTROL, 1);
        r.v.write(IN + reg::HCLIP, 136 | end << 10 | 653 << 20 | 2 << 39);
        r.field(Ntsc, &picture(Ntsc, FieldParity::Odd));
        assert_eq!(r.v.read(IN + reg::STATUS) & (event::DMA_DONE | event::BUFFER_OVERFLOW), event::DMA_DONE, "end {end}");
        assert_eq!(r.bytes(BUF, 8), [0; 8], "end {end}");
    }
}

#[test]
fn colours_are_the_specifications() {
    let r = ntsc();
    r.arm(Ntsc, 0, 4);
    r.v.write(IN + reg::CONTROL, 1);
    // Red at 75%, as colour bars have it.
    let f = plain([100, 65, 212, 65]);
    r.field(Ntsc, &f);
    let rgba = r.bytes(BUF, 4);
    assert!(rgba[0].abs_diff(191) < 2 && rgba[1] < 2 && rgba[2] < 2 && rgba[3] == 0xff, "{rgba:?}");
}

#[test]
fn a_saved_block_goes_on_as_it_was() {
    let r = ntsc();
    r.arm(Ntsc, 2 << 10, 4);
    r.i2c_byte(5, 0x48);
    let saved = r.v.save_state();
    let other = ntsc();
    other.v.load_state(&saved).unwrap();
    assert!(other.i2c_byte(5, 0x0a) && other.i2c_byte(1, 7), "the transfer goes on");
    assert_eq!(other.i2c_read(0x48, 0x0a), Some(7));
    assert_eq!(other.v.read(IN + reg::NEXT_DESC), LIST as u64, "queued");
    other.v.write(IN + reg::CONTROL, 1);
    let f = picture(Ntsc, FieldParity::Odd);
    other.ram.write(LIST as usize, &r.bytes(LIST as usize, 64));
    other.field(Ntsc, &f);
    assert!(other.bytes(BUF, 1440) == f.pixels[..1440]);
    assert!(rig(None).v.load_state(&saved).is_err());
}

#[test]
fn the_thread_captures_the_source() {
    let r = ntsc();
    r.v.start();
    r.arm(Ntsc, 2 << 10, 4);
    let until = Instant::now() + Duration::from_secs(5);
    let mut seen = 0;
    while seen & event::DMA_DONE == 0 && Instant::now() < until {
        seen |= r.v.read(IN + reg::STATUS);
        std::thread::sleep(Duration::from_millis(1));
    }
    r.v.stop();
    assert_ne!(seen & event::DMA_DONE, 0);
    assert!(r.bytes(BUF, 1440).iter().any(|&b| b != 0 && b != 16 && b != 128));
}

#[test]
fn a_config_puts_the_board_and_a_camera_in_the_slot() {
    let cfg: crate::config::MachineConfig = toml::from_str(r#"
        machine = { profile = "o2_ip32" }
        devices = [ { type = "av1", at = "av" }, { type = "camera", at = "av/video", backend = "test_pattern" } ]
    "#).unwrap();
    let placed = crate::topology::DevicePlacement::new(&cfg).unwrap();
    let (_, at) = placed.placed().find(|(d, _)| matches!(d.device, crate::devices::DeviceModel::AnalogAv)).unwrap();
    assert!(placed.port(&format!("{at}/video")).is_some());
}
