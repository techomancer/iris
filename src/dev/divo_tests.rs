//! The DIVO board as IRIX's driver uses it: the driver's own sequences, in
//! memory it could have.

use super::*;
use crate::dev::xtalk_test_doubles::{Heart, Memory};
use crate::traits::BusDevice;

const PAGE: u64 = 0x4000;
const KERNEL: u64 = 0x1_0000;
const RING: u64 = KERNEL + 0x2000;
const LIST: u64 = 0x2_0000;
const IMAGE: u64 = 0x4_0000;

/// The board, and the host's side of pipe `n`.
struct Driver {
    board: DivoBoard,
    memory: Arc<Memory>,
    n: usize,
    slot: u32,
    ring: u64,
}

impl Driver {
    fn new(n: usize) -> Self {
        let memory = Arc::new(Memory::new(&[(0, 0x40_0000)]));
        let board = DivoBoard::new(11, Upstream::single(crate::ip30::HEART_HOST, memory.clone(), Arc::new(Heart::default())), None, None).unwrap();
        Self { board, memory, n, slot: 0, ring: 0 }
    }

    fn pipe(&self) -> &Pipe {
        &self.board.pipes()[self.n]
    }

    fn write(&self, at: u32, v: u32) {
        self.pipe().bar_write(0, at, v, 4);
    }

    fn command(&mut self, what: u32, rest: u64) {
        let c = (what as u64) << 58 | rest;
        let at = MAILBOX + (self.slot << 16);
        self.write(at, (c >> 32) as u32);
        self.write(at + 4, c as u32);
        assert_eq!(self.word(KERNEL + 0x14), self.slot, "the slot is read");
        self.slot = (self.slot + 1) % MAILBOX_SLOTS;
    }

    fn control(&mut self, n: usize, v: u64) {
        self.command(cmd::CONTROL, (n as u64) << 52 | v);
    }

    fn word(&self, at: u64) -> u32 {
        self.memory.read32(at).data
    }

    fn set_word(&self, at: u64, v: u32) {
        self.memory.write32(at, v);
    }

    /// `at` as the driver hands it to a 64-bit bus master, in a command.
    fn addressed(at: u64) -> u64 {
        let bus = (crate::ip30::HEART_HOST.widget as u64) << 60 | at;
        (bus >> 56) << 41 | (bus & 0xffff_ffff_ffff) >> 7
    }

    fn start(&mut self) {
        self.write(CONTROL, 0x0080_0018);
        self.write(INT_MASK, 0x30_0000);
        self.write(CONTROL, 0x0080_0010);
        self.write(INT_STATUS, 0x30_0000);
        self.write(INT_MASK, 0);
        self.command(cmd::STATUS_ADDR, Self::addressed(KERNEL));
        self.command(cmd::RING_ENTRIES, 64);
        self.command(cmd::RING_ADDR, Self::addressed(RING));
        self.control(ctrl::MASK, msg::DESCRIPTOR_DONE as u64);
        self.command(cmd::UST_PARAMS, 1 << 26);
    }

    /// The next message, taken from the ring.
    fn message(&mut self) -> Option<Vec<u32>> {
        let at = RING + (self.ring % 64) * 128;
        if self.word(at + 0x7c) == 0 {
            return None;
        }
        assert_eq!(self.word(at + 0x78), self.ring as u32, "in turn");
        self.set_word(at + 0x7c, 0);
        self.ring += 1;
        Some((0..8).map(|n| self.word(at + 4 * n)).collect())
    }

    fn describe(&mut self, words: u32, bytes: u64) {
        self.set_word(LIST, words);
        let pages = bytes.div_ceil(PAGE);
        for n in 0..pages {
            // The pages are not in order.
            let page = (crate::ip30::HEART_HOST.widget as u64) << 60 | (IMAGE + (pages - 1 - n) * PAGE);
            self.set_word(LIST + 80 + 8 * n, (page >> 32) as u32);
            self.set_word(LIST + 84 + 8 * n, page as u32);
        }
        self.command(cmd::DESCRIPTOR, pages << 49 | Self::addressed(LIST));
    }

    fn format(&mut self, width: u64, height: u64, bytes: u64, space: u64, frames: bool) {
        for (n, v) in [(ctrl::WIDTH, width), (ctrl::HEIGHT, height), (ctrl::WORDS_PER_LINE, width * bytes / 4), (ctrl::COLOR_SPACE, space), (ctrl::CAPTURE_TYPE, frames as u64)] {
            self.control(n, v);
        }
    }

    /// Byte `n` of the image.
    fn image(&self, n: u64, bytes: u64) -> u8 {
        let pages = bytes.div_ceil(PAGE);
        self.memory.read8(IMAGE + (pages - 1 - n / PAGE) * PAGE + n % PAGE).data
    }
}

/// Red on the left half, blue on the right.
fn halves() -> Field {
    let line: Vec<u8> = (0..360).flat_map(|n| if n < 180 { [90, 81, 240, 81] } else { [240, 41, 110, 41] }).collect();
    Field { parity: FieldParity::Even, width: 720, height: 243, pixels: line.repeat(243).into() }
}

#[test]
fn the_driver_finds_two_lincs_and_the_part_it_knows() {
    let d = Driver::new(0);
    for device in PIPE_SLOTS {
        assert_eq!(d.board.bridge().bus().config_read(DevFn { device, function: 0 }, 0, 4), Some(0x0002_10a9));
    }
    assert_eq!(d.pipe().bar_read(0, VIDEO_CHIP_ID.0, 4), 0x0008_10a9);
}

#[test]
fn a_narrow_store_lands_where_the_processor_aimed_it() {
    let d = Driver::new(0);
    // With nothing swapped the Bridge moves a byte to the lane its address has.
    d.pipe().bar_write(0, 0x0500_0011 ^ 3, 0xab, 1);
    assert_eq!(d.pipe().bar_read(0, 0x0500_0010, 4), 0x00ab_0000);
    assert_eq!(d.pipe().bar_read(0, 0x0500_0010 ^ 2, 2), 0x00ab);
}

#[test]
fn commands_are_answered_in_the_ring_with_an_interrupt() {
    let mut d = Driver::new(0);
    d.start();
    assert_eq!(d.message(), None);
    d.command(cmd::ECHO, 0x1234_5678);
    assert!(d.pipe().st.lock().interrupting());
    assert_eq!(d.message().unwrap()[..2], [msg::ECHO, 0x1234_5678]);
    d.write(INT_STATUS, INT_HOST);
    assert!(!d.pipe().st.lock().interrupting());
    // Round the mailbox and the ring.
    for n in 0..100 {
        d.command(cmd::ECHO, n);
        assert_eq!(d.message().unwrap()[1], n as u32);
    }
    d.command(cmd::READ_WORD, 0x00c0_0800);
    assert_eq!(d.message().unwrap()[0], msg::VALUE);
}

#[test]
fn a_list_of_commands_is_carried_out() {
    let mut d = Driver::new(0);
    d.start();
    for (n, v) in [(ctrl::WIDTH, 720u64), (ctrl::HEIGHT, 486)].into_iter().enumerate() {
        let c = (cmd::CONTROL as u64) << 58 | (v.0 as u64) << 52 | v.1;
        d.set_word(LIST + 8 * n as u64, (c >> 32) as u32);
        d.set_word(LIST + 8 * n as u64 + 4, c as u32);
    }
    d.command(cmd::BLOCK, 2 << 51 | Driver::addressed(LIST));
    assert_eq!(d.message().unwrap()[0], msg::BLOCK_DONE);
    let st = d.pipe().st.lock();
    assert_eq!((st.ctrl[ctrl::WIDTH], st.ctrl[ctrl::HEIGHT]), (720, 486));
}

#[test]
fn a_captured_frame_has_both_fields_and_says_so() {
    let mut d = Driver::new(0);
    d.start();
    d.format(720, 243, 2, 2, true);
    let bytes = 720 * 486 * 2;
    d.describe(0, bytes);
    assert_eq!(d.message().unwrap()[..2], [msg::DESCRIPTOR_DONE, 0]);
    d.control(ctrl::VIDEO_TOGGLE, 1);
    let mut frame = Frame::default();
    // A frame begins with its first field: the second alone moves nothing.
    d.pipe().take_in(&halves(), true, &mut frame);
    assert_eq!(d.message(), None);
    for second in [false, true] {
        d.pipe().begin(second);
        d.pipe().take_in(&halves(), second, &mut frame);
    }
    let m = d.message().unwrap();
    assert_eq!((m[0], m[1], m[5], m[6]), (msg::TRANSFERRED, 0, 1, bytes as u32 / 4));
    for line in [0, 1, 484, 485] {
        let at = |x: u64| (0..4).map(|n| d.image(line * 1440 + x * 2 + n, bytes)).collect::<Vec<_>>();
        assert_eq!((at(0), at(718)), (vec![90, 81, 240, 81], vec![240, 41, 110, 41]), "line {line}");
    }
    // Nothing to put the next field in.
    d.pipe().take_in(&halves(), false, &mut frame);
    assert_eq!(d.message().unwrap()[0], msg::SKIP);
}

#[test]
fn what_is_captured_is_what_is_sent_out() {
    for (bytes, space) in [(2, 2), (2, 4), (3, 1), (4, 1), (4, 3)] {
        let f = Format::of(&{
            let mut c = [0; ctrl::COUNT];
            (c[ctrl::WIDTH], c[ctrl::HEIGHT], c[ctrl::WORDS_PER_LINE]) = (720, 243, 720 * bytes / 4);
            c[ctrl::COLOR_SPACE] = space;
            c
        }, &[]);
        let mut frame = Frame::default();
        frame.begin(&f);
        frame.pack(&halves(), false, &f);
        frame.show(false, &f, VideoStandard::Ntsc);
        let near = |p: u32, rgb: [u8; 3]| p.to_le_bytes().iter().zip(rgb).all(|(&a, b)| a.abs_diff(b) < 8);
        assert!(near(frame.pixels[0], [255, 0, 0]), "{f:?}: {:#x}", frame.pixels[0]);
        assert!(near(frame.pixels[719], [0, 0, 255]), "{f:?}: {:#x}", frame.pixels[719]);
        assert_eq!(frame.pixels[720], 0xff00_0000, "the other field's line");
    }
}

#[test]
fn an_image_out_is_taken_from_its_pages() {
    let mut d = Driver::new(1);
    d.start();
    d.format(720, 243, 4, 1, false);
    let bytes = 720 * 243 * 4;
    for at in (0..bytes + PAGE).step_by(4) {
        d.set_word(IMAGE + at, 0x1020_30ff);
    }
    d.describe(bytes as u32 / 4, bytes);
    d.message();
    d.pipe().begin(true);
    let mut frame = Frame::default();
    d.pipe().put_out(true, &mut frame, &mut None);
    let m = d.message().unwrap();
    assert_eq!((m[0], m[6]), (msg::TRANSFERRED, bytes as u32 / 4));
    assert_eq!((frame.width, frame.height), (720, 486));
    assert_eq!((frame.pixels[0], frame.pixels[720], frame.pixels[1439]), (0xff00_0000, 0xff30_2010, 0xff30_2010));
    d.pipe().put_out(false, &mut frame, &mut None);
    assert_eq!(d.message().unwrap()[0], msg::REPEAT);
}

#[test]
fn a_snapshot_round_trips() {
    let mut d = Driver::new(1);
    d.start();
    d.format(720, 243, 4, 1, false);
    d.describe(9, 3 * PAGE);
    let saved = d.board.save_state();
    let other = Driver::new(1);
    other.board.load_state(&saved).unwrap();
    let (a, b) = (d.pipe().st.lock(), other.pipe().st.lock());
    assert_eq!((a.ctrl, &a.descriptors, a.ring_addr, a.ring_at, a.running), (b.ctrl, &b.descriptors, b.ring_addr, b.ring_at, b.running));
    assert_eq!(a.regs, b.regs);
}

#[test]
fn a_running_board_moves_images_by_itself() {
    let mut d = Driver::new(0);
    d.start();
    d.format(720, 243, 2, 2, false);
    d.describe(0, 720 * 243 * 2);
    // The driver turns video off once it has handed over the last image, and waits for it.
    d.control(ctrl::VIDEO_TOGGLE, 1);
    d.control(ctrl::VIDEO_TOGGLE, 0);
    d.message();
    d.pipe().start();
    let began = Instant::now();
    let moved = loop {
        match d.message() {
            Some(m) if m[0] == msg::TRANSFERRED => break true,
            _ if began.elapsed() > Duration::from_secs(10) => break false,
            _ => std::thread::sleep(Duration::from_millis(2)),
        }
    };
    d.pipe().stop();
    assert!(moved);
    assert_eq!(d.image(1, 720 * 243 * 2), 16, "black");
}

#[test]
fn the_flash_file_keeps_what_the_driver_writes() {
    let path = std::env::temp_dir().join(format!("iris-divo-flash-{}", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let board = || {
        let memory = Arc::new(Memory::new(&[(0, 0x40_0000)]));
        let up = Upstream::single(crate::ip30::HEART_HOST, memory, Arc::new(Heart::default()));
        DivoBoard::new(11, up, None, path.to_str()).unwrap()
    };
    {
        let b = board();
        let mut st = b.pipes()[1].st.lock();
        for (at, v) in [(0x5555, 0xaa), (0x2aaa, 0x55), (0x5555, 0xa0)] {
            st.flash.write(at, v);
        }
        for n in 0..256 {
            if let Some(new) = st.flash.write(0x4_0000 + n, n as u8) {
                b.pipes()[1].keep_flash(&st.flash, new);
            }
        }
    }
    let b = board();
    let read = |n: usize, at| b.pipes()[n].st.lock().flash.read(at);
    assert_eq!((read(1, 0x4_0012), read(0, 0x4_0012), read(0, 0x7fe0)), (0x12, 0xff, b'L'));
    std::fs::remove_file(&path).unwrap();
}

/// A board the last system left running writes its time and its answers into
/// memory that is the PROM's by the next start. The warm reset ends that, until
/// a driver sets the board up again.
#[test]
fn a_warm_reset_ends_what_the_last_system_started() {
    let mut d = Driver::new(0);
    d.start();
    let status = |d: &Driver| (0..6).map(|n| d.word(KERNEL + 4 * n)).collect::<Vec<_>>();
    // What a command and a field each end with, over memory that is another's.
    let at_work = |d: &Driver| {
        (0..6).for_each(|n| d.set_word(KERNEL + 4 * n, 0xbeef));
        (0..4).for_each(|n| d.set_word(RING + 128 * n + 0x7c, 0));
        let mut st = d.pipe().st.lock();
        d.pipe().command(&mut st, (cmd::ECHO as u64) << 58 | 1);
        d.pipe().post_status(&st, 0);
    };
    at_work(&d);
    assert_ne!(status(&d), [0xbeef; 6], "nothing has stopped it");
    d.board.bridge().warm_reset();
    at_work(&d);
    assert_eq!(status(&d), [0xbeef; 6]);
    assert_eq!(d.message(), None);
    d.board.bridge().bus().config_write(DevFn { device: PIPE_SLOTS[0], function: 0 }, 4, 4, 0x7);
    d.start();
    d.command(cmd::ECHO, 2);
    assert_ne!(status(&d), [0xbeef; 6]);
    assert_eq!(d.message().unwrap()[1], 2);
}
