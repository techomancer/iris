//! The board catalogue and the Octane attach: what each marketed VPro
//! answers as, and how the widget windows reach it.

use crate::Odyssey;
use crate::consts::{backend, reg, ODSY_CONTROL_WIDGET_MASK};
use crate::tests::{board, cmd, reg_read, select, VPRO_WIDGET};
use crate::widget::{widget_large_base, widget_small_base};
use std::sync::Arc;
use super::*;

#[test]
fn the_board_answers_with_its_identity_and_widget_number() {
    let (mut s, _) = board("v12");
    assert_eq!(s.mmio_read(IDENTITY, 4) as u32, IDENTITY_DEFAULT);
    assert_eq!(s.mmio_read(CONTROL, 4) as u32 & ODSY_CONTROL_WIDGET_MASK, VPRO_WIDGET);
}

#[test]
fn each_marketed_profile_keeps_its_generation_and_capacity_class() {
    // (product, revision, memory size code)
    let cases = [("v6", 2u32, 0u32), ("v8", 2, 2), ("v10", 0xa, 0), ("v12", 0xa, 2)];

    for (name, revision, size_code) in cases {
        let (mut s, rec) = board(name);
        let identity = s.mmio_read(IDENTITY, 4) as u32;
        let memory = s.mmio_read(MEMORY_CONFIG, 4) as u32;

        assert_eq!(identity >> 28, revision, "{name}");
        assert_eq!(identity & 0x0fff_ffff, IDENTITY_DEFAULT & 0x0fff_ffff, "{name}");
        assert_eq!((memory >> 30) & 3, size_code, "{name}");
        assert_eq!(s.mmio_read(CONTROL, 4) as u32 & ODSY_CONTROL_WIDGET_MASK, VPRO_WIDGET);

        s.mmio_write(ROUTE_DEST_UPPER, HEART_WIDGET << 25, 4);
        s.mmio_write(ROUTE_DEST_LOWER, HEART_PACKET, 4);
        s.mmio_write(ROUTE_VECTORS, TEST_VECTOR as u64, 4);
        s.mmio_write(INTR_ENABLE_SET, INTR_FIFO_LOW_WATER, 4);
        assert!(rec.level(TEST_VECTOR), "{name}: vector raised");
        s.mmio_write(INTR_CLEAR, INTR_FIFO_LOW_WATER, 4);
        assert!(!rec.level(TEST_VECTOR), "{name}: vector lowered");
    }
}


mod widget {
    //! The Octane VPro integration checks:
    //! the board answers through both widget-11 windows, and a routed
    //! interrupt raises and lowers its vector. That the Crossbow carries the
    //! link and HEART latches the vector is checked in `iris`
    //! (`vpro_attach_tests`).
    use super::*;
    use crate::tests::Recorder;

    const WIDGET: u8 = 11;
    const VECTOR: u32 = 18;

    fn board() -> (Arc<Recorder>, Arc<Odyssey>) {
        let rec = Arc::new(Recorder::default());
        let v = crate::tests::octane_board_with(WIDGET, "v12", crate::gfx_display::RasterUnit::Cpu, rec.clone()).expect("board");
        (rec, v)
    }

    #[test]
    fn the_board_answers_through_both_widget_windows() {
        let (_rec, v) = board();
        for base in [widget_small_base(WIDGET), widget_large_base(WIDGET)] {
            assert_eq!(v.read32(base + 0x4).data, 0xac01_3047);
            assert_eq!(v.read32(base + 0x24).data & 0xf, WIDGET as u32);
        }
    }

    /// Starting the device starts the board's thread and the display
    /// thread; stopping it joins both and finishes the work still
    /// queued, so nothing is left behind a stopped machine.
    ///
    /// QEMU: command-work-stop-and-reset.
    #[test]
    fn stopping_the_device_finishes_the_work_the_board_thread_had_queued() {
        use crate::traits::Device;
        let (_rec, v) = board();
        assert!(!v.is_running());

        v.start();
        v.start();
        assert!(v.is_running(), "a second start changes nothing");
        v.stop();

        assert!(!v.is_running());
        assert!(v.state.fifo.thread.lock().is_none());
        assert!(!v.state.fifo.pending());
    }

    #[test]
    fn a_routed_interrupt_raises_and_lowers_its_vector() {
        let (rec, v) = board();
        let b = widget_small_base(WIDGET);
        v.write32(b + 0x1044, 8 << 25);
        v.write32(b + 0x104c, 0x80);
        v.write32(b + 0x1054, VECTOR);
        assert!(!rec.level(VECTOR));
        // The FIFO is empty, so its low-water flag is already pending.
        v.write32(b + 0x1034, 0x200);
        assert!(rec.level(VECTOR));
        v.write32(b + 0x101c, 0x200);
        assert!(!rec.level(VECTOR));
    }
}


/// Each marketed board presents its own identity and memory word. The
/// kernel turns widget revision 1-3 into the first part generation and
/// 9-15 into the next; the 128 MB boards report four banks and the 32 MB
/// boards two.
///
/// QEMU: profile-selects-identity-and-memory.
#[test]
fn each_profile_presents_its_own_identity_and_memory_word() {
    for (product, identity, memory) in [
        ("v12", IDENTITY_DEFAULT, 0xa100_0000),
        ("v10", IDENTITY_DEFAULT, 0x0100_0000),
        ("v8", 0x2c01_3047, 0xa000_0000),
        ("v6", 0x2c01_3047, 0x0000_0000),
    ] {
        let (mut s, _) = board(product);
        assert_eq!(reg_read(&mut s, IDENTITY), identity, "{product}");
        assert_eq!(reg_read(&mut s, MEMORY_CONFIG), memory, "{product}");
    }
}

/// Bits 29 (four banks) and 28 (CAS latency 2) of the memory word,
/// decomposed from the V12's measured 0xa1000000: four banks, latency 3,
/// and the constant copy field 1 in bits 27:24.
///
/// QEMU: v12-profile-memory-word-bits.
#[test]
fn the_v12_memory_word_decodes_to_four_banks_and_latency_three() {
    let (mut s, _) = board("v12");
    let word = reg_read(&mut s, MEMORY_CONFIG);

    assert_eq!(word, 0xa100_0000);
    assert_eq!(word & 1 << 29, 1 << 29);
    assert_eq!(word & 1 << 28, 0);
    assert_eq!((word >> 24) & 0xf, 1);
}

/// gfxinfo's "PB&J version" is bits 2:0 of 0x23380c. Captured V6, V10 and
/// V12 boards all print 1, so every profile answers 1, and a write changes
/// nothing.
///
/// QEMU: backend-version-is-pinned.
#[test]
fn every_profile_answers_back_end_version_one_and_ignores_a_write() {
    for product in ["v12", "v10", "v8", "v6"] {
        let (mut s, _) = board(product);
        assert_eq!(s.mmio_read(backend::VERSION, 4), (1 | backend::VERSION_NO_OPTION) as u64, "{product}");
        s.mmio_write(backend::VERSION, 0, 4);
        assert_eq!(s.mmio_read(backend::VERSION, 4), (1 | backend::VERSION_NO_OPTION) as u64, "{product}");
    }
}

/// A profile's board memory is the size it reports. A pixel mode origin at
/// or beyond what a 32 MiB profile has is a guest bug against the board it
/// was told it has: the drawing lands nowhere, the select is noted, and the
/// board keeps answering. The first value out of range is 0x200000 in
/// 16-byte units.
///
/// QEMU: board-memory-bound-is-a-guest-error.
#[test]
fn a_destination_beyond_the_reported_memory_is_dropped() {
    let (mut s, _) = board("v10");
    cmd(&mut s, select(reg::DEST_SELECT));
    for operand in [0x20_0000, 16, 0, 0] {
        cmd(&mut s, operand);
    }
    assert!(s.diag.board_oob_reported);
    assert_eq!(reg_read(&mut s, IDENTITY), IDENTITY_DEFAULT);

    // The same base is in range on a 128 MiB board.
    let (mut s, _) = board("v12");
    cmd(&mut s, select(reg::DEST_SELECT));
    for operand in [0x20_0000, 16, 0, 0] {
        cmd(&mut s, operand);
    }
    assert!(!s.diag.board_oob_reported);
}
