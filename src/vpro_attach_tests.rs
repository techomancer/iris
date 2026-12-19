//! The VPro (Odyssey) board in the Octane: the machine offers it, the
//! Crossbow carries its link, and its interrupts reach HEART. The board's
//! own checks are in `iris-odyssey`.

use crate::dev::heart::{Heart, HeartConfig, PIU_BASE};
use crate::dev::heart_mem::HeartRam;
use crate::dev::odyssey::Odyssey;
use crate::dev::xbow::Xbow;
use crate::ip30::widget_small_base;
use crate::traits::BusDevice;
use std::sync::Arc;

const WIDGET: u8 = 11;
const VECTOR: u32 = 18;

#[test]
fn the_crossbow_carries_the_graphics_link_only_when_attached() {
    let attached = Xbow::new(4, (1 << 8) | (1 << 15) | (1 << WIDGET));
    let empty = Xbow::new(4, (1 << 8) | (1 << 15));
    assert!(attached.carries(WIDGET));
    assert!(!empty.carries(WIDGET));
}

#[test]
fn a_routed_interrupt_sets_and_clears_its_heart_vector() {
    let heart = Arc::new(Heart::new(HeartConfig::octane([128 << 20, 0, 0, 0]), crate::clock::Clock::new()));
    let ram = Arc::new(HeartRam::try_new([128, 0, 0, 0]).expect("ram"));
    let v = Odyssey::new(WIDGET, "v12", heart.clone(), ram.dma_view(), crate::status::MachineStatus::detached(), (2, 32), (crate::config::RasterUnit::Cpu, "auto")).expect("board");
    let pending = || heart.read64(PIU_BASE + 0x10030).data;
    let b = widget_small_base(WIDGET);
    v.write32(b + 0x1044, 8 << 25);
    v.write32(b + 0x104c, 0x80);
    v.write32(b + 0x1054, VECTOR);
    assert_eq!(pending() & 1 << VECTOR, 0);
    // The FIFO is empty, so its low-water flag is already pending.
    v.write32(b + 0x1034, 0x200);
    assert_ne!(pending() & 1 << VECTOR, 0);
    v.write32(b + 0x101c, 0x200);
    assert_eq!(pending() & 1 << VECTOR, 0);
}

/// Each model name selects a board, VPro boards are
/// offered on the Octane only, and the PROM revision check the upgrade kit
/// calls for is a property of the board.
///
/// QEMU: octane-vpro-test absent/widget-identity (the machine offers the
/// board only where its Crossbow and supply allow it).
#[test]
fn vpro_boards_are_offered_on_the_octane_only() {
    use crate::config::{GraphicsBoard, MachineProfile};

    for (name, board) in [
        ("v6", GraphicsBoard::V6),
        ("v8", GraphicsBoard::V8),
        ("v10", GraphicsBoard::V10),
        ("V12", GraphicsBoard::V12),
    ] {
        assert_eq!(name.parse::<GraphicsBoard>().unwrap(), board, "{name}");
        assert!(board.is_vpro());
        assert!(MachineProfile::OctaneIp30.graphics_boards().contains(&board));
        assert!(!MachineProfile::Indigo2Ip22.graphics_boards().contains(&board));
    }
    assert!(!GraphicsBoard::SolidImpact.is_vpro());
    assert!("v14".parse::<GraphicsBoard>().is_err());
}
