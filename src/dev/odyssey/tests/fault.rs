//! GPU residency failures stop processor and display access, and the
//! machine (`crate::gpu_fault`): a rejection clears at a board power-on, a
//! device failure never does.

use super::VPRO_WIDGET;
use crate::dev::heart::{Heart, HeartConfig};
use crate::dev::heart_mem::HeartRam;
use crate::dev::odyssey::Odyssey;
use crate::display::{Composed, Want};
use crate::gpu_fault::GpuFaultKind;
use crate::traits::{BusDevice, Resettable, BUS_ERR, BUS_OK};
use std::sync::Arc;

pub(super) fn board_on(raster: crate::config::RasterUnit) -> Result<Arc<Odyssey>, String> {
    let heart = Arc::new(Heart::new(
        HeartConfig::octane([128 << 20, 0, 0, 0]),
        crate::clock::Clock::new(),
    ));
    let ram = Arc::new(HeartRam::try_new([128, 0, 0, 0]).expect("ram"));
    Odyssey::new(
        VPRO_WIDGET as u8,
        "v12",
        heart,
        ram.dma_view(),
        crate::status::MachineStatus::detached(),
        (2, 32),
        (raster, "auto"),
    )
}

fn board() -> Arc<Odyssey> {
    board_on(crate::config::RasterUnit::Cpu).expect("board")
}

fn identity() -> u64 {
    crate::ip30::widget_large_base(VPRO_WIDGET as u8) + 0x4
}

fn display_not_ready(v: &Odyssey) -> bool {
    let mut screen = v.display.screen().lock();
    matches!(
        v.display.compose(&v.state.shared, &mut screen, Want { readback: true, gpu: false }),
        Composed::NotReady
    )
}

fn closed(v: &Odyssey) -> bool {
    v.read32(identity()).status == BUS_ERR && v.write32(identity(), 0) == BUS_ERR && display_not_ready(v)
}

#[test]
fn a_rejection_closes_the_board_until_power_on() {
    let v = board();
    let (tx, rx) = std::sync::mpsc::channel();
    v.set_fatal_sender(tx);
    assert_eq!(v.read32(identity()).status, BUS_OK);

    v.state.shared.gpu_fault.fail(GpuFaultKind::Rejected, "GPU draw slot", "unsupported");
    assert!(closed(&v));
    assert_eq!(rx.try_recv().unwrap().source, "VPro GPU raster", "the machine hears of it");

    v.power_on();
    assert!(v.state.gpu_fault().is_none());
    assert_eq!(v.read32(identity()).status, BUS_OK);
}

#[test]
fn a_device_failure_survives_power_on() {
    let v = board();
    v.state.shared.gpu_fault.fail(GpuFaultKind::Device, "GPU wait", "device lost");
    v.power_on();
    assert_eq!(v.state.gpu_fault().as_deref(), Some("GPU wait: device lost"));
    assert!(closed(&v));
}

/// A device lost under the GPU unit: the next operation that checks the
/// device latches it, the board closes, the machine is told once, and a
/// power-on does not reopen it.
#[cfg(feature = "wgpu")]
#[test]
fn injected_device_loss_closes_the_gpu_board_for_good() {
    let Some(v) = crate::wgpu::test_gpu::or_skip(board_on(crate::config::RasterUnit::Wgpu)) else { return };
    let (tx, rx) = std::sync::mpsc::channel();
    v.set_fatal_sender(tx);
    assert_eq!(v.read32(identity()).status, BUS_OK);

    let result = v.state.with_stopped_board(|board| {
        board.raster.run_now(|ctx| ctx.gpu.as_ref().expect("GPU unit").gpu().inject_device_loss("board test"));
        board.gpu_sync_result(crate::dev::odyssey::gpu_unit::Observation::Validation)
    });
    let error = result.expect_err("a lost device fails the sync");
    assert!(error.contains("device lost"), "{error}");
    assert_eq!(v.state.shared.gpu_fault.kind(), Some(GpuFaultKind::Device));
    assert!(closed(&v));
    let fatal = rx.try_recv().expect("the machine hears of the loss");
    assert!(fatal.message.contains("device lost"), "{fatal}");
    assert!(rx.try_recv().is_err(), "once");

    v.power_on();
    assert!(closed(&v), "a power-on does not clear a lost device");
}
