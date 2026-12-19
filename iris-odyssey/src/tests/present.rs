//! Direct presentation (`gpu_present = "direct"`): ordinary drawing, and
//! frames composed for a window presenting on the board's device, move no
//! pixels back to the CPU. Only an explicit observation afterwards does
//! (`clanker/plans/gpu-hardening.md`, phase 1). Newport's counterpart is
//! `ng1/wgpu/direct_tests.rs` `assert_no_plane_traffic`, IMPACT's
//! `mgras_tests.rs` `wgpu_direct_frames_read_nothing_back`.

#![cfg(feature = "wgpu")]

use super::display::rgb_fill;
use super::fault::board_on;
use super::pixel;
use crate::Odyssey;
use iris_display::display::{Composed, Want};

/// The GPU unit's observations that moved bytes: (reason, calls, bytes).
fn observed(v: &Odyssey) -> Vec<(&'static str, u64, u64)> {
    v.state.with_stopped_board(|board| {
        board.raster.run_now(|ctx| {
            ctx.gpu.as_ref().expect("the GPU unit").observation_counts().filter(|(_, calls, _)| *calls != 0).collect()
        })
    })
}

#[test]
fn direct_frames_read_nothing_back() {
    let Some(v) = iris_display::wgpu::test_gpu::or_skip(board_on(crate::gfx_display::RasterUnit::Wgpu)) else { return };
    v.state.with_stopped_board(|board| board.test_screen());
    let want = Want { readback: false, gpu: v.state.shared.gpu_scanout.get().map(|s| s.lock().gpu()) };
    for (k, colour) in [(1, 2, 3), (4, 5, 6), (7, 8, 9)].into_iter().enumerate() {
        let x = 40 + 20 * k as u32;
        v.state.with_stopped_board(|board| rgb_fill(board, colour.0, colour.1, colour.2, x, 50, x + 10, 60));
        let mut screen = v.display.screen().lock();
        let composed = v.display.compose(&v.state.shared, &mut screen, want.clone());
        assert!(matches!(composed, Composed::Gpu { .. }), "frame {k} stays on the GPU");
    }
    let scanout = v.state.shared.gpu_scanout.get().expect("the GPU scan-out").lock().counts();
    assert_eq!(scanout, (3, 0), "three frames composed, no bytes read back");
    assert_eq!(observed(&v), [], "no sync while drawing and presenting");

    // An explicit observation syncs, is counted, and shows the GPU drew.
    v.state.with_stopped_board(|board| {
        assert_eq!(pixel(board, 0, 45, 55), 0x0102_03ff);
        assert_eq!(pixel(board, 0, 85, 55), 0x0708_09ff);
    });
    assert!(observed(&v).iter().any(|(_, _, bytes)| *bytes != 0), "the observation is counted");
    let scanout = v.state.shared.gpu_scanout.get().expect("the GPU scan-out").lock().counts();
    assert_eq!(scanout.1, 0, "an observation is not a frame readback");
}
