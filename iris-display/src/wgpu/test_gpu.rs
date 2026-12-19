//! The device GPU unit tests run on, and what they do without one
//! (`clanker/plans/gpu-hardening.md`, phase 2).
//!
//! By default a test that finds no usable adapter prints why and returns,
//! so `cargo test --features wgpu` still passes on a host without a GPU.
//! That return is a pass, so a CI job that means to test the GPU path sets
//! `IRIS_GPU_TESTS=require`: then a missing adapter fails the test with the
//! reason, rather than passing it with nothing run. `IRIS_GPU_TESTS=software`
//! requires one too, and asks `gpu` for wgpu's fallback adapter (WARP on
//! D3D12, lavapipe or SwiftShader on Vulkan) even where a hardware one
//! exists. Boards opened through their configuration (`gate::open_raster_gpu`)
//! take what `auto` finds, which on a CI runner is the software adapter.

use std::sync::Arc;

use super::device::{Gpu, GpuOptions};

fn mode() -> String {
    std::env::var("IRIS_GPU_TESTS").unwrap_or_default().to_ascii_lowercase()
}

/// Whether `IRIS_GPU_TESTS` is `require` or `software`.
pub fn required() -> bool {
    matches!(mode().as_str(), "require" | "software")
}

/// The options `gpu` opens its device with.
pub fn options() -> GpuOptions {
    GpuOptions { software: mode() == "software", ..GpuOptions::default() }
}

/// A test could not get its device (`what`): fail when one is required,
/// otherwise print the reason (the caller then returns).
pub fn skip(what: impl std::fmt::Display) {
    if required() {
        panic!("IRIS_GPU_TESTS={}, and no GPU: {what}", mode());
    }
    eprintln!("skipped (no GPU; set IRIS_GPU_TESTS=require to fail instead): {what}");
}

/// The tests' device (`options`), or None after `skip`.
pub fn gpu() -> Option<Arc<Gpu>> {
    match Gpu::new(&options()) {
        Ok(g) => Some(g),
        Err(e) => {
            skip(e);
            None
        }
    }
}

/// `f`'s value, or None after `skip` with its error (a board opened on the
/// GPU raster: the gate refusing the backend is a skip too).
pub fn or_skip<T>(f: Result<T, String>) -> Option<T> {
    match f {
        Ok(v) => Some(v),
        Err(e) => {
            skip(e);
            None
        }
    }
}
