//! Which wgpu backends a board's GPU raster may run on
//! (`clanker/plans/gpu-hardening.md`, phase 1).
//!
//! A board joins a backend only once it has passed that backend's
//! completion, teardown and device-loss tests. Newport, IMPACT and VPro have
//! passed them on Vulkan, D3D12 and (2026-12-22, Apple silicon) Metal; GL
//! has no evidence yet. The
//! gate runs twice: on the configured name when the configuration is
//! validated, and on the backend the device actually opened on, which
//! `auto` and wgpu's own `WGPU_BACKEND` decide.

use std::sync::Arc;

use super::{Gpu, GpuOptions};

/// The boards with a GPU raster unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RasterBoard {
    Newport,
    Impact,
    Vpro,
}

impl RasterBoard {
    pub fn name(self) -> &'static str {
        match self {
            Self::Newport => "Newport",
            Self::Impact => "IMPACT",
            Self::Vpro => "VPro",
        }
    }

    /// The backends this board's GPU raster has passed its gate on.
    pub fn allowed(self) -> &'static [wgpu::Backend] {
        match self {
            Self::Newport | Self::Impact | Self::Vpro => &[wgpu::Backend::Vulkan, wgpu::Backend::Dx12, wgpu::Backend::Metal],
        }
    }

    fn allowed_names(self) -> String {
        // "Vulkan, D3D12 and Metal".
        let names: Vec<_> = self.allowed().iter().map(|b| backend_label(*b)).collect();
        match names.split_last() {
            Some((last, rest)) if !rest.is_empty() => format!("{} and {last}", rest.join(", ")),
            _ => names.concat(),
        }
    }
}

fn backend_label(backend: wgpu::Backend) -> &'static str {
    match backend {
        wgpu::Backend::Vulkan => "Vulkan",
        wgpu::Backend::Dx12 => "D3D12",
        wgpu::Backend::Metal => "Metal",
        wgpu::Backend::Gl => "GL",
        _ => "another backend",
    }
}

/// The backend a `[graphics] gpu_backend` name selects; None for `auto`
/// (decided when the device opens) and for names `validate` rejects.
fn named(name: &str) -> Option<wgpu::Backend> {
    match name {
        "vulkan" => Some(wgpu::Backend::Vulkan),
        "dx12" => Some(wgpu::Backend::Dx12),
        "metal" => Some(wgpu::Backend::Metal),
        "gl" => Some(wgpu::Backend::Gl),
        _ => None,
    }
}

/// Configuration time: refuse a `gpu_backend` the board has not passed on.
pub fn check_backend_name(board: RasterBoard, name: &str) -> Result<(), String> {
    match named(name) {
        Some(backend) if !board.allowed().contains(&backend) => Err(format!(
            "{} graphics.raster = \"wgpu\" supports only validated {} devices; \
             graphics.gpu_backend {name:?} is not supported",
            board.name(),
            board.allowed_names(),
        )),
        _ => Ok(()),
    }
}

/// Run time: refuse a device that opened on a backend the board has not
/// passed on.
pub fn check_opened(board: RasterBoard, requested: &str, gpu: &Gpu) -> Result<(), String> {
    if board.allowed().contains(&gpu.caps.backend) {
        return Ok(());
    }
    Err(format!(
        "{} GPU raster resolved graphics.gpu_backend = {requested:?} to unsupported {}; use {}",
        board.name(),
        backend_label(gpu.caps.backend),
        board.allowed_names(),
    ))
}

/// Open the device for `board`'s GPU raster: the backend gate, then the
/// device's first health check. Every board's GPU raster opens through here.
pub fn open_raster_gpu(board: RasterBoard, opts: &GpuOptions) -> Result<Arc<Gpu>, String> {
    check_backend_name(board, &opts.backend)?;
    let gpu = Gpu::new(opts).map_err(|e| format!("create {} GPU raster device: {e}", board.name()))?;
    check_opened(board, &opts.backend, &gpu)?;
    // The device opens on an adapter below wgpu's default limits (a window
    // needs little); the raster kernels are written against them.
    if let Some(short) = &gpu.caps.below_default {
        return Err(format!("{} GPU raster cannot run on {}: {short}; use graphics.raster = \"cpu\"", board.name(), gpu.caps.adapter));
    }
    gpu.check().map_err(|e| format!("initialize {} GPU raster device: {e}", board.name()))?;
    Ok(gpu)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_gpu_board_refuses_gl_by_name() {
        for board in [RasterBoard::Newport, RasterBoard::Impact, RasterBoard::Vpro] {
            let error = check_backend_name(board, "gl").unwrap_err();
            assert!(error.contains("only validated Vulkan, D3D12 and Metal"), "{error}");
            assert!(error.starts_with(board.name()), "{error}");
            for name in ["auto", "vulkan", "dx12", "metal"] {
                assert!(check_backend_name(board, name).is_ok(), "{board:?} {name}");
            }
        }
    }
}
