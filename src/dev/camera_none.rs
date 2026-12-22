//! The capture loop of a host we have no camera backend for (Android): it captures
//! nothing, so the source goes on giving its black field.

use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use parking_lot::Mutex;

use super::Shared;

pub(super) fn capture_loop(_shared: Arc<Mutex<Shared>>, _frame_w: u32, _frame_h: u32,
                           _camera_index: u32, _running: Arc<AtomicBool>) {
    eprintln!("camera: not supported on this host — using the black source");
}
