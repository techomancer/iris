//! Fixtures for tests of a Newport board: resident-raster probes that stand
//! in for the GPU, a large-stack runner, and (`direct_fixtures`) the boards,
//! reference drawings and comparisons of the direct scan-out tests. This
//! crate's tests and the machine-level ones in `iris` share them.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::thread;
use std::time::Duration;

use parking_lot::Mutex;

use crate::rex3::Rex3Context;
use crate::wgpu::resident::{
    Observation, ObservationReason, PlaneMask, ResidentBackend, ResidentError, ResidentStatus,
    PLANE_WORDS as RESIDENT_PLANE_WORDS,
};

pub use crate::wgpu::direct_fixtures::*;

pub struct ProbeState {
    pub rgb: Vec<u32>,
    pub aux: Vec<u32>,
    pub observations: usize,
    pub resets: usize,
    pub restores: usize,
    pub health_error: Option<ResidentError>,
    pub status_error: Option<ResidentError>,
    pub observation_error: Option<ResidentError>,
    pub reset_error: Option<ResidentError>,
    pub restore_error: Option<ResidentError>,
    pub observation_barrier: Option<(mpsc::Sender<()>, mpsc::Receiver<()>)>,
    pub reset_barrier: Option<(mpsc::Sender<()>, mpsc::Receiver<()>)>,
}

pub struct Probe(pub Arc<Mutex<ProbeState>>);

impl ResidentBackend for Probe {
    fn enqueue(&mut self, _: &mut Rex3Context) -> Result<(), ResidentError> { Ok(()) }
    fn submit(&mut self) -> Result<(), ResidentError> { Ok(()) }
    fn poll_device_health(&mut self) -> Result<(), ResidentError> {
        self.0.lock().health_error.clone().map_or(Ok(()), Err)
    }
    fn status(&mut self) -> Result<ResidentStatus, ResidentError> {
        self.0.lock().status_error.clone().map_or_else(|| Ok(ResidentStatus::for_test()), Err)
    }
    fn observe(&mut self, reason: ObservationReason, planes: PlaneMask) -> Result<Observation, ResidentError> {
        assert_eq!((reason, planes), (ObservationReason::Snapshot, PlaneMask::Both));
        let mut state = self.0.lock();
        state.observations += 1;
        if let Some(error) = &state.observation_error {
            return Err(error.clone());
        }
        if let Some((entered, release)) = state.observation_barrier.take() {
            entered.send(()).unwrap();
            drop(state);
            release.recv_timeout(Duration::from_secs(5)).unwrap();
            state = self.0.lock();
        }
        Ok(Observation::for_test(
            reason, planes,
            Some(bytemuck::cast_slice(&state.rgb).to_vec()),
            Some(bytemuck::cast_slice(&state.aux).to_vec()),
        ))
    }
    fn reset(&mut self, rgb: &[u32], aux: &[u32]) -> Result<(), ResidentError> {
        let mut state = self.0.lock();
        state.resets += 1;
        if let Some(error) = &state.reset_error { return Err(error.clone()); }
        if let Some((entered, release)) = state.reset_barrier.take() {
            entered.send(()).unwrap();
            drop(state);
            release.recv_timeout(Duration::from_secs(5)).unwrap();
            state = self.0.lock();
        }
        assert_eq!((rgb.len(), aux.len()), (RESIDENT_PLANE_WORDS, RESIDENT_PLANE_WORDS));
        assert!(rgb.iter().all(|&word| word == 0) && aux.iter().all(|&word| word == 0));
        state.rgb.copy_from_slice(rgb);
        state.aux.copy_from_slice(aux);
        Ok(())
    }
    fn restore(&mut self, rgb: &[u32], aux: &[u32]) -> Result<(), ResidentError> {
        let mut state = self.0.lock();
        state.restores += 1;
        if let Some(error) = state.restore_error.clone() {
            state.rgb[0] ^= 0xffff_ffff;
            return Err(error);
        }
        assert_eq!((rgb.len(), aux.len()), (RESIDENT_PLANE_WORDS, RESIDENT_PLANE_WORDS));
        state.rgb.copy_from_slice(rgb);
        state.aux.copy_from_slice(aux);
        Ok(())
    }
}

pub fn on_large_stack(f: impl FnOnce() + Send + 'static) {
    thread::Builder::new().name("resident-lifecycle-test".into()).stack_size(64 * 1024 * 1024)
        .spawn(f).unwrap().join().unwrap_or_else(|panic| std::panic::resume_unwind(panic));
}

pub fn probe_state() -> Arc<Mutex<ProbeState>> {
    let state = Arc::new(Mutex::new(ProbeState {
        rgb: vec![0x1234_5678; RESIDENT_PLANE_WORDS],
        aux: vec![0x89ab_cdef; RESIDENT_PLANE_WORDS],
        observations: 0, resets: 0, restores: 0,
        health_error: None, status_error: None, observation_error: None, reset_error: None, restore_error: None,
        observation_barrier: None, reset_barrier: None,
    }));
    {
        let mut data = state.lock();
        data.rgb[RESIDENT_PLANE_WORDS - 1] = 0xfedc_ba98;
        data.aux[RESIDENT_PLANE_WORDS - 1] = 0x7654_3210;
    }
    state
}

pub struct LossProbe(pub Arc<AtomicUsize>);

impl LossProbe {
    fn check(&self) -> Result<(), ResidentError> {
        if self.0.load(Ordering::Acquire) != 0 {
            Err(ResidentError::DeviceLost("injected first loss".into()))
        } else {
            Ok(())
        }
    }
}

impl ResidentBackend for LossProbe {
    fn enqueue(&mut self, _: &mut Rex3Context) -> Result<(), ResidentError> { self.check() }
    fn submit(&mut self) -> Result<(), ResidentError> { self.check() }
    fn poll_device_health(&mut self) -> Result<(), ResidentError> { self.check() }
    fn status(&mut self) -> Result<ResidentStatus, ResidentError> {
        self.check()?;
        Ok(ResidentStatus::for_test())
    }
    fn reset(&mut self, _: &[u32], _: &[u32]) -> Result<(), ResidentError> { self.check() }
}
