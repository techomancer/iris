//! The sticky fault a graphics board's GPU path latches, and how it reaches
//! the machine.
//!
//! IMPACT and VPro follow the policy Newport's resident raster set
//! (`clanker/plans/gpu-hardening.md`, phase 1): the first failure wins and
//! later ones keep its message; from then on the board answers `BUS_ERR` on
//! the bus and `NotReady` to the display rather than show or return stale
//! CPU state; and the machine is told once, stops, and refuses to start or
//! reset again (`Workstation::latch_fatal_fault`). Nothing falls back to
//! the CPU.
//!
//! A board power-on (only reachable without a machine that latched the
//! fault: tests, a board on its own) clears a rejection, work the GPU path
//! does not do, and rearms the notification. A device failure stays: the
//! device it happened on is still the board's.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::Arc;

use parking_lot::Mutex;

use crate::traits::MachineFatal;

/// What kind of failure latched the fault.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuFaultKind {
    /// The board was given work its GPU path does not do. There is no CPU
    /// fallback in GPU mode, so this fails the board too, but a board
    /// power-on clears it.
    Rejected,
    /// The device was lost or an operation on it failed. No reset clears it.
    Device,
}

struct Latched {
    message: String,
    kind: GpuFaultKind,
}

/// One board's GPU fault: first error sticky, the machine told once.
pub struct GpuFault {
    /// Names the board in the machine's fatal-failure message.
    source: &'static str,
    /// Set with `state`, read on every bus access without the lock.
    set: AtomicBool,
    state: Mutex<Option<Latched>>,
    machine: Mutex<Option<Sender<MachineFatal>>>,
    notified: AtomicBool,
}

impl GpuFault {
    pub fn new(source: &'static str) -> Arc<GpuFault> {
        Arc::new(GpuFault {
            source,
            set: AtomicBool::new(false),
            state: Mutex::new(None),
            machine: Mutex::new(None),
            notified: AtomicBool::new(false),
        })
    }

    /// Whether a fault is latched (cheap: every bus access asks).
    pub fn is_set(&self) -> bool {
        self.set.load(Ordering::Acquire)
    }

    /// The latched fault's message.
    pub fn message(&self) -> Option<String> {
        if !self.is_set() {
            return None;
        }
        self.state.lock().as_ref().map(|l| l.message.clone())
    }

    pub fn kind(&self) -> Option<GpuFaultKind> {
        self.state.lock().as_ref().map(|l| l.kind)
    }

    /// Latch `operation: error` unless a fault already is, and tell the
    /// machine of the first. Returns the latched message (the first).
    pub fn fail(&self, kind: GpuFaultKind, operation: &str, error: impl std::fmt::Display) -> String {
        let message = format!("{operation}: {error}");
        let first = {
            let mut state = self.state.lock();
            match state.as_ref() {
                Some(latched) => return latched.message.clone(),
                None => {
                    *state = Some(Latched { message: message.clone(), kind });
                    self.set.store(true, Ordering::Release);
                    message
                }
            }
        };
        eprintln!("iris: {} failed: {first}", self.source);
        self.notify();
        first
    }

    /// Where the machine hears of the fault. A fault latched before this
    /// is sent now.
    pub fn set_machine_sender(&self, sender: Sender<MachineFatal>) {
        *self.machine.lock() = Some(sender);
        self.notify();
    }

    fn notify(&self) {
        let Some(message) = self.message() else { return };
        let machine = self.machine.lock();
        let Some(sender) = machine.as_ref() else { return };
        if self.notified.swap(true, Ordering::AcqRel) {
            return;
        }
        if sender.send(MachineFatal::new(self.source, message)).is_err() {
            log::error!("{} fatal fault could not reach machine control", self.source);
        }
    }

    /// Board power-on: a rejection is cleared and the notification rearmed;
    /// a device failure stays. Returns the fault that is left.
    pub fn power_on(&self) -> Option<String> {
        let mut state = self.state.lock();
        if matches!(state.as_ref(), Some(l) if l.kind == GpuFaultKind::Rejected) {
            *state = None;
            self.set.store(false, Ordering::Release);
            self.notified.store(false, Ordering::Release);
        }
        state.as_ref().map(|l| l.message.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_fault_wins_and_reaches_the_machine_once() {
        let fault = GpuFault::new("test board");
        let (tx, rx) = std::sync::mpsc::channel();
        fault.set_machine_sender(tx);
        assert!(!fault.is_set());
        assert_eq!(fault.fail(GpuFaultKind::Device, "readback", "device lost"), "readback: device lost");
        assert_eq!(fault.fail(GpuFaultKind::Rejected, "draw", "later"), "readback: device lost");
        assert!(fault.is_set());
        assert_eq!(rx.try_recv().unwrap(), MachineFatal::new("test board", "readback: device lost"));
        assert!(rx.try_recv().is_err(), "the machine hears of a fault once");
    }

    #[test]
    fn a_fault_before_the_machine_is_wired_is_sent_when_it_is() {
        let fault = GpuFault::new("test board");
        fault.fail(GpuFaultKind::Device, "init", "lost");
        let (tx, rx) = std::sync::mpsc::channel();
        fault.set_machine_sender(tx);
        assert_eq!(rx.try_recv().unwrap().message, "init: lost");
    }

    #[test]
    fn power_on_clears_a_rejection_but_never_a_device_failure() {
        let fault = GpuFault::new("test board");
        fault.fail(GpuFaultKind::Rejected, "draw slot", "unsupported");
        assert_eq!(fault.power_on(), None);
        assert!(!fault.is_set());

        let (tx, rx) = std::sync::mpsc::channel();
        fault.set_machine_sender(tx);
        fault.fail(GpuFaultKind::Device, "wait", "device lost");
        assert_eq!(fault.power_on().as_deref(), Some("wait: device lost"));
        assert!(fault.is_set());
        assert_eq!(rx.try_recv().unwrap().message, "wait: device lost");
    }
}
