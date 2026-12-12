//! The shell's `Notify`: a worker event, a job or a frame queues one tick on
//! the main queue. Coalesced, and always queued, never run inline.

use std::sync::atomic::{AtomicBool, Ordering};

use iris_gui_core::controller::Notify;

#[derive(Default)]
pub struct UiWake {
    pending: AtomicBool,
}

impl UiWake {
    /// The tick ran: the next wake queues again.
    pub fn ticked(&self) {
        self.pending.store(false, Ordering::Release);
    }
}

impl Notify for UiWake {
    fn wake(&self) {
        if self.pending.swap(true, Ordering::AcqRel) {
            return;
        }
        dispatch2::DispatchQueue::main().exec_async(crate::app::tick);
    }
}
