//! The shell's `Notify`: a worker event, a job or a frame posts one message
//! to the main window. Coalesced, and always posted, never run inline: a wake
//! can come from the UI thread inside a borrow, and from the worker and the
//! graphics threads at any time. `PostMessageW` is safe from any thread.

use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};

use iris_gui_core::controller::Notify;
use windows::Win32::Foundation::{HWND, LPARAM, WPARAM};
use windows::Win32::UI::WindowsAndMessaging::PostMessageW;

#[derive(Default)]
pub struct WinWake {
    pending: AtomicBool,
    /// The main window, once there is one.
    hwnd: AtomicIsize,
}

impl WinWake {
    pub fn attach(&self, hwnd: HWND) {
        self.hwnd.store(hwnd.0 as isize, Ordering::Release);
    }

    /// The tick ran: the next wake posts again.
    pub fn ticked(&self) {
        self.pending.store(false, Ordering::Release);
    }
}

impl Notify for WinWake {
    fn wake(&self) {
        if self.pending.swap(true, Ordering::AcqRel) {
            return;
        }
        let hwnd = self.hwnd.load(Ordering::Acquire);
        if hwnd == 0 {
            // No window yet: the first tick after it opens drains everything.
            self.pending.store(false, Ordering::Release);
            return;
        }
        unsafe {
            if PostMessageW(Some(HWND(hwnd as *mut _)), crate::win::WM_APP_WAKE, WPARAM(0), LPARAM(0)).is_err() {
                self.pending.store(false, Ordering::Release);
            }
        }
    }
}
