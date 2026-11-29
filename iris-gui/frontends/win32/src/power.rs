//! Keeping the host awake while IRIS has work to do: the Windows side of what
//! the Mac app does with App Nap.
//!
//! While a machine runs, disks synchronize, a disk converts or the disk
//! browser writes, the system is asked not to sleep, and Windows is told not
//! to slow the process down as it does with programs it thinks are idle
//! (efficiency mode). Both are given back as soon as the work stops. The
//! display may still turn off: only the system is kept awake.

use std::cell::Cell;

use windows::Win32::System::Power::{SetThreadExecutionState, ES_CONTINUOUS, ES_SYSTEM_REQUIRED};
use windows::Win32::System::Threading::{
    GetCurrentProcess, ProcessPowerThrottling, SetProcessInformation, PROCESS_POWER_THROTTLING_CURRENT_VERSION,
    PROCESS_POWER_THROTTLING_EXECUTION_SPEED, PROCESS_POWER_THROTTLING_STATE,
};

thread_local! {
    static HELD: Cell<bool> = const { Cell::new(false) };
}

/// Hold or release. Cheap to call on every refresh: only a change does
/// anything.
pub fn hold(busy: bool) {
    if HELD.with(|h| h.replace(busy)) == busy {
        return;
    }
    unsafe {
        let flags = if busy { ES_CONTINUOUS | ES_SYSTEM_REQUIRED } else { ES_CONTINUOUS };
        SetThreadExecutionState(flags);
        // Opting out of execution-speed throttling: control it, and say it is
        // off. Releasing hands the decision back to Windows.
        let state = PROCESS_POWER_THROTTLING_STATE {
            Version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
            ControlMask: if busy { PROCESS_POWER_THROTTLING_EXECUTION_SPEED } else { 0 },
            StateMask: 0,
        };
        let _ = SetProcessInformation(
            GetCurrentProcess(),
            ProcessPowerThrottling,
            &state as *const _ as *const _,
            std::mem::size_of::<PROCESS_POWER_THROTTLING_STATE>() as u32,
        );
    }
}
