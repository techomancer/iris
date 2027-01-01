//! Optional host thread affinity for emulator worker threads.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

/// Which host core each worker thread is pinned to: iris's `[perf]` section.
#[derive(Clone, Debug, Default)]
pub struct PerfConfig {
    pub thread_affinity: bool,
    pub cpu_core: Option<u32>,
    pub rex3_core: Option<u32>,
    pub refresh_core: Option<u32>,
}

static PERF: OnceLock<PerfConfig> = OnceLock::new();

/// Called once from `Machine::new` with the loaded `[perf]` section.
pub fn init(perf: PerfConfig) {
    let _ = PERF.set(perf);
}

#[derive(Clone, Copy, Debug)]
pub enum PerfRole {
    MipsCpu,
    Rex3Processor,
    Rex3Refresh,
}

/// Pin the current thread when `[perf] thread_affinity` is enabled.
pub fn pin_current(role: PerfRole) {
    let Some(perf) = PERF.get() else { return; };
    if !perf.thread_affinity {
        return;
    }
    let core = match role {
        PerfRole::MipsCpu => perf.cpu_core,
        PerfRole::Rex3Processor => perf.rex3_core,
        PerfRole::Rex3Refresh => perf.refresh_core,
    };
    let Some(core) = core else { return; };
    if apply_core(core) {
        eprintln!("iris: pinned {:?} thread to core {}", role, core);
    }
}

#[cfg(windows)]
fn apply_core(core: u32) -> bool {
    let mask = 1usize << core.min(63);
    unsafe {
        windows_sys::Win32::System::Threading::SetThreadAffinityMask(
            windows_sys::Win32::System::Threading::GetCurrentThread(),
            mask,
        ) != 0
    }
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn apply_core(core: u32) -> bool {
    use std::mem::MaybeUninit;
    let mut set: libc::cpu_set_t = unsafe { MaybeUninit::zeroed().assume_init() };
    unsafe {
        libc::CPU_ZERO(&mut set);
        libc::CPU_SET(core as usize, &mut set);
        libc::sched_setaffinity(0, std::mem::size_of_val(&set), &set) == 0
    }
}

#[cfg(all(unix, not(any(target_os = "linux", target_os = "android"))))]
fn apply_core(_core: u32) -> bool {
    false
}

#[cfg(not(any(windows, unix)))]
fn apply_core(_core: u32) -> bool {
    false
}

/// Put the current thread among those macOS serves first, on the fast cores
/// while there are any: for the guest's processors and what draws their
/// picture, which a busy program beside IRIS would else slow down.
#[cfg(target_os = "macos")]
pub fn favour() {
    if iris_env::CPU_FAVOUR.on() {
        // SAFETY: it changes the calling thread and nothing else.
        unsafe { libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE, 0) };
    }
}

#[cfg(not(target_os = "macos"))]
pub fn favour() {}

/// `[perf] full_speed_hidden`, as the machine started last has it.
static FULL_SPEED_HIDDEN: AtomicBool = AtomicBool::new(false);

/// Whether machines started from now on keep their speed while nothing of
/// their window can be seen (`Awake`). Off unless the config asks for it:
/// App Nap is what keeps a machine nobody looks at from warming a laptop.
pub fn set_full_speed_hidden(on: bool) {
    FULL_SPEED_HIDDEN.store(on, Ordering::Relaxed);
}

/// Keeps the whole program out of macOS's App Nap while it lives: with
/// `[perf] full_speed_hidden`, a guest processor's thread holds one. Half a
/// minute after nothing of a program's window can be seen, App Nap lowers the
/// priority of all its threads, favoured or not, and the guest's picture and
/// sound break up. Only an activity that is latency-critical holds that off
/// (clanker/macos/app-nap-throttles-background-work.md).
#[cfg(target_os = "macos")]
pub struct Awake(objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2::runtime::NSObjectProtocol>>);

#[cfg(target_os = "macos")]
impl Awake {
    /// None, and App Nap as macOS has it, unless the config asks for one.
    pub fn begin() -> Option<Self> {
        if !FULL_SPEED_HIDDEN.load(Ordering::Relaxed) {
            return None;
        }
        use objc2_foundation::{ns_string, NSActivityOptions as Options, NSProcessInfo};
        let options = Options::UserInitiatedAllowingIdleSystemSleep | Options::LatencyCritical;
        let begin = || NSProcessInfo::processInfo().beginActivityWithOptions_reason(options, ns_string!("a machine is running"));
        Some(Self(objc2::rc::autoreleasepool(|_| begin())))
    }
}

#[cfg(target_os = "macos")]
impl Drop for Awake {
    fn drop(&mut self) {
        // SAFETY: the activity `begin` got, ended once.
        objc2::rc::autoreleasepool(|_| unsafe { objc2_foundation::NSProcessInfo::processInfo().endActivity(&self.0) })
    }
}

#[cfg(not(target_os = "macos"))]
pub struct Awake;

#[cfg(not(target_os = "macos"))]
impl Awake {
    pub fn begin() -> Option<Self> {
        None
    }
}

/// Have the current thread's timed waits end on time, for one that wakes
/// every `period_ns` to keep a schedule. macOS puts off an ordinary thread's
/// timers, by milliseconds for a wait of a frame
/// (clanker/macos/frame-length-waits-end-late.md); only a thread with the
/// time-constraint policy is let off. False: the thread is as it was.
#[cfg(target_os = "macos")]
#[allow(deprecated)] // libc would have these from the mach2 crate
pub fn keep_time(period_ns: u64) -> bool {
    let mut base = libc::mach_timebase_info { numer: 0, denom: 0 };
    // SAFETY: `base` is a valid out pointer.
    if unsafe { libc::mach_timebase_info(&mut base) } != 0 || base.numer == 0 {
        return false;
    }
    let ticks = |ns: u64| (ns as u128 * base.denom as u128 / base.numer as u128) as u32;
    // The work of a period and the time it may take, both generous: they
    // are the scheduler's planning figures, and it may preempt the thread.
    let mut policy = libc::thread_time_constraint_policy_data_t {
        period: ticks(period_ns),
        computation: ticks(period_ns / 5),
        constraint: ticks(period_ns * 3 / 5),
        preemptible: 1,
    };
    // SAFETY: the calling thread's own port, and a policy of the size named.
    unsafe {
        libc::thread_policy_set(
            libc::pthread_mach_thread_np(libc::pthread_self()),
            libc::THREAD_TIME_CONSTRAINT_POLICY as _,
            (&raw mut policy).cast(),
            libc::THREAD_TIME_CONSTRAINT_POLICY_COUNT,
        ) == 0
    }
}

#[cfg(not(target_os = "macos"))]
pub fn keep_time(_period_ns: u64) -> bool {
    false
}

/// One-line summary for `perf snapshot`.
pub fn status_line() -> String {
    let Some(perf) = PERF.get() else {
        return "thread_affinity: (not initialized)".to_string();
    };
    if !perf.thread_affinity {
        return "thread_affinity: off".to_string();
    }
    format!(
        "thread_affinity: on  cpu={:?} rex3={:?} refresh={:?}",
        perf.cpu_core, perf.rex3_core, perf.refresh_core
    )
}

#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;

    /// App Nap is held off only while the config asks for it, and a machine
    /// started after it was turned off again is let nap.
    #[test]
    fn app_nap_is_allowed_unless_asked_otherwise() {
        assert!(Awake::begin().is_none(), "off by default");
        set_full_speed_hidden(true);
        assert!(Awake::begin().is_some());
        set_full_speed_hidden(false);
        assert!(Awake::begin().is_none());
    }
}
