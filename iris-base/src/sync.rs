//! `Mutex` and `Condvar` that loom can schedule, for code that uses
//! parking_lot.
//!
//! A normal build re-exports parking_lot's types as they are, so code importing
//! them from here compiles to what it did. Under `RUSTFLAGS="--cfg loom"` the
//! same names are loom's, behind a wrapper that keeps parking_lot's calling
//! convention: `lock()` returns the guard, and a condition variable waits on
//! `&mut guard`. Loom follows std, where `lock()` returns a `Result` and a wait
//! takes the guard and gives it back, so an import swap alone cannot put loom
//! under parking_lot code. This is what lets a model drive the real code rather
//! than a copy of its protocol.
//!
//! Only what the loom-modelled code calls is wrapped. Loom ignores wait
//! timeouts: `wait_for` blocks until notified, so a model reports a lost
//! wake-up as a deadlock even where a timeout would have hidden it. Loom's types
//! work only inside `loom::model`, so a `--cfg loom` build runs the `loom_tests`
//! modules and nothing else. loom is a dev-dependency, so the cfg works for
//! `cargo test` builds, not for `cargo build`.
//!
//! Atomics need no wrapper: a file that models them swaps its own import, as
//! `pci/intx.rs` does.

#[cfg(not(loom))]
pub use parking_lot::{Condvar, Mutex, MutexGuard};

#[cfg(loom)]
pub use loom_shim::{Condvar, Mutex, MutexGuard};

/// parking_lot's calling convention over loom's std-shaped types.
#[cfg(loom)]
mod loom_shim {
    use std::ops::{Deref, DerefMut};
    use std::time::Duration;

    pub struct Mutex<T>(loom::sync::Mutex<T>);

    /// The loom guard sits in an `Option` so a condition variable can take
    /// it through `&mut` and put it back, and `unlocked` can let go of the
    /// lock and take it again.
    pub struct MutexGuard<'a, T> {
        lock: &'a loom::sync::Mutex<T>,
        guard: Option<loom::sync::MutexGuard<'a, T>>,
    }

    impl<T> Mutex<T> {
        pub fn new(value: T) -> Self {
            Self(loom::sync::Mutex::new(value))
        }

        pub fn lock(&self) -> MutexGuard<'_, T> {
            MutexGuard { lock: &self.0, guard: Some(self.0.lock().unwrap()) }
        }

        pub fn is_locked(&self) -> bool {
            self.0.try_lock().is_err()
        }
    }

    impl<T> MutexGuard<'_, T> {
        /// Run `f` with the lock let go, and take it again after.
        pub fn unlocked<U>(s: &mut Self, f: impl FnOnce() -> U) -> U {
            drop(s.guard.take());
            let r = f();
            s.guard = Some(s.lock.lock().unwrap());
            r
        }
    }

    impl<T> Deref for MutexGuard<'_, T> {
        type Target = T;
        fn deref(&self) -> &T {
            self.guard.as_ref().unwrap()
        }
    }

    impl<T> DerefMut for MutexGuard<'_, T> {
        fn deref_mut(&mut self) -> &mut T {
            self.guard.as_mut().unwrap()
        }
    }

    #[derive(Default)]
    pub struct Condvar(loom::sync::Condvar);

    impl Condvar {
        pub fn new() -> Self {
            Self(loom::sync::Condvar::new())
        }

        pub fn notify_one(&self) {
            self.0.notify_one();
        }

        pub fn notify_all(&self) {
            self.0.notify_all();
        }

        pub fn wait<T>(&self, guard: &mut MutexGuard<'_, T>) {
            let g = guard.guard.take().unwrap();
            guard.guard = Some(self.0.wait(g).unwrap());
        }

        pub fn wait_for<T>(&self, guard: &mut MutexGuard<'_, T>, timeout: Duration) {
            let g = guard.guard.take().unwrap();
            let (g, _) = self.0.wait_timeout(g, timeout).unwrap();
            guard.guard = Some(g);
        }
    }
}

/// Whether a thread that yields keeps its priority. On macOS and iOS a yield
/// drops it to the lowest there is, for up to 10 ms, whenever any thread waits
/// for a core (clanker/macos/a-yield-gives-the-priority-away.md): a thread the
/// picture or a deadline waits for spins or sleeps there instead.
pub const YIELD_KEEPS_PRIORITY: bool = !cfg!(target_vendor = "apple");

/// `Backoff::snooze` for such a thread: without its yields where one costs the
/// priority. `Backoff::is_completed` never turns true there.
#[inline]
pub fn snooze(backoff: &crossbeam_utils::Backoff) {
    if YIELD_KEEPS_PRIORITY {
        backoff.snooze();
    } else {
        backoff.spin();
    }
}

/// One step of a thread's wait for its own worker threads, `spins` steps in:
/// spin, then yield, then nap for 50 us so that on a host with few cores the
/// waiter leaves them to the workers. The caller rechecks after every step.
/// Nobody unparks the waiter, so the nap has to be short: Windows rounds one
/// up to its 16 ms timer tick, and there the wait goes on yielding.
#[inline]
pub fn worker_wait_step(spins: u32) {
    const SPINS: u32 = 2000;
    const YIELDS: u32 = if YIELD_KEEPS_PRIORITY { 200 } else { 0 };
    if spins < SPINS {
        std::hint::spin_loop();
    } else if cfg!(windows) || spins < SPINS + YIELDS {
        std::thread::yield_now();
    } else {
        std::thread::park_timeout(std::time::Duration::from_micros(50));
    }
}
