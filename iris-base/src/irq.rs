//! Interrupt lines between devices and the controllers they report to.
//!
//! A device holds an [`IrqLine`]: which controller, and which of its inputs.
//! It drives the line to its level when its state may have changed, and the
//! controller decides what that means: a status bit behind a mask, an input
//! ORed with others, or a cascade into a controller further up (the IOC's
//! local and mappable sources into the CPU's interrupt pins). Devices no
//! longer need a callback trait of their own for each chip that collects
//! their interrupt.

use std::sync::{Arc, OnceLock};
use std::time::Duration;

use crate::sync::{Condvar, Mutex, MutexGuard};

/// Something interrupt lines lead into.
pub trait InterruptController: Send + Sync {
    /// Drive input `line` to `level`. An input the controller latches takes
    /// a rising level as its edge.
    fn set_line(&self, line: u32, level: bool);

    /// A crosstalk interrupt packet that widget `source` sent to `address`,
    /// naming vector `line`; whether the host took it. HEART decodes the
    /// vector alone, as this default does. A host whose packet address picks
    /// the destination, as the Hub's does, overrides it.
    fn packet(&self, _source: u8, _address: u64, line: u32, level: bool) -> bool {
        self.set_line(line, level);
        true
    }
}

/// One input of one controller, as a device sees it.
#[derive(Clone)]
pub struct IrqLine {
    ctrl: Arc<dyn InterruptController>,
    line: u32,
}

impl IrqLine {
    pub fn new(ctrl: Arc<dyn InterruptController>, line: u32) -> Self {
        Self { ctrl, line }
    }

    /// A line that leads nowhere, for a device built on its own (tests).
    pub fn unconnected() -> Self {
        Self::new(Arc::new(Unconnected), 0)
    }

    pub fn set(&self, level: bool) {
        self.ctrl.set_line(self.line, level);
    }

    pub fn line(&self) -> u32 {
        self.line
    }
}

/// Several outputs tied to one input: the input is high while any of them is.
/// An Indy expansion slot has one interrupt pin, so a card with two sources
/// (a second Newport's retrace and FIFO) joins them here.
struct WiredOr {
    out: IrqLine,
    high: std::sync::Mutex<u32>,
}

impl InterruptController for WiredOr {
    fn set_line(&self, line: u32, level: bool) {
        // Held across the delivery so two sources' changes reach `out` in order.
        let mut high = self.high.lock().unwrap();
        if level { *high |= 1 << line } else { *high &= !(1 << line) }
        self.out.set(*high != 0);
    }
}

impl IrqLine {
    /// `N` lines that together drive `out` (see [`WiredOr`]).
    pub fn wired_or<const N: usize>(out: IrqLine) -> [IrqLine; N] {
        let or: Arc<dyn InterruptController> = Arc::new(WiredOr { out, high: std::sync::Mutex::new(0) });
        std::array::from_fn(|i| IrqLine::new(or.clone(), i as u32))
    }
}

struct Unconnected;

/// A device state behind a lock, with the interrupt line it drives. The
/// guard drives the line from the state before the lock is let go (drop,
/// condvar wait, unlock), and only when the level changed. So the
/// controller sees every edge, in order, and never a fall and a rise merged
/// into one steady high.
///
/// Delivery runs under the device's lock. That is safe only while the
/// controller never calls back into the device while holding a lock the
/// delivery takes.
///
/// A device that adopts this is the line's only driver. Nothing stops code
/// holding the same [`IrqLine`] (a PCI function's `irq()`) from setting it
/// directly, but that write bypasses the remembered level: the guard would
/// not send the next change if it matched what it believes is on the line,
/// and a late direct write could land after a newer guarded one.
pub struct IrqMutex<S: IrqLevel> {
    inner: Mutex<(S, Last)>,
}

/// A device state that gives the level of its interrupt line.
pub trait IrqLevel {
    /// The level this state puts on the line: `true` is asserted.
    fn irq_level(&self) -> bool;
}

/// The level last written to the line, or `None` when the controller's input
/// may not be what was last written, as after power-on.
#[derive(Default)]
struct Last(Option<bool>);

impl<S: IrqLevel> IrqMutex<S> {
    /// `state` behind the lock, with nothing yet written to the line: the
    /// first drive always writes.
    pub fn new(state: S) -> Self {
        Self { inner: Mutex::new((state, Last::default())) }
    }

    /// Lock the state. `line` is where the device's line is set, which the
    /// bus may do while the guard is held: the guard looks it up each time it
    /// drives. A device without a line has nothing to drive and keeps what it
    /// remembers.
    pub fn lock<'a>(&'a self, line: &'a OnceLock<IrqLine>) -> IrqGuard<'a, S> {
        IrqGuard { guard: self.inner.lock(), line }
    }

    pub fn is_locked(&self) -> bool {
        self.inner.is_locked()
    }
}

/// The locked state of an [`IrqMutex`]. Dropping it, waiting with it, or
/// running unlocked with it drives the line from the state first.
pub struct IrqGuard<'a, S: IrqLevel> {
    guard: MutexGuard<'a, (S, Last)>,
    line: &'a OnceLock<IrqLine>,
}

impl<S: IrqLevel> IrqGuard<'_, S> {
    fn drive(&mut self) {
        let Some(line) = self.line.get() else { return };
        let level = self.guard.0.irq_level();
        if self.guard.1.0 != Some(level) {
            self.guard.1.0 = Some(level);
            line.set(level);
        }
    }

    /// The controller's input may differ from what was last written: the
    /// device was wired to a new line, or its state was loaded over the run
    /// the controller knew. The next drive writes the line even when its level
    /// has not changed.
    pub fn forget(&mut self) {
        self.guard.1.0 = None;
    }

    /// Take the line low and high again, if the state holds it high and the
    /// line was last written high: an event the state cannot show as a
    /// change, because the line never got to rest low between the two. The
    /// controller sees a fall and a rise, in that order, before the lock is
    /// let go. Otherwise the line has a rise or a fall owing, or none, and
    /// the next drive gives it.
    pub fn retrigger(&mut self) {
        let Some(line) = self.line.get() else { return };
        if self.guard.1.0 == Some(true) && self.guard.0.irq_level() {
            line.set(false);
            line.set(true);
        }
    }

    /// Wait on `cv`, which lets go of the lock.
    pub fn wait(&mut self, cv: &Condvar) {
        self.drive();
        cv.wait(&mut self.guard);
    }

    /// Run `f` with the lock let go.
    pub fn unlocked<R>(&mut self, f: impl FnOnce() -> R) -> R {
        self.drive();
        MutexGuard::unlocked(&mut self.guard, f)
    }
}

impl<S: IrqLevel> std::ops::Deref for IrqGuard<'_, S> {
    type Target = S;
    fn deref(&self) -> &S { &self.guard.0 }
}

impl<S: IrqLevel> std::ops::DerefMut for IrqGuard<'_, S> {
    fn deref_mut(&mut self) -> &mut S { &mut self.guard.0 }
}

impl<S: IrqLevel> Drop for IrqGuard<'_, S> {
    /// Runs before the field `guard` drops, so before the lock is released.
    fn drop(&mut self) {
        self.drive();
    }
}

/// A controller with one input, for tests: the level last driven, and every
/// level driven.
#[cfg(any(test, feature = "test-support"))]
#[derive(Default)]
pub struct LevelProbe(std::sync::Mutex<(bool, Vec<bool>)>);

#[cfg(any(test, feature = "test-support"))]
impl LevelProbe {
    /// A probe and a line into it.
    pub fn line() -> (Arc<Self>, IrqLine) {
        let p = Arc::new(Self::default());
        (p.clone(), IrqLine::new(p, 0))
    }

    pub fn level(&self) -> bool {
        self.0.lock().unwrap().0
    }

    /// Every level the device drove, in order, repeats included.
    pub fn writes(&self) -> Vec<bool> {
        self.0.lock().unwrap().1.clone()
    }
}

#[cfg(any(test, feature = "test-support"))]
impl InterruptController for LevelProbe {
    fn set_line(&self, _line: u32, level: bool) {
        let mut probe = self.0.lock().unwrap();
        probe.0 = level;
        probe.1.push(level);
    }
}

/// A [`LevelProbe`] that can hold one delivery on its way in, as a slow
/// parent would: [`StallingProbe::arm`] makes the next `set_line` report that
/// it has started and wait to be let go before it records its level. A test
/// uses it to see whether a second thread can change the level, and have its
/// own change delivered, while a first delivery is in flight.
#[cfg(any(test, feature = "test-support"))]
pub struct StallingProbe {
    pub probe: Arc<LevelProbe>,
    stall: std::sync::Mutex<Option<(std::sync::mpsc::SyncSender<()>, std::sync::mpsc::Receiver<()>)>>,
}

#[cfg(any(test, feature = "test-support"))]
impl StallingProbe {
    /// A stalling probe and a line into it.
    pub fn line() -> (Arc<Self>, IrqLine) {
        let s = Arc::new(Self { probe: Arc::new(LevelProbe::default()), stall: Default::default() });
        (s.clone(), IrqLine::new(s, 0))
    }

    /// Hold the next delivery. Returns the signal that it has begun and the
    /// release; a delivery nobody releases goes on after five seconds, so a
    /// failing test does not hang.
    pub fn arm(&self) -> (std::sync::mpsc::Receiver<()>, std::sync::mpsc::Sender<()>) {
        let (begun_tx, begun_rx) = std::sync::mpsc::sync_channel(1);
        let (go_tx, go_rx) = std::sync::mpsc::channel();
        *self.stall.lock().unwrap() = Some((begun_tx, go_rx));
        (begun_rx, go_tx)
    }

    /// Run `first` and hold its delivery in the parent, run `second` on another thread, then
    /// release. The pause only backs a negative assertion, so it can pass falsely, never fail.
    pub fn race(&self, first: impl FnOnce() + Send, second: impl FnOnce() + Send) {
        let (started, go) = self.arm();
        std::thread::scope(|scope| {
            scope.spawn(first);
            started.recv_timeout(std::time::Duration::from_secs(5)).expect("the first delivery is in the parent");
            let second = scope.spawn(second);
            std::thread::sleep(std::time::Duration::from_millis(100));
            go.send(()).unwrap();
            second.join().unwrap();
        });
    }
}

#[cfg(any(test, feature = "test-support"))]
impl InterruptController for StallingProbe {
    fn set_line(&self, line: u32, level: bool) {
        let stall = self.stall.lock().unwrap().take();
        if let Some((begun, go)) = stall {
            begun.send(()).unwrap();
            let _ = go.recv_timeout(std::time::Duration::from_secs(5));
        }
        self.probe.set_line(line, level);
    }
}

impl InterruptController for Unconnected {
    fn set_line(&self, _line: u32, _level: bool) {}
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[test]
    fn wired_or_is_high_while_any_source_is() {
        let (probe, out) = LevelProbe::line();
        let [a, b] = IrqLine::wired_or(out);
        a.set(true);
        b.set(true);
        a.set(false);
        assert!(probe.level(), "b still holds the line");
        b.set(false);
        assert!(!probe.level());
    }


    struct Recorder(Mutex<Vec<(u32, bool)>>);
    impl InterruptController for Recorder {
        fn set_line(&self, line: u32, level: bool) {
            self.0.lock().unwrap().push((line, level));
        }
    }

    #[test]
    fn a_line_drives_its_controllers_input() {
        let r = Arc::new(Recorder(Mutex::new(Vec::new())));
        let l = IrqLine::new(r.clone(), 5);
        l.set(true);
        l.clone().set(false);
        assert_eq!(*r.0.lock().unwrap(), vec![(5, true), (5, false)]);
        IrqLine::unconnected().set(true);
    }
}

#[cfg(test)]
mod irq_mutex_tests {
    use super::*;

    impl IrqLevel for bool {
        fn irq_level(&self) -> bool {
            *self
        }
    }

    fn device() -> (Arc<LevelProbe>, OnceLock<IrqLine>, IrqMutex<bool>) {
        let (probe, line) = LevelProbe::line();
        (probe, OnceLock::from(line), IrqMutex::new(false))
    }

    #[test]
    fn dropping_the_guard_drives_a_change_and_only_a_change() {
        let (probe, line, dev) = device();
        *dev.lock(&line) = true;
        *dev.lock(&line) = true;
        drop(dev.lock(&line));
        *dev.lock(&line) = false;
        assert_eq!(probe.writes(), [true, false]);
    }

    #[test]
    fn retriggering_a_high_line_falls_and_rises() {
        let (probe, line, dev) = device();
        *dev.lock(&line) = true;
        dev.lock(&line).retrigger();
        drop(dev.lock(&line));
        assert_eq!(probe.writes(), [true, false, true]);
    }

    #[test]
    fn retriggering_a_line_that_is_not_high_leaves_it_to_the_drive() {
        let (probe, line, dev) = device();
        let mut g = dev.lock(&line);
        g.retrigger();
        *g = true;
        g.retrigger();
        drop(g);
        assert_eq!(probe.writes(), [true]);
    }

    #[test]
    fn a_forgotten_line_is_written_again() {
        let (probe, line, dev) = device();
        *dev.lock(&line) = true;
        dev.lock(&line).forget();
        drop(dev.lock(&line));
        assert_eq!(probe.writes(), [true, true]);
    }

    #[test]
    fn a_device_without_a_line_keeps_what_it_remembers() {
        let (probe, line, dev) = device();
        let unwired = OnceLock::new();
        *dev.lock(&unwired) = true;
        let _ = unwired.set(line.get().unwrap().clone());
        drop(dev.lock(&unwired));
        assert_eq!(probe.writes(), [true]);
    }

    /// A change is on the line while the lock is let go, not after.
    #[test]
    fn unlocking_for_a_while_drives_first() {
        let (probe, line, dev) = device();
        let mut g = dev.lock(&line);
        *g = true;
        assert!(g.unlocked(|| probe.level()));
    }

    #[test]
    fn waiting_drives_first() {
        let (probe, line, dev) = device();
        let cv = Condvar::new();
        let done = std::sync::atomic::AtomicBool::new(false);
        std::thread::scope(|scope| {
            let mut g = dev.lock(&line);
            *g = true;
            scope.spawn(|| {
                let end = std::time::Instant::now() + Duration::from_secs(5);
                while !probe.level() && std::time::Instant::now() < end {
                    std::thread::yield_now();
                }
                assert!(probe.level(), "the line was not driven while the lock was waited out");
                // Until the wait returns: a notify before it began would be lost.
                while !done.load(std::sync::atomic::Ordering::Acquire) {
                    cv.notify_all();
                    std::thread::yield_now();
                }
            });
            g.wait(&cv);
            done.store(true, std::sync::atomic::Ordering::Release);
        });
        assert_eq!(probe.writes(), [true]);
    }
}

/// The guard's edge rule under every interleaving of two threads changing a
/// device's state, checked by loom (`RUSTFLAGS="--cfg loom" cargo test
/// --release --lib loom_tests`). The model drives the real [`IrqMutex`];
/// only the lock comes from `crate::sync`, which is loom's under that cfg.
#[cfg(all(test, loom))]
mod loom_tests {
    use super::*;
    use loom::sync::Arc;
    use loom::thread;

    struct Pin(bool);

    impl IrqLevel for Pin {
        fn irq_level(&self) -> bool {
            self.0
        }
    }

    /// A parent that takes a lock of its own on every delivery, as a cascade
    /// into another controller does, so a thread can be preempted inside it.
    struct Parent(Mutex<Vec<bool>>);

    impl InterruptController for Parent {
        fn set_line(&self, _line: u32, level: bool) {
            self.0.lock().push(level);
        }
    }

    struct Dev {
        line: OnceLock<IrqLine>,
        st: IrqMutex<Pin>,
    }

    /// One thread raises the pin and drops it again while another drops it.
    /// Whichever takes the lock first, the controller sees the levels
    /// alternate with none written twice running, and ends on the level the
    /// state ended on. A delivery let out of the lock lets the drop overtake
    /// the rise.
    #[test]
    fn two_threads_leave_alternating_edges_and_the_final_level() {
        let mut model = loom::model::Builder::new();
        model.preemption_bound = Some(4);
        model.check(|| {
            let parent = std::sync::Arc::new(Parent(Mutex::new(Vec::new())));
            let line = IrqLine::new(parent.clone(), 0);
            let dev = Arc::new(Dev { line: OnceLock::from(line), st: IrqMutex::new(Pin(false)) });
            // The first drive always writes; get it out of the way.
            drop(dev.st.lock(&dev.line));
            let a = {
                let dev = Arc::clone(&dev);
                thread::spawn(move || {
                    dev.st.lock(&dev.line).0 = true;
                    dev.st.lock(&dev.line).0 = false;
                })
            };
            let b = {
                let dev = Arc::clone(&dev);
                thread::spawn(move || dev.st.lock(&dev.line).0 = false)
            };
            a.join().unwrap();
            b.join().unwrap();
            let end = dev.st.lock(&dev.line).0;
            let writes = parent.0.lock().clone();
            assert_eq!(writes[0], false);
            assert!(writes.windows(2).all(|w| w[0] != w[1]), "a level was written twice running: {writes:?}");
            assert_eq!(writes.last(), Some(&end), "the line ended off the state: {writes:?}");
        });
    }
}
