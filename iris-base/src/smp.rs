//! What several CPU threads share: which CPU this thread is, and how one
//! thread holds another CPU still.
//!
//! A held CPU stops at once and parks at its next batch boundary, outside
//! compiled code and with its executor unlocked. Bit [`HOST_PARK_BIT`] of the
//! CPU's interrupt word is the request: every preamble, compiled ones
//! included, bails on any set bit, so a CPU in a tight compiled loop falls
//! out at once, and the interpreter's preamble then retires nothing more
//! until the boundary. Holding is cold; the running CPU pays one load per
//! batch.
//!
//! [`REQUEST_JIT_REMAP`] rides the same bit but is not a hold: at the boundary
//! the CPU forgets where its JIT's code pages are and runs on
//! ([`World::layout_changed`]). [`REQUEST_JIT_RETIRE`] is the other request:
//! the CPU only has to reach the boundary, which proves it has left whatever
//! compiled code it was in ([`World::retire_code`]).

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use parking_lot::{Condvar, Mutex};

/// Most CPUs one machine runs: two node boards of four (two C-bricks). HEART
/// has slots for four (IRIX's Octane kernel and PROM use two) and a Tezro
/// holds four. Per-CPU tables size to it. The CPU ids it bounds also index the
/// idle parker's `u8` masks, one bit each, so eight is as far as those go.
pub const MAX_CPUS: usize = 8;

/// Bit of `MipsCore::hot.interrupts` asking the CPU to stop: it retires
/// nothing more and parks at its next batch boundary. Bit 63 is the
/// soft-reset request; Cause only takes bits 8..15.
pub const HOST_PARK_BIT: u64 = 1 << 62;

/// HEART's MODE register disables this processor.
pub const HOLD_HEART: u32 = 1 << 0;
/// Another thread needs the machine still ([`World::stop_others`]).
pub const HOLD_WORLD: u32 = 1 << 1;
/// The board holds this processor at a firmware rendezvous until the ones
/// it must follow catch up (the IP35 PROM's presence publication).
pub const HOLD_RENDEZVOUS: u32 = 1 << 2;
/// Not a hold: memory moved, so at its next batch boundary the CPU forgets
/// the addresses it reached its JIT's code pages at. The pages keep their
/// code, which is keyed by the memory it came from.
pub const REQUEST_JIT_REMAP: u32 = 1 << 3;
/// Not a hold: the compile pool is taking a code arena away and has already
/// taken its code off every page. The CPU answers by releasing the request at
/// its next batch boundary, which shows it is outside that code and cannot
/// get back in.
pub const REQUEST_JIT_RETIRE: u32 = 1 << 4;
/// The bits that ask the CPU for something without holding it.
const REQUESTS: u32 = REQUEST_JIT_REMAP | REQUEST_JIT_RETIRE;
/// A device asked for a machine reset, which stops every processor at the
/// request on the board. Released when the machine is at power-on again; a
/// reset leaves other holds, such as [`HOLD_RENDEZVOUS`], to their owners.
pub const HOLD_RESET: u32 = 1 << 5;

const NOT_A_CPU: u8 = u8::MAX;

thread_local! {
    static CURRENT_CPU: Cell<u8> = const { Cell::new(NOT_A_CPU) };
}

/// This thread runs CPU `id`.
pub fn set_current_cpu(id: u8) {
    CURRENT_CPU.with(|c| c.set(id));
}

/// The CPU this thread runs, if it runs one.
pub fn on_cpu_thread() -> Option<usize> {
    match CURRENT_CPU.with(Cell::get) {
        NOT_A_CPU => None,
        id => Some(id as usize),
    }
}

/// The CPU a device sees on the bus. Device and monitor threads count as CPU 0,
/// which is what the single-CPU machine always answered.
pub fn current_cpu() -> usize {
    on_cpu_thread().unwrap_or(0)
}

#[derive(Default)]
struct SlotState {
    /// `HOLD_*` bits. The CPU may run when this is zero.
    holds: u32,
    /// The CPU is not touching guest state, and will not until released.
    parked: bool,
}

/// One CPU's place to wait.
pub struct ParkSlot {
    /// The CPU that parks here; a CPU number is not a slot index.
    cpu: u8,
    word: *const AtomicU64,
    /// A CPU thread exists for this CPU. A stopped CPU counts as parked.
    active: AtomicBool,
    state: Mutex<SlotState>,
    changed: Condvar,
}

// SAFETY: `word` points into the CPU's `MipsCore`, which outlives the slot
// (`MipsCpu::interrupts_ptr`'s contract), and is only used atomically.
unsafe impl Send for ParkSlot {}
unsafe impl Sync for ParkSlot {}

impl ParkSlot {
    /// `word` must outlive the slot.
    pub fn new(cpu: u8, word: *const AtomicU64) -> Self {
        Self { cpu, word, active: AtomicBool::new(false), state: Mutex::new(SlotState::default()), changed: Condvar::new() }
    }

    fn word(&self) -> &AtomicU64 {
        // SAFETY: see `new`.
        unsafe { &*self.word }
    }

    /// Ask the CPU to stop. Returns at once; see [`Self::wait_parked`].
    pub fn hold(&self, why: u32) {
        let mut s = self.state.lock();
        s.holds |= why;
        self.word().fetch_or(HOST_PARK_BIT, Ordering::SeqCst);
        #[cfg(feature = "idle-pause")]
        wake();
    }

    /// Drop one reason to stop, saying whether it was posted. The CPU
    /// continues when no hold is left.
    pub fn release(&self, why: u32) -> bool {
        let mut s = self.state.lock();
        let posted = s.holds & why != 0;
        s.holds &= !why;
        if s.holds == 0 {
            self.word().fetch_and(!HOST_PARK_BIT, Ordering::SeqCst);
        }
        // A parked CPU does not wait on a request; wake it now, not at its next timeout.
        if s.holds & !REQUESTS == 0 {
            self.changed.notify_all();
        }
        posted
    }

    /// Why the CPU is held, for the monitor.
    pub fn holds(&self) -> u32 {
        self.state.lock().holds
    }

    pub fn is_parked(&self) -> bool {
        self.state.lock().parked || !self.active.load(Ordering::SeqCst)
    }

    /// Wait until the CPU has stopped touching guest state.
    pub fn wait_parked(&self) {
        let mut s = self.state.lock();
        while !s.parked && self.active.load(Ordering::SeqCst) {
            self.changed.wait_for(&mut s, Duration::from_millis(1));
        }
    }

    /// Whether the CPU has been through a batch boundary since `request` was
    /// posted, or is where a boundary would put it: parked, or with no thread.
    /// Either way it is outside compiled code, and what it enters next it
    /// looks up afresh.
    pub fn answered(&self, request: u32) -> bool {
        let s = self.state.lock();
        s.holds & request == 0 || s.parked || !self.active.load(Ordering::SeqCst)
    }

    /// A CPU thread is starting or has ended.
    pub fn set_active(&self, on: bool) {
        let _s = self.state.lock();
        self.active.store(on, Ordering::SeqCst);
        self.changed.notify_all();
    }

    /// The CPU thread, with its executor unlocked: wait out the holds, or
    /// until the CPU is stopped. A request is not waited on.
    pub fn park(&self, running: &AtomicBool) {
        let mut s = self.state.lock();
        s.parked = true;
        self.changed.notify_all();
        while s.holds & !REQUESTS != 0 && running.load(Ordering::Relaxed) {
            self.changed.wait_for(&mut s, Duration::from_millis(1));
        }
        s.parked = false;
    }

    /// The caller is blocked outside guest state, as a parked CPU is.
    fn mark_parked(&self, on: bool) {
        let mut s = self.state.lock();
        s.parked = on;
        self.changed.notify_all();
    }
}

/// Every CPU's slot: how one thread gets the machine to itself.
///
/// A CPU belongs to one `World`: two would both hold it with
/// [`HOLD_WORLD`], and either one's release would let it run under the other.
#[derive(Default)]
pub struct World {
    slots: OnceLock<Vec<Arc<ParkSlot>>>,
    leader: Mutex<()>,
}

impl World {
    pub fn new() -> Self {
        Self::default()
    }

    /// The world of one CPU that shares its compile pool with no other. Its
    /// own flushes and its pool's then take turns as a machine's CPUs do.
    pub fn solo(slot: Arc<ParkSlot>) -> Self {
        let world = Self::default();
        world.set_slots(vec![slot]);
        world
    }

    /// The machine's CPUs, once they exist.
    pub fn set_slots(&self, slots: Vec<Arc<ParkSlot>>) {
        let _ = self.slots.set(slots);
    }

    /// Run `f` with every CPU but the caller's parked. Called with no executor
    /// or device lock another CPU could be waiting on. Two CPUs asking at once
    /// take turns: the one waiting its turn counts as parked for the other.
    pub fn stop_others<R>(&self, f: impl FnOnce() -> R) -> R {
        let me = CURRENT_CPU.with(Cell::get);
        let mine = self.slots().iter().find(|s| s.cpu == me);
        if let Some(s) = mine {
            s.mark_parked(true);
        }
        let turn = self.leader.lock();
        if let Some(s) = mine {
            s.mark_parked(false);
        }
        let _hold = self.hold_others(turn);
        f()
    }

    /// For a thread that must not block on another leader, because that leader
    /// may be waiting for this thread (a compile worker, which a CPU leading a
    /// flush joins): every CPU but the caller's parked until the result drops,
    /// or `None` if someone else leads.
    pub fn try_lead(&self) -> Option<WorldHold<'_>> {
        self.leader.try_lock().map(|turn| self.hold_others(turn))
    }

    /// Memory moved under an address: every CPU, the caller's included,
    /// forgets the addresses of its JIT's code pages before it runs guest code
    /// again, and finds each page again through the bus.
    pub fn layout_changed(&self) {
        #[cfg(feature = "jitv2")]
        self.slots().iter().for_each(|s| s.hold(REQUEST_JIT_REMAP));
    }

    /// A code arena's code is off every page: ask every CPU to pass a batch
    /// boundary. [`Self::code_retired`] says when all have.
    pub fn retire_code(&self) {
        self.slots().iter().for_each(|s| s.hold(REQUEST_JIT_RETIRE));
    }

    /// Every CPU has left the code [`Self::retire_code`] was called for.
    pub fn code_retired(&self) -> bool {
        self.slots().iter().all(|s| s.answered(REQUEST_JIT_RETIRE))
    }

    /// A machine reset is due: hold every CPU, the caller's included, until
    /// [`Self::reset_done`]. Returns at once.
    pub fn hold_for_reset(&self) {
        self.slots().iter().for_each(|s| s.hold(HOLD_RESET));
    }

    pub fn reset_done(&self) {
        for s in self.slots() {
            s.release(HOLD_RESET);
        }
    }

    fn slots(&self) -> &[Arc<ParkSlot>] {
        self.slots.get().map_or(&[], |s| s.as_slice())
    }

    fn hold_others<'a>(&'a self, turn: parking_lot::MutexGuard<'a, ()>) -> WorldHold<'a> {
        let hold = WorldHold { world: self, me: CURRENT_CPU.with(Cell::get), _turn: turn };
        hold.others().for_each(|s| s.hold(HOLD_WORLD));
        hold.others().for_each(|s| s.wait_parked());
        hold
    }
}

/// The other CPUs stay parked while this lives.
pub struct WorldHold<'a> {
    world: &'a World,
    me: u8,
    _turn: parking_lot::MutexGuard<'a, ()>,
}

impl WorldHold<'_> {
    fn others(&self) -> impl Iterator<Item = &Arc<ParkSlot>> {
        let me = self.me;
        self.world.slots().iter().filter(move |s| s.cpu != me)
    }
}

impl Drop for WorldHold<'_> {
    fn drop(&mut self) {
        for s in self.others() {
            s.release(HOLD_WORLD);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    /// A CPU thread as far as the slot can tell: it parks when asked.
    fn cpu_thread(slot: Arc<ParkSlot>, word: Arc<AtomicU64>, running: Arc<AtomicBool>, id: u8, work: Arc<AtomicUsize>) -> std::thread::JoinHandle<()> {
        slot.set_active(true);
        std::thread::spawn(move || {
            set_current_cpu(id);
            while running.load(Ordering::Relaxed) {
                if word.load(Ordering::Relaxed) & HOST_PARK_BIT != 0 {
                    slot.park(&running);
                    continue;
                }
                work.fetch_add(1, Ordering::SeqCst);
                std::thread::yield_now();
            }
            slot.set_active(false);
        })
    }

    fn slot(cpu: u8) -> (Arc<ParkSlot>, Arc<AtomicU64>) {
        let word = Arc::new(AtomicU64::new(0));
        (Arc::new(ParkSlot::new(cpu, Arc::as_ptr(&word))), word)
    }

    #[test]
    fn a_thread_that_is_not_a_cpu_reads_as_cpu_zero_but_says_so() {
        std::thread::spawn(|| {
            assert_eq!(on_cpu_thread(), None);
            assert_eq!(current_cpu(), 0);
            set_current_cpu(1);
            assert_eq!(on_cpu_thread(), Some(1));
            assert_eq!(current_cpu(), 1);
        })
        .join()
        .unwrap();
    }

    #[test]
    fn the_cpu_runs_again_only_when_every_hold_is_gone() {
        let (s, word) = slot(0);
        s.hold(HOLD_HEART);
        s.hold(HOLD_WORLD);
        s.release(HOLD_WORLD);
        assert_ne!(word.load(Ordering::SeqCst) & HOST_PARK_BIT, 0);
        s.release(HOLD_HEART);
        assert_eq!(word.load(Ordering::SeqCst) & HOST_PARK_BIT, 0);
    }

    #[test]
    fn holding_leaves_the_interrupt_lines_alone() {
        let (s, word) = slot(0);
        word.store(0x400, Ordering::SeqCst);
        s.hold(HOLD_HEART);
        s.release(HOLD_HEART);
        assert_eq!(word.load(Ordering::SeqCst), 0x400);
    }

    #[test]
    fn a_stopped_cpu_counts_as_parked() {
        let (s, _word) = slot(0);
        s.hold(HOLD_WORLD);
        s.wait_parked();
        assert!(s.is_parked());
    }

    #[test]
    fn stop_others_runs_with_the_other_cpu_still_and_then_lets_it_go() {
        let (s, word) = slot(1);
        let running = Arc::new(AtomicBool::new(true));
        let work = Arc::new(AtomicUsize::new(0));
        let t = cpu_thread(s.clone(), word, running.clone(), 1, work.clone());
        let world = World::new();
        world.set_slots(vec![s]);
        world.stop_others(|| {
            let before = work.load(Ordering::SeqCst);
            std::thread::sleep(Duration::from_millis(20));
            assert_eq!(work.load(Ordering::SeqCst), before, "held CPU kept working");
        });
        let before = work.load(Ordering::SeqCst);
        while work.load(Ordering::SeqCst) == before {
            std::thread::yield_now();
        }
        running.store(false, Ordering::SeqCst);
        t.join().unwrap();
    }

    #[test]
    fn try_lead_refuses_while_another_leads_and_works_after() {
        let world = World::new();
        world.set_slots(vec![]);
        let first = world.try_lead();
        assert!(first.is_some());
        assert!(world.try_lead().is_none());
        drop(first);
        assert!(world.try_lead().is_some());
    }

    /// A remap request sets the park bit but does not hold a parked CPU.
    #[test]
    fn a_layout_change_asks_every_cpu_without_holding_it() {
        let (s, word) = slot(0);
        let world = World::new();
        world.set_slots(vec![s.clone()]);
        world.layout_changed();
        if cfg!(feature = "jitv2") {
            assert_ne!(word.load(Ordering::SeqCst) & HOST_PARK_BIT, 0);
        }
        s.park(&AtomicBool::new(true));
        assert_eq!(s.release(REQUEST_JIT_REMAP), cfg!(feature = "jitv2"));
        assert!(!s.release(REQUEST_JIT_REMAP));
        assert_eq!(word.load(Ordering::SeqCst) & HOST_PARK_BIT, 0);
    }

    /// The request leaves another hold's park bit set.
    #[test]
    fn releasing_the_remap_request_keeps_another_hold() {
        let (s, word) = slot(0);
        s.hold(REQUEST_JIT_REMAP);
        s.hold(HOLD_HEART);
        assert!(s.release(REQUEST_JIT_REMAP));
        assert_ne!(word.load(Ordering::SeqCst) & HOST_PARK_BIT, 0);
    }


    /// A retire request does not park the CPU, and its release is the answer.
    #[test]
    fn a_retire_request_is_answered_by_its_release_and_does_not_park() {
        let (s, word) = slot(0);
        s.set_active(true);
        let world = World::new();
        world.set_slots(vec![s.clone()]);
        world.retire_code();
        assert_ne!(word.load(Ordering::SeqCst) & HOST_PARK_BIT, 0);
        assert!(!world.code_retired(), "a running CPU has not been through a boundary yet");
        // Would wait for ever if the request counted as a hold.
        s.park(&AtomicBool::new(true));
        assert!(s.release(REQUEST_JIT_RETIRE));
        assert!(world.code_retired());
        assert_eq!(word.load(Ordering::SeqCst) & HOST_PARK_BIT, 0);
    }

    /// A parked CPU and a CPU with no thread are outside compiled code.
    #[test]
    fn a_parked_or_stopped_cpu_has_answered_a_retire_request() {
        let (stopped, _w) = slot(0);
        let (parked, _w2) = slot(1);
        parked.set_active(true);
        let world = World::new();
        world.set_slots(vec![stopped.clone(), parked.clone()]);
        world.retire_code();
        assert!(stopped.answered(REQUEST_JIT_RETIRE));
        assert!(!parked.answered(REQUEST_JIT_RETIRE));
        parked.mark_parked(true);
        assert!(world.code_retired());
        // It still takes the request when it runs again.
        parked.mark_parked(false);
        assert!(!world.code_retired());
        assert!(parked.release(REQUEST_JIT_RETIRE));
        assert!(world.code_retired());
    }

    /// A retire request beside a real hold: the hold still parks the CPU.
    #[test]
    fn a_retire_request_keeps_another_hold() {
        let (s, word) = slot(0);
        s.hold(REQUEST_JIT_RETIRE);
        s.hold(HOLD_HEART);
        assert!(s.release(REQUEST_JIT_RETIRE));
        assert_ne!(word.load(Ordering::SeqCst) & HOST_PARK_BIT, 0);
    }

    /// A CPU with its own compile pool is in a world of one, whatever its id.
    /// Its own thread has no one to hold; anyone else holds it.
    #[test]
    fn a_solo_world_holds_its_cpu_for_others_but_not_for_itself() {
        let (s, word) = slot(3);
        let world = Arc::new(World::solo(s.clone()));
        s.set_active(true);
        let mine = {
            let world = world.clone();
            std::thread::spawn(move || {
                set_current_cpu(3);
                // Returns without waiting for itself to park.
                world.stop_others(|| ())
            })
        };
        mine.join().unwrap();
        assert_eq!(word.load(Ordering::SeqCst) & HOST_PARK_BIT, 0);
        s.set_active(false);
        let hold = world.try_lead().expect("nobody leads");
        assert_ne!(word.load(Ordering::SeqCst) & HOST_PARK_BIT, 0, "a non-CPU leader holds the CPU");
        drop(hold);
        assert_eq!(word.load(Ordering::SeqCst) & HOST_PARK_BIT, 0);
    }

    /// Both CPUs want the machine at once, as two CPUs running out of JIT pages
    /// together would. Each waits for the other unless a CPU waiting its turn
    /// counts as parked.
    #[test]
    fn two_cpus_stopping_each_other_take_turns() {
        take_turns(0, 1);
    }

    /// The IP27 numbers its processors 0 and 2, two slots: the caller is found
    /// by its slot, or CPU 2 would wait for itself.
    #[test]
    fn cpus_numbered_apart_find_their_own_slots() {
        take_turns(0, 2);
    }

    fn take_turns(first: u8, second: u8) {
        let (a, wa) = slot(first);
        let (b, wb) = slot(second);
        let world = Arc::new(World::new());
        world.set_slots(vec![a.clone(), b.clone()]);
        let turns = Arc::new(AtomicUsize::new(0));
        let spawn = |id: u8, s: Arc<ParkSlot>, w: Arc<AtomicU64>| {
            let (world, turns) = (world.clone(), turns.clone());
            s.set_active(true);
            std::thread::spawn(move || {
                set_current_cpu(id);
                let running = AtomicBool::new(true);
                for _ in 0..200 {
                    if w.load(Ordering::Relaxed) & HOST_PARK_BIT != 0 {
                        s.park(&running);
                    }
                    world.stop_others(|| turns.fetch_add(1, Ordering::SeqCst));
                }
                // Keep answering until the other is done with us.
                s.set_active(false);
            })
        };
        // Both words outlive both threads: a slot's word must outlive anyone who
        // can hold it, and a thread that finished first is still held by the other.
        let (t0, t1) = (spawn(first, a, wa.clone()), spawn(second, b, wb.clone()));
        t0.join().unwrap();
        t1.join().unwrap();
        drop((wa, wb));
        assert_eq!(turns.load(Ordering::SeqCst), 400);
    }
}

// ── Waking parked CPU threads ───────────────────────────────────────────────

/// The CPU thread while it is parked in `IdleParkState::park` (`cpu::idle_park`), so an
/// interrupt source can wake it at once instead of leaving it to notice on its
/// next slice. One slot per CPU.
pub static PARKER: parking_lot::Mutex<[Option<std::thread::Thread>; MAX_CPUS]> = parking_lot::const_mutex([const { None }; MAX_CPUS]);
/// A bit per CPU, set while its thread is between its last look at the pending
/// word and its sleep. Paired with the writers' order (set the bit, then read
/// this) so a wakeup cannot be lost.
pub static PARKED: AtomicU8 = AtomicU8::new(0);

/// Wake the parked CPU threads. Call after setting a bit in `hot.interrupts`
/// from any thread; one relaxed-cost atomic load when no CPU is parked. Every
/// parked CPU wakes and looks at its own word, so the caller need not say whose
/// bit it set; one that finds nothing sleeps again.
#[inline]
pub fn wake() {
    if PARKED.load(Ordering::SeqCst) != 0 {
        for t in PARKER.lock().iter().flatten() {
            t.unpark();
        }
    }
}

/// Where the CPU was at the end of its last batch, for the unmapped log.
/// The machine's batch hook stores it.
pub static LAST_PC: [AtomicU64; MAX_CPUS] = [const { AtomicU64::new(0) }; MAX_CPUS];
