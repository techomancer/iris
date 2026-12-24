//! A Bedrock processor interface: slot control, pending interrupts, the real-time counter and comparators, the
//! profile timer, error records and graphics flow-control registers. A node has two PIs of two slots (A, B); the
//! board names the populated slots ([`Population`]). Each slot drives IP2..IP6 into its processor's interrupt word
//! under the PI's `out` lock; the inputs are atomics ([`Pi::publish`]).
//!
//! # What is approximated here
//!
//! Every populated slot runs from reset with CPU-enable set, whatever the register later holds (no cold-reset value
//! is known); a store clearing a running slot's enable is stored and logged, not carried out. For an empty slot
//! nothing is delivered and stores that arm it (CPU enable, NMI, a mask, timer enable, error cause) are logged under
//! `bedrock`; no processor model has an NMI entry, so every NMI is logged. The CPU-number register answers the reading
//! processor's slot and interface, and slot A for a reader that is no processor. Linux's public `SGIrules` key at
//! 0x8 is accepted though nothing establishes it maps to the Hub I/O register. The graphics flow-control registers
//! store what software writes and count nothing.
//!
//! Ported from hw/misc/sgi-bedrock-pi.c in jamesbraid/qemu-sgi-origami.

use super::regs::IIO_PROTECT_OVRRD_KEY;
use crate::dev::pi_gfx::{PiGfx, PI_GFX_REGS};
use super::Bedrock;
use crate::clock::Clock;
use crate::hptimer::{Timer, TimerManager};
use parking_lot::Mutex;
use std::sync::{Arc, Weak};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, Ordering::{AcqRel, Acquire, Relaxed, Release, SeqCst}};

pub(super) const RT_MASK: u64 = reg::RT_COUNTER::RC_COUNT::MASK;
pub(super) const ERROR_MASK: u64 = reg::ERR_INT_MASK_A::EIMA_MASK::MASK;
pub(super) const MEMORY_ERROR: u64 = reg::ERR_INT_PEND::MEM_UNC::MASK;
/// Bank 1 bits that reflect another block's level; a pending-modify write
/// cannot change them.
pub(super) const REFLECT: u64 = field_masks!(reg::INT_PEND1; XB_ERROR, LB_ERROR, NI_ERROR, SYSTEM_SHUTDOWN);
/// Nanoseconds per real-time counter tick: the counter runs at 1.25 MHz.
pub(super) const TICK: u64 = 800;
/// The `held` value of a counter whose clock runs.
const RUNNING: u64 = u64::MAX;
/// Length of a PI's register aperture.
pub(super) const SIZE: u64 = reg::RT_COUNTER::OFFSET + reg::RT_COUNTER::WIDTH as u64 / 8;
/// IP2 is Cause bit 10.
const CAUSE_IP2: u32 = 10;
/// The request region the requests and the protection key name.
const REQUEST_REGION: u64 = 0;

use super::regs::pi as reg;
/// The end of the graphics credit registers.
const GRAPHICS_END: u64 = super::regs::windows::GFX_WINDOW::END;

/// The processor slots a board populates, one bit per slot (`interface * 2 + slot`). CPU 0 is PI0/A;
/// others fill PI0/A, PI1/A, PI0/B, PI1/B. A node numbers its processors from
/// [`Self::with_first_cpu`]; other threads are no processor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Population {
    mask: u8,
    /// The machine's number of this node's CPU 0.
    first: u8,
}
impl Default for Population {
    fn default() -> Self {
        Self::SINGLE
    }
}
impl Population {
    /// One processor, in PI0 slot A.
    pub const SINGLE: Self = Self { mask: 0b0001, first: 0 };
    /// Slots named by `mask`. CPU 0 runs in PI0/A, so it must be populated, and
    /// only the four slots exist.
    pub fn new(mask: u8) -> Result<Self, String> {
        if mask & !0b1111 != 0 {
            return Err(format!("processor mask {mask:#x} names a slot outside the node's four"));
        }
        if mask & 1 == 0 {
            return Err(format!("processor mask {mask:#x} leaves PI0 slot A empty, where CPU 0 runs"));
        }
        Ok(Self { mask, first: 0 })
    }
    /// The same slots for a node whose CPU 0 is the machine's CPU `first`.
    pub fn with_first_cpu(self, first: usize) -> Self {
        Self { first: u8::try_from(first).expect("a machine numbers its processors in a byte"), ..self }
    }
    /// The node's own number for the machine's CPU `cpu`, if it is one of
    /// the node's.
    pub fn local(self, cpu: usize) -> Option<usize> {
        cpu.checked_sub(usize::from(self.first)).filter(|&n| n < self.count())
    }
    /// The slot the machine's CPU `cpu` sits in, if it is the node's.
    pub fn slot_of_cpu(self, cpu: usize) -> Option<(u8, usize)> {
        self.local(cpu).and_then(|n| self.slot_of(n))
    }
    /// `count` processors in the board's order: PI0/A, PI1/A, PI0/B, PI1/B.
    pub fn populated_cpus(count: usize) -> Result<Self, String> {
        if !(1..=4).contains(&count) {
            return Err(format!("{count} processors; a node holds 1 to 4"));
        }
        Self::new(ORDER[..count].iter().fold(0, |mask, bit| mask | (1 << bit)))
    }
    /// The slot (interface, 0 = A or 1 = B) CPU `cpu` sits in: the board puts
    /// CPU n in the nth slot of this set in its order.
    pub fn slot_of(self, cpu: usize) -> Option<(u8, usize)> {
        ORDER.iter().filter(|&&bit| self.mask & (1 << bit) != 0).nth(cpu).map(|&bit| (bit / 2, usize::from(bit % 2)))
    }
    pub fn mask(self) -> u8 {
        self.mask
    }
    pub fn count(self) -> usize {
        self.mask.count_ones() as usize
    }
    /// Whether a processor is populated in `slot` (0 = A, 1 = B) of `interface`.
    pub fn populated(self, interface: u8, slot: usize) -> bool {
        self.mask & (1 << (usize::from(interface) * 2 + slot)) != 0
    }
}
/// The board's population order, as slot numbers `interface * 2 + slot`:
/// PI0/A, PI1/A, PI0/B, PI1/B.
const ORDER: [u8; 4] = [0, 2, 1, 3];

/// Bank 0 bit 4 and bank 1 bits 54, 55 and 62: levels other blocks drive, which both PIs reflect,
/// each set under its own lock.
#[derive(Default)]
pub(super) struct Levels([AtomicU64; 2]);
impl Levels {
    pub(super) const UART: (usize, u32) = (0, reg::INT_PEND0::UART_UCNTRL::SHIFT);
    pub(super) const XB_ERROR: (usize, u32) = (1, reg::INT_PEND1::XB_ERROR::SHIFT);
    pub(super) const LB_ERROR: (usize, u32) = (1, reg::INT_PEND1::LB_ERROR::SHIFT);
    pub(super) const NI_ERROR: (usize, u32) = (1, reg::INT_PEND1::NI_ERROR::SHIFT);
    /// Drive `(bank, bit)` to `level`. Whether the bit changed.
    pub(super) fn set(&self, (bank, bit): (usize, u32), level: bool) -> bool {
        let mask = 1u64 << bit;
        let before = if level {
            self.0[bank].fetch_or(mask, SeqCst)
        } else {
            self.0[bank].fetch_and(!mask, SeqCst)
        };
        (before & mask != 0) != level
    }
    fn bank(&self, bank: usize) -> u64 {
        self.0[bank].load(SeqCst)
    }
    /// Both banks, for a snapshot.
    pub(super) fn words(&self) -> [u64; 2] {
        [self.bank(0), self.bank(1)]
    }
    /// Put back what [`Self::words`] gave; the PIs publish later.
    pub(super) fn restore(&self, words: [u64; 2]) {
        for (bank, w) in self.0.iter().zip(words) {
            bank.store(w, SeqCst);
        }
    }
}

/// The comparators and the machine times they next match.
struct Comparators {
    rt_compare: [u64; 2],
    profile_compare: u64,
    due: [u64; 3],
}

/// The doublewords of the stored-word registers, from offset 0.
const STORED: usize = reg::ERR_INJECT::OFFSET as usize / 8;

pub(super) struct Pi {
    interface: u8,
    processors: Population,
    pending: [AtomicU64; 2],
    /// Each slot's bank 0 and bank 1 masks: 0xa8 and 0xb0 for A, 0xb8 and
    /// 0xc0 for B.
    mask: [[AtomicU64; 2]; 2],
    /// Requests A and B and their enable, which make bank 0 bits 5 and 6.
    request: [AtomicU64; 2],
    request_enable: AtomicU64,
    /// The regions an inbound interrupt packet may come from (0x10).
    region: AtomicU64,
    rt_status: [AtomicU64; 2],
    rt_enable: [AtomicU64; 2],
    profile_status: [AtomicU64; 2],
    profile_enable: [AtomicU64; 2],
    error_summary: AtomicU64,
    error_cause: [AtomicU64; 2],
    /// Each slot's processor's interrupt word, null for an empty slot.
    words: [AtomicPtr<AtomicU64>; 2],
    /// The machine's parking, which a raised line wakes the processors through.
    parking: std::sync::OnceLock<Arc<crate::cpu::smp::Parking>>,
    /// Each slot's IP2..IP6 as last written, held across an input change and its publish so levels
    /// arrive in order.
    out: Mutex<[u64; 2]>,
    /// The machine tick (time / `TICK`) at which the counter read zero, modulo 2^64: the counter
    /// is 55 bits, too wide for a nanosecond origin.
    origin: AtomicU64,
    /// The latest clock reading `count` has used: processors on different sockets read the machine
    /// clock (host TSC) a few hundred ns apart, but the counter never goes back.
    seen: AtomicU64,
    /// The count while the counter's clock is stopped, else `RUNNING`.
    held: AtomicU64,
    timer: Mutex<Comparators>,
    /// The two real-time comparators, then the profile one.
    timers: [Timer; 3],
    running: AtomicBool,
    /// The registers that only hold what was stored, by offset / 8. Plain
    /// atomics, as hardware has no lock there: a store is one doubleword,
    /// and a read-modify-write register uses an atomic update.
    stored: [AtomicU64; STORED],
    credit_mode: AtomicU64,
    /// The graphics flow-control registers.
    state: Mutex<PiGfx>,
}

impl Pi {
    pub(super) fn new(interface: u8, processors: Population, now: u64, tm: &Arc<TimerManager>, chip: &Weak<Bedrock>) -> Self {
        let pi = Self {
            interface,
            processors,
            pending: Default::default(),
            mask: Default::default(),
            request: Default::default(),
            request_enable: AtomicU64::new(0),
            region: AtomicU64::new(reg::IO_PROTECT::RESET),
            rt_status: Default::default(),
            rt_enable: Default::default(),
            profile_status: Default::default(),
            profile_enable: Default::default(),
            error_summary: AtomicU64::new(0),
            error_cause: Default::default(),
            words: Default::default(),
            parking: std::sync::OnceLock::new(),
            out: Mutex::new([0; 2]),
            origin: AtomicU64::new(now / TICK),
            seen: AtomicU64::new(0),
            held: AtomicU64::new(RUNNING),
            timer: Mutex::new(Comparators { rt_compare: [0; 2], profile_compare: 0, due: [0; 3] }),
            timers: [0, 1, 2].map(|kind| {
                Timer::new(tm, chip, move |c: &Bedrock, due| c.pi[usize::from(interface)].expire(kind, due, c.clock.now(), &c.levels))
            }),
            running: AtomicBool::new(false),
            stored: std::array::from_fn(|i| {
                AtomicU64::new(match i as u64 * 8 {
                    reg::CPU_PROTECT::OFFSET => reg::CPU_PROTECT::RESET,
                    reg::REGION_PRESENT::OFFSET => reg::REGION_PRESENT::RESET,
                    _ => 0,
                })
            }),
            credit_mode: AtomicU64::new(0),
            state: Mutex::new(PiGfx::default()),
        };
        for slot in 0..2 {
            pi.stored[reg::CPU_ENABLE_A::OFFSET as usize / 8 + slot].store(u64::from(pi.started(slot)), Release);
        }
        pi.arm_all(&mut pi.timer.lock(), now);
        pi
    }

    pub(super) fn state_locked(&self) -> bool {
        self.state.is_locked()
    }
    pub(super) fn timer_locked(&self) -> bool {
        self.timer.is_locked()
    }
    pub(super) fn out_locked(&self) -> bool {
        self.out.is_locked()
    }
    /// Where slot `slot`'s IP2..IP6 go, or nowhere for a null `word`. Taken under `out`,
    /// so a clear waits out a publish already writing the old word.
    pub(super) fn set_word(&self, slot: usize, word: *const AtomicU64, parking: Option<&Arc<crate::cpu::smp::Parking>>) {
        if let Some(p) = parking {
            let _ = self.parking.set(p.clone());
        }
        let mut out = self.out.lock();
        self.words[slot].store(word as *mut AtomicU64, SeqCst);
        // SAFETY: `Bedrock::set_cpu_interrupts`'s contract: a word given here
        // lives until it is cleared, and this runs before that clear returns.
        out[slot] = unsafe { word.as_ref() }.map_or(0, |w| (w.load(SeqCst) >> CAUSE_IP2) & 0x1f);
    }

    /// The cached-alias size code the interface holds, kept across reset.
    pub(super) fn cached_alias(&self) -> u64 {
        self.stored[reg::CALIAS_SIZE::OFFSET as usize / 8].load(Acquire)
    }

    /// Whether a processor sits in `slot` of this interface.
    fn started(&self, slot: usize) -> bool {
        self.processors.populated(self.interface, slot)
    }

    /// Report an access to a register the model does not implement.
    pub(super) fn note(&self, off: u64, write: bool) {
        crate::dlog!(crate::devlog::LogModule::Bedrock,
            "Bedrock PI{} unsupported {} at {off:#x}", self.interface,
            if write { "write" } else { "read" });
    }

    /// Log a store to slot `slot` this interface does not carry out.
    fn refuse(&self, what: &str, slot: usize) {
        crate::dlog!(crate::devlog::LogModule::Bedrock,
            "Bedrock PI{} slot {}: not carried out: {what}", self.interface, if slot == 0 { 'A' } else { 'B' });
    }

    fn pending0(&self, levels: &Levels) -> u64 {
        let enable = self.request_enable.load(SeqCst);
        self.pending[0].load(SeqCst)
            | levels.bank(0)
            | u64::from(self.request[0].load(SeqCst) & enable != 0) << reg::INT_PEND0::OR_CC_PEND_A::SHIFT
            | u64::from(self.request[1].load(SeqCst) & enable != 0) << reg::INT_PEND0::OR_CC_PEND_B::SHIFT
    }
    fn pending1(&self, levels: &Levels) -> u64 {
        (self.pending[1].load(SeqCst) & !REFLECT) | levels.bank(1)
    }

    /// Slot `slot`'s IP2..IP6, bit 0 being IP2.
    fn outputs(&self, slot: usize, levels: &Levels) -> u64 {
        u64::from(self.pending0(levels) & self.mask[slot][0].load(SeqCst) != 0)
            | u64::from(self.pending1(levels) & self.mask[slot][1].load(SeqCst) != 0) << 1
            | (self.rt_status[slot].load(SeqCst) & self.rt_enable[slot].load(SeqCst)) << 2
            | (self.profile_status[slot].load(SeqCst) & self.profile_enable[slot].load(SeqCst)) << 3
            | u64::from(self.error_summary.load(SeqCst) & self.error_cause[slot].load(SeqCst) != 0) << 4
    }

    /// Bring each processor's IP2..IP6 to what the registers say, after a
    /// change outside the PI: a reflected level or a new word.
    pub(super) fn publish(&self, levels: &Levels) {
        self.drive(&mut self.out.lock(), levels);
    }

    /// Write each slot's IP2..IP6 where they differ from the last write, with `out` held; only the
    /// PI writes Cause 10-14. Every input but the reflected levels changes under `out`, so no level
    /// rises that the registers never raised.
    fn drive(&self, out: &mut [u64; 2], levels: &Levels) {
        for (slot, have) in out.iter_mut().enumerate() {
            let p = self.words[slot].load(Acquire);
            if p.is_null() {
                continue;
            }
            // SAFETY: `Bedrock::set_cpu_interrupts`'s contract; the pointer was loaded under `out`, which
            // `Bedrock::clear_cpu_interrupts` also takes, so the word outlives this write.
            let word = unsafe { &*p };
            let want = self.outputs(slot, levels);
            #[cfg(test)]
            tests::sampled(want);
            let (set, clear) = (want & !*have, *have & !want);
            *have = want;
            if set != 0 {
                word.fetch_or(set << CAUSE_IP2, SeqCst);
                #[cfg(feature = "idle-pause")]
                if let Some(p) = self.parking.get() {
                    p.wake();
                }
            }
            if clear != 0 {
                word.fetch_and(!(clear << CAUSE_IP2), SeqCst);
            }
        }
    }

    /// Set or clear one pending bit as a pending-modify store does: bit 8 sets, bit 6 picks the
    /// bank, bits 5:0 the bit.
    fn modify(&self, value: u64) {
        use reg::INT_PEND_MOD as m;
        let bank = ((value & m::IPM_REG_SELECT::MASK) >> m::IPM_REG_SELECT::SHIFT) as usize;
        let mask = 1u64 << (value & m::IPM_BIT_SELECT::MASK);
        if bank == 1 && mask & REFLECT != 0 {
            return;
        }
        if value & crate::sn::MODIFY_SET != 0 {
            self.pending[bank].fetch_or(mask, SeqCst);
        } else {
            self.pending[bank].fetch_and(!mask, SeqCst);
        }
    }

    /// An interrupt packet from region `region` to pending-modify; refused (false) unless the
    /// region may send one.
    pub(super) fn io_modify(&self, value: u64, region: u8, levels: &Levels) -> bool {
        if region >= 64 || self.region.load(SeqCst) & (1 << region) == 0 {
            self.note(reg::INT_PEND_MOD::OFFSET, true);
            return false;
        }
        let mut out = self.out.lock();
        self.modify(value);
        self.drive(&mut out, levels);
        true
    }

    fn since(&self, now: u64) -> u64 {
        match self.held.load(Acquire) {
            RUNNING => (now / TICK).wrapping_sub(self.origin.load(Relaxed)),
            held => held,
        }
    }

    /// The origin is read before the clock, so a store that moves it is never read against a stale clock.
    pub(super) fn count(&self, clock: &Clock) -> u64 {
        let held = self.held.load(Acquire);
        if held != RUNNING {
            return held;
        }
        let origin = self.origin.load(Acquire);
        let now = clock.now();
        let now = self.seen.fetch_max(now, Relaxed).max(now);
        (now / TICK).wrapping_sub(origin) & RT_MASK
    }

    fn arm_rt(&self, t: &mut Comparators, slot: usize, now: u64) {
        if self.held.load(Acquire) != RUNNING {
            t.due[slot] = u64::MAX;
            return;
        }
        let ticks = (t.rt_compare[slot].wrapping_sub(self.since(now)).wrapping_sub(1) & RT_MASK) + 1;
        t.due[slot] = (now / TICK).saturating_add(ticks).saturating_mul(TICK);
    }
    fn arm_profile(&self, t: &mut Comparators, now: u64) {
        if self.held.load(Acquire) != RUNNING {
            t.due[2] = u64::MAX;
            return;
        }
        let ticks = (t.profile_compare as u32).wrapping_sub(self.since(now) as u32);
        let ticks = if ticks == 0 { 1u64 << 32 } else { u64::from(ticks) };
        t.due[2] = (now / TICK).saturating_add(ticks).saturating_mul(TICK);
    }
    fn arm_all(&self, t: &mut Comparators, now: u64) {
        self.arm_rt(t, 0, now);
        self.arm_rt(t, 1, now);
        self.arm_profile(t, now);
    }

    /// Give each timer its comparator's match. Under the lock `t` is read under.
    fn schedule(&self, t: &Comparators) {
        for (timer, due) in self.timers.iter().zip(t.due) {
            timer.set_due((due != u64::MAX).then_some(due));
        }
    }

    /// Comparator `kind` matched: latch it and arm its next match.
    fn matched(&self, t: &mut Comparators, kind: usize, now: u64) {
        if kind < 2 {
            self.rt_status[kind].store(1, SeqCst);
            let _cpu = (usize::from(self.interface) * 2 + kind) & 3;
            crate::pf_level!(crate::perfetto::events::PI_RT_TICK_LEVEL[_cpu], crate::perfetto::events::PI_RT_TICK[_cpu], true);
            self.arm_rt(t, kind, now);
        } else {
            self.profile_status.iter().for_each(|s| s.store(1, SeqCst));
            self.arm_profile(t, now);
        }
    }

    /// A comparator's timer fired for `due`; a fire after the deadline moved does nothing.
    pub(super) fn expire(&self, kind: usize, due: u64, now: u64, levels: &Levels) {
        let mut out = self.out.lock();
        let mut t = self.timer.lock();
        if t.due[kind] != due {
            return;
        }
        self.matched(&mut t, kind, now);
        self.schedule(&t);
        drop(t);
        self.drive(&mut out, levels);
    }

    /// Run the counter's clock or stop it, as of `now` so that every counter stopped or restarted
    /// together changes on the same tick. A stopped counter holds its count and matches nothing.
    pub(super) fn set_clock(&self, runs: bool, now: u64, levels: &Levels) {
        let mut out = self.out.lock();
        let mut t = self.timer.lock();
        let held = self.held.load(Acquire);
        if !runs && held == RUNNING {
            // A match already due still happened; the count never steps back below a reading given.
            for kind in 0..3 {
                if t.due[kind] <= now {
                    self.matched(&mut t, kind, now);
                }
            }
            let at = now.max(self.seen.load(Relaxed));
            self.held.store((at / TICK).wrapping_sub(self.origin.load(Acquire)) & RT_MASK, Release);
            t.due = [u64::MAX; 3];
        } else if runs && held != RUNNING {
            self.origin.store((now / TICK).wrapping_sub(held), Release);
            self.seen.store(0, Relaxed);
            self.held.store(RUNNING, Release);
            self.arm_all(&mut t, now);
        } else {
            return;
        }
        self.schedule(&t);
        drop(t);
        self.drive(&mut out, levels);
    }

    pub(super) fn start(&self) {
        self.running.store(true, SeqCst);
        self.timers.iter().for_each(Timer::start);
    }

    /// The machine stopped; its clock holds the counter, and `start` arms the deadlines again.
    pub(super) fn stop(&self) {
        self.running.store(false, SeqCst);
        self.timers.iter().for_each(Timer::stop);
    }

    pub(super) fn is_running(&self) -> bool {
        self.running.load(SeqCst)
    }

    /// The CPU-number register: the reader's slot in bit 0 and this interface in bit 1; slot A for
    /// a non-processor.
    fn cpu_number(&self) -> u64 {
        let slot = crate::cpu::smp::on_cpu_thread()
            .and_then(|cpu| self.processors.slot_of_cpu(cpu))
            .filter(|&(interface, _)| interface == self.interface)
            .map_or(0, |(_, slot)| slot as u64);
        slot | u64::from(self.interface) << reg::CPU_NUM::CN_PI_ID::SHIFT
    }

    /// A doubleword read at `off`, or `None` for a register the model does not have.
    pub(super) fn read(&self, off: u64, clock: &Clock, levels: &Levels) -> Option<u64> {
        let value = match off {
            reg::CPU_NUM::OFFSET => self.cpu_number(),
            reg::CPU_PRESENT_A::OFFSET => u64::from(self.started(0)),
            reg::CPU_PRESENT_B::OFFSET => u64::from(self.started(1)),
            reg::IO_PROTECT::OFFSET => self.region.load(SeqCst),
            reg::INT_PEND0::OFFSET => self.pending0(levels),
            reg::INT_PEND1::OFFSET => self.pending1(levels),
            reg::INT_MASK0_A::OFFSET | reg::INT_MASK1_A::OFFSET | reg::INT_MASK0_B::OFFSET | reg::INT_MASK1_B::OFFSET => {
                let n = (off - reg::INT_MASK0_A::OFFSET) as usize / 8;
                self.mask[n / 2][n % 2].load(SeqCst)
            }
            reg::CC_PEND_SET_A::OFFSET | reg::CC_PEND_CLR_A::OFFSET => self.request[0].load(SeqCst),
            reg::CC_PEND_SET_B::OFFSET | reg::CC_PEND_CLR_B::OFFSET => self.request[1].load(SeqCst),
            reg::CC_MASK::OFFSET => self.request_enable.load(SeqCst),
            reg::RT_COMPARE_A::OFFSET | reg::RT_COMPARE_B::OFFSET => self.timer.lock().rt_compare[((off - reg::RT_COMPARE_A::OFFSET) / 8) as usize],
            reg::PROFILE_COMPARE::OFFSET => self.timer.lock().profile_compare,
            reg::RT_INT_PEND_A::OFFSET | reg::RT_INT_PEND_B::OFFSET => self.rt_status[((off - reg::RT_INT_PEND_A::OFFSET) / 8) as usize].load(SeqCst),
            reg::PROF_INT_PEND_A::OFFSET | reg::PROF_INT_PEND_B::OFFSET => {
                self.profile_status[((off - reg::PROF_INT_PEND_A::OFFSET) / 8) as usize].load(SeqCst)
            }
            reg::RT_INT_EN_A::OFFSET | reg::RT_INT_EN_B::OFFSET => self.rt_enable[((off - reg::RT_INT_EN_A::OFFSET) / 8) as usize].load(SeqCst),
            reg::PROF_INT_EN_A::OFFSET | reg::PROF_INT_EN_B::OFFSET => self.profile_enable[((off - reg::PROF_INT_EN_A::OFFSET) / 8) as usize].load(SeqCst),
            reg::ERR_INT_PEND::OFFSET | reg::ERR_INT_PEND_WR::OFFSET => self.error_summary.load(SeqCst),
            reg::ERR_INT_MASK_A::OFFSET | reg::ERR_INT_MASK_B::OFFSET => self.error_cause[((off - reg::ERR_INT_MASK_A::OFFSET) / 8) as usize].load(SeqCst),
            reg::RT_COUNTER::OFFSET => self.count(clock),
            reg::GFX_PAGE_A::OFFSET..GRAPHICS_END if off % 8 == 0 => {
                let n = ((off - reg::GFX_PAGE_A::OFFSET) / 8) as u32;
                debug_assert!(n < PI_GFX_REGS);
                self.state.lock().read(n)
            }
            reg::GFX_CREDIT_MODE::OFFSET => self.credit_mode.load(Acquire),
            reg::ERR_STATUS0_A_CLR::OFFSET | reg::ERR_STATUS1_A_CLR::OFFSET | reg::ERR_STATUS0_B_CLR::OFFSET | reg::ERR_STATUS1_B_CLR::OFFSET => {
                self.stored[(off - reg::PROT_OVERRIDE::OFFSET) as usize / 8].load(Acquire)
            }
            _ if stored(off) => self.stored[off as usize / 8].load(Acquire),
            _ => {
                self.note(off, false);
                return None;
            }
        };
        Some(value)
    }

    pub(super) fn write(&self, off: u64, value: u64, clock: &Clock, levels: &Levels) {
        match off {
            reg::GFX_PAGE_A::OFFSET..GRAPHICS_END if off % 8 == 0 => {
                let n = ((off - reg::GFX_PAGE_A::OFFSET) / 8) as u32;
                debug_assert!(n < PI_GFX_REGS);
                self.state.lock().write(n, value);
            }
            reg::GFX_CREDIT_MODE::OFFSET => {
                self.credit_mode.store(value & reg::GFX_CREDIT_MODE::GCM_TRANS_MODE::MASK, Release);
            }
            // Nothing that `outputs` reads changes: no `out`, no publish.
            _ if stored_write(off) => self.write_stored(off, value),
            _ => {
                let mut out = self.out.lock();
                self.store(off, value, clock);
                self.drive(&mut out, levels);
            }
        }
    }

    /// Any other store, with `out` held.
    fn store(&self, off: u64, value: u64, clock: &Clock) {
        let index = |base: u64| ((off - base) / 8) as usize;
        match off {
            reg::IO_PROTECT::OFFSET => self.region.store(value, SeqCst),
            reg::INT_MASK0_A::OFFSET | reg::INT_MASK1_A::OFFSET | reg::INT_MASK0_B::OFFSET | reg::INT_MASK1_B::OFFSET => {
                let n = index(reg::INT_MASK0_A::OFFSET);
                self.mask[n / 2][n % 2].store(value, SeqCst);
                if value != 0 && !self.started(n / 2) {
                    self.refuse("interrupt mask for an empty slot", n / 2);
                }
            }
            reg::INT_PEND_MOD::OFFSET | reg::INT_PEND_MOD_ALIAS::OFFSET => self.modify(value),
            reg::CC_PEND_SET_A::OFFSET | reg::CC_PEND_SET_B::OFFSET => {
                self.request[index(reg::CC_PEND_SET_A::OFFSET)].fetch_or(1 << REQUEST_REGION, SeqCst);
            }
            reg::CC_PEND_CLR_A::OFFSET | reg::CC_PEND_CLR_B::OFFSET => {
                self.request[index(reg::CC_PEND_CLR_A::OFFSET)].fetch_and(!value, SeqCst);
            }
            reg::CC_MASK::OFFSET => self.request_enable.store(value, SeqCst),
            reg::RT_INT_PEND_A::OFFSET | reg::RT_INT_PEND_B::OFFSET => {
                let slot = index(reg::RT_INT_PEND_A::OFFSET);
                self.rt_status[slot].store(0, SeqCst);
                let _cpu = (usize::from(self.interface) * 2 + slot) & 3;
                crate::pf_level!(crate::perfetto::events::PI_RT_TICK_LEVEL[_cpu], crate::perfetto::events::PI_RT_TICK[_cpu], false);
            }
            reg::PROF_INT_PEND_A::OFFSET | reg::PROF_INT_PEND_B::OFFSET => self.profile_status[index(reg::PROF_INT_PEND_A::OFFSET)].store(0, SeqCst),
            reg::RT_INT_EN_A::OFFSET | reg::RT_INT_EN_B::OFFSET | reg::PROF_INT_EN_A::OFFSET | reg::PROF_INT_EN_B::OFFSET => {
                let rt = matches!(off, reg::RT_INT_EN_A::OFFSET | reg::RT_INT_EN_B::OFFSET);
                let slot = index(if rt { reg::RT_INT_EN_A::OFFSET } else { reg::PROF_INT_EN_A::OFFSET });
                if rt { &self.rt_enable[slot] } else { &self.profile_enable[slot] }.store(value & reg::RT_INT_EN_A::RIEA_RTC_INT_EN::MASK, SeqCst);
                if value & 1 != 0 && !self.started(slot) {
                    self.refuse("timer enable for an empty slot", slot);
                }
            }
            reg::ERR_INT_PEND_WR::OFFSET => {
                // Software sets every bit but the memory error, which only MD sets.
                let mut summary = self.error_summary.load(SeqCst);
                while let Err(now) = self.error_summary.compare_exchange_weak(
                    summary, (summary & MEMORY_ERROR) | (value & ERROR_MASK & !MEMORY_ERROR), SeqCst, SeqCst,
                ) {
                    summary = now;
                }
            }
            reg::ERR_INT_PEND::OFFSET => {
                self.error_summary.fetch_and(!(value & ERROR_MASK), SeqCst);
            }
            reg::ERR_INT_MASK_A::OFFSET | reg::ERR_INT_MASK_B::OFFSET => {
                let slot = index(reg::ERR_INT_MASK_A::OFFSET);
                self.error_cause[slot].store(value & ERROR_MASK, SeqCst);
                if value & ERROR_MASK != 0 && !self.started(slot) {
                    self.refuse("error cause for an empty slot", slot);
                }
            }
            reg::RT_COMPARE_A::OFFSET | reg::RT_COMPARE_B::OFFSET | reg::PROFILE_COMPARE::OFFSET | reg::RT_COUNTER::OFFSET => {
                let now = clock.now();
                let mut t = self.timer.lock();
                // A match whose timer has not fired yet still happened before this store.
                for kind in 0..3 {
                    if t.due[kind] <= now {
                        self.matched(&mut t, kind, now);
                    }
                }
                match off {
                    reg::RT_COMPARE_A::OFFSET | reg::RT_COMPARE_B::OFFSET => {
                        let slot = index(reg::RT_COMPARE_A::OFFSET);
                        t.rt_compare[slot] = value & RT_MASK;
                        self.arm_rt(&mut t, slot, now);
                        // The match is on equality, so a store of the counter's own value matches now.
                        if self.held.load(Acquire) == RUNNING && t.rt_compare[slot] == self.since(now) & RT_MASK {
                            self.matched(&mut t, slot, now);
                        }
                    }
                    reg::PROFILE_COMPARE::OFFSET => {
                        t.profile_compare = value & reg::PROFILE_COMPARE::PC_PROFILE_COMPARE::MASK;
                        self.arm_profile(&mut t, now);
                    }
                    _ => {
                        let count = value & RT_MASK;
                        self.origin.store((now / TICK).wrapping_sub(count), Release);
                        self.seen.store(0, Relaxed);
                        if self.held.load(Acquire) != RUNNING {
                            self.held.store(count, Release);
                        }
                        self.arm_all(&mut t, now);
                    }
                }
                self.schedule(&t);
            }
            _ => self.write_stored(off, value),
        }
    }

    /// The stores that only change a stored word.
    fn write_stored(&self, off: u64, value: u64) {
        let w = |at: u64, v: u64| self.stored[at as usize / 8].store(v, Release);
        match off {
            reg::CPU_PROTECT::OFFSET | reg::REGION_PRESENT::OFFSET | reg::SPURIOUS_HDR_0::OFFSET | reg::SPURIOUS_HDR_1::OFFSET => w(off, value),
            reg::PROT_OVERRIDE::OFFSET => {
                if value == IIO_PROTECT_OVRRD_KEY {
                    self.stored[0].fetch_or(1 << REQUEST_REGION, AcqRel);
                }
            }
            reg::CALIAS_SIZE::OFFSET => w(off, value & reg::CALIAS_SIZE::CS_CALIAS_SIZE::MASK),
            reg::MAX_CRB_TIMEOUT::OFFSET => w(off, value & reg::MAX_CRB_TIMEOUT::MCT_MAX_TIMEOUT::MASK),
            reg::CRB_SCALE_FACTOR::OFFSET => w(off, value & reg::CRB_SCALE_FACTOR::CS_SFACTOR::MASK),
            reg::CPU_ENABLE_A::OFFSET | reg::CPU_ENABLE_B::OFFSET => {
                let slot = ((off - reg::CPU_ENABLE_A::OFFSET) / 8) as usize;
                w(off, value & reg::CPU_ENABLE_A::CEA_CPU_ENABLE::MASK);
                if value & 1 != 0 && !self.started(slot) {
                    self.refuse("CPU enable for an empty slot", slot);
                } else if value & 1 == 0 && self.started(slot) {
                    self.refuse("CPU disable; the processor keeps running", slot);
                }
            }
            reg::NMI_A::OFFSET | reg::NMI_B::OFFSET => {
                if value & 1 != 0 {
                    self.refuse("NMI; no processor model takes one", ((off - reg::NMI_A::OFFSET) / 8) as usize);
                } else {
                    self.note(off, true);
                }
            }
            reg::INT_PEND1_REMAP::OFFSET => {
                let stored = value & field_masks!(reg::INT_PEND1_REMAP; IPR_ERROR_FORWARD, IPR_REMAP);
                w(off, stored);
                if stored != 0 {
                    self.note(off, true);
                }
            }
            reg::ERR_STACK_ADDR_A::OFFSET | reg::ERR_STACK_ADDR_B::OFFSET => w(off, value & reg::ERR_STACK_ADDR_A::ESAA_ADDR::MASK),
            reg::ERR_STACK_SIZE::OFFSET => {
                let stored = value & reg::ERR_STACK_SIZE::ESS_SIZE::MASK;
                w(off, stored);
                if stored != 0 {
                    self.note(off, true);
                }
            }
            reg::ERR_STATUS0_A_CLR::OFFSET | reg::ERR_STATUS1_A_CLR::OFFSET | reg::ERR_STATUS0_B_CLR::OFFSET | reg::ERR_STATUS1_B_CLR::OFFSET => {
                let slot = usize::from(off >= reg::ERR_STATUS0_B::OFFSET);
                let pair = (reg::ERR_STATUS0_B::OFFSET - reg::ERR_STATUS0_A::OFFSET) as usize / 8;
                self.stored[reg::ERR_STATUS0_A::OFFSET as usize / 8 + slot * pair].store(0, Release);
                self.stored[reg::ERR_STATUS1_A::OFFSET as usize / 8 + slot * pair].store(0, Release);
            }
            reg::SYSAD_ERRCHK_EN::OFFSET => w(
                off,
                value & field_masks!(
                    reg::SYSAD_ERRCHK_EN; SEE_QUAL_CHK_EN, SEE_STATE_CHK_EN, SEE_CMDP_CHK_EN, SEE_SADP_CHK_EN, SEE_QUAL_GEN_EN,
                    SEE_ECC_GEN_EN
                ),
            ),
            reg::SPOOL_MASK::OFFSET => w(
                off,
                value & field_masks!(
                    reg::SPOOL_MASK; SM_NACK_OFLOW_ERR, SM_POISON_ERR, SM_TIMEOUT_ERR, SM_DIR_ERR, SM_UNCACHED_ERR,
                    SM_ACCESS_ERR
                ),
            ),
            reg::NACK_CNT_A::OFFSET | reg::NACK_CNT_B::OFFSET => {
                w(off, value & field_masks!(reg::NACK_CNT_A; NCA_CNT_EN, NCA_NACK_CNT))
            }
            reg::NACK_CMP::OFFSET => w(off, value & reg::NACK_CMP::NC_NACK_CMP::MASK),
            _ => self.note(off, true),
        }
    }

    /// The PI block's local reset at `now`: retained controls and captures survive; inputs, timers,
    /// counter and graphics start over.
    pub(super) fn power_on(&self, now: u64, levels: &Levels) {
        let mut out = self.out.lock();
        *self.state.lock() = PiGfx::default();
        self.credit_mode.store(0, Release);
        let kept = [
            reg::CPU_PROTECT::OFFSET,
            reg::REGION_PRESENT::OFFSET,
            reg::CALIAS_SIZE::OFFSET,
            reg::CPU_ENABLE_A::OFFSET,
            reg::CPU_ENABLE_B::OFFSET,
            reg::ERR_STACK_ADDR_A::OFFSET,
            reg::ERR_STACK_ADDR_B::OFFSET,
            reg::ERR_STACK_SIZE::OFFSET,
            reg::ERR_STATUS0_A::OFFSET,
            reg::ERR_STATUS1_A::OFFSET,
            reg::ERR_STATUS0_B::OFFSET,
            reg::ERR_STATUS1_B::OFFSET,
            reg::SPURIOUS_HDR_0::OFFSET,
            reg::SPURIOUS_HDR_1::OFFSET,
        ];
        for (i, word) in self.stored.iter().enumerate() {
            if !kept.contains(&(i as u64 * 8)) {
                word.store(0, Release);
            }
        }
        for bank in &self.pending {
            bank.store(0, SeqCst);
        }
        for a in self.mask.iter().flatten().chain(&self.request).chain([&self.request_enable])
            .chain(&self.rt_status).chain(&self.rt_enable).chain(&self.profile_status)
            .chain(&self.profile_enable).chain(&self.error_cause)
        {
            a.store(0, SeqCst);
        }
        let mut t = self.timer.lock();
        t.rt_compare = [0; 2];
        t.profile_compare = 0;
        self.origin.store(now / TICK, Release);
        self.seen.store(0, Relaxed);
        self.held.store(RUNNING, Release);
        self.arm_all(&mut t, now);
        self.schedule(&t);
        self.drive(&mut out, levels);
    }
}

fn words<const N: usize>(a: &[AtomicU64; N]) -> [u64; N] {
    std::array::from_fn(|i| a[i].load(SeqCst))
}
fn store_words<const N: usize>(a: &[AtomicU64; N], w: [u64; N]) {
    for (a, w) in a.iter().zip(w) {
        a.store(w, SeqCst);
    }
}

impl Pi {
    /// Bring each processor's IP2..IP6 to the loaded registers: what the word holds now is taken
    /// as the last write, so the publish sets and clears whatever differs.
    pub(super) fn resync(&self, levels: &Levels) {
        let mut out = self.out.lock();
        for (slot, have) in out.iter_mut().enumerate() {
            // SAFETY: `Bedrock::set_cpu_interrupts`'s contract, under `out` as in `drive`.
            *have = unsafe { self.words[slot].load(Acquire).as_ref() }.map_or(0, |w| (w.load(SeqCst) >> CAUSE_IP2) & 0x1f);
        }
        self.drive(&mut out, levels);
    }
}

/// Every register, the counter's origin, clamp and hold, and the comparators' deadlines, which are
/// machine clock readings: a load runs with the machine stopped and its clock back at the saved
/// reading, so the timers are given the saved deadlines and arm at the next start. The interrupt
/// outputs (`out`) are not saved; the chip calls [`Pi::resync`] once every unit has loaded.
impl crate::traits::Saveable for Pi {
    fn save_state(&self) -> toml::Value {
        let _out = self.out.lock();
        let mut table = crate::snapshot::StateTable::new();
        {
            let t = self.timer.lock();
            table.u64s("rt_compare", &t.rt_compare).u64("profile_compare", t.profile_compare).u64s("due", &t.due);
        }
        let mask = self.mask.each_ref().map(words);
        table
            .u8("interface", self.interface)
            .u64s("pending", &words(&self.pending))
            .u64s("mask", &[mask[0][0], mask[0][1], mask[1][0], mask[1][1]])
            .u64s("request", &words(&self.request))
            .u64("request_enable", self.request_enable.load(SeqCst))
            .u64("region", self.region.load(SeqCst))
            .u64s("rt_status", &words(&self.rt_status))
            .u64s("rt_enable", &words(&self.rt_enable))
            .u64s("profile_status", &words(&self.profile_status))
            .u64s("profile_enable", &words(&self.profile_enable))
            .u64("error_summary", self.error_summary.load(SeqCst))
            .u64s("error_cause", &words(&self.error_cause))
            .u64("origin", self.origin.load(Acquire))
            .u64("seen", self.seen.load(Acquire))
            .u64("held", self.held.load(Acquire))
            .u64s("stored", &words(&self.stored))
            .u64("credit_mode", self.credit_mode.load(Acquire))
            .value("gfx", self.state.lock().save())
            .build()
    }

    /// Called with the machine stopped and the PI powered on.
    fn load_state(&self, v: &toml::Value) -> Result<(), String> {
        use crate::snapshot::{field, field_u64, field_u64s, field_u8};
        let interface = field_u8(v, "interface")?;
        if interface != self.interface {
            return Err(format!("the snapshot's PI{interface} loaded into PI{}", self.interface));
        }
        let mask = field_u64s::<4>(v, "mask")?;
        let (rt_compare, profile_compare, due) = (field_u64s(v, "rt_compare")?, field_u64(v, "profile_compare")?, field_u64s(v, "due")?);
        let gfx = PiGfx::load(field(v, "gfx")?).map_err(|e| format!("gfx: {e}"))?;
        let pending = field_u64s(v, "pending")?;
        let request = field_u64s(v, "request")?;
        let (request_enable, region) = (field_u64(v, "request_enable")?, field_u64(v, "region")?);
        let (rt_status, rt_enable) = (field_u64s(v, "rt_status")?, field_u64s(v, "rt_enable")?);
        let (profile_status, profile_enable) = (field_u64s(v, "profile_status")?, field_u64s(v, "profile_enable")?);
        let (error_summary, error_cause) = (field_u64(v, "error_summary")?, field_u64s(v, "error_cause")?);
        let (origin, seen, held) = (field_u64(v, "origin")?, field_u64(v, "seen")?, field_u64(v, "held")?);
        let stored = field_u64s::<STORED>(v, "stored")?;
        let credit_mode = field_u64(v, "credit_mode")?;

        let _out = self.out.lock();
        store_words(&self.pending, pending);
        store_words(&self.mask[0], [mask[0], mask[1]]);
        store_words(&self.mask[1], [mask[2], mask[3]]);
        store_words(&self.request, request);
        self.request_enable.store(request_enable, SeqCst);
        self.region.store(region, SeqCst);
        store_words(&self.rt_status, rt_status);
        store_words(&self.rt_enable, rt_enable);
        store_words(&self.profile_status, profile_status);
        store_words(&self.profile_enable, profile_enable);
        self.error_summary.store(error_summary, SeqCst);
        store_words(&self.error_cause, error_cause);
        self.origin.store(origin, Release);
        self.seen.store(seen, Release);
        self.held.store(held, Release);
        store_words(&self.stored, stored);
        self.credit_mode.store(credit_mode, Release);
        *self.state.lock() = gfx;
        let mut t = self.timer.lock();
        *t = Comparators { rt_compare, profile_compare, due };
        self.schedule(&t);
        Ok(())
    }
}

/// The doubleword registers that only hold what was stored.
fn stored(off: u64) -> bool {
    matches!(
        off,
        reg::CPU_PROTECT::OFFSET
            | reg::REGION_PRESENT::OFFSET
            | reg::CALIAS_SIZE::OFFSET
            | reg::MAX_CRB_TIMEOUT::OFFSET
            | reg::CRB_SCALE_FACTOR::OFFSET
            | reg::CPU_ENABLE_A::OFFSET
            | reg::CPU_ENABLE_B::OFFSET
            | reg::INT_PEND1_REMAP::OFFSET
            | reg::ERR_STACK_ADDR_A::OFFSET
            | reg::ERR_STACK_ADDR_B::OFFSET
            | reg::ERR_STACK_SIZE::OFFSET
            | reg::ERR_STATUS0_A::OFFSET
            | reg::ERR_STATUS1_A::OFFSET
            | reg::ERR_STATUS0_B::OFFSET
            | reg::ERR_STATUS1_B::OFFSET
            | reg::SYSAD_ERRCHK_EN::OFFSET
            | reg::NACK_CNT_A::OFFSET
            | reg::NACK_CNT_B::OFFSET
            | reg::NACK_CMP::OFFSET
            | reg::SPOOL_MASK::OFFSET
            | reg::SPURIOUS_HDR_0::OFFSET
            | reg::SPURIOUS_HDR_1::OFFSET
    )
}

/// The stores `write_stored` handles that leave every interrupt input alone:
/// held words, and the few that only log or clear a capture.
fn stored_write(off: u64) -> bool {
    stored(off)
        || matches!(
            off,
            reg::PROT_OVERRIDE::OFFSET
                | reg::NMI_A::OFFSET
                | reg::NMI_B::OFFSET
                | reg::ERR_STATUS0_A_CLR::OFFSET
                | reg::ERR_STATUS1_A_CLR::OFFSET
                | reg::ERR_STATUS0_B_CLR::OFFSET
                | reg::ERR_STATUS1_B_CLR::OFFSET
        )
}

#[cfg(test)]
pub(super) mod tests;
