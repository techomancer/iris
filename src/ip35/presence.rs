//! The holds on the IP35 PROM's pair liveness check and its presence publisher, outside the chip.
//!
//! The PROM assumes a node's processors left reset on one clock edge and run in step. Here each is
//! a host thread, so two handshakes need help beyond what Bedrock orders:
//!
//! - Pair liveness: each processor of a fully populated interface posts to its PI real-time compare
//!   register and reads its partner's, at most 200,000 reads (PROM 6.210 at `0x1fc69234`), else
//!   it clears the partner's CPU enable and prints `peer_pled failed`. Threads drift apart by
//!   more than that once the poll runs compiled, so the first to post is held until its partner posts.
//! - Presence publisher: the lowest processor of each interface sets its slot bits in II scratch 0
//!   (bit 4 + n for slot n), waits 2000 real-time-counter units (host time), then waits for the
//!   other interface only if its bits are already set (read from PROM 6.210 and 6.211). A
//!   descheduled partner would be found absent and the processors lost, so a publisher that has
//!   published, with the hub lock free, while another populated interface has not, is held.
//!
//! A held processor ([`HOLD_RENDEZVOUS`]) parks at its batch boundary. The check runs on every
//! processor's boundary, may start another's hold (a compiled post-and-poll loop reaches no
//! boundary of its own; the park request takes it out), and reads atomics Bedrock exposes
//! ([`Bedrock::rt_posted`], [`Bedrock::io_scratch0`], [`Bedrock::hub_lock_free`]). A hold is
//! bounded by retired cycles ([`HOLD_CYCLES`]), with host time only as a deadlock net
//! ([`SAFETY_NS`], 2 s). A liveness hold that runs out lets the PROM find the partner dead; a
//! publisher's ends the join until the next reset. With nothing held the check takes no lock.
//!
//! These are approximations with no hardware counterpart: they change when a processor next runs,
//! never a value it reads; it may run up to a batch past its post before the hold reaches it.
//! Nothing holds with fewer than two processors; the liveness hold needs both slots populated.
//!
//! Ported from hw/misc/sgi-bedrock.c in jamesbraid/qemu-sgi-origami.

use crate::traits::CyclesPtr;
use crate::cpu::mips_exec::CpuDevice;
use crate::cpu::smp::{ParkSlot, HOLD_RENDEZVOUS};
use crate::dev::bedrock::{Bedrock, Population};
use crate::clock::Clock;
use crate::devlog::LogModule;
use parking_lot::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

/// How far the processors a hold waits for may run, in their retired
/// cycles, before the hold gives up: 2 s of a 1 GHz processor.
pub(crate) const HOLD_CYCLES: u64 = 2_000_000_000;
/// The longest a hold lasts in board nanoseconds whatever the processors
/// do: a deadlock safety net, far past any host stall.
pub(crate) const SAFETY_NS: u64 = 120_000_000_000;

/// One processor the hold may stop: its park slot and its retired cycles.
pub(crate) struct Cpu {
    pub slot: Arc<ParkSlot>,
    pub cycles: Box<dyn Fn() -> u64 + Send + Sync>,
}

/// What a held processor waits for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// Its pair partner's liveness post.
    Partner,
    /// The other interface's publication.
    Publication,
}

/// One held processor: what for, when the hold started (board nanoseconds), and the cycles the
/// processors it waits for had retired by then.
#[derive(Clone, Copy)]
struct Held {
    kind: Kind,
    since: u64,
    progress: u64,
}

#[derive(Default)]
struct State {
    held: [Option<Held>; 4],
    /// A hold ran out: no more holds until the next reset.
    abandoned: bool,
}

pub(crate) struct PresenceHold {
    processors: Population,
    clock: Clock,
    bedrock: Arc<Bedrock>,
    cpus: OnceLock<Vec<Cpu>>,
    state: Mutex<State>,
    /// Every populated interface has published, or the join was abandoned,
    /// and nothing is held: the check is over until the next reset.
    done: AtomicBool,
    /// Whether any processor is held, so a boundary with nothing to release
    /// and no hold to start takes no lock.
    holding: AtomicBool,
    /// Each processor's pair partner: the other slot of its interface, if
    /// populated.
    partners: [Option<usize>; 4],
    /// Processors, one bit per CPU number, whose liveness hold ran out: not
    /// held for their partner again until the next reset.
    gave_up: AtomicU64,
}

impl PresenceHold {
    pub fn new(processors: Population, clock: Clock, bedrock: &Arc<Bedrock>) -> Arc<Self> {
        Arc::new(Self {
            processors,
            clock,
            bedrock: bedrock.clone(),
            cpus: OnceLock::new(),
            state: Mutex::new(State::default()),
            done: AtomicBool::new(processors.count() < 2),
            holding: AtomicBool::new(false),
            partners: std::array::from_fn(|cpu| {
                let (interface, slot) = processors.slot_of(cpu)?;
                (0..processors.count()).find(|&other| processors.slot_of(other) == Some((interface, 1 - slot)))
            }),
            gave_up: AtomicU64::new(0),
        })
    }

    /// The processors, CPU 0 first, in the order the population numbers
    /// them. Once.
    pub fn set_cpus(&self, cpus: &[Arc<dyn CpuDevice>]) {
        self.set_processors(cpus.iter().map(|c| {
            let cycles: CyclesPtr = c.cycles_ptr();
            Cpu { slot: c.park_slot(), cycles: Box::new(move || cycles.retired()) }
        }).collect());
    }

    pub(crate) fn set_processors(&self, cpus: Vec<Cpu>) {
        assert!(self.cpus.set(cpus).is_ok(), "presence hold processors set twice");
    }

    fn interface_of(&self, cpu: usize) -> Option<u8> {
        self.processors.slot_of(cpu).map(|(interface, _)| interface)
    }

    fn populated(&self, interface: u8) -> bool {
        (0..2).any(|slot| self.processors.populated(interface, slot))
    }

    /// Whether `interface` has published its processors in `presence`.
    fn published(presence: u64, interface: u8) -> bool {
        presence & (0x30 << (2 * interface)) != 0
    }

    /// The interface's publisher: its lowest populated processor.
    fn publisher(&self, interface: u8) -> Option<usize> {
        (0..self.processors.count()).find(|&cpu| self.interface_of(cpu) == Some(interface))
    }

    /// The retired cycles of the processors on interfaces other than `own`.
    fn progress(&self, own: u8) -> u64 {
        let Some(cpus) = self.cpus.get() else { return 0 };
        cpus.iter().enumerate()
            .filter(|&(cpu, _)| self.interface_of(cpu) != Some(own))
            .fold(0u64, |sum, (_, c)| sum.saturating_add((c.cycles)()))
    }

    /// The retired cycles of processor `cpu`.
    fn cycles(&self, cpu: usize) -> u64 {
        self.cpus.get().and_then(|cpus| cpus.get(cpu)).map_or(0, |c| (c.cycles)())
    }

    /// What a hold of `cpu` started now waits for has retired so far.
    fn waited_progress(&self, cpu: usize, kind: Kind) -> u64 {
        match kind {
            Kind::Partner => self.partners[cpu].map_or(0, |partner| self.cycles(partner)),
            Kind::Publication => self.interface_of(cpu).map_or(0, |own| self.progress(own)),
        }
    }

    /// Whether `cpu` has posted and waits for its partner, whose post has not come and whose hold
    /// has not run out since reset.
    fn awaits_partner(&self, posted: u64, cpu: usize) -> bool {
        let bit = |cpu: usize| 1u64 << cpu;
        self.partners[cpu].is_some_and(|partner| posted & bit(partner) == 0)
            && posted & bit(cpu) != 0
            && self.gave_up.load(Ordering::Relaxed) & bit(cpu) == 0
    }

    fn release(&self, s: &mut State, cpu: usize, outcome: &str) {
        if s.held[cpu].take().is_some() {
            dlog!(LogModule::Bedrock, "presence: CPU {cpu} hold {outcome}");
            if let Some(c) = self.cpus.get().and_then(|cpus| cpus.get(cpu)) {
                c.slot.release(HOLD_RENDEZVOUS);
            }
        }
    }

    /// What `cpu` should be held for now: its partner's post once it has posted, or the other
    /// interface's publication if it is a publisher that has published.
    fn due(&self, presence: u64, posted: u64, abandoned: bool, cpu: usize) -> Option<Kind> {
        if self.awaits_partner(posted, cpu) {
            Some(Kind::Partner)
        } else if !abandoned && self.may_hold(presence, cpu) {
            Some(Kind::Publication)
        } else {
            None
        }
    }

    /// A processor's batch boundary: end the holds that are satisfied or past their bound, and
    /// hold every processor waiting for its partner's post or for the other interface.
    pub fn at_batch(&self) {
        if self.done.load(Ordering::Relaxed) {
            return;
        }
        let presence = self.bedrock.io.scratch0();
        let posted = self.bedrock.lb.rt_posted();
        let count = self.processors.count();
        // Nothing held, nothing to start and the join not over: no lock.
        if !self.holding.load(Ordering::Acquire) && (0..count).all(|cpu| self.due(presence, posted, false, cpu).is_none()) {
            let all = (0..2).filter(|&i| self.populated(i)).all(|i| Self::published(presence, i));
            if !all {
                return;
            }
        }
        let now = self.clock.now();
        let mut s = self.state.lock();
        // Another boundary may have ended the join or moved the bits since the reads above. The
        // join ends only under the lock, so no hold starts after it.
        if self.done.load(Ordering::Relaxed) {
            return;
        }
        let (presence, posted) = (self.bedrock.io.scratch0(), self.bedrock.lb.rt_posted());
        for held in 0..s.held.len() {
            let Some(hold) = s.held[held] else { continue };
            let satisfied = match hold.kind {
                Kind::Partner => !self.awaits_partner(posted, held),
                Kind::Publication => self.interface_of(held).is_none_or(|own| Self::published(presence, 1 - own)),
            };
            let ran_out = self.waited_progress(held, hold.kind).saturating_sub(hold.progress) >= HOLD_CYCLES
                || now.saturating_sub(hold.since) >= SAFETY_NS;
            if satisfied {
                self.release(&mut s, held, "satisfied");
            } else if ran_out && hold.kind == Kind::Partner {
                self.gave_up.fetch_or(1 << held, Ordering::Relaxed);
                self.release(&mut s, held, "ran out; its partner is left to the PROM's check");
            } else if ran_out {
                s.abandoned = true;
                self.release(&mut s, held, "ran out; no more holds until a reset");
            }
        }
        let all = (0..2).filter(|&i| self.populated(i)).all(|i| Self::published(presence, i));
        if (all || s.abandoned) && s.held.iter().all(Option::is_none) {
            if !self.done.swap(true, Ordering::Relaxed) {
                dlog!(LogModule::Bedrock, "presence: the join is over");
            }
            return;
        }
        for cpu in 0..count {
            if s.held[cpu].is_some() {
                continue;
            }
            let Some(kind) = self.due(presence, posted, s.abandoned, cpu) else { continue };
            s.held[cpu] = Some(Held { kind, since: now, progress: self.waited_progress(cpu, kind) });
            match kind {
                Kind::Partner => dlog!(LogModule::Bedrock, "presence: holding CPU {cpu} until its partner posts"),
                Kind::Publication => dlog!(LogModule::Bedrock, "presence: holding CPU {cpu} until the other interface publishes"),
            }
            if let Some(c) = self.cpus.get().and_then(|cpus| cpus.get(cpu)) {
                c.slot.hold(HOLD_RENDEZVOUS);
            }
        }
        self.holding.store(s.held.iter().any(Option::is_some), Ordering::Release);
    }

    /// Whether `cpu` is a publisher that should wait now: its interface has
    /// published and another populated one has not, with the hub lock free.
    fn may_hold(&self, presence: u64, cpu: usize) -> bool {
        let Some(own) = self.interface_of(cpu) else { return false };
        let other = 1 - own;
        self.publisher(own) == Some(cpu)
            && Self::published(presence, own)
            && self.populated(other)
            && !Self::published(presence, other)
            && self.bedrock.lb.hub_lock_free()
    }

    /// Every hold released and the join started over.
    pub fn reset(&self) {
        let mut s = self.state.lock();
        for cpu in 0..s.held.len() {
            self.release(&mut s, cpu, "ended by a reset");
        }
        *s = State::default();
        self.holding.store(false, Ordering::Release);
        self.gave_up.store(0, Ordering::Relaxed);
        self.done.store(self.processors.count() < 2, Ordering::Relaxed);
    }

    /// Why a snapshot cannot be taken now: a processor is held. A hold lasts as long as the
    /// processors it waits for take to post or publish, and its bound counts their retired cycles,
    /// which a snapshot does not carry over; the PROM's join is done within its first seconds.
    pub fn snapshot_blocker(&self) -> Option<String> {
        let s = self.state.lock();
        let held: Vec<String> = (0..s.held.len()).filter(|&cpu| s.held[cpu].is_some()).map(|cpu| cpu.to_string()).collect();
        (!held.is_empty()).then(|| {
            format!("the IP35 PROM's presence join holds CPU {} until its partner catches up; try again in a moment", held.join(", "))
        })
    }

    /// The processors held now, for tests.
    #[cfg(test)]
    pub(crate) fn held(&self) -> Vec<usize> {
        let s = self.state.lock();
        (0..s.held.len()).filter(|&cpu| s.held[cpu].is_some()).collect()
    }

    /// Whether the check is over, for tests.
    #[cfg(test)]
    pub(crate) fn is_done(&self) -> bool {
        self.done.load(Ordering::Relaxed)
    }
}

/// The join for a snapshot, with nothing held ([`PresenceHold::snapshot_blocker`]): whether it is
/// over, whether a hold ran out (no more holds until a reset) and which processors gave up on
/// their partner. What it waits for, the posts and the published bits, are Bedrock's registers and
/// come back with Bedrock.
impl crate::traits::Saveable for PresenceHold {
    fn save_state(&self) -> toml::Value {
        let abandoned = self.state.lock().abandoned;
        crate::snapshot::StateTable::new()
            .bool("done", self.done.load(Ordering::Relaxed))
            .bool("abandoned", abandoned)
            .u8("gave_up", self.gave_up.load(Ordering::Relaxed) as u8)
            .build()
    }

    /// Called with the machine stopped and the processors parked; a hold in progress is ended.
    fn load_state(&self, v: &toml::Value) -> Result<(), String> {
        use crate::snapshot::{field_bool, field_u8};
        let done = field_bool(v, "done")?;
        let abandoned = field_bool(v, "abandoned")?;
        let gave_up = field_u8(v, "gave_up")?;
        if gave_up & 0xf0 != 0 {
            return Err(format!("gave_up: {gave_up:#x} names a processor past the fourth"));
        }
        self.reset();
        self.state.lock().abandoned = abandoned;
        self.gave_up.store(u64::from(gave_up), Ordering::Relaxed);
        self.done.store(done || self.processors.count() < 2, Ordering::Relaxed);
        Ok(())
    }
}

#[cfg(test)]
mod tests;
