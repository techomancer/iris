//! How the workers of a drawing pool rest, and when one is woken.
//!
//! The pools (the VPro's screen tiles, the O2's bins) are alike: one
//! producer puts pieces of work on a ready queue, workers take them, and a
//! worker that finds none sleeps. Waking one is a system call, and the woken
//! thread is at work only microseconds later, longer than a small
//! primitive's piece takes. A producer that wakes a worker for every piece
//! spends its time on that, for workers that find the piece gone and sleep
//! again. So a piece is left to the workers awake, and another is woken only
//! when they fall behind (`BACKLOG`). A worker that takes a piece looks
//! whether they do as well, so a large primitive has every worker at it
//! within a few pieces.
//!
//! No lock is taken: a worker parks, and whoever wakes it unparks it. Behind a
//! lock, the producer's next wake met the worker it had just woken, and a
//! contended lock yields before it sleeps, which on macOS costs the producer
//! its priority (clanker/macos/a-yield-gives-the-priority-away.md).
//!
//! `loom_tests` checks that no piece is left behind with every worker
//! asleep.

use std::sync::OnceLock;

#[cfg(loom)]
use loom::{sync::atomic::{fence, AtomicU64, Ordering::{AcqRel, Acquire, Relaxed, SeqCst}}, thread};
#[cfg(not(loom))]
use std::{sync::atomic::{fence, AtomicU64, Ordering::{AcqRel, Acquire, Relaxed, SeqCst}}, thread};

/// Pieces ready for each thread awake before a worker is woken.
const BACKLOG: usize = 4;

/// The most workers a pool has: each is a bit of `WorkerSleep::asleep`.
pub const MAX_WORKERS: usize = 64;

pub struct WorkerSleep {
    /// 1 when the producer runs pieces too, and so counts as one awake.
    producer: u32,
    /// Bit i: worker i is asleep and not woken yet. Whoever wakes it takes the
    /// bit off, so nobody wakes it again before it runs.
    asleep: AtomicU64,
    /// Each worker's thread, known once it has slept.
    threads: Box<[OnceLock<thread::Thread>]>,
}

impl WorkerSleep {
    /// For a pool of `workers`, all awake. With `producer_runs` the producer
    /// runs what is on the queue itself whenever it has nothing to put there,
    /// so a few pieces with every worker asleep wake nobody.
    pub fn new(workers: usize, producer_runs: bool) -> Self {
        assert!(workers <= MAX_WORKERS, "{workers} workers in a pool");
        Self {
            producer: producer_runs as u32,
            asleep: AtomicU64::new(0),
            threads: (0..workers).map(|_| OnceLock::new()).collect(),
        }
    }

    /// Wake a worker if all sleep or the ones awake fall behind: after a
    /// piece was put on the queue, or taken from it. `ready` is how many
    /// wait there.
    #[inline]
    pub fn wake_another(&self, ready: impl FnOnce() -> usize) {
        // Pairs with `sleep`'s: either this sees the worker counted asleep,
        // or the worker's last look sees the piece.
        fence(SeqCst);
        let asleep = self.asleep();
        if asleep != 0 && ready() > (self.threads.len() - asleep + self.producer as usize) * BACKLOG {
            self.wake(1);
        }
    }

    /// Wake every worker, to see that the pool stops.
    pub fn wake_all(&self) {
        // Pairs with `sleep`'s, as in `wake_another`.
        fence(SeqCst);
        self.wake(self.threads.len());
    }

    #[cold]
    fn wake(&self, n: usize) {
        let mut left = n;
        let mut asleep = self.asleep.load(Relaxed);
        while left != 0 && asleep != 0 {
            let i = asleep.trailing_zeros();
            let was = self.asleep.fetch_and(!(1 << i), AcqRel);
            if was & 1 << i != 0 {
                self.threads[i as usize].get().expect("a sleeping worker's thread").unpark();
                left -= 1;
            }
            asleep = was & !(1 << i);
        }
    }

    /// Worker `me`, counted from 0, sleeps until woken, unless `more`: a last
    /// look at the ready queue and at whether the pool stops.
    pub fn sleep(&self, me: usize, more: impl FnOnce() -> bool) {
        self.threads[me].get_or_init(thread::current);
        let bit = 1u64 << me;
        self.asleep.fetch_or(bit, AcqRel);
        fence(SeqCst);
        if more() {
            // Somebody may have woken it meanwhile: its next park then ends at
            // once, which the loop below allows for.
            self.asleep.fetch_and(!bit, AcqRel);
            return;
        }
        // A park may also end with nobody having woken it.
        while self.asleep.load(Acquire) & bit != 0 {
            thread::park();
        }
    }

    /// Workers asleep and not woken yet.
    pub fn asleep(&self) -> usize {
        self.asleep.load(Relaxed).count_ones() as usize
    }
}

#[cfg(all(test, not(loom)))]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    fn until(what: &str, f: impl Fn() -> bool) {
        let t = Instant::now();
        while !f() {
            assert!(t.elapsed() < Duration::from_secs(20), "{what}");
            std::thread::yield_now();
        }
    }

    #[test]
    fn a_worker_is_woken_when_all_sleep_or_the_ones_awake_fall_behind() {
        let s = Arc::new(WorkerSleep::new(3, false));
        let sleeper = |me| {
            let s = s.clone();
            std::thread::spawn(move || s.sleep(me, || false))
        };
        s.wake_another(|| unreachable!("nobody sleeps, so nobody counts the pieces"));
        let threads: Vec<_> = (1..=3)
            .map(|n| {
                let t = sleeper(n - 1);
                until("a worker with nothing to do sleeps", || s.asleep() == n);
                t
            })
            .collect();
        s.wake_another(|| 0);
        assert_eq!(s.asleep(), 3, "no piece, nobody to wake");
        s.wake_another(|| 1);
        assert_eq!(s.asleep(), 2, "all asleep: the first piece wakes one");
        s.wake_another(|| BACKLOG);
        assert_eq!(s.asleep(), 2, "the worker awake takes these");
        s.wake_another(|| BACKLOG + 1);
        assert_eq!(s.asleep(), 1);
        s.wake_another(|| BACKLOG * 2);
        assert_eq!(s.asleep(), 1);
        s.wake_all();
        assert_eq!(s.asleep(), 0);
        for t in threads {
            t.join().unwrap();
        }
    }

    #[test]
    fn a_producer_that_runs_pieces_itself_wakes_nobody_for_a_few() {
        let s = Arc::new(WorkerSleep::new(1, true));
        let t = {
            let s = s.clone();
            std::thread::spawn(move || s.sleep(0, || false))
        };
        until("the worker sleeps", || s.asleep() == 1);
        s.wake_another(|| BACKLOG);
        assert_eq!(s.asleep(), 1);
        s.wake_another(|| BACKLOG + 1);
        assert_eq!(s.asleep(), 0);
        t.join().unwrap();
    }

    /// The producer never runs a piece itself and pauses now and then, so
    /// that the workers fall asleep between its bursts.
    #[test]
    fn every_piece_runs_whatever_the_bursts() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
        const WORKERS: usize = 4;
        let sleep = WorkerSleep::new(WORKERS, false);
        let (ready, ran, stop) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicBool::new(false));
        std::thread::scope(|scope| {
            for me in 0..WORKERS {
                let (sleep, ready, ran, stop) = (&sleep, &ready, &ran, &stop);
                scope.spawn(move || loop {
                    if ready.fetch_update(SeqCst, SeqCst, |n| n.checked_sub(1)).is_ok() {
                        sleep.wake_another(|| ready.load(SeqCst));
                        ran.fetch_add(1, SeqCst);
                    } else if stop.load(SeqCst) {
                        return;
                    } else {
                        sleep.sleep(me, || ready.load(SeqCst) != 0 || stop.load(SeqCst));
                    }
                });
            }
            let mut queued = 0;
            for burst in 0..4000 {
                for _ in 0..burst % 7 + 1 {
                    ready.fetch_add(1, SeqCst);
                    sleep.wake_another(|| ready.load(SeqCst));
                    queued += 1;
                }
                if burst % 3 == 0 {
                    until("a piece was left behind", || ran.load(SeqCst) == queued);
                }
            }
            until("a piece was left behind", || ran.load(SeqCst) == queued);
            stop.store(true, SeqCst);
            sleep.wake_all();
        });
        assert_eq!(sleep.asleep(), 0);
    }

    #[test]
    fn a_worker_that_finds_work_after_all_does_not_sleep() {
        let s = WorkerSleep::new(1, false);
        s.sleep(0, || true);
        assert_eq!(s.asleep(), 0);
    }
}

#[cfg(all(test, loom))]
mod loom_tests {
    use super::*;
    use loom::sync::atomic::{AtomicBool, AtomicUsize, Ordering::{AcqRel, Acquire, Release}};
    use loom::sync::{Arc, Notify};
    use loom::thread;

    /// A pool without its pieces: how many are ready, how many have run.
    struct Pool {
        sleep: WorkerSleep,
        ready: AtomicUsize,
        ran: AtomicUsize,
        stop: AtomicBool,
        done: Notify,
    }

    impl Pool {
        fn take(&self) -> bool {
            self.ready.fetch_update(AcqRel, Acquire, |n| n.checked_sub(1)).is_ok()
        }

        /// A worker's loop, as the pools have it.
        fn work(&self, me: usize, pieces: usize) {
            loop {
                if self.take() {
                    self.sleep.wake_another(|| self.ready.load(Acquire));
                    if self.ran.fetch_add(1, AcqRel) + 1 == pieces {
                        self.done.notify();
                    }
                    continue;
                }
                if self.stop.load(Acquire) {
                    return;
                }
                self.sleep.sleep(me, || self.ready.load(Acquire) != 0 || self.stop.load(Acquire));
            }
        }
    }

    /// The producer queues its pieces and then waits without helping. With a
    /// piece left behind and every worker asleep, loom reports a deadlock.
    /// `preemptions` keeps the run short in a debug build.
    fn model(workers: usize, pieces: usize, preemptions: usize) {
        let mut builder = loom::model::Builder::new();
        builder.preemption_bound = Some(preemptions);
        builder.check(move || {
            let p = Arc::new(Pool {
                sleep: WorkerSleep::new(workers, false),
                ready: AtomicUsize::new(0),
                ran: AtomicUsize::new(0),
                stop: AtomicBool::new(false),
                done: Notify::new(),
            });
            let threads: Vec<_> = (0..workers)
                .map(|me| {
                    let p = p.clone();
                    thread::spawn(move || p.work(me, pieces))
                })
                .collect();
            for _ in 0..pieces {
                p.ready.fetch_add(1, Release);
                p.sleep.wake_another(|| p.ready.load(Acquire));
            }
            // A wait may end early.
            while p.ran.load(Acquire) != pieces {
                p.done.wait();
            }
            p.stop.store(true, Release);
            p.sleep.wake_all();
            for t in threads {
                t.join().unwrap();
            }
        });
    }

    #[test]
    fn one_worker_leaves_no_piece_behind() {
        model(1, 3, 3);
    }

    #[test]
    fn two_workers_leave_no_piece_behind() {
        model(2, 2, 2);
    }
}
