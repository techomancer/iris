//! How the workers of a drawing pool rest, and when one is woken.
//!
//! One producer puts pieces of work on a ready queue (the VPro's screen
//! tiles), workers take them, and a worker that finds none sleeps. Waking one is a system call, and the woken
//! thread is at work only microseconds later, longer than a small
//! primitive's piece takes. A producer that wakes a worker for every piece
//! spends its time on that, for workers that find the piece gone and sleep
//! again. So a piece is left to the workers awake, and another is woken only
//! when they fall behind (`BACKLOG`). A worker that takes a piece looks
//! whether they do as well, so a large primitive has every worker at it
//! within a few pieces.
//!
//! `loom_tests` checks that no piece is left behind with every worker
//! asleep.

use crate::sync::{Condvar, Mutex};
#[cfg(loom)]
use loom::sync::atomic::{fence, AtomicU32, Ordering::{Relaxed, SeqCst}};
#[cfg(not(loom))]
use std::sync::atomic::{fence, AtomicU32, Ordering::{Relaxed, SeqCst}};

/// Pieces ready for each worker awake before another is woken.
const BACKLOG: usize = 4;

pub struct WorkerSleep {
    workers: u32,
    /// Workers asleep and not woken yet: whoever wakes one takes it off, so
    /// nobody signals it again before it runs. Changes under `woken`'s lock.
    asleep: AtomicU32,
    /// Workers woken that have not left `sleep` yet.
    woken: Mutex<u32>,
    kick: Condvar,
}

impl WorkerSleep {
    /// For a pool of `workers`, all awake.
    pub fn new(workers: usize) -> Self {
        Self {
            workers: workers as u32,
            asleep: AtomicU32::new(0),
            woken: Mutex::new(0),
            kick: Condvar::new(),
        }
    }

    /// Wake a worker if all sleep or the ones awake fall behind: after a
    /// piece was put on the queue, or taken from it. `ready` is how many it
    /// holds.
    #[inline]
    pub fn wake_another(&self, ready: impl FnOnce() -> usize) {
        // Pairs with `sleep`'s: either this sees the worker counted asleep,
        // or the worker's last look sees the piece.
        fence(SeqCst);
        let asleep = self.asleep.load(Relaxed);
        if asleep != 0 && ready() > (self.workers - asleep) as usize * BACKLOG {
            self.wake(1);
        }
    }

    /// Wake every worker, to see that the pool stops.
    pub fn wake_all(&self) {
        self.wake(self.workers);
    }

    #[cold]
    fn wake(&self, n: u32) {
        let mut woken = self.woken.lock();
        let asleep = self.asleep.load(Relaxed);
        let n = n.min(asleep);
        self.asleep.store(asleep - n, Relaxed);
        *woken += n;
        for _ in 0..n {
            self.kick.notify_one();
        }
    }

    /// Sleep until woken, unless `more`: a last look at the ready queue and
    /// at whether the pool stops.
    pub fn sleep(&self, more: impl FnOnce() -> bool) {
        let mut woken = self.woken.lock();
        self.asleep.fetch_add(1, Relaxed);
        fence(SeqCst);
        if more() {
            self.asleep.fetch_sub(1, Relaxed);
            return;
        }
        // Counted, since a wait may end with nobody having woken it.
        while *woken == 0 {
            self.kick.wait(&mut woken);
        }
        *woken -= 1;
    }

    /// Workers asleep and not woken yet.
    pub fn asleep(&self) -> usize {
        self.asleep.load(Relaxed) as usize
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
        let s = Arc::new(WorkerSleep::new(3));
        let sleeper = || {
            let s = s.clone();
            std::thread::spawn(move || s.sleep(|| false))
        };
        s.wake_another(|| unreachable!("nobody sleeps, so nobody counts the pieces"));
        let threads: Vec<_> = (1..=3)
            .map(|n| {
                let t = sleeper();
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

    /// The producer never runs a piece itself and pauses now and then, so
    /// that the workers fall asleep between its bursts.
    #[test]
    fn every_piece_runs_whatever_the_bursts() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
        const WORKERS: usize = 4;
        let sleep = WorkerSleep::new(WORKERS);
        let (ready, ran, stop) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicBool::new(false));
        std::thread::scope(|scope| {
            for _ in 0..WORKERS {
                scope.spawn(|| loop {
                    if ready.fetch_update(SeqCst, SeqCst, |n| n.checked_sub(1)).is_ok() {
                        sleep.wake_another(|| ready.load(SeqCst));
                        ran.fetch_add(1, SeqCst);
                    } else if stop.load(SeqCst) {
                        return;
                    } else {
                        sleep.sleep(|| ready.load(SeqCst) != 0 || stop.load(SeqCst));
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
        let s = WorkerSleep::new(1);
        s.sleep(|| true);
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
        fn work(&self, pieces: usize) {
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
                self.sleep.sleep(|| self.ready.load(Acquire) != 0 || self.stop.load(Acquire));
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
                sleep: WorkerSleep::new(workers),
                ready: AtomicUsize::new(0),
                ran: AtomicUsize::new(0),
                stop: AtomicBool::new(false),
                done: Notify::new(),
            });
            let threads: Vec<_> = (0..workers)
                .map(|_| {
                    let p = p.clone();
                    thread::spawn(move || p.work(pieces))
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
