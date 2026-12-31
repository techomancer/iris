//! How host threads touch guest memory: one load or store of 1, 2, 4 or 8
//! aligned bytes, in the order the guest made it.
//!
//! The processors of an SGI machine see each other's loads and stores in
//! program order, and see a device's DMA in the order the device wrote it.
//! IRIX and its programs lean on that: their queues and unlocks are plain
//! stores with no `SYNC`. An ARM host keeps no such order between plain
//! accesses, so there a guest load is `ldar` and a guest store `stlr`, which
//! do keep it among themselves. An x86 host keeps all of it except a load that
//! passes an earlier store to another address; preventing that too would cost
//! a locked instruction for every store, so there the accesses are plain ones
//! and only `SYNC` prevents it.
//!
//! Compiled code makes the same accesses (`emit_guest_load` and
//! `emit_guest_store` in `iris-cpu/src/jitv2/codegen.rs`).

use std::sync::atomic::{fence, AtomicU16, AtomicU32, AtomicU64, AtomicU8, Ordering};

const LOAD: Ordering = if cfg!(target_arch = "x86_64") { Ordering::Acquire } else { Ordering::SeqCst };
const STORE: Ordering = if cfg!(target_arch = "x86_64") { Ordering::Release } else { Ordering::SeqCst };

/// What one guest access moves.
pub trait Unit: Copy {
    /// # Safety
    /// `p` points to live guest memory, aligned to the unit.
    unsafe fn load(p: *const Self) -> Self;
    /// # Safety
    /// As for [`load`](Self::load).
    unsafe fn store(p: *mut Self, v: Self);
}

macro_rules! unit {
    ($($int:ty => $atomic:ty),*) => {$(
        impl Unit for $int {
            #[inline(always)]
            unsafe fn load(p: *const Self) -> Self {
                unsafe { <$atomic>::from_ptr(p as *mut $int) }.load(LOAD)
            }
            #[inline(always)]
            unsafe fn store(p: *mut Self, v: Self) {
                unsafe { <$atomic>::from_ptr(p) }.store(v, STORE)
            }
        }
    )*};
}
unit!(u8 => AtomicU8, u16 => AtomicU16, u32 => AtomicU32, u64 => AtomicU64);

/// # Safety
/// As for [`Unit::load`].
#[inline(always)]
pub unsafe fn load<T: Unit>(p: *const T) -> T {
    unsafe { T::load(p) }
}

/// # Safety
/// As for [`Unit::store`].
#[inline(always)]
pub unsafe fn store<T: Unit>(p: *mut T, v: T) {
    unsafe { T::store(p, v) }
}

/// Before a block of plain stores: they are not seen before the stores
/// that came earlier. The next [`store`] is not seen before the block.
#[inline(always)]
pub fn before_block_write() {
    fence(Ordering::Release);
}

/// After a block of plain loads: the loads that follow are made after them.
/// The block is read after the last [`load`].
#[inline(always)]
pub fn after_block_read() {
    fence(Ordering::Acquire);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::UnsafeCell;
    use std::sync::atomic::{AtomicBool, AtomicU32};
    use std::time::{Duration, Instant};

    const N: usize = 256;

    /// Words far enough apart to travel between the host's cores on their own.
    struct Words(UnsafeCell<Vec<[u32; 64]>>);
    unsafe impl Sync for Words {}
    impl Words {
        fn new() -> Self {
            Words(UnsafeCell::new(vec![[0; 64]; N]))
        }
        fn at(&self, i: usize) -> *mut u32 {
            unsafe { (*self.0.get()).as_mut_ptr().add(i) as *mut u32 }
        }
    }

    /// One thread writes a value and then its flag; the other never sees the
    /// flag without the value. This is how a queue between two processors, or
    /// a device's descriptor, is passed on. (With plain accesses an Apple M2
    /// breaks it in one run of three, and the next test in every run.)
    #[test]
    fn a_flag_is_not_seen_before_its_value() {
        let (value, flag, stop) = (Words::new(), Words::new(), AtomicBool::new(false));
        std::thread::scope(|s| {
            s.spawn(|| {
                for round in 1u32.. {
                    if stop.load(Ordering::Relaxed) {
                        break;
                    }
                    for i in 0..N {
                        unsafe { store(value.at(i), round) };
                        unsafe { store(flag.at(i), round) };
                    }
                }
            });
            let until = Instant::now() + Duration::from_millis(200);
            let mut early = 0;
            while Instant::now() < until {
                for i in 0..N {
                    let f = unsafe { load(flag.at(i)) };
                    let v = unsafe { load(value.at(i)) };
                    early += (v < f) as u32;
                }
            }
            stop.store(true, Ordering::Relaxed);
            assert_eq!(early, 0);
        });
    }

    /// Two threads each write their own flag and read the other's: at least
    /// one of them sees it. x86 does not promise this one.
    #[cfg(not(target_arch = "x86_64"))]
    #[test]
    fn a_load_does_not_pass_an_earlier_store() {
        let flags = [Words::new(), Words::new()];
        let saw: [Vec<AtomicU32>; 2] = std::array::from_fn(|_| (0..N).map(|_| AtomicU32::new(0)).collect());
        let arrived = AtomicU32::new(0);
        let meet = |meetings: &mut u32| {
            *meetings += 1;
            arrived.fetch_add(1, Ordering::SeqCst);
            let mut spins = 0;
            while arrived.load(Ordering::SeqCst) < 2 * *meetings {
                spins += 1;
                if spins % 1000 == 0 { std::thread::yield_now() } else { std::hint::spin_loop() }
            }
        };
        let play = |me: usize| {
            let (mut meetings, mut neither) = (0, 0);
            for round in 1..=2000 {
                meet(&mut meetings);
                for i in 0..N {
                    unsafe { store(flags[me].at(i), round) };
                    saw[me][i].store(unsafe { load(flags[1 - me].at(i)) }, Ordering::Relaxed);
                }
                meet(&mut meetings);
                if me == 0 {
                    // The other one waits at the next meeting.
                    neither += (0..N).filter(|&i| saw.iter().all(|s| s[i].load(Ordering::Relaxed) < round)).count();
                }
            }
            neither
        };
        let neither = std::thread::scope(|s| {
            s.spawn(|| play(1));
            play(0)
        });
        assert_eq!(neither, 0);
    }
}
