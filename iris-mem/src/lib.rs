//! Guest memory for IRIS: RAM (`mem`), the host-mapped ppmem window and the
//! decode table (`ppmem`), and the physical bus that puts devices and RAM at
//! their addresses (`physical`).
//!
//! The `iris` crate re-exports these at their old paths (`crate::ppmem`,
//! `crate::physical`, `crate::dev::mem`).
#![allow(dead_code, unused_variables, unused_imports)]

#[macro_use]
extern crate iris_base;

// The base modules at the paths this code has always used.
use iris_base::{devlog, exp, platform, traits};
pub(crate) use iris_base::{dlog, dlog_dev};

pub mod mem;
pub mod order;
pub mod ppmem;
pub mod physical;
pub mod memory_map;
