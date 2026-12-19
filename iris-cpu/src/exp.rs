//! Monitor expressions. The parser and evaluator are `iris_base::exp`; this module
//! reads and writes the registers they name on a MIPS core.

use crate::mips_core::MipsCore;

pub use iris_base::exp::*;

impl Registers for MipsCore {
    fn read_reg(&self, target: &RegTarget) -> u64 {
        read_reg_target(target, self)
    }
}

pub fn read_reg_target(target: &RegTarget, core: &MipsCore) -> u64 {
    match target {
        RegTarget::Pc      => core.pc,
        RegTarget::Hi      => core.hi,
        RegTarget::Lo      => core.lo,
        RegTarget::Gpr(i)  => core.read_gpr(*i),
        RegTarget::Cp0(i)  => core.read_cp0_debug(*i),
        RegTarget::Fpr(i)  => core.fpr[*i as usize],
    }
}

pub fn write_reg_target(target: &RegTarget, core: &mut MipsCore, val: u64) {
    match target {
        RegTarget::Pc      => core.pc = val,
        RegTarget::Hi      => core.hi = val,
        RegTarget::Lo      => core.lo = val,
        RegTarget::Gpr(i)  => core.write_gpr(*i, val),
        RegTarget::Cp0(i)  => core.write_cp0(*i, val),
        RegTarget::Fpr(i)  => core.fpr[*i as usize] = val,
    }
}

