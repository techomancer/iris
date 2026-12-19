//! The host's SIMD level, detected once.
//!
//! Every kernel that dispatches on fearless_simd takes its level from
//! [`level()`], and every Cranelift JIT builds its target with [`jit_isa()`],
//! whose x86 feature flags follow the same level. Interpreted and compiled
//! paths then use the same instruction set, and one setting moves them all.
//!
//! `IRIS_SIMD=sse4.2` caps the level on an x86 host that has AVX2, to run
//! the paths a CPU without AVX2 takes. It only lowers the level, and a build
//! whose target already assumes AVX2 (`target-cpu=native` on such a host)
//! has no SSE4.2 level to cap to: it says so and keeps AVX2.

use std::sync::LazyLock;

use fearless_simd::Level;

static LEVEL: LazyLock<Level> = LazyLock::new(|| {
    let want = std::env::var("IRIS_SIMD").ok();
    cap(Level::new(), want.as_deref())
});

/// The host's SIMD level, detected on first use.
#[inline(always)]
pub fn level() -> Level {
    *LEVEL
}

/// A level's name, as `IRIS_SIMD` spells it.
pub fn name(level: Level) -> &'static str {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if level.as_avx2().is_some() {
            return "avx2";
        }
        if level.as_sse4_2().is_some() {
            return "sse4.2";
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if level.as_neon().is_some() {
            return "neon";
        }
    }
    "fallback"
}

fn cap(level: Level, want: Option<&str>) -> Level {
    match want {
        None | Some("") | Some("native") => level,
        Some("sse4.2") => match sse4_2(level) {
            Some(l) => l,
            None => {
                eprintln!("iris: IRIS_SIMD=sse4.2: this build has no SSE4.2 level below {}; keeping it", name(level));
                level
            }
        },
        Some(w) if w == name(level) => level,
        Some(other) => {
            eprintln!("iris: IRIS_SIMD={other}: can only cap to sse4.2 here; keeping {}", name(level));
            level
        }
    }
}

/// `level` lowered to SSE4.2, where this build has that level.
#[allow(unused_variables, unreachable_code)]
fn sse4_2(level: Level) -> Option<Level> {
    // The same condition under which fearless_simd compiles its Sse4_2 level.
    #[cfg(all(
        any(target_arch = "x86", target_arch = "x86_64"),
        not(all(
            target_feature = "avx2",
            target_feature = "bmi1",
            target_feature = "bmi2",
            target_feature = "cmpxchg16b",
            target_feature = "f16c",
            target_feature = "fma",
            target_feature = "lzcnt",
            target_feature = "movbe",
            target_feature = "popcnt",
            target_feature = "xsave"
        ))
    ))]
    return level.as_sse4_2().map(Level::Sse4_2);
    None
}

/// A Cranelift target for the host with `flags`, its x86 instruction-set
/// flags no higher than [`level()`]: below AVX2 the AVX, AVX-512, FMA, BMI
/// and LZCNT flags are off, as for a CPU without AVX2.
#[cfg(any(feature = "jitv2", feature = "rex-jit", feature = "gr4-jit", feature = "gr2-jit", feature = "crm-jit"))]
pub fn jit_isa(flags: cranelift_codegen::settings::Builder) -> cranelift_codegen::isa::OwnedTargetIsa {
    #[allow(unused_mut)]
    let mut isa = cranelift_native::builder().expect("host ISA not supported");
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if level().as_avx2().is_none() {
        use cranelift_codegen::settings::Configurable;
        const ABOVE_SSE4_2: [&str; 11] = [
            "has_avx", "has_avx2", "has_fma", "has_bmi1", "has_bmi2", "has_lzcnt",
            "has_avx512bitalg", "has_avx512dq", "has_avx512f", "has_avx512vl", "has_avx512vbmi",
        ];
        for f in ABOVE_SSE4_2 {
            isa.set(f, "false").expect("a Cranelift x86 flag");
        }
    }
    isa.finish(cranelift_codegen::settings::Flags::new(flags)).expect("Cranelift target")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_and_unknown_keep_the_level() {
        let l = Level::new();
        assert_eq!(name(cap(l, None)), name(l));
        assert_eq!(name(cap(l, Some("native"))), name(l));
        assert_eq!(name(cap(l, Some("bogus"))), name(l));
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    #[test]
    fn sse4_2_caps_an_avx2_host() {
        let l = Level::new();
        let capped = cap(l, Some("sse4.2"));
        if sse4_2(l).is_some() {
            assert_eq!(name(capped), "sse4.2");
            assert!(capped.as_avx2().is_none());
        } else {
            assert_eq!(name(capped), name(l));
        }
    }

    #[cfg(all(any(target_arch = "x86", target_arch = "x86_64"), any(feature = "jitv2", feature = "rex-jit", feature = "gr4-jit", feature = "gr2-jit")))]
    #[test]
    fn jit_isa_builds_for_the_host() {
        let isa = jit_isa(cranelift_codegen::settings::builder());
        assert_eq!(isa.pointer_bytes(), std::mem::size_of::<usize>() as u8);
    }
}
