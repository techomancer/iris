//! Every environment variable IRIS reads, in one place.
//!
//! The variables are the statics in [`vars`], each with its name, kind,
//! default and a line on what it does; [`ALL`] lists them for the `iris
//! --env` listing and for `clanker/env.md`, which a test keeps equal to this
//! table. Code reads a variable through its static, never through
//! `std::env::var` (a test in `iris-checks` refuses an `IRIS_` name read any
//! other way).
//!
//! A variable is read from the process environment the first time anything
//! asks for it, or by [`init`], which the front ends call at startup so a
//! listing shows every value. After that a read is one atomic load (flags
//! and integers) or a `OnceLock` read (text): no lock, so hot paths may read
//! them directly. A later `std::env::set_var` is not seen; code that changes
//! a value at run time (the GUI turning the pixel JITs off, a test) calls
//! [`Flag::set`] or [`Int::set`].
//!
//! Names are `IRIS_<AREA>_<WHAT>`. A flag that is on by default is turned
//! off with `0`; there are no `NO_` names. Flag values: unset means the
//! default; empty, `0`, `off`, `false` and `no` mean off; anything else
//! means on. Integers are decimal or `0x` hex. Text is taken as written;
//! empty counts as unset.

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::OnceLock;

mod vars;
pub use vars::*;

/// What a variable belongs to, for the listing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Area {
    /// The CPU interpreter and the host it runs on.
    Cpu,
    /// The MIPS JIT (jitv2).
    Jit,
    /// The idle park.
    Idle,
    /// Guest memory mapping.
    Mem,
    /// Every graphics board.
    Gfx,
    /// Newport (REX3).
    Rex,
    /// GR2 (XZ, Extreme).
    Gr2,
    /// IMPACT (MGRAS).
    Mgras,
    /// The O2's CRIME and its rendering engine.
    Crime,
    /// VPro (Odyssey).
    Vpro,
    /// InfiniteReality (KONA).
    Kona,
    /// The host GPU raster (wgpu).
    Wgpu,
    /// Host OpenGL pass-through (hostgl).
    HostGl,
    /// Sound and MIDI.
    Audio,
    /// Disks, snapshots, the machine's life cycle.
    Machine,
    /// The network stack and its services.
    Net,
    /// Remote access: the CI socket and VNC.
    Remote,
    /// Diagnostics.
    Debug,
    /// Tests, replays and benchmarks.
    Test,
}

impl Area {
    pub fn name(self) -> &'static str {
        match self {
            Area::Cpu => "CPU",
            Area::Jit => "JIT",
            Area::Idle => "Idle park",
            Area::Mem => "Memory",
            Area::Gfx => "Graphics",
            Area::Rex => "Newport (REX3)",
            Area::Gr2 => "GR2",
            Area::Mgras => "IMPACT (MGRAS)",
            Area::Crime => "O2 (CRIME)",
            Area::Vpro => "VPro",
            Area::Kona => "InfiniteReality (KONA)",
            Area::Wgpu => "Host GPU (wgpu)",
            Area::HostGl => "Host OpenGL (hostgl)",
            Area::Audio => "Audio",
            Area::Machine => "Machine",
            Area::Net => "Network",
            Area::Remote => "Remote access",
            Area::Debug => "Diagnostics",
            Area::Test => "Tests, replays and benchmarks",
        }
    }
}

/// The process environment's value, `None` when unset or empty.
fn raw(name: &str) -> Option<String> {
    std::env::var_os(name).map(|v| v.to_string_lossy().into_owned()).filter(|v| !v.is_empty())
}

/// A flag's value as written: off for `0`, `off`, `false`, `no`.
pub fn parse_flag(v: &str) -> bool {
    !matches!(v.trim().to_ascii_lowercase().as_str(), "" | "0" | "off" | "false" | "no")
}

/// An integer as written: decimal or `0x` hex.
pub fn parse_int(v: &str) -> Option<u64> {
    let v = v.trim();
    match v.strip_prefix("0x").or_else(|| v.strip_prefix("0X")) {
        Some(h) => u64::from_str_radix(h, 16).ok(),
        None => v.parse().ok(),
    }
}

const UNREAD: u8 = 0;

/// An on/off switch.
pub struct Flag {
    pub name: &'static str,
    pub area: Area,
    pub default: bool,
    pub help: &'static str,
    /// UNREAD, then 1 (off) or 2 (on).
    v: AtomicU8,
}

impl Flag {
    pub const fn new(name: &'static str, area: Area, default: bool, help: &'static str) -> Self {
        Self { name, area, default, help, v: AtomicU8::new(UNREAD) }
    }

    /// Whether it is on.
    #[inline]
    pub fn on(&self) -> bool {
        match self.v.load(Ordering::Relaxed) {
            UNREAD => self.load(),
            v => v == 2,
        }
    }

    #[cold]
    fn load(&self) -> bool {
        let on = raw(self.name).map_or(self.default, |v| parse_flag(&v));
        // A racing first read reads the same environment; a `set` in between wins.
        let _ = self.v.compare_exchange(UNREAD, if on { 2 } else { 1 }, Ordering::Relaxed, Ordering::Relaxed);
        self.v.load(Ordering::Relaxed) == 2
    }

    /// Whether the environment set it (to anything).
    pub fn is_set(&self) -> bool {
        raw(self.name).is_some()
    }

    /// Change it for the rest of the run.
    pub fn set(&self, on: bool) {
        self.v.store(if on { 2 } else { 1 }, Ordering::Relaxed);
    }

    fn value(&self) -> String {
        (if self.on() { "on" } else { "off" }).into()
    }
}

/// A number.
pub struct Int {
    pub name: &'static str,
    pub area: Area,
    pub help: &'static str,
    /// UNREAD, then 1 (unset) or 2 (`n` holds it).
    state: AtomicU8,
    n: AtomicU64,
}

impl Int {
    pub const fn new(name: &'static str, area: Area, help: &'static str) -> Self {
        Self { name, area, help, state: AtomicU8::new(UNREAD), n: AtomicU64::new(0) }
    }

    /// The value, if set.
    #[inline]
    pub fn get(&self) -> Option<u64> {
        let s = match self.state.load(Ordering::Acquire) {
            UNREAD => self.load(),
            s => s,
        };
        (s == 2).then(|| self.n.load(Ordering::Relaxed))
    }

    /// The value, or `default` when unset.
    #[inline]
    pub fn or(&self, default: u64) -> u64 {
        self.get().unwrap_or(default)
    }

    #[cold]
    fn load(&self) -> u8 {
        let v = raw(self.name).and_then(|v| {
            let n = parse_int(&v);
            if n.is_none() {
                eprintln!("iris: {}={v:?} is not a number; ignored", self.name);
            }
            n
        });
        if let Some(n) = v {
            self.n.store(n, Ordering::Relaxed);
        }
        let _ = self.state.compare_exchange(UNREAD, if v.is_some() { 2 } else { 1 }, Ordering::Release, Ordering::Relaxed);
        self.state.load(Ordering::Acquire)
    }

    /// Change it for the rest of the run (`None` unsets it).
    pub fn set(&self, v: Option<u64>) {
        if let Some(n) = v {
            self.n.store(n, Ordering::Relaxed);
        }
        self.state.store(if v.is_some() { 2 } else { 1 }, Ordering::Release);
    }

    fn value(&self) -> String {
        self.get().map_or_else(|| "unset".into(), |n| n.to_string())
    }
}

/// A word or a path.
pub struct Text {
    pub name: &'static str,
    pub area: Area,
    pub help: &'static str,
    v: OnceLock<Option<String>>,
}

impl Text {
    pub const fn new(name: &'static str, area: Area, help: &'static str) -> Self {
        Self { name, area, help, v: OnceLock::new() }
    }

    /// The value, if set and not empty.
    #[inline]
    pub fn get(&self) -> Option<&str> {
        self.v.get_or_init(|| raw(self.name)).as_deref()
    }

    /// Whether it is set to `word` (ASCII case ignored).
    pub fn is(&self, word: &str) -> bool {
        self.get().is_some_and(|v| v.eq_ignore_ascii_case(word))
    }

    /// Give it a value before anything has read it (the GUI at startup).
    /// Returns false, changing nothing, once it has been read.
    pub fn set_first(&self, v: impl Into<String>) -> bool {
        self.v.set(Some(v.into()).filter(|v| !v.is_empty())).is_ok()
    }

    fn value(&self) -> String {
        self.get().map_or_else(|| "unset".into(), |v| format!("{v:?}"))
    }
}

/// One variable, for the listing.
#[derive(Clone, Copy)]
pub enum Var {
    Flag(&'static Flag),
    Int(&'static Int),
    Text(&'static Text),
}

impl Var {
    pub fn name(self) -> &'static str {
        match self {
            Var::Flag(v) => v.name,
            Var::Int(v) => v.name,
            Var::Text(v) => v.name,
        }
    }

    pub fn area(self) -> Area {
        match self {
            Var::Flag(v) => v.area,
            Var::Int(v) => v.area,
            Var::Text(v) => v.area,
        }
    }

    pub fn help(self) -> &'static str {
        match self {
            Var::Flag(v) => v.help,
            Var::Int(v) => v.help,
            Var::Text(v) => v.help,
        }
    }

    /// The kind and, for a flag, its default: `flag (on)`, `number`, `text`.
    pub fn kind(self) -> &'static str {
        match self {
            Var::Flag(f) if f.default => "flag (on)",
            Var::Flag(_) => "flag (off)",
            Var::Int(_) => "number",
            Var::Text(_) => "text",
        }
    }

    /// The value in effect, as `iris --env` prints it.
    pub fn value(self) -> String {
        match self {
            Var::Flag(v) => v.value(),
            Var::Int(v) => v.value(),
            Var::Text(v) => v.value(),
        }
    }

    /// Whether the environment sets it.
    pub fn is_set(self) -> bool {
        raw(self.name()).is_some()
    }
}

/// Read every variable now: values set later with `std::env::set_var` are
/// not seen. The front ends call this at startup.
pub fn init() {
    for v in ALL {
        let _ = v.value();
    }
}

/// Every variable with its value, one a line, grouped by area; `all` lists
/// the unset ones too.
pub fn listing(all: bool) -> String {
    use std::fmt::Write;
    let mut vars: Vec<Var> = ALL.to_vec();
    vars.sort_by_key(|v| (v.area(), v.name()));
    let mut out = String::new();
    let mut area = None;
    for v in vars {
        if !all && !v.is_set() {
            continue;
        }
        if area != Some(v.area()) {
            area = Some(v.area());
            let _ = writeln!(out, "{}:", v.area().name());
        }
        let _ = writeln!(out, "  {:<30} {:<10} {}", v.name(), v.value(), v.help());
    }
    out
}

/// The table `clanker/env.md` holds, generated from [`ALL`].
pub fn markdown() -> String {
    use std::fmt::Write;
    let mut vars: Vec<Var> = ALL.to_vec();
    vars.sort_by_key(|v| (v.area(), v.name()));
    let mut out = String::from(
        "# Environment variables\n\n\
         Generated from `iris-env/src/vars.rs` by `cargo run -p iris-env > clanker/env.md`;\n\
         a test fails when the two differ. Edit the table there, not here.\n\n\
         Every variable is `IRIS_<AREA>_<WHAT>`, read once, the first time it is\n\
         needed. `iris --env` prints the ones set and their values (`--env all`:\n\
         every one). Flags: unset is the default shown; `0`, `off`, `false`, `no`\n\
         and empty are off, anything else on. Numbers are decimal or `0x` hex.\n",
    );
    let mut area = None;
    for v in vars {
        if area != Some(v.area()) {
            area = Some(v.area());
            let _ = write!(out, "\n## {}\n\n| Variable | Kind | What it does |\n|---|---|---|\n", v.area().name());
        }
        let _ = writeln!(out, "| `{}` | {} | {} |", v.name(), v.kind(), v.help().replace('|', "\\|"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_parse_the_usual_words() {
        for off in ["", "0", "off", "OFF", "false", "no", " 0 "] {
            assert!(!parse_flag(off), "{off:?}");
        }
        for on in ["1", "on", "yes", "true", "anything"] {
            assert!(parse_flag(on), "{on:?}");
        }
    }

    #[test]
    fn integers_are_decimal_or_hex() {
        assert_eq!(parse_int("42"), Some(42));
        assert_eq!(parse_int("0x2a"), Some(42));
        assert_eq!(parse_int("forty"), None);
    }

    #[test]
    fn names_are_unique_and_prefixed() {
        let mut seen = std::collections::BTreeSet::new();
        for v in ALL {
            let n = v.name();
            assert!(n.starts_with("IRIS_"), "{n} lacks the IRIS_ prefix");
            assert!(!n.contains("_NO_") && !n.starts_with("IRIS_NO"), "{n}: name the thing a flag turns on, default it on");
            assert!(n.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_'), "{n}");
            assert!(seen.insert(n), "{n} is listed twice");
            assert!(!v.help().is_empty(), "{n} has no help");
        }
    }

    #[test]
    fn set_overrides_the_environment() {
        static F: Flag = Flag::new("IRIS_TEST_ENV_SELF_FLAG", Area::Test, true, "x");
        assert!(F.on());
        F.set(false);
        assert!(!F.on());
        static I: Int = Int::new("IRIS_TEST_ENV_SELF_INT", Area::Test, "x");
        assert_eq!(I.or(7), 7);
        I.set(Some(3));
        assert_eq!(I.get(), Some(3));
    }

    /// `clanker/env.md` is this table. Regenerate it with
    /// `cargo run -p iris-env > clanker/env.md`.
    #[test]
    fn the_clanker_table_is_current() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../clanker/env.md");
        let have = std::fs::read_to_string(path).unwrap_or_default();
        assert!(have == markdown(), "clanker/env.md is stale: run `cargo run -p iris-env > clanker/env.md`");
    }
}
