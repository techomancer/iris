use std::collections::{hash_map::DefaultHasher, HashMap};
use std::fmt;
use std::hash::{BuildHasher, BuildHasherDefault};
use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use parking_lot::Mutex;
use crate::config::MachineConfig;
use crate::topology::{DevicePlacement, SlotPoints};
use crate::trace_writer::TraceWriter;
use crate::traits::Device;

/// The bit of event `name` in a module's `EVENTS` table; a name the table lacks fails the build.
pub const fn event(names: &[&str], name: &str) -> u32 {
    let mut i = 0;
    while i < names.len() {
        if names[i].len() == name.len() {
            let (a, b) = (names[i].as_bytes(), name.as_bytes());
            let mut j = 0;
            while j < a.len() && a[j] == b[j] { j += 1; }
            if j == a.len() { return 1 << i; }
        }
        i += 1;
    }
    panic!("no such event")
}

/// One module's trace state: a bit per named event (all clear is off) and whether its lines go to the file.
struct Point {
    name:   &'static str,
    events: &'static [&'static str],
    /// Every site is `dlog_dev!`, so nothing prints without `--features developer`.
    dev:    bool,
    on:     AtomicU32,
    to_file: AtomicBool,
}

impl Point {
    const fn new(name: &'static str, events: &'static [&'static str], dev: bool) -> Self {
        Self { name, events, dev, on: AtomicU32::new(0), to_file: AtomicBool::new(false) }
    }
}

macro_rules! is_dev {
    () => { false };
    (dev) => { true };
}

// Each module: its name, then its event names (none for a module that is simply on or off).
// `dev` before the name marks a module whose every site is `dlog_dev!`.
macro_rules! catalogue {
    ($($(#[$doc:meta])* $id:ident $($dev:ident)? $name:literal $events:expr,)*) => {
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        #[repr(usize)]
        pub enum LogModule { $($(#[$doc])* $id,)* }

        impl LogModule {
            pub const ALL: &'static [LogModule] = &[$(LogModule::$id),*];
        }

        static POINTS: [Point; LogModule::ALL.len()] = [$(Point::new($name, $events, is_dev!($($dev)?))),*];
    };
}

catalogue! {
    Net "net" &[],
    Hpc3 dev "hpc3" &[],
    Seeq dev "seeq" &[],
    Hal2 dev "hal2" &[],
    Mc "mc" &[],
    Rex3 "rex3" &[],
    Mips dev "mips" crate::cpu::mips_exec::EVENTS,
    Ioc "ioc" &[],
    Scsi "scsi" &[],
    Pdma dev "pdma" crate::dev::hpc3::PDMA_EVENTS,
    Vino dev "vino" &[],
    Dcb dev "dcb" &[],
    Vc2 "vc2" &[],
    Cmap dev "cmap" &[],
    Xmap "xmap" &[],
    Bt445 "bt445" &[],
    Scc dev "scc" &[],
    Ps2 "ps2" &[],
    Rtc "rtc" &[],
    Eeprom "eeprom" &[],
    L1i "l1i" crate::cpu::mips_cache_v2::EVENTS,  // L1 instruction cache: fetch hit/miss, fill, cache ops
    L1d "l1d" crate::cpu::mips_cache_v2::EVENTS,  // L1 data cache: read/write hit/miss, fill, cache ops
    L2c "l2c" crate::cpu::mips_cache_v2::EVENTS,  // L2 unified cache: fill, writeback, invalidate, cache ops
    Ultra "ultra" &[],  // N64 dev board: shm reads/writes, interrupts, register traffic
    /// Second WD33C93A (fullhouse/Indigo2 SCSI controller 1). Kept as a
    /// distinct module (rather than folding into `Scsi`) so it can be
    /// toggled independently of controller 0.
    Scsi1 "scsi1" &[],
    /// HPC3-side motherboard EEPROM (NVRAM/env vars/MAC @ words 0x7D-0x7F,
    /// `nveeprom` command). Kept distinct from `Eeprom` (MC-side CPU
    /// daughtercard chip, `eeprom` command) — the two are separate physical
    /// parts on real hardware, see machine.rs's `eeprom_mc`/`eeprom_hpc3`.
    Nveeprom "nveeprom" &[],
    /// GR2 (XZ / Extreme) graphics: HQ2, GE7, RE3, VC1, XMAP5, Bt457.
    Gr2 dev "gr2" &[],
    /// The Octane's RAD1 PCI audio: rings, status DMA and register accesses
    /// the model does not support.
    Rad1 "rad1" &[],
    /// The Octane's VPro (Odyssey) graphics board: guest accesses the
    /// model does not support.
    Odyssey "odyssey" &[],
    Bedrock "bedrock" &[],
    /// The IP27 node controller: guest accesses the model does not support.
    Hub "hub" &[],
    /// PCI configuration cycles on every bus: who was addressed, what was
    /// read or written, and whether anything answered.
    Pci "pci" &[],
    /// The Octane's Bridge ASIC: register and translation-table accesses,
    /// and transfers a function started that reached no memory.
    Bridge "bridge" &[],
    /// The Octane's HEART: processor-interface register accesses (not
    /// counter reads), interrupt vectors raised and lowered, and bus
    /// accesses nothing answers.
    Heart "heart" &[],
    /// The NVM Express controller: register writes, controller state
    /// changes, and the commands it runs (events `state admin regs io`).
    Nvme "nvme" crate::dev::nvme::EVENTS,
    L1 "l1" &[],
    Usb "usb" &[],
    /// The IP27 module controller (ELSC and the Origin 2000 module), its
    /// configuration NVRAM and its I2C controller: protocol surprises and
    /// refused commands.
    Module "module" &[],
    /// The InfiniteReality (KONA) graphics pipe's host interface: guest
    /// accesses and command words the model does not support.
    Kona "kona" &[],
    /// The ICE1724 audio controller: accesses and values nothing
    /// establishes.
    Ice1724 "ice1724" &[],
    /// The physical bus: accesses that hit the black hole or a bus-error
    /// region, and in a developer build every access.
    Phys "phys" &[],
    /// The O2's audio: every register access and codec operation.
    O2Audio "o2audio" &[],
    /// Devices on serial ports, in every build: each packet through a `hostserial` port and its modem inputs
    /// (`tty`), the emulated Spaceball's commands and answers (`spaceball`), the host 6DOF device's state (`6dof`).
    Serdev "serdev" crate::dev::serial_dev::EVENTS,
}

impl LogModule {
    fn point(self) -> &'static Point { &POINTS[self as usize] }

    pub fn name(self) -> &'static str { self.point().name }

    fn dev_only(self) -> bool { self.point().dev }

    pub fn events(self) -> &'static [&'static str] { self.point().events }

    /// A mask as the names of its events (`on` for a module with none), or `-` when off.
    fn describe(self, mask: u32) -> String {
        if mask == 0 { return "-".to_string(); }
        if self.events().is_empty() { return "on".to_string(); }
        let named: Vec<&str> = self.events().iter().enumerate().filter(|(i, _)| mask >> i & 1 != 0).map(|(_, e)| *e).collect();
        if named.len() == self.events().len() { "all".to_string() } else { named.join("+") }
    }
}

/// True if `s` matches `p`, where `*` in `p` stands for any run of characters.
fn glob(p: &str, s: &str) -> bool {
    match p.split_once('*') {
        None => p == s,
        Some((head, rest)) => s.strip_prefix(head)
            .is_some_and(|s| (0..=s.len()).any(|i| s.is_char_boundary(i) && glob(rest, &s[i..]))),
    }
}

/// The bits of `names` a glob matches.
fn matching(p: &str, names: &[(&str, u32)]) -> u32 {
    names.iter().filter(|(n, _)| glob(p, n)).fold(0, |b, (_, x)| b | x)
}

/// The one pattern grammar for names with a bit each: comma-separated globs, `all` for the set
/// `all`, a leading `-` to remove. A term matching nothing is an error.
pub fn select(pattern: &str, names: &[(&str, u32)], all: u32) -> Result<u32, String> {
    let mut mask = 0;
    for term in pattern.split(',').map(str::trim).filter(|t| !t.is_empty()) {
        let (neg, body) = term.strip_prefix('-').map_or((false, term), |t| (true, t));
        let bits = if body == "all" { all } else { matching(body, names) };
        if bits == 0 {
            return Err(format!("'{term}' matches nothing (have: all, {})", names.iter().map(|n| n.0).collect::<Vec<_>>().join(", ")));
        }
        if neg { mask &= !bits } else { mask |= bits }
    }
    Ok(mask)
}

/// The slots of the machine the monitor and `--log` select against. Tests pass their own map instead.
static SLOTS: Mutex<Option<SlotPoints>> = Mutex::new(None);

/// The trace points of each slot of `cfg`'s machine.
pub fn slots_of(cfg: &MachineConfig) -> SlotPoints {
    DevicePlacement::lenient(cfg, &cfg.devices).trace_points()
}

/// Let patterns name the slots of `cfg`'s machine.
pub fn set_slots(cfg: &MachineConfig) {
    *SLOTS.lock() = Some(slots_of(cfg));
}

/// `pattern` with each slot term (a path or alias, or `NAME.*` where NAME is also a module) replaced by the points of
/// the devices at or under that slot, its `-` carried to each.
fn with_slots(pattern: &str, slots: &SlotPoints) -> Result<String, String> {
    let mut out = Vec::new();
    for term in pattern.split(',').map(str::trim).filter(|t| !t.is_empty()) {
        let (neg, body) = term.strip_prefix('-').map_or((false, term), |t| (true, t));
        let (name, forced) = body.strip_suffix(".*").map_or((body, false), |n| (n, true));
        let module = !forced && (body == "all" || LogModule::ALL.iter().any(|m| glob(body.split('.').next().unwrap_or(""), m.name())));
        // A module name wins over a slot alias only where the slot holds that module: `scsi1` is the Indigo2's
        // second WD33C93A, the Octane's second ISP1040 (module `scsi`) and nothing traceable on the O2.
        let Some(at) = slots.find(name).filter(|at| {
            let own = slots.under(at);
            !module || !own.contains(&name)
        }) else { out.push(term.to_string()); continue };
        let points = slots.under(&at);
        if points.is_empty() {
            return Err(format!("{at} holds nothing a trace point covers"));
        }
        out.extend(points.iter().map(|p| if neg { format!("-{p}") } else { p.to_string() }));
    }
    Ok(out.join(","))
}

/// The points the process-wide slots select for a pattern.
fn parse(pattern: &str) -> Result<Vec<(LogModule, u32)>, String> {
    parse_in(pattern, SLOTS.lock().as_ref())
}

/// The points a pattern selects, as a mask per module: globs over `module.event`.
/// A module with no events is one point.
fn parse_in(pattern: &str, slots: Option<&SlotPoints>) -> Result<Vec<(LogModule, u32)>, String> {
    let pattern = &match slots {
        Some(slots) => with_slots(pattern, slots)?,
        None => pattern.to_string(),
    };
    let mut sel = vec![0u32; LogModule::ALL.len()];
    for term in pattern.split(',').map(str::trim).filter(|t| !t.is_empty()) {
        let (neg, body) = term.strip_prefix('-').map_or((false, term), |t| (true, t));
        let (mp, ep) = if body == "all" { ("*", "*") } else { body.split_once('.').unwrap_or((body, "*")) };
        let mut hit = false;
        for &m in LogModule::ALL {
            let events: Vec<(&str, u32)> = m.events().iter().enumerate().map(|(i, e)| (*e, 1 << i)).collect();
            let bits = if !glob(mp, m.name()) { 0 }
                else if events.is_empty() { (ep == "*") as u32 }
                else { matching(ep, &events) };
            hit |= bits != 0;
            if neg { sel[m as usize] &= !bits } else { sel[m as usize] |= bits }
        }
        if !hit { return Err(format!("No trace point matches '{term}'. Try `help log`")); }
    }
    Ok(LogModule::ALL.iter().map(|&m| (m, sel[m as usize])).filter(|&(_, b)| b != 0).collect())
}

// ── DevLog ───────────────────────────────────────────────────────────────────

/// Generic write+send sink used by DevLog. Holds either a TCP monitor connection
/// or a host stream like stderr (for diagnostic mode).
pub type DevLogWriter = Arc<Mutex<dyn Write + Send>>;

pub struct DevLog {
    /// All currently connected monitor clients (and any host sinks like stderr).
    /// Entries are pruned on write error.
    writers: Mutex<Vec<DevLogWriter>>,
    /// The file the modules `log POINTS file PATH` named write to.
    file:    Mutex<Option<TraceWriter>>,
}

pub static DEVLOG: DevLog = DevLog { writers: Mutex::new(Vec::new()), file: Mutex::new(None) };

pub fn devlog() -> &'static DevLog { &DEVLOG }

impl DevLog {
    /// Register a generic Write+Send sink (e.g. stderr for diagnostic runs).
    pub fn add_sink(&self, sink: DevLogWriter) {
        self.writers.lock().push(sink);
    }

    /// Unregister a sink `add_sink` took, such as a monitor client that hung up.
    pub fn remove_sink(&self, sink: &DevLogWriter) {
        self.writers.lock().retain(|w| !Arc::ptr_eq(w, sink));
    }

    /// Turn the points a pattern names on or off; returns the modules it reached. A module
    /// left with none on also closes its file sink.
    pub fn select(&self, pattern: &str, on: bool) -> Result<Vec<LogModule>, String> {
        let sel = parse(pattern)?;
        for &(m, bits) in &sel {
            if on {
                m.point().on.fetch_or(bits, Ordering::Relaxed);
            } else if m.point().on.fetch_and(!bits, Ordering::Relaxed) & !bits == 0 {
                self.clear_file(m);
            }
        }
        Ok(sel.into_iter().map(|(m, _)| m).collect())
    }

    /// Turn on what `cfg.debug.log` names, with output to stderr as well as the monitor.
    pub fn start(&self, cfg: &MachineConfig) -> Result<(), String> {
        set_slots(cfg);
        let pattern = &cfg.debug.log;
        if pattern.is_empty() { return Ok(()); }
        self.enable(pattern)?;
        self.add_stderr();
        Ok(())
    }

    /// Turn points on for `log ... on` and `--log`. With no sink yet (a `[debug] startup` command runs before any
    /// monitor client), output goes to stderr, as `--log` does.
    fn enable(&self, pattern: &str) -> Result<Vec<LogModule>, String> {
        let sel = parse(pattern)?;
        if !cfg!(feature = "developer") && !sel.is_empty() && sel.iter().all(|(m, _)| m.dev_only()) {
            let names: Vec<_> = sel.iter().map(|(m, _)| m.name()).collect();
            return Err(format!("{} print only in a --features developer build", names.join(", ")));
        }
        let modules = self.select(pattern, true)?;
        if self.writers.lock().is_empty() { self.add_stderr(); }
        Ok(modules)
    }

    fn add_stderr(&self) {
        static STDERR: std::sync::OnceLock<DevLogWriter> = std::sync::OnceLock::new();
        let sink = STDERR.get_or_init(|| Arc::new(Mutex::new(std::io::stderr())));
        let mut writers = self.writers.lock();
        if !writers.iter().any(|w| Arc::ptr_eq(w, sink)) { writers.push(sink.clone()); }
    }

    /// Send the modules' lines to the file at `path` instead of the monitor. One file at a time.
    pub fn set_file(&self, mods: &[LogModule], path: &str) -> Result<(), String> {
        let mut file = self.file.lock();
        match &*file {
            Some(f) if f.path != path => return Err(format!("log file is {}; `log all file off` first", f.path)),
            Some(_) => {}
            None => *file = Some(TraceWriter::create(path).map_err(|e| format!("Cannot open {path}: {e}"))?),
        }
        for m in mods { m.point().to_file.store(true, Ordering::Relaxed); }
        Ok(())
    }

    /// Return a module's lines to the monitor; the file closes with its last module.
    pub fn clear_file(&self, m: LogModule) {
        m.point().to_file.store(false, Ordering::Relaxed);
        if !LogModule::ALL.iter().any(|m| m.point().to_file.load(Ordering::Relaxed)) {
            *self.file.lock() = None;
        }
    }

    /// Wait until every line written so far is in the file.
    pub fn sync(&self) {
        if let Some(f) = &mut *self.file.lock() { f.sync(); }
    }

    /// `sync` for a panic hook: skipped when the panic came from inside a write.
    pub fn try_sync(&self) {
        if let Some(f) = self.file.try_lock().as_deref_mut().and_then(Option::as_mut) { f.sync(); }
    }

    /// Write a log message unconditionally — bypasses the module enabled flag.
    /// Use for output that must interleave with dlog output (e.g. step Exec: lines).
    /// No-ops silently if there are no writers.
    pub fn write_unconditional(&self, args: fmt::Arguments) {
        let msg = fmt::format(args);
        let mut writers = self.writers.lock();
        writers.retain(|w| {
            let mut guard = w.lock();
            write!(guard, "{}\n", msg).is_ok() && guard.flush().is_ok()
        });
    }

    /// Write a log message for a module that is on. Out of line, so the
    /// formatting stays out of the hot function that logs.
    #[cold]
    #[inline(never)]
    pub fn write(&self, m: LogModule, args: fmt::Arguments) {
        // The file takes priority over the monitor.
        if m.point().to_file.load(Ordering::Relaxed) {
            if let Some(f) = &mut *self.file.lock() {
                f.line(format_args!("[{}] {}", m.name(), args));
                return;
            }
        }
        let msg = fmt::format(args);

        // Broadcast to all connected monitor clients; prune dead connections.
        self.writers.lock().retain(|w| {
            let mut guard = w.lock();
            write!(guard, "[{}] {}\n", m.name(), msg).is_ok() && guard.flush().is_ok()
        });
    }
}

/// True if any event of the module is on. One relaxed load of a static.
#[inline(always)]
pub fn devlog_is_active(m: LogModule) -> bool {
    m.point().on.load(Ordering::Relaxed) != 0
}

/// The module's events that are on, as bits of its `EVENTS` table.
#[inline(always)]
pub fn devlog_mask(m: LogModule) -> u32 {
    m.point().on.load(Ordering::Relaxed)
}

/// True if the module's event `ev` (an `EVENTS` bit) is on.
#[inline(always)]
pub fn devlog_on(m: LogModule, ev: u32) -> bool {
    devlog_mask(m) & ev != 0
}

// ── Macros ───────────────────────────────────────────────────────────────────

/// Log to a module, or to one of its events (`dlog!(L1d, CACHE_LOG_MISS, ..)`). One relaxed
/// load when off; output goes to the monitor clients or the module's file sink.
#[macro_export]
macro_rules! dlog {
    ($mod:expr, $ev:ident, $($arg:tt)*) => {
        if $crate::devlog::devlog_on($mod, $ev) {
            $crate::devlog::DEVLOG.write($mod, format_args!($($arg)*));
        }
    };
    ($mod:expr, $($arg:tt)*) => {
        if $crate::devlog::devlog_is_active($mod) {
            $crate::devlog::DEVLOG.write($mod, format_args!($($arg)*));
        }
    };
}

/// Unconditional log — bypasses module enabled flag, goes to all monitor writers.
/// Use when output must interleave with dlog! output on the same connection.
/// No-ops if no writers are connected.
#[macro_export]
macro_rules! dlog_unconditional {
    ($($arg:tt)*) => {
        $crate::devlog::DEVLOG.write_unconditional(format_args!($($arg)*))
    };
}

/// How many times each (call site, key) has said its notice.
static NOTICES: Mutex<HashMap<(&'static str, u32, u64), u64, BuildHasherDefault<DefaultHasher>>> =
    Mutex::new(HashMap::with_hasher(BuildHasherDefault::new()));

#[cfg(test)]
thread_local! {
    /// Makes every notice due on this thread. `NOTICES` is process-wide, so
    /// a test that asserts on what a notice computes (a `describe_fault`
    /// call, say) would otherwise depend on how many notices other tests
    /// raised first at the same site and key. Set it with
    /// [`NoticeAlwaysDue`].
    static NOTICE_ALWAYS_DUE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// While alive, every notice on this thread is due. Test-only.
#[cfg(test)]
pub struct NoticeAlwaysDue(());

#[cfg(test)]
impl NoticeAlwaysDue {
    pub fn new() -> Self {
        NOTICE_ALWAYS_DUE.with(|c| c.set(true));
        Self(())
    }
}

#[cfg(test)]
impl Drop for NoticeAlwaysDue {
    fn drop(&mut self) {
        NOTICE_ALWAYS_DUE.with(|c| c.set(false));
    }
}

/// The count of this notice at `site` and `key`, if it is due: the first four, then each power of two.
pub fn notice_due(site: (&'static str, u32), key: impl std::hash::Hash) -> Option<u64> {
    let key = BuildHasherDefault::<DefaultHasher>::default().hash_one(key);
    let mut seen = NOTICES.lock();
    if seen.len() >= 4096 { seen.clear(); }
    let n = seen.entry((site.0, site.1, key)).or_insert(0);
    *n += 1;
    #[cfg(test)]
    if NOTICE_ALWAYS_DUE.with(|c| c.get()) { return Some(*n); }
    (*n <= 4 || n.is_power_of_two()).then_some(*n)
}

/// Say a notice on stderr, with its count once it repeats.
#[cold]
#[inline(never)]
pub fn notice_say(args: fmt::Arguments, n: u64) {
    if n > 1 { eprintln!("{args} (#{n})") } else { eprintln!("{args}") }
}

/// Say on stderr, in every build, a message a guest can trigger repeatedly: the first four times per
/// call site and `key` (`()` for a site with one thing to say), then at each power of two.
#[macro_export]
macro_rules! notice {
    ($key:expr, $($arg:tt)*) => {
        if let Some(n) = $crate::devlog::notice_due((file!(), line!()), $key) {
            $crate::devlog::notice_say(format_args!($($arg)*), n);
        }
    };
}

/// Hot-path log. Compiles to nothing in non-developer (release) builds.
#[macro_export]
macro_rules! dlog_dev {
    ($($arg:tt)*) => {
        {
            #[cfg(feature = "developer")]
            $crate::dlog!($($arg)*);
        }
    };
}

// ── Device impl for monitor `log` command ────────────────────────────────────

/// The monitor's `log` command, over the global log state.
pub struct LogDevice;

impl Device for LogDevice {
    fn step(&self, _cycles: u64) {}
    fn stop(&self) {}
    fn start(&self) {}
    fn is_running(&self) -> bool { false }

    fn register_commands(&self) -> Vec<(String, String)> {
        let modules: Vec<&str> = LogModule::ALL.iter().map(|m| m.name()).collect();
        let events: String = LogModule::ALL.iter().filter(|m| !m.events().is_empty())
            .map(|m| format!("\n             {} events: {}", m.name(), m.events().join(" "))).collect();
        vec![(
            "log".to_string(),
            format!("[DEV] log <points> <on|off>  |  log <points> file <path|off>  |  log status\n\
             \x20             points: comma-separated globs over module.event, a bare module for all its events,\n\
             \x20             all for everything, a leading - to remove: heart,l1d.*,-l1d.hit\n\
             \x20             a slot (scsi0/t1, xio15/pci0/2) selects its devices' modules; shared ones whole\n\
             \x20             modules: {}{}\n\
             \x20             [DEV] = some of a module's messages appear only in a --features developer build", modules.join(" "), events),
        ), ("display".to_string(), "display verify <on|off>  (compose the frames a board would skip and compare them; slows the display)".to_string())]
    }

    fn execute_command(&self, cmd: &str, args: &[&str], mut writer: Box<dyn std::io::Write + Send>) -> Result<(), String> {
        if cmd == "display" { return crate::display::verify::command(args); }
        if cmd != "log" { return Err(format!("Unknown command: {}", cmd)); }
        let arg0 = args.get(0).copied().unwrap_or("");
        let dl = &DEVLOG;

        if arg0 == "status" {
            dl.sync(); // the file lags until written out; status is where a user looks
            let file = dl.file.lock().as_ref().map(|f| f.path.clone()).unwrap_or_default();
            writeln!(writer, "{:<8} {:<24}  file", "module", "events").map_err(|e| e.to_string())?;
            writeln!(writer, "{}", "-".repeat(60)).map_err(|e| e.to_string())?;
            for &m in LogModule::ALL {
                let path = if m.point().to_file.load(Ordering::Relaxed) { &file[..] } else { "" };
                writeln!(writer, "{:<8} {:<24}  {}", m.name(), m.describe(devlog_mask(m)), path)
                    .map_err(|e| e.to_string())?;
            }
            writeln!(writer, "\nMonitor clients: {}", dl.writers.lock().len()).map_err(|e| e.to_string())?;
            return Ok(());
        }

        let arg2 = args.get(2).copied().unwrap_or("");
        match args.get(1).copied().unwrap_or("") {
            "on" => { dl.enable(arg0)?; }
            "off" => { dl.select(arg0, false)?; }
            "file" if arg2 == "off" || arg2.is_empty() => {
                for (m, _) in parse(arg0)? { dl.clear_file(m); }
            }
            "file" => {
                let mods: Vec<_> = parse(arg0)?.into_iter().map(|(m, _)| m).collect();
                dl.set_file(&mods, arg2)?;
                dl.select(arg0, true)?;
            }
            _ => return Err("Usage: log <points> <on|off|file <path|off>>  |  log status".to_string()),
        }
        writeln!(writer, "log {}", args.join(" ")).map_err(|e| e.to_string())?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn picked(pattern: &str) -> Vec<(&'static str, u32)> {
        picked_in(pattern, None)
    }

    fn picked_in(pattern: &str, slots: Option<&SlotPoints>) -> Vec<(&'static str, u32)> {
        parse_in(pattern, slots).unwrap().into_iter().map(|(m, b)| (m.name(), b)).collect()
    }

    /// Every module's name selects that module alone, and no two share one.
    #[test]
    fn every_module_name_selects_itself() {
        for (i, m) in LogModule::ALL.iter().enumerate() {
            assert_eq!(*m as usize, i);
            assert_eq!(picked(m.name()).iter().map(|p| p.0).collect::<Vec<_>>(), [m.name()]);
        }
    }

    /// The `log` command's help names every module `log` takes.
    #[test]
    fn the_log_help_names_every_module() {
        let help = LogDevice.register_commands().remove(0).1;
        let listed = help.lines().find_map(|l| l.trim().strip_prefix("modules: ")).expect("a modules line");
        let listed: Vec<&str> = listed.split_whitespace().collect();
        for m in LogModule::ALL {
            assert!(listed.contains(&m.name()), "{} is missing from the help", m.name());
        }
    }

    /// An event is its place in the module's table, and a mask names the events it holds.
    #[test]
    fn events_are_bits_by_name() {
        assert_eq!(event(&["a", "bc", "b"], "b"), 4);
        assert_eq!(LogModule::L1d.describe(event(LogModule::L1d.events(), "miss")), "miss");
        assert_eq!(LogModule::L1d.describe(0), "-");
        assert_eq!(LogModule::L1d.describe(0b111), "all");
        assert_eq!(LogModule::Heart.describe(1), "on");
    }

    /// The one pattern grammar: globs over `module.event`, `-` to remove, errors for a miss.
    #[test]
    fn a_pattern_selects_points_by_glob_and_minus() {
        assert_eq!(picked("heart"), [("heart", 1)]);
        assert_eq!(picked("l1d.miss"), [("l1d", 2)]);
        assert_eq!(picked("l1*.hit,-l1i.*"), [("l1d", 1)]);
        assert_eq!(picked("pdma.enet*"), [("pdma", 0b1100_0000_0000)]);
        assert_eq!(picked("all").len(), LogModule::ALL.len());
        assert_eq!(picked("net, -net"), []);
        assert!(parse_in("heart.irq", None).is_err(), "heart has no events");
        assert!(parse_in("nope", None).is_err());
    }

    /// `select` turns points on and off, one at a time.
    #[test]
    fn select_turns_points_on_and_off() {
        let dl = &DEVLOG;
        dl.select("pdma.hal0,pdma.enet1", true).unwrap();
        assert_eq!(devlog_mask(LogModule::Pdma), 1 | 1 << 11);
        dl.select("pdma.hal0", false).unwrap();
        assert!(devlog_on(LogModule::Pdma, 1 << 11) && !devlog_on(LogModule::Pdma, 1));
        dl.select("pdma", false).unwrap();
        assert!(!devlog_is_active(LogModule::Pdma));
    }

    /// Every pattern the docs show (`--log P`, `log = "P"`, `log P on|off`) parses.
    #[test]
    fn the_documented_patterns_parse() {
        let mut seen = 0;
        for doc in [include_str!("../debug.md"), include_str!("../HELP.md"), include_str!("../FEATURES.md")] {
            for line in doc.lines() {
                let mut found = Vec::new();
                if let Some((_, r)) = line.split_once("--log ") { found.extend(r.split_whitespace().next()); }
                if let Some(r) = line.trim_start_matches("# ").strip_prefix("log = \"") { found.extend(r.split('"').next()); }
                for (r, _) in line.match_indices("`log ") {
                    let t = line[r + 5..].split(|c: char| c == ' ' || c == '`').next().unwrap_or("");
                    if line[r + 5 + t.len()..].starts_with(" on") || line[r + 5 + t.len()..].starts_with(" off") { found.push(t); }
                }
                for p in found.into_iter().filter(|p| !p.starts_with('<')) {
                    let p = p.trim_matches(|c| c == '`' || c == ',');
                    assert!(parse_in(p, None).is_ok(), "{p:?}: {:?}", parse_in(p, None));
                    seen += 1;
                }
            }
        }
        assert!(seen >= 4, "found only {seen} patterns");
    }

    /// A slot names the points of the devices at or under it: per controller where the model is per instance,
    /// the whole module where it is shared, and `-` removes.
    #[test]
    fn a_slot_selects_the_points_of_its_devices() {
        use crate::config::{GraphicsBoard, MachineProfile};
        let on = |profile, board| {
            let mut cfg = MachineConfig::default();
            cfg.machine.profile = profile;
            cfg.set_graphics(Some(crate::devices::BoardConfig::new(board)));
            slots_of(&cfg)
        };
        let indy = on(MachineProfile::Indigo2Ip22, GraphicsBoard::Newport);
        assert_eq!(with_slots("hpc3/c0", &indy).unwrap(), "scsi,pdma.scsi0");
        assert_eq!(with_slots("scsi1,-scsi0/t4", &indy).unwrap(), "scsi1,-scsi,-pdma.scsi0");
        assert_eq!(picked_in("hpc3/c1", Some(&indy)), [("pdma", 1 << 9), ("scsi1", 1)]);
        assert_eq!(with_slots("hpc3", &indy).unwrap(), "hpc3", "a module name is the module");
        assert_eq!(with_slots("scsi1", &indy).unwrap(), "scsi1", "the Indigo2's second controller has the module");
        assert!(with_slots("hpc3.*", &indy).unwrap().starts_with("hpc3,pdma,seeq,hal2,nveeprom,"));
        assert_eq!(with_slots("gfx", &indy).unwrap(), "rex3,vc2,cmap,xmap,bt445,dcb");
        let octane = on(MachineProfile::OctaneIp30, GraphicsBoard::V12);
        assert_eq!(with_slots("slot_b", &octane).unwrap(), "odyssey");
        assert_eq!(with_slots("xio15/pci0/2,-xio15/pci0/3", &octane).unwrap(), "ioc,-rad1");
        assert_eq!(with_slots("scsi1/t3", &octane).unwrap(), "scsi", "both ISP1040s share one module");
        assert_eq!(with_slots("scsi1", &octane).unwrap(), "scsi", "no scsi1 module on an Octane");
        assert!(with_slots("scsi1", &on(MachineProfile::O2Ip32, GraphicsBoard::Newport)).unwrap_err().contains("holds nothing"));
        assert!(with_slots("slot_a", &octane).unwrap_err().contains("holds nothing"));
        assert_eq!(with_slots("nonesuch", &octane).unwrap(), "nonesuch");
    }

    /// `log ... on` with no monitor client (a `[debug] startup` command) reaches stderr, as `--log` does.
    #[test]
    fn log_on_with_no_sink_adds_stderr() {
        let dl = DevLog { writers: Mutex::new(Vec::new()), file: Mutex::new(None) };
        dl.enable("heart").unwrap();
        dl.add_stderr();
        assert_eq!(dl.writers.lock().len(), 1);
        dl.select("heart", false).unwrap();
    }

    /// A point compiled out of this build is an error, not a silent success.
    #[test]
    #[cfg(not(feature = "developer"))]
    fn log_on_for_a_developer_only_module_is_an_error() {
        let r = LogDevice.execute_command("log", &["hal2", "on"], Box::new(std::io::sink()));
        assert!(r.unwrap_err().contains("--features developer"));
        assert!(!devlog_is_active(LogModule::Hal2));
    }

    /// A module marked `dev` may not have a plain `dlog!` site, which prints in every build.
    #[test]
    fn dev_modules_have_no_plain_dlog_site() {
        fn walk(d: &std::path::Path, bad: &mut Vec<String>) {
            for e in std::fs::read_dir(d).unwrap().map(Result::unwrap) {
                let p = e.path();
                if p.is_dir() { walk(&p, bad); continue; }
                if p.extension().is_none_or(|x| x != "rs") || p.ends_with("devlog.rs") { continue; }
                let text = std::fs::read_to_string(&p).unwrap();
                for (at, _) in text.match_indices("dlog!(") {
                    let arg = text[at + 6..].split(',').next().unwrap().trim();
                    let id = arg.rsplit("::").next().unwrap();
                    if LogModule::ALL.iter().any(|m| m.dev_only() && format!("{m:?}") == id) { bad.push(format!("{}: dlog!({arg}", p.display())); }
                }
            }
        }
        assert_eq!(LogModule::ALL.iter().filter(|m| m.dev_only()).count(), 10, "update with the catalogue's `dev` marks");
        let mut bad = Vec::new();
        walk(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src"), &mut bad);
        assert!(bad.is_empty(), "{bad:#?}");
    }

    /// A notice is said the first four times, then at powers of two, and a different key starts over.
    #[test]
    fn a_notice_is_said_a_few_times_and_the_next_key_still_is() {
        let said: Vec<u64> = (0..10).filter_map(|_| notice_due(("test", 1), ("read32", 0x1000u32))).collect();
        assert_eq!(said, [1, 2, 3, 4, 8]);
        assert_eq!(notice_due(("test", 1), ("read32", 0x1004u32)), Some(1));
    }

    /// Two modules share one file, in order; an idle tail reaches it on `sync`, and a second path is refused.
    #[test]
    fn modules_share_one_file() {
        let path = std::env::temp_dir().join(format!("devlog_{}.txt", std::process::id()));
        let path = path.to_str().unwrap();
        let dl = DevLog { writers: Mutex::new(Vec::new()), file: Mutex::new(None) };
        dl.set_file(&[LogModule::Net, LogModule::Seeq], path).unwrap();
        dl.write(LogModule::Net, format_args!("a"));
        dl.write(LogModule::Seeq, format_args!("b"));
        assert!(dl.set_file(&[LogModule::Net], "/nonexistent/x").unwrap_err().starts_with("log file is "));
        dl.sync();
        assert_eq!(std::fs::read_to_string(path).unwrap(), "[net] a\n[seeq] b\n");
        dl.clear_file(LogModule::Net);
        dl.clear_file(LogModule::Seeq);
        let _ = std::fs::remove_file(path);
    }

    /// A monitor connection's log sink holds a handle on its socket. One left
    /// behind after the client hangs up is a file descriptor until a log line
    /// happens to fail on it, and with no module logging that is never: a
    /// harness that opens a connection per command runs out of descriptors.
    #[test]
    fn a_monitor_connection_takes_its_log_sink_away() {
        use std::io::{Read, Write};
        use std::net::TcpStream;
        let dl = &DEVLOG;
        let monitor = Arc::new(crate::monitor::Monitor::new());
        monitor.clone().start_server("127.0.0.1:0".to_string());
        let addr = monitor.bound_addr().expect("bound");
        let before = dl.writers.lock().len();
        for _ in 0..20 {
            let mut s = TcpStream::connect(addr).unwrap();
            s.set_read_timeout(Some(std::time::Duration::from_secs(5))).unwrap();
            s.write_all(b"quit\n").unwrap();
            let mut sink = Vec::new();
            s.read_to_end(&mut sink).expect("the monitor hung up");
        }
        monitor.shutdown();
        // Other tests' connections may come and go meanwhile; twenty left
        // behind cannot hide in that.
        let after = dl.writers.lock().len();
        assert!(after < before + 5, "{} sinks left by 20 connections", after - before);
    }
}
