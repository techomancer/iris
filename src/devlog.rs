//! Device logging. The catalogue, the sink and the macros are `iris_base::devlog`; this
//! module adds what needs the machine: patterns that name slots, `--log` and the monitor's `log` command.

use std::sync::Arc;
use crate::config::MachineConfig;
use crate::topology::{DevicePlacement, SlotPoints};
use crate::traits::Device;

pub use iris_base::devlog::*;

/// Turn on what `cfg.debug.log` names, with output to stderr as well as the monitor.
pub fn start(cfg: &MachineConfig) -> Result<(), String> {
    set_slots(cfg);
    DEVLOG.start(&cfg.debug.log)
}

/// The trace points of each slot of `cfg`'s machine.
pub fn slots_of(cfg: &MachineConfig) -> SlotPoints {
    DevicePlacement::lenient(cfg, &cfg.devices).trace_points()
}

/// Let patterns name the slots of `cfg`'s machine.
pub fn set_slots(cfg: &MachineConfig) {
    let slots = slots_of(cfg);
    iris_base::devlog::set_slot_expander(Box::new(move |pattern| with_slots(pattern, &slots)));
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
            let file = dl.file_path().unwrap_or_default();
            writeln!(writer, "{:<8} {:<24}  file", "module", "events").map_err(|e| e.to_string())?;
            writeln!(writer, "{}", "-".repeat(60)).map_err(|e| e.to_string())?;
            for &m in LogModule::ALL {
                let path = if m.to_file() { &file[..] } else { "" };
                writeln!(writer, "{:<8} {:<24}  {}", m.name(), m.describe(devlog_mask(m)), path)
                    .map_err(|e| e.to_string())?;
            }
            writeln!(writer, "\nMonitor clients: {}", dl.sink_count()).map_err(|e| e.to_string())?;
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

    fn picked_in(pattern: &str, slots: Option<&SlotPoints>) -> Vec<(&'static str, u32)> {
        let expand = slots.map(|s| move |p: &str| with_slots(p, s));
        let expand = expand.as_ref().map(|f| f as &dyn Fn(&str) -> Result<String, String>);
        parse_in(pattern, expand).unwrap().into_iter().map(|(m, b)| (m.name(), b)).collect()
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
        // This crate and the ones split out of it.
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        for src in ["src", "iris-base/src", "iris-mem/src", "iris-cpu/src", "iris-display/src", "iris-gr2/src", "iris-kona/src", "iris-crime/src", "iris-mgras/src", "iris-odyssey/src", "iris-ng1/src"].map(|d| root.join(d)) {
            walk(&src, &mut bad);
        }
        assert!(bad.is_empty(), "{bad:#?}");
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
        let before = dl.sink_count();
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
        let after = dl.sink_count();
        assert!(after < before + 5, "{} sinks left by 20 connections", after - before);
    }
}
