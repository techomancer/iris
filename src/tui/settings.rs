//! The file's keys outside its devices and the machine form: paths of the PROM and the battery-backed state, memory,
//! the clock offset, the window, the monitor and debug ports, networking, the sections of each subsystem and what one
//! machine has beyond the shared `[machine]` keys. A catalogue, because many keys are unset by default and so are not
//! in a written file; `every_written_key_is_offered` keeps it in step with what the config writes.

use crate::config::{Dump, MachineConfig, MachineProfile};

/// A key of the file, by its dotted path (`rtc_offset.years`).
pub struct Setting {
    pub key: &'static str,
    /// A value the key takes, to find whether a machine has it: the file is read with it set.
    sample: &'static str,
    pub choices: &'static [&'static str],
    /// What an empty value means, when the machine's default file does not say (an unset key).
    pub hint: &'static str,
    /// Machines (profile names) that use it beyond refusing it; empty for all that read it.
    only: &'static [&'static str],
}

const B: &[&str] = &["true", "false"];
const I2: &[&str] = &["indigo2_ip22", "indigo2_ip28"];
const GIO: &[&str] = &["indy_ip24", "indigo2_ip22", "indigo2_ip28"];

const fn s(key: &'static str, sample: &'static str, choices: &'static [&'static str], hint: &'static str) -> Setting {
    Setting { key, sample, choices, hint, only: &[] }
}

const fn on(only: &'static [&'static str], key: &'static str, sample: &'static str, choices: &'static [&'static str], hint: &'static str) -> Setting {
    Setting { key, sample, choices, hint, only }
}

/// Every key the settings form offers, in the order it shows them.
pub const SETTINGS: &[Setting] = &[
    s("prom", "\"prom.bin\"", &[], "the machine's built-in PROM, or prom.bin / the release's file name in the run directory"),
    s("nvram", "\"nvram.bin\"", &[], ""),
    on(I2, "nveeprom", "\"nveeprom.bin\"", &[], ""),
    s("banks", "[128, 128, 0, 0]", &[], "the machine's: RAM bank sizes in MB"),
    s("rtc_offset.years", "-30", &[], "0 (IRIX 4.0.5 on an Indigo2: -30)"),
    s("rtc_offset.months", "1", &[], "0"),
    s("rtc_offset.days", "1", &[], "0"),
    s("rtc_offset.hours", "1", &[], "0"),
    s("rtc_offset.minutes", "1", &[], "0"),
    s("rtc_offset.seconds", "1", &[], "0"),
    s("machine.console", "\"serial1\"", &["serial1", "serial2", "serial3", "serial4", "l1"], "the machine's own"),
    on(GIO, "machine.gio_timeout_aborts", "false", B, "true (false for IRIX 4.0.5H)"),
    s("machine.emu_id", "1", &[], "0: the generic system id"),
    s("machine.flash", "\"flash.bin\"", &[], "volatile: none kept"),
    s("machine.l1_port", "8882", &[], "8882"),
    s("machine.l1_log", "\"l1.log\"", &[], "none"),
    s("machine.l1_revision", "\"1.48.1\"", &[], "1.48.1"),
    s("machine.brick_serial", "\"EMUN00\"", &[], "EMUN00"),
    s("machine.ps2_input", "true", B, "true"),
    s("machine.usb_input", "true", B, "false"),
    s("machine.controller_store", "\"mmsc.bin\"", &[], "volatile: none kept"),
    s("machine.io_prom", "\"io6prom.img\"", &[], "none"),
    s("machine.mouse", "true", B, "true"),
    s("machine.arcs_fpu", "true", B, "false"),
    s("scale", "2", &["1", "2", "3", "4"], ""),
    s("headless", "true", B, ""),
    s("no_audio", "true", B, ""),
    s("keyboard", "\"iso\"", &["ansi", "iso", "jis"], "ansi"),
    s("renderer", "\"gl\"", &["gl", "wgpu"], ""),
    s("vsync", "true", B, ""),
    s("lock_aspect_ratio", "false", B, ""),
    s("mouse_scroll_pixels_per_line", "40.0", &[], ""),
    s("monitor_port", "8888", &[], "8888"),
    s("gdb_port", "1234", &[], "no GDB stub"),
    s("serial_log", "\"serial.log\"", &[], "none"),
    s("serial_log_overwrite", "true", B, ""),
    s("serial_log_timestamps", "\"wall\"", &["off", "wall", "ecs"], ""),
    s("ci", "true", B, ""),
    s("ci_socket", "\"iris.sock\"", &[], ""),
    s("ci_display", "true", B, ""),
    s("nat_subnet", "\"192.168.0.0/24\"", &[], "192.168.0.0/24"),
    s("network.tftp_dir", "\"tftp\"", &[], "no TFTP server"),
    s("network.rsh_dir", "\"rsh\"", &[], "no rsh server"),
    s("network.nfs_pcap_ip", "\"192.168.0.10\"", &[], "none"),
    s("network.rx_hold", "false", B, "true"),
    s("nfs.shared_dir", "\"shared\"", &[], "no NFS server"),
    s("nfs.version", "\"v3\"", &["auto", "v2", "v3"], "auto"),
    s("port_forward", "[{ proto = \"tcp\", host_port = 2323, guest_port = 23 }]", &[], "none: [{ proto = \"tcp\", host_port = 2323, guest_port = 23 }]"),
    s("vnc.listen", "\"5900\"", &[], "no VNC server"),
    s("vnc.max_fps", "30", &[], "30"),
    s("vnc.password_file", "\"vnc.pass\"", &[], "no password"),
    s("graphics.threads", "3", &[], "VPro 2 workers, O2 3 threads in all"),
    s("graphics.tile", "32", &[], ""),
    s("graphics.raster", "\"cpu\"", &["cpu", "wgpu", "auto"], ""),
    s("graphics.newport_mode", "\"direct\"", &["direct", "readback"], "direct"),
    s("graphics.gpu_backend", "\"auto\"", &["auto", "vulkan", "metal", "dx12", "gl"], ""),
    s("jitv2.threads", "2", &[], "one per CPU, at most 4"),
    s("jitv2.compile", "\"async\"", &["async", "sync"], ""),
    s("jitv2.cache", "true", B, ""),
    s("jitv2.cache_dir", "\"cache\"", &[], "the user cache directory"),
    s("perf.thread_affinity", "true", B, ""),
    s("perf.cpu_core", "0", &[], "automatic"),
    s("perf.rex3_core", "0", &[], "automatic"),
    s("perf.refresh_core", "0", &[], "automatic"),
    s("perf.full_speed_hidden", "true", B, "macOS"),
    s("scsi_deferred_int", "false", B, ""),
    s("debug.log", "\"heart\"", &[], "none"),
    s("debug.startup", "[\"help\"]", &[], "none: a list of monitor commands, [\"cmd\", ...]"),
    s("debug.no_idle", "true", B, ""),
    s("load_elf", "\"a.elf\"", &[], "none"),
    s("cheritest_dump_hook", "true", B, ""),
];

/// The keys the machine form writes, the devices, and older spellings that reading folds into devices (an
/// `[[devices]]` entry of type `ultra64`, `test_device`, `virtio_serial` or `virtio_9p` replaces each).
pub const ELSEWHERE: &[&str] = &[
    "machine.profile", "machine.cpu", "machine.cpus", "machine.nodes", "machine.cache", "machine.prid", "machine.fpu_prid",
    "machine.clock_multiplier", "clock.fixed_mhz", "schema", "devices", "ultra64", "test_device", "test_device_dump",
    "test_device_run_config", "virtio_serial", "virtio_9p",
];

/// `key` of `t`, by its dotted path.
pub fn get<'a>(t: &'a toml::Table, key: &str) -> Option<&'a toml::Value> {
    let (head, rest) = key.split_once('.').map_or((key, None), |(h, r)| (h, Some(r)));
    match (t.get(head)?, rest) {
        (v, None) => Some(v),
        (toml::Value::Table(sub), Some(r)) => get(sub, r),
        _ => None,
    }
}

/// Set (or, with `None`, take out) `key` of `t`; a section left empty goes too.
pub fn set(t: &mut toml::Table, key: &str, v: Option<toml::Value>) -> Result<(), String> {
    match key.split_once('.') {
        None => {
            match v {
                Some(v) => t.insert(key.to_string(), v),
                None => t.remove(key),
            };
        }
        Some((head, rest)) => {
            if v.is_none() && !t.contains_key(head) {
                return Ok(());
            }
            let sub = t.entry(head).or_insert_with(|| toml::Table::new().into()).as_table_mut().ok_or_else(|| format!("[{head}] is not a table"))?;
            set(sub, rest, v)?;
            if sub.is_empty() {
                t.remove(head);
            }
        }
    }
    Ok(())
}

impl Setting {
    /// Whether a file for `profile` takes the key.
    pub fn fits(&self, profile: MachineProfile) -> bool {
        if !self.only.is_empty() && !self.only.contains(&profile.name()) {
            return false;
        }
        let mut t: toml::Table = toml::from_str(&format!("[machine]\nprofile = \"{}\"\n", profile.name())).expect("a profile line");
        let v = toml::from_str::<toml::Table>(&format!("v = {}", self.sample)).ok().and_then(|mut v| v.remove("v")).expect("a sample in TOML");
        set(&mut t, self.key, Some(v)).expect("a path");
        // An `[nfs]` section is read only with the directory it exports.
        if self.key.starts_with("nfs.") && self.key != "nfs.shared_dir" {
            set(&mut t, "nfs.shared_dir", Some("shared".into())).expect("a path");
        }
        toml::to_string(&t).ok().is_some_and(|text| MachineConfig::from_toml_str(&text).is_ok())
    }
}

/// The whole file a default `profile` machine writes: where a key left out takes its default from.
pub fn defaults(profile: MachineProfile) -> toml::Table {
    let cfg = MachineConfig::from_toml_str(&format!("[machine]\nprofile = \"{}\"\n", profile.name())).expect("a default machine");
    cfg.to_toml(Dump::Full).ok().and_then(|t| toml::from_str(&t).ok()).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The dotted keys of `t`; a list of tables (`port_forward`) is one key.
    fn keys(prefix: &str, t: &toml::Table, out: &mut Vec<String>) {
        for (k, v) in t {
            let key = if prefix.is_empty() { k.clone() } else { format!("{prefix}.{k}") };
            match v {
                toml::Value::Table(sub) => keys(&key, sub, out),
                _ => out.push(key),
            }
        }
    }

    #[test]
    fn every_written_key_is_offered() {
        for p in MachineProfile::ALL {
            let mut out = Vec::new();
            keys("", &defaults(p), &mut out);
            for k in out {
                let covered = SETTINGS.iter().any(|s| s.key == k) || ELSEWHERE.iter().any(|e| k == *e || k.starts_with(&format!("{e}.")));
                assert!(covered, "{} writes {k}, which neither form offers: add it to SETTINGS", p.name());
            }
        }
    }

    #[test]
    fn every_setting_is_a_key_some_machine_reads() {
        for s in SETTINGS {
            assert!(MachineProfile::ALL.iter().any(|p| s.fits(*p)), "no machine reads {} = {}", s.key, s.sample);
            for c in s.choices {
                let v = if *c == "true" || *c == "false" || c.parse::<f64>().is_ok() { c.to_string() } else { format!("\"{c}\"") };
                let any = MachineProfile::ALL.iter().any(|p| Setting { sample: Box::leak(v.clone().into_boxed_str()), ..*s }.fits(*p));
                assert!(any, "{} offers {c}, which no machine reads", s.key);
            }
        }
    }

    #[test]
    fn machine_keys_are_offered_where_the_machine_has_them() {
        let fits = |key: &str, p: MachineProfile| SETTINGS.iter().find(|s| s.key == key).unwrap().fits(p);
        assert!(fits("nveeprom", MachineProfile::Indigo2Ip22));
        assert!(!fits("nveeprom", MachineProfile::IndyIp24));
        assert!(fits("machine.mouse", MachineProfile::O2Ip32));
        assert!(!fits("machine.mouse", MachineProfile::IndyIp24));
        assert!(fits("machine.l1_port", MachineProfile::FuelIp34));
        assert!(!fits("machine.l1_port", MachineProfile::OctaneIp30));
        assert!(fits("rtc_offset.years", MachineProfile::Indigo2Ip22));
    }
}
