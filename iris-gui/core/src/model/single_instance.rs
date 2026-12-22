//! Single-instance guard.
//!
//! A hard crash (abort/SIGKILL) skips `on_exit`/`Drop`, but the kernel still
//! reaps the dead process and frees its TCP ports — so a *crashed* instance
//! needs no cleanup. The case that genuinely lingers is a previous `iris-gui`
//! that is still **alive** (hung, or a forgotten copy): it keeps the monitor /
//! serial ports (8888 / 8880 / 8881) bound, which is what produced the early
//! "AddrInUse" failures.
//!
//! On startup we therefore terminate any still-alive previous instance to
//! reclaim those ports, then record our own PID. The pidfile is removed on
//! clean exit; a stale one left by a crash is harmless (its PID is dead, so we
//! skip it and overwrite). Reclaiming is Unix only; on Windows a shell asks
//! `running_other` first and hands over to the running one instead.

use std::path::PathBuf;

fn pidfile_path() -> Option<PathBuf> {
    crate::model::settings::GuiSettings::data_dir().map(|d| d.join("iris-gui.pid"))
}

/// Reclaim resources from a previous instance (if any), then claim the lock
/// for this process. Call once at startup, before launching the emulator.
pub fn acquire() {
    if cfg!(any(target_os = "ios", target_os = "android")) {
        return; // One copy of an app runs there, and it starts no other programs.
    }
    let Some(path) = pidfile_path() else { return };

    if let Ok(contents) = std::fs::read_to_string(&path) {
        if let Ok(pid) = contents.trim().parse::<i32>() {
            #[cfg(unix)]
            reclaim_previous(pid);
            #[cfg(not(unix))]
            let _ = pid;
        }
    }

    // Record our PID (best effort). Done after reclaim_previous() has confirmed
    // the old process is gone, so it can't remove the file we just wrote.
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let _ = std::fs::write(&path, std::process::id().to_string());
}

/// Another IRIS front end that is running now (egui or the AppKit shell),
/// by its PID, from the pidfile. A shell that must stay single calls this
/// before `acquire` and hands over to that instance instead of starting.
pub fn running_other() -> Option<i32> {
    if cfg!(any(target_os = "ios", target_os = "android")) {
        return None;
    }
    let pid: i32 = std::fs::read_to_string(pidfile_path()?).ok()?.trim().parse().ok()?;
    let me = std::process::id() as i32;
    if pid <= 1 || pid == me {
        return None;
    }
    is_iris_front_end(pid).then_some(pid)
}

/// Whether a process name is one of our front ends. Every shell is listed
/// here: a name missing from it lets two front ends run at once, fighting
/// over the monitor and serial ports and over the same library.
fn is_front_end_name(name: &str) -> bool {
    ["iris-gui", "iris-appkit", "iris-gtk", "iris-win32"].iter().any(|n| name.contains(n))
}

/// Whether `pid` is alive and is one of our front ends (a dead PID may have
/// been reused by an unrelated program).
fn is_iris_front_end(pid: i32) -> bool {
    #[cfg(unix)]
    {
        let comm = std::process::Command::new("ps").args(["-p", &pid.to_string(), "-o", "comm="]).output();
        matches!(&comm, Ok(o) if o.status.success() && is_front_end_name(&String::from_utf8_lossy(&o.stdout)))
    }
    #[cfg(windows)]
    {
        // `tasklist` is to Windows what `ps` is above. CREATE_NO_WINDOW: a GUI
        // process that runs a console program would otherwise flash a window.
        use std::os::windows::process::CommandExt;
        let out = std::process::Command::new("tasklist")
            .args(["/FI", &format!("PID eq {pid}"), "/FO", "CSV", "/NH"])
            .creation_flags(0x0800_0000)
            .output();
        // One CSV line, `"image.exe","pid",...`, or an INFO line when no
        // process has that PID.
        matches!(&out, Ok(o) if o.status.success() && {
            let text = String::from_utf8_lossy(&o.stdout);
            let image = text.trim().split(',').next().unwrap_or("").trim_matches('"').to_ascii_lowercase();
            let listed = text.contains(&format!("\"{pid}\""));
            listed && is_front_end_name(&image)
        })
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = pid;
        false
    }
}

/// Remove the pidfile on clean exit.
pub fn release() {
    if let Some(path) = pidfile_path() {
        let _ = std::fs::remove_file(path);
    }
}

#[cfg(unix)]
fn reclaim_previous(pid: i32) {
    use std::process::Command;
    use std::time::Duration;

    let me = std::process::id() as i32;
    if pid <= 1 || pid == me {
        return;
    }

    // Only act if the PID is alive AND is actually an iris-gui — the OS may
    // have recycled a dead PID to an unrelated program we must not kill.
    let comm = Command::new("ps")
        .args(["-p", &pid.to_string(), "-o", "comm="])
        .output();
    let is_iris = matches!(&comm, Ok(o) if o.status.success()
        && is_front_end_name(&String::from_utf8_lossy(&o.stdout)));
    if !is_iris {
        return;
    }

    log::warn!("terminating previous iris-gui instance (pid {pid}) to reclaim its ports");
    let _ = Command::new("kill").arg(pid.to_string()).status(); // SIGTERM

    // Wait for it to exit (and release its ports) before escalating. SIGTERM
    // makes it stop its machine and flush the disks, which the worker bounds
    // at 5 s (`stop_machine_timed`); allow that and some margin.
    let mut alive = true;
    for _ in 0..80 {
        std::thread::sleep(Duration::from_millis(100));
        let still = Command::new("kill").args(["-0", &pid.to_string()]).status();
        if matches!(still, Ok(s) if !s.success()) {
            alive = false;
            break;
        }
    }
    if alive {
        let _ = Command::new("kill").args(["-9", &pid.to_string()]).status(); // SIGKILL
        // Brief grace for the kernel to tear the process down and free ports.
        std::thread::sleep(Duration::from_millis(200));
    }
}
