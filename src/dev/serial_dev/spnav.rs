//! A host 6DOF device through spacenavd, the free 6DOF daemon, over its Unix
//! socket (`/var/run/spnav.sock`), with no library.
//!
//! spacenavd's original protocol (version 0, which every spacenavd speaks) sends
//! events of eight native-endian 32-bit integers: the type (0 motion, 1 button
//! press, 2 button release), then for motion the six axes (X, Y, Z, Rx, Ry,
//! Rz) and the time since the previous motion in ms, for a button its number
//! from 0. The axes are the device's present deflection, already in
//! spacenavd's frame (the serial Spaceball's) and scaled by its sensitivity
//! setting, so a user's spacenavd settings (sensitivity, dead zones, inverted
//! axes, button remapping) apply to the guest too.
//!
//! With spacenavd running, the guest shares the device with the host's own
//! 6DOF programs.

use super::hid6dof::{SixDofState, SourceShared};

/// spacenavd's socket unless it was built with another.
pub const DEFAULT_SOCKET: &str = "/var/run/spnav.sock";

/// The socket a device path names: `spacenavd` (the default socket) or `spacenavd:SOCKET`; `None` for any other path.
pub fn socket(path: &str) -> Option<&str> {
    match path.trim().strip_prefix("spacenavd")? {
        "" => Some(DEFAULT_SOCKET),
        rest => rest.strip_prefix(':').filter(|s| !s.is_empty()),
    }
}

const UEV_MOTION: i32 = 0;
const UEV_PRESS: i32 = 1;
const UEV_RELEASE: i32 = 2;

/// spacenavd's range for a 3Dconnexion USB device at sensitivity 1: what full deflection gives, about.
const RANGE: i32 = 500;

/// Fold one event into `state`; other event types (protocol 1's device and configuration events) change nothing.
pub fn apply(ev: &[i32; 8], state: &mut SixDofState) {
    match ev[0] {
        UEV_MOTION => state.axes.copy_from_slice(&ev[1..7]),
        UEV_PRESS | UEV_RELEASE if (0..32).contains(&ev[1]) => {
            let bit = 1u32 << ev[1];
            state.buttons = if ev[0] == UEV_PRESS { state.buttons | bit } else { state.buttons & !bit };
        }
        _ => {}
    }
}

/// How often a missing daemon is tried again, and how long a read waits before checking it should stop.
const RETRY: std::time::Duration = std::time::Duration::from_secs(1);
const POLL: std::time::Duration = std::time::Duration::from_millis(200);

/// How long the axes may go without a motion event before they are taken as back at rest.
///
/// spacenavd never reports a device's return to centre. The kernel's input
/// layer drops relative-axis events of value 0, and 3Dconnexion USB devices
/// report their axes as relative, so the report that brings an axis back to 0
/// never reaches spacenavd, and its last motion event keeps a small leftover
/// deflection. A device that is held off centre reports every 8 ms or so, so
/// a pause this long means it was let go.
const SETTLE: std::time::Duration = std::time::Duration::from_millis(100);

/// The axes at rest if they have been quiet for [`SETTLE`]; true when that changed them.
fn settle(state: &mut SixDofState, quiet: std::time::Duration) -> bool {
    if quiet < SETTLE || state.axes == [0; 6] {
        return false;
    }
    state.axes = [0; 6];
    true
}

/// How long the next read may wait: until the axes are due to settle, or [`POLL`] at rest.
fn read_wait(state: &SixDofState, quiet: std::time::Duration) -> std::time::Duration {
    if state.axes == [0; 6] { POLL } else { SETTLE.saturating_sub(quiet).max(std::time::Duration::from_millis(1)) }
}

#[cfg(unix)]
pub(super) fn read_loop(s: &SourceShared, sock: &str) {
    use std::io::Read;
    use std::sync::atomic::Ordering;
    let mut told = false;
    while s.running.load(Ordering::Relaxed) {
        let mut conn = match std::os::unix::net::UnixStream::connect(sock) {
            Ok(c) => c,
            Err(e) => {
                if !told {
                    log::warn!("6DOF: spacenavd at {sock}: {e}; waiting for it");
                    told = true;
                }
                std::thread::sleep(RETRY);
                continue;
            }
        };
        told = false;
        log::info!("6DOF: reading spacenavd at {sock}");
        *s.device.lock() = Some(format!("spacenavd at {sock}"));
        let mut state = SixDofState { range: RANGE, ..SixDofState::default() };
        let (mut buf, mut have) = ([0u8; 32], 0);
        let mut moved = std::time::Instant::now();
        while s.running.load(Ordering::Relaxed) {
            if settle(&mut state, moved.elapsed()) {
                s.set(state);
            }
            let _ = conn.set_read_timeout(Some(read_wait(&state, moved.elapsed())));
            match conn.read(&mut buf[have..]) {
                Ok(0) => {
                    log::warn!("6DOF: spacenavd closed the connection; at rest until it is back");
                    break;
                }
                Ok(n) => {
                    have += n;
                    if have == buf.len() {
                        have = 0;
                        let ev: [i32; 8] = std::array::from_fn(|i| i32::from_ne_bytes(buf[i * 4..i * 4 + 4].try_into().unwrap()));
                        if ev[0] == UEV_MOTION {
                            moved = std::time::Instant::now();
                        }
                        apply(&ev, &mut state);
                        s.set(state);
                    }
                }
                Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut | std::io::ErrorKind::Interrupted) => {}
                Err(e) => {
                    log::warn!("6DOF: spacenavd: {e}; at rest until it is back");
                    break;
                }
            }
        }
        *s.device.lock() = None;
        s.set(SixDofState::default());
    }
}

#[cfg(not(unix))]
pub(super) fn read_loop(_: &SourceShared, _: &str) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_path_names_spacenavd_and_its_socket() {
        assert_eq!(socket("spacenavd"), Some(DEFAULT_SOCKET));
        assert_eq!(socket(" spacenavd:/run/user/1000/spnav.sock"), Some("/run/user/1000/spnav.sock"));
        assert_eq!(socket("spacenavd:"), None);
        assert_eq!(socket("/dev/hidraw1"), None);
        assert_eq!(socket(""), None);
    }

    /// Motion replaces all six axes; buttons count from 0 and set and clear their own bits.
    #[test]
    fn events_fold_into_the_state() {
        let mut s = SixDofState::default();
        apply(&[UEV_MOTION, 1, -2, 3, -4, 5, -6, 16], &mut s);
        assert_eq!(s.axes, [1, -2, 3, -4, 5, -6]);
        apply(&[UEV_PRESS, 0, 1, 0, 0, 0, 0, 0], &mut s);
        apply(&[UEV_PRESS, 20, 1, 0, 0, 0, 0, 0], &mut s);
        assert_eq!(s.buttons, 1 | 1 << 20);
        apply(&[UEV_RELEASE, 0, 0, 0, 0, 0, 0, 0], &mut s);
        assert_eq!(s.buttons, 1 << 20);
        apply(&[UEV_PRESS, 40, 1, 0, 0, 0, 0, 0], &mut s);
        apply(&[3, 1, 2, 3, 4, 5, 6, 7], &mut s);
        assert_eq!((s.axes[0], s.buttons), (1, 1 << 20), "out of range and device events change nothing");
    }

    /// Axes left off centre go to rest once no motion has come for SETTLE; buttons stay, and so does fresh motion.
    #[test]
    fn quiet_axes_settle_to_rest() {
        use std::time::Duration;
        let mut s = SixDofState { axes: [4, 2, 0, 0, 3, -3], buttons: 1, range: RANGE };
        assert!(!settle(&mut s, Duration::from_millis(50)));
        assert_eq!(s.axes, [4, 2, 0, 0, 3, -3], "motion 50 ms ago still holds");
        assert_eq!(read_wait(&s, Duration::from_millis(50)), Duration::from_millis(50), "wake when it is due to settle");
        assert!(settle(&mut s, SETTLE));
        assert_eq!((s.axes, s.buttons), ([0; 6], 1), "settled; a held button stays held");
        assert!(!settle(&mut s, Duration::from_secs(5)), "at rest already: no change to report");
        assert_eq!(read_wait(&s, Duration::from_secs(5)), POLL);
    }

    /// A fake spacenavd: the source connects, takes events split across writes, and goes to rest when it closes.
    #[cfg(unix)]
    #[test]
    fn reads_a_daemon_on_its_socket() {
        use std::io::Write;
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::sync::Arc;
        let dir = std::env::temp_dir().join(format!("iris-spnav-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("spnav.sock");
        let _ = std::fs::remove_file(&path);
        let listener = std::os::unix::net::UnixListener::bind(&path).unwrap();
        let changes = Arc::new(AtomicU64::new(0));
        let c = changes.clone();
        let src = super::super::hid6dof::Source::open(&format!("spacenavd:{}", path.display()), Box::new(move || {
            c.fetch_add(1, Ordering::Relaxed);
        }))
        .unwrap();
        let (mut conn, _) = listener.accept().unwrap();
        let ev: Vec<u8> = [UEV_MOTION, 10, 20, 30, 40, 50, 60, 0].iter().flat_map(|v| v.to_ne_bytes()).collect();
        conn.write_all(&ev[..5]).unwrap();
        conn.flush().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        conn.write_all(&ev[5..]).unwrap();
        assert!(crate::test_board::until(|| src.shared.state.lock().axes == [10, 20, 30, 40, 50, 60]));
        assert!(src.shared.device.lock().as_deref().is_some_and(|d| d.starts_with("spacenavd")));
        assert!(crate::test_board::until(|| src.shared.state.lock().axes == [0; 6]), "rest once motion stops, with spacenavd still there");
        conn.write_all(&ev).unwrap();
        assert!(crate::test_board::until(|| src.shared.state.lock().axes == [10, 20, 30, 40, 50, 60]), "and motion again after that");
        drop(conn);
        assert!(crate::test_board::until(|| src.shared.state.lock().axes == [0; 6]), "rest once spacenavd is gone");
        drop(src);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
