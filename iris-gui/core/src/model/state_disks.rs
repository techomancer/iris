//! Whether a saved state still fits the machine's disks.
//!
//! A state holds the guest's memory, and with it the filesystem's idea of
//! what is on the disks. Of the disks themselves it holds only what a raw
//! image's copy-on-write overlay has; a CHD or an image written in place is
//! not in it. Put back over a disk that was written since, the guest carries
//! on from what it remembers and ruins the filesystem.
//!
//! So a state gets a note of the disk files it goes with, their size and the
//! time they were last written, and is compared with them before it is used.

use std::collections::BTreeMap;
use std::path::Path;

use iris::config::MachineConfig;

use super::machines;

/// The state a suspended machine is kept in (`saves/suspended/`): saved as
/// the machine stopped, used up by the next start.
pub const SUSPENDED: &str = "suspended";

/// The note, in the state's folder.
const NOTE: &str = "disks.txt";
/// The note's first line: how the state was made.
const STOPPED: &str = "stopped";
const RAN_ON: &str = "ran-on";
/// The machine was being suspended, and that did not finish: the app was
/// ended, the save failed or the machine did not stop. There is nothing to
/// resume, but its disks were cut off, so it may not simply start either.
const CUT: &str = "cut";

/// A file's size and when it was last written; `None` when it is not there.
type Stamp = Option<(u64, u128)>;

struct Disk {
    path: String,
    /// The state holds what was written to it.
    held: bool,
}

/// The disks the guest writes to. An image read over the network is not one.
fn disks(cfg: &MachineConfig) -> Vec<Disk> {
    let scsi = cfg
        .disks()
        .into_iter()
        .chain(cfg.loop_disks())
        .filter_map(|(_, i)| cfg.devices[i].device.scsi())
        .filter(|d| !d.is_cdrom() && !d.is_daynaport())
        .map(|d| (d.path.clone(), d.overlay));
    scsi.chain(cfg.nvmes().map(|n| (n.path.clone(), n.overlay)))
        .filter(|(p, _)| !p.trim().is_empty() && !iris::http_disk::is_url(p))
        .map(|(path, overlay)| Disk { held: overlay && !iris::chd_disk::is_chd(&path), path })
        .collect()
}

/// Whether a state of this machine holds its disks too, and so can be gone
/// back to after the machine has run on.
pub fn all_held(cfg: &MachineConfig) -> bool {
    disks(cfg).iter().all(|d| d.held)
}

fn stamp(p: &Path) -> Stamp {
    let m = std::fs::metadata(p).ok()?;
    let at = m.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?;
    Some((m.len(), at.as_nanos()))
}

/// The files behind `disk` as they are now, by the name the note has them under.
fn stamps(dir: &Path, disk: &Disk) -> Vec<(String, Stamp)> {
    let mut v = vec![(disk.path.clone(), stamp(&machines::resolve(dir, &disk.path)))];
    if !disk.held && iris::chd_disk::is_chd(&machines::resolve(dir, &disk.path).to_string_lossy()) {
        v.push((format!("{}#diff", disk.path), stamp(&machines::chd_diff(dir, &disk.path))));
    }
    v
}

/// Write the note into `saves/<name>/` of the machine folder `dir`.
/// `stopped`: the machine has not run since the state was saved, so its
/// disks are the state's; otherwise only those the state holds are.
pub fn note(dir: &Path, name: &str, cfg: &MachineConfig, stopped: bool) -> std::io::Result<()> {
    let mut text = String::from(if stopped { STOPPED } else { RAN_ON });
    text.push('\n');
    for d in disks(cfg).iter().filter(|d| stopped || d.held) {
        for (path, s) in stamps(dir, d) {
            let (len, at) = s.map_or_else(|| ("-".into(), "-".into()), |(l, t)| (l.to_string(), t.to_string()));
            text.push_str(&format!("{len}\t{at}\t{path}\n"));
        }
    }
    put(dir, name, &text)
}

/// Note that the machine is about to be suspended. [`note`] replaces this
/// once it has stopped; until then, or if that never comes, it is [`cut`].
pub fn begin(dir: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dir.join("saves").join(SUSPENDED))?;
    put(dir, SUSPENDED, &format!("{CUT}\n"))
}

/// Put the note in place whole: the app can be ended at any moment.
fn put(dir: &Path, name: &str, text: &str) -> std::io::Result<()> {
    let to = dir.join("saves").join(name).join(NOTE);
    let part = to.with_extension("part");
    std::fs::write(&part, text)?;
    std::fs::rename(&part, &to)
}

/// Take the note away: what is in the folder is no whole state from now on.
pub fn forget(dir: &Path, name: &str) {
    let _ = std::fs::remove_file(dir.join("saves").join(name).join(NOTE));
}

fn read(dir: &Path, name: &str) -> Option<(String, BTreeMap<String, Stamp>)> {
    let text = std::fs::read_to_string(dir.join("saves").join(name).join(NOTE)).ok()?;
    let mut lines = text.lines();
    let made = lines.next().unwrap_or(CUT).to_string();
    let files = lines
        .filter_map(|l| {
            let mut f = l.splitn(3, '\t');
            let (len, at, path) = (f.next()?, f.next()?, f.next()?);
            Some((path.to_string(), len.parse().ok().zip(at.parse().ok())))
        })
        .collect();
    Some((made, files))
}

/// Whether the machine in `dir` was suspended and not started since. Also
/// when that did not finish ([`cut`]): it may not start cold unasked.
pub fn suspended(dir: &Path) -> bool {
    read(dir, SUSPENDED).is_some()
}

/// Whether the suspended machine in `dir` has no whole state to resume from.
pub fn cut(dir: &Path) -> bool {
    read(dir, SUSPENDED).is_some_and(|(made, _)| made != STOPPED)
}

/// The disks, by file name, that are not as the state `name` needs them.
/// Empty for a state that is not there: restoring it says so itself.
pub fn changed(dir: &Path, name: &str, cfg: &MachineConfig) -> Vec<String> {
    if !dir.join("saves").join(name).is_dir() {
        return Vec::new();
    }
    let (made, files) = read(dir, name).unwrap_or_default();
    let stopped = made == STOPPED;
    disks(cfg)
        .iter()
        .filter(|d| {
            let mut now = stamps(dir, d).into_iter();
            if d.held {
                // A state from before there were notes says nothing of the base image.
                now.any(|(path, s)| files.get(&path).is_some_and(|then| *then != s))
            } else {
                !stopped || now.any(|(path, s)| files.get(&path) != Some(&s))
            }
        })
        .map(|d| super::summary::file_name(&d.path))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use iris::config::ScsiDeviceConfig;

    fn machine(tag: &str, disk: &str, overlay: bool) -> (machines::testing::TempRoot, MachineConfig) {
        let root = machines::testing::TempRoot::new(tag);
        for s in ["snap", SUSPENDED] {
            std::fs::create_dir_all(root.0.join("saves").join(s)).unwrap();
        }
        std::fs::write(root.0.join(disk), "as saved").unwrap();
        let mut cfg = MachineConfig::default();
        crate::model::hardware::clear_disks(&mut cfg);
        cfg.set_disk(1, ScsiDeviceConfig { path: disk.into(), overlay, ..Default::default() });
        (root, cfg)
    }

    #[test]
    fn a_suspended_state_fits_until_a_disk_is_written() {
        for (disk, beside) in [("a.raw", "a.raw"), ("b.chd", "b.chd"), ("c.chd", "c.diff.chd")] {
            let (root, cfg) = machine("fits", disk, false);
            let dir = &root.0;
            assert!(!suspended(dir), "a folder with no note is no suspended machine");
            note(dir, SUSPENDED, &cfg, true).unwrap();
            assert!(suspended(dir));
            assert_eq!(changed(dir, SUSPENDED, &cfg), Vec::<String>::new());
            let written = if beside == disk { dir.join(disk) } else { machines::chd_diff(dir, disk) };
            std::fs::write(written, "written since").unwrap();
            assert_eq!(changed(dir, SUSPENDED, &cfg), [disk]);
            forget(dir, SUSPENDED);
            assert!(!suspended(dir));
        }
    }

    #[test]
    fn a_suspend_that_did_not_finish_is_no_state_but_no_cold_start_either() {
        let (root, cfg) = machine("cut", "a.raw", false);
        let dir = &root.0;
        std::fs::remove_dir_all(dir.join("saves")).unwrap();
        begin(dir).unwrap();
        assert!(suspended(dir) && cut(dir));
        note(dir, SUSPENDED, &cfg, true).unwrap();
        assert!(suspended(dir) && !cut(dir));
        // A note that lost its text says the same.
        std::fs::write(dir.join("saves").join(SUSPENDED).join(NOTE), "").unwrap();
        assert!(suspended(dir) && cut(dir));
        forget(dir, SUSPENDED);
        assert!(!suspended(dir) && !cut(dir));
    }

    #[test]
    fn a_state_the_machine_ran_on_from_fits_only_disks_it_holds() {
        let (root, cfg) = machine("ran", "a.raw", false);
        note(&root.0, "snap", &cfg, false).unwrap();
        assert!(!all_held(&cfg));
        assert_eq!(changed(&root.0, "snap", &cfg), ["a.raw"]);

        let (root, cfg) = machine("held", "a.raw", true);
        note(&root.0, "snap", &cfg, false).unwrap();
        assert!(all_held(&cfg));
        assert_eq!(changed(&root.0, "snap", &cfg), Vec::<String>::new());
        // Applying the overlay's changes writes the image under it.
        std::fs::write(root.0.join("a.raw"), "changes applied").unwrap();
        assert_eq!(changed(&root.0, "snap", &cfg), ["a.raw"]);
        assert!(changed(&root.0, "no-such-state", &cfg).is_empty());
    }

    #[test]
    fn another_disk_in_the_machine_does_not_fit() {
        let (root, mut cfg) = machine("other", "a.raw", false);
        note(&root.0, SUSPENDED, &cfg, true).unwrap();
        std::fs::write(root.0.join("b.raw"), "as saved").unwrap();
        cfg.set_disk(1, ScsiDeviceConfig { path: "b.raw".into(), ..Default::default() });
        assert_eq!(changed(&root.0, SUSPENDED, &cfg), ["b.raw"]);
    }
}
