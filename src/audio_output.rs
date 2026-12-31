//! Where a digital card's output plays on the host, chosen while it runs.
//!
//! The `audio` entry's `output` says what a machine starts with: the host's
//! default device, one by name, or nothing. [`set`] changes it for the
//! running machine; keeping it is the caller's business.

use std::sync::{Arc, Weak};

use parking_lot::Mutex;

use crate::audio_input::{device_and_first, groups, DEFAULT, OFF};

/// An output that can be moved to another device.
pub trait Speaker: Send + Sync {
    /// The device it plays to and the channel it begins at, from 0.
    fn place(&self) -> (String, usize);
    fn move_to(&self, device: &str, first: usize);
}

/// The outputs of the machine there is, the newest last.
static LIVE: Mutex<Vec<(&'static str, Weak<dyn Speaker>)>> = Mutex::new(Vec::new());
/// The digital outputs there are.
const PORTS: [&str; 2] = ["aes", "adat"];

/// How many channels output `port` has.
pub fn channels(port: &str) -> usize {
    if port == "adat" { 8 } else { 2 }
}

pub fn register(port: &'static str, speaker: Arc<dyn Speaker>) {
    let mut live = LIVE.lock();
    live.retain(|(_, w)| w.strong_count() > 0);
    live.push((port, Arc::downgrade(&speaker)));
}

fn live(port: &str) -> Option<Arc<dyn Speaker>> {
    LIVE.lock().iter().rev().filter(|(p, _)| *p == port).find_map(|(_, w)| w.upgrade())
}

/// Where output `port` plays now. None: the machine has none.
pub fn place(port: &str) -> Option<(String, usize)> {
    live(port).map(|s| s.place())
}

/// Play output `port` to `device`, from its channel `first` on. A device
/// that is not there is silence until it is.
pub fn set(port: &str, device: &str, first: usize) -> Result<(), String> {
    check(device)?;
    live(port).ok_or_else(|| format!("the machine has no {port} output"))?.move_to(device, first);
    Ok(())
}

pub fn check(device: &str) -> Result<(), String> {
    if device.trim().is_empty() { Err("the audio output is off, default or a device's name".into()) } else { Ok(()) }
}

/// Where output `port` can begin in each of the host's devices.
pub fn choices(port: &str) -> Vec<(String, Vec<usize>)> {
    let (device, first) = place(port).unwrap_or((DEFAULT.into(), 0));
    groups(channels(port), &device, first, iris_audio::output_devices_wide())
}

/// The port, device and first channel `audio-output`'s arguments name.
fn parse(args: &[&str]) -> Result<Option<(&'static str, String, usize)>, String> {
    if args.is_empty() {
        return Ok(None);
    }
    let (port, args) = match PORTS.iter().find(|p| **p == args[0]) {
        Some(p) => (*p, &args[1..]),
        None => ("aes", args),
    };
    let (device, first) = device_and_first(args)?;
    Ok(Some((port, device, first)))
}

/// The monitor's `audio-output`: an output's name first, or `aes` is meant.
pub fn command(args: &[&str], w: &mut dyn std::io::Write) -> Result<(), String> {
    if let Some((port, device, first)) = parse(args)? {
        set(port, &device, first)?;
    }
    let on: Vec<_> = PORTS.iter().filter_map(|p| Some((*p, place(p)?))).collect();
    if on.is_empty() {
        return Err("the machine has no digital output".into());
    }
    for (port, (on, first)) in on {
        let _ = match on.as_str() {
            OFF | DEFAULT => writeln!(w, "  {port}: {on}"),
            _ => writeln!(w, "  {port}: {on}, channels {} to {}", first + 1, first + channels(port)),
        };
    }
    for (name, wide) in iris_audio::output_devices_wide() {
        let _ = writeln!(w, "  {name} ({wide} channels)");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fake(Mutex<(String, usize)>);
    impl Speaker for Fake {
        fn place(&self) -> (String, usize) { self.0.lock().clone() }
        fn move_to(&self, device: &str, first: usize) { *self.0.lock() = (device.into(), first); }
    }

    #[test]
    fn the_monitor_names_the_output() {
        // Parsed, not run: machine tests in this binary register real
        // `adat` outputs, and `command` moves the newest one.
        assert_eq!(parse(&["adat", "BlackHole", "16ch", "@9"]), Ok(Some(("adat", "BlackHole 16ch".into(), 8))));
        assert_eq!(parse(&["Desk"]).map(|p| p.map(|(port, ..)| port)), Ok(Some("aes")));
        assert_eq!(parse(&[]), Ok(None));
    }

    #[test]
    fn an_output_moves_while_its_machine_lives() {
        let f = Arc::new(Fake(Mutex::new((DEFAULT.into(), 0))));
        register("test", f.clone());
        assert_eq!(set("test", "Desk", 16), Ok(()));
        assert_eq!(place("test"), Some(("Desk".into(), 16)));
        assert!(choices("test").contains(&("Desk".into(), vec![16])), "listed though it is not there");
        assert!(set("test", " ", 0).is_err());
        drop(f);
        assert!(set("test", OFF, 0).is_err() && place("test").is_none());
    }
}
