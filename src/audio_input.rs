//! Sound from the host for a machine's analog input, chosen while it runs.
//!
//! An `audio` entry's `input` says what a machine starts with: nothing, the
//! host's default input, or one by name (a loopback device brings in another
//! application's sound). [`set`] changes it for the running machine; nothing
//! is written to the configuration. The device is open only while the guest
//! records, so the host shows its microphone in use only then.
//!
//! A digital card's inputs are chosen apart from the analog one, each with
//! the channel of the host's device it begins at.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Weak};

use iris_audio::{Audio, BackendChoice, Input, InputConfig};
use parking_lot::Mutex;

/// The input that is silence.
pub const OFF: &str = "off";
/// The host's default input, followed as it changes.
pub const DEFAULT: &str = "default";
/// The input the toolbar and a plain `audio-source` turn.
const ANALOG: &str = "analog";
/// The highest rate a guest's ADC runs at.
const MAX_RATE: u32 = 96000;

/// The inputs of the machine there is, the newest last.
static LIVE: Mutex<Vec<Weak<Switch>>> = Mutex::new(Vec::new());

struct Switch {
    port: &'static str,
    /// On a card with no analog side; the machine's sound goes through it.
    alone: bool,
    channels: usize,
    source: Mutex<String>,
    /// The device's channel to begin at, from 0.
    first: AtomicUsize,
    turn: AtomicU64,
}

/// One input of a sound chip.
pub struct Microphone {
    switch: Arc<Switch>,
    /// The turn `input` was opened, or failed to open, for.
    opened: Option<u64>,
    input: Option<Input>,
    /// What a test plays into it.
    #[cfg(test)]
    pub tone: Option<(i16, i16)>,
}

impl Microphone {
    /// Set to `source`: [`OFF`], [`DEFAULT`] or a device's name.
    pub fn new(source: &str) -> Self {
        Self::port(ANALOG, 2, source, 0, false)
    }

    /// The input called `port`, `channels` wide from the device's channel `first`.
    pub fn port(port: &'static str, channels: usize, source: &str, first: usize, alone: bool) -> Self {
        let switch = Arc::new(Switch { port, alone, channels, source: Mutex::new(source.into()), first: AtomicUsize::new(first), turn: AtomicU64::new(0) });
        let mut live = LIVE.lock();
        live.retain(|w| w.strong_count() > 0);
        live.push(Arc::downgrade(&switch));
        Self {
            switch,
            opened: None,
            input: None,
            #[cfg(test)]
            tone: None,
        }
    }

    /// Fill `frames` with stereo at `rate`; what has not arrived is silence.
    /// Opens the device if need be. Does not block.
    pub fn read(&mut self, rate: u32, frames: &mut [i16]) {
        #[cfg(test)]
        if let Some((l, r)) = self.tone {
            return frames.chunks_exact_mut(2).for_each(|f| f.copy_from_slice(&[l, r]));
        }
        self.take(rate, frames);
    }

    /// As [`Microphone::read`], full-scale and as many channels as the port has.
    pub fn read_wide(&mut self, rate: u32, frames: &mut [i32]) {
        #[cfg(test)]
        if let Some((l, r)) = self.tone {
            // Each channel its own value, so a test sees where it went.
            let at = |c: usize| if c % 2 == 0 { l } else { r } + 16 * (c / 2) as i16;
            return frames.chunks_exact_mut(self.switch.channels).for_each(|f| f.iter_mut().enumerate().for_each(|(c, s)| *s = i32::from(at(c)) << 16));
        }
        self.take(rate, frames);
    }

    /// Whether a source is chosen: a cable is plugged in.
    pub fn connected(&self) -> bool {
        *self.switch.source.lock() != OFF
    }

    fn take<S: iris_audio::Sample>(&mut self, rate: u32, frames: &mut [S]) {
        let turn = self.switch.turn.load(Ordering::Acquire);
        if self.opened != Some(turn) {
            self.close();
            self.opened = Some(turn);
            self.input = open(&self.switch, rate);
        }
        match &mut self.input {
            Some(input) => {
                if input.rate() != rate {
                    let _ = input.set_rate(rate);
                }
                input.read(frames);
            }
            None => frames.fill(S::from_f32(0.0)),
        }
    }

    /// The guest stopped recording.
    pub fn close(&mut self) {
        self.opened = None;
        if let Some(input) = self.input.take() {
            // It waits for the device to stop; the guest does not. Without a
            // thread for it the closure drops it here.
            let _ = std::thread::Builder::new().name("iris-audio-close".into()).spawn(move || drop(input));
        }
    }
}

fn open(switch: &Switch, rate: u32) -> Option<Input> {
    let source = &*switch.source.lock();
    if source == OFF {
        return None;
    }
    let config = InputConfig {
        name: "IRIS".into(),
        device: (source != DEFAULT).then(|| source.clone()),
        channels: switch.channels,
        first: switch.first.load(Ordering::Acquire),
        rate: rate.clamp(1, MAX_RATE),
        max_rate: MAX_RATE,
        ..Default::default()
    };
    Audio::named(BackendChoice::Default, "IRIS").and_then(|a| a.open_input(config))
        .inspect_err(|e| eprintln!("audio input \"{source}\": {e}"))
        .ok()
}

fn live(port: &str) -> Vec<Arc<Switch>> {
    LIVE.lock().iter().filter_map(Weak::upgrade).filter(|s| s.port == port).collect()
}

/// Turn a digital input to `source`, from the device's channel `first` on.
pub fn set_port(port: &str, source: &str, first: usize) -> Result<(), String> {
    check(source)?;
    let live = live(port);
    if live.is_empty() {
        return Err(format!("the machine has no {port} input"));
    }
    for s in live {
        *s.source.lock() = source.into();
        s.first.store(first, Ordering::Release);
        s.turn.fetch_add(1, Ordering::AcqRel);
    }
    Ok(())
}

/// A digital input as it is now.
pub struct Port {
    pub name: &'static str,
    pub channels: usize,
    /// It is on a card with no analog side.
    pub alone: bool,
    pub source: String,
    /// The device's channel it begins at, from 0.
    pub first: usize,
}

/// The digital inputs there are, the stereo one first.
pub fn ports() -> Vec<Port> {
    let port = |s: Arc<Switch>| Port { name: s.port, alone: s.alone, channels: s.channels, source: s.source.lock().clone(), first: s.first.load(Ordering::Acquire) };
    ["aes", "adat"].iter().filter_map(|p| live(p).pop()).map(port).collect()
}

/// Where a port `channels` wide can begin in each device: one place in a
/// device no wider, else each whole group. A device in use that has gone is
/// listed too.
pub fn port_choices(port: &Port) -> Vec<(String, Vec<usize>)> {
    groups(port.channels, &port.source, port.first, iris_audio::input_devices_wide())
}

pub(crate) fn groups(channels: usize, source: &str, first: usize, devices: Vec<(String, usize)>) -> Vec<(String, Vec<usize>)> {
    let starts = |wide: usize| (0..wide.max(1)).step_by(channels).filter(|f| *f == 0 || f + channels <= wide).collect::<Vec<_>>();
    let mut all: Vec<(String, Vec<usize>)> = Vec::new();
    // Of two with one name (two screens alike) the first is the one opened.
    for (name, wide) in devices {
        if all.iter().all(|d| d.0 != name) {
            all.push((name, starts(wide)));
        }
    }
    if ![OFF, DEFAULT].contains(&source) {
        let at = all.iter().position(|d| d.0 == source).unwrap_or_else(|| {
            all.push((source.to_string(), Vec::new()));
            all.len() - 1
        });
        if !all[at].1.contains(&first) {
            all[at].1.push(first);
            all[at].1.sort();
        }
    }
    all
}

/// `DEVICE @N`: a device and its channel to begin at, counted from 1.
pub(crate) fn device_and_first(words: &[&str]) -> Result<(String, usize), String> {
    match words.split_last() {
        Some((n, rest)) if n.starts_with('@') && !rest.is_empty() => match n[1..].parse::<usize>() {
            Ok(n) if n > 0 => Ok((rest.join(" "), n - 1)),
            _ => Err(format!("{n} is not a channel, counted from 1")),
        },
        _ => Ok((words.join(" "), 0)),
    }
}

/// What the input is set to now. None: the machine records nothing.
pub fn current() -> Option<String> {
    live(ANALOG).last().map(|s| s.source.lock().clone())
}

/// Turn the running machine's input to `source`. The one that is on already
/// is opened anew. A device that is not there is silence until it is.
pub fn set(source: &str) -> Result<(), String> {
    check(source)?;
    let live = live(ANALOG);
    if live.is_empty() {
        return Err("the machine has no sound input".into());
    }
    for s in live {
        *s.source.lock() = source.into();
        s.turn.fetch_add(1, Ordering::AcqRel);
    }
    Ok(())
}

pub fn check(source: &str) -> Result<(), String> {
    if source.trim().is_empty() { Err("the audio input is off, default or a device's name".into()) } else { Ok(()) }
}

/// What there is to choose now, and which of them is on: [`OFF`],
/// [`DEFAULT`], then the host's devices.
pub fn choices() -> (Vec<String>, Option<usize>) {
    list(current().as_deref(), iris_audio::input_devices())
}

fn list(on: Option<&str>, devices: Vec<String>) -> (Vec<String>, Option<usize>) {
    let mut all = vec![OFF.to_string(), DEFAULT.to_string()];
    all.extend(devices);
    let at = on.map(|on| all.iter().position(|c| c == on).unwrap_or_else(|| {
        all.push(on.into());
        all.len() - 1
    }));
    (all, at)
}

/// Say what each digital input is on; returns how many there are.
fn digital(w: &mut dyn std::io::Write) -> usize {
    let all: Vec<_> = ["adat", "aes"].iter().flat_map(|p| live(p)).collect();
    for s in &all {
        let (source, first) = (s.source.lock(), s.first.load(Ordering::Acquire));
        let _ = match source.as_str() {
            OFF => writeln!(w, "  {}: off", s.port),
            _ => writeln!(w, "  {}: {source}, channels {} to {}", s.port, first + 1, first + s.channels),
        };
    }
    all.len()
}

/// The monitor's `audio-source`.
pub fn command(args: &[&str], w: &mut dyn std::io::Write) -> Result<(), String> {
    let (all, on) = choices();
    match args {
        [] => {}
        [port @ ("adat" | "aes"), rest @ ..] => {
            if !rest.is_empty() {
                let (source, first) = device_and_first(rest)?;
                set_port(port, &source, first)?;
            }
            if live(port).is_empty() {
                return Err(format!("the machine has no {port} input"));
            }
            digital(w);
            return Ok(());
        }
        ["next"] => set(&all[on.map_or(0, |i| (i + 1) % all.len())])?,
        [n] if n.parse::<usize>().is_ok() => {
            let i = n.parse::<usize>().expect("just parsed");
            set(i.checked_sub(1).and_then(|i| all.get(i)).ok_or_else(|| format!("no source {n}; there are {}", all.len()))?)?
        }
        words => set(&words.join(" "))?,
    }
    let (all, on) = choices();
    let ports = digital(w);
    if on.is_none() {
        return if ports > 0 { Ok(()) } else { Err("the machine has no sound input".into()) };
    }
    for (i, c) in all.iter().enumerate() {
        let _ = writeln!(w, "{} {} {c}", if on == Some(i) { '*' } else { ' ' }, i + 1);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_list_marks_what_is_on_even_a_device_that_has_gone() {
        let devices = || vec!["Loopback Audio".to_string()];
        assert_eq!(list(None, devices()), (vec![OFF.into(), DEFAULT.into(), "Loopback Audio".into()], None));
        assert_eq!(list(Some("Loopback Audio"), devices()).1, Some(2));
        let (all, on) = list(Some("BlackHole 2ch"), devices());
        assert_eq!((all[3].as_str(), on), ("BlackHole 2ch", Some(3)));
    }

    #[test]
    fn a_digital_input_is_turned_by_itself_and_names_its_channels() {
        assert_eq!(device_and_first(&["BlackHole", "16ch", "@9"]), Ok(("BlackHole 16ch".into(), 8)));
        assert_eq!(device_and_first(&["off"]), Ok(("off".into(), 0)));
        assert!(device_and_first(&["x", "@0"]).is_err() && device_and_first(&["x", "@y"]).is_err());
        let m = Microphone::port("adat", 8, OFF, 0, true);
        assert!(!m.connected());
        let mut out = Vec::new();
        command(&["adat", "BlackHole", "16ch", "@9"], &mut out).unwrap();
        assert!(String::from_utf8(out).unwrap().contains("adat: BlackHole 16ch, channels 9 to 16"));
        assert!(m.connected());
        assert_eq!(m.switch.first.load(Ordering::Acquire), 8);
    }

    #[test]
    fn a_wide_device_is_offered_in_whole_groups() {
        let there = || vec![("Desk".to_string(), 20), ("Loop".to_string(), 2), ("Mic".to_string(), 1), ("Mic".to_string(), 2)];
        assert_eq!(groups(8, OFF, 0, there()), [("Desk".into(), vec![0, 8]), ("Loop".into(), vec![0]), ("Mic".into(), vec![0])]);
        assert_eq!(groups(2, OFF, 0, there())[0].1.len(), 10);
        assert_eq!(groups(8, "Desk", 3, there())[0].1, [0, 3, 8]);
        assert_eq!(groups(2, "Gone", 4, there())[3], ("Gone".into(), vec![4]));
    }

    #[test]
    fn off_is_silence_and_opens_nothing() {
        let mut m = Microphone::new(OFF);
        let mut pcm = [5i16; 8];
        m.read(48000, &mut pcm);
        assert_eq!(pcm, [0; 8]);
        assert!(m.input.is_none());
        assert!(check("").is_err() && check("Loopback Audio").is_ok());
    }
}
