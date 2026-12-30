//! Sound from the host for a machine's analog input, chosen while it runs.
//!
//! An `audio` entry's `input` says what a machine starts with: nothing, the
//! host's default input, or one by name (a loopback device brings in another
//! application's sound). [`set`] changes it for the running machine; nothing
//! is written to the configuration. The device is open only while the guest
//! records, so the host shows its microphone in use only then.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};

use iris_audio::{Audio, BackendChoice, Input, InputConfig};
use parking_lot::Mutex;

/// The input that is silence.
pub const OFF: &str = "off";
/// The host's default input, followed as it changes.
pub const DEFAULT: &str = "default";
/// The highest rate a guest's ADC runs at.
const MAX_RATE: u32 = 96000;

/// The inputs of the machine there is, the newest last.
static LIVE: Mutex<Vec<Weak<Switch>>> = Mutex::new(Vec::new());

struct Switch {
    source: Mutex<String>,
    turn: AtomicU64,
}

/// The analog input of one sound chip.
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
        let switch = Arc::new(Switch { source: Mutex::new(source.into()), turn: AtomicU64::new(0) });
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
        let turn = self.switch.turn.load(Ordering::Acquire);
        if self.opened != Some(turn) {
            self.close();
            self.opened = Some(turn);
            self.input = open(&self.switch.source.lock(), rate);
        }
        match &mut self.input {
            Some(input) => {
                if input.rate() != rate {
                    let _ = input.set_rate(rate);
                }
                input.read(frames);
            }
            None => frames.fill(0),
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

fn open(source: &str, rate: u32) -> Option<Input> {
    if source == OFF {
        return None;
    }
    let config = InputConfig {
        name: "IRIS".into(),
        device: (source != DEFAULT).then(|| source.into()),
        rate: rate.clamp(1, MAX_RATE),
        max_rate: MAX_RATE,
        ..Default::default()
    };
    Audio::named(BackendChoice::Default, "IRIS").and_then(|a| a.open_input(config))
        .inspect_err(|e| eprintln!("audio input \"{source}\": {e}"))
        .ok()
}

fn live() -> Vec<Arc<Switch>> {
    LIVE.lock().iter().filter_map(Weak::upgrade).collect()
}

/// What the input is set to now. None: the machine records nothing.
pub fn current() -> Option<String> {
    live().last().map(|s| s.source.lock().clone())
}

/// Turn the running machine's input to `source`. The one that is on already
/// is opened anew. A device that is not there is silence until it is.
pub fn set(source: &str) -> Result<(), String> {
    check(source)?;
    let live = live();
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

/// The monitor's `audio-source`.
pub fn command(args: &[&str], w: &mut dyn std::io::Write) -> Result<(), String> {
    let (all, on) = choices();
    match args {
        [] => {}
        ["next"] => set(&all[on.map_or(0, |i| (i + 1) % all.len())])?,
        [n] if n.parse::<usize>().is_ok() => {
            let i = n.parse::<usize>().expect("just parsed");
            set(i.checked_sub(1).and_then(|i| all.get(i)).ok_or_else(|| format!("no source {n}; there are {}", all.len()))?)?
        }
        words => set(&words.join(" "))?,
    }
    let (all, on) = choices();
    if on.is_none() {
        return Err("the machine has no sound input".into());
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
    fn off_is_silence_and_opens_nothing() {
        let mut m = Microphone::new(OFF);
        let mut pcm = [5i16; 8];
        m.read(48000, &mut pcm);
        assert_eq!(pcm, [0; 8]);
        assert!(m.input.is_none());
        assert!(check("").is_err() && check("Loopback Audio").is_ok());
    }
}
