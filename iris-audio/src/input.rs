//! Input streams: what the host captures, at the guest's rate.
//!
//! Input is output turned round. The backend's thread hands captured
//! device-rate frames to the recorder, a [`Capture`]; it converts them to
//! the guest's rate, bending the ratio a little to follow the guest's clock,
//! and queues them in a ring. The guest's thread takes them with
//! [`Input::read`] and gets silence when the ring is empty.
//!
//! The ring holds [`InputConfig::buffer`] on average. After it has run dry
//! the guest hears silence until that much is there again, so that a late
//! host costs one gap and not a crackle. A guest that stopped reading finds
//! what is new, not what is old.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use std::time::Duration;

use rtrb::{Consumer, Producer, RingBuffer};

use crate::Error;
use crate::backend::{Backend, Capture, CaptureInfo, InputRequest, StreamHandle};
use crate::format::{DeviceFormat, MAX_CHANNELS, Sample};
use crate::resample::Resampler;

/// The most the clock follower bends the rate.
const MAX_ADJUST: f64 = 0.005;
/// The adjustment for each second the ring is off its level.
const FOLLOW_GAIN: f64 = 0.25;
/// The share of a new level in the smoothed one, for each buffer.
const LEVEL_SMOOTH: f64 = 0.02;

/// How to open an input stream.
#[derive(Clone, Debug)]
pub struct InputConfig {
    /// The stream's name in the host's mixer.
    pub name: String,
    /// The host's device by its name ([`crate::input_devices`]), or `None`
    /// for the default one, followed as it changes.
    pub device: Option<String>,
    /// Samples per guest frame.
    pub channels: usize,
    /// The device's channel the first of them is, from 0.
    pub first: usize,
    /// The rate the guest's ADC runs at now.
    pub rate: u32,
    /// The highest rate the guest will ever set.
    pub max_rate: u32,
    /// How much captured sound to hold for the guest: the margin against
    /// the guest reading in bursts, and the latency the library adds.
    pub buffer: Duration,
    /// How much the device should buffer, or `None` for the backend's
    /// low-latency default.
    pub device_latency: Option<Duration>,
}

impl Default for InputConfig {
    fn default() -> Self {
        Self {
            name: "iris-audio".into(),
            device: None,
            channels: 2,
            first: 0,
            rate: 48000,
            max_rate: 96000,
            buffer: Duration::from_millis(20),
            device_latency: None,
        }
    }
}

struct Shared {
    rate: AtomicU32,
    /// Captured frames there was no room for.
    dropped: AtomicU64,
}

/// The guest's end of an input stream. Dropping it stops the stream.
pub struct Input {
    // Dropped first: the backend's thread is gone before the ring is.
    handle: Box<dyn StreamHandle>,
    shared: Arc<Shared>,
    ring: Consumer<f32>,
    channels: usize,
    max_rate: u32,
    buffer: Duration,
    /// Whether the ring has filled since it last ran dry.
    primed: bool,
}

impl Input {
    /// Fill `frames` with captured interleaved frames at the current rate.
    /// Never blocks: what has not been captured yet is silence. Returns
    /// the frames that were real.
    pub fn read<S: Sample>(&mut self, frames: &mut [S]) -> usize {
        let want = frames.len() / self.channels;
        let target = frames_in(self.buffer, self.rate());
        let mut there = self.ring.slots() / self.channels;
        if !self.primed && there >= target.max(1) {
            self.primed = true;
        }
        let mut got = 0;
        if self.primed {
            // Far more than the follower can work off: the guest was away.
            if there > want + 4 * target {
                let old = there - want - target;
                if let Ok(chunk) = self.ring.read_chunk(old * self.channels) {
                    chunk.commit_all();
                }
                there -= old;
            }
            got = want.min(there);
            self.primed = got == want;
        }
        for (i, s) in frames.iter_mut().enumerate() {
            *s = if i < got * self.channels { S::from_f32(self.ring.pop().unwrap_or(0.0)) } else { S::from_f32(0.0) };
        }
        got
    }

    /// The guest reprogrammed its ADC.
    pub fn set_rate(&mut self, rate: u32) -> Result<(), Error> {
        check_rate(rate, self.max_rate)?;
        self.shared.rate.store(rate, Relaxed);
        Ok(())
    }

    pub fn rate(&self) -> u32 { self.shared.rate.load(Relaxed) }

    pub fn channels(&self) -> usize { self.channels }

    /// The device it records from; empty while there is none.
    pub fn device(&self) -> String { self.handle.device() }

    /// Captured frames lost because the guest did not read.
    pub fn dropped(&self) -> u64 { self.shared.dropped.load(Relaxed) }
}

fn frames_in(time: Duration, rate: u32) -> usize { (time.as_secs_f64() * f64::from(rate)) as usize }

fn check_rate(rate: u32, max: u32) -> Result<(), Error> {
    if rate == 0 || rate > max { Err(Error::Config(format!("rate {rate} is outside 1..={max}"))) } else { Ok(()) }
}

/// The backend's end.
struct Recorder {
    shared: Arc<Shared>,
    ring: Producer<f32>,
    channels: usize,
    buffer: Duration,
    format: DeviceFormat,
    resampler: Resampler,
    /// The smoothed level of the ring, guest frames.
    level: f64,
}

impl Capture for Recorder {
    fn configure(&mut self, format: DeviceFormat) {
        self.format = format;
        self.resampler = Resampler::new(self.channels, format.rate, self.shared.rate.load(Relaxed));
    }

    fn capture(&mut self, input: &[f32], _info: &CaptureInfo) {
        let rate = self.shared.rate.load(Relaxed);
        if self.resampler.out_rate() != rate {
            self.resampler.set_rates(self.format.rate, rate);
        }
        let channels = self.channels;
        let target = self.buffer.as_secs_f64() * f64::from(rate);
        let level = ((self.ring.buffer().capacity() - self.ring.slots()) / channels) as f64;
        self.level += (level - self.level) * LEVEL_SMOOTH;
        // More in the ring than wanted: take more from the device for each
        // frame of the guest's.
        let adjust = ((self.level - target) / f64::from(rate) * FOLLOW_GAIN).clamp(-MAX_ADJUST, MAX_ADJUST);
        let wide = self.format.channels;
        let mut frames = input.chunks_exact(wide);
        let (ring, dropped) = (&mut self.ring, &self.shared.dropped);
        self.resampler.process(
            self.resampler.step() * (1.0 + adjust),
            usize::MAX,
            |frame| {
                let Some(from) = frames.next() else { return false };
                for (c, to) in frame[..channels].iter_mut().enumerate() {
                    // One microphone is heard on both sides; a card's further
                    // inputs are not.
                    *to = if wide == 1 && channels <= 2 { from[0] } else { from.get(c).copied().unwrap_or(0.0) };
                }
                true
            },
            |_, frame| {
                if ring.slots() < channels {
                    dropped.fetch_add(1, Relaxed);
                    return;
                }
                for &s in &frame[..channels] {
                    let _ = ring.push(s);
                }
            },
        );
    }
}

fn recorder(config: &InputConfig) -> Result<(Recorder, Consumer<f32>, Arc<Shared>), Error> {
    if !(1..=MAX_CHANNELS).contains(&config.channels) {
        return Err(Error::Config(format!("{} channels; 1 to {MAX_CHANNELS} are supported", config.channels)));
    }
    check_rate(config.rate, config.max_rate)?;
    let shared = Arc::new(Shared { rate: AtomicU32::new(config.rate), dropped: AtomicU64::new(0) });
    // Room for the guest's largest burst on top of what is held.
    let room = frames_in(config.buffer * 6 + Duration::from_millis(100), config.max_rate).max(1024);
    let (tx, rx) = RingBuffer::new(room * config.channels);
    let recorder = Recorder {
        shared: shared.clone(),
        ring: tx,
        channels: config.channels,
        buffer: config.buffer,
        format: DeviceFormat { rate: config.rate, channels: config.channels },
        resampler: Resampler::new(config.channels, config.rate, config.rate),
        level: config.buffer.as_secs_f64() * f64::from(config.rate),
    };
    Ok((recorder, rx, shared))
}

pub(crate) fn open(backend: &dyn Backend, config: InputConfig) -> Result<Input, Error> {
    let (recorder, ring, shared) = recorder(&config)?;
    let request = InputRequest {
        name: config.name,
        device: config.device,
        channels: config.channels,
        first: config.first,
        rate: config.rate,
        latency: config.device_latency,
    };
    let handle = backend.open_input(&request, Box::new(recorder))?;
    Ok(Input { handle, shared, ring, channels: config.channels, max_rate: config.max_rate, buffer: config.buffer, primed: false })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resample::tests::amplitude;
    use crate::{Audio, FileBackend};

    struct NoDevice;
    impl StreamHandle for NoDevice {
        fn device(&self) -> String { "none".into() }
    }

    /// Both ends with no device between them.
    fn pair(config: InputConfig, device: DeviceFormat) -> (Recorder, Input) {
        let (mut r, ring, shared) = recorder(&config).unwrap();
        r.configure(device);
        let i = Input { handle: Box::new(NoDevice), shared, ring, channels: config.channels, max_rate: config.max_rate, buffer: config.buffer, primed: false };
        (r, i)
    }

    fn sine(from: usize, frames: usize, rate: f64, wide: usize) -> Vec<f32> {
        (from..from + frames).flat_map(|n| {
            let v = 0.5 * (std::f64::consts::TAU * 1000.0 * n as f64 / rate).sin() as f32;
            (0..wide).map(move |c| if c == 0 { v } else { -v })
        }).collect()
    }

    #[test]
    fn a_backend_without_input_says_so() {
        let audio = Audio::with_backend(Arc::new(FileBackend::new("unused.wav")));
        assert!(matches!(audio.open_input(InputConfig::default()), Err(Error::Unsupported(_))));
        assert!(matches!(audio.open_input(InputConfig { channels: 0, ..Default::default() }), Err(Error::Config(_))));
        assert!(matches!(audio.open_input(InputConfig { rate: 0, ..Default::default() }), Err(Error::Config(_))));
    }

    /// Each guest rate and device layout, with the guest's clock 0.2% off:
    /// the tone arrives at its pitch and level, and after the start nothing
    /// is missing.
    #[test]
    fn a_tone_arrives_whole_whatever_the_rates_and_clocks() {
        for (guest, device, wide, off) in [(48000, 48000, 2, 1.002), (44100, 48000, 2, 0.998), (32000, 96000, 8, 1.002), (48000, 44100, 1, 1.0), (8000, 48000, 2, 0.998)] {
            let (mut r, mut i) = pair(InputConfig { rate: guest, ..Default::default() }, DeviceFormat { rate: device, channels: wide });
            let (mut heard, mut taken, mut short) = (Vec::new(), 0.0f64, 0);
            for n in 0..2000usize {
                r.capture(&sine(n * 256, 256, f64::from(device), wide), &CaptureInfo::default());
                // The guest reads what its own clock makes due.
                taken += 256.0 / f64::from(device) * f64::from(guest) * off;
                let mut block = vec![0f32; taken as usize * 2];
                taken -= taken.floor();
                let got = i.read(&mut block);
                if n > 200 {
                    short += block.len() / 2 - got;
                    heard.extend(block.chunks_exact(2).map(|f| f[0]));
                }
            }
            assert_eq!(short, 0, "{guest} from {device}");
            assert_eq!(i.dropped(), 0);
            let tail = &heard[heard.len() - guest as usize / 10..];
            // The follower may be off by half a percent, a hair here.
            let level = [995.0, 998.0, 1000.0, 1002.0, 1005.0].map(|f| amplitude(tail, guest, f)).into_iter().fold(0.0, f64::max);
            assert!((level - 0.5).abs() < 0.03, "{guest} from {device}: {level}");
        }
    }

    #[test]
    fn an_empty_ring_is_silence_and_fills_before_it_is_heard_again() {
        let (mut r, mut i) = pair(InputConfig::default(), DeviceFormat { rate: 48000, channels: 2 });
        let mut block = [1i16; 200];
        assert_eq!(i.read(&mut block), 0);
        assert!(block.iter().all(|&s| s == 0));
        r.capture(&[0.5; 2 * 480], &CaptureInfo::default());
        assert_eq!(i.read(&mut block), 0, "10 ms of the 20");
        r.capture(&[0.5; 2 * 600], &CaptureInfo::default());
        assert_eq!(i.read(&mut block), 100);
    }

    #[test]
    fn a_guest_that_was_away_hears_what_is_new() {
        let (mut r, mut i) = pair(InputConfig::default(), DeviceFormat { rate: 48000, channels: 2 });
        for _ in 0..60 {
            r.capture(&[0.25; 2 * 480], &CaptureInfo::default());
        }
        assert!(i.dropped() > 0, "the ring is full");
        let mut block = [0f32; 200];
        assert_eq!(i.read(&mut block), 100);
        assert!(i.ring.slots() / 2 <= 960, "about 20 ms are left");
    }

    #[test]
    fn one_microphone_is_heard_on_both_sides() {
        let (mut r, mut i) = pair(InputConfig { buffer: Duration::ZERO, ..Default::default() }, DeviceFormat { rate: 48000, channels: 1 });
        r.capture(&[0.5; 480], &CaptureInfo::default());
        let mut block = [0f32; 600];
        i.read(&mut block);
        assert!((block[500] - 0.5).abs() < 0.01 && block[500] == block[501], "{:?}", &block[498..502]);
    }
}
