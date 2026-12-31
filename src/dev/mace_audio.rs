//! The O2's audio: MACE's audio interface and the AD1843 codec behind it.
//!
//! MACE (spec chapter 3, "Audio Codec Interface") has no sample clock of its
//! own. It runs one TDM bus to an AD1843, three stereo DMA channels (one in,
//! two out) on 4 KB rings in main memory, and a register window onto the
//! codec: software names a codec register and a value, and the interface
//! sends it every TDM cycle, reading back the codec's status word.
//!
//! - Registers at MACE + 0x300000 (64-bit, 16 KB block, gaps alias):
//!   0x00 control and status, 0x08 codec address/control/data, 0x10 status
//!   input mask, 0x18 status input, then per channel at 0x20 + 0x20 n: ring
//!   control, read pointer, write pointer, depth.
//! - Rings are the first three 4 KB pages of the peripheral controller's
//!   32 KB ring block (ISA ring base register), 32-byte blocks of four 64-bit
//!   stereo items: left in bits 63:32, right in 31:0, each a 24-bit sample
//!   in bits 31:8 of its half, played as 16 bits with saturation.
//! - Interrupts are the low byte of the ISA interrupt status (status word,
//!   volume, then threshold and error for each channel), on CRIME line 6.
//! - Each channel counts sample pairs (MSC) and stamps UST, in the UST
//!   block at 0x20 + 8 n: MSC in bits 63:32, UST in 31:0.
//!
//! The codec is modelled from the AD1843's register layout (the field map
//! Linux's sgio2audio driver also uses): it reports itself initialised and
//! powered as soon as it is out of reset, and its clock generators, DAC
//! clock sources and mutes decide how each output channel plays.
//!
//! Output goes to the host through [`crate::host_audio`]: an output for each
//! channel, mixed into one host stream that opens when either first plays.

use std::sync::Arc;

use crate::snapshot::{get_field, hex_u32, hex_u64, load_u16_slice, toml_u32, toml_u64, u16_slice_to_toml};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;
use parking_lot::Mutex;
use crate::clock::Clock;
use crate::audio_input::{self, Microphone};
use crate::config::AudioConfig;
use crate::dev::audio_dump::AudioDump;
use crate::dev::crime_mem::O2Memory;
use crate::traits::BusDevice;
use crate::host_audio::{Meter, Output, Skip};

/// Where the audio registers sit, and their 16 KB block.
pub const MACE_AUDIO: u32 = 0x1f30_0000;
pub const MACE_AUDIO_SIZE: u32 = 0x4000;

/// Channel control bits (as the serial DMA's).
const CTRL_RESET: u64 = 0x400;
const CTRL_ENABLE: u64 = 0x200;
const CTRL_MASK: u64 = 0x6e0;
/// Pointers and depths count 32-byte blocks in bits 11:5 of a 4 KB ring.
const PTR_MASK: u32 = 0xfe0;
const BLOCK: u32 = 32;

/// The ISA interrupt status bits this block owns, and its CRIME line.
pub const ISA_AUDIO_MASK: u64 = 0xff;
pub const CRIME_LINE: u32 = 6;

/// AD1843 registers (index, bit, width) the model acts on.
mod ad1843 {
    /// Register 0: INIT (15) and PDNO (14) read 0 once the codec is up.
    pub const STATUS: usize = 0;
    /// Register 9 / 10: DAC1 / DAC2 analog gain (13:8 left, 5:0 right,
    /// 1.5 dB steps, 8 unity, 0 loudest) and mute (bit 15 left, 7 right).
    pub const DAC1_GAIN: usize = 9;
    pub const DAC2_GAIN: usize = 10;
    /// Register 11 / 12: DAC1 / DAC2 digital attenuation (same fields, 0 is
    /// 0 dB) and mute.
    pub const DAC1_MUTE: usize = 11;
    pub const DAC2_MUTE: usize = 12;
    /// Register 15: DAC1 clock source in bits 9:8, DAC2 in 11:10, the left
    /// and right ADCs in 3:2 and 1:0 (0: a fixed 48 kHz; 1-3: clock
    /// generator 1-3).
    pub const CLOCK_SRC: usize = 15;
    /// Registers 17, 20, 23: clock generator 1-3 sample rate, in hertz.
    pub const CLOCK_RATE: [usize; 3] = [17, 20, 23];
    /// Register 27: DAC1 (bit 8) and DAC2 (bit 9) enables.
    pub const ENABLES: usize = 27;
    /// Register 28: clock generator enables (11-13), converter power-down (15).
    pub const POWER: usize = 28;
}

/// The trace under `log o2audio`: every register access and codec operation.
fn tracing() -> bool {
    crate::devlog::devlog_is_active(crate::devlog::LogModule::O2Audio)
}

#[derive(Clone, Copy)]
struct Chan {
    ctl: u64,
    rptr: u32,
    wptr: u32,
    /// Items of the block at the hardware pointer already played (0-3).
    sub: u32,
    msc: u32,
    ust: u32,
    /// When the channel started running at `rate`, and the frames it has
    /// moved since.
    start: Option<u64>,
    done: u64,
    rate: u32,
    /// Output: items played from an empty ring since it last had data.
    dry: u32,
}

impl Chan {
    const RESET: Self = Self { ctl: CTRL_RESET, rptr: 0, wptr: 0, sub: 0, msc: 0, ust: 0, start: None, done: 0, rate: 0, dry: 0 };

    fn running(&self) -> bool {
        self.ctl & CTRL_RESET == 0 && self.ctl & CTRL_ENABLE != 0
    }

    /// Frames due at `rate` since the channel started, at most a quarter
    /// second behind (a host stall is skipped, not replayed). A new rate
    /// starts the count again: amesh moved a running clock from 48 to
    /// 32 kHz, the old count passed the new target, and the difference,
    /// unsigned, wrapped to a loop the pump never left. Returns the
    /// frames due and the frames skipped.
    fn due(&mut self, now: u64, rate: u32) -> (u64, u64) {
        if self.start.is_none() || self.rate != rate {
            self.start = Some(now);
            self.done = 0;
            self.rate = rate;
        }
        let target = now.saturating_sub(self.start.unwrap()) / 1000 * rate as u64 / 1_000_000;
        let lag = rate as u64 / 4;
        let mut skipped = 0;
        if target > self.done + lag {
            skipped = target - lag - self.done;
            self.done = target - lag;
        }
        let due = target.saturating_sub(self.done);
        self.done = self.done.max(target);
        (due, skipped)
    }

    /// Blocks in the ring: write minus read, in 32-byte units.
    fn depth(&self) -> u32 {
        self.wptr.wrapping_sub(self.rptr) & PTR_MASK
    }

    /// Whether the threshold condition (control bits 7:5) holds. Input
    /// channels count fullness, output channels emptiness, as the spec
    /// words the 25/50/75% levels.
    fn threshold(&self, input: bool) -> bool {
        let blocks = self.depth() / BLOCK; // 0..=127
        let full = PTR_MASK / BLOCK; // 127
        match (self.ctl >> 5) & 7 {
            0 => false,
            n @ 1..=3 => {
                let level = full * n as u32 / 4;
                if input { blocks >= level } else { blocks < level }
            }
            4 => blocks == 0,
            5 => blocks != 0,
            6 => blocks == full,
            _ => blocks != full,
        }
    }
}

struct State {
    /// Control: codec reset (bit 0), volume button latches (24:23).
    ctl: u64,
    codec_ctl: u64,
    mask: u64,
    status_in: u64,
    ch: [Chan; 3],
    codec: [u16; 32],
    /// What the outputs played since the pump last took it: per
    /// catch-up, each output's pairs and rate.
    played: Vec<([Vec<(i16, i16)>; 2], [u32; 2])>,
    /// What the host recorded for the input, kept for its room: a catch-up
    /// moves at most a quarter second (`Chan::due`), at most `REC_MAX_RATE`.
    rec: Vec<i16>,
}

/// The highest rate the input's room is kept for; a faster ADC grows it once.
const REC_MAX_RATE: usize = 96000;

impl State {
    fn new() -> Self {
        let mut codec = [0u16; 32];
        // Out of reset: converters powered down until software says, and the
        // clock generators at 48 kHz. IRIX resets the codec after the PROM's
        // chime and never writes a rate for its desktop sounds; with the
        // rates cleared the channel never drained, and the program waiting on
        // it (the desktop, restarting) hung polling the read pointer.
        codec[ad1843::POWER] = 0x8000;
        for r in ad1843::CLOCK_RATE {
            codec[r] = 48000;
        }
        Self { ctl: 1, codec_ctl: 1 << 16, mask: 0, status_in: 0, ch: [Chan::RESET; 3], codec, played: Vec::new(), rec: Vec::with_capacity((REC_MAX_RATE / 4 + 1) * 2) }
    }

    fn codec_read(&self, reg: usize) -> u16 {
        match reg {
            // INIT and PDNO clear: initialised, and powered up whenever the
            // converters are (PDNO follows PDNI).
            ad1843::STATUS => (self.codec[0] & 0x3fff) | (self.codec[ad1843::POWER] & 0x8000) >> 1,
            _ => self.codec[reg],
        }
    }

    /// The rate a DAC (1 or 2) plays at, or None while it is off.
    fn dac_rate(&self, dac: usize) -> Option<u32> {
        let c = &self.codec;
        if c[ad1843::POWER] & 0x8000 != 0 || c[ad1843::ENABLES] & (1 << (7 + dac)) == 0 {
            return None;
        }
        Self::clock(c, (c[ad1843::CLOCK_SRC] >> (6 + 2 * dac)) & 3)
    }

    /// The rate a converter clocked from source `src` runs at: 0 is the
    /// fixed 48 kHz, 1-3 a clock generator, if it is on.
    fn clock(c: &[u16; 32], src: u16) -> Option<u32> {
        if src == 0 {
            return Some(48000);
        }
        if c[ad1843::POWER] & (1 << (10 + src)) == 0 {
            return None;
        }
        let rate = c[ad1843::CLOCK_RATE[src as usize - 1]] as u32;
        (4000..=54000).contains(&rate).then_some(rate)
    }

    /// The rate the ADC records at, or None while it is off: the left
    /// channel's clock source (register 15 bits 3:2) and enable (27 bit 0).
    fn adc_rate(&self) -> Option<u32> {
        let c = &self.codec;
        if c[ad1843::POWER] & 0x8000 != 0 || c[ad1843::ENABLES] & 1 == 0 {
            return None;
        }
        Self::clock(c, (c[ad1843::CLOCK_SRC] >> 2) & 3)
    }

    /// A DAC's left and right gains as factors. The analog register's
    /// 6-bit field (13:8 left, 5:0 right) is a gain/attenuation in 1.5 dB
    /// steps with 8 at unity, as the codec's mixer gains are, so 0 (IRIX's
    /// loudest) is +12 dB; the digital register's field (same bits) is an
    /// attenuation from 0 dB. Either register's bit 15 / 7 mutes.
    fn dac_gain(&self, dac: usize) -> (f32, f32) {
        let (g, d) = if dac == 1 { (ad1843::DAC1_GAIN, ad1843::DAC1_MUTE) } else { (ad1843::DAC2_GAIN, ad1843::DAC2_MUTE) };
        let one = |mute: u16, shift: u32| {
            if self.codec[g] & mute != 0 || self.codec[d] & mute != 0 {
                return 0.0;
            }
            let analog = 8.0 - ((self.codec[g] >> shift) & 0x3f) as f32;
            let digital = -(((self.codec[d] >> shift) & 0x3f) as f32);
            10f32.powf(1.5 * (analog + digital) / 20.0)
        };
        (one(0x8000, 8), one(0x80, 0))
    }

    /// The ISA interrupt bits: status word (0), volume (1), then each
    /// channel's threshold (2, 4, 6). The error bits (3, 5, 7) stay clear:
    /// the engine never underruns its FIFO.
    fn isa_bits(&self) -> u64 {
        let mut b = 0;
        if self.status_in & self.mask & 0xffff != 0 {
            b |= 1;
        }
        if self.ctl & (3 << 23) != 0 {
            b |= 2;
        }
        for (n, c) in self.ch.iter().enumerate() {
            if c.ctl & CTRL_RESET == 0 && c.threshold(n == 0) {
                b |= 1 << (2 + 2 * n);
            }
        }
        b
    }
}

/// What playback reaches outside the block.
pub struct AudioIo<'a> {
    pub ram: &'a O2Memory,
    /// The ring block's physical address, from the ISA ring base register.
    pub ring_base: u32,
    /// The MACE UST counter now, for the channels' stamps.
    pub ust: u32,
}

/// The host side: an output for each channel, each at its own rate, mixed
/// into one host stream that opens when either first plays.
#[derive(Default)]
struct Player {
    out: Option<Vec<Output>>,
    tried_open: bool,
    /// One channel's pairs, interleaved for a write.
    scratch: Vec<i16>,
}

pub struct MaceAudio {
    /// The machine clock the channels' frames are paced on.
    clock: Clock,
    /// What the DACs moved and skipped (`audio status`).
    meter: Arc<Meter>,
    st: Mutex<State>,
    player: Mutex<Player>,
    config: Mutex<Option<AudioConfig>>,
    /// The host's sound for the input; none until `enable_output`.
    mic: Mutex<Option<Microphone>>,
    /// For the trace: non-zero sample pairs each output played, and when
    /// that was last reported.
    heard: [AtomicU64; 2],
    /// For the trace: times each output's ring ran dry between sounds less
    /// than half a second apart (the program fell behind), and the items
    /// those gaps lasted.
    gaps: [AtomicU64; 2],
    gap_items: [AtomicU64; 2],
    last_report: Mutex<Option<Instant>>,
    /// `IRIS_AUDIO_DUMP=<file>`: every sample each output plays, at the
    /// guest's rate, before resampling (see `audio_dump`).
    dump: Option<Arc<AudioDump>>,
    /// Its bits of MACE's ISA status (0..7).
    irq: std::sync::OnceLock<Vec<crate::irq::IrqLine>>,
}

impl MaceAudio {
    pub fn new(clock: Clock) -> Self {
        Self {
            clock,
            meter: Meter::new("MACE audio", &["analog in", "analog out 1", "analog out 2"]),
            st: Mutex::new(State::new()),
            player: Mutex::new(Player::default()),
            config: Mutex::new(None),
            mic: Mutex::new(None),
            heard: [AtomicU64::new(0), AtomicU64::new(0)],
            gaps: [AtomicU64::new(0), AtomicU64::new(0)],
            gap_items: [AtomicU64::new(0), AtomicU64::new(0)],
            last_report: Mutex::new(None),
            dump: AudioDump::from_env(),
            irq: std::sync::OnceLock::new(),
        }
    }

    /// Play and record through the host with `audio`'s settings. Without this (tests,
    /// `no_audio`) the channels still run and count, silently.
    pub fn enable_output(&self, audio: AudioConfig) {
        *self.mic.lock() = Some(Microphone::new(audio.host_input()));
        *self.config.lock() = Some(audio);
    }

    pub fn contains(addr: u32) -> bool {
        (MACE_AUDIO..MACE_AUDIO + MACE_AUDIO_SIZE).contains(&addr)
    }

    pub fn read(&self, addr: u32) -> u64 {
        let st = self.st.lock();
        let off = addr & 0x78;
        let v = match off {
            0x00 => {
                // Present: the codec is the TDM master and its serial clock
                // runs whenever it has power, reset or not. The PROM checks
                // this before it touches the codec at all (and, held clear
                // while in reset, never played its chime).
                st.ctl & 1 | 1 << 1
                    | ((st.ch[0].wptr >> 5) as u64) << 2
                    | ((st.ch[1].rptr >> 5) as u64) << 9
                    | ((st.ch[2].rptr >> 5) as u64) << 16
                    | st.ctl & (3 << 23)
            }
            0x08 => st.codec_ctl,
            0x10 => st.mask,
            0x18 => {
                // A read operation repeats every TDM cycle: the buffer holds
                // the named register as it is now.
                if st.codec_ctl & (1 << 16) != 0 && st.ctl & 1 == 0 {
                    st.codec_read(((st.codec_ctl >> 17) & 31) as usize) as u64
                } else {
                    st.status_in
                }
            }
            _ => {
                let c = &st.ch[(off as usize - 0x20) / 0x20];
                match off & 0x18 {
                    0x00 => c.ctl,
                    0x08 => c.rptr as u64,
                    0x10 => c.wptr as u64,
                    _ => c.depth() as u64,
                }
            }
        };
        crate::dlog!(crate::devlog::LogModule::O2Audio, "o2audio: read  {off:#04x} = {v:#x}");
        v
    }

    /// A register write. Returns whether the interrupt level may have moved.
    pub fn write(&self, addr: u32, val: u64) {
        let mut st = self.st.lock();
        let off = addr & 0x78;
        crate::dlog!(crate::devlog::LogModule::O2Audio, "o2audio: write {off:#04x} = {val:#x}");
        match off {
            0x00 => {
                // Bit 0 is the codec reset; the volume latches clear by
                // writing zeros to them.
                let was_reset = st.ctl & 1 != 0;
                st.ctl = (val & 1) | (st.ctl & val & (3 << 23));
                if st.ctl & 1 != 0 && !was_reset {
                    let (ch, played) = (st.ch, std::mem::take(&mut st.played));
                    *st = State { ch, played, ..State::new() };
                }
            }
            0x08 => {
                st.codec_ctl = val & 0xff_ffff;
                if st.ctl & 1 == 0 {
                    let reg = ((val >> 17) & 31) as usize;
                    if val & (1 << 16) == 0 {
                        st.codec[reg] = val as u16;
                        crate::dlog!(crate::devlog::LogModule::O2Audio, "o2audio: codec reg {reg:2} <- {:#06x} ({})", val as u16, val as u16);
                    } else {
                        st.status_in = st.codec_read(reg) as u64;
                    }
                }
            }
            0x10 => st.mask = val & 0xffff,
            0x18 => {}
            _ => {
                let n = (off as usize - 0x20) / 0x20;
                let c = &mut st.ch[n];
                match off & 0x18 {
                    0x00 => {
                        c.ctl = val & CTRL_MASK;
                        if c.ctl & CTRL_RESET != 0 {
                            *c = Chan { ctl: c.ctl, ..Chan::RESET };
                        } else if c.ctl & CTRL_ENABLE == 0 {
                            c.start = None;
                        }
                    }
                    // Software owns the input's read pointer and the
                    // outputs' write pointers; the engine owns the others.
                    0x08 if n == 0 => c.rptr = val as u32 & PTR_MASK,
                    0x10 if n != 0 => c.wptr = val as u32 & PTR_MASK,
                    _ => {}
                }
            }
        }
    }

    /// The channel MSC/UST pairs in MACE's UST block (offset 0x20 + 8 n):
    /// MSC in the high word, UST in the low, as the spec's MSC/UST figure
    /// draws it and IRIX's audio library reads it. (Its timer chapter's
    /// table lists the two words the other way round; read that way,
    /// alGetFrameTime ran 17 times fast and amesh drew the same samples
    /// over and over.)
    pub fn msc_ust(&self, n: usize) -> u64 {
        let c = &self.st.lock().ch[n];
        (c.msc as u64) << 32 | c.ust as u64
    }

    pub fn set_msc_ust(&self, n: usize, val: u64) {
        let c = &mut self.st.lock().ch[n];
        c.msc = (val >> 32) as u32;
        c.ust = val as u32;
    }

    /// The low byte of the ISA interrupt status.
    /// Wire the interface's status bits into MACE's ISA interrupt controller.
    pub fn connect_irq(&self, isa: Arc<dyn crate::irq::InterruptController>) {
        let _ = self.irq.set((0..8).map(|b| crate::irq::IrqLine::new(isa.clone(), b)).collect());
    }

    /// Drive the interface's status bits: after a register access and after
    /// the pump moves the rings.
    pub fn update_irq(&self) {
        let Some(lines) = self.irq.get() else { return };
        let bits = self.isa_bits();
        for l in lines {
            l.set(bits & (1 << l.line()) != 0);
        }
    }

    pub fn isa_bits(&self) -> u64 {
        self.st.lock().isa_bits()
    }

    /// Play what is due on each output channel since the last call, from
    /// its ring to the host. Called from the machine's pump (its timer thread).
    pub fn poll(&self, io: &AudioIo) {
        self.catch_up(io);
        let played = std::mem::take(&mut self.st.lock().played);
        for (pcm, rates) in &played {
            self.dump(pcm, rates);
            self.play(pcm, rates);
        }
    }

    /// An output channel is playing from a ring with data: the pump passes again soon,
    /// since IRIX keeps its write pointer only 2 ms ahead of the read pointer it reads.
    pub fn active(&self) -> bool {
        self.st.lock().ch[1..].iter().any(|c| c.running() && c.depth() != 0)
    }

    fn catch_up(&self, io: &AudioIo) {
        let now = self.clock.now();
        let mut st = self.st.lock();
        let mut pcm: [Vec<(i16, i16)>; 2] = [Vec::new(), Vec::new()];
        let mut rates = [0u32; 2];
        let ram = &*io.ram;
        // The input: what the host records, or silence, at the ADC's rate
        // either way. A recording program (amesh) sees its ring fill instead
        // of waiting for ever.
        let mut mic = self.mic.lock();
        match st.adc_rate() {
            Some(rate) if st.ch[0].running() => {
                let mut sound = std::mem::take(&mut st.rec);
                let c = &mut st.ch[0];
                let (due, stale) = c.due(now, rate);
                self.meter.skipped(0, Skip::Stale, stale);
                let mut moved = 0;
                sound.clear();
                sound.resize(due as usize * 2, 0);
                if let Some(mic) = mic.as_mut() {
                    mic.read(rate, &mut sound);
                }
                for pair in sound.chunks_exact(2) {
                    let next = (c.wptr + BLOCK) & PTR_MASK;
                    if c.sub == 0 && next == c.rptr {
                        break; // full: the engine never fills the last slot
                    }
                    moved += 1;
                    let addr = io.ring_base | c.wptr | c.sub * 8;
                    if let Some(o) = ram.dma_offset(addr).map(|o| o as u64) {
                        // Each half: sign extension, the sample, 0xff.
                        let half = |s: i16| (i32::from(s) << 8) as u32 | 0xff;
                        ram.phys().write32(o, half(pair[0]));
                        ram.phys().write32(o + 4, half(pair[1]));
                    }
                    c.sub += 1;
                    if c.sub == 4 {
                        c.sub = 0;
                        c.wptr = next;
                    }
                    c.msc = c.msc.wrapping_add(1);
                    c.ust = io.ust;
                }
                self.meter.add(0, moved);
                self.meter.skipped(0, Skip::Full, due - moved);
                st.rec = sound;
            }
            _ => {
                st.ch[0].start = None;
                if let Some(mic) = mic.as_mut() {
                    mic.close();
                }
            }
        }
        drop(mic);
        for out in 0..2 {
            let n = out + 1;
            let rate = match st.dac_rate(n) {
                Some(r) if st.ch[n].running() => r,
                _ => {
                    st.ch[n].start = None;
                    continue;
                }
            };
            let (gain_l, gain_r) = st.dac_gain(n);
            let c = &mut st.ch[n];
            rates[out] = rate;
            let (due, stale) = c.due(now, rate);
            self.meter.skipped(n, Skip::Stale, stale);
            let mut dry = 0;
            for _ in 0..due {
                let mut item = (0i16, 0i16);
                if c.depth() == 0 {
                    dry += 1;
                    c.dry = c.dry.saturating_add(1);
                } else {
                    if c.dry != 0 && c.dry < rate / 2 {
                        self.gaps[out].fetch_add(1, Ordering::Relaxed);
                        self.gap_items[out].fetch_add(c.dry as u64, Ordering::Relaxed);
                    }
                    c.dry = 0;
                    let addr = io.ring_base | (n as u32) << 12 | c.rptr | c.sub * 8;
                    if let Some(o) = ram.dma_offset(addr).map(|o| o as u64) {
                        let half = |w: u32| ((w as i32) >> 8).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
                        let (l, r) = (half(ram.phys().read32(o).data), half(ram.phys().read32(o + 4).data));
                        let scale = |v: i16, g: f32| (v as f32 * g).round() as i16;
                        item = (scale(l, gain_l), scale(r, gain_r));
                        if l != 0 || r != 0 {
                            self.heard[out].fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    c.sub += 1;
                    if c.sub == 4 {
                        c.sub = 0;
                        c.rptr = (c.rptr + BLOCK) & PTR_MASK;
                    }
                }
                c.msc = c.msc.wrapping_add(1);
                c.ust = io.ust;
                pcm[out].push(item);
            }
            self.meter.add(n, due - dry);
            self.meter.skipped(n, Skip::Dry, dry);
        }
        if pcm.iter().any(|p| !p.is_empty()) {
            st.played.push((pcm, rates));
        }
        drop(st);
        // The pointers moved: a ring may have crossed its threshold.
        self.update_irq();
        if tracing() {
            let mut last = self.last_report.lock();
            if last.is_none_or(|t| t.elapsed().as_secs() >= 1) {
                *last = Some(Instant::now());
                let h = [0, 1].map(|k| self.heard[k].swap(0, Ordering::Relaxed));
                if h != [0, 0] {
                    crate::dlog!(crate::devlog::LogModule::O2Audio, "o2audio: non-zero pairs played: out1 {} out2 {}", h[0], h[1]);
                }
                let g = [0, 1].map(|k| self.gaps[k].swap(0, Ordering::Relaxed));
                let gi = [0, 1].map(|k| self.gap_items[k].swap(0, Ordering::Relaxed));
                if g != [0, 0] {
                    crate::dlog!(crate::devlog::LogModule::O2Audio, "o2audio: ring ran dry: out1 {} ({} items) out2 {} ({} items)", g[0], gi[0], g[1], gi[1]);
                }
            }
        }
    }

    /// Record each output that played, with or without host output, so a
    /// muted run can still be checked.
    fn dump(&self, pcm: &[Vec<(i16, i16)>; 2], rates: &[u32; 2]) {
        let Some(dump) = self.dump.as_ref() else { return };
        for out in 0..2 {
            dump.record(out as u8, rates[out], pcm[out].iter().copied());
        }
    }

    /// Write each channel's pairs to its host stream at the channel's rate.
    fn play(&self, pcm: &[Vec<(i16, i16)>; 2], rates: &[u32; 2]) {
        let mut player = self.player.lock();
        let p = &mut *player;
        if pcm.iter().all(Vec::is_empty) {
            return;
        }
        if p.out.is_none() && !std::mem::replace(&mut p.tried_open, true) {
            if let Some(cfg) = self.config.lock().clone() {
                // A channel that is not running has no rate yet; it sets
                // its own when it first plays.
                let open_rates = rates.map(|r| if r == 0 { IDLE_RATE } else { r });
                p.out = crate::host_audio::open_outputs(&cfg, "O2 audio", 2, &open_rates, Some(&iris_env::AUDIO_CAPTURE_MACE));
            }
        }
        let Some(outs) = p.out.as_mut() else { return };
        for (ch, out) in outs.iter_mut().enumerate() {
            if pcm[ch].is_empty() {
                continue;
            }
            if out.rate() != rates[ch] {
                let _ = out.set_rate(rates[ch]);
            }
            p.scratch.clear();
            p.scratch.extend(pcm[ch].iter().flat_map(|&(l, r)| [l, r]));
            out.write(&p.scratch);
        }
    }

    /// Times an output ran dry while its channel was playing.
    pub fn underruns(&self) -> u64 {
        self.player.lock().out.iter().flatten().map(|o| o.stats().underruns).sum()
    }
}

/// The rate an output that has not played yet is opened at.
const IDLE_RATE: u32 = 44100;

/// The bus side: MACE's 64-bit audio registers; a 32-bit read is the half
/// it names, narrower reads the low bits, and every store the value as
/// given.
impl Chan {
    fn save(&self) -> toml::Value {
        let mut t = toml::map::Map::new();
        t.insert("ctl".into(), hex_u64(self.ctl));
        for (k, v) in [("rptr", self.rptr), ("wptr", self.wptr), ("sub", self.sub), ("msc", self.msc),
                       ("ust", self.ust), ("rate", self.rate), ("dry", self.dry)] {
            t.insert(k.into(), hex_u32(v));
        }
        t.insert("done".into(), hex_u64(self.done));
        toml::Value::Table(t)
    }

    /// The pacing clock restarts from the load: frames due are counted
    /// from then, as after a host stall.
    fn load(v: &toml::Value) -> Self {
        let w = |k: &str| get_field(v, k).and_then(toml_u32).unwrap_or(0);
        Self {
            ctl: get_field(v, "ctl").and_then(toml_u64).unwrap_or(CTRL_RESET),
            rptr: w("rptr"),
            wptr: w("wptr"),
            sub: w("sub"),
            msc: w("msc"),
            ust: w("ust"),
            start: None,
            done: get_field(v, "done").and_then(toml_u64).unwrap_or(0),
            rate: w("rate"),
            dry: w("dry"),
        }
    }
}

/// The control registers, the three channels and the codec's registers;
/// loading drives the interrupts again. The host output is the machine's.
impl crate::traits::Saveable for MaceAudio {
    fn save_state(&self) -> toml::Value {
        let st = self.st.lock();
        let mut t = toml::map::Map::new();
        t.insert("ctl".into(), hex_u64(st.ctl));
        t.insert("codec_ctl".into(), hex_u64(st.codec_ctl));
        t.insert("mask".into(), hex_u64(st.mask));
        t.insert("status_in".into(), hex_u64(st.status_in));
        t.insert("channels".into(), toml::Value::Array(st.ch.iter().map(Chan::save).collect()));
        t.insert("codec".into(), u16_slice_to_toml(&st.codec));
        toml::Value::Table(t)
    }

    fn load_state(&self, v: &toml::Value) -> Result<(), String> {
        {
            let u = |k: &str| get_field(v, k).and_then(toml_u64).unwrap_or(0);
            let mut st = self.st.lock();
            *st = State::new();
            st.ctl = u("ctl");
            st.codec_ctl = u("codec_ctl");
            st.mask = u("mask");
            st.status_in = u("status_in");
            if let Some(toml::Value::Array(a)) = get_field(v, "channels") {
                for (c, e) in st.ch.iter_mut().zip(a) {
                    *c = Chan::load(e);
                }
            }
            if let Some(c) = get_field(v, "codec") {
                load_u16_slice(c, &mut st.codec);
            }
        }
        self.update_irq();
        Ok(())
    }
}

impl crate::traits::BusDevice for MaceAudio {
    fn read8(&self, addr: u64) -> crate::traits::BusRead8 { crate::traits::BusRead8::ok(self.read(addr as u32) as u8) }
    fn read16(&self, addr: u64) -> crate::traits::BusRead16 { crate::traits::BusRead16::ok(self.read(addr as u32) as u16) }
    fn read32(&self, addr: u64) -> crate::traits::BusRead32 {
        let v = self.read(addr as u32);
        crate::traits::BusRead32::ok(if addr & 4 == 0 { (v >> 32) as u32 } else { v as u32 })
    }
    fn read64(&self, addr: u64) -> crate::traits::BusRead64 { crate::traits::BusRead64::ok(self.read(addr as u32)) }
    fn write8(&self, addr: u64, val: u8) -> u32 { self.write64(addr, val as u64) }
    fn write16(&self, addr: u64, val: u16) -> u32 { self.write64(addr, val as u64) }
    fn write32(&self, addr: u64, val: u32) -> u32 { self.write64(addr, val as u64) }
    /// A write can start, stop or acknowledge a channel, so the ISA bits
    /// are driven again after it.
    fn write64(&self, addr: u64, val: u64) -> u32 {
        self.write(addr as u32, val);
        self.update_irq();
        crate::traits::BUS_OK
    }
}

impl crate::traits::Device for MaceAudio {
    fn step(&self, _cycles: u64) {}
    fn stop(&self) {
        // The next recording after a start opens it again.
        if let Some(mic) = self.mic.lock().as_mut() {
            mic.close();
        }
    }
    fn start(&self) {}
    fn is_running(&self) -> bool { true }

    fn audio_frames(&self) -> Option<u64> {
        Some(self.meter.total())
    }

    fn audio_report(&self) -> Option<String> {
        let st = self.st.lock();
        let rate = |n: usize| st.dac_rate(n).filter(|_| st.ch[n].running());
        let rates = [st.adc_rate().filter(|_| st.ch[0].running()), rate(1), rate(2)];
        let player = self.player.lock();
        let outs: Vec<&Output> = player.out.iter().flatten().collect();
        Some(self.meter.report(&rates, &outs))
    }

    fn register_commands(&self) -> Vec<(String, String)> {
        vec![("audio".to_string(), "MACE audio: audio codec (the AD1843 registers; audio status is the monitor's)".to_string())]
    }

    fn execute_command(&self, cmd: &str, args: &[&str], mut w: Box<dyn std::io::Write + Send>) -> Result<(), String> {
        use std::io::Write;
        if cmd != "audio" || args != ["codec"] {
            return Err("Usage: audio codec".to_string());
        }
        for (i, v) in self.st.lock().codec.iter().enumerate() {
            writeln!(w, "  AD1843 reg {i:2}: {v:#06x}").ok();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_codec(a: &MaceAudio, reg: u32, v: u16) {
        a.write(MACE_AUDIO + 0x08, (reg as u64) << 17 | v as u64);
    }

    fn read_codec(a: &MaceAudio, reg: u32) -> u16 {
        a.write(MACE_AUDIO + 0x08, (reg as u64) << 17 | 1 << 16);
        a.read(MACE_AUDIO + 0x18) as u16
    }

    #[test]
    fn save_load_round_trip() {
        use crate::traits::Saveable;
        let src = MaceAudio::new(Clock::stepped());
        src.write(MACE_AUDIO, 0);
        write_codec(&src, 28, 0x3800);
        write_codec(&src, 17, 44100);
        {
            let mut st = src.st.lock();
            st.mask = 0x0f;
            st.status_in = 0x3;
            st.ch[1] = Chan { ctl: CTRL_ENABLE, rptr: 0x40, wptr: 0x200, sub: 2, msc: 1234, ust: 5678,
                              start: None, done: 99, rate: 44100, dry: 3 };
        }
        let v1 = src.save_state();
        let dst = MaceAudio::new(Clock::stepped());
        dst.load_state(&v1).expect("load_state");
        assert_eq!(v1, dst.save_state(), "MaceAudio save_state mismatch after load_state round-trip");
        assert_eq!(read_codec(&dst, 17), 44100, "the codec's clock rate is restored");
    }

    /// Out of reset the codec answers, reports itself initialised, and
    /// powers up when told to.
    #[test]
    fn the_codec_comes_up_and_powers_on() {
        let a = MaceAudio::new(Clock::stepped());
        assert_eq!(a.read(MACE_AUDIO) & 3, 3, "held in reset, codec present");
        a.write(MACE_AUDIO, 0);
        assert_eq!(a.read(MACE_AUDIO) & 3, 2, "out of reset");
        assert_eq!(read_codec(&a, 0) & 0x8000, 0, "INIT clear");
        assert_ne!(read_codec(&a, 0) & 0x4000, 0, "converters powered down");
        write_codec(&a, 28, 0x3800);
        assert_eq!(read_codec(&a, 0) & 0xc000, 0, "powered up");
        assert_eq!(read_codec(&a, 17), 48000, "clock 1 at 48 kHz from reset");
        write_codec(&a, 17, 44100);
        assert_eq!(read_codec(&a, 17), 44100);
    }

    /// Changing a running channel's rate restarts its pacing instead of
    /// wrapping the frame count (amesh, 48 to 32 kHz, hung the machine).
    #[test]
    fn a_rate_change_restarts_the_pacing() {
        let mut c = Chan { ctl: CTRL_ENABLE, ..Chan::RESET };
        let ms = |n: u64| n * 1_000_000;
        assert_eq!(c.due(0, 48000).0, 0);
        assert_eq!(c.due(ms(100), 48000).0, 4800);
        assert_eq!(c.due(ms(101), 32000).0, 0, "new rate: count starts again");
        assert_eq!(c.due(ms(111), 32000).0, 320);
    }

    /// Every frame the clock made due is moved or skipped: a stall past the
    /// quarter second the clock replays is stale, the ring's shortfall dry.
    #[test]
    fn a_stall_and_an_empty_ring_are_skipped_not_moved() {
        let ram = O2Memory::single(8 << 20);
        let clock = Clock::stepped();
        let a = MaceAudio::new(clock.clone());
        a.write(MACE_AUDIO, 0);
        write_codec(&a, 28, 0x0800);
        write_codec(&a, 17, 8000);
        write_codec(&a, 15, 1 << 8);
        write_codec(&a, 27, 1 << 8);
        a.write(MACE_AUDIO + 0x40, CTRL_ENABLE);
        a.write(MACE_AUDIO + 0x50, 32 * u64::from(BLOCK)); // 32 blocks of 4 frames
        let io = AudioIo { ram: &ram, ring_base: 0x0010_0000, ust: 0 };
        a.poll(&io);
        clock.step(2_000_000_000);
        a.poll(&io);
        // 2 s at 8 kHz: the last 2000 frames replayed, the ring held 128.
        let text = a.meter.report(&[None, Some(8000), None], &[]);
        assert!(text.contains("analog out 1: 128 moved, guest rate 8000 Hz\n    skipped: stale 14000, dry 1872, ring full 0"), "{text}");
    }

    /// The channels are paced on the machine clock: no frames come due while it is stopped.
    #[test]
    fn a_stopped_machine_moves_no_frames() {
        let ram = O2Memory::single(8 << 20);
        let clock = Clock::stepped();
        let a = MaceAudio::new(clock.clone());
        a.write(MACE_AUDIO, 0);
        write_codec(&a, 28, 0x0800);
        write_codec(&a, 17, 8000);
        write_codec(&a, 15, 1 << 8);
        write_codec(&a, 27, 1 << 8);
        a.write(MACE_AUDIO + 0x40, CTRL_ENABLE);
        a.write(MACE_AUDIO + 0x50, 32 * u64::from(BLOCK));
        let io = AudioIo { ram: &ram, ring_base: 0x0010_0000, ust: 0 };
        a.poll(&io);
        clock.step(10_000_000);
        a.poll(&io);
        let moved = a.msc_ust(1) >> 32;
        assert_eq!(moved, 80, "10 ms at 8 kHz");
        clock.stop();
        clock.step(1_000_000_000);
        a.poll(&io);
        assert_eq!(a.msc_ust(1) >> 32, moved, "a stopped machine plays nothing");
        clock.start();
        clock.step(10_000_000);
        a.poll(&io);
        assert_eq!(a.msc_ust(1) >> 32, moved + 80);
    }

    /// The dump holds, per DAC, the frames it played: the ring's samples,
    /// then the silence of a ring that ran dry, with no host stream.
    #[test]
    fn the_dump_holds_the_frames_each_dac_played() {
        let ram = O2Memory::single(8 << 20);
        let (dump, bytes) = crate::dev::audio_dump::tests::dump();
        let clock = Clock::stepped();
        let mut a = MaceAudio::new(clock.clone());
        a.dump = Some(dump);
        a.write(MACE_AUDIO, 0);
        write_codec(&a, 28, 0x0800);
        write_codec(&a, 9, 0x0c0c); // 6 dB down: the dump follows the DAC gain
        write_codec(&a, 17, 8000);
        write_codec(&a, 15, 1 << 8);
        write_codec(&a, 27, 1 << 8);
        let ring_base = 0x0010_0000u32;
        let ring = |i: u32| ((i as i32 + 1) * 100, -(i as i32 + 1) * 50);
        for i in 0..8u32 {
            let o = ram.dma_offset(ring_base | 0x1000 | i * 8).unwrap();
            ram.put_be(o, 4, (ring(i).0 << 8) as u32);
            ram.put_be(o + 4, 4, (ring(i).1 << 8) as u32);
        }
        a.write(MACE_AUDIO + 0x40, CTRL_ENABLE);
        a.write(MACE_AUDIO + 0x50, 2 * u64::from(BLOCK)); // 8 frames
        let io = AudioIo { ram: &ram, ring_base, ust: 0 };
        a.poll(&io);
        clock.step(1_000_000);
        a.poll(&io); // 8 frames due at 8 kHz: the ring's
        clock.step(1_000_000);
        a.poll(&io); // 8 more: the ring is empty
        let want = |frames: Vec<(i16, i16)>| {
            let mut rec = vec![0u8]; // the first DAC
            rec.extend_from_slice(&8000u32.to_le_bytes());
            rec.extend_from_slice(&(frames.len() as u32).to_le_bytes());
            rec.extend(frames.iter().flat_map(|&(l, r)| [l.to_le_bytes(), r.to_le_bytes()]).flatten());
            rec
        };
        let (gl, gr) = a.st.lock().dac_gain(1);
        assert!(gl < 0.6 && gr < 0.6, "the gain is not unity");
        let scale = |v: i32, g: f32| (v as f32 * g).round() as i16;
        let tone: Vec<(i16, i16)> = (0..8).map(|i| (scale(ring(i).0, gl), scale(ring(i).1, gr))).collect();
        assert_eq!(tone[1], (100, -50), "200 and -100 at about half");
        assert_eq!(bytes.get(), [want(tone), want(vec![(0, 0); 8])].concat());
    }

    /// With the ADC running, the input ring fills with silence (0xff in
    /// each half) up to one block short of full.
    #[test]
    fn the_input_ring_fills_with_silence() {
        let ram = O2Memory::single(8 << 20);
        let clock = Clock::stepped();
        let a = MaceAudio::new(clock.clone());
        a.write(MACE_AUDIO, 0);
        write_codec(&a, 28, 0x1000); // clock 2 on, converters up
        write_codec(&a, 20, 48000);
        write_codec(&a, 15, 2 << 2 | 2); // ADCs from clock 2
        write_codec(&a, 27, 3); // ADCs on
        a.write(MACE_AUDIO + 0x20, 0);
        a.write(MACE_AUDIO + 0x20, CTRL_ENABLE | 6 << 5); // interrupt when full
        let ring_base = 0x0010_0000u32;
        let io = AudioIo { ram: &ram, ring_base, ust: 1 };
        a.poll(&io);
        clock.step(30_000_000);
        a.poll(&io);
        let wp = a.read(MACE_AUDIO + 0x30) as u32;
        assert!(wp > 0, "the engine wrote");
        let m = &ram;
        assert_eq!(m.get_be(m.dma_offset(ring_base).unwrap(), 4), 0xff);
        clock.step(250_000_000);
        a.poll(&io);
        assert_eq!(a.read(MACE_AUDIO + 0x38) as u32, PTR_MASK, "full: one block short");
        assert_ne!(a.isa_bits() & 0x04, 0, "the full threshold raised the input bit");
    }

    /// What the host records reaches the ring as the codec's words: the
    /// sample at bits 23:8, sign extended, over 0xff.
    #[test]
    fn host_sound_reaches_the_input_ring() {
        let ram = O2Memory::single(8 << 20);
        let clock = Clock::stepped();
        let a = MaceAudio::new(clock.clone());
        a.enable_output(AudioConfig { host: crate::config::AudioHost::Null, ..Default::default() });
        a.mic.lock().as_mut().unwrap().tone = Some((0x1234, -2));
        a.write(MACE_AUDIO, 0);
        write_codec(&a, 28, 0x1000);
        write_codec(&a, 20, 48000);
        write_codec(&a, 15, 2 << 2 | 2);
        write_codec(&a, 27, 3);
        a.write(MACE_AUDIO + 0x20, 0);
        a.write(MACE_AUDIO + 0x20, CTRL_ENABLE | 6 << 5);
        let io = AudioIo { ram: &ram, ring_base: 0x0010_0000, ust: 1 };
        a.poll(&io);
        clock.step(1_000_000);
        a.poll(&io);
        let word = |at| ram.get_be(ram.dma_offset(io.ring_base + at).unwrap(), 4);
        assert_eq!((word(0), word(4)), (0x0012_34ff, 0xffff_feff));
        assert_eq!((word(40), word(44)), (0x0012_34ff, 0xffff_feff));
    }

    /// The DAC gain register attenuates by 1.5 dB a step and mutes.
    #[test]
    fn dac_gain_attenuates_and_mutes() {
        let a = MaceAudio::new(Clock::stepped());
        a.write(MACE_AUDIO, 0);
        let gains = |a: &MaceAudio| a.st.lock().dac_gain(1);
        write_codec(&a, 9, 0x0808); // unity
        assert_eq!(gains(&a), (1.0, 1.0));
        write_codec(&a, 9, 0x0c0c); // 6 dB down
        let (l, r) = gains(&a);
        assert!((l - 0.501).abs() < 0.01 && (r - 0.501).abs() < 0.01);
        write_codec(&a, 9, 0x0000); // IRIX's loudest: +12 dB
        assert!((gains(&a).0 - 3.98).abs() < 0.02);
        write_codec(&a, 9, 0x0808);
        write_codec(&a, 11, 0x0400); // left digitally 6 dB down
        assert!((gains(&a).0 - 0.501).abs() < 0.01 && gains(&a).1 == 1.0);
        write_codec(&a, 9, 0x8808); // left muted
        assert_eq!(gains(&a).0, 0.0);
    }

    /// An output channel plays its ring at its DAC's rate, the hardware
    /// read pointer follows, and the threshold bit says when it runs low.
    #[test]
    fn an_output_ring_plays_at_the_dac_rate() {
        let ram = O2Memory::single(8 << 20);
        let clock = Clock::stepped();
        let a = MaceAudio::new(clock.clone());
        a.write(MACE_AUDIO, 0);
        write_codec(&a, 28, 0x0800); // clock 1 on, converters up
        write_codec(&a, 17, 8000);
        write_codec(&a, 15, 1 << 8); // DAC1 from clock 1
        write_codec(&a, 27, 1 << 8); // DAC1 on
        let ring_base = 0x0010_0000u32;
        for i in 0..64u32 {
            let s = ((i as i32 * 100) << 8) as u32;
            let m = &ram;
            let o = m.dma_offset(ring_base | 0x1000 | i * 8).unwrap();
            m.put_be(o, 4, s);
        }
        // Channel 1 (output #1): 2 KB of data, interrupt below 50%.
        a.write(MACE_AUDIO + 0x40, 2 << 5);
        a.write(MACE_AUDIO + 0x40, CTRL_ENABLE | 2 << 5);
        a.write(MACE_AUDIO + 0x50, 0x800);
        assert_eq!(a.read(MACE_AUDIO + 0x58), 0x800);
        assert_eq!(a.isa_bits() & 0x10, 0, "half full is not below half");
        let io = AudioIo { ram: &ram, ring_base, ust: 7 };
        a.poll(&io);
        clock.step(60_000_000);
        a.poll(&io);
        // 8000 Hz for ~60 ms: ~480 pairs, ~120 blocks... capped by the ring.
        let rp = a.read(MACE_AUDIO + 0x48) as u32;
        assert!(rp > 0, "the engine moved its read pointer");
        assert_eq!(a.read(MACE_AUDIO + 0x58) as u32, 0x800u32.wrapping_sub(rp) & PTR_MASK);
        assert_ne!(a.isa_bits() & 0x10, 0, "below half now");
        let mu = a.msc_ust(1);
        assert!((mu >> 32) as u32 > 0 && mu as u32 == 7, "MSC counts in the high word, UST stamped in the low");
    }

    /// IRIX feeds an output ring by reading the read pointer about once a
    /// millisecond and setting the write pointer 17 frames past it at
    /// 8 kHz, which the block pointer rounds down to 16 (2 ms). The service
    /// thread passes about every 2.1 ms when the machine is quiet. Reading
    /// a pointer last moved by such a pass, IRIX fell behind: a pass wanted
    /// 16 or 17 frames, sometimes found fewer and played zeros in the middle
    /// of the tone, so 8 and 11 kHz played sharp and long. Passes every
    /// 100 µs while a channel runs keep the ring from running dry.
    #[test]
    fn frequent_passes_keep_the_ring_ahead_of_irix() {
        let run = |often: bool| {
            let ram = O2Memory::single(8 << 20);
            let clock = Clock::stepped();
            let a = MaceAudio::new(clock.clone());
            a.write(MACE_AUDIO, 0);
            write_codec(&a, 28, 0x0800);
            write_codec(&a, 17, 8000);
            write_codec(&a, 15, 1 << 8);
            write_codec(&a, 27, 1 << 8);
            let ring_base = 0x0010_0000u32;
            for i in 0..1024u32 {
                let o = ram.dma_offset(ring_base | 0x1000 | i * 4).unwrap();
                ram.put_be(o, 4, 1000 << 8);
            }
            a.write(MACE_AUDIO + 0x40, CTRL_ENABLE);
            let io = AudioIo { ram: &ram, ring_base, ust: 0 };
            for step in 0..4000u64 {
                clock.step(if step == 0 { 0 } else { 50_000 });
                if step % 20 == 0 {
                    let rptr = a.read(MACE_AUDIO + 0x48);
                    a.write(MACE_AUDIO + 0x50, rptr + 17 * 8);
                }
                if step % if often { 2 } else { 42 } == 0 {
                    a.poll(&io);
                }
            }
            (a.gaps[0].load(Ordering::Relaxed), a.msc_ust(1) >> 32)
        };
        let (gaps, _) = run(false);
        assert!(gaps > 0, "a pointer only as fresh as a 2 ms pass let the ring run dry");
        let (gaps, frames) = run(true);
        assert_eq!(gaps, 0, "the ring never ran dry");
        assert!((1590..=1600).contains(&frames), "200 ms at 8 kHz played, got {frames}");
    }

    /// Detached host outputs for both DACs, and the host that hears the first. The service
    /// pass and the host step a virtual clock 2 ms at a time.
    fn detached_player(a: &MaceAudio) -> crate::host_audio::test_signal::TestHost {
        use crate::host_audio::test_signal::detached;
        let ((out0, host), (out1, _)) = (detached(48000, 2), detached(IDLE_RATE, 2));
        let mut p = a.player.lock();
        p.out = Some(vec![out0, out1]);
        p.tried_open = true;
        host
    }

    /// Guest memory to a detached host output through the service pass: the host hears the
    /// ring's two tones, each on its own side, and the DAC mute bits silence what follows.
    #[test]
    fn a_tone_in_guest_memory_reaches_the_host_on_a_stepped_clock() {
        use crate::host_audio::test_signal::*;
        let ram = O2Memory::single(8 << 20);
        let clock = Clock::stepped();
        let a = MaceAudio::new(clock.clone());
        let mut host = detached_player(&a);
        a.write(MACE_AUDIO, 0);
        write_codec(&a, 28, 0x0800); // clock 1 on, converters up
        write_codec(&a, 17, 48000);
        write_codec(&a, 15, 1 << 8); // DAC1 from clock 1
        write_codec(&a, 27, 1 << 8); // DAC1 on
        write_codec(&a, 9, 0x0808); // unity gain
        // Five and ten cycles fill the 512-pair ring exactly.
        let (left, right) = (5.0 * 48000.0 / 512.0, 10.0 * 48000.0 / 512.0);
        let tone = tones(512, 48000, left, right, 16000.0);
        let ring_base = 0x0010_0000u32;
        for (i, &v) in tone.iter().enumerate() {
            let o = ram.dma_offset(ring_base | 0x1000 | i as u32 * 4).unwrap();
            ram.put_be(o, 4, (i32::from(v) << 8) as u32);
        }
        a.write(MACE_AUDIO + 0x40, CTRL_ENABLE);
        let io = AudioIo { ram: &ram, ring_base, ust: 0 };
        // The guest keeps the ring full and the service pass plays it.
        let mut pcm = Vec::new();
        let mut run = |n: u64| {
            for _ in 0..n / 2 {
                let rptr = a.read(MACE_AUDIO + 0x48) as u32;
                a.write(MACE_AUDIO + 0x50, u64::from(rptr.wrapping_sub(BLOCK) & PTR_MASK));
                a.poll(&io);
                clock.step(2_000_000);
                pcm.extend(host.render(96));
            }
        };
        run(600);
        let loud = a.msc_ust(1) >> 32;
        write_codec(&a, 9, 0x8888); // both sides muted
        run(300);
        let wall = 0.9;
        let moved = a.msc_ust(1) >> 32;
        assert!(moved as f64 >= 0.99 * wall * 48000.0, "the clock ran: {moved} pairs in {wall:.3} s");
        let heard = sounding(&pcm, 2);
        let frames = (heard.len() / 2) as u64;
        // The rate converter's filter rings for a few frames at each end of
        // a stretch of sound: one stretch, or more where a busy host kept
        // this test from refilling the ring in time.
        // The stream also follows the card's clock, by up to 0.5% slower.
        let most = loud + loud / 200 + 48 * bursts(&pcm, 2) as u64;
        assert!(frames + 9600 >= loud && frames <= most, "{frames} pairs heard of {loud} played before the mute");
        assert_tones(&heard, 2, 48000, left, right, 15000);
    }

    /// The two output channels playing at once at different rates, as the
    /// service pass hands them over, in real time: a 440 Hz tone on the
    /// left from the first at 48 kHz and an 880 Hz tone on the right from
    /// the second at 22.05 kHz. They are one stream on the host, so the
    /// `file:` audio backend holds both, each at its own pitch on its own side.
    #[test]
    fn both_outputs_play_at_their_own_rates_into_one_stream() {
        use crate::host_audio::test_signal::*;
        let a = MaceAudio::new(Clock::stepped());
        let (mut cfg, path) = file_config("o2-two-outputs");
        // Room for what the outputs play while the file's thread is held up.
        cfg.prebuf_ms = 300;
        a.enable_output(cfg);
        let rates = [48000u32, 22050];
        let tone = |rate: u32, hz: f64, n: u64| (16000.0 * (std::f64::consts::TAU * hz * n as f64 / f64::from(rate)).sin()).round() as i16;
        let start = Instant::now();
        let mut sent = [0u64; 2];
        while start.elapsed() < std::time::Duration::from_millis(700) {
            let mut pcm: [Vec<(i16, i16)>; 2] = [Vec::new(), Vec::new()];
            for ch in 0..2 {
                let due = (start.elapsed().as_nanos() * u128::from(rates[ch]) / 1_000_000_000) as u64;
                pcm[ch] = (sent[ch]..due).map(|n| if ch == 0 { (tone(rates[0], 440.0, n), 0) } else { (0, tone(rates[1], 880.0, n)) }).collect();
                sent[ch] = due;
            }
            a.play(&pcm, &rates);
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        // Before what is queued plays out and both run dry.
        assert_eq!(a.underruns(), 0, "neither output ran dry while both were fed");
        // The file is written by its own thread, which a busy host can hold up
        // past any fixed wait: wait until both outputs have played out.
        let deadline = Instant::now() + std::time::Duration::from_secs(30);
        let played_out = |o: &Output| { let s = o.stats(); s.played > 0 && !s.playing && s.queued.is_zero() };
        while !a.player.lock().out.iter().flatten().all(played_out) {
            assert!(Instant::now() < deadline, "the file stopped taking frames");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        // Dropping the outputs completes the file.
        *a.player.lock() = Player::default();
        let (rate, channels, pcm) = read_wav(&path.0);
        assert_eq!((rate, channels), (48000, 2));
        let runs = loud_runs(&pcm, 2, rate, 4000);
        let (from, to) = (runs.first().expect("sound in the file").start, runs.last().unwrap().end);
        // The middle of the sound, clear of either output's start and end.
        let heard = &pcm[(from + 4800) * 2..(to - 4800) * 2];
        assert!(heard.len() / 2 >= 9600, "{} frames with both outputs playing", heard.len() / 2);
        assert_tones(heard, 2, rate, 440.0, 880.0, 15000);
    }

    /// A tone, a 0.3 s stop that runs the host stream dry, then the tone again: both sides of
    /// the gap are the tone and the gap counts an underrun. The ring holds whole cycles, so
    /// 468.75 and 937.5 Hz. On a virtual clock; the host stream itself is tested in `host_audio`.
    #[test]
    fn a_tone_survives_an_underrun_on_a_stepped_host() {
        use crate::host_audio::test_signal::*;
        let ram = O2Memory::single(8 << 20);
        let clock = Clock::stepped();
        let a = MaceAudio::new(clock.clone());
        let mut host = detached_player(&a);
        a.write(MACE_AUDIO, 0);
        write_codec(&a, 28, 0x0800);
        write_codec(&a, 17, 48000);
        write_codec(&a, 15, 1 << 8);
        write_codec(&a, 27, 1 << 8);
        write_codec(&a, 9, 0x0808);
        let (left, right) = (5.0 * 48000.0 / 512.0, 10.0 * 48000.0 / 512.0);
        let ring_base = 0x0010_0000u32;
        for (i, &v) in tones(512, 48000, left, right, 16000.0).iter().enumerate() {
            let o = ram.dma_offset(ring_base | 0x1000 | i as u32 * 4).unwrap();
            ram.put_be(o, 4, (i32::from(v) << 8) as u32);
        }
        let io = AudioIo { ram: &ram, ring_base, ust: 0 };
        // The guest keeps the ring full and the service pass plays it.
        let mut pcm = Vec::new();
        let mut run = |ms: u64| {
            for _ in 0..ms / 2 {
                let rptr = a.read(MACE_AUDIO + 0x48) as u32;
                a.write(MACE_AUDIO + 0x50, u64::from(rptr.wrapping_sub(BLOCK) & PTR_MASK));
                a.poll(&io);
                clock.step(2_000_000);
                pcm.extend(host.render(96));
            }
        };
        let frames = || (a.msc_ust(1) >> 32) as f64;
        a.write(MACE_AUDIO + 0x40, CTRL_ENABLE);
        run(600);
        a.write(MACE_AUDIO + 0x40, 0);
        let (first, before) = (frames(), a.underruns());
        run(300);
        let (paused, underran) = (frames(), a.underruns() - before);
        a.write(MACE_AUDIO + 0x40, CTRL_ENABLE);
        run(600);
        a.write(MACE_AUDIO + 0x40, 0);
        let second = frames() - paused;
        // What the host still holds plays out.
        run(300);
        let heard = Heard { rate: 48000, channels: 2, pcm };
        assert_a_tone_either_side_of_a_pause(&heard, left, right, 8000, [first / 48000.0, second / 48000.0]);
        assert!(underran > 0, "the host stream ran dry while the output was stopped");
    }
}
