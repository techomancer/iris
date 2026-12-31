//! HAL2, the Indy's and Indigo2's audio ASIC, behind HPC3's PBUS: its
//! direct and indirect registers, the three Bresenham clock generators, and
//! the DMA engines of codec A, codec B and the AES transmitter and receiver.
//!
//! Each running engine is paced by a recurring `hptimer` callback
//! (`PACE_PERIOD`) that moves the frames the machine clock says are due, with
//! bounded catch-up. Codec A plays to the host through
//! [`crate::host_audio`], scaled by the CS4216's mute and DAC attenuators
//! and by the 8-bit MDAC volume registers HPC3 forwards
//! ([`Hal2::set_volume_left`], [`Hal2::set_volume_right`]). Codec B records
//! silence and the AES pair loops back; neither reaches the host.
//! `docs/dev/hal2.md` and `docs/dev/cs4216.md` describe the registers.

use std::sync::Arc;
use parking_lot::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use crate::devlog::LogModule;
use std::time::{Duration, Instant};
use std::io::Write;
use crate::traits::{BusRead8, BusRead16, BusRead32, BusRead64, BUS_OK, BUS_ERR, Device, DmaClient, Saveable};
use crate::snapshot::{field_u16, field_u16s, StateTable};
use crate::config::{AudioConfig, AudioHost};
use crate::hptimer::{TimerManager, TimerId, TimerReturn};
use crate::dev::audio_dump::AudioDump;
use crate::host_audio::{Meter, Output as AudioOut, Skip};

// HAL2 Register Offsets (relative to 0x1FBD8000)
pub const HAL2_ISR: u32 = 0x10; // Interrupt Status Register
pub const HAL2_REV: u32 = 0x20; // Revision

pub const HAL2_IAR: u32 = 0x30; // Indirect Address Register
pub const HAL2_IDR0: u32 = 0x40; // Indirect Data Register 0
pub const HAL2_IDR1: u32 = 0x50; // Indirect Data Register 1
pub const HAL2_IDR2: u32 = 0x60; // Indirect Data Register 2
pub const HAL2_IDR3: u32 = 0x70; // Indirect Data Register 3

pub mod isr {
    pub const TSTATUS: u8       = 0x01; // r  transaction busy
    pub const USTATUS: u8       = 0x02; // r  utime armed
    pub const CODEC_MODE: u8    = 0x04; // rw 0=indigo, 1=quad
    pub const GLOBAL_RESET_N: u8 = 0x08; // rw 0=reset entire chip
    pub const CODEC_RESET_N: u8  = 0x10; // rw 0=reset codec/synth only
}

pub mod iar {
    pub const WR: u8 = 0x80;
    pub const RD: u8 = 0x40;
    pub const ADDR_MASK: u8 = 0x0F;
}

// Indirect registers
pub const HAL2_I_STATUS: u8 = 0x00;
pub const HAL2_I_CONTROL: u8 = 0x01;
pub const HAL2_I_PBUS_CH1: u8 = 0x02;
pub const HAL2_I_PBUS_CH2: u8 = 0x03;
pub const HAL2_I_PBUS_CH3: u8 = 0x04;
pub const HAL2_I_PBUS_CH4: u8 = 0x05;
pub const HAL2_I_DMA_END_CH1: u8 = 0x06;
pub const HAL2_I_DMA_END_CH2: u8 = 0x07;
pub const HAL2_I_DMA_END_CH3: u8 = 0x08;
pub const HAL2_I_DMA_END_CH4: u8 = 0x09;
pub const HAL2_I_DMA_DRV_CH1: u8 = 0x0A;
pub const HAL2_I_DMA_DRV_CH2: u8 = 0x0B;
pub const HAL2_I_DMA_DRV_CH3: u8 = 0x0C;
pub const HAL2_I_DMA_DRV_CH4: u8 = 0x0D;
pub const HAL2_I_AES_RX: u8 = 0x0E;
pub const HAL2_I_AES_TX: u8 = 0x0F;

pub mod control {
    pub const DEC_RESET_N: u16 = 0x0001;
    pub const INC_RESET_N: u16 = 0x0002;
    pub const SYN_RESET_N: u16 = 0x0004;
    pub const AES_RX_RESET_N: u16 = 0x0008;
    pub const AES_TX_RESET_N: u16 = 0x0010;
    pub const DAC_RESET_N: u16 = 0x0020;
    pub const ADC_RESET_N: u16 = 0x0040;
    pub const UTO_RESET_N: u16 = 0x0080;
}

// IAR field masks
// Bit 7 (0x0080) selects read vs write; NOT bit 15.
// type = bits 15:12, num = bits 11:8, access_sel = bit 7, param = bits 3:2
const IAR_ACCESS_READ: u16  = 0x0080;   // bit 7: 1=read, 0=write
const IAR_TYPE_MASK: u16    = 0xF000;
const IAR_NUM_MASK: u16     = 0x0F00;
const IAR_PARAM_MASK: u16   = 0x000C;   // bits 3:2

// IAR type field values (bits 15:12)
const IAR_TYPE_DMA: u16        = 0x1000; // codec / AES / synth DMA control
const IAR_TYPE_BRES: u16       = 0x2000; // Bresenham clock generators
const IAR_TYPE_GLOBAL_DMA: u16 = 0x9000; // global DMA enable/drive/endian/relay

// IAR num field values for IAR_TYPE_DMA (bits 11:8)
const IAR_NUM_AES_RX: u16  = 0x0200;
const IAR_NUM_AES_TX: u16  = 0x0300;
const IAR_NUM_CODECA: u16  = 0x0400;
const IAR_NUM_CODECB: u16  = 0x0500;

// IAR param values (from bits 3:2 of the IAR word)
// param 0 = relay/endian/special, param 1 = ctrl1, param 2 = ctrl2, param 3 = drive
const IAR_PARAM_0: u16 = 0x00;
const IAR_PARAM_1: u16 = 0x04;   // HAL2_*_CTRL1_W = ...04
const IAR_PARAM_2: u16 = 0x08;   // HAL2_*_CTRL2_W = ...08
const IAR_PARAM_3: u16 = 0x0C;

// DMA enable register bits (HAL2_DMA_ENABLE_W)
const DMA_EN_AES_RX: u16 = 0x02;
const DMA_EN_AES_TX: u16 = 0x04;
const DMA_EN_CODECA: u16 = 0x08;
const DMA_EN_CODECB: u16 = 0x10;

// Codec CTRL1 bitfield positions
const CTRL1_CHAN_MASK:  u16 = 0x0007; // bits 2:0 – HPC3 DMA channel
const CTRL1_CLOCK_SHIFT: u32 = 3;    // bits 4:3 – CLKID: the BRES generator
                                     // NUMBER, 1..3 (0 = none). Not an index.
const CTRL1_CLOCK_MASK:  u16 = 0x0003;
const CTRL1_MODE_SHIFT:  u32 = 8;    // bits 9:8 – channel mode
const CTRL1_MODE_MASK:   u16 = 0x0003;

// Channel mode values (CTRL1 bits 9:8)
const MODE_MONO:   usize = 1;
const MODE_STEREO: usize = 2;
const MODE_QUAD:   usize = 3;

// CS4216 Codec A CTRL2 bitfields
// IDR0 (codeca_ctrl[1]): bit 10 = MUTE
const CODECA_CTRL2_MUTE: u16 = 0x0400;
// IDR1 (codeca_ctrl[2]): bits 11:7 = LA (left DAC attenuation, 1.5 dB/step),
//                        bits 6:2  = RA (right DAC attenuation, 1.5 dB/step)
const CODECA_CTRL2_LA_SHIFT: u32 = 7;
const CODECA_CTRL2_RA_SHIFT: u32 = 2;
const CODECA_CTRL2_ATTEN_MASK: u16 = 0x001F;

/// CS4216 5-bit DAC attenuator lookup table in Q15 fixed-point (32768 = 0.0 dB).
/// Each step is -1.5 dB: round(32768 * 10^(-1.5 * step / 20)).
const CODEC_ATTEN_Q15: [i32; 32] = [
    32768, 27571, 23198, 19519, 16423, 13818, 11627,  9783,
     8231,  6925,  5827,  4903,  4125,  3471,  2920,  2457,
     2068,  1740,  1464,  1232,  1036,   872,   734,   617,
      519,   437,   368,   309,   260,   219,   184,   155,
];

fn scale_sample(sample: i16, gain_q15_mdac: i64) -> i16 {
    const UNITY: i64 = 32768 * 255;
    if gain_q15_mdac >= UNITY {
        sample
    } else if gain_q15_mdac <= 0 {
        0
    } else {
        ((sample as i64 * gain_q15_mdac) / UNITY)
            .clamp(i16::MIN as i64, i16::MAX as i64) as i16
    }
}


const DRY_LIMIT: u32 = 100;

/// How often a running channel wakes to move samples. A timer per sample
/// (every 21-91 us) cannot keep real time on a host thread: every late or
/// coalesced tick consumed guest audio more slowly than the codec rate, which
/// played as stretched, ever more delayed sound. Instead each wake moves the
/// number of frames the machine clock says are due.
///
/// It must be well under a millisecond. IRIX refills its 202-frame playback
/// ring from a 1 kHz callback that reads the DMA position each time; at 2 ms
/// the position stood still on every other read, and IRIX let the DMA lap
/// the ring: once a lap it wrote only the lap's remainder, and the rest
/// replayed stale audio (a 199-frame jump back every 20 ms at 11025 Hz, 6 ms
/// at 44.1 kHz -- slow, robotic sound).
const PACE_PERIOD: Duration = Duration::from_micros(250);
/// After a host stall, frames more than this far behind are skipped rather
/// than moved in one burst (which would only add latency).
const PACE_MAX_BACKLOG: Duration = Duration::from_millis(100);
/// How much faster than real time a channel may catch up after a late wake
/// (5/4): see `Pacer::due`.
const PACE_CATCHUP_NUM: u64 = 5;
/// How far (in milliseconds of audio) codec A may read past the DMA position
/// the guest last polled. IRIX refills its 202-frame playback ring from a
/// 1 kHz callback, writing only a little ahead of the position it reads.
/// Emulated, that callback runs late when the host is busy (GLQuake), and a
/// channel paced by the wall clock alone then ran into slots not yet
/// refilled and replayed the previous lap (18 ms chunks at 11025 Hz: the
/// "robot" sound). Coupled to the guest's polls, the channel waits for a
/// late callback instead; the host output buffer covers the wait. A guest
/// that does not poll the position (no poll for 50 ms) is not held back.
const READ_AHEAD_MS: u64 = 1;
const PACE_CATCHUP_DEN: u64 = 4;

/// Machine-clock frame pacing for one channel: how many frames are due now.
struct Pacer {
    clock: crate::clock::Clock,
    /// The clock's reading when the channel started.
    start: u64,
    rate: u64,
    done: u64,
    /// Frames of stalls `due` has skipped, until the caller takes them.
    skipped: u64,
}

impl Pacer {
    fn new(rate: u32, clock: &crate::clock::Clock) -> Self {
        Self { clock: clock.clone(), start: clock.now(), rate: rate as u64, done: 0, skipped: 0 }
    }

    /// Frames to move now, counting them as done: what the machine clock says is
    /// due, but never much more than one period's worth.
    ///
    /// The DMA position must move smoothly, as on the hardware. IRIX writes
    /// its playback ring only a few milliseconds ahead of the position it
    /// polls; when a late wake (a busy host) moved everything due at once,
    /// the position leapt past what IRIX had written, the channel read the
    /// previous lap's samples, and sound under load (GLQuake) repeated in
    /// 18 ms chunks. A late wake now moves at most PACE_CATCHUP times a
    /// period's frames and the backlog drains over the next wakes.
    fn due(&mut self) -> u64 {
        self.due_at(Duration::from_nanos(self.clock.now().saturating_sub(self.start)))
    }

    /// [`Pacer::due`] with `elapsed` as the time since the start.
    fn due_at(&mut self, elapsed: Duration) -> u64 {
        let target = (elapsed.as_nanos() as u64).saturating_mul(self.rate) / 1_000_000_000;
        let backlog = target.saturating_sub(self.done);
        let max_backlog = self.rate * PACE_MAX_BACKLOG.as_millis() as u64 / 1000;
        if backlog > max_backlog {
            // Skip the stall rather than replay it.
            self.skipped += target - max_backlog - self.done;
            self.done = target - max_backlog;
        }
        let per_period = (self.rate * PACE_PERIOD.as_micros() as u64).div_ceil(1_000_000);
        let cap = (per_period * PACE_CATCHUP_NUM).div_ceil(PACE_CATCHUP_DEN).max(per_period + 1);
        let due = target.saturating_sub(self.done).min(cap);
        self.done += due;
        due
    }

    fn take_skipped(&mut self) -> u64 {
        std::mem::take(&mut self.skipped)
    }

    /// Frames `due` handed out but not moved after all: still due.
    fn give_back(&mut self, frames: u64) {
        self.done -= frames;
    }
}

// ─── Per-channel mutable state, lives inside a Mutex ─────────────────────────

struct CodecAState {
    // The host stream is opened once at start() and lives until stop().
    // None only before start() or after stop(). It takes frames at the
    // codec's own rate; prebuffering and rate conversion are its business.
    out: Option<AudioOut>,
    nonzero_seen: bool,
}

impl CodecAState {
    fn new() -> Self {
        Self { out: None, nonzero_seen: false }
    }
    fn reset_audio(&mut self) {
        // Keep `out` — stream stays open.  Just reset codec-side state.
        self.nonzero_seen = false;
        // The DAC has stopped: what is queued plays out, and the silence
        // after it is not an underrun.
        if let Some(o) = &mut self.out {
            o.idle();
        }
    }
}

struct AesRxState {
    loopback: std::collections::VecDeque<u32>,
}

// About one second of 48 kHz stereo. TX may run while RX is stopped.
const AES_LOOPBACK_WORDS: usize = 96_000;

impl AesRxState {
    fn push_loopback(&mut self, sample: u32) {
        if self.loopback.len() >= AES_LOOPBACK_WORDS {
            self.loopback.pop_front();
        }
        self.loopback.push_back(sample);
    }
}

/// Indexes of an engine's timer in `Hal2::timers`.
const CODEC_A: usize = 0;
const CODEC_B: usize = 1;
const AES_TX: usize = 2;
const AES_RX: usize = 3;
const DMA_EN: [u16; 4] = [DMA_EN_CODECA, DMA_EN_CODECB, DMA_EN_AES_TX, DMA_EN_AES_RX];
const ARM: [fn(&Hal2); 4] = [Hal2::arm_codeca, Hal2::arm_codecb, Hal2::arm_aestx, Hal2::arm_aesrx];

// ─── HAL2 register state ──────────────────────────────────────────────────────

#[derive(Default)]
struct Hal2State {
    isr: u16,
    iar: u16,
    idr: [u16; 4],

    // Internal Registers
    // ctrl[0] = CTRL1 (IDR0), ctrl[1] = CTRL2 IDR0, ctrl[2] = CTRL2 IDR1
    codeca_ctrl: [u16; 3],
    codecb_ctrl: [u16; 3],
    aestx_ctrl: [u16; 3],
    aesrx_ctrl: [u16; 3],

    bres_clock_sel: [u16; 3],
    bres_clock_inc: [u16; 3],
    bres_clock_modctrl: [u16; 3],
    bres_clock_rate: [u32; 3],

    dma_enable: u16,
    dma_drive: u16,
    dma_endian: u16,
    dma_relay: u16,

    /// External 8-bit Multiplying DAC (MDAC) volume registers at HPC3 PBUS
    /// PIO channel 2 (`0x1fbd8800` = `VOLUME_RIGHT`, `0x1fbd8804` = `VOLUME_LEFT`).
    /// Default to `0xFF` (unity gain) until written by PROM or the OS driver.
    vol_left: u8,
    vol_right: u8,
}

impl Hal2State {
    /// Rate of the generator a codec's CLKID selects. CLKID is the generator
    /// NUMBER (1..3) while `bres_clock_rate` is 0-based, so it needs the shift.
    /// CLKID 0 selects nothing; report 0 rather than inventing a rate.
    fn bres_rate(&self, clk: usize) -> u32 {
        match clk {
            1..=3 => self.bres_clock_rate[clk - 1],
            _ => 0,
        }
    }
    fn codeca_cfg(&self) -> (usize, usize, usize) { decode_ctrl1(self.codeca_ctrl[0]) }
    fn codecb_cfg(&self) -> (usize, usize, usize) { decode_ctrl1(self.codecb_ctrl[0]) }
    fn aestx_cfg(&self) -> (usize, usize, usize) { decode_ctrl1(self.aestx_ctrl[0]) }
    fn aesrx_cfg(&self) -> (usize, usize, usize) { decode_ctrl1(self.aesrx_ctrl[0]) }
    fn channels(&self) -> [usize; 4] { [self.codeca_cfg().0, self.codecb_cfg().0, self.aestx_cfg().0, self.aesrx_cfg().0] }

    /// Combined output gain `(left_gain, right_gain)` in `0..=(32768 * 255)`,
    /// combining the CS4216 Codec A `MUTE` bit (IDR0 bit 10), 5-bit DAC
    /// attenuators `LA`/`RA` (IDR1 bits 11:7 and 6:2, -1.5 dB/step), and the
    /// external 8-bit MDAC registers (`VOLUME_LEFT`, `VOLUME_RIGHT`).
    fn output_gains(&self) -> (i64, i64) {
        if (self.codeca_ctrl[1] & CODECA_CTRL2_MUTE) != 0 {
            return (0, 0);
        }
        let la = ((self.codeca_ctrl[2] >> CODECA_CTRL2_LA_SHIFT) & CODECA_CTRL2_ATTEN_MASK) as usize;
        let ra = ((self.codeca_ctrl[2] >> CODECA_CTRL2_RA_SHIFT) & CODECA_CTRL2_ATTEN_MASK) as usize;
        let gain_l = CODEC_ATTEN_Q15[la] as i64 * self.vol_left as i64;
        let gain_r = CODEC_ATTEN_Q15[ra] as i64 * self.vol_right as i64;
        (gain_l, gain_r)
    }
}

/// A clock generator's output rate. It is a Bresenham counter: every master
/// clock adds `inc`, and each time the sum reaches the modulus it ticks and
/// the modulus is taken off -- at most one tick a master clock. The modulus
/// is programmed as `modctrl = inc - mod - 1`. A modulus of 0 ticks on every
/// master clock: IRIX sets 44.1 kHz from the 44.1 kHz master as inc 0,
/// modctrl 0xffff, which is that, not a stopped clock.
fn bres_rate(master: u32, inc: u16, modctrl: u16) -> u32 {
    let inc = inc as u32;
    let modulus = inc.wrapping_sub(modctrl as u32).wrapping_sub(1) & 0xFFFF;
    if modulus == 0 || inc >= modulus {
        master
    } else {
        master * inc / modulus
    }
}

fn decode_ctrl1(ctrl1: u16) -> (usize, usize, usize) {
    let channel = (ctrl1 & CTRL1_CHAN_MASK) as usize;
    let clock   = ((ctrl1 >> CTRL1_CLOCK_SHIFT) & CTRL1_CLOCK_MASK) as usize;
    let mode    = ((ctrl1 >> CTRL1_MODE_SHIFT)  & CTRL1_MODE_MASK)  as usize;
    (channel, clock, mode)
}

// ─── Hal2 public struct ───────────────────────────────────────────────────────

pub struct Hal2 {
    state: Arc<Mutex<Hal2State>>,
    dma_clients: Vec<Arc<dyn DmaClient>>,
    running: AtomicBool,
    tm: Arc<TimerManager>,
    // Per-channel mutable state
    ca_state: Arc<Mutex<CodecAState>>,
    ar_state: Arc<Mutex<AesRxState>>,
    /// Each engine's pacing timer while armed.
    timers: Mutex<[Option<TimerId>; 4]>,
    // the `audio` entry: which host to play through, and its buffer size.
    audio: AudioConfig,
    /// What codec A moved and skipped (`audio status`); codec B is not counted.
    meter: Arc<Meter>,
    /// IRIS_AUDIO_DUMP=<file>: the frames codec A reads, at its rate, before
    /// its volume (see `audio_dump`).
    dump: Option<Arc<AudioDump>>,
}

/// The rate codec A's stream opens at, until the guest programs one.
const DEFAULT_RATE: u32 = 44100;

// ─── impl Hal2 ────────────────────────────────────────────────────────────────

impl Hal2 {
    pub fn new(tm: &Arc<TimerManager>, dma_clients: Vec<Arc<dyn DmaClient>>) -> Self {
        Self::with_audio(tm, dma_clients, AudioConfig::default())
    }

    /// HAL2 playing through the host and buffer the `audio` entry asks for.
    pub fn with_audio(tm: &Arc<TimerManager>, dma_clients: Vec<Arc<dyn DmaClient>>, audio: AudioConfig) -> Self {
        Self {
            state: Arc::new(Mutex::new(Hal2State {
                isr: 0,
                iar: 0,
                idr: [0; 4],
                codeca_ctrl: [0; 3],
                codecb_ctrl: [0; 3],
                aestx_ctrl: [0; 3],
                aesrx_ctrl: [0; 3],
                bres_clock_sel: [1; 3],          // 1 = 44100 Hz master (IP22 boot tune is 44100 Hz)
                bres_clock_inc: [1; 3],           // reset: inc=1
                bres_clock_modctrl: [0xFFFF; 3],  // reset: mod=1, so modctrl = 1-1-1 = 0xFFFF
                bres_clock_rate: [44100; 3],
                dma_enable: 0,
                dma_drive: 0,
                dma_endian: 0,
                dma_relay: 0,
                vol_left: 0xFF,
                vol_right: 0xFF,
            })),
            dma_clients,
            running: AtomicBool::new(false),
            tm: tm.clone(),
            ca_state: Arc::new(Mutex::new(CodecAState::new())),
            ar_state: Arc::new(Mutex::new(AesRxState { loopback: std::collections::VecDeque::new() })),
            timers: Mutex::new([None; 4]),
            audio,
            meter: Meter::new("HAL2", &["analog out"]),
            dump: AudioDump::from_env(),
        }
    }

    /// Times the host stream ran dry while codec A was playing.
    pub fn underrun_count(&self) -> u64 {
        self.ca_state.lock().out.as_ref().map_or(0, |o| o.stats().underruns)
    }

    pub fn set_volume_left(&self, val: u8) {
        let mut s = self.state.lock();
        if s.vol_left != val {
            dlog_dev!(LogModule::Hal2, "HAL2: VOLUME_LEFT 0x{:02x} -> 0x{:02x}", s.vol_left, val);
            s.vol_left = val;
        }
    }

    pub fn set_volume_right(&self, val: u8) {
        let mut s = self.state.lock();
        if s.vol_right != val {
            dlog_dev!(LogModule::Hal2, "HAL2: VOLUME_RIGHT 0x{:02x} -> 0x{:02x}", s.vol_right, val);
            s.vol_right = val;
        }
    }

    pub fn volume_left(&self) -> u8 {
        self.state.lock().vol_left
    }

    pub fn volume_right(&self) -> u8 {
        self.state.lock().vol_right
    }

    /// Power-on reset: restore all registers and per-channel state to defaults.
    /// Must only be called after `stop()` has cancelled all timers.
    pub fn power_on(&self) {
        {
            let mut s = self.state.lock();
            s.isr = 0;
            s.iar = 0;
            s.idr = [0; 4];
            s.codeca_ctrl = [0; 3];
            s.codecb_ctrl = [0; 3];
            s.aestx_ctrl  = [0; 3];
            s.aesrx_ctrl  = [0; 3];
            s.bres_clock_sel     = [1; 3];
            s.bres_clock_inc     = [1; 3];
            s.bres_clock_modctrl = [0xFFFF; 3];
            s.bres_clock_rate    = [44100; 3];
            s.dma_enable = 0;
            s.dma_drive  = 0;
            s.dma_endian = 0;
            s.dma_relay  = 0;
            s.vol_left   = 0xFF;
            s.vol_right  = 0xFF;
        }
        // Per-channel states: timers already stopped by stop(), just clear audio state.
        self.ca_state.lock().reset_audio();
        self.ar_state.lock().loopback.clear();
    }

    // ── Codec A output timer ──────────────────────────────────────────────────

    fn arm_codeca(&self) {
        let (dma_ch, mode, rate, pitch_rate) = {
            let s = self.state.lock();
            let (ch, clk, mode) = s.codeca_cfg();
            let rate = s.bres_rate(clk);
            let (_, cb_clk, _) = s.codecb_cfg();
            let cb_rate = s.bres_rate(cb_clk);
            // Codec A is the DAC, so playback is paced by codec A's own
            // clock. Codec B is the ADC and has no say in playback pitch.
            let pitch_rate = if rate > 0 { rate } else if cb_rate > 0 { cb_rate } else { 44100 };
            (ch, mode, rate, pitch_rate)
        };

        if rate == 0 || dma_ch >= self.dma_clients.len() { return; }
        crate::pf_instant!(crate::perfetto::events::HAL2_ARM, 0 << 8 | dma_ch);

        let dma_client = self.dma_clients[dma_ch].clone();
        let state = self.state.clone();
        let ca_state = self.ca_state.clone();
        let meter = self.meter.clone();
        let dump = self.dump.clone();
        // The frames one wake moves, kept between wakes: for the host, and as read.
        let mut pcm: Vec<i16> = Vec::new();
        let mut raw: Vec<(i16, i16)> = Vec::new();

        self.pace(CODEC_A, pitch_rate, move |pacer| {
            let mut due = pacer.due();
            meter.skipped(0, Skip::Stale, pacer.take_skipped());
            // Keep within READ_AHEAD_MS of the position the guest last polled
            // (see READ_AHEAD_MS); the rest stays due for the next wake.
            if let Some(ahead_words) = dma_client.read_ahead_of_poll() {
                let words_per_frame: u64 = match mode { MODE_MONO => 1, MODE_QUAD => 4, _ => 2 };
                let limit = (pitch_rate as u64 * READ_AHEAD_MS).div_ceil(1000);
                let allowed = limit.saturating_sub(ahead_words / words_per_frame);
                if due > allowed {
                    pacer.give_back(due - allowed);
                    due = allowed;
                }
            }
            if due == 0 {
                return TimerReturn::Continue;
            }
            crate::pf_scope!(crate::perfetto::events::HAL2_PACE, due);
            let (gain_l, gain_r) = state.lock().output_gains();
            let mut st = ca_state.lock();

            // Read the channel even with no host output, so the kernel's
            // PDMA_CTRL_ACT wait clears.
            pcm.clear();
            raw.clear();
            let mut got = 0;
            for _ in 0..due {
                if let Some((l, r)) = read_frame_from(&dma_client, mode) {
                    got += 1;
                    if dump.is_some() {
                        raw.push((l, r));
                    }
                    if st.out.is_none() { continue; }
                    if !st.nonzero_seen && (l != 0 || r != 0) {
                        dlog_dev!(LogModule::Hal2, "HAL2: Codec A first non-zero: l={} r={}", l, r);
                        st.nonzero_seen = true;
                    }
                    pcm.push(scale_sample(l, gain_l));
                    pcm.push(scale_sample(r, gain_r));
                }
            }
            meter.add(0, got);
            meter.skipped(0, Skip::Dry, due - got);
            if let Some(d) = dump.as_ref() {
                d.record(0, pitch_rate, raw.iter().copied());
            }
            if let Some(o) = st.out.as_mut() {
                if o.rate() != pitch_rate {
                    match o.set_rate(pitch_rate) {
                        Ok(()) => dlog_dev!(LogModule::Hal2, "HAL2: Codec A plays at {}Hz (pitch={})", rate, pitch_rate),
                        Err(e) => dlog_dev!(LogModule::Hal2, "HAL2: Codec A: {}", e),
                    }
                }
                o.write(&pcm);
            }

            TimerReturn::Continue
        });
    }

    /// Wake `engine` every `PACE_PERIOD` with a pacer counting `rate` frames a second on the machine clock.
    fn pace(&self, engine: usize, rate: u32, mut tick: impl FnMut(&mut Pacer) -> TimerReturn + Send + 'static) {
        let mut timers = self.timers.lock();
        if timers[engine].is_some() { return; }
        let mut pacer = Pacer::new(rate, self.tm.clock());
        timers[engine] = Some(self.tm.add_recurring(Instant::now() + PACE_PERIOD, PACE_PERIOD, move || tick(&mut pacer)));
    }

    fn stop_timer(&self, engine: usize) {
        let id = self.timers.lock()[engine].take();
        if let Some(id) = id {
            self.tm.remove(id);
            crate::pf_instant!(crate::perfetto::events::HAL2_DISARM, engine);
        }
    }

    /// Stop `engine`'s timer and reset what it fed: codec A keeps its host
    /// stream open, and the AES receive loopback is emptied.
    fn disarm(&self, engine: usize) {
        self.stop_timer(engine);
        match engine {
            CODEC_A => self.ca_state.lock().reset_audio(),
            AES_RX => self.ar_state.lock().loopback.clear(),
            _ => {}
        }
    }

    /// Enable `engine`: a fresh start, with a timer only while its channel is active.
    fn enable(&self, engine: usize) {
        self.disarm(engine);
        let ch = self.state.lock().channels()[engine];
        if self.dma_clients.get(ch).is_some_and(|c| c.is_active()) { ARM[engine](self); }
    }

    /// Wire each channel's start and stop to its engines' timers: a stopped channel moves nothing.
    pub fn watch_dma(self: &Arc<Self>) {
        for (ch, dma) in self.dma_clients.iter().enumerate() {
            let me = Arc::downgrade(self);
            dma.on_active_change(Box::new(move |active| if let Some(h) = me.upgrade() { h.dma_edge(ch, active) }));
        }
    }

    /// Runs under the channel's lock: it takes `state`, `timers` and the timer manager,
    /// none of which a thread holds while waiting for a channel, and never `ca_state`.
    fn dma_edge(&self, ch: usize, active: bool) {
        let (en, chans) = { let s = self.state.lock(); (s.dma_enable, s.channels()) };
        for engine in (CODEC_A..=AES_RX).filter(|&e| en & DMA_EN[e] != 0 && chans[e] == ch) {
            if active { ARM[engine](self); } else { self.stop_timer(engine); }
        }
    }

    // ── Codec B input (silence writer) timer ─────────────────────────────────

    fn arm_codecb(&self) {
        let (dma_ch, mode, rate) = {
            let s = self.state.lock();
            let (ch, clk, raw_mode) = s.codecb_cfg();
            let mode = if raw_mode != 0 {
                raw_mode
            } else if (s.isr & isr::CODEC_MODE as u16) != 0 {
                MODE_QUAD
            } else {
                MODE_STEREO
            };
            let rate = s.bres_rate(clk);
            (ch, mode, rate)
        };

        if rate == 0 || dma_ch >= self.dma_clients.len() { return; }
        crate::pf_instant!(crate::perfetto::events::HAL2_ARM, 1 << 8 | dma_ch);

        let dma_client = self.dma_clients[dma_ch].clone();
        self.pace(CODEC_B, rate, move |pacer| {
            for _ in 0..pacer.due() {
                let _ = dma_client.write(0, false);
                if mode == MODE_STEREO || mode == MODE_QUAD {
                    let _ = dma_client.write(0, false);
                }
                if mode == MODE_QUAD {
                    let _ = dma_client.write(0, false);
                    let _ = dma_client.write(0, false);
                }
            }
            TimerReturn::Continue
        });
    }

    // ── AES TX drain timer (no host output) ──────────────────────────────────

    fn arm_aestx(&self) {
        let (dma_ch, rate) = {
            let s = self.state.lock();
            let (ch, clk, _mode) = s.aestx_cfg();
            let rate = s.bres_rate(clk);
            (ch, rate)
        };

        if rate == 0 || dma_ch >= self.dma_clients.len() { return; }
        crate::pf_instant!(crate::perfetto::events::HAL2_ARM, 2 << 8 | dma_ch);

        let dma_client = self.dma_clients[dma_ch].clone();
        let ar_state = self.ar_state.clone();
        self.pace(AES_TX, rate, move |pacer| {
            for _ in 0..pacer.due() {
                if let Some((val, st)) = dma_client.read() {
                    if !st.refused() {
                        ar_state.lock().push_loopback(val);
                    }
                }
            }
            TimerReturn::Continue
        });
    }

    // ── AES RX loopback write timer ───────────────────────────────────────────

    fn arm_aesrx(&self) {
        let (dma_ch, rate) = {
            let s = self.state.lock();
            let (ch, clk, _mode) = s.aesrx_cfg();
            let rate = s.bres_rate(clk);
            (ch, rate)
        };

        if rate == 0 || dma_ch >= self.dma_clients.len() { return; }
        crate::pf_instant!(crate::perfetto::events::HAL2_ARM, 3 << 8 | dma_ch);

        let dma_client = self.dma_clients[dma_ch].clone();
        let ar_state = self.ar_state.clone();
        self.pace(AES_RX, rate, move |pacer| {
            for _ in 0..pacer.due() {
                let val = ar_state.lock().loopback.pop_front().unwrap_or(0);
                let _ = dma_client.write(val, false);
            }
            TimerReturn::Continue
        });
    }

    // ── React to dma_enable changes ───────────────────────────────────────────
    // dma_drive uses physical HPC3 channel bits (unrelated to device indices)
    // so we gate arming only on dma_enable.

    fn apply_dma_enable(&self, old: u16, new: u16) {
        let changed = |bit: u16| (old & bit) != (new & bit);
        let enabled = |bit: u16| (new & bit) != 0;

        if changed(DMA_EN_CODECA) {
            if enabled(DMA_EN_CODECA) {
                dlog_dev!(LogModule::Hal2, "HAL2: Codec A DMA enabled");
                self.enable(CODEC_A);
            } else {
                dlog_dev!(LogModule::Hal2, "HAL2: Codec A DMA disabled");
                self.disarm(CODEC_A);
            }
        }

        if changed(DMA_EN_CODECB) {
            if enabled(DMA_EN_CODECB) {
                dlog_dev!(LogModule::Hal2, "HAL2: Codec B DMA enabled");
                self.enable(CODEC_B);
            } else {
                dlog_dev!(LogModule::Hal2, "HAL2: Codec B DMA disabled");
                self.disarm(CODEC_B);
            }
        }

        if changed(DMA_EN_AES_TX) {
            if enabled(DMA_EN_AES_TX) {
                dlog_dev!(LogModule::Hal2, "HAL2: AES TX DMA enabled");
                self.enable(AES_TX);
            } else {
                dlog_dev!(LogModule::Hal2, "HAL2: AES TX DMA disabled");
                self.disarm(AES_TX);
            }
        }

        if changed(DMA_EN_AES_RX) {
            if enabled(DMA_EN_AES_RX) {
                dlog_dev!(LogModule::Hal2, "HAL2: AES RX DMA enabled");
                self.enable(AES_RX);
            } else {
                dlog_dev!(LogModule::Hal2, "HAL2: AES RX DMA disabled");
                self.disarm(AES_RX);
            }
        }
    }

    fn disarm_all(&self) {
        (CODEC_A..=AES_RX).for_each(|e| self.disarm(e));
    }

    // ── Register access ───────────────────────────────────────────────────────

    fn update_rates(state: &mut Hal2State) {
        for i in 0..3 {
            let master = match state.bres_clock_sel[i] {
                0 => 48000u32,
                1 => 44100,
                _ => 48000,
            };
            state.bres_clock_rate[i] = bres_rate(master,
                state.bres_clock_inc[i], state.bres_clock_modctrl[i]);
        }
    }

    fn handle_iar_write(&self, val: u16) {
        let mut state = self.state.lock();
        state.iar = val;

        let is_read  = (val & IAR_ACCESS_READ) != 0;
        let typ      = val & IAR_TYPE_MASK;
        let num      = val & IAR_NUM_MASK;
        let param    = val & IAR_PARAM_MASK;
        let bres_idx = ((val >> 8) & 0xF) as usize;

        if is_read {
            let subword = val & 1; // 0 = R0 (first 16-bit word), 1 = R1 (second 16-bit word into IDR0)
            match typ {
                IAR_TYPE_GLOBAL_DMA => match param {
                    IAR_PARAM_0 => state.idr[0] = state.dma_relay,
                    IAR_PARAM_1 => state.idr[0] = state.dma_enable,
                    IAR_PARAM_2 => state.idr[0] = state.dma_endian,
                    IAR_PARAM_3 => state.idr[0] = state.dma_drive,
                    _ => {}
                },
                IAR_TYPE_DMA => match num {
                    IAR_NUM_CODECA => match param {
                        IAR_PARAM_1 => state.idr[0] = state.codeca_ctrl[0],
                        IAR_PARAM_2 => if subword == 1 {
                            state.idr[0] = state.codeca_ctrl[2];
                        } else {
                            state.idr[0] = state.codeca_ctrl[1];
                            state.idr[1] = state.codeca_ctrl[2];
                        },
                        _ => {}
                    },
                    IAR_NUM_CODECB => match param {
                        IAR_PARAM_1 => state.idr[0] = state.codecb_ctrl[0],
                        IAR_PARAM_2 => if subword == 1 {
                            state.idr[0] = state.codecb_ctrl[2];
                        } else {
                            state.idr[0] = state.codecb_ctrl[1];
                            state.idr[1] = state.codecb_ctrl[2];
                        },
                        _ => {}
                    },
                    IAR_NUM_AES_TX => match param {
                        IAR_PARAM_1 => state.idr[0] = state.aestx_ctrl[0],
                        IAR_PARAM_2 => if subword == 1 {
                            state.idr[0] = state.aestx_ctrl[2];
                        } else {
                            state.idr[0] = state.aestx_ctrl[1];
                            state.idr[1] = state.aestx_ctrl[2];
                        },
                        _ => {}
                    },
                    IAR_NUM_AES_RX => match param {
                        IAR_PARAM_1 => state.idr[0] = state.aesrx_ctrl[0],
                        IAR_PARAM_2 => if subword == 1 {
                            state.idr[0] = state.aesrx_ctrl[2];
                        } else {
                            state.idr[0] = state.aesrx_ctrl[1];
                            state.idr[1] = state.aesrx_ctrl[2];
                        },
                        _ => {}
                    },
                    _ => {}
                },
                IAR_TYPE_BRES if bres_idx >= 1 && bres_idx <= 3 => {
                    let idx = bres_idx - 1;
                    match param {
                        IAR_PARAM_1 => state.idr[0] = state.bres_clock_sel[idx],
                        IAR_PARAM_2 => if subword == 1 {
                            state.idr[0] = state.bres_clock_modctrl[idx];
                        } else {
                            state.idr[0] = state.bres_clock_inc[idx];
                            state.idr[1] = state.bres_clock_modctrl[idx];
                        },
                        _ => {}
                    }
                }
                _ => {}
            }
        } else {
            // Write path — handle DMA enable specially (need old value)
            match typ {
                IAR_TYPE_GLOBAL_DMA => match param {
                    IAR_PARAM_0 => state.dma_relay  = state.idr[0],
                    IAR_PARAM_1 => {
                        let old = state.dma_enable;
                        let new = state.idr[0];
                        state.dma_enable = new;
                        if old != new { dlog_dev!(LogModule::Hal2, "HAL2: DMA enable 0x{:02x} -> 0x{:02x}", old, new); }
                        drop(state);
                        self.apply_dma_enable(old, new);
                        return;
                    }
                    IAR_PARAM_2 => state.dma_endian = state.idr[0],
                    IAR_PARAM_3 => {
                        if state.dma_drive != state.idr[0] {
                            dlog_dev!(LogModule::Hal2, "HAL2: DMA drive 0x{:02x} -> 0x{:02x}", state.dma_drive, state.idr[0]);
                        }
                        state.dma_drive = state.idr[0];
                    }
                    _ => {}
                },
                IAR_TYPE_DMA => {
                    // CTRL1 writes (param=1) may change the channel number or clock index
                    // for an already-active channel — re-arm it if DMA is currently enabled.
                    let rearm = match (num, param) {
                        (IAR_NUM_CODECA, IAR_PARAM_1) => {
                            state.codeca_ctrl[0] = state.idr[0];
                            (state.dma_enable & DMA_EN_CODECA) != 0
                        }
                        (IAR_NUM_CODECA, IAR_PARAM_2) => {
                            state.codeca_ctrl[1] = state.idr[0]; state.codeca_ctrl[2] = state.idr[1]; false
                        }
                        (IAR_NUM_CODECB, IAR_PARAM_1) => {
                            state.codecb_ctrl[0] = state.idr[0];
                            (state.dma_enable & DMA_EN_CODECB) != 0
                        }
                        (IAR_NUM_CODECB, IAR_PARAM_2) => {
                            state.codecb_ctrl[1] = state.idr[0]; state.codecb_ctrl[2] = state.idr[1]; false
                        }
                        (IAR_NUM_AES_TX, IAR_PARAM_1) => {
                            state.aestx_ctrl[0] = state.idr[0];
                            (state.dma_enable & DMA_EN_AES_TX) != 0
                        }
                        (IAR_NUM_AES_TX, IAR_PARAM_2) => {
                            state.aestx_ctrl[1] = state.idr[0]; state.aestx_ctrl[2] = state.idr[1]; false
                        }
                        (IAR_NUM_AES_RX, IAR_PARAM_1) => {
                            state.aesrx_ctrl[0] = state.idr[0];
                            (state.dma_enable & DMA_EN_AES_RX) != 0
                        }
                        (IAR_NUM_AES_RX, IAR_PARAM_2) => {
                            state.aesrx_ctrl[1] = state.idr[0]; state.aesrx_ctrl[2] = state.idr[1]; false
                        }
                        _ => false,
                    };
                    if rearm {
                        drop(state);
                        match num {
                            IAR_NUM_CODECA => self.enable(CODEC_A),
                            IAR_NUM_CODECB => self.enable(CODEC_B),
                            IAR_NUM_AES_TX => self.enable(AES_TX),
                            IAR_NUM_AES_RX => self.enable(AES_RX),
                            _ => {}
                        }
                        return;
                    }
                }
                IAR_TYPE_BRES if bres_idx >= 1 && bres_idx <= 3 => {
                    let idx = bres_idx - 1;
                    let changed = match param {
                        IAR_PARAM_1 => {
                            state.bres_clock_sel[idx] = state.idr[0];
                            Self::update_rates(&mut state);
                            let master = if state.bres_clock_sel[idx] == 0 { 48000 } else { 44100 };
                            dlog_dev!(LogModule::Hal2, "HAL2: BRES{} sel={} ({}Hz master) → {}Hz",
                                bres_idx, state.bres_clock_sel[idx], master, state.bres_clock_rate[idx]);
                            true
                        }
                        IAR_PARAM_2 => {
                            state.bres_clock_inc[idx]     = state.idr[0];
                            state.bres_clock_modctrl[idx] = state.idr[1];
                            Self::update_rates(&mut state);
                            dlog_dev!(LogModule::Hal2, "HAL2: BRES{} inc={} modctrl={} → {}Hz",
                                bres_idx, state.bres_clock_inc[idx], state.bres_clock_modctrl[idx],
                                state.bres_clock_rate[idx]);
                            true
                        }
                        _ => false,
                    };
                    if changed {
                        drop(state);
                        // reclock_active compares against codec CLKIDs, which
                        // are generator numbers, so pass the 1-based value.
                        self.reclock_active(bres_idx);
                        return;
                    }
                }
                _ => {}
            }
        }
    }

    /// Re-arm any active channels using generator `bres_idx` (1..3, the same
    /// basis as a codec CTRL1 CLKID).
    fn reclock_active(&self, bres_idx: usize) {
        // Read current clock indices and active mask under lock, then re-arm outside lock.
        let (ca_clk, cb_clk, at_clk, ar_clk, dma_enable) = {
            let s = self.state.lock();
            let (_, ca_clk, _) = s.codeca_cfg();
            let (_, cb_clk, _) = s.codecb_cfg();
            let (_, at_clk, _) = s.aestx_cfg();
            let (_, ar_clk, _) = s.aesrx_cfg();
            (ca_clk, cb_clk, at_clk, ar_clk, s.dma_enable)
        };

        // Codec A re-arms when the generator it selected is reprogrammed. It
        // no longer re-arms on a codec B change: its period is its own now.
        if (dma_enable & DMA_EN_CODECA) != 0 && ca_clk == bres_idx {
            self.enable(CODEC_A);
        }
        if (dma_enable & DMA_EN_CODECB) != 0 && cb_clk == bres_idx {
            self.enable(CODEC_B);
        }
        if (dma_enable & DMA_EN_AES_TX) != 0 && at_clk == bres_idx {
            self.enable(AES_TX);
        }
        if (dma_enable & DMA_EN_AES_RX) != 0 && ar_clk == bres_idx {
            self.enable(AES_RX);
        }
    }

    pub fn read(&self, addr: u32) -> BusRead16 {
        let offset = addr & 0xFF;
        let state = self.state.lock();

        let val: u16 = match offset & 0xF0 {
            HAL2_ISR  => state.isr,
            HAL2_REV  => 0x4010,
            HAL2_IAR  => state.iar,
            HAL2_IDR0 => state.idr[0],
            HAL2_IDR1 => state.idr[1],
            HAL2_IDR2 => state.idr[2],
            HAL2_IDR3 => state.idr[3],
            _ => 0,
        };

        dlog_dev!(LogModule::Hal2, "HAL2: Read offset {:02x} -> {:04x}", offset, val);
        BusRead16::ok(val)
    }

    pub fn write(&self, addr: u32, val: u16) -> u32 {
        let offset = addr & 0xFF;

        dlog_dev!(LogModule::Hal2, "HAL2: Write offset {:02x} <- {:04x}", offset, val);

        match offset & 0xF0 {
            HAL2_ISR => {
                        let old_enable;
                {
                    let mut state = self.state.lock();
                    old_enable = state.dma_enable;
                    if (val & (isr::GLOBAL_RESET_N as u16)) == 0 {
                        dlog_dev!(LogModule::Hal2, "HAL2: global reset (ISR=0x{:04x})", val);
                        state.dma_enable = 0;
                        state.dma_drive  = 0;
                        state.codeca_ctrl = [0; 3];
                        state.codecb_ctrl = [0; 3];
                        state.aestx_ctrl  = [0; 3];
                        state.aesrx_ctrl  = [0; 3];
                        state.bres_clock_sel     = [1; 3];
                        state.bres_clock_inc     = [1; 3];
                        state.bres_clock_modctrl = [0xFFFF; 3];
                        state.bres_clock_rate    = [44100; 3];
                    } else if (val & (isr::CODEC_RESET_N as u16)) == 0 {
                        dlog_dev!(LogModule::Hal2, "HAL2: codec reset (ISR=0x{:04x})", val);
                        state.dma_enable &= !(DMA_EN_CODECA | DMA_EN_CODECB | DMA_EN_AES_TX | DMA_EN_AES_RX);
                        state.codeca_ctrl = [0; 3];
                        state.codecb_ctrl = [0; 3];
                        state.aestx_ctrl  = [0; 3];
                        state.aesrx_ctrl  = [0; 3];
                    }
                    state.isr = val;
                }
                // Apply any DMA enable changes that happened during reset
                let new_enable = self.state.lock().dma_enable;
                if old_enable != new_enable {
                    self.apply_dma_enable(old_enable, new_enable);
                }
            }
            HAL2_IAR  => self.handle_iar_write(val),
            HAL2_IDR0 => self.state.lock().idr[0] = val,
            HAL2_IDR1 => self.state.lock().idr[1] = val,
            HAL2_IDR2 => self.state.lock().idr[2] = val,
            HAL2_IDR3 => self.state.lock().idr[3] = val,
            _ => {}
        }
        BUS_OK
    }

    pub fn register_locks(self: &Arc<Self>) {
        use crate::locks::register_mutex_fn;
        register_mutex_fn("hal2::state",    self, |h| h.state.is_locked());
        register_mutex_fn("hal2::ca_state", self, |h| h.ca_state.is_locked());
        register_mutex_fn("hal2::ar_state", self, |h| h.ar_state.is_locked());
        register_mutex_fn("hal2::timers",   self, |h| h.timers.is_locked());
    }
}

// ─── DMA read helper (free function to avoid borrow issues in closures) ───────

fn read_frame_from(client: &Arc<dyn DmaClient>, mode: usize) -> Option<(i16, i16)> {
    if mode == MODE_MONO {
        let (v, st) = client.read()?;
        if st.refused() { return None; }
        let s = v as i16;
        Some((s, s))
    } else {
        let (lv, lst) = client.read()?;
        if lst.refused() { return None; }
        let (rv, rst) = match client.read() {
            Some(r) => r,
            None => return Some((lv as i16, lv as i16)),
        };
        let r = if rst.refused() { lv as i16 } else { rv as i16 };
        if mode == MODE_QUAD {
            let _ = client.read();
            let _ = client.read();
        }
        Some((lv as i16, r))
    }
}

// ─── Device impl ──────────────────────────────────────────────────────────────

impl Device for Hal2 {
    fn step(&self, _cycles: u64) {}

    fn start(&self) {
        self.running.store(true, Ordering::Release);
        // Open persistent audio output once.  Codec A timer will push into it.
        let audio = crate::host_audio::open_output(&self.audio, "HAL2", 2, DEFAULT_RATE, Some(&iris_env::AUDIO_CAPTURE_HAL2));
        self.ca_state.lock().out = audio;

        // Re-arm any channels that were already enabled (e.g. after a snapshot restore)
        let dma_enable = self.state.lock().dma_enable;
        self.apply_dma_enable(0, dma_enable);
    }

    fn stop(&self) {
        self.running.store(false, Ordering::Release);
        self.disarm_all();
        // Drop the audio output stream.
        self.ca_state.lock().out = None;
    }

    fn is_running(&self) -> bool {
        self.running.load(Ordering::Acquire)
    }

    /// `audio status`: codec A is the only output counted. Its rate is the
    /// guest's while its timer runs.
    fn audio_frames(&self) -> Option<u64> {
        Some(self.meter.total())
    }

    fn audio_report(&self) -> Option<String> {
        let ca = self.ca_state.lock();
        let rate = self.timers.lock()[CODEC_A].is_some().then(|| {
            let s = self.state.lock();
            s.bres_rate(s.codeca_cfg().1)
        }).filter(|&r| r > 0);
        let outs: Vec<&AudioOut> = ca.out.iter().collect();
        Some(self.meter.report(&[rate], &outs))
    }
}

/// The guest's registers, but for the volume, which HPC3 keeps. `start` arms the enabled engines from them.
impl Saveable for Hal2 {
    fn save_state(&self) -> toml::Value {
        let s = self.state.lock();
        StateTable::new()
            .u16("isr", s.isr)
            .u16("iar", s.iar)
            .u16s("idr", &s.idr)
            .u16s("codeca_ctrl", &s.codeca_ctrl)
            .u16s("codecb_ctrl", &s.codecb_ctrl)
            .u16s("aestx_ctrl", &s.aestx_ctrl)
            .u16s("aesrx_ctrl", &s.aesrx_ctrl)
            .u16s("bres_clock_sel", &s.bres_clock_sel)
            .u16s("bres_clock_inc", &s.bres_clock_inc)
            .u16s("bres_clock_modctrl", &s.bres_clock_modctrl)
            .u16("dma_enable", s.dma_enable)
            .u16("dma_drive", s.dma_drive)
            .u16("dma_endian", s.dma_endian)
            .u16("dma_relay", s.dma_relay)
            .build()
    }

    fn load_state(&self, v: &toml::Value) -> Result<(), String> {
        let mut s = self.state.lock();
        s.isr = field_u16(v, "isr")?;
        s.iar = field_u16(v, "iar")?;
        s.idr = field_u16s(v, "idr")?;
        s.codeca_ctrl = field_u16s(v, "codeca_ctrl")?;
        s.codecb_ctrl = field_u16s(v, "codecb_ctrl")?;
        s.aestx_ctrl = field_u16s(v, "aestx_ctrl")?;
        s.aesrx_ctrl = field_u16s(v, "aesrx_ctrl")?;
        s.bres_clock_sel = field_u16s(v, "bres_clock_sel")?;
        s.bres_clock_inc = field_u16s(v, "bres_clock_inc")?;
        s.bres_clock_modctrl = field_u16s(v, "bres_clock_modctrl")?;
        s.dma_enable = field_u16(v, "dma_enable")?;
        s.dma_drive = field_u16(v, "dma_drive")?;
        s.dma_endian = field_u16(v, "dma_endian")?;
        s.dma_relay = field_u16(v, "dma_relay")?;
        Self::update_rates(&mut s);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bres_modulus_zero_runs_at_the_master_rate() {
        // What IRIX writes for 44.1 kHz from the 44.1 kHz master, and for
        // 48 kHz from 48 kHz: both are the master rate.
        assert_eq!(bres_rate(44100, 0, 0xFFFF), 44100);
        assert_eq!(bres_rate(48000, 1, 0xFFFF), 48000);
        // inc 4, modulus 8 (modctrl = 4 - 8 - 1): half the master rate.
        assert_eq!(bres_rate(44100, 4, 4u16.wrapping_sub(8).wrapping_sub(1)), 22050);
        // No increment into a nonzero modulus never ticks.
        assert_eq!(bres_rate(48000, 0, 0u16.wrapping_sub(4).wrapping_sub(1)), 0);
    }

    #[test]
    fn pacer_spreads_catch_up_after_a_late_wake() {
        let clock = crate::clock::Clock::stepped();
        let mut p = Pacer::new(11025, &clock);
        clock.step(10_000_000);
        let per_period = (11025 * PACE_PERIOD.as_micros() as u64).div_ceil(1_000_000);
        let first = p.due();
        assert!(first <= (per_period * 5).div_ceil(4).max(per_period + 1), "moved {} at once", first);
        let mut total = first;
        for _ in 0..200 { total += p.due(); }
        assert!(total >= 110, "backlog not delivered: {}", total);
    }

    /// A stopped machine clock owes no frames.
    #[test]
    fn pacer_waits_while_the_machine_clock_is_stopped() {
        let clock = crate::clock::Clock::new();
        let mut p = Pacer::new(44100, &clock);
        clock.stop();
        p.due();
        std::thread::sleep(Duration::from_millis(5));
        assert_eq!(p.due(), 0);
    }

    /// A stall past PACE_MAX_BACKLOG is dropped and counted.
    #[test]
    fn pacer_counts_the_stall_it_skips() {
        let mut p = Pacer::new(11025, &crate::clock::Clock::stepped());
        p.due_at(Duration::from_secs(5));
        assert_eq!(p.take_skipped(), 11025 * 5 - 11025 * PACE_MAX_BACKLOG.as_millis() as u64 / 1000);
    }
}

/// The host end of codec A, as the Indy runs it.
#[cfg(test)]
mod host_tests {
    use super::*;
    use crate::host_audio::test_signal::*;
    use crate::traits::{DmaClient, DmaStatus};

    /// An HPC3 channel whose descriptor chain loops one buffer of 16-bit
    /// samples, each in the low half of its word, as the guest leaves it.
    /// While `late` is set, the guest has fallen behind: from the next
    /// whole frame on, the channel has nothing to give.
    struct Looping {
        words: Vec<u32>,
        at: std::sync::atomic::AtomicUsize,
        /// Every read, whether it gave a word or not.
        polled: AtomicU64,
        late: AtomicBool,
    }

    impl DmaClient for Looping {
        fn read(&self) -> Option<(u32, DmaStatus)> {
            self.polled.fetch_add(1, Ordering::Relaxed);
            if self.late.load(Ordering::Relaxed) && self.at.load(Ordering::Relaxed) % 2 == 0 {
                return None;
            }
            let i = self.at.fetch_add(1, Ordering::Relaxed);
            Some((self.words[i % self.words.len()], DmaStatus::ok()))
        }
        fn write(&self, _val: u32, _eop: bool) -> DmaStatus {
            DmaStatus::ok()
        }
    }

    /// A channel the guest arms and stops by hand, telling its listener as HPC3 does.
    #[derive(Default)]
    struct Switch {
        active: AtomicBool,
        listener: Mutex<Option<Box<dyn Fn(bool) + Send + Sync>>>,
    }

    impl Switch {
        fn set(&self, on: bool) {
            let l = self.listener.lock();
            self.active.store(on, Ordering::Relaxed);
            if let Some(f) = l.as_ref() { f(on); }
        }
    }

    impl DmaClient for Switch {
        fn read(&self) -> Option<(u32, DmaStatus)> { None }
        fn write(&self, _val: u32, _eop: bool) -> DmaStatus { DmaStatus::ok() }
        fn is_active(&self) -> bool { self.active.load(Ordering::Relaxed) }
        fn on_active_change(&self, f: Box<dyn Fn(bool) + Send + Sync>) { *self.listener.lock() = Some(f); }
    }

    /// An engine paces only while it is enabled and its channel is active, as on
    /// an idle Indy where IRIX leaves the engines on over stopped channels.
    #[test]
    fn an_engine_paces_only_while_enabled_and_its_channel_is_active() {
        let chans: Vec<Arc<Switch>> = (0..3).map(|_| Arc::default()).collect();
        let h = Arc::new(Hal2::new(&Arc::new(TimerManager::new()), chans.iter().map(|c| c.clone() as Arc<dyn DmaClient>).collect()));
        h.watch_dma();
        {
            let mut s = h.state.lock();
            s.bres_clock_rate[0] = 48000;
            let ctrl = |ch: u16| ch | 1 << CTRL1_CLOCK_SHIFT | (MODE_STEREO as u16) << CTRL1_MODE_SHIFT;
            (s.codeca_ctrl[0], s.codecb_ctrl[0], s.aestx_ctrl[0]) = (ctrl(0), ctrl(1), ctrl(2));
            s.dma_enable = DMA_EN_CODECA | DMA_EN_CODECB | DMA_EN_AES_TX;
        }
        let timers = || h.timers.lock().map(|t| t.is_some());
        h.apply_dma_enable(0, DMA_EN_CODECA | DMA_EN_CODECB | DMA_EN_AES_TX);
        h.reclock_active(1);
        assert_eq!(timers()[..3], [false; 3], "an engine paces over a stopped channel");

        h.state.lock().dma_enable &= !DMA_EN_AES_TX;
        h.apply_dma_enable(DMA_EN_AES_TX, 0);
        chans.iter().for_each(|c| c.set(true));
        assert_eq!(timers()[..3], [true, true, false], "arming a channel starts only its enabled engine");

        chans[0].set(false);
        assert_eq!(timers()[..3], [false, true, false], "stopping a channel stops its engine");
        Device::stop(&*h);
    }

    /// The guest does not program the chip again after a restore.
    #[test]
    fn a_restored_chip_plays_on() {
        let chip = || {
            let playing: Arc<Switch> = Arc::default();
            playing.set(true);
            Hal2::with_audio(&Arc::new(TimerManager::new()), vec![playing], AudioConfig { host: AudioHost::Null, ..Default::default() })
        };
        let saved = {
            let h = chip();
            let mut s = h.state.lock();
            (s.bres_clock_sel[0], s.bres_clock_inc[0], s.bres_clock_modctrl[0]) = (0, 1, 0xFFFF);
            s.codeca_ctrl[0] = 1 << CTRL1_CLOCK_SHIFT | (MODE_STEREO as u16) << CTRL1_MODE_SHIFT;
            s.dma_enable = DMA_EN_CODECA;
            drop(s);
            h.save_state()
        };
        let restored = chip();
        restored.load_state(&saved).unwrap();
        restored.start();
        assert!(restored.timers.lock()[CODEC_A].is_some());
        assert_eq!(restored.state.lock().bres_rate(1), 48000);
        restored.stop();
    }

    /// Codec A's timer hands the recorder the frames it read, as read, at
    /// the codec's rate. The wake is the host's, so the test waits for frames.
    #[test]
    fn codec_a_records_what_it_reads_at_its_rate() {
        let words: Vec<u32> = (1..=8).collect();
        let dma = Arc::new(Looping { words: words.clone(), at: Default::default(), polled: Default::default(), late: AtomicBool::new(false) });
        let (dump, bytes) = crate::dev::audio_dump::tests::dump();
        let mut h = Hal2::new(&Arc::new(TimerManager::new()), vec![dma]);
        h.dump = Some(dump);
        {
            let mut s = h.state.lock();
            s.bres_clock_rate[0] = 48000;
            s.codeca_ctrl[0] = (1 << CTRL1_CLOCK_SHIFT | (MODE_STEREO as u16) << CTRL1_MODE_SHIFT) as u16;
            s.dma_enable = DMA_EN_CODECA;
        }
        h.apply_dma_enable(0, DMA_EN_CODECA);
        let deadline = Instant::now() + Duration::from_secs(60);
        while bytes.records().iter().map(|(_, f)| f.len()).sum::<usize>() < 64 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(1));
        }
        Device::stop(&h);
        let recs = bytes.records();
        assert!(recs.iter().all(|(rate, _)| *rate == 48000));
        let played: Vec<i16> = recs.iter().flat_map(|(_, f)| f.iter().flat_map(|&(l, r)| [l, r])).collect();
        let want: Vec<i16> = words.iter().map(|&w| w as i16).cycle().take(played.len()).collect();
        assert!(played.len() >= 128 && played == want, "{} samples", played.len());
    }

    /// Codec A at 48 kHz stereo on a stepped machine clock, into a detached
    /// host stream. The pace timer still wakes on the timer thread, so `run`
    /// steps the clock and waits for the frames that step made due to land.
    struct Played {
        h: Hal2,
        dma: Arc<Looping>,
        host: TestHost,
        clock: crate::clock::Clock,
        _tm: Arc<TimerManager>,
        pcm: Vec<i16>,
        polls: u64,
        written: u64,
    }

    impl Played {
        fn new(tone: &[i16]) -> Self {
            let clock = crate::clock::Clock::stepped();
            let tm = Arc::new(TimerManager::with_clock(clock.clone()));
            let dma = Arc::new(Looping { words: tone.iter().map(|&v| u32::from(v as u16)).collect(), at: Default::default(), polled: Default::default(), late: AtomicBool::new(false) });
            let h = Hal2::new(&tm, vec![dma.clone()]);
            let (out, host) = detached(48000, 2);
            h.ca_state.lock().out = Some(out);
            {
                let mut s = h.state.lock();
                s.bres_clock_rate[0] = 48000;
                // DMA channel 0, CLKID 1, stereo.
                s.codeca_ctrl[0] = (1 << CTRL1_CLOCK_SHIFT | (MODE_STEREO as u16) << CTRL1_MODE_SHIFT) as u16;
                s.dma_enable = DMA_EN_CODECA;
            }
            h.apply_dma_enable(0, DMA_EN_CODECA);
            Self { h, dma, host, clock, _tm: tm, pcm: Vec::new(), polls: 0, written: 0 }
        }

        /// 2 ms of machine time at a time, 96 frames each, which the host takes as it is due.
        fn run(&mut self, ms: u64) {
            for _ in 0..ms / 2 {
                self.clock.step(2_000_000);
                // A late channel reads once a frame and gets nothing; otherwise two words.
                let late = self.dma.late.load(Ordering::Relaxed);
                self.polls += if late { 96 } else { 192 };
                self.written += if late { 0 } else { 96 };
                let caught_up = || self.dma.polled.load(Ordering::Relaxed) >= self.polls
                    && self.h.ca_state.lock().out.as_ref().is_some_and(|o| o.stats().written >= self.written);
                assert!(crate::test_board::until(caught_up), "the pace timer never made the frames due");
                self.pcm.extend(self.host.render(96));
            }
        }

        fn frames(&self) -> f64 {
            self.dma.at.load(Ordering::Relaxed) as f64 / 2.0
        }
    }

    /// The whole way from the DMA channel to the host: codec A on BRES1 at
    /// 48 kHz, its recurring timer pacing the channel by the machine clock.
    /// The host hears the buffer's two tones, each on its own side at full
    /// level, for as long as the channel moved.
    #[test]
    fn a_tone_in_guest_memory_reaches_the_host_on_a_stepped_clock() {
        // Five and ten cycles fill the 512-frame buffer exactly.
        let (left, right) = (5.0 * 48000.0 / 512.0, 10.0 * 48000.0 / 512.0);
        let mut p = Played::new(&tones(512, 48000, left, right, 16000.0));
        p.run(800);
        let moved = p.frames() as u64;
        assert_eq!(moved, 48000 * 800 / 1000, "the clock ran");
        let heard = sounding(&p.pcm, 2);
        // The tone's silent frames, two a lap, are not sounding.
        let n = (heard.len() / 2) as u64;
        assert!(n <= moved && n + 400 >= moved, "{n} of {moved} frames heard");
        assert_tones(&heard, 2, 48000, left, right, 15000);
    }

    /// Codec A playing a 440 Hz tone on the left and 880 Hz on the right,
    /// the guest falling behind for 0.3 s so the host stream runs dry, then
    /// catching up. Both sides of the gap must be the tone with each
    /// channel on its own side, as long as the channel moved, and the gap
    /// must count as an underrun. The stream's own underrun handling is tested in `host_audio`.
    #[test]
    fn a_tone_survives_an_underrun_on_a_stepped_clock() {
        // 11 and 22 cycles fill the 1200-frame buffer exactly.
        let mut p = Played::new(&tones(1200, 48000, 440.0, 880.0, 16000.0));
        p.run(600);
        p.dma.late.store(true, Ordering::Relaxed);
        let (first, before) = (p.frames(), p.h.underrun_count());
        p.run(300);
        let (paused, underran) = (p.frames(), p.h.underrun_count() - before);
        p.dma.late.store(false, Ordering::Relaxed);
        p.run(600);
        p.dma.late.store(true, Ordering::Relaxed);
        let second = p.frames() - paused;
        // What the host still holds plays out.
        p.run(300);
        let heard = Heard { rate: 48000, channels: 2, pcm: std::mem::take(&mut p.pcm) };
        assert_a_tone_either_side_of_a_pause(&heard, 440.0, 880.0, 8000, [first / 48000.0, second / 48000.0]);
        assert!(underran > 0, "the host stream ran dry while the guest was late");
    }
}

#[cfg(test)]
mod clkid_tests {
    use super::*;

    /// Three generators at distinguishable rates, so an off-by-one shows up as
    /// a wrong number rather than a coincidence.
    fn state_with_rates() -> Hal2State {
        let mut s = Hal2State::default();
        s.bres_clock_rate = [48000, 44100, 32000];
        s
    }

    #[test]
    fn clkid_is_a_generator_number_not_an_index() {
        let s = state_with_rates();
        // CLKID n selects BRESn, so it indexes the array at n-1.
        assert_eq!(s.bres_rate(1), 48000, "CLKID 1 is BRES1");
        assert_eq!(s.bres_rate(2), 44100, "CLKID 2 is BRES2");
        assert_eq!(s.bres_rate(3), 32000, "CLKID 3 is BRES3");
        // 0 selects no generator — reporting a rate here is inventing one.
        assert_eq!(s.bres_rate(0), 0, "CLKID 0 selects nothing");
    }

    #[test]
    fn a_codec_reads_the_generator_its_driver_programmed() {
        // What NetBSD's haltwo and Linux's hal2 both do for playback: program
        // BRES1 to the wanted rate, then point the DAC at it with CLKID 1.
        // ctrl1 = 0x0208 is what NetBSD 10.2 and 11.0 actually write.
        let mut s = state_with_rates();
        s.codeca_ctrl[0] = 0x0208;
        let (_, clk, _) = s.codeca_cfg();
        assert_eq!(clk, 1, "ctrl1 0x0208 carries CLKID 1");
        assert_eq!(
            s.bres_rate(clk),
            48000,
            "codec A must read BRES1, the generator the driver configured"
        );
    }

    #[test]
    fn the_adc_reads_its_own_generator_too() {
        // Linux records on BRES2 with CLKID 2 ("2nd Bresenham clock generator
        // for record"), which must not resolve to BRES3.
        let mut s = state_with_rates();
        s.codecb_ctrl[0] = (2 << CTRL1_CLOCK_SHIFT) as u16;
        let (_, clk, _) = s.codecb_cfg();
        assert_eq!(clk, 2);
        assert_eq!(s.bres_rate(clk), 44100, "CLKID 2 is BRES2, not BRES3");
    }

    #[test]
    fn ctrl2_r0_and_r1_read_back_both_words_via_idr0() {
        let hal2 = Hal2::new(&Arc::new(TimerManager::new()), Vec::new());
        // Write Codec A CTRL2 (0x1408): IDR0 = 0x03ab, IDR1 = 0x05cd
        hal2.write(HAL2_IDR0, 0x03ab);
        hal2.write(HAL2_IDR1, 0x05cd);
        hal2.write(HAL2_IAR, 0x1408);

        // Clear IDRs, then read R0 (0x1488) and R1 (0x1489) via IDR0
        hal2.write(HAL2_IDR0, 0);
        hal2.write(HAL2_IDR1, 0);
        hal2.write(HAL2_IAR, 0x1488);
        assert_eq!(hal2.read(HAL2_IDR0).data, 0x03ab);

        hal2.write(HAL2_IDR0, 0);
        hal2.write(HAL2_IAR, 0x1489);
        assert_eq!(hal2.read(HAL2_IDR0).data, 0x05cd);

        // Same for BRES1 CTRL2 (0x2108 -> 0x2188 / 0x2189): 32 kHz (inc=2, denom=3, modctrl=0xfffe)
        hal2.write(HAL2_IDR0, 0);
        hal2.write(HAL2_IAR, 0x2104); // 48 kHz master
        hal2.write(HAL2_IDR0, 2);
        hal2.write(HAL2_IDR1, 0xfffe);
        hal2.write(HAL2_IAR, 0x2108);
        assert_eq!(hal2.state.lock().bres_rate(1), 32000);

        hal2.write(HAL2_IDR0, 0);
        hal2.write(HAL2_IAR, 0x2188);
        assert_eq!(hal2.read(HAL2_IDR0).data, 2);
        hal2.write(HAL2_IAR, 0x2189);
        assert_eq!(hal2.read(HAL2_IDR0).data, 0xfffe);
    }

    #[test]
    fn mdac_volume_and_cs4216_dac_attenuation_scale_samples() {
        let hal2 = Hal2::new(&Arc::new(TimerManager::new()), Vec::new());
        // Default: unmuted, 0 dB attenuation, MDAC = 0xFF -> exact passthrough
        let (gl, gr) = hal2.state.lock().output_gains();
        assert_eq!(scale_sample(16000, gl), 16000);
        assert_eq!(scale_sample(-16000, gr), -16000);

        // MDAC volume scaling (IRIX a2_dd.o / PROM / NetBSD haltwo)
        hal2.set_volume_left(0);
        hal2.set_volume_right(64);
        let (gl, gr) = hal2.state.lock().output_gains();
        assert_eq!(scale_sample(16000, gl), 0);
        assert_eq!(scale_sample(25500, gr), 6400);

        // Restore MDAC to 255 and test CS4216 5-bit DAC attenuator (4 steps = -6.0 dB, ~0.501x)
        hal2.set_volume_left(255);
        hal2.set_volume_right(255);
        hal2.write(HAL2_IDR0, 0);
        hal2.write(HAL2_IDR1, (4 << CODECA_CTRL2_LA_SHIFT) | (15 << CODECA_CTRL2_RA_SHIFT));
        hal2.write(HAL2_IAR, 0x1408);
        let (gl, gr) = hal2.state.lock().output_gains();
        assert_eq!(scale_sample(32767, gl), 16422);
        assert_eq!(scale_sample(32767, gr), 2456);

        // CS4216 MUTE bit (IDR0 bit 10 = 0x0400) silences both channels
        hal2.write(HAL2_IDR0, CODECA_CTRL2_MUTE);
        hal2.write(HAL2_IDR1, 0);
        hal2.write(HAL2_IAR, 0x1408);
        let (gl, gr) = hal2.state.lock().output_gains();
        assert_eq!((gl, gr), (0, 0));
        assert_eq!(scale_sample(32767, gl), 0);
    }
}

#[cfg(test)]
mod loopback_tests {
    use super::*;

    #[test]
    fn idle_receiver_drops_oldest_samples_instead_of_growing_forever() {
        let mut state = AesRxState { loopback: std::collections::VecDeque::new() };
        for sample in 0..AES_LOOPBACK_WORDS + 10 {
            state.push_loopback(sample as u32);
        }
        assert_eq!(state.loopback.len(), AES_LOOPBACK_WORDS);
        assert_eq!(state.loopback.pop_front(), Some(10));
        assert_eq!(state.loopback.back().copied(), Some((AES_LOOPBACK_WORDS + 9) as u32));
    }
}
