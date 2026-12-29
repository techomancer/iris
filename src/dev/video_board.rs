//! What SGI's analog video boards have in common: the Philips decoder and
//! encoder on an I2C bus, and the picture at the board's inputs. The Octane's
//! Personal Video (`evo`) and the O2's Analog A/V (`mace_video`) use it.

use std::sync::Arc;
use std::time::Duration;

use parking_lot::Mutex;

use crate::config::{CameraDevice, VinoSource, VinoStandard};
use crate::dev::camera::{camera_number, CameraSource};
use crate::dev::i2c::I2cTarget;
use crate::devlog::LogModule;
use crate::dlog;
use crate::snapshot::{field_bytes, field_u8, StateTable};
use crate::traits::Saveable;
use crate::video_source::{BlackSource, TestPatternSource, VideoSource, VideoStandard};

/// How long the source stays open after the last channel is done with it, so
/// a camera is on only while something captures.
pub const SOURCE_LINGER: Duration = Duration::from_secs(5);
/// How long the first field waits for a source to have a picture: long enough
/// for a camera to start, so that a capture of one frame is not a black one.
pub const SOURCE_START: Duration = Duration::from_secs(5);

/// The SAA7111 video decoder and its status register: bit 6 set is no
/// horizontal lock, bit 5 a 60 Hz field rate.
pub const SAA7111: u8 = 0x24;
pub const SAA7111_STATUS: u8 = 0x1f;
pub const SAA7111_UNLOCKED: u8 = 1 << 6;
pub const SAA7111_60HZ: u8 = 1 << 5;
/// The SAA7185 video encoder.
pub const SAA7185: u8 = 0x44;
/// All a read of it gives: a status byte, with its version in bits 7:5. This
/// one makes IRIX call the O2's board version 1, as `hinv` on a real one does.
pub const SAA7185_STATUS: u8 = 4 << 5;

/// An I2C chip that is a file of byte registers: a write's first byte is the
/// register, and it moves on with each byte after.
pub struct RegisterChip {
    addr7: u8,
    log: LogModule,
    /// What every read gives, of a chip whose registers cannot be read.
    status: Option<u8>,
    st: Mutex<ChipState>,
}

struct ChipState {
    regs: [u8; 256],
    at: u8,
    /// The next byte written is the register number.
    selecting: bool,
}

impl RegisterChip {
    /// `log` is the module its register writes are traced under.
    pub fn new(addr7: u8, log: LogModule) -> Arc<Self> {
        Arc::new(Self { addr7, log, status: None, st: Mutex::new(ChipState { regs: [0; 256], at: 0, selecting: false }) })
    }

    /// A chip that gives `status` when read, whatever the register.
    pub fn write_only(addr7: u8, log: LogModule, status: u8) -> Arc<Self> {
        Arc::new(Self { status: Some(status), ..Arc::into_inner(Self::new(addr7, log)).expect("just made") })
    }

    pub fn set(&self, reg: u8, val: u8) {
        self.st.lock().regs[reg as usize] = val;
    }

    #[cfg(test)]
    pub fn get(&self, reg: u8) -> u8 {
        self.st.lock().regs[reg as usize]
    }

    pub fn reset(&self) {
        *self.st.lock() = ChipState { regs: [0; 256], at: 0, selecting: false };
    }
}

impl I2cTarget for RegisterChip {
    fn claims(&self, addr7: u8) -> bool {
        addr7 == self.addr7
    }

    fn answers_general_call(&self) -> bool {
        false
    }

    fn start(&self, _addr7: u8, recv: bool) -> bool {
        self.st.lock().selecting = !recv;
        true
    }

    fn send(&self, byte: u8) -> bool {
        let mut st = self.st.lock();
        if std::mem::take(&mut st.selecting) {
            st.at = byte;
        } else {
            let at = st.at;
            dlog!(self.log, "i2c {:#x} register {at:#x} = {byte:#x}", self.addr7);
            st.regs[at as usize] = byte;
            st.at = at.wrapping_add(1);
        }
        true
    }

    fn recv(&self) -> u8 {
        if let Some(status) = self.status {
            return status;
        }
        let mut st = self.st.lock();
        let at = st.at;
        st.at = at.wrapping_add(1);
        st.regs[at as usize]
    }
}

impl Saveable for RegisterChip {
    fn save_state(&self) -> toml::Value {
        let st = self.st.lock();
        StateTable::new().u8s("regs", &st.regs).u8("at", st.at).u8("selecting", st.selecting as u8).build()
    }

    fn load_state(&self, v: &toml::Value) -> Result<(), String> {
        let regs = field_bytes(v, "regs")?.try_into().map_err(|_| "regs: not 256 registers".to_string())?;
        *self.st.lock() = ChipState { regs, at: field_u8(v, "at")?, selecting: field_u8(v, "selecting")? != 0 };
        Ok(())
    }
}

/// The picture at a board's video inputs.
pub struct Input {
    camera: CameraDevice,
    pub standard: VideoStandard,
}

impl Input {
    pub fn new(camera: CameraDevice) -> Self {
        let standard = match camera.standard {
            VinoStandard::Ntsc => VideoStandard::Ntsc,
            VinoStandard::Pal => VideoStandard::Pal,
        };
        Self { camera, standard }
    }

    /// A field as the decoder samples it, at 13.5 MHz.
    pub fn field_size(standard: VideoStandard) -> (u32, u32) {
        (720, standard.field_size().1)
    }

    /// The picture; `board` names the board in a message about a camera that will not open.
    pub fn open(&self, board: &str) -> Box<dyn VideoSource> {
        let size = Self::field_size(self.standard);
        let (source, index) = self.camera.end().expect("the config was checked");
        match source {
            VinoSource::Camera => match CameraSource::with_field_size(self.standard, index, size, self.camera.fit) {
                Ok(c) => return Box::new(c),
                Err(e) => eprintln!("{board}: camera {index} unavailable ({e}); the picture stays black"),
            },
            VinoSource::NamedCamera(name) => {
                match camera_number(&name).and_then(|n| CameraSource::with_field_size(self.standard, n, size, self.camera.fit)) {
                    Ok(c) => return Box::new(c),
                    Err(e) => eprintln!("{board}: {e}; the picture stays black"),
                }
            }
            VinoSource::Syphon(name) => match CameraSource::syphon(self.standard, &name, size, self.camera.fit) {
                Ok(c) => return Box::new(c),
                Err(e) => eprintln!("{board}: Syphon server {name}: {e}; the picture stays black"),
            },
            VinoSource::TestPattern => return Box::new(TestPatternSource::with_field_size(self.standard, size)),
            VinoSource::Black | VinoSource::Off => {}
        }
        black(self.standard)
    }

    /// What the SAA7111's status register says of this input, or of none.
    pub fn decoder_status(input: Option<&Self>) -> u8 {
        match input {
            None => SAA7111_UNLOCKED,
            Some(Input { standard: VideoStandard::Ntsc, .. }) => SAA7111_60HZ,
            Some(Input { standard: VideoStandard::Pal, .. }) => 0,
        }
    }
}

/// Black fields as the decoder samples them.
pub fn black(standard: VideoStandard) -> Box<dyn VideoSource> {
    Box::new(BlackSource::with_field_size(standard, Input::field_size(standard)))
}
