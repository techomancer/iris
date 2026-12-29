//! The host-camera test: opens the camera the VINO / IndyCam emulation would
//! use and shows its picture, so the camera (and its permission prompt) can be
//! checked without booting IRIX.

use std::thread::JoinHandle;

use iris::config::{MachineConfig, VinoSource, VinoStandard};
use iris::video_source::VideoStandard;

/// What an Android shell reports to the camera and is asked by it: the
/// permission, whether the app is on screen, and how the device is held.
pub use iris::dev::camera::handheld as host;

use crate::model::camera_test::CameraTest;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CameraAction {
    /// Open the camera the selected machine is set to use.
    Open,
    /// Look through the other camera, 0 or 1 (a phone's front and back). For
    /// this preview only: the machine keeps its setting.
    Flip,
    /// Close the preview and release the camera.
    Close,
}

#[derive(Default)]
pub struct CameraTestController {
    test: Option<CameraTest>,
    /// The camera the preview shows.
    index: u32,
    /// Opened while a machine ran: the app closes it with the machine.
    pub(crate) beside_machine: bool,
    /// The last preview letting go of its camera.
    closing: Option<JoinHandle<()>>,
}

impl CameraTestController {
    pub fn is_open(&self) -> bool {
        self.test.is_some()
    }

    /// The camera shown: the index a machine's camera setting takes.
    pub fn index(&self) -> u32 {
        self.index
    }

    /// The status line under the preview, and whether it is an error.
    pub fn status(&self) -> Option<(String, bool)> {
        let t = self.test.as_ref()?;
        Some(match t.error() {
            Some(e) => (e, true),
            None => (t.status(), false),
        })
    }

    /// A frame newer than `last_seq`: width, height and RGBA bytes.
    pub fn take_new_frame(&self, last_seq: &mut u64) -> Option<(u32, u32, Vec<u8>)> {
        self.test.as_ref()?.take_new_frame(last_seq)
    }

    /// A preview of no camera, for a test.
    #[cfg(test)]
    pub(crate) fn open_nothing(&mut self) {
        self.test = Some(CameraTest::nothing());
    }

    pub(crate) fn apply(&mut self, action: CameraAction, cfg: &MachineConfig) {
        let vino = cfg.vino();
        let previous = self.test.take();
        self.index = match action {
            CameraAction::Open => match &vino.source {
                VinoSource::NamedCamera(name) => iris::dev::camera::camera_number(name).unwrap_or(0),
                _ => vino.camera_index,
            },
            CameraAction::Flip if previous.is_some() => u32::from(self.index == 0),
            _ => {
                if let Some(t) = previous {
                    self.closing = t.close();
                }
                return;
            }
        };
        let standard = match vino.standard {
            VinoStandard::Ntsc => VideoStandard::Ntsc,
            VinoStandard::Pal => VideoStandard::Pal,
        };
        let closing = self.closing.take();
        self.test = Some(CameraTest::start(standard, self.index, move || {
            drop(previous);
            if let Some(c) = closing {
                let _ = c.join();
            }
        }));
    }
}
