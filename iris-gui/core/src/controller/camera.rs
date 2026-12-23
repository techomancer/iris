//! The host-camera test: opens the camera the VINO / IndyCam emulation would
//! use and shows its picture, so the camera (and its permission prompt) can be
//! checked without booting IRIX.

use iris::config::{MachineConfig, VinoStandard};
use iris::video_source::VideoStandard;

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

    pub(crate) fn apply(&mut self, action: CameraAction, cfg: &MachineConfig) {
        let vino = cfg.vino();
        let previous = self.test.take();
        self.index = match action {
            CameraAction::Open => vino.camera_index,
            CameraAction::Flip if previous.is_some() => u32::from(self.index == 0),
            // Letting a camera go joins its capture thread, which can take a
            // second: not on the shell's thread.
            _ => {
                if let Some(t) = previous {
                    let _ = std::thread::Builder::new().name("iris-gui-camclose".into()).spawn(move || drop(t));
                }
                return;
            }
        };
        {
            let standard = match vino.standard {
                VinoStandard::Ntsc => VideoStandard::Ntsc,
                VinoStandard::Pal => VideoStandard::Pal,
            };
            self.test = Some(CameraTest::start(standard, self.index, previous));
        }
    }
}
