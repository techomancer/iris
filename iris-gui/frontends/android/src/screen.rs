//! The guest's screens in Android's surfaces.
//!
//! Each head has a `SurfaceView`, whose surface wgpu draws into on the
//! board's own device (`DirectHead`): no pixel goes through Kotlin. Android
//! takes a surface back whenever the app leaves the screen and gives another
//! later; [`Screens::set_surface`] returns only when nothing draws into the
//! old one any more, as `surfaceDestroyed` must.
//!
//! Touches come as view pixels and are turned into guest pixels here, where
//! the same [`Layout`] says where the picture is drawn.

use std::sync::Arc;

use iris_gui_core::controller::app::AppController;
use iris_gui_core::controller::display::{sizing_in, DirectHead, DisplayAction, Layout};
use iris_gui_core::controller::Notify;
use ndk::native_window::NativeWindow;
use raw_window_handle as rwh;

/// How far a pinch enlarges the picture.
const MAX_ZOOM: f32 = 8.0;

/// A surface's native window, held (Android counts references) until wgpu
/// has let go of it.
struct Surface(NativeWindow);

impl rwh::HasWindowHandle for Surface {
    fn window_handle(&self) -> Result<rwh::WindowHandle<'_>, rwh::HandleError> {
        self.0.window_handle()
    }
}

impl rwh::HasDisplayHandle for Surface {
    fn display_handle(&self) -> Result<rwh::DisplayHandle<'_>, rwh::HandleError> {
        Ok(rwh::DisplayHandle::android())
    }
}

struct Head {
    direct: Arc<DirectHead>,
    layout: Layout,
    /// The surface's size in pixels, while there is one.
    size: Option<(u32, u32)>,
}

impl Head {
    fn window(&self) -> Option<(f32, f32)> {
        self.size.map(|(w, h)| (w as f32, h as f32))
    }

    fn picture(&self) -> Option<(f32, f32)> {
        self.direct.size().map(|(w, h)| (w as f32, h as f32))
    }
}

pub struct Screens {
    heads: [Head; 2],
    /// Device pixels per dp.
    density: f32,
    /// The guest pixel the pointer was last put on, for the wheel.
    at: (i32, i32),
}

impl Screens {
    /// Take both heads of `app`'s machines. Call before one starts.
    pub fn new(app: &AppController, wake: Arc<dyn Notify>, density: f32) -> Self {
        let (a, b) = app.session().frame_sinks();
        let heads = [a, b].map(|sink| {
            sink.set_wake(wake.clone());
            let layout = Layout::new(app.prefs(), density);
            let direct = sink.present_directly();
            direct.set_placer(layout.placer());
            Head { direct, layout, size: None }
        });
        Self { heads, density, at: (0, 0) }
    }

    pub fn set_surface(&mut self, head: usize, window: Option<NativeWindow>, size: (u32, u32)) {
        let Some(h) = self.heads.get_mut(head) else { return };
        h.size = window.is_some().then_some(size);
        h.direct.set_window(window.map(|w| (Arc::new(Surface(w)) as _, size.0, size.1)));
    }

    pub fn resize(&mut self, head: usize, size: (u32, u32)) {
        let Some(h) = self.heads.get_mut(head) else { return };
        if h.size.is_some_and(|s| s != size) {
            h.size = Some(size);
            h.direct.resize(size.0, size.1);
        }
    }

    /// Follow the display settings.
    pub fn refresh(&mut self, app: &AppController) {
        let mut want = Layout::new(app.prefs(), self.density);
        want.sizing = sizing_in(app.prefs(), app.display().fullscreen());
        for h in &mut self.heads {
            if (h.layout.sizing, h.layout.filter, h.layout.ppp) != (want.sizing, want.filter, want.ppp) {
                h.layout = want;
                h.direct.set_placer(h.layout.placer());
            }
        }
    }

    pub fn set_density(&mut self, density: f32) {
        self.density = density;
    }

    /// The pointer action for a touch or mouse at view pixel `at` of head 0,
    /// which takes the pointer.
    pub fn pointer(&mut self, at: (f32, f32), buttons: u8, wheel_lines: f32, wheel_points: f32) -> Option<DisplayAction> {
        let h = &self.heads[0];
        let (x, y) = h.layout.guest_at(h.picture()?, h.window()?, at)?;
        self.at = (x, y);
        Some(DisplayAction::PointerAt { x, y, buttons, wheel_lines, wheel_points })
    }

    /// A pinch about `focus`, with the fingers moved apart by `factor`.
    pub fn zoom(&mut self, head: usize, focus: (f32, f32), factor: f32) {
        let Some(h) = self.heads.get_mut(head) else { return };
        if let (Some(px), Some(win)) = (h.picture(), h.window()) {
            h.layout.zoom_at(px, win, focus, factor, MAX_ZOOM);
            h.direct.set_placer(h.layout.placer());
        }
    }

    /// Two fingers dragged by `by` pixels: they move an enlarged picture,
    /// and turn the guest's wheel over one that is all there.
    pub fn drag(&mut self, head: usize, by: (f32, f32)) -> Option<DisplayAction> {
        let h = self.heads.get_mut(head)?;
        if h.layout.pan(h.picture()?, h.window()?, by) {
            h.direct.set_placer(h.layout.placer());
            return None;
        }
        let (x, y) = self.at;
        Some(DisplayAction::PointerAt { x, y, buttons: 0, wheel_lines: 0.0, wheel_points: -by.1 / self.density })
    }

    /// The whole picture again.
    pub fn reset_zoom(&mut self) {
        for h in &mut self.heads {
            (h.layout.zoom, h.layout.centre) = (1.0, (0.5, 0.5));
            h.direct.set_placer(h.layout.placer());
        }
    }

    pub fn zoomed(&self) -> bool {
        self.heads.iter().any(|h| h.layout.zoom > 1.0)
    }

    /// What draws and how much, for the log.
    pub fn describe(&self) -> String {
        self.heads.iter().filter_map(|h| h.direct.describe()).collect::<Vec<_>>().join("; ")
    }
}
