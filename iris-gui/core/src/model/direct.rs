//! Drawing the guest's screen straight into a window of the shell's.
//!
//! The capture renderer (`framebuffer`) hands every frame to the shell, which
//! uploads it to a texture of its own: with a board that draws or composes on
//! the GPU, the frame leaves the GPU and goes back. A shell with a native
//! window to give ([`FrameSink::present_directly`]) has the frames drawn into
//! it by wgpu here, on the board's own device, and never sees a pixel.
//!
//! The window belongs to the shell and may go away at any time (Android takes
//! it whenever the app leaves the screen, and gives another), so it lives in
//! a [`DirectHead`] that outlasts machines, and the machine's renderer draws
//! into whichever window is there. Everything goes through the head's lock:
//! once [`DirectHead::set_window`] returns, nothing draws into the old window.

use std::sync::Arc;

use iris::dev::ng1::rex3::Renderer;
use iris::disp::{Screen, FB_MAX_H, FB_STRIDE};
use iris::wgpu::{Frame, Gpu, GpuOptions, Placer, Presenter, Window};
use parking_lot::Mutex;

use crate::model::framebuffer::FrameSink;

/// One head's window and what draws into it.
#[derive(Default)]
pub struct DirectHead {
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    window: Option<(Window, u32, u32)>,
    placer: Option<Placer>,
    /// While a machine runs.
    presenter: Option<Presenter>,
    /// The last error, logged once.
    error: Option<String>,
}

impl State {
    fn check(&mut self, r: Result<(), String>) {
        if let Err(e) = r {
            if self.error.as_ref() != Some(&e) {
                log::error!("drawing the display: {e}");
                self.error = Some(e);
            }
        }
    }
}

impl DirectHead {
    /// Draw into `window`, its size in pixels, or into none. The last frame
    /// is shown at once, so a paused guest's screen comes back too.
    pub fn set_window(&self, window: Option<(Window, u32, u32)>) {
        let mut s = self.state.lock();
        s.window = window.clone();
        if let Some(p) = &mut s.presenter {
            let r = p.set_window(window);
            s.check(r);
        }
    }

    /// The window has a new size.
    pub fn resize(&self, width: u32, height: u32) {
        let mut s = self.state.lock();
        if let Some(w) = &mut s.window {
            (w.1, w.2) = (width, height);
        }
        if let Some(p) = &mut s.presenter {
            p.resize(width, height);
            let r = p.redraw();
            s.check(r);
        }
    }

    /// Where the picture goes in the window, from now on.
    pub fn set_placer(&self, placer: Placer) {
        let mut s = self.state.lock();
        s.placer = Some(placer.clone());
        if let Some(p) = &mut s.presenter {
            p.set_placer(Some(placer));
            let r = p.redraw();
            s.check(r);
        }
    }

    /// The guest screen's size, once it has shown a frame.
    pub fn size(&self) -> Option<(u32, u32)> {
        self.state.lock().presenter.as_ref()?.frame_size()
    }

    /// The device drawing and the frames drawn, for a log or a report.
    pub fn describe(&self) -> Option<String> {
        let s = self.state.lock();
        let p = s.presenter.as_ref()?;
        Some(format!("{}, {} frames", p.gpu().caps, p.frames))
    }

    /// The guest's screen as it is, read back from the GPU.
    pub(crate) fn picture(&self) -> Option<(usize, usize, Vec<u8>)> {
        let mut s = self.state.lock();
        match s.presenter.as_ref()?.picture() {
            Ok(p) => p.map(|(w, h, rgba)| (w as usize, h as usize, rgba)),
            Err(e) => {
                s.check(Err(e));
                None
            }
        }
    }

    /// The machine is gone, and with it the device it drew on.
    pub(crate) fn close(&self) {
        let mut s = self.state.lock();
        s.presenter = None;
        s.error = None;
    }
}

/// A machine's renderer for a [`DirectHead`].
pub(crate) struct DirectRenderer {
    head: Arc<DirectHead>,
    sink: FrameSink,
    gpu: Arc<Gpu>,
    size: (u32, u32),
}

impl DirectRenderer {
    /// Draw on `gpu`, the board's device, or on one opened on `backend` when
    /// the board has none.
    pub fn new(sink: &FrameSink, gpu: Option<Arc<Gpu>>, backend: &str) -> Result<Self, String> {
        let gpu = match gpu {
            Some(g) => g,
            None => Gpu::new(&GpuOptions { backend: backend.into(), ..Default::default() })?,
        };
        let head = sink.present_directly();
        {
            let mut s = head.state.lock();
            // No status bar: a shell shows its own.
            let mut p = Presenter::windowless(&gpu, (FB_STRIDE as u32, FB_MAX_H as u32), (1, 0))?;
            p.set_placer(s.placer.clone());
            p.set_window(s.window.clone())?;
            log::info!("drawing the display on {}", gpu.caps);
            s.presenter = Some(p);
        }
        Ok(Self { head, sink: sink.clone(), gpu, size: (0, 0) })
    }

    pub fn device(&self) -> Arc<Gpu> {
        self.gpu.clone()
    }

    fn show(&mut self, frame: Frame<'_>, overlay: Option<&[u32]>, size: (u32, u32)) {
        {
            let mut s = self.head.state.lock();
            let Some(p) = &mut s.presenter else { return };
            let r = p.present(frame, overlay, &[], FB_STRIDE);
            s.check(r);
        }
        let news = std::mem::replace(&mut self.size, size) != size;
        self.sink.drawn(news);
    }
}

impl Drop for DirectRenderer {
    fn drop(&mut self) {
        self.head.close();
    }
}

impl Renderer for DirectRenderer {
    fn present(&mut self, screen: &Screen, _bar: &[u32]) {
        let (width, height) = (screen.width as u32, screen.height as u32);
        if width == 0 || height == 0 {
            return;
        }
        let overlay = screen.overlay();
        // Only the emulator's own status bar would change, and there is none.
        if screen.status_bar_only && overlay.is_none() && self.size == (width, height) {
            return;
        }
        self.show(Frame::Cpu { rgba: &screen.fb_rgb, stride: FB_STRIDE, width, height }, overlay, (width, height));
    }

    fn status(&self) -> String {
        format!("renderer=wgpu adapter={}", self.gpu.caps.adapter)
    }

    fn gpu(&self) -> Option<Arc<Gpu>> {
        Some(self.gpu.clone())
    }

    fn present_gpu_frame(&mut self, frame: &wgpu::Buffer, width: u32, height: u32, overlay: Option<&[u32]>, _bar: &[u32]) {
        if width > 0 && height > 0 {
            self.show(Frame::Gpu { buffer: frame, width, height }, overlay, (width, height));
        }
    }
}
