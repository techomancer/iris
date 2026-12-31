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
//!
//! On Apple systems a surface can only be made on the main thread (wgpu
//! reads the view's layer), and a machine starts on its own. So there the
//! renderer leaves a window it finds alone, and the shell calls
//! [`DirectHead::attach`] from its main thread once the machine runs.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use iris::dev::ng1::rex3::Renderer;
use iris::disp::{Screen, FB_MAX_H, FB_STRIDE};
use iris::wgpu::{Frame, Gpu, GpuOptions, Placer, Presenter, Window};
use parking_lot::Mutex;

use crate::model::framebuffer::FrameSink;

/// One head's window and what draws into it.
#[derive(Default)]
pub struct DirectHead {
    /// Held by the machine's display thread for the whole of a frame's
    /// drawing, which with vertical sync is up to a screen refresh: what a
    /// shell asks every tick ([`attach`](Self::attach), [`size`](Self::size))
    /// goes by the two fields below and does not wait on it.
    state: Mutex<State>,
    /// A machine has started and waits for the shell to give it the window
    /// ([`attach`](Self::attach)).
    pending: AtomicBool,
    /// The size of the frame shown last, width above height; 0 for none.
    shown: AtomicU64,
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
                // A shell may have no logger: this must not pass unseen.
                eprintln!("iris: drawing the display: {e}");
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
            self.pending.store(false, Ordering::Release);
            let r = p.set_window(window);
            s.check(r);
        }
    }

    /// Give a machine that started since the window it was left without
    /// (see the module's notes). For the shell's main thread, as often as it
    /// likes: it costs one flag read unless a machine waits. An error is the
    /// surface that could not be made, for the shell to show: nothing is
    /// drawn then.
    pub fn attach(&self) -> Result<(), String> {
        if !self.pending.swap(false, Ordering::AcqRel) {
            return Ok(());
        }
        let mut s = self.state.lock();
        let window = s.window.clone();
        let Some(p) = &mut s.presenter else { return Ok(()) };
        let r = p.set_window(window);
        s.check(r.clone());
        r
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

    /// Show the last frame again: the window is back on screen (frames that
    /// came while it was hidden were kept, not drawn).
    pub fn redraw(&self) {
        let mut s = self.state.lock();
        if let Some(p) = &mut s.presenter {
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
        match self.shown.load(Ordering::Acquire) {
            0 => None,
            s => Some(((s >> 32) as u32, s as u32)),
        }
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
        self.pending.store(false, Ordering::Release);
        self.shown.store(0, Ordering::Release);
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
            // Not on this thread where the window's surface is the main
            // thread's to make: `attach`.
            if cfg!(target_vendor = "apple") {
                head.pending.store(true, Ordering::Release);
            } else {
                p.set_window(s.window.clone())?;
            }
            log::info!("drawing the display on {}", gpu.caps);
            s.presenter = Some(p);
        }
        Ok(Self { head, sink: sink.clone(), gpu, size: (0, 0) })
    }

    pub fn device(&self) -> Arc<Gpu> {
        self.gpu.clone()
    }

    fn show(&mut self, frame: Frame<'_>, overlay: Option<&[u32]>, stride: usize, size: (u32, u32), unchanged: bool) {
        {
            let mut s = self.head.state.lock();
            let Some(p) = &mut s.presenter else { return };
            let r = p.present(frame, overlay, &[], stride, unchanged);
            if let Some((w, h)) = p.frame_size() {
                self.head.shown.store((w as u64) << 32 | h as u64, Ordering::Release);
            }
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
        let stride = screen.stride();
        self.show(Frame::Cpu { rgba: &screen.fb_rgb, stride, width, height }, overlay, stride, (width, height), false);
    }

    fn status(&self) -> String {
        format!("renderer=wgpu adapter={}", self.gpu.caps.adapter)
    }

    fn gpu(&self) -> Option<Arc<Gpu>> {
        Some(self.gpu.clone())
    }

    fn present_gpu_frame(&mut self, frame: &wgpu::Buffer, width: u32, height: u32, overlay: Option<&[u32]>, stride: usize, _bar: &[u32], unchanged: bool) {
        // As in `present`: the heartbeat re-present of the picture held,
        // with no overlay to blend, shows nothing new.
        if unchanged && overlay.is_none() && self.size == (width, height) {
            return;
        }
        if width > 0 && height > 0 {
            self.show(Frame::Gpu { buffer: frame, width, height }, overlay, stride, (width, height), unchanged);
        }
    }
}
