//! What a front-end installs into a head to put frames on the screen.

use crate::disp::Screen;

pub trait Renderer: Send {
    /// Present the board's finished frame (`screen.fb_rgb`, rows of
    /// `screen.stride()`, `screen.width` x `screen.height`) with the head's
    /// overlay (`screen.overlay()`) blended over it and the status bar
    /// under it. `bar` is the status bar, already drawn by the display layer
    /// (`crate::status::StatusBar`): `STATUS_BAR_HEIGHT` rows of
    /// `STRIP_STRIDE` 0xAABBGGRR pixels, the display's width of them drawn.
    /// When `screen.status_bar_only` is set the picture is the one presented
    /// last, and only the bar and the overlay may be new.
    fn present(&mut self, screen: &Screen, bar: &[u32]);

    fn resize(&mut self, _width: usize, _height: usize) {}
    fn stop(&mut self) {}
    /// A short description for `disp status`: the renderer and its device.
    fn status(&self) -> String { "renderer=headless".to_string() }

    /// The device `present_gpu_frame` presents from (the wgpu window's). A
    /// head that can compose on it hands over frames there and skips the
    /// trip through memory.
    #[cfg(feature = "wgpu")]
    fn gpu(&self) -> Option<std::sync::Arc<crate::wgpu::Gpu>> { None }

    /// Present a frame of 0x00RRGGBB words (rows of `width`) that is on
    /// [`gpu`](Self::gpu), with `overlay` (rows of `stride`, 0xAABBGGRR)
    /// blended over it and the status bar as `present` draws them.
    /// `unchanged` is the picture already presented (the heartbeat
    /// re-present, as `Screen::status_bar_only` to `present`): a renderer
    /// holding that picture need not take the frame in again, only the
    /// overlay and the bar may be new.
    #[cfg(feature = "wgpu")]
    fn present_gpu_frame(&mut self, _frame: &wgpu::Buffer, _width: u32, _height: u32, _overlay: Option<&[u32]>, _stride: usize, _bar: &[u32], _unchanged: bool) {}

    #[cfg(all(any(test, feature = "test-support"), feature = "wgpu"))]
    fn resident_presented_frames(&self) -> Option<u64> { None }

    #[cfg(all(any(test, feature = "test-support"), feature = "wgpu"))]
    fn resident_presented_texture(&self) -> Option<&wgpu::Texture> { None }
}
