//! Presenting frames into a window through wgpu.
//!
//! A [`Presenter`] owns the window's surface on a [`Gpu`] and draws three
//! layers into it each frame: the frame, letterboxed into the window above
//! the status bar; the head's overlay (`Screen::overlay`), alpha-blended
//! over the frame as a layer of its own; and the status bar. The frame comes either from the CPU ([`Frame::Cpu`], uploaded)
//! or from a buffer already on the device ([`Frame::Gpu`], a board's
//! scan-out output, unpacked by a small kernel with no readback). Sampling
//! is nearest at an integer scale and linear otherwise, as the GL renderer
//! does; a front end with its own ideas about the picture's size gives a
//! [`Placer`].
//!
//! On a phone or tablet the system takes the window away and gives another
//! while the machine runs on. [`Presenter::set_window`] exchanges it: the
//! textures stay on the device, so the new window shows the last frame at
//! once, and with no window the frames are still taken but not shown.
//!
//! The surface must come from the instance the device was opened on; a
//! board that draws on a [`Gpu`] shares it with the window this way
//! (`GfxDisplay::gpu`). Threading follows the GL renderer's rules: make the
//! presenter on the thread that owns the window, present from the board's
//! display thread.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};

use super::shader::{Fragment, Source};
use super::Gpu;

const PRESENT: Fragment = Fragment::new("present.wgsl", include_str!("shaders/present.wgsl"));
const UNPACK: Fragment = Fragment::new("unpack.wgsl", include_str!("shaders/unpack.wgsl"));

/// Where a quad goes (normalised device coordinates: x0, top, x1, bottom)
/// and the texture coordinates it shows (u0, v0, u1, v1).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default, PartialEq)]
struct Quad {
    rect: [f32; 4],
    uv: [f32; 4],
}

/// A frame to present.
pub enum Frame<'a> {
    /// Words with R in the low byte and A in the high (0xAABBGGRR), rows of
    /// `stride` words: what the boards' `Screen.fb_rgb` holds.
    Cpu { rgba: &'a [u32], stride: usize, width: u32, height: u32 },
    /// 0x00RRGGBB words on this presenter's device, rows of `width`.
    Gpu { buffer: &'a wgpu::Buffer, width: u32, height: u32 },
}

/// One drawn layer: its texture, the quad's uniform and bind groups for
/// both samplers.
struct Layer {
    texture: wgpu::Texture,
    uniform: wgpu::Buffer,
    nearest: wgpu::BindGroup,
    linear: wgpu::BindGroup,
    width: u32,
    height: u32,
    last: Quad,
}

/// What every layer's bind groups are made from, kept so a layer can be
/// made again larger when a bigger frame arrives.
struct Layers {
    layout: wgpu::BindGroupLayout,
    nearest: wgpu::Sampler,
    linear: wgpu::Sampler,
}

impl Layers {
    fn make(&self, gpu: &Gpu, label: &str, w: u32, h: u32, storage: bool) -> Layer {
        let mut usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
        if storage {
            // COPY_SRC for `picture`.
            usage |= wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC;
        }
        let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        let uniform = gpu.buffer(label, size_of::<Quad>() as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        let group = |s: &wgpu::Sampler| {
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &self.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(s) },
                    wgpu::BindGroupEntry { binding: 2, resource: uniform.as_entire_binding() },
                ],
            })
        };
        let (n, l) = (group(&self.nearest), group(&self.linear));
        Layer { texture, uniform, nearest: n, linear: l, width: w, height: h, last: Quad::default() }
    }
}

/// A window a surface can be made for again and again.
pub type Window = Arc<dyn wgpu::DisplayAndWindowHandle>;

/// Where a frame of (width, height) pixels goes in a window of (width,
/// height) pixels: its x0, y0, x1, y1, and whether to sample it nearest.
pub type Placer = Arc<dyn Fn((f32, f32), (f32, f32)) -> ([f32; 4], bool) + Send + Sync>;

/// The window's surface and what draws into it.
pub struct Presenter {
    gpu: Arc<Gpu>,
    /// None while the host has taken the window away.
    surface: Option<wgpu::Surface<'static>>,
    config: wgpu::SurfaceConfiguration,
    module: wgpu::ShaderModule,
    pipeline_layout: wgpu::PipelineLayout,
    opaque: wgpu::RenderPipeline,
    blended: wgpu::RenderPipeline,
    placer: Option<Placer>,
    /// The size of the frame in `frame`'s texture, and whether the overlay
    /// goes over it.
    shown: Option<(u32, u32, bool)>,
    frame: Layer,
    overlay: Layer,
    status: Layer,
    layers: Layers,
    unpack: wgpu::ComputePipeline,
    unpack_layout: wgpu::BindGroupLayout,
    unpack_size: wgpu::Buffer,
    /// The bind group for the last device frame unpacked, its buffer and
    /// the size it was unpacked at.
    unpack_group: Option<(wgpu::Buffer, wgpu::BindGroup, u32, u32)>,
    status_rows: u32,
    /// The last configure failed: configure again before the next frame.
    stale: bool,
    pub frames: u64,
}

/// What a frame's placement in the window comes to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placement {
    /// The frame's quad in window pixels: x0, y0 (top), x1, y1.
    pub frame: [f32; 4],
    /// The status bar's height in window pixels, under the frame.
    pub status: f32,
    /// The scale the frame is drawn at.
    pub scale: f32,
}

impl Placement {
    /// The GL renderer's letterbox: the frame and the status bar under it
    /// scaled together to fit the window, centred, the left and top edges
    /// on whole pixels.
    pub fn letterbox(width: f32, height: f32, status_rows: f32, win_w: f32, win_h: f32) -> Placement {
        let total_h = height + status_rows;
        let scale = (win_w / width).min(win_h / total_h);
        let (w, h, sb) = (width * scale, height * scale, status_rows * scale);
        let x0 = ((win_w - w) * 0.5).floor();
        let y0 = ((win_h - h - sb) * 0.5).floor();
        Placement { frame: [x0, y0, x0 + w, y0 + h], status: sb, scale }
    }
}

impl Presenter {
    /// A presenter for `window` on `gpu`, its surface `width` x `height`
    /// pixels. Frames are at most `frame_w` x `frame_h`; the status bar is
    /// `status_w` x `status_rows`.
    pub fn new(
        gpu: &Arc<Gpu>,
        window: impl Into<wgpu::SurfaceTarget<'static>>,
        (width, height): (u32, u32),
        (frame_w, frame_h): (u32, u32),
        status: (u32, u32),
    ) -> Result<Presenter, String> {
        let (surface, config) = open_surface(gpu, window.into(), width, height)?;
        Self::build(gpu, Some(surface), config, (frame_w, frame_h), status)
    }

    /// A presenter with no window yet ([`set_window`](Self::set_window)).
    pub fn windowless(gpu: &Arc<Gpu>, frame: (u32, u32), status: (u32, u32)) -> Result<Presenter, String> {
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            // A guess at the first window's, which spares its pipelines.
            format: wgpu::TextureFormat::Rgba8Unorm,
            width: 1,
            height: 1,
            present_mode: wgpu::PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode: wgpu::CompositeAlphaMode::Auto,
            view_formats: vec![],
            color_space: Default::default(),
        };
        Self::build(gpu, None, config, frame, status)
    }

    fn build(
        gpu: &Arc<Gpu>,
        surface: Option<wgpu::Surface<'static>>,
        config: wgpu::SurfaceConfiguration,
        (frame_w, frame_h): (u32, u32),
        (status_w, status_rows): (u32, u32),
    ) -> Result<Presenter, String> {
        let format = config.format;

        let device = &gpu.device;
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("present layer"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
            ],
        });
        let module = Source::new("present").body(PRESENT).compile(device)?;
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("present"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let (opaque, blended) = pipelines(device, &module, &pipeline_layout, format);

        let sampler = |filter: wgpu::FilterMode| {
            device.create_sampler(&wgpu::SamplerDescriptor {
                label: Some("present"),
                address_mode_u: wgpu::AddressMode::ClampToEdge,
                address_mode_v: wgpu::AddressMode::ClampToEdge,
                mag_filter: filter,
                min_filter: filter,
                ..Default::default()
            })
        };
        let (nearest, linear) = (sampler(wgpu::FilterMode::Nearest), sampler(wgpu::FilterMode::Linear));
        let layers = Layers { layout, nearest, linear };
        let make_layer = |label: &str, w: u32, h: u32, storage: bool| layers.make(gpu, label, w, h, storage);
        let frame = make_layer("present frame", frame_w, frame_h, true);
        let overlay = make_layer("present overlay", frame_w, frame_h, false);
        let status = make_layer("present status bar", status_w, status_rows.max(1), false);

        let unpack_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("present unpack"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
            ],
        });
        let unpack = Source::new("present unpack").body(UNPACK).compute_pipeline(device, "unpack", &[&unpack_layout])?;
        let unpack_size = gpu.buffer("present unpack size", 16, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
        gpu.check()?;
        Ok(Presenter {
            gpu: Arc::clone(gpu),
            surface,
            config,
            module,
            pipeline_layout,
            opaque,
            blended,
            placer: None,
            shown: None,
            frame,
            overlay,
            status,
            layers,
            unpack,
            unpack_layout,
            unpack_size,
            unpack_group: None,
            status_rows,
            stale: false,
            frames: 0,
        })
    }

    /// The device this presenter draws with.
    pub fn gpu(&self) -> &Arc<Gpu> {
        &self.gpu
    }

    #[cfg(any(test, feature = "test-support"))]
    pub fn frame_texture_for_test(&self) -> &wgpu::Texture {
        &self.frame.texture
    }

    /// The window's new size in pixels.
    pub fn resize(&mut self, width: u32, height: u32) {
        let (w, h) = (width.max(1), height.max(1));
        if (w, h) != (self.config.width, self.config.height) {
            self.config.width = w;
            self.config.height = h;
            self.configure();
        }
    }

    /// Draw into `window` (its size in pixels) from now on, or into none.
    /// Shows the last frame there. When this returns the old window is no
    /// longer used and its owner may destroy it.
    pub fn set_window(&mut self, window: Option<(Window, u32, u32)>) -> Result<(), String> {
        // The old surface goes first: a window takes one at a time.
        self.surface = None;
        self.stale = false;
        let Some((window, width, height)) = window else { return Ok(()) };
        let (surface, config) = open_surface(&self.gpu, window.into(), width, height)?;
        if config.format != self.config.format {
            (self.opaque, self.blended) = pipelines(&self.gpu.device, &self.module, &self.pipeline_layout, config.format);
        }
        self.surface = Some(surface);
        self.config = config;
        self.redraw()
    }

    /// Place the frame with `placer`, or letterboxed with none. A placed
    /// frame has no status bar under it.
    pub fn set_placer(&mut self, placer: Option<Placer>) {
        self.placer = placer;
    }

    /// Show the last frame again (the window or the placement changed).
    pub fn redraw(&mut self) -> Result<(), String> {
        if self.shown.is_none() {
            return Ok(());
        }
        let Some(target) = self.acquire()? else { return Ok(()) };
        let enc = self.gpu.encoder("present");
        self.draw(target, enc)
    }

    /// The size of the frame shown last.
    pub fn frame_size(&self) -> Option<(u32, u32)> {
        self.shown.map(|(w, h, _)| (w, h))
    }

    /// The frame shown last, read back as tight RGBA rows without the
    /// overlay. Waits for the device: for pictures, not for every frame.
    pub fn picture(&self) -> Result<Option<(u32, u32, Vec<u8>)>, String> {
        let Some((w, h, _)) = self.shown else { return Ok(None) };
        let row = (w * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        let size = u64::from(row) * u64::from(h);
        let buffer = self.gpu.buffer("present picture", size, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC);
        let mut enc = self.gpu.encoder("present picture");
        enc.copy_texture_to_buffer(
            self.frame.texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None },
            },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        self.gpu.submit(enc);
        let bytes = super::memory::Staging::default().read(&self.gpu, &buffer, &[(0, size)])?;
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for line in bytes.chunks_exact(row as usize) {
            rgba.extend_from_slice(&line[..(w * 4) as usize]);
        }
        Ok(Some((w, h, rgba)))
    }

    /// Configure the surface for `config`. One that fails (the window
    /// changing under it) is logged and tried again at the next frame.
    fn configure(&mut self) {
        let Some(surface) = &self.surface else { return };
        match self.gpu.configure_surface(surface, &self.config) {
            Ok(()) => self.stale = false,
            Err(e) => {
                if !self.stale {
                    log::warn!("wgpu present: {e}; retrying at the next frame");
                }
                self.stale = true;
            }
        }
    }

    /// Make the layers hold a `width` x `height` frame: the frame and
    /// overlay layers, and the status bar as wide. They grow and never
    /// shrink, as the boards' screens do; growing drops the picture held.
    fn fit(&mut self, width: u32, height: u32) {
        if width <= self.frame.width && height <= self.frame.height {
            return;
        }
        let (w, h) = (width.max(self.frame.width), height.max(self.frame.height));
        self.frame = self.layers.make(&self.gpu, "present frame", w, h, true);
        self.overlay = self.layers.make(&self.gpu, "present overlay", w, h, false);
        if w > self.status.width {
            self.status = self.layers.make(&self.gpu, "present status bar", w, self.status_rows.max(1), false);
        }
        // Bound to the old frame texture.
        self.unpack_group = None;
        self.shown = None;
    }

    /// Words of 0xAABBGGRR, rows of `stride`, into `layer` at the top left.
    fn upload(&self, layer: &Layer, rgba: &[u32], stride: usize, width: u32, height: u32) {
        let (w, h) = (width.min(layer.width), height.min(layer.height));
        if w == 0 || h == 0 || rgba.len() < (h as usize - 1) * stride + w as usize {
            return;
        }
        self.gpu.write_texture(&layer.texture, rgba, stride, w, h);
    }

    /// Draw `frame` letterboxed, `overlay` (0xAABBGGRR, stride `stride`)
    /// over it when given, and `status` (stride `STRIP_STRIDE`,
    /// `status_rows` rows) under it, and present. A frame larger than the
    /// layers hold grows them. A frame the surface cannot take now
    /// (hidden, minimised, being resized) is kept for the next draw.
    /// `unchanged` says the picture layers already hold is this frame
    /// (the caller's status-bar-only present): the frame is not taken in
    /// again — no upload, no unpack — only the overlay and the status
    /// bar are, as the GL renderer skips its frame upload then. A size
    /// the layers do not hold is taken in all the same.
    pub fn present(&mut self, frame: Frame<'_>, overlay: Option<&[u32]>, status: &[u32], stride: usize, unchanged: bool) -> Result<(), String> {
        let (fw, fh) = match frame {
            Frame::Cpu { width, height, .. } | Frame::Gpu { width, height, .. } => (width, height),
        };
        let max = crate::disp::SCREEN_MAX as u32;
        self.fit(fw.min(max), fh.min(max));
        let (fw, fh) = (fw.min(self.frame.width), fh.min(self.frame.height));
        if fw == 0 || fh == 0 {
            return Ok(());
        }
        // With no window, or one that cannot take a frame now (hidden behind
        // others, minimised, being resized), the frame is still taken in:
        // the layers hold it, and `redraw` or the next frame shows it. A
        // frame dropped here left a still screen black or a frame behind
        // once its window was back, until the guest drew again.
        let target = self.acquire()?;
        let mut enc = self.gpu.encoder("present");
        // The picture the frame layer holds is this frame's, at this size.
        let picture_held = unchanged && self.shown.is_some_and(|(w, h, _)| (w, h) == (fw, fh));
        match frame {
            Frame::Cpu { rgba, stride, .. } => {
                if !picture_held {
                    self.upload(&self.frame, rgba, stride, fw, fh);
                }
            }
            Frame::Gpu { buffer, .. } => {
                let held = picture_held
                    && self.unpack_group.as_ref().is_some_and(|(b, _, w, h)| b == buffer && (*w, *h) == (fw, fh));
                if !held {
                    match &mut self.unpack_group {
                        Some((b, _, w, h)) if b == buffer => {
                            *w = fw;
                            *h = fh;
                        }
                        _ => {
                            let view = self.frame.texture.create_view(&Default::default());
                            let group = self.gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                                label: Some("present unpack"),
                                layout: &self.unpack_layout,
                                entries: &[
                                    wgpu::BindGroupEntry { binding: 0, resource: buffer.as_entire_binding() },
                                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&view) },
                                    wgpu::BindGroupEntry { binding: 2, resource: self.unpack_size.as_entire_binding() },
                                ],
                            });
                            self.unpack_group = Some((buffer.clone(), group, fw, fh));
                        }
                    }
                    self.gpu.write(&self.unpack_size, 0, bytemuck::cast_slice(&[fw, fh, 0u32, 0u32]));
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("present unpack"), timestamp_writes: None });
                    pass.set_pipeline(&self.unpack);
                    pass.set_bind_group(0, &self.unpack_group.as_ref().expect("the unpack group").1, &[]);
                    pass.dispatch_workgroups(fw.div_ceil(8), fh.div_ceil(8), 1);
                }
            }
        }
        if let Some(o) = overlay {
            self.upload(&self.overlay, o, stride, fw, fh);
        }
        self.upload(&self.status, status, crate::status::STRIP_STRIDE, fw, self.status_rows);
        self.shown = Some((fw, fh, overlay.is_some()));
        match target {
            Some(target) => self.draw(target, enc),
            None => {
                self.gpu.submit(enc);
                self.gpu.check()
            }
        }
    }

    /// The window's next image. None when there is no window or it cannot
    /// take a frame now.
    fn acquire(&mut self) -> Result<Option<wgpu::SurfaceTexture>, String> {
        // A texture the surface calls suboptimal (the window changed size
        // under it, as while its border is dragged) is given back before the
        // surface is configured again: wgpu refuses to configure a surface
        // with a texture of its outstanding, and that refusal left the
        // surface stale for every frame after. One retry on the fresh
        // configuration; a frame that still cannot be had is skipped.
        if self.stale {
            self.configure();
            if self.stale {
                return Ok(None);
            }
        }
        let mut target = None;
        for attempt in 0..2 {
            let Some(surface) = &self.surface else { return Ok(None) };
            match surface.get_current_texture() {
                wgpu::CurrentSurfaceTexture::Success(t) => {
                    target = Some(t);
                    break;
                }
                wgpu::CurrentSurfaceTexture::Suboptimal(t) => {
                    if attempt == 1 {
                        // Still suboptimal on the fresh configuration: the
                        // window moved again; draw it, the next frame catches up.
                        target = Some(t);
                        break;
                    }
                    drop(t);
                    self.configure();
                    if self.stale {
                        return Ok(None);
                    }
                }
                wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                    self.configure();
                    return Ok(None);
                }
                wgpu::CurrentSurfaceTexture::Timeout | wgpu::CurrentSurfaceTexture::Occluded => return Ok(None),
                wgpu::CurrentSurfaceTexture::Validation => return self.gpu.check().map(|()| None),
            }
        }
        Ok(target)
    }

    /// Draw what the layers hold into `target` after the work in `enc`, and
    /// present it.
    fn draw(&mut self, target: wgpu::SurfaceTexture, mut enc: wgpu::CommandEncoder) -> Result<(), String> {
        let Some((fw, fh, overlay)) = self.shown else { return Ok(()) };
        let p = Placement::letterbox(fw as f32, fh as f32, self.status_rows as f32, self.config.width as f32, self.config.height as f32);
        let win = (self.config.width as f32, self.config.height as f32);
        let (r, integer, bar) = match &self.placer {
            Some(place) => {
                let (r, nearest) = place((fw as f32, fh as f32), win);
                (r, nearest, 0.0)
            }
            None => (p.frame, p.scale == p.scale.round() && p.scale >= 1.0, p.status),
        };
        let q = &*self.gpu;
        place(q, win, &mut self.frame, r, fw, fh);
        place(q, win, &mut self.overlay, r, fw, fh);
        place(q, win, &mut self.status, [r[0], r[3], r[2], r[3] + bar], fw, self.status_rows);

        let view = target.texture.create_view(&Default::default());
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("present"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                ..Default::default()
            });
            fn group(l: &Layer, integer: bool) -> &wgpu::BindGroup {
                if integer { &l.nearest } else { &l.linear }
            }
            pass.set_pipeline(&self.opaque);
            pass.set_bind_group(0, group(&self.frame, integer), &[]);
            pass.draw(0..6, 0..1);
            if overlay {
                pass.set_pipeline(&self.blended);
                pass.set_bind_group(0, group(&self.overlay, integer), &[]);
                pass.draw(0..6, 0..1);
                pass.set_pipeline(&self.opaque);
            }
            if bar > 0.0 {
                pass.set_bind_group(0, group(&self.status, integer), &[]);
                pass.draw(0..6, 0..1);
            }
        }
        self.gpu.submit(enc);
        self.gpu.queue.present(target);
        self.frames += 1;
        self.gpu.check()
    }
}

/// A surface for `window` and its configuration.
fn open_surface(
    gpu: &Gpu,
    window: wgpu::SurfaceTarget<'static>,
    width: u32,
    height: u32,
) -> Result<(wgpu::Surface<'static>, wgpu::SurfaceConfiguration), String> {
    let surface = gpu.instance.create_surface(window).map_err(|e| format!("create surface: {e}"))?;
    if !gpu.adapter.is_surface_supported(&surface) {
        return Err(format!("{} cannot present to this window", gpu.caps.adapter));
    }
    let caps = surface.get_capabilities(&gpu.adapter);
    // A plain (non-sRGB) format: the frame's bytes are display values
    // already, as on the GL path; an sRGB target would encode them again.
    let format = caps
        .formats
        .iter()
        .copied()
        .find(|f| !f.is_srgb())
        .or_else(|| caps.formats.first().copied())
        .ok_or("the surface offers no format")?;
    // Without `vsync` a present must not wait for the host: the newest
    // frame replaces a waiting one (Mailbox), or is shown at once.
    let wanted: &[wgpu::PresentMode] = if crate::display::host_vsync() {
        &[wgpu::PresentMode::Fifo]
    } else {
        &[wgpu::PresentMode::Mailbox, wgpu::PresentMode::Immediate, wgpu::PresentMode::Fifo]
    };
    let present_mode = wanted.iter().copied().find(|m| caps.present_modes.contains(m)).unwrap_or(caps.present_modes[0]);
    let config = wgpu::SurfaceConfiguration {
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        format,
        width: width.max(1),
        height: height.max(1),
        present_mode,
        desired_maximum_frame_latency: if crate::display::host_vsync() { 2 } else { 1 },
        alpha_mode: caps.alpha_modes[0],
        view_formats: vec![],
        color_space: Default::default(),
    };
    gpu.configure_surface(&surface, &config)?;
    Ok((surface, config))
}

/// The opaque and the alpha-blended pipeline drawing to `format`.
fn pipelines(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    format: wgpu::TextureFormat,
) -> (wgpu::RenderPipeline, wgpu::RenderPipeline) {
    let pipeline = |blend: Option<wgpu::BlendState>| {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("present"),
            layout: Some(layout),
            vertex: wgpu::VertexState { module, entry_point: Some("quad_vs"), compilation_options: Default::default(), buffers: &[] },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module,
                entry_point: Some("quad_fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format, blend, write_mask: wgpu::ColorWrites::ALL })],
            }),
            multiview_mask: None,
            cache: None,
        })
    };
    (pipeline(None), pipeline(Some(wgpu::BlendState::ALPHA_BLENDING)))
}

/// Point `layer`'s quad at window pixels `r` (x0, y0, x1, y1) of a window
/// `win` pixels in size, showing its top-left `w` x `h` texels; the uniform
/// is written only when that changes.
fn place(gpu: &Gpu, (ww, wh): (f32, f32), layer: &mut Layer, r: [f32; 4], w: u32, h: u32) {
    let ndc_x = |x: f32| x / ww * 2.0 - 1.0;
    let ndc_y = |y: f32| 1.0 - y / wh * 2.0;
    let q = Quad {
        rect: [ndc_x(r[0]), ndc_y(r[1]), ndc_x(r[2]), ndc_y(r[3])],
        uv: [0.0, 0.0, w as f32 / layer.width as f32, h as f32 / layer.height as f32],
    };
    if q != layer.last {
        gpu.write(&layer.uniform, 0, bytemuck::bytes_of(&q));
        layer.last = q;
    }
}

#[cfg(test)]
mod tests {
    use super::{Frame, Placement, Presenter};
    use crate::wgpu::test_gpu;

    /// While the host has the window, a frame is still taken: a picture of
    /// it can be read back, and the next window can show it.
    #[test]
    fn a_presenter_without_a_window_keeps_the_frame() {
        let Some(gpu) = test_gpu::gpu() else { return };
        let mut p = Presenter::windowless(&gpu, (256, 256), (1, 0)).unwrap();
        assert_eq!(p.picture().unwrap(), None);
        // A width whose rows need padding in a readback.
        let (w, h, stride) = (67usize, 5usize, 128usize);
        let mut rgba = vec![0u32; stride * h];
        for y in 0..h {
            for x in 0..w {
                rgba[y * stride + x] = 0xFF00_0000 | (y as u32) << 8 | x as u32;
            }
        }
        p.present(Frame::Cpu { rgba: &rgba, stride, width: w as u32, height: h as u32 }, None, &[], stride, false).unwrap();
        p.redraw().unwrap();
        assert_eq!(p.frame_size(), Some((67, 5)));
        let (pw, ph, bytes) = p.picture().unwrap().unwrap();
        assert_eq!((pw, ph, bytes.len()), (67, 5, w * h * 4));
        assert_eq!(bytes[(4 * w + 66) * 4..], [66, 4, 0, 255]);
    }

    /// A frame larger than the layers were made for grows them, and is
    /// taken in whole: a board whose screen grew is shown at its full size.
    #[test]
    fn a_larger_frame_grows_the_layers() {
        let Some(gpu) = test_gpu::gpu() else { return };
        let mut p = Presenter::windowless(&gpu, (64, 32), (64, 1)).unwrap();
        let (w, h, stride) = (300usize, 40usize, 320usize);
        let mut rgba = vec![0u32; stride * h];
        for y in 0..h {
            for x in 0..w {
                rgba[y * stride + x] = 0xFF00_0000 | (y as u32) << 8 | (x as u32 & 0xFF);
            }
        }
        let bar = vec![0xFF20_2020u32; crate::status::STRIP_STRIDE];
        p.present(Frame::Cpu { rgba: &rgba, stride, width: w as u32, height: h as u32 }, None, &bar, stride, false).unwrap();
        assert_eq!(p.frame_size(), Some((300, 40)));
        let (pw, ph, bytes) = p.picture().unwrap().unwrap();
        assert_eq!((pw, ph), (300, 40));
        assert_eq!(bytes[(39 * w + 299) * 4..(39 * w + 299) * 4 + 4], [299u32 as u8, 39, 0, 255]);
    }

    /// An unchanged present (the heartbeat) does not take the frame in
    /// again: the layers keep the picture held, at the same size, until a
    /// changed present replaces it.
    #[test]
    fn an_unchanged_present_keeps_the_held_picture() {
        let Some(gpu) = test_gpu::gpu() else { return };
        let mut p = Presenter::windowless(&gpu, (256, 256), (1, 0)).unwrap();
        let (w, h, stride) = (67usize, 5usize, 128usize);
        let frame = |r: u32| vec![0xFF00_0000 | r; stride * h];
        let (a, b) = (frame(11), frame(22));
        let first_px = |p: &Presenter| p.picture().unwrap().unwrap().2[0];
        p.present(Frame::Cpu { rgba: &a, stride, width: w as u32, height: h as u32 }, None, &[], stride, false).unwrap();
        assert_eq!(first_px(&p), 11);
        p.present(Frame::Cpu { rgba: &b, stride, width: w as u32, height: h as u32 }, None, &[], stride, true).unwrap();
        assert_eq!(first_px(&p), 11, "an unchanged present must not upload");
        p.present(Frame::Cpu { rgba: &b, stride, width: w as u32, height: h as u32 }, None, &[], stride, false).unwrap();
        assert_eq!(first_px(&p), 22);
    }

    /// The same for a device frame: an unchanged present of the buffer
    /// already unpacked at this size does not unpack it again, even when
    /// the buffer's contents were rewritten since.
    #[test]
    fn an_unchanged_gpu_present_skips_the_unpack() {
        let Some(gpu) = test_gpu::gpu() else { return };
        let mut p = Presenter::windowless(&gpu, (256, 256), (1, 0)).unwrap();
        let (w, h) = (4u32, 2u32);
        let buf = gpu.buffer("unchanged test frame", 4 * w as u64 * h as u64,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
        let first_px = |p: &Presenter| p.picture().unwrap().unwrap().2[..4].to_vec();
        gpu.write(&buf, 0, bytemuck::cast_slice(&[0x00_1122_33u32; 8]));
        p.present(Frame::Gpu { buffer: &buf, width: w, height: h }, None, &[], w as usize, false).unwrap();
        assert_eq!(first_px(&p), [0x11, 0x22, 0x33, 255]);
        gpu.write(&buf, 0, bytemuck::cast_slice(&[0x00_0102_03u32; 8]));
        p.present(Frame::Gpu { buffer: &buf, width: w, height: h }, None, &[], w as usize, true).unwrap();
        assert_eq!(first_px(&p), [0x11, 0x22, 0x33, 255], "an unchanged present must not unpack");
        p.present(Frame::Gpu { buffer: &buf, width: w, height: h }, None, &[], w as usize, false).unwrap();
        assert_eq!(first_px(&p), [0x01, 0x02, 0x03, 255]);
    }

    /// The GL renderer's letterbox: a 1280 x 1024 frame with a 16-row bar in
    /// a window of exactly that size is drawn at 1x from the top left, and in
    /// a wider window it is centred at the height's scale.
    #[test]
    fn the_letterbox_matches_the_gl_renderer() {
        let p = Placement::letterbox(1280.0, 1024.0, 16.0, 1280.0, 1040.0);
        assert_eq!((p.frame, p.status, p.scale), ([0.0, 0.0, 1280.0, 1024.0], 16.0, 1.0));
        let p = Placement::letterbox(1280.0, 1024.0, 16.0, 3000.0, 2080.0);
        assert_eq!((p.frame, p.status, p.scale), ([220.0, 0.0, 2780.0, 2048.0], 32.0, 2.0));
    }
}
