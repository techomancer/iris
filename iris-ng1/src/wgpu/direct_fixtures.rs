//! Fixtures for tests of a Newport board on its direct (GPU) scan-out,
//! shared by this crate's tests and the machine-level ones in `iris`
//! (through `crate::testing`).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use parking_lot::Mutex;

use super::direct::{
    validate_initial_did, CaptureFault, Ng1ResidentScanout, ResidentScanoutSource,
    ResidentScanoutTraffic,
};
use super::resident::{
    ObservationCounters, ObservationReason, ResidentError, ResidentFaultInjection, ResidentGpu,
    ResidentRaster,
};
use super::{Ng1Scanout, Ng1Slot, VC2_WORDS};
use crate::compositor::{CompositorSource, SwCompositor};
use crate::bt445::Bt445;
use crate::cmap::Cmap;
use crate::rex3::{
    DrawMode0, DrawMode1, Rex3, Rex3Context, CLIPMODE_CIDMATCH_SHIFT, DRAWMODE0_ADRMODE_BLOCK_SH,
    DRAWMODE0_OPCODE_DRAW, DRAWMODE1_COMPARE_DISABLE_SH, DRAWMODE1_DRAWDEPTH_24,
    DRAWMODE1_LOGICOP_SRC_SH, DRAWMODE1_PLANES_RGB, DCBMODE_DATAWIDTH_4,
    DCBMODE_DCBADDR_SHIFT, DCBMODE_DCBCRS_SHIFT, REX3_BASE, REX3_CLIPMODE,
    REX3_COLORALPHA, REX3_COLORBLUE, REX3_COLORGRN, REX3_COLORRED, REX3_COORD_BIAS,
    REX3_DCBDATA0, REX3_DCBMODE, REX3_DRAWMODE0, REX3_DRAWMODE1, REX3_TOPSCAN,
    REX3_WRMASK, REX3_XYENDI, REX3_XYSTARTI,
};
use crate::rex3::frame::{ResidentDisplay, ResidentDisplayMode};
use crate::rex3_generic::{draw_with_fb, Framebuffers};
use crate::rex3_shape;
use crate::vc2::{
    Vc2, VC2_CTRL_BLACKOUT, VC2_CTRL_CURSOR_EN, VC2_CTRL_CURSOR_SIZE, VC2_CTRL_DID_EN,
    VC2_CTRL_VIDEO_TIMING_EN, VC2_REG_CURRENT_CURSOR_X, VC2_REG_CURSOR_ENTRY_PTR,
    VC2_REG_CURSOR_Y_LOC, VC2_REG_DID_ENTRY_PTR, VC2_REG_DISPLAY_CONTROL, VC2_REG_SCANLINE_LEN,
    VC2_REG_VIDEO_ENTRY_PTR, VC2_REG_WORKING_CURSOR_Y, VT_CBLANK_XMAP_N,
};
use crate::xmap9::Xmap9;
use crate::disp::{Screen, FB_STRIDE};
use crate::screen::{Ng1DisplaySource, Ng1Screen};
use crate::gfx_display::GfxDisplay;
use crate::traits::{BusDevice, Device, Saveable, BUS_BUSY, BUS_OK};
use iris_display::wgpu::{Gpu, GpuOptions, Staging};


pub const WIDTH: usize = 64;
pub const HEIGHT: usize = 48;
pub const PLANE_WORDS: usize = FB_STRIDE * 1024;
pub const DID_PARAMS_BYTES: u64 = 8 * size_of::<u32>() as u64;
pub const DID_LINE: usize = 0x500;
pub const CURSOR: usize = 0x900;

pub struct Display {
    pub screen: Ng1Screen,
    pub vc2: Mutex<Vc2>,
    pub xmap: Mutex<Xmap9>,
    pub cmap: Mutex<Cmap>,
    pub dac: Mutex<Bt445>,
    pub diag: AtomicU64,
}

impl Display {
    pub fn new() -> Self {
        let mut vc2 = Vc2::new();
        vc2.regs[VC2_REG_VIDEO_ENTRY_PTR as usize] = 0x100;
        vc2.regs[VC2_REG_DID_ENTRY_PTR as usize] = 0x300;
        vc2.regs[VC2_REG_SCANLINE_LEN as usize] = (WIDTH << 5) as u16;
        vc2.regs[VC2_REG_CURSOR_ENTRY_PTR as usize] = CURSOR as u16;
        vc2.regs[VC2_REG_CURRENT_CURSOR_X as usize] = 27;
        vc2.regs[VC2_REG_WORKING_CURSOR_Y as usize] = 35;
        vc2.regs[VC2_REG_DISPLAY_CONTROL as usize] =
            VC2_CTRL_BLACKOUT | VC2_CTRL_VIDEO_TIMING_EN | VC2_CTRL_DID_EN | VC2_CTRL_CURSOR_EN;
        vc2.ram[0x100] = 0x200;
        vc2.ram[0x101] = HEIGHT as u16;
        vc2.ram[0x200] = 0x8000 | ((WIDTH as u16 / 2) << 8);
        vc2.ram[0x201] = VT_CBLANK_XMAP_N as u16;
        vc2.ram[0x202] = 0x200;
        for y in 0..HEIGHT {
            vc2.ram[0x300 + y] = DID_LINE as u16;
        }
        vc2.ram[DID_LINE] = 0;
        vc2.ram[DID_LINE + 1] = ((WIDTH as u16 / 2) << 5) | 1;
        vc2.ram[DID_LINE + 2] = 0xffe0;
        for y in 0..32 {
            vc2.ram[CURSOR + y * 2] = if y % 2 == 0 { 0xaaaa } else { 0x5555 };
            vc2.ram[CURSOR + 64 + y * 2] = 0x0f0f;
        }

        let mut xmap = Xmap9::new();
        xmap.mode_table[0] = (1 << 8) | (3 << 10) | (2 << 16);
        xmap.mode_table[1] = (1 << 10) | (2 << 16);
        xmap.cursor_cmap_msb = 3;
        xmap.popup_cmap_msb = 4;
        let mut cmap = Cmap::new(0);
        for (i, color) in cmap.palette.iter_mut().enumerate() {
            let i = i as u32;
            *color = ((i.wrapping_mul(3) & 255) << 16)
                | ((i.wrapping_mul(5) & 255) << 8)
                | (i.wrapping_mul(7) & 255);
        }
        let mut dac = Bt445::new();
        for (i, color) in dac.palette.iter_mut().enumerate() {
            *color = [i as u8; 3];
        }
        let mut screen = Ng1Screen::new();
        // A state-only snapshot must work even when no CPU plane exists.
        screen.fb_rgb = Vec::new();
        screen.fb_aux = Vec::new();
        let mut display = Self {
            screen,
            vc2: Mutex::new(vc2),
            xmap: Mutex::new(xmap),
            cmap: Mutex::new(cmap),
            dac: Mutex::new(dac),
            diag: AtomicU64::new(0),
        };
        assert!(display.refresh());
        assert_eq!((display.screen.width, display.screen.height), (WIDTH, HEIGHT));
        display
    }

    pub fn refresh(&mut self) -> bool {
        self.screen.refresh_display_state(&self.vc2, &self.xmap, &self.cmap, &self.dac, &self.diag)
    }

    pub fn refresh_resident(&mut self) -> bool {
        self.screen.refresh_resident_display_state(
            &self.vc2,
            &self.xmap,
            &self.cmap,
            &self.dac,
            &self.diag,
        )
    }
}

pub fn cpu_source<'a>(state: &'a Ng1DisplaySource<'_>, rgb: &'a [u32], aux: &'a [u32]) -> CompositorSource<'a> {
    CompositorSource {
        fb_rgb: rgb,
        fb_aux: aux,
        did: state.did,
        xmap_mode: state.xmap_mode,
        xmap_config: state.xmap_config,
        xmap_cursor_cmap: state.xmap_cursor_cmap,
        xmap_popup_cmap: state.xmap_popup_cmap,
        cmap: state.cmap,
        ramdac: state.ramdac,
        vc2_ram: state.vc2_ram,
        vc2_regs: state.vc2_regs,
        topscan: state.topscan,
        cursor_x_adjust: state.cursor_x_adjust,
        width: state.width,
        height: state.height,
    }
}

pub fn seed_planes() -> (Vec<u32>, Vec<u32>) {
    let mut rgb = vec![0; PLANE_WORDS];
    let mut aux = vec![0; PLANE_WORDS];
    for y in 0..1024 {
        for x in 0..FB_STRIDE {
            let index = y * FB_STRIDE + x;
            rgb[index] = ((x * 3 + y * 5) as u32 & 255)
                | (((x * 7 + y * 11) as u32 & 255) << 8)
                | (((x * 13 + y * 17) as u32 & 255) << 16);
            aux[index] = if (x + y) % 17 == 0 {
                1 << 2
            } else if (x + y) % 19 == 0 {
                0x12 << 8
            } else {
                0
            };
        }
    }
    (rgb, aux)
}

pub fn fill_context() -> Rex3Context {
    let mut ctx = Rex3Context::power_on_default();
    ctx.drawmode0 = DrawMode0(DRAWMODE0_OPCODE_DRAW | DRAWMODE0_ADRMODE_BLOCK_SH | (1 << 8) | (1 << 9));
    ctx.drawmode1 = DrawMode1(
        DRAWMODE1_PLANES_RGB | (DRAWMODE1_DRAWDEPTH_24 << 3) | (1 << 15)
            | DRAWMODE1_COMPARE_DISABLE_SH | DRAWMODE1_LOGICOP_SRC_SH,
    );
    ctx.clipmode = 0xf << CLIPMODE_CIDMATCH_SHIFT;
    ctx.wrmask = u32::MAX;
    ctx.colorred = 0x22 << 11;
    ctx.colorgrn = 0x77 << 11;
    ctx.colorblue = 0xd4 << 11;
    ctx.coloralpha = 0xff << 11;
    ctx.xstart = (40 + REX3_COORD_BIAS) << 11;
    ctx.xsave = ctx.xstart;
    ctx.ystart = (8 + REX3_COORD_BIAS) << 11;
    ctx.xend = (58 + REX3_COORD_BIAS) << 11;
    ctx.yend = (14 + REX3_COORD_BIAS) << 11;
    ctx
}

pub fn required_gpu() -> Arc<Gpu> {
    let backend = iris_env::REX_RESIDENT_BACKEND.get().unwrap_or("auto").to_string();
    let expected = match backend.as_str() {
        "vulkan" => Some(wgpu::Backend::Vulkan),
        "dx12" => Some(wgpu::Backend::Dx12),
        "metal" => Some(wgpu::Backend::Metal),
        "gl" => Some(wgpu::Backend::Gl),
        "auto" => None,
        _ => panic!("unknown required backend {backend}"),
    };
    let gpu = Gpu::new(&GpuOptions { backend: backend.clone(), ..GpuOptions::default() })
        .unwrap_or_else(|error| panic!("required scanout backend {backend}: {error}"));
    if let Some(expected) = expected {
        assert_eq!(gpu.caps.backend, expected, "the requested backend must actually be used");
    }
    assert!(
        matches!(gpu.caps.device_type, wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu),
        "scanout gate requires a hardware adapter: {}", gpu.caps,
    );
    eprintln!("direct Newport scanout adapter: {}", gpu.caps);
    gpu
}

pub fn compare_frame(
    scan: &mut Ng1ResidentScanout,
    resident: &mut impl ResidentScanoutSource,
    display: &mut Display,
    legacy: &mut Ng1Scanout,
    sw: &mut SwCompositor,
    staging: &mut Staging,
    rgb: &[u32],
    aux: &[u32],
) -> Vec<u32> {
    let status = resident.scanout_status().expect("resident status");
    let state = display.screen.display_state();
    let cpu = cpu_source(&state, rgb, aux);
    sw.compose_pixels(&cpu);
    let mut old_gpu = vec![0u32; state.width * state.height];
    legacy.run(&cpu, &mut old_gpu).expect("CPU-source GPU compose");

    let frame = scan.compose(&state, resident).expect("direct GPU compose");
    assert!(Arc::ptr_eq(frame.gpu, legacy.gpu()), "output must use the resident device");
    assert_eq!(frame.position, status.submitted);
    assert_eq!((frame.width as usize, frame.height as usize), (state.width, state.height));
    // This is an explicit readback of the composed output, never a plane.
    let bytes = staging.read(frame.gpu, frame.buffer, &[(0, old_gpu.len() as u64 * 4)])
        .expect("composed frame readback");
    let direct = bytemuck::cast_slice::<u8, u32>(&bytes).to_vec();
    assert_pixels_eq("direct and CPU-source GPU compositors", &direct, &old_gpu);
    let did = staging.read(scan.gpu(), scan.did_for_test(), &[(0, PLANE_WORDS as u64)])
        .expect("decoded DID readback");
    assert!(state.did.len() >= PLANE_WORDS, "CPU DID map is too small");
    let expected_did = &state.did[..PLANE_WORDS];
    assert_eq!(did.len(), expected_did.len(), "decoded DID map size");
    if let Some(index) = did.iter().zip(expected_did).position(|(gpu, cpu)| gpu != cpu) {
        panic!(
            "decoded DID mismatch at ({}, {}): GPU={}, CPU={}",
            index % FB_STRIDE,
            index / FB_STRIDE,
            did[index],
            expected_did[index],
        );
    }
    for y in 0..state.height {
        for x in 0..state.width {
            let pixel = sw.pixels()[y * FB_STRIDE + x];
            let expected = ((pixel & 0xff) << 16) | (pixel & 0xff00) | ((pixel >> 16) & 0xff);
            assert_eq!(direct[y * state.width + x], expected, "software parity at ({x}, {y})");
        }
    }
    direct
}

pub fn assert_no_plane_traffic(traffic: ResidentScanoutTraffic) {
    assert_eq!(traffic.raw_plane_uploads.attempts, 0);
    assert_eq!(traffic.raw_plane_uploads.attempted_bytes, 0);
    assert_eq!(traffic.raw_plane_uploads.submitted, 0);
    assert_eq!(traffic.raw_plane_readbacks.attempts, 0);
    assert_eq!(traffic.raw_plane_readbacks.attempted_bytes, 0);
    assert_eq!(traffic.raw_plane_readbacks.submitted, 0);
    assert_eq!(traffic.did.attempts, 0, "decoded DID map upload attempted");
    assert_eq!(traffic.did.attempted_bytes, 0, "decoded DID map bytes attempted");
    assert_eq!(traffic.did.submitted, 0, "decoded DID map upload submitted");
    assert_eq!(traffic.did.submitted_bytes, 0, "decoded DID map bytes submitted");
}

pub struct TestBoard(pub Box<Rex3>);

impl Drop for TestBoard {
    fn drop(&mut self) {
        self.0.stop();
    }
}

pub fn write_reg(rex: &Rex3, offset: u32, value: u32, go: bool) {
    let addr = (REX3_BASE | offset | if go { 0x800 } else { 0 }) as u64;
    loop {
        match rex.write32(addr, value) {
            BUS_OK => return,
            BUS_BUSY => std::thread::yield_now(),
            status => panic!("REX3 register write failed: {status:#x}"),
        }
    }
}

pub fn xy(x: i32, y: i32) -> u32 {
    (((x + REX3_COORD_BIAS) as u16 as u32) << 16) | (y + REX3_COORD_BIAS) as u16 as u32
}

pub fn configure_board_display(rex: &Rex3) {
    let display = Display::new();
    *rex.vc2.lock() = display.vc2.into_inner();
    *rex.xmap0.lock() = display.xmap.into_inner();
    *rex.cmap0.lock() = display.cmap.into_inner();
    *rex.bt445.lock() = display.dac.into_inner();
    {
        let mut vc2 = rex.vc2.lock();
        vc2.regs[VC2_REG_CURSOR_Y_LOC as usize] = vc2.regs[VC2_REG_WORKING_CURSOR_Y as usize];
        vc2.dirty = true;
    }
    rex.xmap0.lock().dirty = true;
    rex.cmap0.lock().dirty = true;
    rex.bt445.lock().dirty = true;
    let mut display = rex.display.lock();
    display.screen.fb_rgb.clear();
    display.screen.fb_aux.clear();
}

pub fn enqueue_fill(rex: &Rex3, context: &Rex3Context) {
    write_reg(rex, REX3_CLIPMODE, context.clipmode, false);
    write_reg(rex, REX3_DRAWMODE1, context.drawmode1.0, false);
    write_reg(rex, REX3_WRMASK, context.wrmask, false);
    write_reg(rex, REX3_COLORRED, context.colorred, false);
    write_reg(rex, REX3_COLORGRN, context.colorgrn, false);
    write_reg(rex, REX3_COLORBLUE, context.colorblue, false);
    write_reg(rex, REX3_COLORALPHA, context.coloralpha, false);
    write_reg(rex, REX3_XYENDI, xy(58, 14), false);
    write_reg(rex, REX3_XYSTARTI, xy(40, 8), false);
    write_reg(rex, REX3_DRAWMODE0, context.drawmode0.0, true);
}

pub fn draw_reference(mut context: Rex3Context, rgb: &mut [u32], aux: &mut [u32]) {
    let fb = Framebuffers { rgb: rgb.as_mut_ptr(), aux: aux.as_mut_ptr() };
    let mode = rex3_shape::unpack(context.drawmode0.0, context.drawmode1.0, context.clipmode);
    draw_with_fb(&mut context, &fb, &mode);
}

pub fn software_frame(rex: &Rex3, rgb: &[u32], aux: &[u32]) -> Vec<u32> {
    let mut display = rex.display.lock();
    let screen = &mut display.screen;
    let did = screen.decoded_did_oracle();
    let state = screen.display_state();
    let mut src = cpu_source(&state, rgb, aux);
    src.did = &did;
    let mut sw = SwCompositor::new();
    sw.compose_pixels(&src);
    let mut pixels = Vec::with_capacity(state.width * state.height);
    for y in 0..state.height {
        pixels.extend_from_slice(&sw.pixels()[y * FB_STRIDE..y * FB_STRIDE + state.width]);
    }
    pixels
}

pub fn software_display_frame(display: &mut Display, rgb: &[u32], aux: &[u32]) -> Vec<u32> {
    let state = display.screen.display_state();
    let mut sw = SwCompositor::new();
    sw.compose_pixels(&cpu_source(&state, rgb, aux));
    let mut pixels = Vec::with_capacity(state.width * state.height);
    for y in 0..state.height {
        pixels.extend_from_slice(&sw.pixels()[y * FB_STRIDE..y * FB_STRIDE + state.width]);
    }
    pixels
}

pub struct QueuePresenter {
    pub(super) gpu: Option<Arc<Gpu>>,
    pub(super) accepts: bool,
    pub(super) outputs: Arc<Mutex<Vec<wgpu::Buffer>>>,
    pub(super) resizes: Arc<Mutex<Vec<(usize, usize)>>>,
}

pub struct CompatibilityPresenter {
    pub frames: Arc<Mutex<Vec<Vec<u32>>>>,
    pub resizes: Arc<Mutex<Vec<(usize, usize)>>>,
}

impl crate::rex3::Renderer for CompatibilityPresenter {
    fn present(&mut self, screen: &Screen, _bar: &[u32]) {
        let mut frame = Vec::with_capacity(screen.width * screen.height);
        for y in 0..screen.height {
            frame.extend_from_slice(&screen.fb_rgb[y * FB_STRIDE..y * FB_STRIDE + screen.width]);
        }
        self.frames.lock().push(frame);
    }

    fn resize(&mut self, width: usize, height: usize) {
        self.resizes.lock().push((width, height));
    }

}

impl crate::rex3::Renderer for QueuePresenter {
    fn present(&mut self, _screen: &Screen, _bar: &[u32]) {}

    fn gpu(&self) -> Option<Arc<Gpu>> { self.gpu.clone().filter(|_| self.accepts) }
    fn resize(&mut self, width: usize, height: usize) {
        self.resizes.lock().push((width, height));
    }

    fn present_gpu_frame(
        &mut self,
        frame: &wgpu::Buffer,
        width: u32,
        height: u32,
        _overlay: Option<&[u32]>,
        _stride: usize,
        _bar: &[u32],
        _unchanged: bool,
    ) {
        let gpu = self.gpu.as_ref().unwrap();
        let bytes = u64::from(width) * u64::from(height) * 4;
        let output = gpu.buffer("resident test presenter output", bytes,
            wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST);
        let mut encoder = gpu.encoder("resident test presenter");
        encoder.copy_buffer_to_buffer(frame, 0, &output, 0, bytes);
        gpu.submit(encoder);
        gpu.check().expect("resident test presenter");
        self.outputs.lock().push(output);
    }
}

pub fn assert_no_cpu_plane_access(rex: &Rex3) {
    let (rgb, aux) = unsafe { ((*rex.fb_rgb.get()).access_counts(), (*rex.fb_aux.get()).access_counts()) };
    assert_eq!((rgb.reads, rgb.writes, aux.reads, aux.writes), (0, 0, 0, 0));
}

pub fn assert_compatibility_observations(rex: &Rex3, frames: u64) {
    let status = rex.resident_status().unwrap();
    let counts = status.observations.for_reason(ObservationReason::Compatibility);
    let plane_bytes = PLANE_WORDS as u64 * 4;
    assert_eq!((counts.attempts, counts.successes), (frames, frames));
    assert_eq!((counts.attempted_transfers, counts.successful_transfers), (frames * 2, frames * 2));
    assert_eq!((counts.attempted_bytes, counts.successful_bytes), (frames * 2 * plane_bytes, frames * 2 * plane_bytes));
    assert_eq!(status.raw_plane_map_attempts, frames);
    for reason in [
        ObservationReason::HostRead, ObservationReason::Snapshot, ObservationReason::Monitor,
        ObservationReason::Recording, ObservationReason::Validation,
    ] {
        assert_eq!(*status.observations.for_reason(reason), Default::default(), "{reason:?}");
    }
}

pub fn assert_composed_captures(rex: &Rex3, display: &ResidentDisplay, attempts: u64, successes: u64) {
    let bytes = (WIDTH * HEIGHT * 4) as u64;
    let expected = super::direct::CaptureCount {
        attempts, successes, attempted_bytes: attempts * bytes, successful_bytes: successes * bytes,
    };
    assert_eq!(display.capture_count(), expected);
    assert_eq!(rex.resident_composed_captures(display.mode()), expected);
}

pub fn assert_pixels_eq(label: &str, actual: &[u32], expected: &[u32]) {
    assert_eq!(actual.len(), expected.len(), "{label} length");
    if let Some((index, (&actual, &expected))) = actual.iter().zip(expected).enumerate()
        .find(|(_, (actual, expected))| actual != expected)
    {
        panic!("{label}: pixel {index} is {actual:#010x}, expected {expected:#010x}");
    }
}

pub struct SharedTestBoard(pub Arc<Rex3>);

impl Drop for SharedTestBoard {
    fn drop(&mut self) { self.0.stop(); }
}
