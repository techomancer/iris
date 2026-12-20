//! Newport boards inside the machine and behind its front ends: a board's
//! GPU loss reaching machine control, the second head's snapshots and
//! checkpoints, the window's wgpu presenter and VNC on a resident board. The
//! board's own tests are in `iris-ng1`; these share its fixtures
//! (`iris_ng1::testing`).

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use crate::dev::ng1::rex3::frame::{ResidentDisplay, ResidentDisplayMode};
use crate::dev::ng1::rex3::{RasterMode, RasterModeKind, Rex3};
use crate::dev::ng1::testing::*;
use crate::dev::ng1::wgpu::resident::{ObservationCounters, ObservationReason, ResidentError};
use crate::gfx_display::GfxDisplay;
use crate::wgpu::{Gpu, Staging};
use crate::workstation::Workstation;
use crate::disp::FB_STRIDE;
use crate::dev::ng1::rex3::REX3_TOPSCAN;
use crate::dev::ng1::vc2::{VC2_REG_CURSOR_Y_LOC, VC2_REG_WORKING_CURSOR_Y};
use crate::traits::Device;

#[test]
fn resident_board_loss_reaches_machine_with_the_event_queue_full() {
    on_large_stack(|| {
        let mut cfg = crate::bench_runner::bench_config([16, 0, 0, 0], &crate::cpu::parts::R4400_150);
        cfg.set_graphics(Some(Default::default()));
        // This test must not load or overwrite a user's battery-backed state.
        cfg.nvram.clear();
        cfg.nveeprom.clear();
        let mut machine = Box::new(crate::machine::Machine::new(cfg));
        let rex = machine.get_rex3().expect("Newport board");
        let lost = Arc::new(AtomicUsize::new(0));
        assert!(!rex.is_running() && rex.gfifo.is_empty());
        {
            let mut raster = rex.raster.lock();
            assert_eq!(raster.kind(), RasterModeKind::Cpu);
            *raster = RasterMode::Resident(crate::dev::ng1::wgpu::resident::ResidentRaster::new(
                LossProbe(Arc::clone(&lost)),
            ));
        }
        rex.resident_frame.activate();
        let mut queued = 0;
        while machine.event_tx.try_send(crate::traits::MachineEvent::HardReset).is_ok() {
            queued += 1;
        }
        assert!(queued > 0, "the ordinary machine event queue must be full");
        rex.start();
        lost.store(1, Ordering::Release);
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !rex.resident_fatal_notified.load(Ordering::Acquire) {
            assert!(std::time::Instant::now() < deadline, "board did not send the fatal event");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let slot = machine.machine_slot();
        crate::workstation::register_fatal_controller(slot.clone(), machine.take_fatal_receiver_for_test());
        let expected = crate::traits::MachineFatal::new(
            "Newport resident GPU", ResidentError::DeviceLost("injected first loss".into()).to_string(),
        );
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        loop {
            let fault = crate::workstation::with_machine_slot(&slot, |machine| machine.fatal_fault()).unwrap();
            if fault.is_some() {
                assert_eq!(fault, Some(expected.clone()));
                break;
            }
            assert!(std::time::Instant::now() < deadline, "machine controller did not latch board failure");
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        assert!(!rex.is_running(), "the controller must stop the failed board");
        assert!(matches!(machine.event_tx.try_send(crate::traits::MachineEvent::HardReset),
            Err(std::sync::mpsc::TrySendError::Full(_))));
        assert!(machine.start_guest().unwrap_err().contains("injected first loss"));
        machine.start();
        assert!(!rex.is_running(), "a fatal machine cannot restart the board");
    });
}

#[test]
fn resident_lifecycle_machine_head1_checkpoint_round_trip() {
    const CHILD: &str = "IRIS_RESIDENT_M7_HEAD1_CHILD";
    if std::env::var_os(CHILD).is_none() {
        // Not under the working directory: a relocated target dir leaves no `target/` there.
        let path = crate::test_temp::TempPath::dir("resident-m7-head1");
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .current_dir(&*path)
            .env(CHILD, &*path)
            .env(iris_env::REX_JIT_PROFILE.name, "profile.bin")
            .args([
                "--exact", "newport_tests::resident_lifecycle_machine_head1_checkpoint_round_trip",
                "--nocapture", "--test-threads=1",
            ])
            .output().unwrap();
        assert!(output.status.success(), "head 1 child failed:\n{}\n{}",
            String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return;
    }

    let path = std::path::PathBuf::from(std::env::var_os(CHILD).unwrap());
    // The temp dir may sit behind a symlink (macOS /var), so compare resolved paths.
    assert_eq!(std::env::current_dir().unwrap().canonicalize().unwrap(), path.canonicalize().unwrap());
    assert!(path.file_name().and_then(|name| name.to_str())
        .is_some_and(|name| name.starts_with("iris-resident-m7-head1-")));
    on_large_stack(|| {
        let mut cfg = crate::bench_runner::bench_config([16, 0, 0, 0], &crate::cpu::parts::R4400_150);
        cfg.set_graphics(Some(crate::devices::BoardConfig { resolution: crate::dev::ng1::vc2_timings::NewportResolution::Res1024x768, ..Default::default() }));
        cfg.set_dual_head(true);
        // `set_dual_head` adds a default (guest-timed) board; head 1 needs the
        // same host preset as head 0, or nothing programs its VC2.
        for d in &mut cfg.devices {
            if let crate::devices::DeviceModel::Board(b) = &mut d.device {
                b.resolution = crate::dev::ng1::vc2_timings::NewportResolution::Res1024x768;
            }
        }
        cfg.nvram.clear();
        cfg.nveeprom.clear();
        cfg.monitor_port = Some(0);
        {
            let mut cpu_machine = Box::new(crate::machine::Machine::new(cfg.clone()));
            cpu_machine.save_snapshot("m7-head1").unwrap();
            let snapshot = Path::new("saves").join("m7-head1");
            assert!(snapshot.join("rex3_head1_rgb.bin").is_file());
            assert!(snapshot.join("rex3_head1_aux.bin").is_file());
            cpu_machine.stop();
        }
        let mut machine = Box::new(crate::machine::Machine::new(cfg));
        let primary = machine.get_rex3().expect("primary Newport head");
        let rex = machine.get_rex3_head1().expect("second Newport head");
        primary.start();
        rex.start();
        machine.stop();
        assert!(primary.check_resident_quiescent().is_ok());
        assert!(rex.check_resident_quiescent().is_ok());
        let primary_state = probe_state();
        {
            let mut data = primary_state.lock();
            data.rgb[0] = 0xaabb_ccdd;
            data.aux[0] = 0x1122_3344;
        }
        let state = probe_state();
        let attach = |board: &Rex3, data: &Arc<Mutex<ProbeState>>| {
            unsafe {
                (&mut *board.fb_rgb.get()).isolate().unwrap();
                (&mut *board.fb_aux.get()).isolate().unwrap();
                (&mut *board.fb_rgb.get()).reset_access_counts();
                (&mut *board.fb_aux.get()).reset_access_counts();
            }
            {
                let mut raster = board.raster.lock();
                assert_eq!(raster.kind(), RasterModeKind::Cpu);
                *raster = RasterMode::Resident(crate::dev::ng1::wgpu::resident::ResidentRaster::new(
                    Probe(Arc::clone(data)),
                ));
            }
            board.resident_frame.activate();
            (
                unsafe { (&*board.fb_rgb.get()).protect() }.unwrap(),
                unsafe { (&*board.fb_aux.get()).protect() }.unwrap(),
            )
        };
        let primary_guards = attach(&primary, &primary_state);
        let head1_guards = attach(&rex, &state);
        let visible = |board: &Rex3| {
            let vc2 = board.vc2.lock();
            crate::dev::ng1::vc2_timings::decode_vc2_visible_size(&vc2.regs, &vc2.ram)
        };
        machine.start();
        machine.stop();
        assert_eq!(visible(&primary), (1024, 768));
        assert_eq!(visible(&rex), (1024, 768));
        assert_eq!(primary_state.lock().rgb[0], 0xaabb_ccdd);
        assert_eq!(state.lock().rgb[0], 0x1234_5678);
        unsafe {
            (*primary.context.get()).colorred = 0x456789;
            (*rex.context.get()).colorred = 0x123456;
        }
        primary.vc2.lock().ram[123] = 0x4567;
        rex.vc2.lock().ram[123] = 0x1234;
        primary.start();
        rex.start();

        let checkpoint = machine.capture_live_checkpoint();
        unsafe {
            (*primary.context.get()).colorred = 0x112233;
            (*rex.context.get()).colorred = 0xabcdef;
        }
        {
            let mut data = state.lock();
            data.rgb[0] = 0;
            data.aux[0] = 0;
        }
        {
            let mut data = primary_state.lock();
            data.rgb[0] = 0;
            data.aux[0] = 0;
        }
        machine.restore_live_checkpoint(&checkpoint).unwrap();
        assert!(primary.is_running());
        assert!(rex.is_running());
        assert_eq!(unsafe { (*primary.context.get()).colorred }, 0x456789);
        assert_eq!(unsafe { (*rex.context.get()).colorred }, 0x123456);
        assert_eq!((primary.vc2.lock().ram[123], rex.vc2.lock().ram[123]), (0x4567, 0x1234));
        {
            let data = primary_state.lock();
            assert_eq!((data.rgb[0], data.aux[0]), (0xaabb_ccdd, 0x1122_3344));
            assert_eq!((data.observations, data.restores), (1, 1));
        }
        {
            let data = state.lock();
            assert_eq!((data.rgb[0], data.aux[0]), (0x1234_5678, 0x89ab_cdef));
            assert_eq!((data.observations, data.restores), (1, 1));
        }
        machine.save_snapshot("m7-head1").unwrap();
        let snapshot = Path::new("saves").join("m7-head1");
        assert!(snapshot.join("rex3_head1_rgb.bin").is_file());
        assert!(snapshot.join("rex3_head1_aux.bin").is_file());
        machine.stop();
        unsafe {
            (*primary.context.get()).colorred = 0x998877;
            (*rex.context.get()).colorred = 0xfedcba;
        }
        {
            let mut data = state.lock();
            data.rgb[0] = 0;
            data.aux[0] = 0;
        }
        {
            let mut data = primary_state.lock();
            data.rgb[0] = 0;
            data.aux[0] = 0;
        }
        machine.load_snapshot_paused("m7-head1").unwrap();
        assert_eq!(unsafe { (*primary.context.get()).colorred }, 0x456789);
        assert_eq!(unsafe { (*rex.context.get()).colorred }, 0x123456);
        assert_eq!((primary.vc2.lock().ram[123], rex.vc2.lock().ram[123]), (0x4567, 0x1234));
        {
            let data = primary_state.lock();
            assert_eq!((data.rgb[0], data.aux[0]), (0xaabb_ccdd, 0x1122_3344));
            assert_eq!((data.observations, data.restores), (2, 2));
        }
        machine.start();
        assert_eq!((primary.vc2.lock().ram[123], rex.vc2.lock().ram[123]), (0x4567, 0x1234));
        machine.stop();
        primary.apply_display_resolution(crate::dev::ng1::vc2_timings::NewportResolution::Res1280x960);
        assert_eq!(visible(&primary).1, 960);
        assert_eq!(primary_state.lock().rgb[0], 0xaabb_ccdd);
        {
            let data = state.lock();
            assert_eq!((data.rgb[0], data.aux[0]), (0x1234_5678, 0x89ab_cdef));
            assert_eq!((data.observations, data.restores), (2, 2));
        }
        let rgb_path = snapshot.join("rex3_head1_rgb.bin");
        let rgb_file = std::fs::read(&rgb_path).unwrap();
        machine.ci_restore("m7-head1").unwrap();
        std::fs::remove_file(&rgb_path).unwrap();
        machine.stop();
        unsafe { (*rex.context.get()).colorred = 0x111111; }
        {
            let mut data = state.lock();
            data.rgb[0] = 0;
            data.aux[0] = 0;
        }
        machine.ci_rollback().unwrap();
        machine.stop();
        assert_eq!(unsafe { (*rex.context.get()).colorred }, 0x123456);
        {
            let data = state.lock();
            assert_eq!((data.rgb[0], data.aux[0]), (0x1234_5678, 0x89ab_cdef));
            assert_eq!((data.observations, data.restores), (2, 4));
        }
        assert!(machine.load_snapshot_paused("m7-head1").is_err());
        std::fs::write(&rgb_path, rgb_file).unwrap();
        let state_path = snapshot.join("rex3_head1.bin");
        let state_file = std::fs::read(&state_path).unwrap();
        std::fs::remove_file(&state_path).unwrap();
        assert!(machine.load_snapshot_paused("m7-head1").is_err());
        assert_eq!(state.lock().restores, 4);
        std::fs::write(&state_path, state_file).unwrap();
        let chunks_path = snapshot.join("chunks.bin");
        let chunks_file = std::fs::read(&chunks_path).unwrap();
        let mut chunks: crate::snapshot::ChunksManifest = postcard::from_bytes(&chunks_file).unwrap();
        chunks.framebuffer_chunks = None;
        std::fs::write(&chunks_path, postcard::to_allocvec(&chunks).unwrap()).unwrap();
        assert!(machine.load_snapshot_paused("m7-head1").unwrap_err().contains("no framebuffer"));
        assert_eq!(primary_state.lock().restores, 4);
        machine.reset();
        assert_eq!(visible(&primary), (1024, 768));
        assert_eq!(visible(&rex), (1024, 768));
        assert!(primary_state.lock().rgb.iter().all(|&word| word == 0));
        assert!(state.lock().rgb.iter().all(|&word| word == 0));
        std::fs::write(&chunks_path, &chunks_file).unwrap();
        let mut chunks: crate::snapshot::ChunksManifest =
            postcard::from_bytes(&std::fs::read(&chunks_path).unwrap()).unwrap();
        chunks.framebuffer_chunks = Some((Vec::new(), Vec::new()));
        std::fs::write(&chunks_path, postcard::to_allocvec(&chunks).unwrap()).unwrap();
        let error = machine.load_snapshot_paused("m7-head1").unwrap_err();
        assert!(error.contains("resident RGB seed has 0 words"), "{error}");
        assert!(primary.start_resident_processor().is_err());
        machine.reset();
        std::fs::write(&chunks_path, chunks_file).unwrap();
        std::fs::remove_file(&rgb_path).unwrap();
        std::fs::create_dir(&rgb_path).unwrap();
        assert!(machine.save_snapshot("m7-head1").is_err());
        assert!(snapshot.join("snapshot_incomplete").exists());
        let reset_counts = (primary_state.lock().resets, state.lock().resets);
        assert!(machine.load_snapshot_paused("m7-head1").unwrap_err().contains("incomplete"));
        assert_eq!((primary_state.lock().resets, state.lock().resets), reset_counts);
        std::fs::remove_dir(&rgb_path).unwrap();
        machine.save_snapshot("m7-head1").unwrap();
        assert!(!snapshot.join("snapshot_incomplete").exists());
        machine.load_snapshot_paused("m7-head1").unwrap();

        let lost = ResidentError::DeviceLost("injected snapshot completion failure".into());
        primary_state.lock().status_error = Some(lost.clone());
        assert!(machine.save_snapshot("m7-head1").is_err());
        assert!(!snapshot.join("snapshot_incomplete").exists(), "the capture failed before the directory was touched");
        assert_eq!(primary.resident_fault(), Some(lost.clone()));
        assert_eq!(primary.start_resident_processor(), Err(lost));
        assert_no_cpu_plane_access(&primary);
        assert_no_cpu_plane_access(&rex);
        machine.stop();
        drop(machine);
        drop(head1_guards);
        drop(primary_guards);
    });
}

#[cfg(any(windows, target_os = "linux"))]
fn read_presenter_texture(board: &Rex3, gpu: &Gpu, width: u32, height: u32) -> Vec<u32> {
    let pitch = (width * 4).next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
    let size = u64::from(pitch) * u64::from(height);
    let buffer = gpu.buffer(
        "resident presenter test readback",
        size,
        wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
    );
    let renderer = board.head.renderer_slot().lock();
    let texture = renderer.as_deref().unwrap().resident_presented_texture()
        .expect("common presenter frame texture");
    let mut encoder = gpu.encoder("resident presenter test readback");
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(pitch),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
    );
    gpu.submit(encoder);
    drop(renderer);
    let bytes = Staging::default().read(gpu, &buffer, &[(0, size)])
        .expect("presenter frame texture readback");
    let mut pixels = Vec::with_capacity(width as usize * height as usize);
    for row in bytes.chunks_exact(pitch as usize) {
        pixels.extend(
            row[..width as usize * 4].chunks_exact(4)
                .map(|pixel| u32::from_le_bytes(pixel.try_into().unwrap())),
        );
    }
    assert_eq!(pixels.len(), width as usize * height as usize);
    pixels
}

#[cfg(any(windows, target_os = "linux"))]
fn run_common_presenter_window_test() {
    use winit::platform::pump_events::EventLoopExtPumpEvents;

    struct Pump;
    impl winit::application::ApplicationHandler for Pump {
        fn resumed(&mut self, _event_loop: &winit::event_loop::ActiveEventLoop) {}

        fn window_event(
            &mut self,
            _event_loop: &winit::event_loop::ActiveEventLoop,
            _window_id: winit::window::WindowId,
            _event: winit::event::WindowEvent,
        ) {}
    }

    let gpu = required_gpu();
    let (rgb, aux) = seed_planes();
    let mut expected_rgb = rgb.clone();
    let mut expected_aux = aux.clone();
    let mut rex = Box::new(Rex3::new(crate::status::MachineStatus::detached()));
    rex.fb_rgb.get_mut().copy_from_slice(&rgb);
    rex.fb_aux.get_mut().copy_from_slice(&aux);
    rex.fb_rgb.get_mut().isolate().unwrap();
    rex.fb_aux.get_mut().isolate().unwrap();
    configure_board_display(&rex);
    rex.activate_resident_gpu(Arc::clone(&gpu)).unwrap();
    rex.fb_rgb.get_mut().reset_access_counts();
    rex.fb_aux.get_mut().reset_access_counts();
    let rgb_guard = unsafe { (&*rex.fb_rgb.get()).protect() }.unwrap();
    let aux_guard = unsafe { (&*rex.fb_aux.get()).protect() }.unwrap();
    let board = SharedTestBoard(Arc::from(rex));

    let mut builder = winit::event_loop::EventLoop::builder();
    #[cfg(windows)]
    {
        use winit::platform::windows::EventLoopBuilderExtWindows;
        builder.with_any_thread(true);
    }
    #[cfg(target_os = "linux")]
    {
        use winit::platform::x11::EventLoopBuilderExtX11;
        builder.with_any_thread(true);
    }
    let mut event_loop = builder.build().expect("create common-presenter event loop");
    let gfx: Arc<dyn GfxDisplay> = board.0.clone();
    let attrs = winit::window::Window::default_attributes()
        .with_title("IRIS resident presenter gate")
        .with_inner_size(winit::dpi::PhysicalSize::new(320, 256));
    let window = crate::ui::install_test_wgpu_renderer(&gfx, &event_loop, attrs)
        .expect("install common wgpu presenter");
    let mut pump = Pump;
    event_loop.pump_app_events(Some(std::time::Duration::ZERO), &mut pump);
    assert!(board.0.head.renderer_slot().lock().as_deref().unwrap().gpu().is_some());

    board.0.start();
    let mut display = ResidentDisplay::new(&board.0, &gpu, ResidentDisplayMode::DirectWgpu)
        .expect("bind common presenter");
    let mut fill = fill_context();
    fill.drawmode0.0 |= 1 << 5;
    draw_reference(fill.clone(), &mut expected_rgb, &mut expected_aux);
    enqueue_fill(&board.0, &fill);
    let stamp = display.render(&board.0, std::time::Duration::from_secs(5), |_| {})
        .expect("present resident frame to the window");
    event_loop.pump_app_events(Some(std::time::Duration::ZERO), &mut pump);

    assert_eq!((stamp.width as usize, stamp.height as usize), (WIDTH, HEIGHT));
    assert_eq!(board.0.head.renderer_slot().lock().as_deref().unwrap().resident_presented_frames(), Some(1));
    let first = software_frame(&board.0, &expected_rgb, &expected_aux);
    assert!(first != software_frame(&board.0, &rgb, &aux), "resident fill must change the frame");
    assert_pixels_eq(
        "presenter texture after first draw",
        &read_presenter_texture(&board.0, &gpu, WIDTH as u32, HEIGHT as u32),
        &first,
    );

    let mut later = fill.clone();
    later.colorred = 0xd0 << 11;
    later.colorgrn = 0x15 << 11;
    later.colorblue = 0x41 << 11;
    draw_reference(later.clone(), &mut expected_rgb, &mut expected_aux);
    enqueue_fill(&board.0, &later);
    let next = display.render(&board.0, std::time::Duration::from_secs(5), |_| {})
        .expect("present the later resident draw");
    event_loop.pump_app_events(Some(std::time::Duration::ZERO), &mut pump);
    assert_ne!(next.position, stamp.position);
    let second = software_frame(&board.0, &expected_rgb, &expected_aux);
    assert!(second != first, "later draw must change the presented pixels");
    assert_pixels_eq(
        "presenter texture after later draw",
        &read_presenter_texture(&board.0, &gpu, WIDTH as u32, HEIGHT as u32),
        &second,
    );

    {
        let mut vc2 = board.0.vc2.lock();
        vc2.ram[0x200] = 0x8000 | (((WIDTH - 16) as u16 / 2) << 8);
        vc2.dirty = true;
    }
    let resized = display.render(&board.0, std::time::Duration::from_secs(5), |_| {})
        .expect("present the resized resident frame");
    event_loop.pump_app_events(Some(std::time::Duration::ZERO), &mut pump);
    assert_eq!((resized.width as usize, resized.height as usize), (WIDTH - 16, HEIGHT));
    assert_eq!(resized.position, next.position);
    let resized_expected = software_frame(&board.0, &expected_rgb, &expected_aux);
    assert_pixels_eq(
        "presenter texture after resize",
        &read_presenter_texture(&board.0, &gpu, resized.width, resized.height),
        &resized_expected,
    );

    assert_eq!(board.0.head.renderer_slot().lock().as_deref().unwrap().resident_presented_frames(), Some(3));
    assert_eq!(display.capture_count().attempts, 0);
    assert_no_plane_traffic(display.direct_traffic().unwrap());
    let status = board.0.resident_status().unwrap();
    assert_eq!(status.observations, ObservationCounters::default());
    assert_eq!(status.raw_plane_map_attempts, 0);
    assert_no_cpu_plane_access(&board.0);

    board.0.stop();
    drop(board.0.head.renderer_slot().lock().take());
    drop(window);
    drop(gfx);
    drop(event_loop);
    drop(aux_guard);
    drop(rgb_guard);
}

#[cfg(any(windows, target_os = "linux"))]
#[test]
#[ignore = "requires the requested conformant hardware GPU backend"]
fn resident_frame_gpu_common_presenter_pixels_without_routine_readback() {
    std::thread::Builder::new()
        .name("resident-common-presenter".into())
        .stack_size(64 * 1024 * 1024)
        .spawn(run_common_presenter_window_test)
        .expect("spawn common presenter test")
        .join()
        .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
}

#[test]
#[ignore = "requires the requested conformant hardware GPU backend"]
fn resident_frame_gpu_headless_requests_and_vnc_capture() {
    std::thread::Builder::new()
        .name("resident-frame-headless".into())
        .stack_size(64 * 1024 * 1024)
        .spawn(|| {
            use std::io::{Read, Write};
            use std::time::{Duration, Instant};

            let gpu = required_gpu();
            let (rgb, aux) = seed_planes();
            for mode in [
                ResidentDisplayMode::DirectWgpu,
                ResidentDisplayMode::ReadbackCompatibility,
            ] {
                let mut rex = Box::new(Rex3::new(crate::status::MachineStatus::detached()));
                rex.fb_rgb.get_mut().copy_from_slice(&rgb);
                rex.fb_aux.get_mut().copy_from_slice(&aux);
                rex.fb_rgb.get_mut().isolate().unwrap();
                rex.fb_aux.get_mut().isolate().unwrap();
                configure_board_display(&rex);
                rex.activate_resident_gpu(Arc::clone(&gpu)).unwrap();
                unsafe {
                    (*rex.fb_rgb.get()).reset_access_counts();
                    (*rex.fb_aux.get()).reset_access_counts();
                }
                let rgb_guard = unsafe { (&*rex.fb_rgb.get()).protect() }.unwrap();
                let aux_guard = unsafe { (&*rex.fb_aux.get()).protect() }.unwrap();
                let board = SharedTestBoard(Arc::from(rex));
                board.0.start();
                write_reg(&board.0, REX3_TOPSCAN, 1023, false);
                assert!(board.0.head.renderer_slot().lock().is_none());
                let mut headless = ResidentDisplay::new(&board.0, &gpu, mode).unwrap();
                board.0.head.set_screenshot_files(false);
                board.0.request_screenshot();
                headless
                    .render(&board.0, Duration::from_secs(10), |_| {})
                    .unwrap();
                assert!(!board.0.screenshot_pending());
                let mut screenshot = Vec::new();
                assert!(crate::gfx_display::copy_frame(&*board.0, &mut screenshot).is_some());
                assert_pixels_eq(
                    "headless screenshot",
                    &screenshot,
                    &software_frame(&board.0, &rgb, &aux),
                );

                let mut oracle = Display::new();
                oracle.screen.topscan = 1023;
                for (did, line) in [(6, DID_LINE as u16), (2, 0xffff)] {
                    for vc2 in [&board.0.vc2, &oracle.vc2] {
                        let mut vc2 = vc2.lock();
                        vc2.ram[DID_LINE] = did;
                        vc2.ram[DID_LINE + 1] = 0xffe0;
                        vc2.ram[0x300 + 3] = line;
                        vc2.dirty = true;
                    }
                    oracle.refresh();
                    board.0.request_frame();
                    headless
                        .render(&board.0, Duration::from_secs(10), |_| {})
                        .unwrap();
                    assert!(crate::gfx_display::copy_frame(
                        &*board.0,
                        &mut screenshot
                    )
                    .is_some());
                    assert_pixels_eq(
                        "headless DID history",
                        &screenshot,
                        &software_display_frame(&mut oracle, &rgb, &aux),
                    );
                }
                assert_eq!(oracle.screen.did[3 * FB_STRIDE], 6);
                if mode == ResidentDisplayMode::DirectWgpu {
                    assert!(board.0.display.lock().screen.did.iter().all(|&did| did == 0));
                }
                let expected = software_display_frame(&mut oracle, &rgb, &aux);
                drop(headless);
                board
                    .0
                    .start_resident_display(Arc::clone(&gpu), mode)
                    .unwrap();

                let mut captured = Vec::new();
                let (width, height, seq) = crate::gfx_display::fresh_frame(
                    &*board.0,
                    &mut captured,
                    Duration::from_secs(10),
                )
                .expect("headless composed frame");
                assert_eq!((width, height), (WIDTH, HEIGHT));
                assert_pixels_eq("headless composed frame", &captured, &expected);
                let initial = captured.clone();
                let cursor_y = {
                    let mut vc2 = board.0.vc2.lock();
                    vc2.regs[VC2_REG_CURSOR_Y_LOC as usize] += 7;
                    vc2.dirty = true;
                    vc2.regs[VC2_REG_CURSOR_Y_LOC as usize]
                };
                let deadline = Instant::now() + Duration::from_secs(5);
                while board.0.vc2.lock().regs[VC2_REG_WORKING_CURSOR_Y as usize] != cursor_y
                    && Instant::now() < deadline
                {
                    std::thread::sleep(Duration::from_millis(2));
                }
                assert_eq!(
                    board.0.vc2.lock().regs[VC2_REG_WORKING_CURSOR_Y as usize],
                    cursor_y
                );
                let (_, _, updated_seq) = crate::gfx_display::fresh_frame(
                    &*board.0,
                    &mut captured,
                    Duration::from_secs(10),
                )
                .expect("headless cursor refresh");
                assert!(updated_seq > seq);
                assert!(
                    captured != initial,
                    "vblank cursor changes must reach the composed frame"
                );
                {
                    let mut vc2 = oracle.vc2.lock();
                    vc2.regs[VC2_REG_WORKING_CURSOR_Y as usize] = cursor_y;
                    vc2.dirty = true;
                }
                oracle.refresh();
                assert_pixels_eq(
                    "headless cursor update",
                    &captured,
                    &software_display_frame(&mut oracle, &rgb, &aux),
                );
                let seq = updated_seq;
                std::thread::sleep(Duration::from_millis(100));
                assert_eq!(
                    board.0.head.screen().lock().frame_seq,
                    seq,
                    "headless idle must not perform an unrequested readback"
                );

                let display: Arc<dyn GfxDisplay> = board.0.clone();
                let ps2 = Arc::new(crate::dev::ps2::Ps2Controller::new(None));
                let input = Arc::new(crate::hostinput::HostInput::new(Some(display), ps2));
                let server =
                    crate::vnc::VncServer::start(input, "127.0.0.1:0", Some(30), "resident")
                        .unwrap();
                let mut stream = std::net::TcpStream::connect(server.addr()).unwrap();
                stream
                    .set_read_timeout(Some(Duration::from_secs(10)))
                    .unwrap();
                let mut version = [0; 12];
                stream.read_exact(&mut version).unwrap();
                assert_eq!(&version, b"RFB 003.008\n");
                stream.write_all(&version).unwrap();
                let mut security = [0; 2];
                stream.read_exact(&mut security).unwrap();
                assert_eq!(security, [1, 1]);
                stream.write_all(&[1]).unwrap();
                let mut security_result = [0; 4];
                stream.read_exact(&mut security_result).unwrap();
                assert_eq!(security_result, [0; 4]);
                stream.write_all(&[1]).unwrap();
                let mut init = [0; 24];
                stream.read_exact(&mut init).unwrap();
                assert_eq!(u16::from_be_bytes([init[0], init[1]]) as usize, WIDTH);
                assert_eq!(u16::from_be_bytes([init[2], init[3]]) as usize, HEIGHT);
                let name_len = u32::from_be_bytes(init[20..24].try_into().unwrap()) as usize;
                let mut name = vec![0; name_len];
                stream.read_exact(&mut name).unwrap();
                assert_eq!(&name, b"resident");

                let mut request = vec![3, 0, 0, 0, 0, 0];
                request.extend_from_slice(&(WIDTH as u16).to_be_bytes());
                request.extend_from_slice(&(HEIGHT as u16).to_be_bytes());
                stream.write_all(&request).unwrap();
                let mut update = [0; 4];
                stream.read_exact(&mut update).unwrap();
                assert_eq!(update, [0, 0, 0, 1]);
                let mut rect = [0; 12];
                stream.read_exact(&mut rect).unwrap();
                assert_eq!(&rect[..4], &[0; 4]);
                assert_eq!(u16::from_be_bytes([rect[4], rect[5]]) as usize, WIDTH);
                assert_eq!(u16::from_be_bytes([rect[6], rect[7]]) as usize, HEIGHT);
                assert_eq!(i32::from_be_bytes(rect[8..12].try_into().unwrap()), 0);
                let mut pixels = vec![0; WIDTH * HEIGHT * 4];
                stream.read_exact(&mut pixels).unwrap();
                let vnc: Vec<u32> = pixels
                    .chunks_exact(4)
                    .map(|pixel| u32::from_le_bytes(pixel.try_into().unwrap()))
                    .collect();
                let expected: Vec<u32> = captured.iter().map(|pixel| pixel & 0x00ff_ffff).collect();
                assert_pixels_eq("VNC composed frame", &vnc, &expected);
                // VNC turns capture on: frames are composed and read back
                // from then on.
                let deadline = Instant::now() + Duration::from_secs(5);
                while board.0.head.screen().lock().frame_seq <= seq && Instant::now() < deadline {
                    std::thread::sleep(Duration::from_millis(5));
                }
                assert!(
                    board.0.head.screen().lock().frame_seq > seq,
                    "VNC enabled composed capture"
                );
                drop(stream);
                let deadline = Instant::now() + Duration::from_secs(5);
                while server.clients() != 0 && Instant::now() < deadline {
                    std::thread::sleep(Duration::from_millis(10));
                }
                assert_eq!(server.clients(), 0, "VNC client must disconnect");
                drop(server);
                board.0.stop();
                let frames = board.0.head.screen().lock().frame_seq;
                let bytes = (WIDTH * HEIGHT * 4) as u64;
                assert_eq!(
                    board.0.resident_composed_captures(mode),
                    crate::dev::ng1::wgpu::direct::CaptureCount {
                        attempts: frames,
                        successes: frames,
                        attempted_bytes: frames * bytes,
                        successful_bytes: frames * bytes,
                    },
                    "worker-owned captures must remain observable after shutdown"
                );
                let status = board.0.resident_status().unwrap();
                match mode {
                    ResidentDisplayMode::DirectWgpu => {
                        assert_eq!(status.observations, ObservationCounters::default());
                        assert_eq!(status.raw_plane_map_attempts, 0);
                    }
                    ResidentDisplayMode::ReadbackCompatibility => {
                        let frames = status
                            .observations
                            .for_reason(ObservationReason::Compatibility)
                            .attempts;
                        assert!(
                            frames >= 4,
                            "manual capture, CI frames and VNC must all observe"
                        );
                        assert_compatibility_observations(&board.0, frames);
                    }
                }
                assert_no_cpu_plane_access(&board.0);
                drop(aux_guard);
                drop(rgb_guard);
            }
        })
        .expect("spawn resident headless integration")
        .join()
        .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
}
