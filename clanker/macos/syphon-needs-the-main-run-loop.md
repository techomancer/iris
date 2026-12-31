# Syphon discovery needs the main thread's run loop; a surface's first row is the bottom

Status: current (2026-12-29). `iris-syphon`, `src/dev/camera_syphon.rs`, `src/syphon_out.rs`.

- Only Syphon's base classes are vendored (`third_party/syphon`). Its Metal server loads shaders
  from its framework's bundle, which would mean shipping and signing a framework; the base classes
  hand out the IOSurface and we write it. OpenGL is not linked by it.
- Servers are announced by distributed notifications, delivered on the process's main thread only.
  A libtest process never sees a server. Use the examples: `cargo run -p iris-syphon --example
  syphon -- send|take|list` and `cargo run --features syphon --example syphon_source -- App/Server`.
- winit runs that loop. Without a window (`headless`, `--ci`) `main` calls `iris_syphon::run_loop`;
  with the main thread parked, only a client that was there before the server found it.
- Row 0 of a surface is taken as the picture's bottom, as for OpenGL applications. Checked between
  our own server and client only; not yet against another vendor's.
- A client that connects to a still picture needs one publish: the tap is called on the display's
  heartbeat too and publishes when a client is new.
- The tap runs on the refresh thread and sees only frames composed on the CPU. Newport composes on
  the window's GPU even when it draws on the CPU, so `HeadHandle::want` offers no GPU while a tap
  is set. A GPU raster (IMPACT, VPro) would need a readback.
