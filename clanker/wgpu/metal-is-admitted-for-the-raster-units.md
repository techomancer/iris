# Metal is admitted for the raster units (Apple silicon, 2026-12-22)

Status: measure, 2026-12-22, branch `apple-wgpu-display`, an Apple M1 (macOS
27.2, wgpu 30). Newport, IMPACT and VPro list `Backend::Metal` in
`gate.rs`. One Mac. PROM-level guests on all three boards; an IRIX 6.5
desktop on Newport only (below). No IMPACT or VPro IRIX run, no 3D program.

## What ran

`IRIS_TEST_GPU=require IRIS_TEST_WGPU_BACKEND=metal
IRIS_REX_RESIDENT_BACKEND=metal`, two test threads, ignored tests included:

| Suite | Result |
|---|---|
| `iris-display --lib wgpu` | 19 of 19 |
| `iris-odyssey --lib` (wgpu, fault, present, snapshot) | 25 of 25 |
| `iris-mgras --lib` (wgpu, device loss, snapshot reseed) | 21 of 21 |
| `iris-ng1 --lib` with the 31 hardware-gated tests | 84 of 84 |
| `iris --lib production_newport_wgpu_tests` | 2 of 2 |

Then each board's embedded PROM with a blank disk, standalone `iris --ci`,
`raster = "cpu"` against `raster = "wgpu"`, `screen shot` from the monitor
once the "Unable to boot" window is up: the two PNGs are byte-identical on
the Indy (Newport), the Indigo2 IP28 (Solid IMPACT) and the Octane (V12).
Newport reported `mode=direct backend=Metal no_cpu_fallback=true`, 13,401
records accepted, 0 unsupported; VPro 27,961 records in 1,192 batches, 0
rejections, 0 faults, 0 readbacks.

A visible window: standalone `iris` and the AppKit shell both show the
Newport's GPU-composed frames with no readback (`Frame::Gpu`).

## What the tests needed (not Metal's fault)

- `resident_plane_raw_pointer_faults_in_child_processes` expected SIGSEGV;
  macOS raises SIGBUS for a touch of protected memory.
- `production_dual_head_wgpu_shares_device_and_restarts_idempotently` found
  no primary Newport: see
  [a-second-head-slot-is-not-the-main-slot.md](../devices/a-second-head-slot-is-not-the-main-slot.md).
  It also asserted on `refresh_thread`, which no board has set since the
  heads share one refresh thread (`head.is_active()` now).

Ignored tests rot: these two had been wrong since late November and nothing
ran them. CI's Metal job runs the board tests now (`rust.yml`, not gating).

## IRIX 6.5 on Newport (Indy, R4400, 256 MB, interpreter + lightning)

Two copies of one installed IRIX 6.5 disk (CHD), `iris --ci`, one on each
raster, driven alike with `iris-ci` and the monitor's `key`/`ptr`:

| Step | CPU raster | Metal raster |
|---|---|---|
| power-on to `login:` | 2 min 48 s | 2 min 56 s |
| X login screen (`clogin`) | | PNG byte-identical |
| root's desktop (4Dwm, Toolchest, icons) | | `screen hash` equal |
| Showcase open | | 12 pixels differ, all in its status window's clock |
| `xterm` scrolling 11,128 lines (`timex`, twice) | 2.02 s, 1.96 s | 5.43 s, 5.14 s |

Metal ended at 7,382,758 records accepted in 3,339 batches, 0 unsupported.

So it is right, and 2D scrolling is about 2.6 times slower than the CPU
raster on this machine. Not looked into: that workload is many small
screen-to-screen copies and host writes, each a record through the upload
ring. An R4400 Indy draws its GL in software too, so it says nothing about
where a GPU raster pays (IMPACT and VPro geometry).

The guests were told `init 0` and had not printed their power-off line two
minutes later when `iris-ci quit` ended them; they were scratch copies.

## Not done

- **IMPACT and VPro under IRIX**, and any 3D program. The plan asks for a
  program per board; only Newport's desktop has run.
- **Performance beyond the one number above.** CPU-written buffers are
  `HostBuffer`s in Vulkan host memory; on Metal they are ordinary buffers
  written through the upload ring. Apple silicon has unified memory, so the
  256 MiB BAR problem that motivated host memory does not exist there, but
  the extra copy per write does, and it is the first suspect for the
  scrolling number.
- **iOS.** The simulator's GPU reports no indirect dispatch (a
  `DownlevelFlags::INDIRECT_EXECUTION` validation error at the first batch
  buffer) and 15 inter-stage variables. `Caps::below_default` now carries
  "no indirect dispatch" and `open_raster_gpu` refuses with a sentence, so
  the machine fails to start cleanly. wgpu grants indirect dispatch from
  `iOS_GPUFamily3` (A9) on, and the simulator offered 256 MiB buffers, which
  a 128 MiB VPro board fits; no device has tried.

## Running a board headless for this

`iris --ci` does not start the CPU: send the monitor `start` first, or
`screen` says "no video mode yet" for ever. The default config wants
`scsi1.raw` and `cdrom4.iso`; list one `[[devices]]` disk to drop the
defaults. `quit` from the monitor stops it.
