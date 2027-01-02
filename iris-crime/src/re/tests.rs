use super::*;
use super::texture::*;
use crate::gbe::gbe_reg::*;
use crate::gbe::*;

/// An engine on its own thread, for tests: `write32`/`write64` retry
/// while the interface buffer is full and then wait for the engine, so
/// a test sees each write carried out; `put32`/`put64` only retry.
struct TestRe(Arc<CrimeRe>);

impl TestRe {
    /// IRIS_CRIME_THREADS and IRIS_CRIME_BIN set the threads and bin size
    /// (`set_threads`).
    fn new(ram: Arc<O2Memory>) -> Self {
        let re = Arc::new(CrimeRe::new(ram));
        let threads = iris_env::CRIME_THREADS.get().map_or(DEFAULT_THREADS as usize, |n| n as usize);
        let bin = iris_env::CRIME_BIN.get().map_or(DEFAULT_BIN, |n| n as u32);
        re.set_threads(threads, bin);
        re.start(re.clone(), |r| r);
        TestRe(re)
    }
    fn put32(&self, addr: u32, val: u32) {
        while self.0.write32(addr as u64, val) == BUS_BUSY {
            std::hint::spin_loop();
        }
    }
    fn put64(&self, addr: u32, val: u64) {
        while self.0.write64(addr as u64, val) == BUS_BUSY {
            std::hint::spin_loop();
        }
    }
    fn write32(&self, addr: u32, val: u32) {
        self.put32(addr, val);
        self.0.wait_idle();
    }
    fn write64(&self, addr: u32, val: u64) {
        self.put64(addr, val);
        self.0.wait_idle();
    }
    fn reg32(&self, addr: u32) -> u32 {
        loop {
            let r = self.0.read32(addr as u64);
            if r.is_ok() {
                return r.data;
            }
            std::hint::spin_loop();
        }
    }
}

/// The engine's thread holds the engine: stop it, and the workers.
impl Drop for TestRe {
    fn drop(&mut self) {
        self.0.stop();
    }
}

impl std::ops::Deref for TestRe {
    type Target = CrimeRe;
    fn deref(&self) -> &CrimeRe {
        &self.0
    }
}

fn gbe() -> Gbe {
    let t = Arc::new(std::sync::atomic::AtomicU64::new(0));
    Gbe::new(Arc::new(move || t.load(std::sync::atomic::Ordering::Relaxed)))
}

#[test]
fn re_save_load_round_trip() {
    let ram = Arc::new(O2Memory::single(32 << 20));
    let src = TestRe::new(ram.clone());
    src.write32(0x1500_0000 + FG, 0x1234_5678);
    src.write32(0x1500_0000 + BG, 0x9abc_def0);
    src.write64(0x1500_0000 + TLB_A, 0x0123_4567_89ab_cdef);
    let v1 = src.save_state();

    let dst = CrimeRe::new(ram);
    dst.load_state(&v1).expect("load_state");
    assert_eq!(v1, dst.save_state(), "CrimeRe save_state mismatch after load_state round-trip");
}

#[test]
fn the_polls_the_prom_and_the_bsds_run_terminate() {
    let g = gbe();
    assert_eq!(g.read32(GBE_CTRLSTAT_ADDR as u64).data & 0xf, 1, "chip id 1");
    assert_ne!(g.read32(GBE_CTRLSTAT_ADDR as u64).data & (1 << 12), 0, "board revision strap");
    assert_eq!(g.read32((0x1600_0000 + CM_FIFO) as u64).data, 0);
    g.write32((0x1600_0000 + FRM_CONTROL_SHADOW) as u64, 0x00d6_0001);
    assert_eq!(g.read32((0x1600_0000 + FRM_CONTROL) as u64).data, 0x00d6_0001, "live follows shadow exactly");
    g.write32((0x1600_0000 + DOTCLOCK) as u64, 0x0010_020f);
    assert_ne!(g.read32((0x1600_0000 + DOTCLOCK) as u64).data & DOTCLOCK_RUN, 0);
    assert_eq!(g.read32((0x1600_0000 + VT_XY) as u64).data, VT_FREEZE, "frozen at reset");
    g.write32((0x1600_0000 + VT_XYMAX) as u64, 0x0042_9690);
    g.write32((0x1600_0000 + VT_XY) as u64, 0);
    // The PROM's wait for blanking: x in 1280..=1480 or y in 1024..=1044.
    let mut seen = false;
    for _ in 0..100_000 {
        let xy = g.read32((0x1600_0000 + VT_XY) as u64).data;
        let (x, y) = (xy & 0xfff, (xy >> 12) & 0xfff);
        if (1280..=1480).contains(&x) || (1024..=1044).contains(&y) {
            seen = true;
            break;
        }
    }
    assert!(seen, "the beam reaches blanking with guest time standing still");
}

const GBE_CTRLSTAT_ADDR: u32 = 0x1600_0000;

/// `tex_coord` is the exact floor of the quotient, for numerators and
/// divisors of every size and sign: its estimate is corrected in integers.
#[test]
fn texture_coordinates_divide_exactly() {
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut wide = |bits: u32| {
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let v = (next() >> 1 >> (63 - 1 - next() as u32 % bits)) as i64;
        if next() & 1 != 0 { -v } else { v }
    };
    for _ in 0..1_000_000 {
        let (num, q, scale) = (wide(42), wide(50), if wide(2) > 0 { 16 } else { 1 });
        if q == 0 {
            continue;
        }
        let n = ((num * scale) << 16) as i128;
        assert_eq!(texture::tex_coord(num, q, scale) as i128, n.div_euclid(q as i128) - (q < 0 && n.rem_euclid(q as i128) != 0) as i128, "{num:#x} * {scale} / {q:#x}");
    }
}

/// How fast the engine replays a recorded trace, for comparing changes
/// without a guest: IRIS_CRIME_SPEED=trace [IRIS_CRIME_SPEED_PASSES=n].
/// The trace is parsed first; only the register writes are timed.
#[test]
#[ignore]
fn replay_speed() {
    let Some(path) = iris_env::CRIME_SPEED.get() else { return };
    let passes = iris_env::CRIME_SPEED_PASSES.or(5) as u32;
    let writes: Vec<(u32, u64, bool)> = std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|line| {
            let mut f = line.split_whitespace();
            let (w, off, val) = (f.next().unwrap(), f.next().unwrap(), f.next().unwrap());
            (u32::from_str_radix(off, 16).unwrap(), u64::from_str_radix(val, 16).unwrap(), w == "w64")
        })
        .collect();
    let m = O2Memory::from_kits(&[128, 128]).unwrap();
    m.set_ctrl(0, 0x100);
    m.set_ctrl(2, 0x100 | 4);
    let ram = Arc::new(m);
    let re = TestRe::new(ram.clone());
    let mut best = f64::MAX;
    // IRIS_CRIME_SPEED_PROGRESS=n: print the rate every n writes, and stop
    // with the engine's state when one write waits longer than 2 s.
    let progress = iris_env::CRIME_SPEED_PROGRESS.or(0) as usize;
    let state = |re: &CrimeRe| {
        format!(
            "ib {} busy {} pool idle {} drawn {}",
            re.ib.len(),
            re.busy.load(std::sync::atomic::Ordering::Relaxed),
            re.pool.get().map_or(true, |p| p.idle()),
            re.drawn.load(std::sync::atomic::Ordering::Relaxed)
        )
    };
    for _ in 0..passes {
        let t = std::time::Instant::now();
        let mut lap = t;
        for (i, &(off, val, w64)) in writes.iter().enumerate() {
            if progress == 0 {
                if w64 {
                    re.put64(0x1500_0000 + off, val);
                } else {
                    re.put32(0x1500_0000 + off, val as u32);
                }
                continue;
            }
            let since = std::time::Instant::now();
            while (if w64 { re.0.write64((0x1500_0000 + off) as u64, val) } else { re.0.write32((0x1500_0000 + off) as u64, val as u32) }) == BUS_BUSY {
                if since.elapsed().as_secs() >= 2 {
                    let around: Vec<String> = writes[i.saturating_sub(8)..i + 1].iter().map(|&(o, v, w)| format!("{} {o:05x} {v:x}", if w { "w64" } else { "w32" })).collect();
                    panic!("write {i} waited 2 s: {}\nlast writes:\n{}", state(&re), around.join("\n"));
                }
                std::hint::spin_loop();
            }
            if (i + 1) % progress == 0 {
                let now = std::time::Instant::now();
                eprintln!("{:>9} writes {:7.2} s (+{:.3} s) {}", i + 1, (now - t).as_secs_f64(), (now - lap).as_secs_f64(), state(&re));
                lap = now;
            }
        }
        re.wait_idle();
        best = best.min(t.elapsed().as_secs_f64());
    }
    eprintln!("render-state versions: {} for {} primitives", re.state_versions() / passes as u64, re.drawn.load(std::sync::atomic::Ordering::Relaxed) / passes as u64);
    let drawn = re.drawn.load(std::sync::atomic::Ordering::Relaxed) / passes as u64;
    // A hash of all of memory, to check a change draws exactly the same.
    let hash = {
        use std::hash::{Hash, Hasher};
        let m = &*ram;
        let mut h = std::collections::hash_map::DefaultHasher::new();
        m.raw(0, m.len()).hash(&mut h);
        h.finish()
    };
    {
        eprintln!("{}", super::jit::report());
        // IRIS_CRIME_SPEED_KEYS=file: the kernels' keys, for tools/gen_crm_kernels.py.
        if let Some(path) = iris_env::CRIME_SPEED_KEYS.get() {
            let keys = super::jit::store().keys();
            std::fs::write(path, keys.iter().map(|k| format!("{k}\n")).collect::<String>()).unwrap();
            eprintln!("{} keys in {path}", keys.len());
        }
    }
    eprintln!("replay_speed: {} writes, {drawn} primitives, best of {passes}: {:.3} s ({:.0} ns/write), memory {hash:016x}", writes.len(), best, best * 1e9 / writes.len() as f64);
}

/// Replay a recorded register trace (`re rec`) into a fresh RE and save what TLB A shows
/// at 32 bpp as a PNG: IRIS_CRIME_REPLAY=trace IRIS_CRIME_REPLAY_PNG=out.png.
/// CPU writes to the frame buffer are not in the trace, so only drawing
/// shows.
#[test]
#[ignore]
fn replay_a_recorded_trace() {
    let Some(path) = iris_env::CRIME_REPLAY.get() else { return };
    // IRIS_CRIME_GOURAUD="frac,vertex": gradient fraction bits and reference
    // vertex.
    if let Some((f, v)) = iris_env::CRIME_GOURAUD.get().and_then(|s| s.split_once(',')) {
        GOURAUD.store(f.parse::<u32>().unwrap() << 8 | v.parse::<u32>().unwrap(), std::sync::atomic::Ordering::Relaxed);
    }
    let out = iris_env::CRIME_REPLAY_PNG.get().unwrap_or("replay.png");
    // 256 MB as two 128 MB banks, placed the way the PROM places them.
    let m = O2Memory::from_kits(&[128, 128]).unwrap();
    m.set_ctrl(0, 0x100);
    m.set_ctrl(2, 0x100 | 4);
    // IRIS_CRIME_REPLAY_PRELOAD="0849:tex-0849.bin,...": 64 KB tiles (by tile
    // number) to fill first, for what the CPU wrote that a register
    // trace cannot hold (textures).
    // The kernel's MTE page clears in the trace zero pages the CPU later
    // refilled, so the tiles are put back every couple of thousand writes.
    let preload: Vec<(usize, Vec<u8>)> = iris_env::CRIME_REPLAY_PRELOAD
        .get()
        .unwrap_or_default()
        .split(',')
        .filter(|s| !s.is_empty())
        .map(|spec| {
            let (tile, file) = spec.split_once(':').unwrap();
            (m.dma_offset(u32::from_str_radix(tile, 16).unwrap() << 16).unwrap(), std::fs::read(file).unwrap())
        })
        .collect();
    let ram = Arc::new(m);
    let re = TestRe::new(ram.clone());
    // IRIS_CRIME_REPLAY_PRELOAD_EVERY=N: put the tiles back every N writes
    // (2000 by default; a large trace with many tiles wants fewer).
    let every = iris_env::CRIME_REPLAY_PRELOAD_EVERY.or(2000) as usize;
    for (n, line) in std::fs::read_to_string(path).unwrap().lines().enumerate() {
        if n % every == 0 {
            re.wait_idle();
            let m = &*ram;
            for (o, data) in &preload {
                m.write(*o, data);
            }
        }
        let mut f = line.split_whitespace();
        let (w, off, val) = (f.next().unwrap(), f.next().unwrap(), f.next().unwrap());
        let (off, val) = (u32::from_str_radix(off, 16).unwrap(), u64::from_str_radix(val, 16).unwrap());
        if w == "w64" {
            re.put64(0x1500_0000 + off, val);
        } else {
            re.put32(0x1500_0000 + off, val as u32);
        }
    }
    re.wait_idle();
    let r = re.regs.lock().unwrap().clone();
    let mut mem = ram.window();
    mem.begin();
    let (w, h) = (1280u32, 1024u32);
    let mut rgba = vec![0u8; (w * h * 4) as usize];
    // IRIS_CRIME_REPLAY_BUF=1 or 2: an 8-bit buffer through TLB B or C (the
    // overlay is C) instead, each index as its own grey.
    let low = iris_env::CRIME_REPLAY_LOW.on();
    let half = iris_env::CRIME_REPLAY_HALF.get().map(|h| if h == "hi" { 0usize } else { 2 });
    let eight: u32 = iris_env::CRIME_REPLAY_BUF.or(0) as u32;
    for y in 0..h {
        for x in 0..w {
            let i = ((y * w + x) * 4) as usize;
            if eight != 0 {
                if let Some(o) = CrimeRe::locate(&r, &mem, Buf { tlb: TLB_A + 0x200 * eight, bd: 1 }, x, y) {
                    let v = mem[o].wrapping_mul(85);
                    rgba[i..i + 4].copy_from_slice(&[v, v, v, 255]);
                }
            } else if let Some(o) = CrimeRe::locate(&r, &mem, Buf { tlb: TLB_A, bd: 4 }, x, y) {
                rgba[i..i + 3].copy_from_slice(&mem.bytes(o, (o + 3) - (o)));
                rgba[i + 3] = 255;
                // IRIS_CRIME_REPLAY_LOW=1: the low byte (an 8-bit window's index) as grey.
                if low {
                    rgba[i..i + 3].copy_from_slice(&[mem[o + 3]; 3]);
                }
                // IRIS_CRIME_REPLAY_HALF=lo or hi: a double-pix window's A1R5G5B5 half.
                if let Some(off) = half {
                    let p = u16::from_be_bytes([mem[o + off], mem[o + off + 1]]) as u32;
                    let e = |v: u32| ((v << 3) | (v >> 2)) as u8;
                    rgba[i..i + 3].copy_from_slice(&[e((p >> 10) & 31), e((p >> 5) & 31), e(p & 31)]);
                }
            }
        }
    }
    crate::disp::write_png(std::path::Path::new(&out), w, h, png::ColorType::Rgba, &rgba).unwrap();
    // IRIS_CRIME_REPLAY_PX="x,y x,y": the raw 32-bit words there.
    for xy in iris_env::CRIME_REPLAY_PX.get().unwrap_or_default().split_whitespace() {

        let (x, y) = xy.split_once(',').unwrap();
        let (x, y) = (x.parse::<u32>().unwrap(), y.parse::<u32>().unwrap());
        if let Some(o) = CrimeRe::locate(&r, &mem, Buf { tlb: TLB_A, bd: 4 }, x, y) {
            eprintln!("replay px {x},{y} = {:02x}{:02x}{:02x}{:02x}", mem[o], mem[o + 1], mem[o + 2], mem[o + 3]);
        }
    }
}

/// 4Dwm's minimized-window icon: an 8-bit pixmap in linear B copied to
/// the 8-bit root window (32-bit words, index in the low byte), with
/// the registers IRIX used.
#[test]
fn an_8bit_pixmap_copies_out_of_linear_b_into_the_root_window() {
    let ram = Arc::new(O2Memory::single(32 << 20));
    let re = TestRe::new(ram.clone());
    let base = 0x1500_0000;
    // Screen: TLB A entry 0 at 0x0100_0000. Pixmap page at 0x0050_0000.
    re.write64(base + TLB_A, (0x8000u64 | 0x100) << 48);
    let src = 0x1038_fb60u32;
    let page = 0x0050_0000u32;
    let idx = (src >> 12) & 31;
    re.write64(base + TLB_LINEAR_A + 0x80 + 8 * (idx / 2), if idx & 1 == 1 { 0x8000_0000 | (page >> 12) as u64 } else { (0x8000_0000 | (page >> 12) as u64) << 32 });
    for i in 0..88u32 {
        ram.write((page | (src & 0xfff)) as usize + i as usize, &[0x21]);
    }
    re.write32(base + BUFMODE_SRC, 0x1400);
    re.write32(base + BUFMODE_DST, 0x8000_0200);
    re.write32(base + DRAWMODE, 0x0020_0208);
    re.write32(base + LOGIC_OP, 3);
    re.write32(base + PRIMITIVE, 0x0302_0000);
    re.write32(base + VERTEX_0, (10 << 16) | 0);
    re.write32(base + VERTEX_1, (20 << 16) | 0);
    re.write32(base + XFER_STEP_X, 1);
    re.write32(base + XFER_STEP_ROW, 4);
    re.write32(base + (XFER_SRC | 0x800), src);
    let m = &*ram;
    // Pixel (10, 0): word 10 of the first tile row.
    assert_eq!(&m.bytes(0x0100_0000 + 40, (0x0100_0000 + 44) - (0x0100_0000 + 40)), &[0, 0, 0, 0x21]);
}

/// NetBSD's Render text: an 8-bit glyph mask in linear B blended onto a
/// 32-bit RGBA window with ZERO, ONE_MINUS_SRC_ALPHA (black text), and
/// a 32-bit coloured one with SRC_ALPHA, ONE_MINUS_SRC_ALPHA, with the
/// registers its crime driver used.
#[test]
fn transfers_blend_onto_the_screen() {
    let ram = Arc::new(O2Memory::single(32 << 20));
    let re = TestRe::new(ram.clone());
    let base = 0x1500_0000;
    re.write64(base + TLB_A, (0x8000u64 | 0x100) << 48);
    let src = 0x1038_f000u32;
    let page = 0x0050_0000u32;
    let idx = (src >> 12) & 31;
    re.write64(base + TLB_LINEAR_A + 0x80 + 8 * (idx / 2), if idx & 1 == 1 { 0x8000_0000 | (page >> 12) as u64 } else { (0x8000_0000 | (page >> 12) as u64) << 32 });
    let screen = 0x0100_0000 + 10 * 4;
    let xfer = |smode: u32, func: u32, step: u32, data: &[u8]| {
        ram.write(screen, &[0xff; 12]);
        ram.write(page as usize, data);
        re.write32(base + BUFMODE_SRC, smode);
        re.write32(base + BUFMODE_DST, 0x228);
        re.write32(base + BLEND_CONST, 0);
        re.write32(base + BLEND_FUNC, func);
        re.write32(base + DRAWMODE, 0x0020_0478);
        re.write32(base + PRIMITIVE, 0x0302_0000);
        re.write32(base + VERTEX_0, 10 << 16);
        re.write32(base + VERTEX_1, 12 << 16);
        re.write32(base + XFER_STEP_X, step);
        re.write32(base + XFER_STEP_ROW, 0);
        re.write32(base + (XFER_SRC | 0x800), src);
        ram.bytes(screen, 12)
    };
    // Alpha 0, half and whole: white, grey and black.
    assert_eq!(xfer(0x1428, 0x05, 1, &[0, 0x80, 0xff]), [255, 255, 255, 255, 127, 127, 127, 127, 0, 0, 0, 0]);
    // Red at alpha 0, half and whole.
    let red = [0xff, 0, 0, 0, 0xff, 0, 0, 0x80, 0xff, 0, 0, 0xff];
    assert_eq!(xfer(0x1628, 0x45, 4, &red), [255, 255, 255, 255, 255, 127, 127, 191, 255, 0, 0, 255]);
}

/// The subtile layout is the 16-bit one perfly's maps were solved with,
/// and places 32-bit texels as o2gltest's self-describing RGBA8 map
/// showed (index bits x0 y0 y1 x1 x2 x3 x4 y4 y5 y2 y3 x5).
#[test]
fn texels_sit_in_the_subtile_layout() {
    for v in 0..128u32 {
        for u in 0..256u32 {
            let idx = (u & 3) | (v & 3) << 2 | ((u >> 2) & 15) << 4 | ((v >> 4) & 3) << 8 | ((v >> 2) & 3) << 10
                | ((u >> 6) & 1) << 12 | ((u >> 7) & 1) << 13 | ((v >> 6) & 1) << 14;
            assert_eq!(subtile_offset(u * 2, v), idx * 2, "16-bit ({u}, {v})");
        }
    }
    // Past one tile: Quake 2's 256 x 256 RGBA8 map uses entries 80, 81,
    // 84, 85 from 80; its 16-bit one 80 and 84.
    assert_eq!([(0, 0), (1023, 0), (0, 255), (1023, 255)].map(|(bx, y)| subtile_step(bx, y, 4)), [0, 1, 4, 5]);
    assert_eq!([(0, 0), (511, 255)].map(|(bx, y)| subtile_step(bx, y, 4)), [0, 4]);
    let bit = |v: u32, b: u32| (v >> b) & 1;
    for y in 0..64u32 {
        for x in 0..64u32 {
            let idx = bit(x, 0) | bit(y, 0) << 1 | bit(y, 1) << 2 | bit(x, 1) << 3 | bit(x, 2) << 4 | bit(x, 3) << 5
                | bit(x, 4) << 6 | bit(y, 4) << 7 | bit(y, 5) << 8 | bit(y, 2) << 9 | bit(y, 3) << 10 | bit(x, 5) << 11;
            assert_eq!(subtile_offset(x * 4, y), idx * 4, "32-bit ({x}, {y})");
        }
    }
}

/// A 64 x 64 mipmapped RGBA8 map, each level a solid colour where
/// o2gltest's was: drawn at 32 and 16 pixels wide it shows levels 1
/// and 2 (NEAREST_MIPMAP_NEAREST), at 128 the base magnified.
#[test]
fn mip_levels_come_from_their_places() {
    let ram = Arc::new(O2Memory::single(32 << 20));
    let re = TestRe::new(ram.clone());
    let base = 0x1500_0000;
    re.write64(base + TLB_A, (0x8000u64 | 0x100) << 48);
    // Texture TLB entries 92 and 93 -> tiles 0x60 and 0x61.
    re.write64(base + TLB_TEX + 8 * 23, (0x8060u64 << 48) | (0x8061u64 << 32));
    let cols: [[u8; 4]; 3] = [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]];
    {
        let m = &*ram;
        for (level, (tile, off)) in [(0x60usize, 0usize), (0x61, 0x8000), (0x60, 0xc000)].into_iter().enumerate() {
            let n = 64u32 >> level;
            for y in 0..n {
                for x in 0..n {
                    m.write((tile << 16) + off + subtile_offset(x * 4, y) as usize, &cols[level]);
                }
            }
        }
    }
    // Tiled, RGBA, 32-bit, base level 4, 6 below it,
    // NEAREST_MIPMAP_NEAREST, REPEAT, REPLACE.
    re.write32(base + TEX_MODE, 0x0129_1917);
    re.write64(base + TEX_FORMAT, 0x0000_4466_03ff_03ff);
    re.write32(base + BUFMODE_DST, 0x220);
    re.write32(base + PRIMITIVE, 0x0200_0000);
    let gl = |c: u32| 0x4800_0000 | (c * 64);
    // A right triangle `n` pixels on a side at (0, 0) whose s runs 0..1
    // across it (1.14), so the level of detail is log2(64 / n).
    let tri = |n: u32| {
        re.write32(base + DRAWMODE, 0x0040_8078);
        re.write64(base + TRI_V0, (gl(0) as u64) << 32 | gl(0) as u64);
        re.write64(base + TRI_V0 + 8, (gl(n) as u64) << 32 | gl(0) as u64);
        re.write64(base + TRI_V0 + 16, (gl(0) as u64) << 32 | gl(n) as u64);
        re.write64(base + TEX_SQ0, 0);
        re.write64(base + TEX_TQ0, 0);
        re.write32(base + TEX_Q0, 1 << 12);
        let step = ((16384 / n) as u64) << 12;
        re.write64(base + TEX_DSQDX, step);
        re.write64(base + TEX_DSQDY, 0);
        re.write64(base + TEX_DTQDX, 0);
        re.write64(base + TEX_DTQDY, step);
        re.write32(base + TEX_DQDX, 0);
        re.write32(base + (TEX_DQDY | 0x800), 0);
    };
    let px = |ram: &Arc<O2Memory>| ram.bytes(0x0100_0000 + 512 + 4, 3);
    tri(128);
    assert_eq!(px(&ram), &[255, 0, 0]);
    tri(32);
    assert_eq!(px(&ram), &[0, 255, 0]);
    tri(16);
    assert_eq!(px(&ram), &[0, 0, 255]);
}

/// With texture entries 92 and 93 both valid, a 32 x 32 map is still
/// read from 0x8000 into 93, its size's place, not from the first valid
/// entry: Quake 3's 32 x 32 HUD digits were missing.
#[test]
fn a_small_map_is_found_whichever_entries_are_valid() {
    let ram = Arc::new(O2Memory::single(32 << 20));
    let re = TestRe::new(ram.clone());
    let base = 0x1500_0000;
    re.write64(base + TLB_A, (0x8000u64 | 0x100) << 48);
    re.write64(base + TLB_TEX + 8 * 23, (0x8060u64 << 48) | (0x8061u64 << 32));
    {
        let m = &*ram;
        for y in 0..32 {
            for x in 0..32 {
                m.write((0x61 << 16) + 0x8000 + subtile_offset(x * 4, y) as usize, &[30, 160, 90, 255]);
            }
        }
    }
    // Tiled, RGBA, 32-bit, level 5 of a full pyramid, NEAREST, REPLACE.
    re.write32(base + TEX_MODE, 0x0129_5417);
    re.write64(base + TEX_FORMAT, 0x0000_5555_01ff_01ff);
    re.write32(base + BUFMODE_DST, 0x220);
    re.write32(base + PRIMITIVE, 0x0200_0000);
    let gl = |c: u32| 0x4800_0000 | (c * 64);
    re.write32(base + DRAWMODE, 0x0040_8078);
    re.write64(base + TRI_V0, (gl(0) as u64) << 32 | gl(0) as u64);
    re.write64(base + TRI_V0 + 8, (gl(32) as u64) << 32 | gl(0) as u64);
    re.write64(base + TRI_V0 + 16, (gl(0) as u64) << 32 | gl(32) as u64);
    re.write64(base + TEX_SQ0, 16384 << 12);
    re.write64(base + TEX_TQ0, 16384 << 12);
    re.write32(base + TEX_Q0, 1 << 12);
    re.write64(base + TEX_DSQDX, 512 << 12);
    re.write64(base + TEX_DSQDY, 0);
    re.write64(base + TEX_DTQDX, 0);
    re.write64(base + TEX_DTQDY, 512 << 12);
    re.write32(base + TEX_DQDX, 0);
    re.write32(base + (TEX_DQDY | 0x800), 0);
    assert_eq!(ram.bytes(0x0100_0000 + 512 + 4, 3), &[30, 160, 90]);
}

/// A map smaller than 64 x 64 without mip levels is read from where its
/// size's level sits in its tile, not from the tile's start: a 16 x 16
/// RGBA8 map in entry 92 at 0xc000, with the registers IRIX's GL wrote
/// for one (textest, 2026-10-21). Read from offset 0, it drew black.
#[test]
fn a_small_map_is_read_from_its_place_in_the_tile() {
    let ram = Arc::new(O2Memory::single(32 << 20));
    let re = TestRe::new(ram.clone());
    let base = 0x1500_0000;
    re.write64(base + TLB_A, (0x8000u64 | 0x100) << 48);
    re.write64(base + TLB_TEX + 8 * 23, 0x8060u64 << 48);
    {
        let m = &*ram;
        for y in 0..16 {
            for x in 0..16 {
                m.write((0x60 << 16) + 0xc000 + subtile_offset(x * 4, y) as usize, &[200, 100, 50, 255]);
            }
        }
    }
    // Tiled, RGBA, 32-bit, level 6 of a full pyramid, NEAREST, REPLACE.
    re.write32(base + TEX_MODE, 0x0129_9017);
    re.write64(base + TEX_FORMAT, 0x0000_6644_00ff_00ff);
    re.write32(base + BUFMODE_DST, 0x220);
    re.write32(base + PRIMITIVE, 0x0200_0000);
    let gl = |c: u32| 0x4800_0000 | (c * 64);
    re.write32(base + DRAWMODE, 0x0040_8078);
    re.write64(base + TRI_V0, (gl(0) as u64) << 32 | gl(0) as u64);
    re.write64(base + TRI_V0 + 8, (gl(16) as u64) << 32 | gl(0) as u64);
    re.write64(base + TRI_V0 + 16, (gl(0) as u64) << 32 | gl(16) as u64);
    re.write64(base + TEX_SQ0, 16384 << 12);
    re.write64(base + TEX_TQ0, 16384 << 12);
    re.write32(base + TEX_Q0, 1 << 12);
    re.write64(base + TEX_DSQDX, 1024 << 12);
    re.write64(base + TEX_DSQDY, 0);
    re.write64(base + TEX_DTQDX, 0);
    re.write64(base + TEX_DTQDY, 1024 << 12);
    re.write32(base + TEX_DQDX, 0);
    re.write32(base + (TEX_DQDY | 0x800), 0);
    assert_eq!(ram.bytes(0x0100_0000 + 512 + 4, 3), &[200, 100, 50]);
}

/// With Texture.mode bit 24 clear the map is not subtiled: its rows are
/// plain 512-byte tile rows, as a drawable's are (issue 951: a DM
/// pbuffer textured in place came out in scrambled 32 x 64 blocks). The
/// same map loaded with GLCRMTEXUSEONCE draws identically on a real O2.
#[test]
fn an_unsubtiled_map_is_read_row_by_row() {
    let ram = Arc::new(O2Memory::single(32 << 20));
    let re = TestRe::new(ram.clone());
    let base = 0x1500_0000;
    re.write64(base + TLB_A, (0x8000u64 | 0x100) << 48);
    re.write64(base + TLB_TEX + 8 * 23, 0x8060u64 << 48);
    let texel = |x: u32, y: u32| [x as u8 * 13, y as u8 * 11, 7, 255];
    {
        let m = &*ram;
        for y in 0..16 {
            for x in 0..16 {
                m.write((0x60 << 16) + 0xc000 + (y * 512 + x * 4) as usize, &texel(x, y));
            }
        }
    }
    // As a_small_map_is_read_from_its_place_in_the_tile, bit 24 clear.
    re.write32(base + TEX_MODE, 0x0029_9017);
    re.write64(base + TEX_FORMAT, 0x0000_6644_00ff_00ff);
    re.write32(base + BUFMODE_DST, 0x220);
    re.write32(base + PRIMITIVE, 0x0200_0000);
    let gl = |c: u32| 0x4800_0000 | (c * 64);
    re.write32(base + DRAWMODE, 0x0040_8078);
    re.write64(base + TRI_V0, (gl(0) as u64) << 32 | gl(0) as u64);
    re.write64(base + TRI_V0 + 8, (gl(16) as u64) << 32 | gl(0) as u64);
    re.write64(base + TRI_V0 + 16, (gl(0) as u64) << 32 | gl(16) as u64);
    re.write64(base + TEX_SQ0, 16384 << 12);
    re.write64(base + TEX_TQ0, 16384 << 12);
    re.write32(base + TEX_Q0, 1 << 12);
    re.write64(base + TEX_DSQDX, 1024 << 12);
    re.write64(base + TEX_DSQDY, 0);
    re.write64(base + TEX_DTQDX, 0);
    re.write64(base + TEX_DTQDY, 1024 << 12);
    re.write32(base + TEX_DQDX, 0);
    re.write32(base + (TEX_DQDY | 0x800), 0);
    // Each drawn row is one texel row, in order across (this set-up's
    // first drawn row and column, 0, take the edge; the triangle covers
    // x + y < 16; t lands exactly on each row, which nearest takes). Read
    // as subtiles, a row would hop between texel rows every two texels.
    let at = |x: u32, y: u32| ram.bytes(0x0100_0000 + (y * 512 + x * 4) as usize, 3);
    for y in 1..14u32 {
        for x in 1..14 - y {
            assert_eq!(at(x, y), &texel(x, y)[..3], "({x}, {y})");
        }
    }
}

/// Ordered dithering to 5 bits: exact steps stay exact, and a value
/// between two steps comes out as a mix of both over a 4 x 4 cell, in
/// proportion (12 of 8.5 levels up from 96: 4/8 of the cell at 13).
#[test]
fn sixteen_bit_texels_follow_their_type() {
    // RGBA4: R in the top nibble (GLQuake's world and status bar).
    assert_eq!(texel16(4, 0xf84c), [255, 136, 68, 204]);
    // LUMINANCE_ALPHA: L high, A low; the lone ones where LA8 has them.
    assert_eq!(texel16(8, 0x8040), [128, 128, 128, 64]);
    assert_eq!(texel16(7, 0x8040), [128, 128, 128, 255]);
    assert_eq!(texel16(6, 0x8040), [128; 4]);
    assert_eq!(texel16(5, 0x8040), [255, 255, 255, 64]);
    // RGB and RGBA: A1R5G5B5.
    assert_eq!(texel16(2, 0xfc00), [255, 0, 0, 255]);
    assert_eq!(texel16(1, 0x001f), [0, 0, 255, 0]);
}

/// The registers a double-pix GL window draws with: the low half of each
/// word, dithering on, tile 0x100 through entry 0 of TLB A.
fn doublepix_window(re: &TestRe, dm: u32) -> u32 {
    let base = 0x1500_0000;
    re.write64(base + TLB_A, 0x8100u64 << 48);
    re.write32(base + BUFMODE_DST, 0x226);
    re.write32(base + DRAWMODE, dm);
    base
}

/// Every fragment is dithered, not only a triangle's: a flat rectangle of
/// an off-grid colour comes out mixed, and an on-grid one stays flat.
#[test]
fn dithering_reaches_rectangles_and_lines() {
    let ram = Arc::new(O2Memory::single(32 << 20));
    let re = TestRe::new(ram.clone());
    let base = doublepix_window(&re, 0x0040_0178);
    let gl = |c: u32| 0x4800_0000 | (c * 64);
    let rect = |fg: u32| {
        re.write32(base + PRIMITIVE, 0x0302_0000);
        re.write32(base + FG, fg);
        re.write64(base + TRI_V0, (gl(0) as u64) << 32 | gl(0) as u64);
        re.write64(base + (TRI_V0 + 8) + 0x800, (gl(3) as u64) << 32 | gl(3) as u64);
    };
    let reds = |n: usize| -> Vec<u32> {
        (0..n).map(|i| {
            let p = ram.bytes(0x0100_0000 + i * 512 + 2, 16);
            (0..4).map(|k| ((p[4 * k] as u32) >> 2) & 31).collect::<Vec<_>>()
        }).flatten().collect()
    };
    // 84 (+ 1/2, a flat colour) is 10.27 5-bit steps: a quarter of the
    // cell steps up (`dither_to`).
    rect(0x5400_00ff);
    let cell = reds(4);
    assert_eq!(cell.iter().filter(|&&c| c == 11).count(), 4, "{cell:?}");
    assert_eq!(cell.iter().filter(|&&c| c == 10).count(), 12, "{cell:?}");
    rect(0x5200_00ff); // 82 is 10.03 steps: on the grid
    assert_eq!(reds(4), vec![10; 16]);
    // A flat GL line of an off-grid colour through the same window.
    re.write32(base + DRAWMODE, 0x0040_0178);
    re.write32(base + FG, 0x5400_00ff);
    re.write32(base + PRIMITIVE, 0x0100_0000);
    re.write64(base + TRI_V0, (gl(0) as u64) << 32 | gl(8) as u64);
    re.write64(base + (TRI_V0 + 8) + 0x800, (gl(3) as u64) << 32 | gl(8) as u64);
    let row: Vec<u32> = (0..4).map(|k| (ram.bytes(0x0100_0000 + 8 * 512 + 2 + 4 * k, 1)[0] as u32 >> 2) & 31).collect();
    assert_eq!(row, [10, 10, 10, 11]);
}

#[test]
fn trace_decodes_a_primitive_with_the_registers_it_runs_with() {
    let mut r = vec![0u32; RE_WORDS];
    let set = |r: &mut Vec<u32>, off: u32, v: u32| r[(off / 4) as usize] = v;
    set(&mut r, DRAWMODE, 0x0041_0578);
    set(&mut r, BUFMODE_DST, 0x226);
    set(&mut r, PRIMITIVE, 0x0203_0000);
    set(&mut r, SHADE_R, 0x0005_1ffa);
    set(&mut r, TRI_V0, 0x4804_1620);
    let t = crate::trace::decode_prim(&r);
    assert!(t.starts_with("TRI edge 3 (4184.500, "), "{t}");
    assert!(t.contains("[GL SHADE BLEND DITHER LANES=f]"), "{t}");
    assert!(t.contains("dst [tlbA 4B RGBA 16 doublepix lo]"), "{t}");
    assert!(t.contains("shade 81.999"), "{t}");
}

/// The real O2's dither (`dither_to`): for each screen position the
/// first green (c + 1/4, shaded quads into a 5,5,5 window) that reaches
/// 5-bit level 1, as measured; and the 3,3,2 clear of (255, 128, 191),
/// G on levels 3/4 in a checkerboard, B on level 3 in 4 pixels.
#[test]
fn dithering_matches_the_real_o2() {
    let first = [[8, 4, 6, 2], [3, 7, 1, 5], [6, 2, 8, 4], [1, 5, 3, 7]];
    for y in 0..4 {
        for x in 0..4 {
            let c = (0..16).find(|&c| CrimeRe::dither_to(c * 16 + 4, 5, x, y) >= 1).unwrap();
            assert_eq!(c, first[y as usize][x as usize], "({x}, {y})");
        }
    }
    let g = |x: i32, y: i32| CrimeRe::dither_to(128 * 16 + 8, 3, x, y);
    assert_eq!((0..4).map(|x| g(x, 0)).collect::<Vec<_>>(), [3, 4, 3, 4]);
    assert_eq!((0..4).map(|x| g(x, 1)).collect::<Vec<_>>(), [4, 3, 4, 3]);
    let b3 = (0..16).filter(|&i| CrimeRe::dither_to(191 * 16 + 8, 2, i % 4, i / 4) == 3).count();
    assert_eq!(b3, 4);
    assert!((0..16).all(|i| CrimeRe::dither5(255, i % 4, i / 4) == 31 && CrimeRe::dither5(0, i % 4, i / 4) == 0));
}

#[test]
fn blending_follows_the_blend_register() {
    let (s, d) = ([200, 100, 0, 128], [0, 100, 200, 255]);
    // ADD, SRC_ALPHA, ONE_MINUS_SRC_ALPHA: IRIX's 0x45.
    assert_eq!(CrimeRe::blend(0x45, 0, s, d), [100, 100, 100, 191]);
    // ADD, ONE, ONE saturates.
    assert_eq!(CrimeRe::blend(0x11, 0, s, d), [200, 200, 200, 255]);
    // MIN and MAX ignore the factors.
    assert_eq!(CrimeRe::blend(0x100, 0, s, d), [0, 100, 0, 128]);
    assert_eq!(CrimeRe::blend(0x200, 0, s, d), [200, 100, 200, 255]);
    // REVERSE_SUBTRACT, ONE, ONE: d - s.
    assert_eq!(CrimeRe::blend(0x411, 0, s, d), [0, 0, 200, 127]);
    // CONSTANT_COLOR, ZERO.
    assert_eq!(CrimeRe::blend(0x080, 0x8040_2000, [255; 4], d), [128, 64, 32, 0]);
}

/// A smooth GL triangle with blending 0x45 into a 32-bit RGBA buffer
/// mixes by source alpha; with the alpha test GREATER 0x80 a
/// half-transparent one draws nothing.
#[test]
fn triangles_blend_and_alpha_test() {
    let ram = Arc::new(O2Memory::single(32 << 20));
    let re = TestRe::new(ram.clone());
    let base = 0x1500_0000;
    re.write64(base + TLB_A, (0x8000u64 | 0x100) << 48);
    let o = 0x0100_0000 + 512 + 2 * 4;
    ram.write(o, &[0, 0, 200, 255]);
    re.write32(base + BUFMODE_DST, 0x220);
    re.write32(base + PRIMITIVE, 0x0200_0000);
    re.write32(base + BLEND_FUNC, 0x45);
    let gl = |c: u32| 0x4800_0000 | (c * 64);
    let tri = |dm: u32| {
        re.write32(base + DRAWMODE, dm);
        re.write64(base + TRI_V0, (gl(0) as u64) << 32 | gl(0) as u64);
        re.write64(base + TRI_V0 + 8, (gl(16) as u64) << 32 | gl(0) as u64);
        re.write64(base + TRI_V0 + 16, (gl(0) as u64) << 32 | gl(8) as u64);
        // Smooth shading, flat values: R 200, G 0, B 0, A 128 (8.12).
        re.write64(base + SHADE_R, (200u64 << 12) << 32);
        re.write64(base + SHADE_R + 8, 128u64 << 12);
        re.write32(base + (FG | 0x800), 0);
    };
    tri(0x0041_0478);
    assert_eq!(&ram.bytes(o, 4), &[100, 0, 100, 191]);
    re.write32(base + ALPHA_TEST, (4 << 8) | 0x80);
    ram.write(o, &[0, 0, 200, 255]);
    tri(0x0041_0878);
    assert_eq!(&ram.bytes(o, 4), &[0, 0, 200, 255]);
}

/// A GL point takes FG even with SHADE set, and lands in its double-pix
/// half. libGLcore writes a point's colour to FG and leaves the shade
/// starts at zero, and the real O2 draws the FG colour.
#[test]
fn a_shaded_gl_point_takes_fg() {
    let ram = Arc::new(O2Memory::single(32 << 20));
    let re = TestRe::new(ram.clone());
    let base = 0x1500_0000;
    re.write64(base + TLB_A, (0x8000u64 | 0x100) << 48);
    // Double-pix A1R5G5B5, the half at offset 2.
    re.write32(base + BUFMODE_DST, 0x226);
    // GL, scissor (as IRIX always sends it: the whole space), shaded.
    re.write64(base + SCISSOR, 0x1000_1000);
    re.write32(base + DRAWMODE, 0x0051_0178);
    re.write32(base + PRIMITIVE, 0x0000_0000);
    let gl = |c: u32| 0x4800_0000 | (c * 64);
    re.write64(base + TRI_V0, (gl(2) as u64) << 32 | gl(1) as u64);
    re.write64(base + SHADE_R, 0);
    re.write64(base + SHADE_R + 8, 255u64 << 12);
    re.write32(base + (FG | 0x800), 0xf800_00ff);
    let o = 0x0100_0000 + 512 + 2 * 4;
    let m = &*ram;
    assert_eq!(&m.bytes(o + 2, 2), &[0x7c, 0x00], "red 31 in the half at offset 2");
}

/// A GL point covers the pixel its coordinates fall in: 2.984 is pixel 2
/// (the real O2's glprim points sit there), where a line end would round.
#[test]
fn a_gl_point_floors_its_position() {
    let ram = Arc::new(O2Memory::single(32 << 20));
    let re = TestRe::new(ram.clone());
    let base = 0x1500_0000;
    re.write64(base + TLB_A, (0x8000u64 | 0x100) << 48);
    re.write32(base + BUFMODE_DST, 0x220);
    re.write64(base + SCISSOR, 0x1000_1000);
    re.write32(base + DRAWMODE, 0x0041_0170);
    re.write32(base + PRIMITIVE, 0x0000_0000);
    let gl = |c: u32| 0x4800_0000 | c;
    re.write64(base + TRI_V0, (gl(3 * 64 + 63) as u64) << 32 | gl(64 + 63) as u64);
    re.write32(base + (FG | 0x800), 0x1122_33ff);
    assert_eq!(&ram.bytes(0x0100_0000 + 512 + 3 * 4, 3), &[0x11, 0x22, 0x33]);
    assert_eq!(&ram.bytes(0x0100_0000 + 1024 + 4 * 4, 3), &[0, 0, 0]);
}

/// An antialiased point's pixels are blended points with the coverage in
/// FG's alpha (the driver's software walk): red at alpha 0x0f over pink.
#[test]
fn a_blended_gl_point_uses_fg_s_alpha() {
    let ram = Arc::new(O2Memory::single(32 << 20));
    let re = TestRe::new(ram.clone());
    let base = 0x1500_0000;
    re.write64(base + TLB_A, (0x8000u64 | 0x100) << 48);
    re.write32(base + BUFMODE_DST, 0x220);
    re.write64(base + SCISSOR, 0x1000_1000);
    ram.write(0x0100_0000 + 512 + 2 * 4, &[255, 127, 191, 255]);
    // GL, blend SRC_ALPHA ONE_MINUS_SRC_ALPHA, no shade.
    re.write32(base + DRAWMODE, 0x0040_0570);
    re.write32(base + BLEND_FUNC, 0x45);
    re.write32(base + PRIMITIVE, 0x0000_0000);
    let gl = |c: u32| 0x4800_0000 | (c * 64);
    re.write64(base + TRI_V0, (gl(2) as u64) << 32 | gl(1) as u64);
    re.write32(base + (FG | 0x800), 0xff00_000f);
    let px = ram.bytes(0x0100_0000 + 512 + 2 * 4, 3);
    assert_eq!(px[0], 255);
    assert!((118..=120).contains(&px[1]) && (179..=181).contains(&px[2]), "{px:?}");
}

/// Line stipple repeats each pattern bit maxRepeat + 1 times (glLineStipple's
/// factor) and leaves the pattern where it stopped for the next segment.
#[test]
fn line_stipple_repeats_and_carries_on() {
    let ram = Arc::new(O2Memory::single(32 << 20));
    let re = TestRe::new(ram.clone());
    let base = 0x1500_0000;
    re.write64(base + TLB_A, (0x8000u64 | 0x100) << 48);
    re.write32(base + BUFMODE_DST, 0x220);
    re.write64(base + SCISSOR, 0x1000_1000);
    // GL, line stipple; factor 2, pattern 0x0f0f as the driver sends it.
    re.write32(base + DRAWMODE, 0x0048_0170);
    re.write32(base + STIPPLE_PATTERN, 0xf0f0_f0f0);
    re.write32(base + STIPPLE_MODE, 0x001f_0001);
    re.write32(base + PRIMITIVE, 0x0104_0000);
    re.write32(base + FG, 0xffff_ffff);
    let gl = |c: u32| 0x4800_0000 | (c * 64);
    let line = |x0: u32, x1: u32| {
        re.write64(base + TRI_V0, (gl(x0) as u64) << 32 | gl(1) as u64);
        re.write64(base + (TRI_V0 + 8) | 0x800, (gl(x1) as u64) << 32 | gl(1) as u64);
    };
    // A strip's two segments, each without its last pixel: 0..=10 then
    // 11..=18, 8 on, 8 off, on again from 16.
    line(0, 11);
    line(11, 19);
    let on: Vec<bool> = (0..20).map(|x| ram.bytes(0x0100_0000 + 512 + x * 4, 1)[0] != 0).collect();
    let want: Vec<bool> = (0..20).map(|x| x < 8 || (16..19).contains(&x)).collect();
    assert_eq!(on, want);
    assert_eq!(re.reg32(base + STIPPLE_MODE) & 0x1f00_ff00, 9 << 24 | 1 << 8, "index 9, count 1 after 19 pixels");
}

/// An antialiased line's coverage, as the real O2 gives it: 198 on the
/// ideal line, the table's falloff a sixteenth at a time across the minor
/// axis, and the end coverage (1/64 units) on the first and last pixels.
#[test]
fn an_antialiased_line_follows_the_measured_coverage() {
    let ram = Arc::new(O2Memory::single(32 << 20));
    let re = TestRe::new(ram.clone());
    let base = 0x1500_0000;
    re.write64(base + TLB_A, (0x8000u64 | 0x100) << 48);
    re.write32(base + BUFMODE_DST, 0x220);
    re.write64(base + SCISSOR, 0x1000_1000);
    // GL, AA line, blend SRC_ALPHA ZERO onto black, white.
    re.write32(base + DRAWMODE, 0x0040_1570);
    re.write32(base + BLEND_FUNC, 0x40);
    re.write32(base + FG, 0xffff_ffff);
    re.write32(base + PRIMITIVE, 0x0104_0000);
    // Horizontal at y = 4.25: half coverage at the start, a quarter at the end.
    re.write32(base + AA_COV, 0x2010);
    let gl = |c: u32| 0x4800_0000 | c;
    re.write32(base + AA_LINE, 0);
    re.write64(base + TRI_V0, (gl(2 * 64) as u64) << 32 | gl(4 * 64 + 16) as u64);
    re.write64(base + (TRI_V0 + 8) | 0x800, (gl(10 * 64) as u64) << 32 | gl(4 * 64 + 16) as u64);
    let px = |x: usize, y: usize| ram.bytes(0x0100_0000 + 512 * y + 4 * x, 1)[0] as u32;
    // e = 4 - 4.25: q = -4, k = 4; e = 5 - 4.25: q = 12, k = 12; e = 3 - 4.25: q = -20.
    assert_eq!((px(5, 4), px(5, 5), px(5, 3)), (179, 70, 0));
    assert_eq!(px(2, 4), 179 * 32 / 64);
    assert_eq!(px(10, 4), 179 * 16 / 64);
}

/// IRIX reads IntfBuf.ctl for the chip revision it reports: bit 0 set, as
/// on the real O2 (`IB_CONTROL` in `read_reg`).
#[test]
fn the_interface_buffer_control_reads_as_a_later_chip() {
    let ram = Arc::new(O2Memory::single(32 << 20));
    let re = TestRe::new(ram);
    assert_eq!(re.reg32(0x1500_0000 + IB_CONTROL) & 1, 1);
}

/// A shaded GL point into an 8-bit colour-index buffer stores FG's
/// index and reads nothing as a word: flight's points read a 32-bit
/// destination at an odd byte and stopped the emulator.
#[test]
fn a_shaded_gl_point_into_an_8bit_buffer_keeps_fg() {
    let ram = Arc::new(O2Memory::single(32 << 20));
    let re = TestRe::new(ram.clone());
    let base = 0x1500_0000;
    re.write64(base + TLB_A, (0x8000u64 | 0x100) << 48);
    re.write32(base + BUFMODE_DST, 0x000);
    // GL, scissor (as IRIX always sends it: the whole space), shaded.
    re.write64(base + SCISSOR, 0x1000_1000);
    re.write32(base + DRAWMODE, 0x0051_0178);
    re.write32(base + PRIMITIVE, 0x0000_0000);
    let gl = |c: u32| 0x4800_0000 | (c * 64);
    re.write64(base + TRI_V0, (gl(3) as u64) << 32 | gl(1) as u64);
    re.write64(base + SHADE_R, (248u64 << 12) << 32);
    re.write32(base + (FG | 0x800), 7);
    assert_eq!(ram.bytes(0x0100_0000 + 512 + 3, 1), vec![7]);
}

/// An unblended GL line is drawn whatever its colour's alpha: amesh's
/// mesh, Gouraud lines with alpha 0 (IRIS GL RGB colours), drew nothing.
#[test]
fn an_unblended_gl_line_ignores_its_alpha() {
    let ram = Arc::new(O2Memory::single(32 << 20));
    let re = TestRe::new(ram.clone());
    let base = 0x1500_0000;
    re.write64(base + TLB_A, (0x8000u64 | 0x100) << 48);
    re.write32(base + BUFMODE_DST, 0x220);
    // GL, shaded, no blend; a line from (0, 1) to (8, 1).
    // GL, scissor (as IRIX always sends it: the whole space), shaded.
    re.write64(base + SCISSOR, 0x1000_1000);
    re.write32(base + DRAWMODE, 0x0051_0178);
    re.write32(base + PRIMITIVE, 0x0104_0000);
    let gl = |c: u32| 0x4800_0000 | (c * 64);
    re.write64(base + TRI_V0, (gl(0) as u64) << 32 | gl(1) as u64);
    re.write64(base + TRI_V0 + 8, (gl(8) as u64) << 32 | gl(1) as u64);
    // R 200, G 100, B 50, A 0 (8.12), flat.
    re.write64(base + SHADE_R, (200u64 << 12) << 32 | 100u64 << 12);
    re.write64(base + SHADE_R + 8, (50u64 << 12) << 32);
    re.write32(base + (FG | 0x800), 0);
    let o = 0x0100_0000 + 512 + 2 * 4;
    assert_eq!(&ram.bytes(o, 3), &[200, 100, 50]);
}

/// A smooth GL line steps its colour along the major axis: the start as
/// __glCrmSmoothRGBLine writes it (the float 2048 + c, c in the low 21
/// bits as 9.12) plus dR/dx per step. Drawn flat, glprim's blue-to-
/// yellow line came out all blue.
#[test]
fn a_smooth_gl_line_steps_its_colour() {
    let ram = Arc::new(O2Memory::single(32 << 20));
    let re = TestRe::new(ram.clone());
    let base = 0x1500_0000;
    re.write64(base + TLB_A, (0x8000u64 | 0x100) << 48);
    re.write32(base + BUFMODE_DST, 0x220);
    // GL, scissor (as IRIX always sends it: the whole space), shaded.
    re.write64(base + SCISSOR, 0x1000_1000);
    re.write32(base + DRAWMODE, 0x0051_0178);
    re.write32(base + PRIMITIVE, 0x0104_0000);
    let gl = |c: u32| 0x4800_0000 | (c * 64);
    re.write64(base + TRI_V0, (gl(0) as u64) << 32 | gl(1) as u64);
    re.write64(base + TRI_V0 + 8, (gl(8) as u64) << 32 | gl(1) as u64);
    let start = |c: f32| (2048.0 + c).to_bits() as u64;
    re.write64(base + SHADE_R, start(0.0) << 32 | start(255.0));
    re.write64(base + SHADE_R + 8, start(10.0) << 32 | start(255.0));
    // dR/dx +16, dG/dx -16; dB/dx +8.5, dA/dx 0; y slopes zero.
    re.write64(base + SHADE_GRAD, (16u64 << 12) << 32 | (-16i64 << 12) as u32 as u64);
    re.write64(base + SHADE_GRAD + 16, (8u64 << 12 | 0x800) << 32);
    re.write32(base + (FG | 0x800), 0);
    for k in [0usize, 1, 4, 7] {
        let o = 0x0100_0000 + 512 + k * 4;
        let b = 10 + (8 * k + k / 2) as u8;
        assert_eq!(&ram.bytes(o, 3), &[16 * k as u8, 255 - 16 * k as u8, b], "step {k}");
    }
}

/// The fog stage's ends are exact and its middle is half way: factor
/// 255 (x 4096) keeps the colour, 0 gives the fog colour.
#[test]
fn fog_mixes_towards_the_fog_colour_by_its_factor() {
    let c = [200, 100, 0, 77];
    let fog = 0x10_20_30_00;
    assert_eq!(CrimeRe::fog_rgb(fog, 255 << 12, c), c);
    assert_eq!(CrimeRe::fog_rgb(fog, 0, c), [0x10, 0x20, 0x30, 77]);
    assert_eq!(CrimeRe::fog_rgb(fog, -5 << 12, c), [0x10, 0x20, 0x30, 77]);
    assert_eq!(CrimeRe::fog_rgb(fog, 128 << 12 | 0xfff, c), [108, 66, 24, 77]);
    // White fogged to black reads back the factor itself, as on the real O2.
    for f8 in 0..=255i64 {
        assert_eq!(CrimeRe::fog_rgb(0, f8 << 12 | 0x800, [255, 255, 255, 255])[0], f8 as u32);
    }
}

/// Stencil ops in libGLcore's numbering (KEEP ZERO REPLACE INCR DECR
/// INVERT) and GL's comparison, reference against stored: REPLACE with
/// ref 5 marks, then LESS 4 (4 < 5) passes where the mark is.
#[test]
fn stencil_ops_follow_the_driver_s_numbering() {
    let ram = Arc::new(O2Memory::single(32 << 20));
    let re = TestRe::new(ram.clone());
    let base = 0x1500_0000;
    re.write64(base + TLB_A, (0x8000u64 | 0x100) << 48);
    re.write64(base + TLB_A + 0x400, (0x8000u64 | 0x110) << 48);
    re.write32(base + BUFMODE_DST, 0x200);
    re.write32(base + PRIMITIVE, 0x0200_0000);
    re.write32(base + STENCIL_MASK, 0xff);
    let gl = |c: u32| 0x4800_0000 | (c * 64);
    let tri = |n: u32, fg: u32| {
        re.write64(base + TRI_V0, (gl(0) as u64) << 32 | gl(0) as u64);
        re.write64(base + TRI_V0 + 8, (gl(n) as u64) << 32 | gl(0) as u64);
        re.write64(base + TRI_V0 + 16, (gl(0) as u64) << 32 | gl(n) as u64);
        re.write32(base + (FG | 0x800), fg);
    };
    re.write32(base + DRAWMODE, 0x0040_0179);
    let st = |x: usize| ram.bytes(0x0110_0000 + 512 + x * 4, 1)[0];
    let px = |x: usize| ram.bytes(0x0100_0000 + 512 + x * 4 + 3, 1)[0];
    // ALWAYS, ref 5: REPLACE on pass.
    re.write32(base + STENCIL_MODE, 0x05ff_7002);
    tri(8, 1);
    assert_eq!(st(2), 5);
    // ALWAYS: INCR, then DECR twice, then INVERT.
    for (op, want) in [(3, 6), (4, 5), (4, 4), (5, 0xfb)] {
        re.write32(base + STENCIL_MODE, 0x05ff_7000 | op);
        tri(8, 1);
        assert_eq!(st(2), want, "op {op}");
    }
    // Back to 5, then LESS with ref 4 draws where 4 < stored.
    re.write32(base + STENCIL_MODE, 0x05ff_7002);
    tri(8, 1);
    re.write32(base + STENCIL_MODE, 0x04ff_1000);
    tri(32, 2);
    assert_eq!((px(2), px(20)), (2, 0));
    // ZERO on a stencil failure: NEVER clears what it touches.
    re.write32(base + STENCIL_MODE, 0x04ff_0100);
    tri(8, 3);
    assert_eq!((st(2), px(2)), (0, 2));
}

/// A flat colour-index GL triangle stores FG's index as it stands, as
/// gr_osview's bars ask (FG 2 into a pixel-type-0 buffer).
#[test]
fn a_flat_colour_index_triangle_stores_fg_as_its_index() {
    let ram = Arc::new(O2Memory::single(32 << 20));
    let re = TestRe::new(ram.clone());
    let base = 0x1500_0000;
    re.write64(base + TLB_A, (0x8000u64 | 0x100) << 48);
    re.write32(base + BUFMODE_DST, 0x200);
    re.write32(base + DRAWMODE, 0x0040_0178);
    re.write32(base + PRIMITIVE, 0x0200_0000);
    let gl = |c: u32| 0x4800_0000 | (c * 64);
    re.write64(base + TRI_V0, (gl(0) as u64) << 32 | gl(0) as u64);
    re.write64(base + TRI_V0 + 8, (gl(16) as u64) << 32 | gl(0) as u64);
    re.write64(base + TRI_V0 + 16, (gl(0) as u64) << 32 | gl(8) as u64);
    re.write32(base + (FG | 0x800), 2);
    let m = &*ram;
    // Pixel (2, 1): row 1 of the first tile, 512 bytes a row.
    let o = 0x0100_0000 + 512 + 2 * 4;
    assert_eq!(&m.bytes(o, 4), &[0, 0, 0, 2]);
}

/// The stencil test as mirrors uses it: a triangle marks the stencil
/// (ALWAYS, ref 1, INCR from 0), then a larger one drawn where it EQUALs 1
/// lands only where the first was. Without the test the reflection was
/// drawn over the whole scene.
#[test]
fn a_stencilled_triangle_draws_only_where_the_stencil_was_marked() {
    let ram = Arc::new(O2Memory::single(32 << 20));
    let re = TestRe::new(ram.clone());
    let base = 0x1500_0000;
    re.write64(base + TLB_A, (0x8000u64 | 0x100) << 48);
    // TLB C (the stencil-depth buffer) entry 0 -> 0x0110_0000, zeroed.
    re.write64(base + TLB_A + 0x400, (0x8000u64 | 0x110) << 48);
    re.write32(base + BUFMODE_DST, 0x200);
    re.write32(base + PRIMITIVE, 0x0200_0000);
    re.write32(base + STENCIL_MASK, 0xff);
    let gl = |c: u32| 0x4800_0000 | (c * 64);
    let tri = |n: u32, fg: u32| {
        re.write64(base + TRI_V0, (gl(0) as u64) << 32 | gl(0) as u64);
        re.write64(base + TRI_V0 + 8, (gl(n) as u64) << 32 | gl(0) as u64);
        re.write64(base + TRI_V0 + 16, (gl(0) as u64) << 32 | gl(n) as u64);
        re.write32(base + (FG | 0x800), fg);
    };
    // Flat, colour index, stencil test on, depth test off.
    re.write32(base + DRAWMODE, 0x0040_0179);
    re.write32(base + STENCIL_MODE, 0x01ff_7333);
    tri(8, 1);
    re.write32(base + STENCIL_MODE, 0x01ff_2000);
    tri(32, 2);
    let m = &*ram;
    let px = |x: usize, y: usize| m.bytes(0x0100_0000 + y * 512 + x * 4 + 3, 1)[0];
    let st = |x: usize, y: usize| m.bytes(0x0110_0000 + y * 512 + x * 4, 1)[0];
    assert_eq!((px(2, 1), st(2, 1)), (2, 1), "inside the mark: drawn, stencil 1");
    assert_eq!((px(20, 1), st(20, 1)), (0, 0), "outside it: neither");
}

/// A 32-bit linear end at a byte address (a start off the word) is taken
/// down to its word, not stored unaligned: opening demograph aborted the
/// emulator on a write to 0x...001. Its pixels then follow a word apart.
#[test]
fn a_32bit_linear_end_off_its_word_does_not_abort() {
    let ram = Arc::new(O2Memory::single(32 << 20));
    let re = TestRe::new(ram.clone());
    let base = 0x1500_0000;
    re.write64(base + TLB_A, (0x8000u64 | 0x100) << 48);
    {
        let m = &*ram;
        for x in 0..8u32 {
            m.write((0x0100_0000 + x * 4) as usize, &(0x1100_0000 | x).to_be_bytes());
        }
    }
    let dst = 0x1038_f001u32;
    let page = 0x0050_0000u32;
    let idx = (dst >> 12) & 31;
    re.write64(base + TLB_LINEAR_A + 0x80 + 8 * (idx / 2), if idx & 1 == 1 { 0x8000_0000 | (page >> 12) as u64 } else { (0x8000_0000 | (page >> 12) as u64) << 32 });
    re.write32(base + BUFMODE_SRC, 0x0200);
    re.write32(base + BUFMODE_DST, 0x1600);
    re.write32(base + DRAWMODE, 0x0020_0078);
    re.write32(base + PRIMITIVE, 0x0302_0000);
    re.write32(base + VERTEX_0, 0);
    re.write32(base + VERTEX_1, 7 << 16);
    re.write32(base + XFER_STEP_X, 1);
    re.write32(base + XFER_STEP_ROW, 0);
    re.write32(base + XFER_DST, dst);
    re.write32(base + (XFER_SRC | 0x800), 0);
    let m = &*ram;
    let at = (page + (dst & 0xfff & !3)) as usize;
    for x in 0..8u32 {
        let v = u32::from_be_bytes(m.bytes(at + 4 * x as usize, 4).try_into().unwrap());
        assert_eq!(v, 0x1100_0000 | x, "pixel {x}, from the word the address falls in");
    }
}

#[test]
fn rgb_pixmaps_become_rgba_on_the_way_to_the_screen() {
    // BufMode pixel types: 1 RGB, 2 RGBA, 3 ABGR, in bits 7:4.
    assert_eq!(CrimeRe::convert(0x00c0_c0c0, 0x1618, 0x228, 4), 0xc0c0_c0ff);
    assert_eq!(CrimeRe::convert(0x1122_3344, 0x228, 0x1618, 4), 0x0011_2233);
    assert_eq!(CrimeRe::convert(0x1122_3344, 0x228, 0x238, 4), 0x4433_2211);
    assert_eq!(CrimeRe::convert(0x1122_3344, 0x228, 0x228, 4), 0x1122_3344);
}

/// 4Dwm redraws jot's frame with all five screen masks (mode 0x3ff, as
/// IRIX set them): the four border strips and the title bar in mask 4.
#[test]
fn all_five_screen_masks_clip_and_their_max_edges_are_exclusive() {
    let mut r = vec![0u32; 0x4000 / 4];
    let rects = [(24, 676, 378, 684), (24, 294, 32, 676), (866, 32, 874, 294), (24, 32, 32, 294), (24, 0, 874, 32)];
    for (i, (x0, y0, x1, y1)) in rects.into_iter().enumerate() {
        r[(CLIP_RECT0 / 4) as usize + 2 * i] = (x0 << 16) | y0;
        r[(CLIP_RECT0 / 4) as usize + 2 * i + 1] = (x1 << 16) | y1;
    }
    r[(CLIP_MODE / 4) as usize] = 0x3ff;
    assert!(CrimeRe::clip_ok(&r, 400, 15), "the title bar, in mask 4");
    assert!(CrimeRe::clip_ok(&r, 24, 100), "the left border");
    assert!(!CrimeRe::clip_ok(&r, 874, 15), "max x is exclusive");
    assert!(!CrimeRe::clip_ok(&r, 400, 100), "the client area is not in any mask");
    // Mode 0x21: mask 0 alone, inside; 0x20: mask 0 alone, outside.
    r[(CLIP_MODE / 4) as usize] = 0x21;
    assert!(CrimeRe::clip_ok(&r, 30, 680) && !CrimeRe::clip_ok(&r, 400, 15));
    r[(CLIP_MODE / 4) as usize] = 0x20;
    assert!(!CrimeRe::clip_ok(&r, 30, 680) && CrimeRe::clip_ok(&r, 400, 15));
}

/// Writes left in the interface buffer as fast as it takes them draw
/// what writes carried out one at a time do, and STATUS says busy
/// until they are done.
#[test]
fn a_pipelined_engine_draws_the_same_and_reports_idle_after() {
    let draw = |re: &TestRe, wait: bool| {
        let base = 0x1500_0000;
        let w = |a: u32, v: u32| if wait { re.write32(a, v) } else { re.put32(a, v) };
        re.write64(base + TLB_A, (0x8000u64 | 0x100) << 48);
        w(base + DRAWMODE, 0x0000_0278);
        w(base + LOGIC_OP, 3);
        w(base + PRIMITIVE, 0x0300_0000);
        w(base + BUFMODE_DST, 0x228);
        for i in 0..200u32 {
            w(base + FG, 0x1020_3000 | i);
            w(base + VERTEX_0, (i % 100) << 16 | (i / 100));
            w(base + (VERTEX_1 | 0x800), ((i % 100) + 3) << 16 | (i / 100));
        }
    };
    let one_ram = Arc::new(O2Memory::single(32 << 20));
    draw(&TestRe::new(one_ram.clone()), true);
    let ram = Arc::new(O2Memory::single(32 << 20));
    let re = TestRe::new(ram.clone());
    draw(&re, false);
    let mut spins = 0;
    while re.read32((0x1500_0000 + STATUS) as u64).data != RE_STATUS_IDLE {
        spins += 1;
        assert!(spins < 50_000_000, "never idle");
    }
    assert_eq!(re.read32((0x1500_0000 + FG) as u64).data, 0x1020_3000 | 199, "a read when idle sees the last write");
    assert_eq!(ram.bytes(0x0100_0000, 0x1000), one_ram.bytes(0x0100_0000, 0x1000));
}

/// A guest that polls STATUS waiting for idle, a fixed number of times
/// as the kernel's early console setup does, sees the engine finish
/// even when the engine's thread is kept from running for far longer
/// than one poll's wait. The first read after a write still answers
/// busy without waiting long, so a driver that only checks for room
/// keeps drawing while the engine works.
#[test]
fn a_status_wait_loop_outlasts_an_engine_held_off_the_processor() {
    let re = Arc::new(CrimeRe::new(Arc::new(O2Memory::single(32 << 20))));
    // As the CPU reads it: again while the bus is busy.
    let status = |re: &CrimeRe| loop {
        let r = re.read32((0x1500_0000 + STATUS) as u64);
        if r.status != BUS_BUSY {
            break r.data;
        }
    };
    for i in 0..1000u32 {
        assert_eq!(re.write32((0x1500_0000 + FG) as u64, i), BUS_OK);
    }
    let looping = |re: &CrimeRe| re.polled_busy.load(std::sync::atomic::Ordering::Relaxed);
    assert!(!looping(&re), "the first poll after a write waits briefly");
    assert_ne!(status(&re), RE_STATUS_IDLE, "nothing has run yet");
    assert!(looping(&re), "a second poll is a waiting loop");
    assert_eq!(re.write32((0x1500_0000 + FG) as u64, 1000), BUS_OK);
    assert!(!looping(&re), "a write ends the loop");
    assert_ne!(status(&re), RE_STATUS_IDLE);
    // The engine's thread starts 200 ms from now. 256 polls of the
    // first wait alone give up after about 26 ms; in a loop each takes
    // RE_STATUS_RETRIES retries.
    let late = re.clone();
    let starter = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(200));
        late.start(late.clone(), |r| r);
    });
    let idle = (0..256).any(|_| status(&re) == RE_STATUS_IDLE);
    starter.join().unwrap();
    assert!(idle, "the waiting loop ran out before the engine finished");
    assert_eq!(re.read32((0x1500_0000 + FG) as u64).data, 1000);
}

/// A read in a waiting loop answers the bus busy, so the CPU takes its
/// interrupts between retries, and after a bounded number of them busy.
#[test]
fn a_waiting_status_read_lets_the_cpu_go_now_and_then() {
    let re = CrimeRe::new(Arc::new(O2Memory::single(32 << 20)));
    let read = || re.read32((0x1500_0000 + STATUS) as u64);
    assert_eq!(re.write32((0x1500_0000 + FG) as u64, 1), BUS_OK);
    // The engine has no thread: it never gets done.
    let first = read();
    assert_eq!(first.status, BUS_OK, "the first poll does not go on");
    assert_ne!(first.data, RE_STATUS_IDLE);
    for _ in 0..3 {
        let busy = std::iter::repeat_with(read).take_while(|r| r.status == BUS_BUSY).count();
        assert_eq!(busy, RE_STATUS_RETRIES as usize);
    }
    // A write starts the count again: its first poll answers at once.
    assert_eq!(re.write32((0x1500_0000 + FG) as u64, 2), BUS_OK);
    assert_eq!(read().status, BUS_OK);
    assert_eq!(read().status, BUS_BUSY);
}

/// The O2's PROM clears the bottom 32 KB of memory with the MTE, reads
/// the status word once and goes on storing into that memory without
/// looking at what it read. Its clear has to be done by the time the
/// read answers, however late the engine's thread gets to run. A clear
/// that lands later wipes what the PROM stored since: on a busy host
/// the PROM stopped at its serial loader prompt, `SL-9600-8E>`.
#[test]
fn a_status_read_answers_only_once_a_queued_transfer_is_done() {
    let ram = Arc::new(O2Memory::single(32 << 20));
    let addr = 0x0011_4000u32;
    ram.write(addr as usize, &[0x55; 0x2000]);
    let re = Arc::new(CrimeRe::new(ram.clone()));
    let reg = |off: u32| (0x1500_0000 + off) as u64;
    let page = addr >> 12;
    let pair = ((1u64 << 31 | page as u64) << 32) | (1u64 << 31 | (page + 1) as u64);
    assert_eq!(re.write64(reg(TLB_LINEAR_A + 8 * ((page & 31) >> 1)), pair), BUS_OK);
    for (off, val) in [(MTE_DST0, addr), (MTE_DST1, addr + 0x1fff), (MTE_FG, 0), (MTE_BYTEMASK, 0xffff_ffff), (MTE_MODE | 0x800, 0x11)] {
        assert_eq!(re.write32(reg(off), val), BUS_OK);
    }
    // The engine's thread starts 200 ms from now, far past the status
    // read's own wait.
    let late = re.clone();
    let starter = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(200));
        late.start(late.clone(), |r| r);
    });
    // The PROM's one read, retried while it answers busy as the CPU
    // retries it.
    let status = loop {
        let r = re.read32(reg(STATUS));
        if r.status != BUS_BUSY {
            break r.data;
        }
    };
    let cleared = ram.bytes(addr as usize, 0x2000).iter().all(|&b| b == 0);
    starter.join().unwrap();
    assert!(cleared, "the read answered before the clear was done");
    assert_eq!(status, RE_STATUS_IDLE);
}

/// A full interface buffer holds the CPU's write back (BUS_BUSY) with
/// nothing lost, and the status word shows the level as CRIME's 64
/// entries would: what is queued below that, one entry past it.
#[test]
fn a_full_interface_buffer_asks_the_cpu_to_retry() {
    let re = CrimeRe::new(Arc::new(O2Memory::single(32 << 20)));
    let level = |re: &CrimeRe| re.read32((0x1500_0000 + STATUS) as u64).data;
    for i in 0..(IB_DEPTH as u32 - 1) {
        assert_eq!(re.write32((0x1500_0000 + FG) as u64, i), BUS_OK, "write {i}");
        if i == 9 {
            assert_eq!(level(&re), 10 << RE_STATUS_IB_LEVEL_SHIFT, "ten queued, busy");
        }
    }
    assert_eq!(re.write32((0x1500_0000 + FG) as u64, 999), BUS_BUSY);
    assert_eq!(level(&re), 1 << RE_STATUS_IB_LEVEL_SHIFT, "full: busy, one entry shown");
    assert_eq!(re.read32((0x1500_0000 + FG) as u64).status, BUS_BUSY);
    let re = Arc::new(re);
    re.start(re.clone(), |r| r);
    while re.write32((0x1500_0000 + FG) as u64, 999) == BUS_BUSY {
        std::hint::spin_loop();
    }
    re.wait_idle();
    assert_eq!(re.read32((0x1500_0000 + FG) as u64).data, 999);
}

/// The X server's Motif bevel: a rectangle into the 32-bit ABGR screen
/// with FG 0x00d4d4d4 must land as the grey 0xd4d4d400 the RGB8 window
/// shows, and into an RGBA window FG goes in unchanged.
#[test]
fn rectangles_store_fg_in_the_destination_pixel_type() {
    let ram = Arc::new(O2Memory::single(32 << 20));
    let re = TestRe::new(ram.clone());
    let base = 0x1500_0000;
    re.write64(base + TLB_A, (0x8000u64 | 0x100) << 48);
    re.write32(base + DRAWMODE, 0x0000_0278);
    re.write32(base + LOGIC_OP, 3);
    re.write32(base + PRIMITIVE, 0x0300_0000);
    for (mode, fg, want) in [(0x238, 0x00d4_d4d4u32, [0xd4, 0xd4, 0xd4, 0]), (0x228, 0xc0c0_c000, [0xc0, 0xc0, 0xc0, 0])] {
        re.write32(base + BUFMODE_DST, mode);
        re.write32(base + FG, fg);
        re.write32(base + VERTEX_0, (4 << 16) | 0);
        re.write32(base + (VERTEX_1 | 0x800), (5 << 16) | 0);
        let m = &*ram;
        assert_eq!(&m.bytes(0x0100_0000 + 16, 4), &want, "mode {mode:#x}");
    }
}

/// glReadPixels as IRIX's OpenGL asks for it: a GL rectangle (13.6
/// vertices, both ends included) from the window's frame buffer into
/// linear A, bottom row first, packed (XFER_DST_STRIDE 4). The
/// source pixel is window-relative and the source window offset, which
/// carries the 4096 guard band, places it modulo 4096.
#[test]
fn a_read_back_fills_the_linear_buffer_bottom_row_first() {
    let ram = Arc::new(O2Memory::single(32 << 20));
    let re = TestRe::new(ram.clone());
    let base = 0x1500_0000;
    // One 64 KB tile at 0x0010_0000: 128 x 128 pixels of 32 bits.
    let tile = 0x0010_0000u32;
    re.write64(base + TLB_A, (0x8000u64 | (tile >> 16) as u64) << 48);
    let px = |x: u32, y: u32| 0xaa00_0000 | x << 8 | y;
    {
        let m = &*ram;
        for y in 60..70u32 {
            for x in 60..70u32 {
                m.write((tile + y * 512 + x * 4) as usize, &px(x, y).to_be_bytes());
            }
        }
    }
    // Linear A page 2 (byte address 0x2000) onto 0x0030_0000.
    let buf = 0x0030_0000u32;
    re.write64(base + TLB_LINEAR_A + 8, (1u64 << 31 | (buf >> 12) as u64) << 32);
    // A window at (32, 32): offset 32 - 4096 in each half.
    re.write32(base + WINOFFSET_SRC, 0xf020_f020);
    re.write32(base + BUFMODE_SRC, 0x228);
    re.write32(base + BUFMODE_DST, 0x1228);
    re.write32(base + DRAWMODE, draw::GL | draw::PIXEL_XFER | 0xf << 3);
    re.write32(base + PRIMITIVE, 3 << 24);
    // GL rows 30 and 31 of a 64-row window: rows 33 and 32 from its top.
    let v = |x: u32, y: u32| ((4096 + x) << 6, (4096 + y) << 6);
    let ((x0, y0), (x1, y1)) = (v(30, 33), v(33, 32));
    re.write32(base + TRI_V0, x0);
    re.write32(base + TRI_V0 + 4, y0);
    re.write32(base + TRI_V0 + 8, x1);
    re.write32(base + TRI_V0 + 12, y1);
    re.write32(base + XFER_SRC, 30 << 16 | 33);
    re.write32(base + XFER_STEP_X, 1);
    re.write32(base + XFER_STEP_ROW, 1);
    re.write32(base + XFER_DST_STRIDE, 4);
    re.write32(base + (XFER_DST | 0x800), 0x2000);
    let m = &*ram;
    let got = |i: u32| u32::from_be_bytes(m.bytes((buf + 4 * i) as usize, 4).try_into().unwrap());
    for (j, row) in [65u32, 64].into_iter().enumerate() {
        for i in 0..4u32 {
            assert_eq!(got(4 * j as u32 + i), px(62 + i, row), "pixel {i} of row {j} is screen ({}, {row})", 62 + i);
        }
    }
}

/// glDrawPixels and IRIS GL's lrectwrite, the reverse of a read-back: a GL
/// rectangle (corners in the GL vertex registers, 13.6) filled from a
/// packed linear buffer, the first row at the first vertex and the rest
/// up the screen. ipaint's and mandel's images; with the X vertex
/// registers in their place they landed wherever the X server last drew.
#[test]
fn a_draw_pixels_fills_the_window_bottom_row_first() {
    let ram = Arc::new(O2Memory::single(32 << 20));
    let re = TestRe::new(ram.clone());
    let base = 0x1500_0000;
    let tile = 0x0010_0000u32;
    re.write64(base + TLB_A, (0x8000u64 | (tile >> 16) as u64) << 48);
    // Linear A page 2 (byte address 0x2000) onto 0x0030_0000: two packed
    // rows of four pixels.
    let buf = 0x0030_0000u32;
    re.write64(base + TLB_LINEAR_A + 8, (1u64 << 31 | (buf >> 12) as u64) << 32);
    let px = |i: u32, j: u32| 0xbb00_0000 | i << 8 | j;
    for j in 0..2u32 {
        for i in 0..4u32 {
            ram.write((buf + 16 * j + 4 * i) as usize, &px(i, j).to_be_bytes());
        }
    }
    // Stale X corners, as the X server leaves them.
    re.write32(base + VERTEX_0, 5 << 16 | 5);
    re.write32(base + VERTEX_1, 6 << 16 | 6);
    // A window at (32, 32).
    re.write32(base + WINOFFSET_DST, 0xf020_f020);
    re.write32(base + BUFMODE_SRC, 0x1228);
    re.write32(base + BUFMODE_DST, 0x228);
    re.write32(base + DRAWMODE, draw::GL | draw::PIXEL_XFER | 0xf << 3);
    re.write32(base + LOGIC_OP, 3);
    re.write32(base + PRIMITIVE, 3 << 24);
    let v = |x: u32, y: u32| ((4096 + x) << 6, (4096 + y) << 6);
    let ((x0, y0), (x1, y1)) = (v(30, 33), v(33, 32));
    re.write32(base + TRI_V0, x0);
    re.write32(base + TRI_V0 + 4, y0);
    re.write32(base + TRI_V0 + 8, x1);
    re.write32(base + TRI_V0 + 12, y1);
    re.write32(base + XFER_STEP_X, 4);
    re.write32(base + XFER_STEP_ROW, 4);
    re.write32(base + (XFER_SRC | 0x800), 0x2000);
    let m = &*ram;
    let got = |x: u32, y: u32| u32::from_be_bytes(m.bytes((tile + y * 512 + x * 4) as usize, 4).try_into().unwrap());
    for (j, y) in [65u32, 64].into_iter().enumerate() {
        for i in 0..4u32 {
            assert_eq!(got(62 + i, y), px(i, j as u32), "linear row {j} pixel {i} goes to screen ({}, {y})", 62 + i);
        }
    }
    assert_eq!(got(5, 5), 0, "nothing at the X corners");
}

/// IRIX zeroes pages with the MTE: linear A mapped onto the pages in
/// pairs, then a clear from DST0 to DST1 with the fill colour.
#[test]
fn the_mte_clears_pages_through_linear_a_as_irix_asks() {
    let ram = Arc::new(O2Memory::single(32 << 20));
    ram.write(0x0011_3fff, &[0x55; 0x2_0002]);
    let re = TestRe::new(ram.clone());
    let base = 0x1500_0000;
    let addr = 0x0011_4000u32;
    let page = addr >> 12;
    for i in 0..16u32 {
        let p = page + 2 * i;
        let pair = ((1u64 << 31 | p as u64) << 32) | (1u64 << 31 | (p + 1) as u64);
        re.write64(base + TLB_LINEAR_A + 8 * ((p & 31) >> 1), pair);
    }
    re.write32(base + MTE_DST0, addr);
    re.write32(base + MTE_DST1, addr + 32 * 4096 - 1);
    re.write32(base + MTE_FG, 0);
    re.write32(base + MTE_BYTEMASK, 0xffff_ffff);
    re.write32(base + (MTE_MODE | 0x800), 0x11);
    let m = &*ram;
    assert!(m.bytes(addr as usize, ((addr + 32 * 4096) as usize) - (addr as usize)).iter().all(|&b| b == 0), "all 128 KB cleared");
    assert_eq!(m[addr as usize - 1], 0x55, "the byte before is untouched");
    assert_eq!(m[(addr + 32 * 4096) as usize], 0x55, "the byte after is untouched");
}

/// The clip-ID plane as the X server draws it: `crmDrawCID` sets the
/// covered bits of a box with MTE clears into buffer 6, the partial
/// byte columns from its tables (0x1f1f1f1f: the right five pixels of
/// a byte; 0xf8f8f8f8: the left five), map 1 at byte column 256. A
/// rectangle drawn with ClipMode 0x800 lands only on set bits of map 0;
/// 0xc00 tests map 1, here empty.
#[test]
fn the_clip_id_test_draws_where_the_mte_set_the_plane() {
    let ram = Arc::new(O2Memory::single(32 << 20));
    ram.write(0x0100_0000, &[0x55; 64]);
    ram.write(0x0120_0000, &[0xaa; 0x1_0000]);
    let re = TestRe::new(ram.clone());
    let base = 0x1500_0000;
    re.write64(base + TLB_A, (0x8000u64 | 0x100) << 48);
    re.write64(base + TLB_CID, (0x8000u64 | 0x120) << 48);
    // As crmInitHW empties both maps (rows 0-3 here), then crmDrawCID.
    let mte = |fg: u32, c0: u32, c1: u32, rows: u32| {
        re.write32(base + MTE_MODE, 0x18);
        re.write32(base + MTE_BYTEMASK, 0xffff_ffff);
        re.write32(base + MTE_DST_STEP, 1);
        re.write32(base + MTE_FG, fg);
        re.write32(base + MTE_DST0, c0 << 16);
        re.write32(base + (MTE_DST1 | 0x800), c1 << 16 | (rows - 1));
    };
    mte(0, 0, 0x1ff, 4);
    mte(0x1f1f_1f1f, 0, 0, 2);
    mte(0xf8f8_f8f8, 1, 1, 2);
    assert_eq!(ram.bytes(0x0120_0000, 3), &[0x1f, 0xf8, 0]);
    assert_eq!(ram.bytes(0x0120_0000 + 256, 1), &[0], "map 1 cleared");
    assert_eq!(ram.bytes(0x0120_0000 + 4 * 512, 1), &[0xaa], "row 4 untouched");
    re.write32(base + DRAWMODE, 0x0000_0278);
    re.write32(base + LOGIC_OP, 3);
    re.write32(base + PRIMITIVE, 0x0300_0000);
    re.write32(base + BUFMODE_DST, 0x228);
    re.write32(base + CLIP_MODE, 0x800);
    re.write32(base + FG, 0x1122_3344);
    re.write32(base + VERTEX_0, 0);
    re.write32(base + (VERTEX_1 | 0x800), 15 << 16);
    let px = |x: usize| ram.bytes(0x0100_0000 + 4 * x, 4);
    for x in 0..16 {
        let want = if (3..13).contains(&x) { vec![0x11, 0x22, 0x33, 0x44] } else { vec![0x55; 4] };
        assert_eq!(px(x), want, "map 0, x {x}");
    }
    re.write32(base + CLIP_MODE, 0xc00);
    re.write32(base + FG, 0x6666_6666);
    re.write32(base + VERTEX_0, 0);
    re.write32(base + (VERTEX_1 | 0x800), 15 << 16);
    assert_eq!(px(5), vec![0x11, 0x22, 0x33, 0x44], "map 1 holds nothing");
}

/// IRIX's mode set writes the overlay shadow with DMA on and then waits
/// for the live register to read the old state; it must see it until
/// vertical blanking, and the new value after.
#[test]
fn a_running_beam_latches_shadow_controls_at_the_next_frame() {
    let t = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let tc = t.clone();
    let g = Gbe::new(Arc::new(move || tc.load(std::sync::atomic::Ordering::Relaxed)));
    let base = 0x1600_0000;
    g.write32((base + DOTCLOCK) as u64, 0x0010_020f);
    g.write32((base + VT_XYMAX) as u64, 0x0042_9690);
    g.write32((base + VT_XY) as u64, 0);
    g.write32((base + OVR_CONTROL_SHADOW) as u64, 0x0035_b9c1);
    assert_eq!(g.read32((base + OVR_CONTROL) as u64).data & 1, 0, "the old state until blanking");
    // A frame at 108 MHz is about 15 ms of guest time.
    t.store(40_000, std::sync::atomic::Ordering::Relaxed);
    assert_eq!(g.read32((base + OVR_CONTROL) as u64).data, 0x0035_b9c1, "the new value after it");
}

/// With a display running the frame, its retrace is GBE's: the shadows
/// go live there, the beam the guest reads starts from the first blank
/// line, and the timing interrupts are where IRIX puts them (line 1028,
/// in the blank; line 992, 32 lines before the picture ends).
#[test]
fn the_display_s_retrace_is_the_frame_s() {
    let t = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let tc = t.clone();
    let g = Gbe::new(Arc::new(move || tc.load(std::sync::atomic::Ordering::Relaxed)));
    let base = 0x1600_0000;
    assert_eq!(g.retrace(), [None; 4], "no interrupts while the timing generator is stopped");
    g.write32((base + DOTCLOCK) as u64, 0x0010_020f);
    g.write32((base + VT_XYMAX) as u64, 0x0042_9690);
    g.write32((base + VT_VCMAP) as u64, 0x0040_0429);
    g.write32((base + VT_INTR01) as u64, 0x0040_43e0);
    g.write32((base + VT_INTR23) as u64, 0x00ff_ffff);
    g.write32((base + VT_XY) as u64, 0);
    assert_eq!(g.retrace(), [Some(4), Some(1033), None, None]);
    let line = |g: &Gbe| (g.read32((base + VT_XY) as u64).data >> 12) & 0xfff;
    assert_eq!(line(&g), 1024, "the first line of the blank");
    g.write32((base + OVR_CONTROL_SHADOW) as u64, 0x0035_b9c1);
    // However long the frame takes, the shadow waits for the retrace.
    t.store(40_000, std::sync::atomic::Ordering::Relaxed);
    assert_eq!(g.read32((base + OVR_CONTROL) as u64).data & 1, 0, "the old state until blanking");
    g.retrace();
    assert_eq!(g.read32((base + OVR_CONTROL) as u64).data, 0x0035_b9c1, "the new value after it");
    // 1680 dots at 106.67 MHz: a line is 15.75 us.
    t.store(40_000 + 1000, std::sync::atomic::Ordering::Relaxed);
    assert_eq!(line(&g), (1024 + 63) % 1065);
}

/// `render_direct` makes the frame `render` makes, pixel for pixel, over
/// random memory and random display state: every pixel size and type,
/// both halves, colour maps and gamma on and off, window-ID tables,
/// the overlay, a cursor off the corner, a missing tile, and a stream
/// whose lines are longer than the screen's.
#[test]
fn the_direct_scanout_is_the_renderer_s() {
    let mut seed = 0x9E37_79B9_7F4A_7C15u64;
    let mut rnd = move || {
        seed ^= seed >> 12;
        seed ^= seed << 25;
        seed ^= seed >> 27;
        (seed.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
    };
    let ram = Arc::new(O2Memory::single(32 << 20));
    let mut win = ram.window();
    let mut bytes = vec![0u8; 0x10000];
    // Pages 0x10 to 0x2f: random tiles (the overlay's mostly zero).
    for page in 0x10..0x30usize {
        for b in bytes.iter_mut() {
            *b = if page >= 0x28 && rnd() % 7 != 0 { 0 } else { rnd() as u8 };
        }
        ram.write(page << 16, &bytes);
    }
    let mut want = vec![0u8; 2048 * 2048 * 4];
    let mut got = vec![0u32; 1024 * 512];
    for trial in 0..18 {
        let g = gbe();
        let bpp = [1usize, 2, 4][trial % 3];
        let (w, h) = (96 + 32 * (rnd() as usize % 12), 140 + rnd() as usize % 60);
        // The stream's line: the screen's, or (every sixth) a tile more.
        let line_bytes = w * bpp + if trial % 6 == 5 { 512 } else { 0 };
        let (wt, rhs) = (line_bytes / 512, (line_bytes % 512) / 32);
        let per_row = wt + (rhs != 0) as usize;
        let (list, ovr_list, did_table) = (0x0030_0000u32, 0x0031_0000u32, 0x0032_0000u32);
        for i in 0..per_row * 2 {
            // One tile missing now and then.
            let e: u16 = if rnd() % 23 == 0 { 0 } else { 0x10 + (rnd() % 0x18) as u16 };
            ram.write(list as usize + 2 * i, &e.to_be_bytes());
        }
        let ovr_per_row = w.div_ceil(512);
        for i in 0..ovr_per_row * 2 {
            ram.write(ovr_list as usize + 2 * i, &(0x28 + (rnd() % 8) as u16).to_be_bytes());
        }
        // Window IDs: four line tables in block 1, a frame entry a band.
        for t in 0..4u32 {
            let mut x = 0;
            for k in 0..6u32 {
                x += 1 + rnd() % (w as u32 / 3);
                let le = ((rnd() % 32) << 11 | if k == 5 { 0x7ff } else { x.min(0x7fe) }) as u16;
                ram.write((did_table + 512 + 2 * (16 * t + k)) as usize, &le.to_be_bytes());
            }
        }
        let mut yend = 0;
        for i in 0..16u32 {
            yend += 1 + rnd() % 40;
            let fe = 1 << 19 | (16 * (rnd() % 4)) << 11 | yend.min(0x7ff);
            ram.write((did_table + 4 * i) as usize, &fe.to_be_bytes());
        }
        for (off, v) in [
            (CTRLSTAT, 0x300a_a000u32),
            (DOTCLOCK, 0x0010_020f),
            (VT_XYMAX, 0x0042_9690),
            (FRM_CONTROL_SHADOW, list | 1),
            (OVR_CONTROL_SHADOW, ovr_list | (trial % 4 != 3) as u32),
            (DID_CONTROL_SHADOW, did_table >> 16 | ((trial % 5 != 4) as u32) << 16),
            (VT_XY, 0),
            (VT_HCMAP, (w as u32) << 12),
            (VT_VCMAP, (h as u32) << 12),
            (FRM_SIZE_TILE, (bpp.trailing_zeros() << 13) | (wt as u32) << 5 | rhs as u32),
            (FRM_SIZE_PIXEL, (h as u32 - trial as u32 % 3) << 16),
            (OVR_WIDTH_TILE, (w as u32 / 512) << 5 | (w as u32 % 512).div_ceil(32)),
            (CRS_CTL, (trial % 2) as u32),
            (CRS_POS, [0x0ffa_0ffa, (h as u32 - 10) << 16 | (w as u32 - 10), 0x0020_0030][trial % 3]),
        ] {
            g.write32((0x1600_0000 + off) as u64, v);
        }
        for i in 0..32 {
            // Type, colour map, gamma bypass and buffer, at random.
            g.write32((0x1600_0000 + MODE + 4 * i) as u64, (rnd() & 0x7ff) | if i == 0 { 0 } else { 0 });
        }
        for i in 0..6144 {
            g.write32((0x1600_0000 + CMAP + 4 * i) as u64, rnd() & 0xffff_ff00);
        }
        for i in 0..256 {
            g.write32((0x1600_0000 + GMAP + 4 * i) as u64, rnd() & 0xffff_ff00);
        }
        for i in 0..67 {
            g.write32((0x1600_0000 + if i < 3 { CRS_CMAP1 + 4 * i } else { CRS_GLYPH + 4 * (i - 3) }) as u64, rnd());
        }
        let size = g.render_from(&ram, &mut want).expect("display on");
        assert_eq!(size, (w as u32, h as u32), "trial {trial}");
        got.fill(0x5555_5555);
        assert_eq!(g.render_direct(&mut win, &mut got, 1024, &mut ScanMemo::default()), Some((size.0, size.1, true)), "trial {trial}");
        let colours: std::collections::HashSet<u32> = got[..1024 * h].iter().copied().collect();
        assert!(colours.len() > 64, "trial {trial}: a picture, not a blank ({} colours)", colours.len());
        for y in 0..h {
            for x in 0..w {
                let b = &want[(y * w + x) * 4..(y * w + x) * 4 + 4];
                assert_eq!(got[y * 1024 + x], u32::from_le_bytes([b[0], b[1], b[2], 0xff]), "trial {trial} ({bpp} bytes a pixel, {w} x {h}): ({x}, {y})");
            }
            assert_eq!(got[y * 1024 + w], 0x5555_5555, "trial {trial}: row {y} past the width");
        }
    }
}

/// A scan that remembers the last frame leaves what a scan of the whole
/// frame leaves, whatever changed in between: pixels, a tile of the
/// list, the overlay, the window-ID tables, the cursor's place and
/// image, a colour map entry, a mode-table entry; and says "nothing
/// written" exactly when nothing did.
#[test]
fn a_remembered_scan_is_a_whole_one() {
    let (ram, g) = desktop(true, true, 1024);
    let mut win = ram.window();
    let mut seed = 0x0bad_5eed_1234_5678u64;
    let mut rnd = move || {
        seed ^= seed >> 12;
        seed ^= seed << 25;
        seed ^= seed >> 27;
        (seed.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
    };
    let (mut kept, mut whole) = (vec![0u32; 2048 * 1024], vec![0u32; 2048 * 1024]);
    let mut memo = ScanMemo::default();
    assert_eq!(g.render_direct(&mut win, &mut kept, 2048, &mut memo), Some((1280, 1024, true)));
    assert_eq!(g.render_direct(&mut win, &mut kept, 2048, &mut memo), Some((1280, 1024, false)), "nothing changed");
    let reg = |off: u32, v: u32| g.write32((0x1600_0000 + off) as u64, v);
    for trial in 0..60 {
        let what = trial % 10;
        match what {
            // One pixel of the frame, anywhere.
            0 | 1 => { ram.write(0x0100_0000 + (rnd() as usize % (10 * 8 << 16)), &[rnd() as u8 | 1]); }
            // A byte of the overlay.
            2 => { ram.write(0x0180_0000 + (rnd() as usize % (3 * 8 << 16)), &[1 + rnd() as u8 % 200]); }
            // A tile of the list points at another.
            3 => { ram.write(0x0030_0000 + 2 * (rnd() as usize % 80), &(0x100 + (rnd() % 80) as u16).to_be_bytes()); }
            // A window's edge moves.
            4 => { ram.write(0x0032_0200, &((300 + rnd() % 200) as u16).to_be_bytes()); }
            5 => { reg(CRS_POS, (rnd() % 1100) << 16 | rnd() % 1300); }
            6 => { reg(CRS_GLYPH + 4 * (rnd() % 64), rnd()); }
            7 => { reg(CMAP + 4 * (0x1000 + rnd() % 256), rnd() & 0xffff_ff00); }
            8 => { reg(MODE + 4, [5 << 2, 4 << 2, 3 << 2 | 2, 0x203][rnd() as usize % 4]); }
            // Nothing at all.
            _ => {}
        }
        let got = g.render_direct(&mut win, &mut kept, 2048, &mut memo).expect("on");
        assert_eq!(g.render_direct(&mut win, &mut whole, 2048, &mut ScanMemo::default()), Some((1280, 1024, true)));
        assert!(kept == whole, "trial {trial}: change {what} left a different frame");
        if what == 9 {
            assert!(!got.2, "trial {trial}: nothing changed, something was written");
        }
    }
}

/// A screen as IRIX's desktop sets it up, for timing the scan-out:
/// 1280x1024 in 32-bit words, window IDs on (an 8-bit indexed root, a
/// 32-bit RGB window, a 15-bit one), the overlay on and mostly clear,
/// the cursor on. `did`, `overlay`: those parts on.
#[cfg(any(test, feature = "test-support"))]
fn desktop(did: bool, overlay: bool, h: usize) -> (Arc<O2Memory>, Gbe) {
    let ram = Arc::new(O2Memory::single(64 << 20));
    let mut seed = 0x1234_5678_9abc_def1u64;
    let mut rnd = move || {
        seed ^= seed >> 12;
        seed ^= seed << 25;
        seed ^= seed >> 27;
        (seed.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
    };
    let g = gbe();
    let (w, bpp) = (1280usize, 4usize);
    let (wt, rhs) = (w * bpp / 512, 0);
    let (list, ovr_list, did_table) = (0x0030_0000u32, 0x0031_0000u32, 0x0032_0000u32);
    // Frame tiles from 0x0100_0000, overlay tiles (clear) from 0x0180_0000.
    let mut bytes = vec![0u8; 0x10000];
    for i in 0..wt * 8 {
        for b in bytes.iter_mut() {
            *b = rnd() as u8;
        }
        ram.write(0x0100_0000 + (i << 16), &bytes);
        ram.write(list as usize + 2 * i, &(0x100 + i as u16).to_be_bytes());
    }
    for i in 0..3 * 8 {
        ram.write(ovr_list as usize + 2 * i, &(0x180 + i as u16).to_be_bytes());
    }
    // Three windows side by side on every line.
    for (k, (d, xend)) in [(0u32, 399u32), (1, 899), (2, 0x7ff)].into_iter().enumerate() {
        ram.write((did_table + 512 + 2 * k as u32) as usize, &((d << 11 | xend) as u16).to_be_bytes());
    }
    ram.write(did_table as usize, &(1u32 << 19 | 0x7ff).to_be_bytes());
    for (off, v) in [
        (CTRLSTAT, 0x300a_a000u32),
        (DOTCLOCK, 0x0010_020f),
        (VT_XYMAX, 0x0042_9690),
        (FRM_CONTROL_SHADOW, list | 1),
        (OVR_CONTROL_SHADOW, ovr_list | overlay as u32),
        (DID_CONTROL_SHADOW, did_table >> 16 | (did as u32) << 16),
        (VT_XY, 0),
        (VT_HCMAP, (w as u32) << 12),
        (VT_VCMAP, (h as u32) << 12),
        (FRM_SIZE_TILE, (bpp.trailing_zeros() << 13) | (wt as u32) << 5 | rhs as u32),
        (FRM_SIZE_PIXEL, (h as u32) << 16),
        (OVR_WIDTH_TILE, (w as u32 / 512) << 5 | (w as u32 % 512).div_ceil(32)),
        (CRS_CTL, 1),
        (CRS_POS, 0x0200_0300),
        (MODE, 0x203),
        (MODE + 4, 5 << 2),
        (MODE + 8, 4 << 2),
    ] {
        g.write32((0x1600_0000 + off) as u64, v);
    }
    for i in 0..6144 {
        g.write32((0x1600_0000 + CMAP + 4 * i) as u64, rnd() & 0xffff_ff00);
    }
    for i in 0..256u32 {
        g.write32((0x1600_0000 + GMAP + 4 * i) as u64, i * 0x0101_0100);
    }
    (ram, g)
}

/// How long a frame of the desktop takes to scan out, and what each
/// part of it costs. `cargo test --release o2gfx::tests::scanout_speed
/// -- --ignored --nocapture`.
#[test]
#[ignore]
fn scanout_speed() {
    let mut out = vec![0u32; 2048 * 1024];
    for (name, did, overlay, h) in [
        ("whole frame", true, true, 1024),
        ("no overlay", true, false, 1024),
        ("no window IDs", false, true, 1024),
        ("neither", false, false, 1024),
        ("one line (the fixed cost)", true, true, 1),
    ] {
        let (ram, g) = desktop(did, overlay, h);
        let mut win = ram.window();
        let mut memo = ScanMemo::default();
        assert!(g.render_direct(&mut win, &mut out, 2048, &mut memo).is_some());
        let n = 200;
        let t = std::time::Instant::now();
        for _ in 0..n {
            memo.forget();
            g.render_direct(&mut win, &mut out, 2048, &mut memo);
        }
        let all = t.elapsed().as_secs_f64() * 1e3 / n as f64;
        let t = std::time::Instant::now();
        for _ in 0..n {
            assert_eq!(g.render_direct(&mut win, &mut out, 2048, &mut memo).map(|r| r.2), Some(false));
        }
        println!("{name:28} {all:.3} ms scanned, {:.3} ms unchanged", t.elapsed().as_secs_f64() * 1e3 / n as f64);
    }
}

/// Fill a rectangle through TLB A, then scan it out through a tile list.
#[test]
fn a_filled_rectangle_comes_out_of_scanout_in_its_cmap_colour() {
    let ram = Arc::new(O2Memory::single(32 << 20));
    let re = TestRe::new(ram.clone());
    let g = gbe();
    // One 64 KB tile at 0x0010_0000, so a 512 x 128 screen at 8 bpp.
    let tile = 0x0010_0000u32;
    let list = 0x0020_0000u32;
    ram.write(list as usize, &((tile >> 16) as u16).to_be_bytes());
    // TLB A entry 0: valid, tile address >> 16.
    re.write64(0x1500_0000 + TLB_A, (0x8000u64 | (tile >> 16) as u64) << 48);
    re.write32(0x1500_0000 + BUFMODE_DST, 0);
    re.write32(0x1500_0000 + DRAWMODE, 0xf << 3);
    re.write32(0x1500_0000 + PRIMITIVE, 3 << 24);
    re.write32(0x1500_0000 + FG, 0x0505_0505);
    re.write32(0x1500_0000 + VERTEX_0, (10 << 16) | 20);
    re.write32(0x1500_0000 + (VERTEX_1 | 0x800), (19 << 16) | 29);
    {
        let m = &*ram;
        assert_eq!(m[(tile + 20 * 512 + 10) as usize], 5);
        assert_eq!(m[(tile + 29 * 512 + 19) as usize], 5, "inclusive corner");
        assert_eq!(m[(tile + 29 * 512 + 20) as usize], 0);
    }
    // GBE: 512 x 128, one whole tile per row, 8 bpp, WID 0 = I8, gamma bypass.
    for (off, v) in [
        (CTRLSTAT, 0x300a_a000u32),
        (DOTCLOCK, 0x0010_020f),
        (VT_XYMAX, 0x0042_9690),
        // Before the beam runs, so the copy to live is immediate: guest
        // time stands still here and no blanking would come.
        (FRM_CONTROL_SHADOW, list | 1),
        (VT_XY, 0),
        (VT_HCMAP, 512 << 12),
        (VT_VCMAP, 128 << 12),
        (FRM_SIZE_TILE, 1 << 5),
        (FRM_SIZE_PIXEL, 128 << 16),
        (MODE, 0x403),
        (CMAP + 4 * 5, 0x11223300),
    ] {
        g.write32((0x1600_0000 + off) as u64, v);
    }
    let mut out = vec![0u8; 2048 * 2048 * 4];
    let (w, h) = g.render_from(&ram, &mut out).expect("display on");
    assert_eq!((w, h), (512, 128));
    let px = |x: usize, y: usize| &out[(y * 512 + x) * 4..(y * 512 + x) * 4 + 3];
    assert_eq!(px(10, 20), [0x11, 0x22, 0x33]);
    assert_eq!(px(9, 20), [0, 0, 0]);
}

/// IRIX draws menu text into the 8-bit overlay as stippled lines with
/// FG 0x00000002: every set bit is index 2, whatever its byte in the word.
#[test]
fn an_8bit_stippled_line_takes_its_colour_from_the_low_byte() {
    let ram = Arc::new(O2Memory::single(32 << 20));
    let re = TestRe::new(ram.clone());
    let tile = 0x0010_0000u32;
    let b = 0x1500_0000;
    // TLB C (buffer 2), entry 16: the second row of tiles, y 128-255.
    re.write64(b + TLB_A + 0x400 + 0x20, (0x8000u64 | (tile >> 16) as u64) << 48);
    re.write32(b + BUFMODE_DST, 0x800);
    re.write32(b + DRAWMODE, 0x0008_0278);
    re.write32(b + PRIMITIVE, 0x0104_0020);
    re.write32(b + FG, 2);
    re.write32(b + LOGIC_OP, 3);
    re.write32(b + STIPPLE_MODE, 0x001f_0000);
    re.write64(b + VERTEX_0, 0x0081_00b4_0089_00b4);
    re.write32(b + (STIPPLE_PATTERN | 0x800), 0xff00_0000);
    let m = &*ram;
    let row = (tile + (0xb4 - 128) * 512 + 0x81) as usize;
    assert_eq!(&m.bytes(row, (row + 9) - (row)), &[2, 2, 2, 2, 2, 2, 2, 2, 0], "eight pixels, the end one skipped");
    // The X server draws a glyph's next row from the same index: an X line
    // leaves Stipple.mode as it was (the title bars' text came out dotted).
    assert_eq!(re.reg32(b + STIPPLE_MODE), 0x001f_0000);
}

#[test]
fn overlay_pixels_cover_the_normal_planes_and_zero_is_clear() {
    let ram = Arc::new(O2Memory::single(32 << 20));
    let g = gbe();
    // Normal planes: one tile of 5s. Overlay: its own tile, one pixel 7.
    let (tile, list, otile, olist) = (0x0010_0000u32, 0x0020_0000u32, 0x0030_0000u32, 0x0020_0100u32);
    {
        let m = &*ram;
        m.write(list as usize, &((tile >> 16) as u16).to_be_bytes());
        m.write(olist as usize, &((otile >> 16) as u16).to_be_bytes());
        m.write(tile as usize, &[5u8; 0x10000]);
        m.write((otile + 4 * 512 + 3) as usize, &[7]);
    }
    for (off, v) in [
        (CTRLSTAT, 0x300a_a000u32),
        (DOTCLOCK, 0x0010_020f),
        (VT_XYMAX, 0x0042_9690),
        (FRM_CONTROL_SHADOW, list | 1),
        (OVR_CONTROL_SHADOW, olist | 1),
        (VT_XY, 0),
        (VT_HCMAP, 512 << 12),
        (VT_VCMAP, 128 << 12),
        (FRM_SIZE_TILE, 1 << 5),
        (OVR_WIDTH_TILE, 1 << 5),
        (FRM_SIZE_PIXEL, 128 << 16),
        (MODE, 0x403),
        (CMAP + 4 * 5, 0x11223300),
        (CMAP + 4 * 0x1107, 0xaabbcc00),
        // Identity gamma for the overlay colour's three bytes.
        (GMAP + 4 * 0xaa, 0xaaaaaa00),
        (GMAP + 4 * 0xbb, 0xbbbbbb00),
        (GMAP + 4 * 0xcc, 0xcccccc00),
    ] {
        g.write32((0x1600_0000 + off) as u64, v);
    }
    let mut out = vec![0u8; 2048 * 2048 * 4];
    g.render_from(&ram, &mut out).expect("display on");
    let px = |x: usize, y: usize| &out[(y * 512 + x) * 4..(y * 512 + x) * 4 + 3];
    assert_eq!(px(3, 4), [0xaa, 0xbb, 0xcc], "overlay colour from entry 0x1100 + 7");
    assert_eq!(px(4, 4), [0x11, 0x22, 0x33], "overlay 0 shows the normal planes");
}

/// The level of detail as the real O2 takes it (test/gltest/lodtest.c, 64
/// steps an octave, x alone): rho in 1/512 texel, a 1/32 step up, cut to
/// sixteenths of its octave. 1.0109 texels a pixel is already 1/16, 2.0218
/// still level 1 exactly, 1.4142 is 7/16; 1 and below magnify.
#[test]
fn the_level_of_detail_follows_the_real_o2() {
    let t = Texture { w: 64, h: 64, repeat_s: true, repeat_t: true, linear: false, base: 0, bpt: 4, typ: 2, map_level: 4, max_level: 6, min_filter: 4, subtiled: true, wbits: 4, trunc: 1 };
    // A step of `ratio` texels a pixel in s, in tex_coord units (2^-30 map).
    let lod = |ratio: f64| CrimeRe::tex_lod(&t, [((ratio / 64.0 * (1u64 << 30) as f64) as i64, 0)]);
    let real = [
        (1.0, 0), (1.0109, 1), (1.1265, 2), (1.1388, 3), (1.4142, 7), (1.6105, 10), (1.6280, 11), (1.9571, 16),
        (2.0218, 16), (2.0661, 17), (2.1810, 17), (2.2048, 18), (3.9569, 32),
        (4.1771, 32), (4.2226, 33), (5.9073, 39), (5.9716, 40),
    ];
    for (ratio, want) in real {
        assert_eq!(lod(ratio), want, "ratio {ratio}");
    }
    assert!(lod(0.5) <= 0);
}

/// Transfers a row at a time (`runs.rs`) leave memory exactly as the
/// per-pixel code does: both ways between tiled and linear buffers, in every
/// direction, pixel type, clip and offset, across tiles, pages and holes in
/// both TLBs.
#[test]
fn row_transfers_match_the_per_pixel_code() {
    let _switching = super::runs::SWITCHING.lock().unwrap_or_else(|e| e.into_inner());
    use std::sync::atomic::Ordering::SeqCst;
    let mut seed = 0x1234_5678_9abc_def1u64;
    let mut rnd = |n: u32| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 20) % n as u64) as u32
    };
    let rams: Vec<_> = (0..2).map(|_| Arc::new(O2Memory::single(32 << 20))).collect();
    let res: Vec<_> = rams.iter().map(|m| TestRe::new(m.clone())).collect();
    let base = 0x1500_0000;
    let (tiles, pages) = (0x0010_0000usize, 0x0080_0000usize);
    let data: Vec<u8> = (0..32 * 0x10000).map(|_| rnd(256) as u8).collect();
    let both = |f: &dyn Fn(&TestRe)| res.iter().for_each(f);
    for m in &rams {
        m.write(tiles, &data);
        m.write(pages, &data[..32 * 4096]);
    }
    // Two rows of four tiles, one missing; linear A's 32 pages, two missing.
    for row in 0..2u64 {
        let e = |c: u64| if row == 1 && c == 2 { 0 } else { 0x8000 | (tiles as u64 >> 16) + row * 4 + c };
        let v = e(0) << 48 | e(1) << 32 | e(2) << 16 | e(3);
        both(&|re| re.write64(base + TLB_A + 32 * row as u32, v));
    }
    for k in 0..16u64 {
        let e = |p: u64| if p == 9 || p == 20 { 0 } else { 1u64 << 31 | (pages as u64 >> 12) + p };
        both(&|re| re.write64(base + TLB_LINEAR_A + 8 * k as u32, e(2 * k) << 32 | e(2 * k + 1)));
    }
    let mut moved = 0;
    const CASES: u32 = 600;
    for case in 0..CASES {
        let to_linear = rnd(2) == 0;
        let gl = rnd(2) == 0;
        let (w, h) = (1 + rnd(300), 1 + rnd(24));
        let (x, y) = (rnd(512 - w.min(500)), rnd(256 - h));
        let typ = [1, 2, 3][rnd(3) as usize] << 4;
        let typ2 = [1, 2, 3][rnd(3) as usize] << 4;
        // Now and then a state the row path must leave to the per-pixel one:
        // a logic op, a plane mask, blending, or a narrow pixel in its word.
        let extra = rnd(10);
        let (tiled, linear) = (if extra == 3 { 0x204 } else { 0x208 } | typ, 0x1208 | typ2);
        let extra_draw = match extra {
            0 => draw::LOGIC_OP,
            1 => draw::PLANE_MASK,
            2 => draw::BLEND,
            _ => 0,
        };
        let edge = rnd(4);
        let guard = if gl { 4096 } else { 0 };
        let (wx, wy) = (rnd(20) as i32, rnd(20) as i32);
        let off = ((wx - guard) as u16 as u32) << 16 | (wy - guard) as u16 as u32;
        let (cx, cy) = (x as i32 + guard, y as i32 + guard);
        let (ex, ey) = (if edge & 1 != 0 { -1 } else { 1 }, if edge & 2 != 0 { 1 } else { -1 });
        // The rectangle's far corner, the way the edge type walks.
        let (fx, fy) = (cx + (w as i32 - 1) * ex, cy + (h as i32 - 1) * ey);
        let clip_mode = if rnd(2) == 0 { 0 } else { (1 + rnd(31)) << 5 | rnd(32) };
        let scissor = rnd(4) == 0;
        let rects: Vec<u32> = (0..10).map(|k| if k % 2 == 0 { rnd(300) << 16 | rnd(120) } else { (150 + rnd(360)) << 16 | (60 + rnd(190)) }).collect();
        let lin = rnd(0x1_0000) & !(if rnd(8) == 0 { 0 } else { 3 });
        let (step, pad) = (if rnd(6) == 0 { 8 } else { 4 }, 4 + 4 * rnd(4));
        let odd = rnd(10) == 0;
        let dest = if to_linear { (pages, 32 * 4096) } else { (tiles, 8 * 0x10000) };
        let before = rams[0].raw(dest.0, dest.1);
        for (k, re) in res.iter().enumerate() {
            super::runs::ENABLED.store(k == 0, SeqCst);
            let w32 = |a: u32, v: u32| re.write32(base + a, v);
            w32(BUFMODE_SRC, if to_linear { tiled } else { linear });
            w32(BUFMODE_DST, if to_linear { linear } else { tiled });
            w32(DRAWMODE, extra_draw | if gl { draw::GL } else { 0 } | draw::PIXEL_XFER | if odd { 0x5 } else { 0xf } << 3 | if scissor { draw::SCISSOR } else { 0 });
            w32(LOGIC_OP, 6);
            w32(COLOR_MASK, 0x00ff_f0f0);
            w32(BLEND_FUNC, 0x46);
            w32(PRIMITIVE, 3 << 24 | edge << 16);
            w32(WINOFFSET_SRC, off);
            w32(WINOFFSET_DST, off);
            w32(CLIP_MODE, clip_mode);
            for (n, &v) in rects.iter().enumerate() {
                w32(CLIP_RECT0 + 4 * n as u32, v);
            }
            w32(SCISSOR, rects[0] + ((guard as u32) << 16 | guard as u32));
            w32(SCISSOR + 4, rects[1] + ((guard as u32) << 16 | guard as u32));
            w32(TRI_V0, (cx as u32) << 6);
            w32(TRI_V0 + 4, (cy as u32) << 6);
            w32(TRI_V0 + 8, (fx as u32) << 6);
            w32(TRI_V0 + 12, (fy as u32) << 6);
            w32(VERTEX_0, x << 16 | y);
            w32(VERTEX_1, (x + w - 1) << 16 | (y + h - 1));
            w32(XFER_DST_STRIDE, pad);
            if to_linear {
                w32(XFER_STEP_X, step / 4);
                w32(XFER_STEP_ROW, 1);
                w32(XFER_SRC, (cx as u32) << 16 | cy as u32);
                w32(XFER_DST | 0x800, lin);
            } else {
                w32(XFER_STEP_X, step);
                w32(XFER_STEP_ROW, pad);
                w32(XFER_SRC | 0x800, lin);
            }
            re.wait_idle();
        }
        let (t, l) = ((tiles, 8 * 0x10000), (pages, 32 * 4096));
        for (what, (at, n)) in [("tiles", t), ("linear pages", l)] {
            let (a, b) = (rams[0].raw(at, n), rams[1].raw(at, n));
            if let Some(p) = a.iter().zip(&b).position(|(a, b)| a != b) {
                panic!("case {case}: {what} differ at {p:#x} (to_linear {to_linear} gl {gl} {w}x{h} at {x},{y} edge {edge} clip {clip_mode:#x} scissor {scissor} step {step})");
            }
        }
        moved += (rams[0].raw(dest.0, dest.1) != before) as u32;
        // Fresh contents now and then.
        if case % 50 == 49 {
            let from = rnd(16) as usize * 0x10000;
            for m in &rams {
                m.write(tiles, &data[from..from + 8 * 0x10000]);
                m.write(pages, &data[from + 0x123 * 4..][..32 * 4096]);
            }
        }
    }
    super::runs::ENABLED.store(true, SeqCst);
    // Most cases move pixels; the rest are clipped away or hit a missing page.
    assert!(moved >= CASES / 2, "only {moved} of {CASES} cases moved anything");
}

/// Copies between tiled buffers of 32-bit pixels a row at a time (`runs.rs`)
/// leave memory exactly as the per-pixel code does: every overlap and
/// direction, pixel types, logic ops, plane masks, byte lanes, clips and the
/// clip-ID plane's absence, across tiles and a hole in the TLB, and the
/// states the row path leaves alone (a blend, a narrow pixel).
#[test]
fn tiled_copies_by_rows_match_the_per_pixel_code() {
    let _switching = super::runs::SWITCHING.lock().unwrap_or_else(|e| e.into_inner());
    use std::sync::atomic::Ordering::SeqCst;
    let mut seed = 0x0fed_cba9_8765_4321u64;
    let mut rnd = |n: u32| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 20) % n as u64) as u32
    };
    let rams: Vec<_> = (0..2).map(|_| Arc::new(O2Memory::single(32 << 20))).collect();
    let res: Vec<_> = rams.iter().map(|m| TestRe::new(m.clone())).collect();
    let base = 0x1500_0000;
    let tiles = 0x0010_0000usize;
    let data: Vec<u8> = (0..32 * 0x10000).map(|_| rnd(256) as u8).collect();
    let both = |f: &dyn Fn(&TestRe)| res.iter().for_each(f);
    for m in &rams {
        m.write(tiles, &data[..8 * 0x10000]);
    }
    // Two rows of four tiles, one missing: 512 x 256 pixels.
    for row in 0..2u64 {
        let e = |c: u64| if row == 1 && c == 2 { 0 } else { 0x8000 | (tiles as u64 >> 16) + row * 4 + c };
        let v = e(0) << 48 | e(1) << 32 | e(2) << 16 | e(3);
        both(&|re| re.write64(base + TLB_A + 32 * row as u32, v));
    }
    let mut moved = 0;
    const CASES: u32 = 600;
    for case in 0..CASES {
        let (w, h) = (1 + rnd(300), 1 + rnd(60));
        let (x, y) = (rnd(512 - w.min(500)), rnd(256 - h));
        // The source anywhere near, off the left and top edges now and then.
        let (sx, sy) = (x as i32 + rnd(120) as i32 - 60, y as i32 + rnd(60) as i32 - 30);
        let (sx, sy) = (if rnd(12) == 0 { sx.min(3) - 5 } else { sx.max(0) }, sy.max(0));
        let typ = [0, 1, 2, 3][rnd(4) as usize] << 4;
        let typ2 = if rnd(3) == 0 { [0, 1, 2, 3][rnd(4) as usize] << 4 } else { typ };
        let extra = rnd(12);
        // 0x204: a 5,5,5 pixel in half of its word, which the row path leaves.
        let (smode, dmode) = (0x200 | typ, if extra == 0 { 0x204 | 0x10 } else { 0x200 | typ2 });
        let draw_bits = match rnd(6) {
            0 => draw::LOGIC_OP,
            1 => draw::PLANE_MASK,
            2 => draw::LOGIC_OP | draw::PLANE_MASK,
            _ => 0,
        } | if extra == 1 { draw::BLEND } else { 0 };
        let lanes = [0xf, 0xf, 0x1, 0x1, 0x8, 0x5, 0x0][rnd(7) as usize];
        let (op, mask) = ([3, 3, 6, 1, 7, 12, 10][rnd(7) as usize], [0x00ff_f0f0, 0xffff_ffff, 0x0000_00ff][rnd(3) as usize]);
        let clip_mode = if rnd(3) != 0 { 0 } else { (1 + rnd(31)) << 5 | rnd(32) };
        let scissor = rnd(6) == 0;
        let rects: Vec<u32> = (0..10).map(|k| if k % 2 == 0 { rnd(300) << 16 | rnd(120) } else { (150 + rnd(360)) << 16 | (60 + rnd(190)) }).collect();
        let before = rams[0].raw(tiles, 8 * 0x10000);
        for (k, re) in res.iter().enumerate() {
            super::runs::ENABLED.store(k == 0, SeqCst);
            let w32 = |a: u32, v: u32| re.write32(base + a, v);
            w32(BUFMODE_SRC, smode);
            w32(BUFMODE_DST, dmode);
            w32(DRAWMODE, draw_bits | draw::PIXEL_XFER | lanes << 3 | if scissor { draw::SCISSOR } else { 0 });
            w32(LOGIC_OP, op);
            w32(COLOR_MASK, mask);
            w32(BLEND_FUNC, 0x46);
            w32(PRIMITIVE, 3 << 24);
            w32(WINOFFSET_SRC, 0);
            w32(WINOFFSET_DST, 0);
            w32(CLIP_MODE, clip_mode);
            for (n, &v) in rects.iter().enumerate() {
                w32(CLIP_RECT0 + 4 * n as u32, v);
            }
            w32(SCISSOR, rects[0]);
            w32(SCISSOR + 4, rects[1]);
            w32(XFER_SRC, (sx as u16 as u32) << 16 | sy as u16 as u32);
            w32(VERTEX_0, x << 16 | y);
            w32(VERTEX_1 | 0x800, (x + w - 1) << 16 | (y + h - 1));
            re.wait_idle();
        }
        let (a, b) = (rams[0].raw(tiles, 8 * 0x10000), rams[1].raw(tiles, 8 * 0x10000));
        if let Some(p) = a.iter().zip(&b).position(|(a, b)| a != b) {
            panic!("case {case}: tiles differ at {p:#x} ({w}x{h} at {x},{y} from {sx},{sy} modes {smode:#x} {dmode:#x} draw {draw_bits:#x} lanes {lanes:#x} op {op} mask {mask:#x} clip {clip_mode:#x} scissor {scissor})");
        }
        moved += (a != before) as u32;
        if case % 50 == 49 {
            let from = rnd(16) as usize * 0x10000;
            for m in &rams {
                m.write(tiles, &data[from..from + 8 * 0x10000]);
            }
        }
    }
    super::runs::ENABLED.store(true, SeqCst);
    // The rest are clipped away, have no lane enabled or hit the missing tile.
    assert!(moved >= CASES / 2, "only {moved} of {CASES} cases moved anything");
}

/// How long a 512 x 252 read-back and draw take, a row at a time and pixel by
/// pixel.
#[test]
#[ignore]
fn transfer_speed() {
    let _switching = super::runs::SWITCHING.lock().unwrap_or_else(|e| e.into_inner());
    let ram = Arc::new(O2Memory::single(32 << 20));
    let re = TestRe::new(ram.clone());
    let base = 0x1500_0000;
    for row in 0..2u64 {
        let e = |c: u64| 0x8010 + row * 4 + c;
        re.write64(base + TLB_A + 32 * row as u32, e(0) << 48 | e(1) << 32 | e(2) << 16 | e(3));
    }
    for k in 0..16u64 {
        let e = |p: u64| 1u64 << 31 | 0x800 + p;
        re.write64(base + TLB_LINEAR_A + 8 * k as u32, e(2 * k) << 32 | e(2 * k + 1));
    }
    re.write32(base + DRAWMODE, draw::PIXEL_XFER | 0xf << 3);
    re.write32(base + VERTEX_0, 0);
    re.write32(base + VERTEX_1, 511 << 16 | 62);
    re.write32(base + PRIMITIVE, 3 << 24 | 2 << 16);
    re.write32(base + XFER_DST_STRIDE, 4);
    for rows in [false, true] {
        super::runs::ENABLED.store(rows, std::sync::atomic::Ordering::SeqCst);
        for to_linear in [true, false] {
            for same in [true, false] {
                let (t, l) = (0x228, if same { 0x1228 } else { 0x1238 });
                re.write32(base + BUFMODE_SRC, if to_linear { t } else { l });
                re.write32(base + BUFMODE_DST, if to_linear { l } else { t });
                re.write32(base + XFER_STEP_X, if to_linear { 1 } else { 4 });
                re.write32(base + XFER_STEP_ROW, if to_linear { 1 } else { 4 });
                let at = std::time::Instant::now();
                for _ in 0..400 {
                    re.write32(base + (if to_linear { XFER_DST } else { XFER_SRC } | 0x800), 0);
                }
                re.wait_idle();
                eprintln!("rows {rows:5} to_linear {to_linear:5} same type {same:5}: {:.2} ns/pixel", at.elapsed().as_nanos() as f64 / (400.0 * 512.0 * 63.0));
            }
        }
    }
    super::runs::ENABLED.store(true, std::sync::atomic::Ordering::SeqCst);
}

/// The memory engine's stippled spans of whole 32-bit pixels a word at a
/// time leave memory as the per-byte code does: aligned and ragged spans,
/// every pixel size, uniform and uneven byte masks, across tiles.
#[test]
fn stippled_spans_by_words_match_the_per_byte_code() {
    let _switching = super::runs::SWITCHING.lock().unwrap_or_else(|e| e.into_inner());
    use std::sync::atomic::Ordering::SeqCst;
    let mut seed = 0x1357_9bdf_0246_8aceu64;
    let mut rnd = |n: u32| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        ((seed >> 20) % n as u64) as u32
    };
    let rams: Vec<_> = (0..2).map(|_| Arc::new(O2Memory::single(32 << 20))).collect();
    let res: Vec<_> = rams.iter().map(|m| TestRe::new(m.clone())).collect();
    let base = 0x1500_0000;
    let tiles = 0x0010_0000usize;
    let data: Vec<u8> = (0..8 * 0x10000).map(|_| rnd(256) as u8).collect();
    for m in &rams {
        m.write(tiles, &data);
    }
    for row in 0..2u64 {
        let e = |c: u64| 0x8000 | (tiles as u64 >> 16) + row * 4 + c;
        let v = e(0) << 48 | e(1) << 32 | e(2) << 16 | e(3);
        res.iter().for_each(|re| re.write64(base + TLB_A + 32 * row as u32, v));
    }
    let mut moved = 0;
    const CASES: u32 = 800;
    for case in 0..CASES {
        // Bytes: mostly whole pixels, now and then ragged at either end.
        let (x0, len) = (rnd(400) * 4 + if rnd(8) == 0 { rnd(4) } else { 0 }, (1 + rnd(120)) * 4 - if rnd(8) == 0 { rnd(4) } else { 0 });
        let (y0, rows) = (rnd(200), 1 + rnd(8));
        let bpp = [2, 2, 2, 1, 0][rnd(5) as usize];
        let mode = 1 << 10 | bpp << 8;
        let bytemask = [0x1111_1111, 0xffff_ffff, 0x3333_3333, 0x1111_1110, 0x8888_8888][rnd(5) as usize];
        let (stipple, fg) = (rnd(0x10000) << 16 | rnd(0x10000), rnd(0x10000) << 16 | rnd(0x10000));
        let before = rams[0].raw(tiles, 8 * 0x10000);
        for (k, re) in res.iter().enumerate() {
            super::runs::ENABLED.store(k == 0, SeqCst);
            let w32 = |a: u32, v: u32| re.write32(base + a, v);
            w32(MTE_DST0, x0 << 16 | y0);
            w32(MTE_DST1, (x0 + len - 1) << 16 | (y0 + rows - 1));
            w32(MTE_DST_STEP, 1);
            w32(MTE_FG, fg);
            w32(MTE_BYTEMASK, bytemask);
            w32(MTE_STIPPLE, stipple);
            w32(MTE_MODE | 0x800, mode);
            re.wait_idle();
        }
        let (a, b) = (rams[0].raw(tiles, 8 * 0x10000), rams[1].raw(tiles, 8 * 0x10000));
        if let Some(p) = a.iter().zip(&b).position(|(a, b)| a != b) {
            panic!("case {case}: tiles differ at {p:#x} ({len} bytes from {x0},{y0}, {rows} rows, mode {mode:#x} mask {bytemask:#x} stipple {stipple:#x})");
        }
        moved += (a != before) as u32;
    }
    super::runs::ENABLED.store(true, SeqCst);
    assert!(moved >= CASES / 2, "only {moved} of {CASES} cases moved anything");
}

/// How long the X server's scroll takes (a 512 x 240 copy up by 16 rows, the
/// low byte of each pixel through GXcopy, as IRIX sends it), and the same
/// with every lane and no logic op, a row at a time and pixel by pixel.
#[test]
#[ignore]
fn tiled_copy_speed() {
    let _switching = super::runs::SWITCHING.lock().unwrap_or_else(|e| e.into_inner());
    let ram = Arc::new(O2Memory::single(32 << 20));
    let re = TestRe::new(ram.clone());
    let base = 0x1500_0000;
    for row in 0..2u64 {
        let e = |c: u64| 0x8010 + row * 4 + c;
        re.write64(base + TLB_A + 32 * row as u32, e(0) << 48 | e(1) << 32 | e(2) << 16 | e(3));
    }
    re.write32(base + BUFMODE_SRC, 0x200);
    re.write32(base + BUFMODE_DST, 0x200);
    re.write32(base + LOGIC_OP, 3);
    re.write32(base + PRIMITIVE, 3 << 24);
    re.write32(base + XFER_SRC, 16);
    re.write32(base + VERTEX_0, 0);
    for rows in [false, true] {
        super::runs::ENABLED.store(rows, std::sync::atomic::Ordering::SeqCst);
        for (what, dm) in [("low byte, GXcopy", draw::PIXEL_XFER | draw::LOGIC_OP | 1 << 3), ("whole pixel", draw::PIXEL_XFER | 0xf << 3), ("low byte, xor", draw::PIXEL_XFER | draw::LOGIC_OP | 1 << 3)] {
            re.write32(base + DRAWMODE, dm);
            re.write32(base + LOGIC_OP, if what.ends_with("xor") { 6 } else { 3 });
            let at = std::time::Instant::now();
            for _ in 0..200 {
                re.write32(base + (VERTEX_1 | 0x800), 511 << 16 | 239);
            }
            re.wait_idle();
            eprintln!("rows {rows:5} {what:18}: {:.2} ns/pixel", at.elapsed().as_nanos() as f64 / (200.0 * 512.0 * 240.0));
        }
    }
    super::runs::ENABLED.store(true, std::sync::atomic::Ordering::SeqCst);
}
