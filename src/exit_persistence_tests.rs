//! Guest disk writes must outlive every way the process can end.
//!
//! A CHD keeps what it has accepted complete on disk only once it is
//! flushed or dropped (a copy-on-write overlay now records its sectors as they
//! are written, but compacts that record on a flush), and most ways out of
//! iris (a guest power-off, `quit`, a window close, a signal) end the process
//! without dropping anything. Each test here builds a whole machine, writes sectors
//! through the SCSI bus with WRITE(10), ends the session by one of those ways,
//! builds the machine again over the same images as the next boot would, and
//! reads every sector back.
//!
//! Every machine gets one disk of each kind at once, so a way out that skips
//! one kind fails the test that names it:
//!
//! | id | disk                                              |
//! |----|---------------------------------------------------|
//! | 1  | raw image with a copy-on-write overlay            |
//! | 2  | raw image written in place                        |
//! | 3  | compressed CHD, written through its diff          |
//! | 4  | CHD with the copy-on-write flag                   |
//! | 5  | scratch volume                                    |
//!
//! The process is not really ended: `IRIS_NO_EXIT_ON_POWEROFF` turns the final
//! `process::exit` into a return, after the flush has run. A real exit then
//! drops nothing, which a test cannot copy by leaking the machine (a leaked
//! machine keeps its device tables, and a test process has 64), so the test
//! copies every file the disks live in at the moment the exit returns, drops
//! the machine, puts the copies back, and boots from those. The exits that end
//! in a drop are tested as drops.
//!
//! The tests run one at a time: they share the environment variable, the exit
//! counter and, in CI mode, overlay files named for the process.
//!
//! The bus is driven at the SCSI command level (WRITE(10) to the target);
//! the controllers' register-level DMA is not exercised, since the disk side
//! of a transfer is the same call. Partial-sector writes are covered where
//! they can happen, in `block_node`'s tests.

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Mutex, MutexGuard};

use crate::config::{MachineConfig, MachineProfile, ScsiDeviceConfig};
use crate::scsi::{scsi_cmd, ScsiBus, ScsiDataLength, ScsiRequest};
use crate::test_temp::TempPath;
use crate::workstation::{self, Workstation};

const BLOCK: usize = 512;
const BLOCKS: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    RawOverlay,
    RawPlain,
    ChdDiff,
    ChdCow,
    Scratch,
}

const DISKS: [(u8, Kind); 5] = [
    (1, Kind::RawOverlay),
    (2, Kind::RawPlain),
    (3, Kind::ChdDiff),
    (4, Kind::ChdCow),
    (5, Kind::Scratch),
];

/// What a fresh image holds, so a read that falls through to the base shows.
fn base_byte(kind: Kind) -> u8 {
    match kind {
        Kind::RawOverlay | Kind::RawPlain => 0xAA,
        Kind::ChdDiff | Kind::ChdCow => 0xAB,
        Kind::Scratch => 0x00,
    }
}

static SERIAL: Mutex<()> = Mutex::new(());

/// Hold this for the whole test.
fn serial() -> MutexGuard<'static, ()> {
    // The environment variable is the same for every test.
    std::env::set_var("IRIS_NO_EXIT_ON_POWEROFF", "1");
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// Where `--ci` keeps its overlays, which are named for the process and the
/// run.
fn ci_overlays() -> Vec<PathBuf> {
    let prefix = format!("iris-ci-{}-", std::process::id());
    std::fs::read_dir(std::env::temp_dir())
        .map(|rd| {
            rd.flatten()
                .filter(|e| e.file_name().to_string_lossy().starts_with(&prefix))
                .map(|e| e.path())
                .collect()
        })
        .unwrap_or_default()
}

/// An overlay's lock file is held for as long as the machine lives, and
/// holds no disk contents: Windows refuses to read a locked file, and the
/// restore must not remove it from under the machine.
fn is_overlay_lock(path: &Path) -> bool {
    path.extension().is_some_and(|e| e == "lock")
}

/// Every file the disks live in, as it was when taken.
struct Snapshot(Vec<(PathBuf, Vec<u8>)>);

impl Snapshot {
    fn take(dir: &Dir) -> Snapshot {
        let mut files = Vec::new();
        for e in std::fs::read_dir(&dir.0).unwrap().flatten().map(|e| e.path()).chain(ci_overlays()) {
            if e.is_file() && !is_overlay_lock(&e) {
                files.push((e.clone(), std::fs::read(&e).unwrap()));
            }
        }
        Snapshot(files)
    }

    /// Put the files back as they were, and remove any made since.
    fn restore(self, dir: &Dir) {
        for e in std::fs::read_dir(&dir.0).unwrap().flatten().map(|e| e.path()).chain(ci_overlays()) {
            if e.is_file() && !is_overlay_lock(&e) {
                std::fs::remove_file(e).unwrap();
            }
        }
        for (path, bytes) in self.0 {
            std::fs::write(path, bytes).unwrap();
        }
    }
}

/// A scratch directory under the container's temp dir, removed when dropped.
/// The name is kept short: the CI socket inside it must be within a UNIX socket path.
struct Dir(TempPath);

impl Dir {
    fn new(tag: &str) -> Dir {
        for f in ci_overlays() {
            let _ = std::fs::remove_file(f);
        }
        Dir(TempPath::dir(&format!("ps-{tag}")))
    }
    fn file(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        for f in ci_overlays() {
            let _ = std::fs::remove_file(f);
        }
    }
}

fn make_chd(path: &Path, fill: u8) {
    use libchdman_rs::hd::{create_from_reader, HdCreateOptions};
    use libchdman_rs::CHD_CODEC_ZLIB;
    // Big enough for chdman's geometry guess to keep every sector.
    let logical = 256 * 1024u64;
    create_from_reader(
        std::io::Cursor::new(vec![fill; logical as usize]),
        path,
        HdCreateOptions {
            logical_size: logical,
            hunk_size: 4096,
            unit_size: 512,
            codecs: [CHD_CODEC_ZLIB, 0, 0, 0],
            geometry: None,
            ident: None,
        },
        &mut |_| {},
        &|| false,
    )
    .unwrap();
}

/// The images the disks sit on, made once per test.
fn image_name(kind: Kind) -> String {
    match kind {
        // iris tells a CHD by its extension.
        Kind::ChdDiff | Kind::ChdCow => format!("{kind:?}.chd"),
        _ => format!("{kind:?}"),
    }
}

fn make_images(dir: &Dir) {
    for (_, kind) in DISKS {
        let name = image_name(kind);
        match kind {
            Kind::RawOverlay | Kind::RawPlain | Kind::Scratch => {
                std::fs::write(dir.file(&name), vec![base_byte(kind); BLOCKS * BLOCK]).unwrap();
            }
            Kind::ChdDiff | Kind::ChdCow => make_chd(&dir.file(&name), base_byte(kind)),
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Machine {
    Indy,
    Indigo2,
    Indigo2Ip28,
    O2,
    Octane,
    Tezro,
}

fn config(machine: Machine, dir: &Dir, ci: bool) -> MachineConfig {
    let mut cfg = crate::bench_runner::bench_config([32, 0, 0, 0], &crate::cpu::parts::R4400_150);
    cfg.machine.profile = match machine {
        Machine::Indy => MachineProfile::IndyIp24,
        Machine::Indigo2 => MachineProfile::Indigo2Ip22,
        Machine::Indigo2Ip28 => MachineProfile::Indigo2Ip28,
        Machine::O2 => MachineProfile::O2Ip32,
        Machine::Octane => MachineProfile::OctaneIp30,
        Machine::Tezro => MachineProfile::TezroIp53,
    };
    cfg.machine.cpu = Some(match machine {
        Machine::Indy | Machine::Indigo2 => "r4400",
        Machine::O2 => "r5000",
        Machine::Indigo2Ip28 | Machine::Octane => "r10000",
        Machine::Tezro => "r16000",
    }.into());
    // An empty PROM file keeps these tests off the embedded image.
    match machine {
        Machine::O2 => {
            std::fs::write(dir.file("prom"), vec![0u8; 512 * 1024]).unwrap();
            cfg.prom = dir.file("prom").display().to_string();
        }
        Machine::Octane => {
            std::fs::write(dir.file("prom"), vec![0u8; 1024 * 1024]).unwrap();
            cfg.prom = dir.file("prom").display().to_string();
            cfg.set_graphics(None);
        }
        Machine::Tezro => {
            std::fs::write(dir.file("prom"), vec![0u8; 1024 * 1024]).unwrap();
            cfg.prom = dir.file("prom").display().to_string();
            cfg.set_graphics(None);
            // One 1 GiB bank, and the boot flash with the other files.
            cfg.banks = crate::config::banks_from4([1024, 0, 0, 0]);
            cfg.banks_set = true;
            cfg.tezro.flash = Some(dir.file("flash").display().to_string());
            // The IOC4 ports the CI console does not take listen on TCP: any
            // free port, as for the monitor.
            crate::dev::serial_host::tests::free_ports(&mut cfg);
        }
        _ => {}
    }
    if matches!(machine, Machine::Octane) {
        cfg.banks = crate::config::banks_from4([64, 0, 0, 0]);
    }
    cfg.nvram = dir.file("nvram").display().to_string();
    cfg.nveeprom = dir.file("nveeprom").display().to_string();
    // CI mode keeps the CPU parked, gives the machine a serial backend for the
    // control socket and moves the overlays to the temporary directory.
    // Without it the machine is never started, so nothing runs. Port 0: the
    // monitor takes any free port.
    cfg.ci = ci;
    cfg.monitor_port = Some(0);
    cfg.devices.clear();
    for (id, kind) in DISKS {
        let path = dir.file(&image_name(kind)).display().to_string();
        cfg.set_disk(
            id,
            ScsiDeviceConfig {
                path,
                overlay: matches!(kind, Kind::RawOverlay | Kind::ChdCow),
                scratch: kind == Kind::Scratch,
                ..Default::default()
            },
        );
    }
    cfg
}

/// Build the machine on a thread with the stack `Machine::new` wants.
fn build(cfg: MachineConfig) -> Box<dyn Workstation> {
    workstation::build(cfg).expect("machine builds")
}

/// Run `body` on a big-stack thread, as `main` builds and drops machines.
fn on_big_stack(body: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new()
        .stack_size(64 * 1024 * 1024)
        .spawn(body)
        .unwrap()
        .join()
        .unwrap();
}

/// The SCSI buses of whichever machine this is.
fn with_buses<R>(m: &mut dyn Workstation, f: impl FnOnce(&[&ScsiBus]) -> R) -> R {
    let any = m.as_any_mut();
    if let Some(m) = any.downcast_mut::<crate::machine::Machine>() {
        return f(&m.scsi_buses());
    }
    if let Some(m) = any.downcast_mut::<crate::ip32_machine::O2Machine>() {
        let ctl = m.bus.scsi.lock().unwrap().clone();
        let buses: Vec<&ScsiBus> = ctl.iter().map(|c| c.bus()).collect();
        return f(&buses);
    }
    if let Some(m) = any.downcast_mut::<crate::ip30_machine::OctaneMachine>() {
        let buses: Vec<&ScsiBus> = m.scsi.iter().map(|c| c.bus()).collect();
        return f(&buses);
    }
    if let Some(m) = any.downcast_mut::<crate::sn::Machine<crate::dev::bedrock::Bedrock, crate::dev::bedrock_flash::Flash>>() {
        return m.with_disks(f);
    }
    panic!("unknown machine type");
}

fn cdb10(op: u8, lba: usize, blocks: usize) -> Vec<u8> {
    let l = (lba as u32).to_be_bytes();
    let n = (blocks as u16).to_be_bytes();
    vec![op, 0, l[0], l[1], l[2], l[3], 0, n[0], n[1], 0]
}

fn write_blocks(m: &mut dyn Workstation, id: u8, lba: usize, data: &[u8]) {
    assert_eq!(data.len() % BLOCK, 0);
    let req = ScsiRequest {
        cdb: cdb10(scsi_cmd::WRITE_10, lba, data.len() / BLOCK),
        data_len: ScsiDataLength::Unlimited,
        data_in: Some(data.to_vec()),
    };
    let r = with_buses(m, |b| b[0].request(id, &req)).expect("target present").expect("write ok");
    if r.status != 0 {
        let sense = ScsiRequest { cdb: vec![scsi_cmd::REQUEST_SENSE, 0, 0, 0, 18, 0], data_len: ScsiDataLength::Unlimited, data_in: None };
        let sense = with_buses(m, |b| b[0].request(id, &sense)).unwrap().unwrap();
        panic!("WRITE(10) to id {id} lba {lba} refused, status {}, sense {:02x?}", r.status, sense.data);
    }
}

fn read_disk(m: &mut dyn Workstation, id: u8) -> Vec<u8> {
    let mut out = Vec::with_capacity(BLOCKS * BLOCK);
    for lba in 0..BLOCKS {
        let req = ScsiRequest {
            cdb: cdb10(scsi_cmd::READ_10, lba, 1),
            data_len: ScsiDataLength::Unlimited,
            data_in: None,
        };
        let r = with_buses(m, |b| b[0].request(id, &req)).expect("target present").expect("read ok");
        assert_eq!(r.status, 0, "READ(10) from id {id} lba {lba} refused");
        out.extend_from_slice(&r.data);
    }
    out
}

/// What the disks should hold: starts as the images, takes each write.
struct Expect([Vec<u8>; 5]);

impl Expect {
    fn new() -> Expect {
        Expect(DISKS.map(|(_, kind)| vec![base_byte(kind); BLOCKS * BLOCK]))
    }

    /// One wave of writes to every disk: a three-block span starting at an
    /// odd block, a single block, a block of zeros over non-zero data, the
    /// last block, and (from the second wave) a rewrite of an earlier span and
    /// a final write to fresh ground.
    /// `wave` changes the bytes so a stale sector shows.
    fn write_wave(&mut self, m: &mut dyn Workstation, wave: u8) {
        for (i, (id, _)) in DISKS.iter().enumerate() {
            let mut put = |m: &mut dyn Workstation, lba: usize, data: Vec<u8>| {
                write_blocks(m, *id, lba, &data);
                self.0[i][lba * BLOCK..lba * BLOCK + data.len()].copy_from_slice(&data);
            };
            let fill = |salt: u8, blocks: usize| -> Vec<u8> {
                (0..blocks * BLOCK).map(|n| (n / BLOCK) as u8 ^ salt ^ wave.wrapping_mul(0x31)).collect()
            };
            if wave == 1 {
                put(m, 5, fill(0x11, 3));
                put(m, 0, fill(0x22, 1));
                put(m, 9, vec![0u8; BLOCK]);
                put(m, BLOCKS - 1, fill(0x33, 1));
            } else if wave >= 3 {
                // Later sessions write ground no earlier one has, so a
                // sector record that was not saved shows.
                put(m, 44 + (wave as usize - 3) * 4, fill(0x88, 2));
            } else {
                // Rewrite part of the first wave's span, and add more.
                put(m, 6, fill(0x44, 2));
                put(m, 9, fill(0x66, 1));
                put(m, 20, fill(0x55, 4));
                // Last, and a part of the disk nothing has touched: what a
                // disk that holds writes back would lose.
                put(m, 40, fill(0x77, 1));
            }
        }
    }

    fn check(&self, m: &mut dyn Workstation, what: &str) {
        for (i, (id, kind)) in DISKS.iter().enumerate() {
            let got = read_disk(m, *id);
            if got != self.0[i] {
                let bad: Vec<usize> = (0..BLOCKS).filter(|b| got[b * BLOCK..(b + 1) * BLOCK] != self.0[i][b * BLOCK..(b + 1) * BLOCK]).collect();
                panic!("{what}: disk id {id} ({kind:?}) lost guest writes; blocks that differ: {bad:?}");
            }
        }
    }
}

// ---- ways out ---------------------------------------------------------

#[derive(Clone, Copy, Debug)]
enum Exit {
    /// The guest switches itself off: the machine-events thread flushes.
    PowerOff,
    /// `quit` over the CI socket.
    CiQuit,
    /// `quit` typed at the terminal console: the monitor hangs up.
    ConsoleQuit,
    /// SIGTERM, which is what Ctrl-C at the terminal (SIGINT) or a `kill`
    /// comes to once `main` has installed its handler.
    Signal,
    /// `main` returning, which is what closing the window comes to.
    MainReturn,
    /// The machine dropped.
    Drop,
}

/// Wait for a suppressed `exit_process` (see `workstation`) to have run.
fn wait_for_exit_request(before: usize) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while workstation::EXIT_REQUESTS.load(Ordering::SeqCst) == before {
        assert!(std::time::Instant::now() < deadline, "the exit never ran");
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

/// The guest's own power-off, down the device path each machine has.
fn guest_power_off(m: &mut dyn Workstation) {
    use crate::dev::ioc3::reg;
    use crate::pci::PciFunction;
    use crate::traits::BusDevice;
    let any = m.as_any_mut();
    if let Some(m) = any.downcast_mut::<crate::machine::Machine>() {
        // The IOC's front-panel latch sends this; the chip needs a bus cycle
        // the tests have no cheap way to make.
        m.event_tx.send(crate::traits::MachineEvent::PowerOff).unwrap();
    } else if let Some(m) = any.downcast_mut::<crate::ip32_machine::O2Machine>() {
        // The clock's extended control register, in bank 1, as the PROM sets it.
        let rtc = &m.bus.mace.rtc;
        rtc.write8((0x0a << 8) | 7, 0x10);
        rtc.write8((0x4a << 8) | 7, 0x08);
    } else if let Some(m) = any.downcast_mut::<crate::ip30_machine::OctaneMachine>() {
        let w8 = |a: u32, v: u8| m.ioc3.bar_write(0, a ^ 3, v as u32, 1);
        w8(reg::BYTEBUS_DEV1, 0x0a);
        w8(reg::BYTEBUS_DEV2, 0x10);
        w8(reg::BYTEBUS_DEV1, 0x4a);
        w8(reg::BYTEBUS_DEV2, 0x08);
    } else if let Some(m) = any.downcast_mut::<crate::sn::Machine<crate::dev::bedrock::Bedrock, crate::dev::bedrock_flash::Flash>>() {
        // The L1 console, which the CI connection drives: Ctrl-T escapes to
        // the L1's prompt for one command, and a console power down takes a
        // second `pwr d` to confirm. The L1 then reports the shutdown that
        // IRIX's power-down request also ends in.
        m.inject_serial_console(b"\x14pwr d\r\x14pwr d\r");
    } else {
        panic!("unknown machine type");
    }
}

/// Where the CI server listens: a Unix socket in `dir`, or on Windows, which
/// has no Unix sockets in std, a free localhost port.
fn ci_socket(dir: &Dir) -> String {
    if cfg!(unix) {
        dir.file("ci.sock").display().to_string()
    } else {
        let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        format!("127.0.0.1:{port}")
    }
}

fn ci_send(path: &str, line: &str) -> String {
    use std::io::{BufRead, Write};
    #[cfg(unix)]
    let mut s = std::os::unix::net::UnixStream::connect(path).unwrap();
    #[cfg(not(unix))]
    let mut s = std::net::TcpStream::connect(path).unwrap();
    s.write_all(line.as_bytes()).unwrap();
    s.write_all(b"\n").unwrap();
    let mut reply = String::new();
    std::io::BufReader::new(s).read_line(&mut reply).unwrap();
    reply
}

/// End the session `exit`'s way, and leave the files as that exit leaves them:
/// the machine is dropped, but what a process that ended there would have left
/// on disk is put back (see the module comment). `Exit::Drop` leaves what the
/// drop writes.
fn end_session(mut m: Box<dyn Workstation>, exit: Exit, dir: &Dir) {
    let before = workstation::EXIT_REQUESTS.load(Ordering::SeqCst);
    let at_exit = match exit {
        Exit::PowerOff => {
            guest_power_off(&mut *m);
            wait_for_exit_request(before);
            Snapshot::take(dir)
        }
        Exit::CiQuit => {
            let sock = ci_socket(dir);
            let _server = crate::ci::start_server(&mut *m, &sock).unwrap();
            let reply = ci_send(&sock, r#"{"cmd":"quit"}"#);
            assert!(reply.contains("\"ok\":true"), "quit refused: {reply}");
            // The reply promises the disks are already safe, before the
            // process goes: take them now.
            let at_reply = Snapshot::take(dir);
            wait_for_exit_request(before);
            at_reply
        }
        Exit::ConsoleQuit => {
            use std::io::Write;
            let addr = m.monitor_addr().expect("monitor is listening");
            let slot = m.machine_slot();
            let mut s = std::net::TcpStream::connect(addr).unwrap();
            let relay = crate::machine::Machine::relay_monitor_output(s.try_clone().unwrap(), workstation::console_quit(slot));
            s.write_all(b"quit\n").unwrap();
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
            while !relay.is_finished() {
                assert!(std::time::Instant::now() < deadline, "the monitor never hung up");
                std::thread::sleep(std::time::Duration::from_millis(10));
            }
            relay.join().unwrap();
            Snapshot::take(dir)
        }
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        Exit::Signal => {
            workstation::exit_on_signal(m.machine_slot());
            // SAFETY: raise(3) sends the signal to this process.
            unsafe { libc::raise(libc::SIGTERM) };
            wait_for_exit_request(before);
            Snapshot::take(dir)
        }
        #[cfg(not(any(target_os = "linux", target_os = "macos")))]
        Exit::Signal => unreachable!("no exit signals on this platform"),
        Exit::MainReturn => {
            let _ = workstation::stop_and_flush(&mut *m, "exit");
            Snapshot::take(dir)
        }
        Exit::Drop => {
            drop(m);
            return;
        }
    };
    drop(m);
    at_exit.restore(dir);
}

/// Sessions in turn over the same files, each ended by the next of `exits`
/// (with a guest reset before it when `reset_between`), each followed by a
/// check that everything written so far reads back on the next boot.
fn round_trip(machine: Machine, exits: &[Exit], reset_between: bool, ci: bool) {
    let _serial = serial();
    let exits = exits.to_vec();
    let tag = format!("{machine:?}-{exits:?}-{reset_between}-{ci}");
    on_big_stack(move || {
        let dir = Dir::new(&tag);
        make_images(&dir);
        let cfg = config(machine, &dir, ci);
        let mut expect = Expect::new();
        for (n, exit) in exits.iter().enumerate() {
            let mut m = build(cfg.clone());
            expect.check(&mut *m, &format!("boot {n}, after {:?}", exits.get(n.wrapping_sub(1))));
            m.register_system_controller();
            if ci {
                m.start();
            }
            expect.write_wave(&mut *m, n as u8 * 2 + 1);
            expect.check(&mut *m, "same session, before exit");
            if reset_between {
                // A guest reboot: the hardware goes back to power-on and the
                // disks stay.
                m.reset();
                expect.check(&mut *m, "after the reset");
            }
            expect.write_wave(&mut *m, n as u8 * 2 + 2);
            end_session(m, *exit, &dir);
        }
        let mut last = build(cfg);
        expect.check(&mut *last, &format!("last boot, after {:?}", exits.last()));
    });
}

/// Every machine: the ways out that reach its own `flush_disks` and `Drop`.
/// The power-off is the guest's, down that machine's device path.
macro_rules! machines {
    ($($name:ident: $machine:expr;)*) => {$(
        #[test]
        fn $name() {
            round_trip($machine, &[Exit::PowerOff, Exit::Drop], false, true)
        }
    )*};
}

/// The front-end's read hook sees each disk as the guest left it, diffs and
/// overlays included, from any byte offset, and knows its size.
fn read_hook(machine: Machine) {
    let _serial = serial();
    let tag = format!("{machine:?}-read-hook");
    on_big_stack(move || {
        let dir = Dir::new(&tag);
        make_images(&dir);
        let mut m = build(config(machine, &dir, true));
        let mut expect = Expect::new();
        expect.write_wave(&mut *m, 1);
        for (i, (id, kind)) in DISKS.iter().enumerate() {
            // The CHDs are bigger than the part the waves write.
            let size = match kind {
                Kind::ChdDiff | Kind::ChdCow => 256 * 1024,
                _ => BLOCKS * BLOCK,
            };
            assert_eq!(m.disk_size(0, *id), Some(size as u64), "{machine:?} id {id} ({kind:?})");
            for (at, len) in [(0, BLOCKS * BLOCK), (3, 1000), (BLOCK - 1, 2 * BLOCK + 2)] {
                let mut got = vec![0u8; len];
                m.read_disk(0, *id, at as u64, &mut got).unwrap();
                assert!(got == expect.0[i][at..at + len], "{machine:?} id {id} ({kind:?}): {len} bytes at {at}");
            }
        }
        assert!(m.read_disk(0, 9, 0, &mut [0u8; 4]).is_err(), "nothing at id 9");
        assert!(m.read_disk(7, 1, 0, &mut [0u8; 4]).is_err(), "no bus 7");
        end_session(m, Exit::Drop, &dir);
    });
}

macro_rules! read_hooks {
    ($($name:ident: $machine:expr;)*) => {$(
        #[test]
        fn $name() {
            read_hook($machine)
        }
    )*};
}

read_hooks! {
    indy_read_hook: Machine::Indy;
    indigo2_read_hook: Machine::Indigo2;
    o2_read_hook: Machine::O2;
    octane_read_hook: Machine::Octane;
    tezro_read_hook: Machine::Tezro;
}

machines! {
    indy_power_off_then_drop: Machine::Indy;
    indigo2_power_off_then_drop: Machine::Indigo2;
    indigo2_ip28_power_off_then_drop: Machine::Indigo2Ip28;
    o2_power_off_then_drop: Machine::O2;
    octane_power_off_then_drop: Machine::Octane;
    tezro_power_off_then_drop: Machine::Tezro;
}

// The other ways out are the same code on every machine; the Indy runs them.

#[test]
fn ci_quit() {
    round_trip(Machine::Indy, &[Exit::CiQuit], false, true)
}

#[test]
fn console_quit() {
    round_trip(Machine::Indy, &[Exit::ConsoleQuit], false, true)
}

/// Ctrl-C or `kill` at the terminal. The handler stays installed for the rest
/// of the test process; nextest gives each test its own.
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn signal() {
    round_trip(Machine::Indy, &[Exit::Signal], false, true)
}

/// `main` returning, and a drop, on a machine that was never started and
/// keeps its overlays beside the images, as an interactive run does.
#[test]
fn plain_main_return_then_drop() {
    round_trip(Machine::Indy, &[Exit::MainReturn, Exit::Drop], false, false)
}

/// A built machine's monitor answers `devices` and `config show` from the config the machine was built with.
#[test]
fn a_built_machines_monitor_answers_devices_and_config_show() {
    use std::io::{Read, Write};
    let _serial = serial();
    on_big_stack(|| {
        let dir = Dir::new("monitor-devices");
        make_images(&dir);
        let m = build(config(Machine::Indy, &dir, false));
        let monitor = m.monitor().clone();
        monitor.clone().start_server("127.0.0.1:0".to_string());
        let addr = (0..500).find_map(|_| monitor.bound_addr().or_else(|| { std::thread::sleep(std::time::Duration::from_millis(10)); None })).expect("bound");
        let mut s = std::net::TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(std::time::Duration::from_secs(5))).unwrap();
        s.write_all(b"devices\nconfig show\nquit\n").unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).unwrap();
        monitor.shutdown();
        assert!(out.contains("c0 (scsi0)") && out.contains("built-in") && out.contains("SCC channel B (console)") && out.contains("profile = \"indy_ip24\""), "{out}");
    });
}

/// A `--ci` run boots its disks from the images, not from an overlay an
/// earlier run of the same process ID left in the temporary directory.
#[test]
fn a_ci_run_ignores_an_earlier_runs_overlay() {
    let _serial = serial();
    on_big_stack(|| {
        let dir = Dir::new("earlier-run");
        make_images(&dir);
        let earlier = std::env::temp_dir().join(format!("iris-ci-{}-0-scsi1.overlay", std::process::id()));
        std::fs::write(&earlier, vec![0xeeu8; BLOCKS * BLOCK]).unwrap();
        let mut record = (BLOCKS as u64).to_le_bytes().to_vec();
        for lba in 0..BLOCKS as u64 {
            record.extend_from_slice(&lba.to_le_bytes());
        }
        std::fs::write(crate::cow_disk::sidecar_path_for(&earlier), record).unwrap();
        let mut m = build(config(Machine::Indy, &dir, true));
        Expect::new().check(&mut *m, "a fresh --ci run");
        drop(m);
        assert!(earlier.exists(), "the earlier run's overlay is left alone");
    });
}

/// A `--ci-socket` path that names a file other than a socket is refused
/// and the file kept, and a socket another iris answers on is not taken
/// over.
#[cfg(unix)]
#[test]
fn a_ci_socket_path_only_replaces_a_dead_socket() {
    let _serial = serial();
    on_big_stack(|| {
        let dir = Dir::new("ci-sock-file");
        make_images(&dir);
        let mut m = build(config(Machine::Indy, &dir, true));
        let sock = ci_socket(&dir);
        std::fs::write(&sock, b"keep").unwrap();
        assert!(crate::ci::start_server(&mut *m, &sock).is_err(), "a plain file is not replaced");
        assert_eq!(std::fs::read(&sock).unwrap(), b"keep");
        std::fs::remove_file(&sock).unwrap();
        let live = std::os::unix::net::UnixListener::bind(&sock).unwrap();
        assert!(crate::ci::start_server(&mut *m, &sock).is_err(), "a live socket is not taken over");
        drop(live);
        let server = crate::ci::start_server(&mut *m, &sock).expect("a dead socket is replaced");
        drop(server);
        drop(m);
    });
}

/// A guest reboot first changes what the exit has to cover.
#[test]
fn reset_then_power_off() {
    round_trip(Machine::Indy, &[Exit::PowerOff], true, true)
}

/// A machine that records the order of its `stop` and `flush_disks` calls.
struct Probe(Box<dyn Workstation>, std::sync::Arc<std::sync::Mutex<Vec<&'static str>>>);

impl Workstation for Probe {
    fn start(&mut self) { self.0.start() }
    fn stop(&mut self) {
        self.1.lock().unwrap().push("stop");
        self.0.stop()
    }
    fn reset(&mut self) { self.0.reset() }
    fn restart_peripherals(&mut self) { self.0.restart_peripherals() }
    fn cpu_start(&self) { self.0.cpu_start() }
    fn cpu_is_running(&self) -> bool { self.0.cpu_is_running() }
    fn machine_slot(&mut self) -> workstation::MachineSlot { self.0.machine_slot() }
    fn register_system_controller(&mut self) { self.0.register_system_controller() }
    fn monitor(&self) -> &std::sync::Arc<crate::monitor::Monitor> { self.0.monitor() }
    fn lifecycle(&self) -> crate::machine_state::GuestState { self.0.lifecycle() }
    fn set_lifecycle(&mut self, state: crate::machine_state::GuestState) { self.0.set_lifecycle(state) }
    fn display(&self, n: usize) -> Option<std::sync::Arc<dyn crate::gfx_display::GfxDisplay>> { self.0.display(n) }
    fn get_ps2(&self) -> std::sync::Arc<crate::dev::ps2::Ps2Controller> { self.0.get_ps2() }
    fn register_monitor_device(&self, device: std::sync::Arc<dyn crate::traits::Device>) { self.0.register_monitor_device(device) }
    fn get_timer_manager(&self) -> std::sync::Arc<crate::hptimer::TimerManager> { self.0.get_timer_manager() }
    fn get_cpu_debug(&self) -> std::sync::Arc<dyn crate::gdb_stub::CpuDebug> { self.0.get_cpu_debug() }
    fn fasttick_count(&self) -> std::sync::Arc<std::sync::atomic::AtomicU64> { self.0.fasttick_count() }
    fn get_ci_serial(&self) -> Option<std::sync::Arc<crate::dev::serial_host::CiSerialBackend>> { self.0.get_ci_serial() }
    fn inject_serial_console(&self, bytes: &[u8]) { self.0.inject_serial_console(bytes) }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any { self.0.as_any_mut() }
    fn flush_disks(&self) -> std::io::Result<()> {
        self.1.lock().unwrap().push("flush");
        self.0.flush_disks()
    }
}

/// `stop_and_flush` itself: flush, stop, flush. Flushing first is for a stop
/// that hangs, flushing after for the writes a running stop lets through.
#[test]
fn stop_and_flush_flushes_before_and_after_the_stop() {
    let _serial = serial();
    on_big_stack(|| {
        let dir = Dir::new("order");
        make_images(&dir);
        let log = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let mut m = Probe(build(config(Machine::Indy, &dir, false)), log.clone());
        let _ = workstation::stop_and_flush(&mut m, "test");
        assert_eq!(*log.lock().unwrap(), ["flush", "stop", "flush"]);
    });
}

/// The O2's own `stop` leaves its disks durable, not only the exits that call
/// `stop_and_flush`.
#[test]
fn o2_stop_flushes_its_disks() {
    let _serial = serial();
    on_big_stack(|| {
        let dir = Dir::new("o2-stop");
        make_images(&dir);
        let cfg = config(Machine::O2, &dir, true);
        let mut m = build(cfg.clone());
        let mut expect = Expect::new();
        expect.write_wave(&mut *m, 1);
        m.stop();
        let at_stop = Snapshot::take(&dir);
        drop(m);
        at_stop.restore(&dir);
        let mut next = build(cfg);
        expect.check(&mut *next, "next boot after the O2's stop");
    });
}

/// The O2 has a second way to switch off, for a machine nothing is
/// listening to: its service loop flushes the buses and exits itself.
#[test]
fn o2_service_loop_power_off_without_a_controller() {
    let _serial = serial();
    on_big_stack(|| {
        let dir = Dir::new("o2-fallback");
        make_images(&dir);
        let cfg = config(Machine::O2, &dir, true);
        let mut m = build(cfg.clone());
        // No register_system_controller.
        m.start();
        let mut expect = Expect::new();
        expect.write_wave(&mut *m, 1);
        let before = workstation::EXIT_REQUESTS.load(Ordering::SeqCst);
        guest_power_off(&mut *m);
        wait_for_exit_request(before);
        let at_exit = Snapshot::take(&dir);
        drop(m);
        at_exit.restore(&dir);

        let mut next = build(cfg);
        expect.check(&mut *next, "next boot after the O2 service loop's own power-off");
    });
}

// ---- guard: no way out of the process skips the flush -------------------

/// Every `std::process::exit` in the library goes through
/// `workstation::exit_process`, which makes its caller say how the disks are
/// flushed. A new exit anywhere else in the machine and device code fails
/// here until it does the same (or, if it truly cannot touch a disk, is
/// added to the list below with the reason).
#[test]
fn no_process_exit_bypasses_the_flush() {
    // File (under src/) -> exits allowed in it, and why.
    let allowed: &[(&str, usize, &str)] = &[
        ("workstation.rs", 1, "exit_process itself"),
        // Machine::new's two startup failures, before a guest has run. An IMPACT
        // raster backend that will not start is returned as an error instead.
        ("machine.rs", 2, "bad SCSI configuration: disks or DaynaPorts that will not attach"),
        // The bare-metal test device ends the run with the guest's exit code.
        ("dev/testdev.rs", 1, "bare-metal test device, a harness only"),
        // Command-line and configuration front ends: nothing is running yet.
        ("config.rs", 16, "command-line and configuration errors, the --validate result, --machine, --device, --list-slots, --config-dump and leaving --tui"),
        ("iris_ci_main.rs", 1, "the iris-ci client"),
        ("crash_diag.rs", 1, "fatal-signal handler: the process is already dying"),
    ];
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    // The crates split out of this one hold device and machine code too; their
    // files are listed by their path from the workspace root.
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let crates = ["iris-base", "iris-mem", "iris-cpu", "iris-display", "iris-gr2", "iris-kona", "iris-crime", "iris-mgras", "iris-odyssey", "iris-ng1"];
    let mut found: Vec<(PathBuf, usize)> = Vec::new();
    fn walk(dir: &Path, root: &Path, found: &mut Vec<(PathBuf, usize)>) {
        for e in std::fs::read_dir(dir).unwrap() {
            let p = e.unwrap().path();
            if p.is_dir() {
                // The binaries are programs of their own.
                if p.file_name().unwrap() != "bin" {
                    walk(&p, root, found);
                }
            } else if p.extension().is_some_and(|x| x == "rs") {
                let text = std::fs::read_to_string(&p).unwrap();
                let rel = p.strip_prefix(root).unwrap().to_path_buf();
                if rel.ends_with("exit_persistence_tests.rs") {
                    continue;
                }
                let n = text
                    .lines()
                    .filter(|l| !l.trim_start().starts_with("//"))
                    .filter(|l| l.contains("process::exit("))
                    .count();
                if n > 0 {
                    found.push((rel, n));
                }
            }
        }
    }
    walk(&root, &root, &mut found);
    for c in crates {
        let mut theirs = Vec::new();
        let src = manifest.join(c).join("src");
        walk(&src, &src, &mut theirs);
        found.extend(theirs.into_iter().map(|(rel, n)| (Path::new(c).join("src").join(rel), n)));
    }
    // main: its exits before the machine starts are configuration errors. The
    // two after it (the CI and VNC servers failing to come up) leave a machine
    // that has not run a guest.
    let main = std::fs::read_to_string(root.join("main.rs")).unwrap();
    let started = &main[main.find("machine.start();").expect("main starts the machine")..];
    let started = &started[..started.find("fn start_perfetto").unwrap()];
    let after_start = started.lines().filter(|l| !l.trim_start().starts_with("//") && l.contains("process::exit(")).count();
    assert_eq!(after_start, 2, "main.rs exits after the machine starts; each must flush through exit_process");
    for (file, n) in &found {
        if file == Path::new("main.rs") {
            continue;
        }
        let ok = allowed.iter().any(|(f, max, _)| Path::new(f) == file && n <= max);
        assert!(
            ok,
            "{} calls std::process::exit {n} time(s). Machine and device code must end the process through \
             workstation::exit_process so the disks are flushed first; if this one cannot touch a disk, add it to \
             this test's list with the reason.",
            file.display()
        );
    }
    // A listed file that no longer exits should leave the list, so the list
    // does not grow stale slack another exit could hide in.
    for (f, max, why) in allowed {
        let n = found.iter().find(|(file, _)| file == Path::new(f)).map_or(0, |(_, n)| *n);
        assert_eq!(n, *max, "{f} ({why}) now has {n} exits, the list says {max}");
    }
}

/// `main` hands Ctrl-C and `kill` to the handler that flushes, once the
/// machine is running. The binary cannot be run here, so look for the call.
#[test]
fn main_flushes_on_a_signal() {
    let main = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("src/main.rs")).unwrap();
    let code: String = main.lines().filter(|l| !l.trim_start().starts_with("//")).collect::<Vec<_>>().join("\n");
    let started = code.find("machine.start();").expect("main starts the machine");
    assert!(
        code[started..].contains("exit_on_signal(machine.machine_slot())"),
        "main must install the signal handler that flushes the disks"
    );
}

/// `main` ends with the stop-and-flush after the window closes. The binary
/// cannot be run here, so look for the call after the event loop returns.
#[test]
fn main_flushes_after_the_window_closes() {
    let main = std::fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("src/main.rs")).unwrap();
    let code: String = main.lines().filter(|l| !l.trim_start().starts_with("//")).collect::<Vec<_>>().join("\n");
    let run = code.find("ui.run(event_loop)").expect("main runs the window");
    let tail = &code[run..];
    assert!(
        tail.contains("stop_and_flush(&mut *machine"),
        "main must stop and flush the machine after the window closes"
    );
}
