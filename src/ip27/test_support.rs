//! What the IP27 machine tests share: a scratch directory, a PROM stand-in, the
//! base configuration and a PCI function with nothing behind it.

use crate::config::{MachineConfig, MachineProfile};
use crate::cpu::parts;
use std::path::Path;

pub(crate) use crate::display_stop_tests::big_stack;

/// A headless `profile` with `nodes` node boards, 64 MB each, no network and
/// one disk. The serial ports are 0, so a machine that serves them takes a
/// free port of its own rather than one a test bound and let go; the monitor
/// port stays unset because no test starts a machine.
pub(crate) fn config(profile: MachineProfile, dir: &Path, nodes: u8) -> MachineConfig {
    let mut cfg = crate::sn::tests::headless(dir, profile);
    cfg.set_cpu(&parts::R10000_180);
    match profile {
        MachineProfile::Origin200Ip29 => assert_eq!(nodes, 1, "an Origin 200 has one node"),
        MachineProfile::Origin2000Ip27 => cfg.origin2000.nodes = nodes,
        MachineProfile::Onyx2Ip27 => cfg.onyx2.nodes = nodes,
        _ => panic!("{profile:?} is not an IP27 machine"),
    }
    cfg.banks = [64, 0, 0, 0, 0, 0, 0, 0];
    let disk = dir.join("disk.raw");
    std::fs::write(&disk, vec![0u8; 4 << 20]).unwrap();
    cfg.devices.clear();
    cfg.set_disk(1, toml::from_str(&format!("path = {:?}\noverlay = true", disk.to_string_lossy())).unwrap());
    cfg
}

/// A PCI function with nothing behind it but the DMA and interrupt line the
/// Bridge hands it.
pub(crate) struct Card {
    pub(crate) state: crate::pci::PciFunctionState,
}

impl Card {
    pub(crate) fn new() -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            state: crate::pci::PciFunctionState::new(crate::pci::PciConfig::new(
                0x1234,
                0x5678,
                0x01_0000,
                1,
                [crate::pci::Bar::Unused; 6],
                crate::pci::PCI_INTA,
            )),
        })
    }
}

impl crate::pci::PciFunction for Card {
    fn state(&self) -> &crate::pci::PciFunctionState {
        &self.state
    }
    fn bar_read(&self, _bar: usize, _off: u32, _width: usize) -> u32 {
        0
    }
    fn bar_write(&self, _bar: usize, _off: u32, _val: u32, _width: usize) {}
}

/// The machine `cfg`'s profile names, built as `workstation::build` builds it.
pub(crate) fn machine(cfg: &MachineConfig) -> Result<crate::sn::Machine<crate::dev::hub::Hub, crate::dev::node_flash::NodeFlash>, String> {
    use crate::{ip27_machine, ip29_machine};
    match cfg.machine.profile {
        MachineProfile::Origin200Ip29 => crate::ip27::machine(cfg, ip29_machine::node_specs, ip29_machine::build_io),
        _ => crate::ip27::machine(cfg, ip27_machine::node_specs, ip27_machine::build_io),
    }
}

/// A PROM stand-in that counts in `t1` and stores the count round a 4 KiB ring of cached memory
/// at 0x1000, forever. The IP27 PROM itself first runs from its cache, which a snapshot does not
/// carry, for longer than a test can step.
pub(crate) fn counting_prom(dir: &Path) -> String {
    const LOOP: [u32; 8] = [
        0x3c08_8000, // lui   t0, 0x8000
        0x3508_1000, // ori   t0, t0, 0x1000
        0x2529_0001, // addiu t1, t1, 1
        0x312a_0ffc, // andi  t2, t1, 0xffc
        0x010a_5821, // addu  t3, t0, t2
        0xad69_0000, // sw    t1, 0(t3)
        0x1000_fffb, // b     the addiu
        0x0000_0000, // nop
    ];
    let mut prom = crate::sn::tests::prom();
    for (i, w) in LOOP.iter().enumerate() {
        prom[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
    }
    let path = dir.join("counting.bin");
    std::fs::write(&path, prom).unwrap();
    path.to_string_lossy().into_owned()
}

/// The path to the first value that differs between two states, with both values.
pub(crate) fn first_difference(at: &str, a: &toml::Value, b: &toml::Value) -> Option<String> {
    match (a, b) {
        (toml::Value::Table(x), toml::Value::Table(y)) => {
            let keys: std::collections::BTreeSet<_> = x.keys().chain(y.keys()).collect();
            keys.into_iter().find_map(|k| match (x.get(k), y.get(k)) {
                (Some(p), Some(q)) => first_difference(&format!("{at}.{k}"), p, q),
                (p, q) => Some(format!("{at}.{k}: {p:?} / {q:?}")),
            })
        }
        (toml::Value::Array(x), toml::Value::Array(y)) if x.len() == y.len() => {
            x.iter().zip(y).enumerate().find_map(|(i, (p, q))| first_difference(&format!("{at}[{i}]"), p, q))
        }
        _ => (a != b).then(|| format!("{at}: {a} / {b}")),
    }
}

/// Run a one-node `profile` machine of `cpus` processors some way, save, restore into a fresh
/// machine: every processor, the node's memory and back doors, the node flash and every device's
/// state come back exactly, and both machines agree as they run on.
pub(crate) fn a_restored_machine_continues(profile: MachineProfile, cpus: u8) {
    use crate::sn::NodeSnapshot;
    use crate::traits::BusDevice;
    use crate::workstation::Workstation;
    type Ip27 = crate::sn::Machine<crate::dev::hub::Hub, crate::dev::node_flash::NodeFlash>;
    big_stack(move || {
        let dir = crate::test_temp::TempPath::dir(&format!("ip27-snapshot-{}-{cpus}", profile.name()));
        let mut cfg = config(profile, &dir, 1);
        cfg.prom = counting_prom(&dir);
        cfg.machine.cpus = Some(cpus);
        let saves = dir.join("saves");
        let run = |m: &Ip27, n: u64| {
            for _ in 0..4 {
                for c in &m.node_cpus[0] {
                    c.step_n_inline(n).unwrap();
                }
            }
        };
        let all = |m: &Ip27| {
            let mut h = blake3::Hasher::new();
            for (_, words) in m.nodes[0].chip.memory() {
                // SAFETY: a byte view of the same words.
                h.update(unsafe { std::slice::from_raw_parts(words.as_ptr() as *const u8, words.len() * 4) });
            }
            (m.node_cpus[0].iter().map(|c| c.save_state()).collect::<Vec<_>>(), h.finalize())
        };
        let board = |m: &Ip27| m.capture().unwrap().state("board").unwrap().clone();
        let mut a = machine(&cfg).unwrap();
        assert_eq!(a.snapshot_refusal(), None);
        run(&a, 50_000);
        let ring = a.nodes[0].chip.decode.physical().read32(0x1000 + 4 * 100).data;
        assert_ne!(ring, 0, "the loop stores its count");
        crate::snapshot::save_in(&mut a, &saves, "s").unwrap();
        let manifest = crate::snapshot::Snapshot::new(saves.join("s")).read_manifest().unwrap().unwrap();
        assert_eq!(manifest.machine.as_deref(), Some(profile.name()));
        assert_eq!(manifest.cpus, usize::from(cpus));
        assert!(saves.join("s/flash.bin").exists(), "the node flash's contents");
        let saved = (all(&a), board(&a));
        crate::dev::serial_host::tests::free_ports(&mut cfg);
        let mut b = machine(&cfg).unwrap();
        let snap = crate::snapshot::read(&b, &saves, "s").unwrap();
        // As a restore does: the machine stopped, so its clock holds at the loaded reading.
        b.stop();
        b.apply_image(&snap.image).unwrap();
        assert_eq!(first_difference("board", &board(&b), &saved.1), None, "the restore puts back every device");
        assert_eq!(all(&b).1, saved.0.1, "the restore puts back memory");
        for (n, (b, a)) in all(&b).0.iter().zip(&saved.0.0).enumerate() {
            assert_eq!(first_difference(&format!("cpu{n}"), b, a), None, "the restore puts back each processor");
        }
        run(&a, 25_000);
        run(&b, 25_000);
        assert_eq!(all(&a), all(&b));
    });
}
