use clap::{CommandFactory, FromArgMatches, Parser, ValueEnum};
use serde::{Deserialize, Serialize};
use std::net::Ipv4Addr;

use crate::cpu::parts::{self, Part};
use crate::dev::serial_dev::{MidiPlug, SerialDeviceConfig};
use crate::devices::{BoardConfig, ConfiguredDevice, DeviceModel};
use crate::topology::{scsi_target, DevicePlacement};

pub(crate) mod legacy;
mod write;
pub use write::Dump;

/// Every memory bank size in MB, for the front-ends' menus; `bank_sizes` says
/// which of them a machine takes.
pub const VALID_BANK_SIZES: &[u32] = &[0, 8, 16, 32, 64, 128, 256, 512, 1024, 2048];
/// Bank sizes expressible by the MC family. IP22/IP24 validation restricts
/// these to 128 MB; IP28 can also use 256 and 512 MB banks.
const MC_BANK_SIZES: &[u32] = &[0, 8, 16, 32, 64, 128, 256, 512];

/// What sits at a SCSI id. `cdrom = true` remains the historical spelling for
/// `kind = "cdrom"`; either works and they mean the same thing.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "lowercase")]
pub enum ScsiKind {
    /// Hard disk (raw image, CHD, or COW overlay).
    #[default]
    Disk,
    /// CD-ROM drive (may start with an empty tray).
    Cdrom,
    /// DaynaPort SCSI/Link — a SCSI-attached Ethernet adapter. Has no disk
    /// image at all. Built in; attach it with `kind = "daynaport"`.
    Daynaport,
}

impl ScsiKind {
    fn is_default(&self) -> bool { *self == ScsiKind::Disk }

    pub fn label(self) -> &'static str {
        match self {
            Self::Disk => "Hard disk",
            Self::Cdrom => "CD-ROM",
            Self::Daynaport => "DaynaPort SCSI/Link",
        }
    }
}

/// Configuration for a single SCSI device.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScsiDeviceConfig {
    /// Path to the disk image or ISO file (primary/current disc).
    /// For CD-ROMs this may be omitted (defaults to empty string) to start the
    /// drive with an empty tray; media can be loaded at runtime.
    #[serde(default)]
    pub path: String,
    /// Additional ISO images for CD-ROM changers (ignored for HDD).
    #[serde(default)]
    pub discs: Vec<String>,
    /// true = CD-ROM, false = hard disk. Kept for compatibility: it is the
    /// original spelling of `kind = "cdrom"` and every existing config uses it.
    /// Use `kind` for anything that is not a disk or a CD-ROM.
    #[serde(default)]
    pub cdrom: bool,
    /// Target type. Defaults to `disk`; `cdrom = true` still selects a CD-ROM
    /// on its own. Read it through [`ScsiDeviceConfig::kind`] rather than
    /// directly, so the two spellings stay reconciled.
    #[serde(default, rename = "kind", skip_serializing_if = "ScsiKind::is_default")]
    pub kind_field: ScsiKind,
    /// DaynaPort only: explicit MAC address, e.g. `"00:80:19:12:34:56"`.
    /// Default is derived from the SCSI id so two targets never collide.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mac: Option<String>,
    /// DaynaPort only: NAT subnet in CIDR notation for *this* target's gateway,
    /// e.g. `"192.168.10.0/24"`. Each DaynaPort runs its own NAT engine, so
    /// this must differ from the machine-wide `nat_subnet` used by `ec0`.
    /// Gateway gets host .1, the guest gets host .2.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subnet: Option<String>,
    /// Hard disks only: the disk's write cache, as the caching mode page's WCE
    /// bit. `true` (the default) reports it on: a plain write is complete once
    /// the host has it, SYNCHRONIZE CACHE and FUA store what came before them,
    /// and a background sync follows about 5 s after a write. A host crash or
    /// power loss can lose that much. IRIX never sends SYNCHRONIZE CACHE or FUA, so it
    /// cannot force a write out. `false` reports it off and stores every write
    /// on the host's disk before the command completes, like the drives SGI
    /// shipped; it is slower. A guest can change the bit with MODE SELECT.
    /// STORAGE.md says what each setting loses.
    #[serde(default = "default_write_cache")]
    pub write_cache: bool,
    /// Enable copy-on-write overlay. Base image is never modified; writes go to
    /// `{path}.overlay`. Delete the overlay file to reset to clean state.
    #[serde(default)]
    pub overlay: bool,
    /// Scratch volume: a host-controlled raw block device used for file
    /// injection/extraction without networking. iris auto-creates a zero-filled
    /// file at `path` if it doesn't exist (size = `size_mb`, default 64). The
    /// CI socket exposes scratch-write/read/clear/info to mutate it from the
    /// host side. No filesystem is imposed: callers can write a tar stream and
    /// the guest reads it with `dd if=/dev/rdsk/dks0dNvh | tar xf -`.
    /// Implies !cdrom && !overlay (the volume must be host-writable directly).
    #[serde(default)]
    pub scratch: bool,
    /// Size in MB for an auto-created scratch volume. Ignored when the file
    /// already exists or `scratch=false`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_mb: Option<u32>,
}

/// The disk number the GUI and the disc changer use for `id` on `controller`: the id
/// itself on controller 0, 16 + id on controller 1. Sixteen slots per
/// controller, as SCSI ids go.
pub fn scsi_slot(controller: u8, id: u8) -> u8 {
    controller * 16 + id
}

/// `SCSI ID 1` on controller 0, `SCSI 1:1` on another, for messages.
pub fn scsi_label(controller: u8, id: u8) -> String {
    if controller == 0 { format!("SCSI ID {id}") } else { format!("SCSI {controller}:{id}") }
}

/// A disk's write cache is on unless the configuration says otherwise.
fn default_write_cache() -> bool {
    true
}

impl Default for ScsiDeviceConfig {
    fn default() -> Self {
        Self {
            path: String::new(),
            discs: vec![],
            cdrom: false,
            kind_field: ScsiKind::Disk,
            mac: None,
            subnet: None,
            write_cache: true,
            overlay: false,
            scratch: false,
            size_mb: None,
        }
    }
}

impl ScsiDeviceConfig {
    /// The target type, reconciling the `kind` key with the older `cdrom` bool.
    /// An explicit `kind` wins; `cdrom = true` alone still means CD-ROM.
    pub fn kind(&self) -> ScsiKind {
        match self.kind_field {
            ScsiKind::Disk if self.cdrom => ScsiKind::Cdrom,
            k => k,
        }
    }

    pub fn is_cdrom(&self) -> bool { self.kind() == ScsiKind::Cdrom }
    pub fn is_daynaport(&self) -> bool { self.kind() == ScsiKind::Daynaport }

    /// The media this target starts with: the active image and, for a
    /// CD-ROM, the changer list built from `path` and `discs` with empty
    /// entries skipped (an empty `path` is a drive with its tray empty, to be
    /// loaded at run time). A disk is just its path.
    pub fn media(&self) -> (String, Vec<String>) {
        if !self.is_cdrom() {
            return (self.path.clone(), vec![]);
        }
        let mut list: Vec<String> = Vec::new();
        if !self.path.is_empty() {
            list.push(self.path.clone());
        }
        for d in &self.discs {
            if !d.is_empty() && !list.contains(d) {
                list.push(d.clone());
            }
        }
        let active = list.first().cloned().unwrap_or_default();
        (active, list)
    }

    /// Where a `--ci` run keeps the copy-on-write overlay of the disk at
    /// `id`: in the host's temporary directory (`$TMPDIR`, or `/tmp` when it
    /// is unset), as an absolute path, so a later change of directory still
    /// finds it.
    ///
    /// The name carries `ci_run_tag`, so an interactive
    /// iris holding `PATH.overlay`, any number of CI runs, and a later run
    /// that gets the same process ID never open each other's overlay. A
    /// machine rebuilt in the same process reopens its own. The files are
    /// kept after the run for inspection.
    pub fn ci_overlay_path(id: u8) -> String {
        static RUN: std::sync::OnceLock<String> = std::sync::OnceLock::new();
        let run = RUN.get_or_init(|| {
            let started = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)
                .map_err(|before| before.duration());
            Self::ci_run_tag(std::process::id(), started)
        });
        let path = std::env::temp_dir().join(format!("iris-ci-{run}-scsi{id}.overlay"));
        std::path::absolute(&path).unwrap_or(path).to_string_lossy().into_owned()
    }

    /// One run's part of its overlay names: the process ID and the time the
    /// run first named an overlay, in nanoseconds since the epoch, or with a
    /// `b` before it when the host clock is set before the epoch, so such a
    /// clock still gives each run its own name.
    fn ci_run_tag(pid: u32, started: Result<std::time::Duration, std::time::Duration>) -> String {
        match started {
            Ok(after) => format!("{pid}-{:x}", after.as_nanos()),
            Err(before) => format!("{pid}-b{:x}", before.as_nanos()),
        }
    }

    /// For `scratch = true`: make sure the volume exists, creating it with a
    /// minimal SGI volume header and `size_mb` MB when it does not, and
    /// return its path for the CI socket's scratch commands. None when the
    /// target is not a scratch volume, or cannot be one (a CD-ROM or an
    /// overlay is not host-writable in place), which is reported.
    pub fn prepare_scratch(&self, id: u8) -> Option<std::path::PathBuf> {
        if !self.scratch {
            return None;
        }
        if self.is_cdrom() || self.overlay {
            println!("Note: SCSI ID {}: scratch=true is incompatible with cdrom/overlay; ignoring scratch flag", id);
            return None;
        }
        let path = std::path::Path::new(&self.path);
        if !path.exists() {
            let size_mb = self.size_mb.unwrap_or(64) as u64;
            match crate::sgi_vh::create_scratch_image(path, size_mb * 1024 * 1024) {
                Ok(()) => println!("iris: created scratch volume {} ({} MB, with SGI VH)", self.path, size_mb),
                Err(e) => println!("Note: could not create scratch volume {}: {}", self.path, e),
            }
        }
        Some(path.to_path_buf())
    }

    /// A DaynaPort target for this SCSI id, with defaults filled in.
    /// Errors describe a bad `mac` / `subnet`; `validate()` catches those first.
    pub fn daynaport_params(&self, id: u8) -> Result<DaynaportParams, String> {
        let mac = match &self.mac {
            Some(s) => parse_mac(s)?,
            None => [0x00, 0x80, 0x19, 0x44, 0x50, id],
        };
        let subnet = match &self.subnet {
            Some(cidr) => {
                let (gateway_ip, client_ip, netmask) = parse_nat_subnet(cidr)?;
                NatSubnet { gateway_ip, client_ip, netmask }
            }
            None => NatSubnet {
                gateway_ip: Ipv4Addr::new(192, 168, 10, 1),
                client_ip:  Ipv4Addr::new(192, 168, 10, 2),
                netmask:    Ipv4Addr::new(255, 255, 255, 0),
            },
        };
        Ok(DaynaportParams { mac, subnet })
    }
}

/// Resolved DaynaPort settings for one SCSI target.
#[derive(Debug, Clone, Copy)]
pub struct DaynaportParams {
    pub mac: [u8; 6],
    pub subnet: NatSubnet,
}

/// Default Ethernet station address for `ec0` when the `net` entry has no `mac`.
/// SGI's registered OUI (08:00:69) plus an arbitrary host part; matches the
/// address used throughout `clanker/irix/networking.md` and CI test fixtures.
pub const DEFAULT_MAC: [u8; 6] = [0x08, 0x00, 0x69, 0x12, 0x34, 0x56];

/// Parse `"00:80:19:12:34:56"` (or `-` separated) into six octets.
pub fn parse_mac(s: &str) -> Result<[u8; 6], String> {
    let parts: Vec<&str> = s.split(|c| c == ':' || c == '-').collect();
    if parts.len() != 6 {
        return Err(format!("\"{}\" is not a MAC address (expected six octets)", s));
    }
    let mut mac = [0u8; 6];
    for (i, p) in parts.iter().enumerate() {
        mac[i] = u8::from_str_radix(p, 16)
            .map_err(|_| format!("\"{}\" is not a MAC address (bad octet \"{}\")", s, p))?;
    }
    if mac[0] & 0x01 != 0 {
        return Err(format!("{} is a multicast address; a station MAC must have bit 0 of the \
                            first octet clear", s));
    }
    Ok(mac)
}

/// Protocol for port forwarding.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum ForwardProto {
    Tcp,
    Udp,
}

/// Bind scope for a port forward listener.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum ForwardBind {
    /// Listen only on 127.0.0.1 (loopback only).
    Localhost,
    /// Listen on 0.0.0.0 (all interfaces).
    Any,
}

impl Default for ForwardBind {
    fn default() -> Self { ForwardBind::Localhost }
}

/// One port-forward rule: host_port → guest_port on a given protocol.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PortForwardConfig {
    /// Protocol: "tcp" or "udp".
    pub proto: ForwardProto,
    /// Host-side port to listen on.
    pub host_port: u16,
    /// Guest-side port to forward to (inside the VM).
    pub guest_port: u16,
    /// Bind scope: "localhost" (loopback only) or "any" (all interfaces).
    #[serde(default)]
    pub bind: ForwardBind,
}

/// NFS share configuration. NFS is served in-process by the NAT
/// (`src/net/nfsudp.rs`) — no external `unfsd`, no host sockets.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NfsConfig {
    /// Directory to export over NFS.
    pub shared_dir: String,
    /// NFS protocol version to serve (Auto answers whatever the guest mounts).
    #[serde(default)]
    pub version: crate::net::nfsudp::NfsVersion,
}

/// Pre-parsed NAT subnet derived from a CIDR string.
#[derive(Debug, Clone, Copy)]
pub struct NatSubnet {
    pub gateway_ip: Ipv4Addr,
    pub client_ip:  Ipv4Addr,
    pub netmask:    Ipv4Addr,
}

impl Default for NatSubnet {
    fn default() -> Self {
        Self {
            gateway_ip: Ipv4Addr::new(192, 168, 0, 1),
            client_ip:  Ipv4Addr::new(192, 168, 0, 2),
            netmask:    Ipv4Addr::new(255, 255, 255, 0),
        }
    }
}

/// Selects the onboard Ethernet adapter's host networking backend.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
#[value(rename_all = "lowercase")]
pub enum NetMode {
    /// Built-in software NAT gateway (ARP/DHCP/DNS/ICMP/TCP/UDP + port forwarding).
    /// Works without any host privileges or extra libraries. This is the default.
    Nat,
    /// Bridge raw Ethernet frames onto a real host interface via libpcap
    /// (Linux/macOS) or a WinPcap-compatible driver (WinPcap or Npcap) on Windows.
    /// Requires building with `--features pcap` and elevated privileges at runtime.
    /// The guest appears as a real L2 host on the physical LAN; NAT services
    /// (DHCP/DNS/port-forward) are not provided. An explicitly configured
    /// NFS share may run as a separate LAN host through `nfs_pcap_ip`.
    Pcap,
    /// No Ethernet: the adapter is not plugged into anything. Not on the
    /// Indy and Indigo2, which always have a network (`MachineConfig::validate`).
    Off,
    /// A private segment carried over a stream socket, each frame behind a 4-byte length, to a peer that serves it
    /// (`backend = "stream:..."`). iris provides no gateway services on it.
    Stream,
}

impl Default for NetMode {
    fn default() -> Self { NetMode::Nat }
}

/// Resolved networking parameters shared by the host backends and adapters.
#[derive(Debug, Clone)]
pub struct NetworkConfig {
    pub nfs:          Option<NfsConfig>,
    pub port_forward: Vec<PortForwardConfig>,
    /// Parsed subnet; None means use the built-in default (192.168.0.0/24).
    pub nat_subnet:   Option<NatSubnet>,
    /// Backend selection: NAT (default), PCAP, stream segment or disconnected.
    pub mode:         NetMode,
    /// Host interface name to bridge onto when `mode == Pcap`. None = auto-pick
    /// the first non-loopback interface that libpcap reports as up/running.
    pub pcap_interface: Option<String>,
    /// PCAP-only virtual IP for the in-process NFS server (so a bridged guest can
    /// mount it). None = NFS-in-PCAP not configured.
    pub nfs_pcap_ip: Option<std::net::Ipv4Addr>,
    /// Ethernet station address, resolved from the `net` entry's `mac` and the
    /// platform's default identity. MC machines inject it into their
    /// NVRAM/EEPROM; newer platforms pass it to their onboard adapter.
    pub mac: [u8; 6],
    /// Directory served read-only over TFTP at the gateway, for PROM network
    /// boot. None (the default) disables the TFTP server.
    pub tftp_dir: Option<std::path::PathBuf>,
    /// Directory served read-only by the gateway's built-in rsh server (TCP
    /// 514). None (the default) disables it.
    pub rsh_dir: Option<std::path::PathBuf>,
    /// Hold frames for the guest while its receive ring is about to end (SEEQ).
    pub rx_hold: bool,
    /// The peer for `NetMode::Stream`, as `tcp:IP:PORT` or `unix:PATH`.
    pub stream: Option<String>,
    /// Set by a machine that publishes the guest's windows (`[graphics] syphon`).
    pub windows: Option<std::sync::Arc<crate::syphon_out::Windows>>,
}

impl Default for NetworkConfig {
    fn default() -> Self {
        Self {
            nfs: None,
            port_forward: Vec::new(),
            nat_subnet: None,
            mode: NetMode::default(),
            pcap_interface: None,
            nfs_pcap_ip: None,
            tftp_dir: None,
            rsh_dir: None,
            rx_hold: true,
            stream: None,
            windows: None,
            mac: DEFAULT_MAC,
        }
    }
}

/// `[network]` section: the gateway's services. The backend and the MAC belong to the `net` entry at the Ethernet port.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct NetworkSection {
    /// PCAP-only: the virtual LAN IP the in-process NFS server answers on, so a
    /// bridged guest (which is directly on your real LAN, with no NAT gateway to
    /// reach) can mount it. None = NFS-in-PCAP not configured. NAT mode ignores
    /// this and serves NFS at the gateway IP instead.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nfs_pcap_ip: Option<std::net::Ipv4Addr>,
    /// Directory served read-only over TFTP (UDP 69) at the gateway address, so
    /// the PROM can `boot -f bootp()<file>`. Unset disables TFTP.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tftp_dir: Option<String>,
    /// Directory the gateway's built-in rsh server (TCP 514) works on, so the
    /// guest can `rsh <gateway> cat|ls|echo|pwd`. Read-only; nothing is
    /// executed on the host. Unset disables it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rsh_dir: Option<String>,
    /// Indy and Indigo2: hold frames for the guest in the emulator while the next one
    /// would end its receive ring before the driver has reaped the filled
    /// descriptors, instead of letting the channel stop in the middle of the
    /// driver's interrupt pass. Default true.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rx_hold: Option<bool>,
    /// The older `mode`, `pcap_interface`, `stream` and `mac`, until `legacy` turns them into a `net` entry.
    #[serde(default, rename = "mode", skip_serializing)]
    pub legacy_mode: Option<NetMode>,
    #[serde(default, rename = "pcap_interface", skip_serializing)]
    pub legacy_pcap_interface: Option<String>,
    #[serde(default, rename = "stream", skip_serializing)]
    pub legacy_stream: Option<String>,
    #[serde(default, rename = "mac", skip_serializing)]
    pub legacy_mac: Option<String>,
}

/// A `net` entry: the host end of an Ethernet port, and its station address.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct NetDevice {
    /// `nat` (the built-in gateway), `pcap` or `pcap:IFACE` (a host interface), `stream:tcp:IP:PORT` or
    /// `stream:unix:PATH` (a private segment). `none` at the port unplugs it.
    #[serde(default = "nat")]
    pub backend: String,
    /// The port's station address, e.g. "08:00:69:12:34:56" (SGI's OUI). Unset: the machine's own, which iris
    /// writes into the NVRAM or EEPROM where the PROM reads it, unless that already holds one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mac: Option<String>,
}

fn nat() -> String { "nat".into() }

impl Default for NetDevice {
    fn default() -> Self { NetDevice { backend: nat(), mac: None } }
}

impl NetDevice {
    /// The mode `backend` names, with the interface or peer after its colon. `none` is only what an emptied port reads
    /// as; `check` refuses it in an entry.
    pub fn end(&self) -> Result<(NetMode, Option<&str>), String> {
        match self.backend.as_str() {
            "nat" => Ok((NetMode::Nat, None)),
            "none" => Ok((NetMode::Off, None)),
            "pcap" => Ok((NetMode::Pcap, None)),
            b if b.starts_with("stream:") => Ok((NetMode::Stream, Some(&b["stream:".len()..]))),
            b => match crate::backend::split(b)? {
                ("pcap", iface) => Ok((NetMode::Pcap, Some(iface))),
                (kind, _) => Err(format!("backend \"{b}\": no host end {kind}; the ends are nat, pcap, pcap:IFACE, stream:tcp:IP:PORT and stream:unix:PATH")),
            },
        }
    }

    pub fn check(&self) -> Result<(), String> {
        if self.backend == "none" {
            return Err("backend none is not a host end: unplug the port with type = \"none\" at it".into());
        }
        if let (NetMode::Stream, Some(peer)) = self.end()? {
            crate::net::stream::StreamEndpoint::parse(peer).map_err(|e| format!("backend {}: {e}", self.backend))?;
        }
        self.mac.as_deref().map_or(Ok(()), |m| parse_mac(m).map(drop).map_err(|e| format!("mac: {e}")))
    }

    /// The entry for `mode`, with the interface or peer it takes.
    pub fn of(mode: NetMode, arg: Option<&str>, mac: Option<String>) -> NetDevice {
        let backend = match (mode, arg) {
            (NetMode::Nat, _) => nat(),
            (NetMode::Off, _) => "none".into(),
            (NetMode::Pcap, Some(i)) if !i.is_empty() => format!("pcap:{i}"),
            (NetMode::Pcap, _) => "pcap".into(),
            (NetMode::Stream, peer) => format!("stream:{}", peer.unwrap_or_default()),
        };
        NetDevice { backend, mac }
    }
}

/// Where VINO's video-in capture should come from.
#[derive(Debug, Clone, Deserialize, PartialEq)]
#[serde(rename_all = "snake_case")]
pub enum VinoSource {
    /// Live host camera capture (`webcam:N`).
    /// First run on macOS triggers the camera permission dialog.
    Camera,
    /// The host camera of this name (`webcam:NAME`; macOS).
    NamedCamera(String),
    /// SMPTE-style colour bars + animated luma ramp.  No host capture needed.
    TestPattern,
    /// Another macOS application's picture through Syphon, as `App/Server`
    /// (`syphon:App/Server`; the `syphon` feature).
    Syphon(String),
    /// Solid black field.  Useful when you want IRIX video drivers to attach
    /// but don't want any host camera permission prompt or test pattern.
    Black,
    /// No `camera` entry: VINO stays memory-mapped (IRIX can still probe it)
    /// but no video source is installed and the DMA pump thread is never started.
    Off,
}

impl Default for VinoSource {
    fn default() -> Self { VinoSource::Off }
}

/// Broadcast video standard the source emits.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum VinoStandard {
    /// 525-line / 60-field interlaced (NTSC, 640×486 frame).
    Ntsc,
    /// 625-line / 50-field interlaced (PAL, 768×576 frame).
    Pal,
}

impl Default for VinoStandard {
    fn default() -> Self { VinoStandard::Ntsc }
}

/// A `camera` entry: the picture at a video input.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct CameraDevice {
    /// `webcam:N` (host camera N), `webcam:NAME` (macOS), `syphon:App/Server` (macOS), `test_pattern` or `black`.
    #[serde(default = "webcam")]
    pub backend: String,
    /// Field rate (60 or 50 Hz) and field size.
    #[serde(default)]
    pub standard: VinoStandard,
    /// How a picture that is not 4:3 fits the frame: `stretch` or `letterbox`.
    #[serde(default)]
    pub fit: crate::dev::camera::Fit,
}

fn webcam() -> String { "webcam:0".into() }

impl Default for CameraDevice {
    fn default() -> Self { CameraDevice { backend: webcam(), standard: VinoStandard::default(), fit: Default::default() } }
}

impl CameraDevice {
    /// The source `backend` names, and the host camera's number.
    pub fn end(&self) -> Result<(VinoSource, u32), String> {
        match self.backend.as_str() {
            "test_pattern" => Ok((VinoSource::TestPattern, 0)),
            "black" => Ok((VinoSource::Black, 0)),
            b => match crate::backend::split(b)? {
                ("webcam", n) => match n.parse() {
                    Ok(n) => Ok((VinoSource::Camera, n)),
                    Err(_) if cfg!(target_os = "macos") => Ok((VinoSource::NamedCamera(n.into()), 0)),
                    Err(_) => Err(format!("backend {b}: the camera number is not a number; cameras have names only on macOS")),
                },
                ("syphon", _) if !crate::dev::camera::SYPHON => Err(format!("backend {b}: Syphon needs macOS and a build with the syphon feature")),
                ("syphon", name) if name.starts_with('/') => Err(format!("backend {b}: name the application, as in syphon:App or syphon:App/Server")),
                ("syphon", name) => Ok((VinoSource::Syphon(name.into()), 0)),
                (kind, _) => Err(format!("backend \"{b}\": no source {kind}; the sources are webcam:N, webcam:NAME (macOS), syphon:App/Server (macOS), test_pattern and black")),
            },
        }
    }
}

/// One virtio-serial port and the host end it is connected to.
///
/// With neither `tcp_port` nor `socket` the port is wired to nothing: output
/// is dropped and no input arrives.
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct VirtioSerialPort {
    /// Name the guest sees (`/dev/virtio-ports/<name>` on Linux). Unnamed
    /// ports are found by number.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// The guest should treat this port as its console.
    #[serde(default)]
    pub console: bool,
    /// Serve the port as a raw (not telnet) TCP socket on 127.0.0.1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tcp_port: Option<u16>,
    /// Serve the port on a raw Unix socket at this path.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub socket: Option<String>,
}

/// virtio-serial (virtio-console) device for the guest, `[virtio_serial]`.
/// See `src/dev/virtio` and `docs/dev/virtio-serial.md`.
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct VirtioSerialConfig {
    #[serde(default)]
    pub enabled: bool,
    /// The older GIO slot key, read by `legacy`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot: Option<legacy::VirtioGioSlot>,
    /// The ports, in order; port 0 is the first. Empty means one console
    /// port on TCP 127.0.0.1:8890.
    #[serde(default, rename = "port", skip_serializing_if = "Vec::is_empty")]
    pub ports: Vec<VirtioSerialPort>,
}

impl VirtioSerialConfig {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// The ports it lists.
    pub(crate) fn check(&self) -> Result<(), String> {
        // Two queues per port and the control pair, in a 64-bit notify mask.
        if self.ports.len() > 31 {
            return Err(format!("[virtio_serial] has {} ports (at most 31)", self.ports.len()));
        }
        for (i, p) in self.ports.iter().enumerate() {
            if p.tcp_port.is_some() && p.socket.is_some() {
                return Err(format!("[virtio_serial] port {i}: tcp_port and socket are exclusive"));
            }
            if p.name.as_deref().is_some_and(|n| n.is_empty() || n.len() > 200) {
                return Err(format!("[virtio_serial] port {i}: name must be 1 to 200 bytes"));
            }
            if self.ports[..i].iter().any(|q| q.name.is_some() && q.name == p.name) {
                return Err(format!("[virtio_serial] port {i}: name {:?} is used twice", p.name.as_deref().unwrap_or("")));
            }
        }
        Ok(())
    }
}

/// An `nvme` device's options: an NVM Express card. See `docs/nvme.md`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NvmeConfig {
    /// The namespace's disk image (raw or CHD). Empty: no card.
    #[serde(default)]
    pub path: String,
    /// Copy-on-write: writes go to `{path}.overlay`, as an `hdd`'s `overlay`.
    #[serde(default)]
    pub overlay: bool,
    /// The namespace's volatile write cache, as `[scsi.N] write_cache`: `true`
    /// (the default) reports one, so a plain write completes once the host
    /// has it, Flush and a write with FUA store what came before them, and a
    /// background sync follows about 5 s after a write. A host crash or power
    /// loss can lose that much. `false` stores every write on the host's disk
    /// before the command completes; it is slower. A guest can change it with
    /// Set Features. STORAGE.md says what each setting loses.
    #[serde(default = "default_write_cache")]
    pub write_cache: bool,
}

impl Default for NvmeConfig {
    fn default() -> Self {
        Self { path: String::new(), overlay: false, write_cache: true }
    }
}

/// Whose files the guest sees in a `[virtio_9p]` share.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum Virtio9pOwners {
    /// Every file reports the configured `uid`/`gid`; a guest chown has no effect.
    #[default]
    Squash,
    /// The host file's own owner is reported (through `uid_map`/`gid_map`), and a
    /// guest chown, or the owner a driver gives what it creates, is made on the
    /// host. IRIS needs to be allowed to chown (root, or CAP_CHOWN).
    Passthrough,
}

/// virtio-9p: a host directory the guest mounts, `[virtio_9p]`. See
/// `src/dev/virtio/p9.rs` and `docs/dev/virtio-9p.md`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Virtio9pConfig {
    #[serde(default)]
    pub enabled: bool,
    /// The older GIO slot key, read by `legacy`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub slot: Option<legacy::VirtioGioSlot>,
    /// Host directory to share.
    #[serde(default)]
    pub path: String,
    /// The name the guest mounts it by.
    #[serde(default = "default_9p_tag")]
    pub tag: String,
    /// Refuse every write from the guest.
    #[serde(default)]
    pub readonly: bool,
    /// Owner every file reports to the guest; host files have one owner, and
    /// a guest chown is accepted without effect.
    #[serde(default)]
    pub uid: u32,
    #[serde(default)]
    pub gid: u32,
    /// `squash` (the default) or `passthrough`; see [`Virtio9pOwners`]. With
    /// `passthrough`, `uid` and `gid` are what an owner without a mapping shows
    /// as, and what a new entry belongs to until the driver says better.
    #[serde(default)]
    pub owners: Virtio9pOwners,
    /// With `passthrough`: guest ids to host ids, `"guest:host[:count],..."`,
    /// for example `"0:1000,1000:1001:5"`. Empty maps an id to itself.
    #[serde(default)]
    pub uid_map: String,
    #[serde(default)]
    pub gid_map: String,
}

fn default_9p_tag() -> String {
    "share".to_owned()
}

impl Default for Virtio9pConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            slot: None,
            path: String::new(),
            tag: default_9p_tag(),
            readonly: false,
            uid: 0,
            gid: 0,
            owners: Virtio9pOwners::Squash,
            uid_map: String::new(),
            gid_map: String::new(),
        }
    }
}

impl Virtio9pConfig {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }

    /// What it shares.
    pub(crate) fn check(&self) -> Result<(), String> {
        if cfg!(not(unix)) {
            return Err("[virtio_9p] needs a Unix host".into());
        }
        if self.path.is_empty() {
            return Err("[virtio_9p] needs a path to share".into());
        }
        if self.tag.is_empty() || self.tag.len() > 64 {
            return Err("[virtio_9p] tag must be 1 to 64 bytes".into());
        }
        if self.owners == Virtio9pOwners::Squash && !(self.uid_map.is_empty() && self.gid_map.is_empty()) {
            return Err("[virtio_9p] uid_map and gid_map need owners = \"passthrough\"".into());
        }
        // The id maps are parsed by the Unix-only device; a non-Unix host was refused above.
        #[cfg(unix)]
        {
            crate::dev::virtio::p9::IdMap::parse(&self.uid_map).map_err(|e| format!("[virtio_9p] uid_map: {e}"))?;
            crate::dev::virtio::p9::IdMap::parse(&self.gid_map).map_err(|e| format!("[virtio_9p] gid_map: {e}"))?;
        }
        Ok(())
    }
}

/// Emulated SGI machine profile (hardware layout scaffold).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum MachineProfile {
    /// SGI Indy IP24 (Guinness) — single Newport GIO64. Default and fully supported.
    #[default]
    IndyIp24,
    /// SGI Indigo2 IP22 — fullhouse MC/IOC, Newport XL on GIO gfx slot.
    Indigo2Ip22,
    /// SGI Indigo2 IMPACT IP28 — an R10000 CPU module in the Indigo2 chassis.
    ///
    /// Shares the fullhouse MC/IOC/HPC3 with IP22 and differs in the decodes
    /// inside them: MEMCFG's base field is shifted by 24 rather than 22 (so
    /// its size granule is 16 MB, not 4), RAM lives at 0x20000000 with the
    /// low-memory alias following it there, and both the MC chip revision and
    /// the HPC3 board revision have to read high enough for the kernel to
    /// call the board an IP28.
    ///
    /// Use an IMPACT board (`iris-mgras/src/`): an IP28 kernel carries no
    /// Newport driver, so REX3 is not an alternative for that guest.
    Indigo2Ip28,
    /// SGI O2 IP32: CRIME, MACE and GBE, with R5000/R10000/R12000. Uses the
    /// shared configuration keys and O2-specific `[o2]` options; see
    /// `src/ip32_machine.rs`.
    O2Ip32,
    /// SGI Octane IP30: HEART, the Crossbow and the onboard Bridge, with an
    /// R10000, R12000 or R14000. Uses the shared keys and `[octane]`; see
    /// `src/ip30_machine.rs` and `docs/octane-ip30-address-map.md`.
    OctaneIp30,
    /// SGI Origin 200: the IP29 System Board on the IP27 software platform,
    /// one Hub node with an R10000 or R12000, the Bridge, two ISP1040s and an
    /// IOC3. Configured by the shared keys and `[origin200]`; see
    /// `src/ip29_machine.rs`.
    Origin200Ip29,
    /// SGI Origin 2000 deskside: one or two IP27 node boards, each the host
    /// of a Crossbow, the first carrying the BaseIO. Configured by the shared
    /// keys and `[origin2000]`; see `src/ip27_machine.rs`.
    Origin2000Ip27,
    /// SGI Onyx2 deskside: one or two IP27 node boards sharing one Crossbow,
    /// the BaseIO-G at widget 15 and a graphics slot at widget 8, which holds
    /// a test widget. Configured by the shared keys and `[onyx2]`; see
    /// `src/ip27_machine.rs`.
    Onyx2Ip27,
    /// SGI Fuel: the IP34 board on the IP35 software platform, headless or
    /// with a VPro in its graphics slot. See `src/ip34_machine.rs`.
    FuelIp34,
    /// SGI Tezro: the IP53 board on the IP35 software platform,
    /// configured by the shared keys and the `[tezro]` section; see
    /// `src/ip53_machine.rs`.
    TezroIp53,
    /// SGI Origin 3200: one or two C-bricks (IP35) and an I-brick, configured
    /// by the shared keys and the `[origin3200]` section; see
    /// `src/ip35_machine.rs`.
    Origin3200Ip35,
    /// SGI Onyx 3000: the Origin 3200's C-brick and I-brick with a graphics
    /// brick, configured by the shared keys, `[onyx3000]` and `[graphics]`;
    /// see `src/ip35_machine.rs`.
    Onyx3000Ip35,
}

impl MachineProfile {
    /// All selectable profiles, shared by the GUI and command-line front ends.
    pub const ALL: [Self; 12] = Self::EVERY;

    /// The bank sizes in MB (0 is an empty bank) that `validate()` accepts
    /// for this profile. The Octane's banks are matched DIMM pairs of 64 MB
    /// to 2 GB; the IP22/IP24 MC stops at 128 MB. An O2's banks are DIMM-pair
    /// kits, so they are the four kit sizes and nothing the MC could express
    /// (see `dev::crime_mem::check_kits`).
    pub fn bank_sizes(self) -> &'static [u32] {
        match self {
            Self::OctaneIp30 => &[0, 64, 128, 256, 512, 1024, 2048],
            Self::Origin200Ip29 | Self::Origin2000Ip27 | Self::Onyx2Ip27 => &[0, 64, 128, 256, 512],
            Self::O2Ip32 => &[0, 32, 64, 128, 256],
            Self::Indigo2Ip28 => MC_BANK_SIZES,
            Self::FuelIp34 => &[0, 256],
            Self::TezroIp53 => &[0, 512, 1024],
            Self::Origin3200Ip35 | Self::Onyx3000Ip35 => &[0, 256, 512],
            _ => &[0, 8, 16, 32, 64, 128],
        }
    }

    /// The PROM iris carries for this machine, run when no file is named.
    pub fn embedded_prom(self) -> crate::dev::embedded_prom::EmbeddedProm {
        use crate::dev::embedded_prom::EmbeddedProm;
        match self {
            Self::IndyIp24 => EmbeddedProm::Ip24,
            Self::Indigo2Ip22 => EmbeddedProm::Ip22,
            Self::Indigo2Ip28 => EmbeddedProm::Ip28,
            Self::O2Ip32 => EmbeddedProm::Ip32,
            Self::OctaneIp30 => EmbeddedProm::Ip30,
            Self::Origin200Ip29 | Self::Origin2000Ip27 | Self::Onyx2Ip27 => EmbeddedProm::Ip27,
            Self::FuelIp34 | Self::TezroIp53 | Self::Origin3200Ip35 | Self::Onyx3000Ip35 => EmbeddedProm::Ip35,
        }
    }

    /// The file name this machine's releases shipped its PROM under, used when `prom`
    /// is left at its default and that file is in the working directory.
    pub fn release_prom_file(self) -> Option<&'static str> {
        match self {
            Self::Indigo2Ip22 => Some("070-1367-012.bin"),
            Self::Indigo2Ip28 => Some("070-1477-002.bin"),
            Self::OctaneIp30 => Some(crate::ip30_machine::OCTANE_PROM_FILE),
            Self::O2Ip32 => Some(crate::ip32_machine::O2_PROM_FILE),
            _ if self.is_ip27() => Some(crate::ip27::IP27_PROM_FILE),
            _ => None,
        }
    }

    /// Every profile, in the order `workstation::build` lists them.
    pub const EVERY: [Self; 12] = [
        Self::IndyIp24,
        Self::Indigo2Ip22,
        Self::Indigo2Ip28,
        Self::O2Ip32,
        Self::OctaneIp30,
        Self::Origin200Ip29,
        Self::Origin2000Ip27,
        Self::Onyx2Ip27,
        Self::FuelIp34,
        Self::TezroIp53,
        Self::Origin3200Ip35,
        Self::Onyx3000Ip35,
    ];

    /// The profiles built from IP35 bricks (`src/ip35_machine.rs`): a C-brick
    /// or two with an I-brick, configured by `[origin3200]` or `[onyx3000]`.
    pub fn is_ip35_bricks(self) -> bool {
        matches!(self, Self::Origin3200Ip35 | Self::Onyx3000Ip35)
    }

    /// Refuse an NVMe card on a machine with nowhere to report its disk yet: the Fuel, the Tezro
    /// and the Origin 3200 and Onyx 3000. Config validation and the constructors both ask.
    pub fn refuse_nvme(self) -> Result<(), String> {
        match matches!(self, Self::FuelIp34 | Self::TezroIp53) || self.is_ip35_bricks() {
            true => Err(format!("[[devices]] nvme: the {} takes no NVMe card yet", self.product_name().unwrap_or_default())),
            false => Ok(()),
        }
    }

    /// Whether a DaynaPort goes on the machine's SCSI bus: not where Ethernet is built in.
    pub fn takes_daynaport(self) -> bool {
        !(matches!(self, Self::O2Ip32 | Self::FuelIp34 | Self::TezroIp53) || self.is_ip27())
    }

    /// The name `[machine] profile` and `--machine` give this profile.
    pub fn name(self) -> &'static str {
        match self {
            Self::IndyIp24 => "indy_ip24",
            Self::Indigo2Ip22 => "indigo2_ip22",
            Self::Indigo2Ip28 => "indigo2_ip28",
            Self::O2Ip32 => "o2_ip32",
            Self::OctaneIp30 => "octane_ip30",
            Self::Origin200Ip29 => "origin200_ip29",
            Self::Origin2000Ip27 => "origin2000_ip27",
            Self::Onyx2Ip27 => "onyx2_ip27",
            Self::FuelIp34 => "fuel_ip34",
            Self::TezroIp53 => "tezro_ip53",
            Self::Origin3200Ip35 => "origin3200_ip35",
            Self::Onyx3000Ip35 => "onyx3000_ip35",
        }
    }

    /// The three IP27 machines, which share the Hub node, the module controller
    /// and the IP27 PROM.
    pub fn is_ip27(self) -> bool {
        matches!(self, Self::Origin200Ip29 | Self::Origin2000Ip27 | Self::Onyx2Ip27)
    }

    /// The product's name as a sentence has it, `None` for the machines without a product table.
    pub fn product_name(self) -> Option<&'static str> {
        match self {
            Self::Origin200Ip29 => Some("Origin 200"),
            Self::Origin2000Ip27 => Some("Origin 2000"),
            Self::Onyx2Ip27 => Some("Onyx2"),
            Self::Origin3200Ip35 => Some("Origin 3200"),
            Self::Onyx3000Ip35 => Some("Onyx 3000"),
            Self::FuelIp34 => Some("Fuel"),
            Self::TezroIp53 => Some("Tezro"),
            _ => None,
        }
    }

    /// The table of keys the product reads, `None` for the machines without one.
    pub fn table_name(self) -> Option<&'static str> {
        match self {
            Self::Origin200Ip29 => Some("origin200"),
            Self::Origin2000Ip27 => Some("origin2000"),
            Self::Onyx2Ip27 => Some("onyx2"),
            Self::Origin3200Ip35 => Some("origin3200"),
            Self::Onyx3000Ip35 => Some("onyx3000"),
            Self::FuelIp34 => Some("fuel"),
            Self::TezroIp53 => Some("tezro"),
            _ => None,
        }
    }

    /// The profile `name` names, or an error that lists the valid names.
    pub fn from_name(name: &str) -> Result<Self, String> {
        Self::EVERY.into_iter().find(|p| p.name() == name).ok_or_else(|| {
            let valid: Vec<_> = Self::EVERY.iter().map(|p| p.name()).collect();
            format!("unknown machine \"{name}\" (valid: {})", valid.join(", "))
        })
    }

    /// What `--machine help` prints: a line per profile, its name and what it is.
    pub fn list() -> String {
        Self::EVERY.iter().map(|p| format!("{:<14}{}\n", p.name(), p.label())).collect()
    }

    /// The processors one node board holds at most: four on the Tezro and on
    /// a C-brick (Origin 3200, Onyx 3000), two on the Octane and on a Hub node
    /// board (Origin 200, Origin 2000, Onyx2), one elsewhere.
    pub fn max_cpus(self) -> u8 {
        match self {
            Self::TezroIp53 | Self::Origin3200Ip35 | Self::Onyx3000Ip35 => 4,
            Self::OctaneIp30 | Self::Origin200Ip29 | Self::Origin2000Ip27 | Self::Onyx2Ip27 => 2,
            _ => 1,
        }
    }

    /// Whether this profile can have `cpus` processors on a node board, and
    /// why not if it cannot. A board of four slots is populated with one, two
    /// or four.
    pub fn accepts_cpus(self, cpus: u8) -> Result<(), String> {
        let max = self.max_cpus();
        if cpus != 1 && max == 1 {
            Err(format!("[machine] cpus = {cpus}: the {} has one processor", self.label()))
        } else if !(1..=max).contains(&cpus) || cpus == 3 {
            let counts = if max == 4 { "1, 2 or 4" } else { "1 or 2" };
            let each = if self.node_boards_vary() { " on each node board" } else { "" };
            Err(format!("[machine] cpus = {cpus}: IRIX runs the {} with {counts}{each}", self.label()))
        } else {
            Ok(())
        }
    }

    /// The processor counts a node board takes: those `accepts_cpus` allows.
    pub fn cpu_counts(self) -> Vec<u8> {
        (1..=self.max_cpus()).filter(|n| self.accepts_cpus(*n).is_ok()).collect()
    }

    /// Whether the machine can have more than one node board, so that
    /// `[machine] cpus` counts the processors of each.
    pub fn node_boards_vary(self) -> bool {
        matches!(self, Self::Origin2000Ip27 | Self::Onyx2Ip27 | Self::Origin3200Ip35 | Self::Onyx3000Ip35)
    }

    /// The processor `cpu` names on this machine (none: the default, the
    /// first of `cpus()`), or the error that names the ones it takes. A family
    /// name means the machine's part of that family.
    pub fn part(self, cpu: Option<&str>) -> Result<&'static Part, String> {
        let cpus = self.cpus();
        match cpu {
            None => Ok(cpus[0]),
            Some(name) => parts::find(cpus, name).ok_or_else(|| {
                let names: Vec<_> = cpus.iter().map(|p| p.name()).collect();
                format!("{} takes [machine] cpu = {}", self.label(), names.join(" or "))
            }),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::IndyIp24 => "SGI Indy (IP24)",
            Self::Indigo2Ip22 => "SGI Indigo2 (IP22)",
            Self::Indigo2Ip28 => "SGI Indigo2 IMPACT (IP28)",
            Self::O2Ip32 => "SGI O2 (IP32)",
            Self::OctaneIp30 => "SGI Octane (IP30)",
            Self::Origin200Ip29 => "SGI Origin 200 (IP29)",
            Self::Origin2000Ip27 => "SGI Origin 2000 (IP27)",
            Self::Onyx2Ip27 => "SGI Onyx2 (IP27)",
            Self::FuelIp34 => "SGI Fuel (IP34)",
            Self::TezroIp53 => "SGI Tezro (IP53)",
            Self::Origin3200Ip35 => "SGI Origin 3200 (IP35)",
            Self::Onyx3000Ip35 => "SGI Onyx 3000 (IP35)",
        }
    }

    /// How many memory banks the machine has: four on the MC, HEART and O2
    /// (the O2's four DIMM pairs), two on Fuel, eight on Tezro. `banks` has
    /// room for more; unused entries must be zero.
    pub fn memory_banks(self) -> usize {
        match self {
            Self::FuelIp34 => 2,
            Self::TezroIp53 | Self::Origin3200Ip35 | Self::Onyx3000Ip35 => MAX_BANKS,
            _ => 4,
        }
    }

    pub fn guinness(self) -> bool {
        matches!(self, Self::IndyIp24)
    }

    /// Whether a second Newport goes in GIO slot 1 beside `board`: any board on an Indigo2, a Newport on an Indy.
    pub fn second_newport_beside(self, board: Option<GraphicsBoard>) -> bool {
        match self {
            Self::Indigo2Ip22 | Self::Indigo2Ip28 => true,
            Self::IndyIp24 => board == Some(GraphicsBoard::Newport),
            _ => false,
        }
    }

    /// The processors this machine shipped with, the default first. Single
    /// source of truth for `validate` and the front-ends' Processor pickers.
    pub fn cpus(self) -> &'static [&'static Part] {
        match self {
            Self::OctaneIp30 => crate::ip30_machine::CPUS,
            Self::Origin200Ip29 | Self::Origin2000Ip27 | Self::Onyx2Ip27 => crate::cpu::parts::CPUS,
            Self::O2Ip32 => crate::ip32_machine::CPUS,
            Self::Indigo2Ip28 => crate::machine::IP28_CPUS,
            Self::FuelIp34 => crate::ip34_machine::CPUS,
            Self::TezroIp53 => crate::ip53_machine::CPUS,
            Self::Origin3200Ip35 | Self::Onyx3000Ip35 => crate::ip35_machine::CPUS,
            Self::IndyIp24 | Self::Indigo2Ip22 => crate::machine::CPUS,
        }
    }

    /// The R10000 Indigo2. Selects the IP28 decodes inside the shared
    /// fullhouse devices — see the variant's own documentation for the list.
    pub fn ip28(self) -> bool {
        matches!(self, Self::Indigo2Ip28)
    }
}


/// Deprecated `[impact]` section: the IMPACT slot population of the Indigo2
/// preview, replaced by an `impact` device entry. Kept so configs written before the change still load;
/// [`MachineConfig::fold_deprecated`] moves `gfx` over and it is never written
/// back. Slots held `none`, `solid`, `high` or `max`.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct LegacyImpactSection {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gfx: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exp0: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exp1: Option<String>,
}

/// `[graphics]` section: how the host draws and rasterizes the board, which is a `[[devices]]` entry.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GraphicsSection {
    /// Moved to `[[devices]]` entries: read only so `legacy` can turn them into entries.
    #[serde(default, skip_serializing)]
    pub board: Option<String>,
    #[serde(default, skip_serializing)]
    pub heads: Option<u8>,
    #[serde(default, skip_serializing)]
    pub resolution: Option<crate::dev::ng1::vc2_timings::NewportResolution>,
    #[serde(default, skip_serializing)]
    pub flash: Option<String>,
    /// Threads the board's fragment pipeline draws on, at least 1; unset,
    /// the board's default ([`Self::threads`]). VPro: the screen tiles'
    /// owners, besides its front-end and raster threads (default 2). O2
    /// (CRIME): the threads the engine draws on in all, its own included
    /// (default 3); 1 draws everything on the engine's thread.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threads: Option<usize>,
    /// The fragment pipeline's screen tile size in pixels, a power of two:
    /// VPro 8 to 256, O2 (CRIME's bins) 32 to 128.
    #[serde(default = "default_graphics_tile")]
    pub tile: u32,
    /// Where the raster unit runs: `cpu` (the threads above; IMPACT's raster
    /// engine threads), `wgpu` (the host GPU through wgpu compute; needs
    /// the `wgpu` feature) or `auto` (the front end chooses: see
    /// `RasterUnit::Auto`).
    #[serde(default)]
    pub raster: RasterUnit,
    /// How a wgpu raster (Newport, IMPACT, VPro) reaches the window. Unset
    /// means `direct`: the wgpu renderer presents the board's GPU frames,
    /// with no readback. `readback` explicitly selects the slower path that
    /// reads every frame back for the GL/CPU compositor (and iris-gui).
    /// `newport_mode`, its name when only Newport had it, is still read.
    #[serde(default, alias = "newport_mode", skip_serializing_if = "Option::is_none")]
    pub gpu_present: Option<WgpuPresent>,
    /// The wgpu backend for `raster = "wgpu"`: `auto`, `vulkan`, `metal`,
    /// `dx12` or `gl`.
    #[serde(default = "default_gpu_backend")]
    pub gpu_backend: String,
    /// Give the screen, and the windows the guest's `syphonwin` names, to
    /// other macOS applications through Syphon (the `syphon` feature; a
    /// Newport drawn on the CPU).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub syphon: bool,
}

/// What draws the host window (`renderer`, `--renderer`). `wgpu` in a build
/// with the `wgpu` feature, `gl` otherwise; a window that cannot get a wgpu
/// device falls back to GL by itself.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum UiRenderer {
    #[cfg_attr(not(feature = "wgpu"), default)]
    Gl,
    #[cfg_attr(feature = "wgpu", default)]
    Wgpu,
}


pub use crate::gfx_display::{GraphicsBoard, RasterUnit, WgpuPresent};

impl GraphicsSection {
    /// `threads` when set — an explicit count always wins — or the board's
    /// `default`, reduced on a small host (see [`auto_graphics_threads`]).
    pub fn threads(&self, default: usize) -> usize {
        match self.threads {
            Some(n) => n.max(1),
            None => auto_graphics_threads(default, host_parallelism()),
        }
    }

    pub fn wgpu_present(&self) -> WgpuPresent {
        self.gpu_present.unwrap_or_default()
    }
}

/// VPro's worker threads unless `[graphics] threads` says otherwise.
pub const VPRO_GRAPHICS_THREADS: usize = 2;
/// The O2 engine's threads in all unless `[graphics] threads` says otherwise.
pub const O2_GRAPHICS_THREADS: usize = 3;
fn default_graphics_tile() -> u32 { 32 }
fn default_gpu_backend() -> String { "auto".into() }

impl Default for GraphicsSection {
    fn default() -> Self {
        Self {
            board: None,
            heads: None,
            resolution: None,
            flash: None,
            threads: None,
            tile: default_graphics_tile(),
            raster: RasterUnit::Cpu,
            gpu_present: None,
            gpu_backend: default_gpu_backend(),
            syphon: false,
        }
    }
}

/// Physical shape of the host keyboard: which keys it has, not what they print.
/// The guest applies the character layout itself (PROM `keybd`, IRIX X11
/// keymaps); this only matters because the host reports the US `\|` key
/// (ANSI, above Enter) and the key left of Enter on ISO/JIS boards (`#~` on
/// UK, `]}` on JIS) as the same `Backslash` keycode, while an SGI keyboard
/// sends set-3 `0x5C` for the first and `0x53` for the second
/// (xkeyboard-config `sgi_vndr/indy`: pc101 `<BKSL>` = 100, pc102 `<BKSL>` and
/// jp106 `<AC12>` = 91; X keycode = set-3 code + 8).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
#[clap(rename_all = "lower")]
pub enum KeyboardLayout {
    /// US-style: `\|` above Enter.
    #[default]
    Ansi,
    /// European ISO: extra key left of Z, `#~`-style key left of Enter.
    Iso,
    /// Japanese JIS 106/109: `]}` left of Enter, plus `¥`, `ろ` and the
    /// conversion keys.
    Jis,
}

impl KeyboardLayout {
    pub const ALL: [Self; 3] = [Self::Ansi, Self::Iso, Self::Jis];

    pub fn label(self) -> &'static str {
        match self {
            Self::Ansi => "ANSI (US)",
            Self::Iso => "ISO (European)",
            Self::Jis => "JIS (Japanese)",
        }
    }
}

/// How the CPU's caches are modelled. A runtime choice: each is its own
/// monomorphisation, picked when the machine is built.
///
/// - `full`: the functional caches (`mips_cache_v2`): tags, line data, LRU,
///   write-back, VCE. Memory is stale until a dirty line is written back, and
///   Hit Invalidate discards one, as on a real Indy (cpu-tests'
///   `cache/hit_inv_discards`). A `tcache` build, which every `jitv2` build
///   is, makes it transparent: it keeps the tags and states but writes
///   through to memory.
/// - `shadow`: memory is the only store; tag arrays exist only to answer
///   CACHE instructions (`mips_cache_shadow`). jitv2's inline loads and
///   stores need no tag check against it, so it is the faster model under
///   jitv2. On the interpreter neither model is clearly faster: the shadow
///   costs fewer host instructions in iris-bench's kernel-mode kernels, but
///   under IRIX the difference is within run-to-run spread.
/// - `auto`: `shadow` in a `jitv2` build, `full` otherwise.
///
/// The R10000 family only has the shadow model.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
#[clap(rename_all = "lower")]
pub enum CacheModel {
    #[default]
    Auto,
    Full,
    Shadow,
}

impl CacheModel {
    /// Whether `cpu` runs the shadow cache under this setting.
    pub fn is_shadow(self, cpu: &Part) -> bool {
        match (cpu, self) {
            (cpu, _) if cpu.is_r10000_family() => true,
            (_, Self::Full) => false,
            (_, Self::Shadow) => true,
            (_, Self::Auto) => cfg!(feature = "jitv2"),
        }
    }
}

/// `[machine]` section — platform identity (not performance knobs).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MachineSection {
    #[serde(default)]
    pub profile: MachineProfile,
    /// A part (`r14000_600`) or a family (`r14000`); see `MachineConfig::cpu_part`.
    /// None is the machine's first.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu: Option<String>,
    #[serde(default)]
    pub cache: CacheModel,
    /// Processors populated on each node board, or the machine's default
    /// when unset: read it with [`MachineSection::cpus`]. A machine of two
    /// node boards (two C-bricks, two Origin 2000 or Onyx2 nodes) runs twice
    /// as many: [`MachineConfig::total_cpus`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpus: Option<u8>,
    /// Mints the machine's system id (what `sysinfo -s` and `lmhostid`
    /// print) in iris's own layout: 0 to 4095, 0 the default and a plainly
    /// generic id. Machines with different ids can hold node-locked licenses
    /// side by side. Only the Fuel and Tezro take it. See
    /// [`crate::identity`].
    #[serde(default, skip_serializing_if = "is_zero_u32")]
    pub emu_id: u32,
    /// The CP0 PRId the guest reads, in place of the part's (`prid = 0x0440`). For trying a guest's
    /// handling of a revision iris does not ship as a part; the processor itself is unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prid: Option<u32>,
    /// The FPU's implementation register (FIR, CP1 register 0), in place of the part's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fpu_prid: Option<u32>,
    /// The processor clock over the system clock, as CP0 Config.EC reports it: 2 (the default), 3, 4, 6
    /// or 8 on an R4400, 2 to 8 on an R5000. Only what the guest reads; the R10000 family takes its
    /// divisor from the board's mode word and refuses the key.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clock_multiplier: Option<u8>,
    /// Quirk for the Indy, Indigo2 and IP28 memory controller: `false` keeps a GIO bus timeout
    /// from aborting the read with a bus error, whatever the PROM writes to CPUCTRL1.ABORT_EN.
    /// IRIX 4.0.5H reads the second graphics slot unprotected and panics on the bus error.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gio_timeout_aborts: Option<bool>,

    // The keys below are how a file spells what a machine has beyond the
    // shared keys. In memory they live in the machine's own section
    // (`tezro`, `onyx3000`, ...): [`MachineConfig::fold_machine_keys`] moves
    // them there when a file is loaded, [`MachineConfig::for_writing`] back
    // when one is written, and the code reads the sections. The sections are
    // still read from a file, as the older spelling.
    /// Node boards: the C-bricks of an Origin 3200 or Onyx 3000, the node
    /// boards of an Origin 2000 or Onyx2. Read it with
    /// [`MachineConfig::node_boards`].
    #[serde(default, alias = "c_bricks", skip_serializing_if = "Option::is_none")]
    pub nodes: Option<u8>,
    /// The file that keeps the boot flash between runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flash: Option<String>,
    /// The port that serves CI and `serial_log`: `serial1`, `serial2` or, where the machine has an L1, `l1`. Unset:
    /// the machine's own.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub console: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub l1_port: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub l1_log: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub l1_revision: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub brick_serial: Option<String>,
    /// Fuel: which keyboard and mouse the host's reach.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ps2_input: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usb_input: Option<bool>,
    /// Origin 200, Origin 2000, Onyx2: the module controller's store.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub controller_store: Option<String>,
    /// Origin 2000, Onyx2: the BaseIO card's I/O PROM image.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub io_prom: Option<String>,
    /// O2: a PS/2 mouse on the second port.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mouse: Option<bool>,
    /// O2 test aid: lend a kernel the FPU inside the PROM.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub arcs_fpu: Option<bool>,
}

fn is_zero_u32(v: &u32) -> bool {
    *v == 0
}

impl MachineSection {
    /// The processors populated on each node board: `cpus` as set, or the profile's default. A
    /// machine owns its own default (the Tezro's is
    /// `ip53_machine::DEFAULT_CPUS`); every other profile populates one.
    pub fn cpus(&self) -> u8 {
        self.cpus.unwrap_or(match self.profile {
            MachineProfile::TezroIp53 => crate::ip53_machine::DEFAULT_CPUS,
            _ => 1,
        })
    }
}

/// What only an O2 has (`[o2]` section). The rest of an O2 is the shared
/// keys: `prom` (an override of its built-in PROM image), `nvram` (the PROM's flash,
/// which holds its environment), `banks` (the kit in each DIMM pair),
/// `serial_log`, `headless` (no keyboard, so a serial
/// console instead of the graphics console), `[clock] fixed_mhz` (CP0 Count,
/// half the CPU clock), `[network]`, `[[port_forward]]` and `[scsi.N]`. The
/// deprecated keys below are the old O2-only spellings of those:
/// [`MachineConfig::fold_deprecated`] moves them over when a file is loaded
/// and they are never written back.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct O2Section {
    /// A PS/2 mouse on the second port (with the graphics console).
    #[serde(default = "o2_on")]
    pub mouse: bool,
    /// Test aid, not hardware behaviour: lend a kernel the FPU while it is
    /// inside the PROM (NetBSD prints through the PROM's graphics console
    /// with CU1 clear, and the PROM scrolls with FPU loads).
    #[serde(default, skip_serializing_if = "is_false")]
    pub arcs_fpu: bool,

    /// Deprecated: `prom`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prom: Option<String>,
    /// Deprecated: `nvram`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flash: Option<String>,
    /// Deprecated: `banks`, installed largest kits first.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ram_mb: Option<u32>,
    /// Deprecated: `banks`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dimms: Option<Vec<u32>>,
    /// Deprecated: `[scsi.N]` with `controller` = bus.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub disks: Vec<O2Disk>,
    /// Deprecated: a `serial` device's `tcp:` end at the first port.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub serial_port: Option<u16>,
    /// Deprecated: `serial_log`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub serial_log: Option<String>,
    /// Deprecated: `headless` (its inverse).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub graphics: Option<bool>,
    /// Deprecated: `[clock] fixed_mhz`, which is half of it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_mhz: Option<u32>,
    /// Deprecated: `none` at the Ethernet port when false.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub net: Option<bool>,
    /// Deprecated: `[[port_forward]]`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub forwards: Vec<PortForwardConfig>,
}

impl O2Section {
    /// Left out of a written config when nothing in it was set.
    fn is_default(&self) -> bool {
        self.mouse
            && !self.arcs_fpu
            && self.prom.is_none()
            && self.flash.is_none()
            && self.ram_mb.is_none()
            && self.dimms.is_none()
            && self.disks.is_empty()
            && self.serial_port.is_none()
            && self.serial_log.is_none()
            && self.graphics.is_none()
            && self.cpu_mhz.is_none()
            && self.net.is_none()
            && self.forwards.is_empty()
    }
}

fn is_false(b: &bool) -> bool {
    !*b
}

/// What only an Octane has (`[octane]` section), used with
/// `machine.profile = "octane_ip30"`. The rest is the shared keys: `prom`
/// (the 1 MB flash image; IRIX's `IP30prom.bin` is tried when it is left
/// unset), `nvram` (the DS1685's RAM), `banks` (MB in each HEART bank),
/// `[scsi.N]` (`controller` 0 internal, 1 external), `[network]`,
/// `serial_log` and `[clock] fixed_mhz`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OctaneSection {
    /// A file holding the boot flash, so what the PROM writes there (its
    /// persistent records) survives from run to run. Created from `prom`
    /// when missing; an existing file is used as it stands. Unset: the
    /// flash lives in memory only and every start is from `prom`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flash: Option<String>,
    /// Retired: the board is a `[[devices]]` entry. Kept only so an old
    /// config gets an error naming it.
    #[serde(default, skip_serializing)]
    pub graphics: Option<String>,
}

impl OctaneSection {
    /// Left out of a written config when nothing in it was set.
    fn is_default(&self) -> bool {
        self.flash.is_none()
    }
}

/// `[origin200]`, `[origin2000]` and `[onyx2]`: the keys the IP27 machines have
/// beyond the shared ones. Each product reads the table named for it
/// ([`MachineConfig::ip27_section`]); the Origin 200 has one node, so `nodes`
/// is refused there.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Ip27Section {
    /// Node boards on a deskside: 1 or 2. The second joins the first by the
    /// direct cable.
    #[serde(default = "default_ip27_nodes")]
    pub nodes: u8,
    /// Persistent 1 MiB node boot flash (of the first node on a deskside; the
    /// second keeps its own beside it, at the name with `.1` added). Absent
    /// means volatile.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flash: Option<String>,
    /// Persistent 2048-byte store for the module controller. Absent means
    /// volatile.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub controller_store: Option<String>,
    /// The BaseIO card's I/O PROM image (`io6prom.img`, beside the node PROM
    /// on the IRIX 6.5.30 media), loaded into the Bridge's boot flash;
    /// `(embedded)`, or leaving it unset, loads the PROM built into iris. A
    /// deskside key; the Origin 200 has no BaseIO card.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub io_prom: Option<String>,
}

fn default_ip27_nodes() -> u8 { 1 }

impl Default for Ip27Section {
    fn default() -> Self {
        Self { nodes: default_ip27_nodes(), flash: None, controller_store: None, io_prom: None }
    }
}

impl Ip27Section {
    /// Left out of a written config when nothing in it was set.
    fn is_default(&self) -> bool {
        self.nodes == default_ip27_nodes() && self.flash.is_none() && self.controller_store.is_none() && self.io_prom.is_none()
    }
}

/// An entry of the deprecated `o2.disks` list; see [`O2Section::disks`].
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct O2Disk {
    pub id: u8,
    /// The controller: 0 (internal, ids 1-4 under IRIX) or 1 (external).
    #[serde(default)]
    pub bus: u8,
    pub path: String,
    #[serde(default)]
    pub cdrom: bool,
    /// Copy-on-write, as `[scsi.N] overlay`: the image is never written,
    /// writes go to `{path}.overlay`, and a snapshot carries them, so its
    /// disk matches its memory.
    #[serde(default)]
    pub overlay: bool,
}

fn o2_on() -> bool {
    true
}

impl Default for O2Section {
    fn default() -> Self {
        Self {
            mouse: true,
            arcs_fpu: false,
            prom: None,
            flash: None,
            ram_mb: None,
            dimms: None,
            disks: Vec::new(),
            serial_port: None,
            serial_log: None,
            graphics: None,
            cpu_mhz: None,
            net: None,
            forwards: Vec::new(),
        }
    }
}

/// Misc debug/capture runtime tuning (`[debug]` section). Handed to the
/// `iris_env` registry at Start. These knobs are independent of any particular JIT engine —
/// no_idle disables the interpreter's idle-park path, and `log` turns trace points on
/// from startup (see `devlog`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct DebugConfig {
    /// Retired: iris-gui's GL capture path is gone (every board now hands
    /// over a finished frame). Still read, so older configs load; ignored.
    #[serde(default, skip_serializing)]
    pub gui_gl_capture: bool,
    #[serde(default)]
    pub no_idle: bool,
    /// Trace points to turn on at startup, as for the monitor's `log`.
    #[serde(default, skip_serializing_if = "String::is_empty", alias = "debug_log")]
    pub log: String,
    /// Monitor commands to run once the machine is built, before the CPU starts.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub startup: Vec<String>,
}

impl Default for DebugConfig {
    fn default() -> Self {
        Self {
            gui_gl_capture: false,
            no_idle: false,
            log: String::new(),
            startup: Vec::new(),
        }
    }
}

impl DebugConfig {
    /// Hand `[debug]` to the `iris_env` registry (the CLI and iris-gui call
    /// this before `Machine::new`). `no_idle = true` turns `IRIS_IDLE` off;
    /// `false` means the config does not mention it, so whatever the
    /// environment says stands (`IRIS_IDLE=0 iris --config foo.toml` still
    /// never parks).
    pub fn apply_env(&self) {
        if self.no_idle {
            iris_env::IDLE.set(false);
        }
    }
}

pub use iris_cpu::JitCompile;

/// jitv2 compile-pool tuning (`[jitv2]` section): the compile-pool thread
/// count, fixed at process startup, never changed at runtime — see
/// `CompileQueue::set_thread_count`'s own doc comment for why — plus the
/// persistent on-disk code cache (`iris-cpu/src/jitv2/pcache.rs`), handed to
/// the `iris_env` registry at `Start` the same way `DebugConfig` hands over
/// `[debug]` (see `Jitv2Config::apply_env`). `cache`/`cache_dir` are also the
/// `IRIS_JIT_CACHE`/`IRIS_JIT_CACHE_DIR` environment variables, which still
/// work when the config is false/blank; enabled/nonempty config values win.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Jitv2Config {
    /// Compile-pool threads. Unset, `AUTO_JITV2_THREADS_MAX` on a host
    /// with more usable CPUs than that; otherwise one per guest CPU, capped by the host's usable CPUs with
    /// one held back for the device threads (see
    /// [`MachineConfig::settle_jitv2_threads`] and [`auto_jitv2_threads`]).
    #[serde(default = "default_jitv2_threads")]
    pub threads: usize,
    /// Compile on the pool's threads (`async`, the default) or on the CPU
    /// thread at the dispatch gate (`sync`). See [`JitCompile`].
    #[serde(default)]
    pub compile: JitCompile,
    /// How many consecutive guest instructions share one pending-interrupt
    /// check in compiled code (`j2 intrun`; `IRIS_JIT_INTRUN` overrides
    /// this when set). The default, 1, checks at every instruction. A higher
    /// run emits fewer checks and smaller regions, which measured faster on a
    /// 2-core host, and takes timer and device interrupts up to that many
    /// guest instructions late. It is a setting for the hosts that gain, not
    /// the default for all. Range 1..=[`MAX_JITV2_INTRUN`]; 8 gets nearly all
    /// of the gain.
    #[serde(default = "default_jitv2_intrun", skip_serializing_if = "is_default_jitv2_intrun")]
    pub intrun: u32,
    /// Keep compiled pages on disk across runs (`IRIS_JIT_CACHE`). 86-95%
    /// warm hits in the measurements in `docs/jitv2-persistent-cache.md`.
    #[serde(default)]
    pub cache: bool,
    /// Where to keep the cache (`IRIS_JIT_CACHE_DIR`). Blank (the default)
    /// means the platform's user cache directory — `~/Library/Caches` on
    /// macOS, `%LOCALAPPDATA%` on Windows, `$XDG_CACHE_HOME` or `~/.cache`
    /// elsewhere — with `iris/jitv2` inside it; see `pcache::default_base`.
    /// A directory that doesn't exist yet is created on first use.
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub cache_dir: String,
}

fn default_jitv2_threads() -> usize { 1 }

/// The unset `[jitv2] intrun` default (`j2 intrun`'s compile-time run
/// length). Mirrors `jitv2::codegen::DEFAULT_INTERRUPT_RUN` in iris-cpu;
/// a test asserts the two agree under the `jitv2` feature.
pub const DEFAULT_JITV2_INTRUN: u32 = 1;

/// The largest `[jitv2] intrun` accepted. Mirrors
/// `jitv2::codegen::MAX_INTERRUPT_RUN` in iris-cpu (asserted there too).
pub const MAX_JITV2_INTRUN: u32 = 32;

fn default_jitv2_intrun() -> u32 { DEFAULT_JITV2_INTRUN }

fn is_default_jitv2_intrun(n: &u32) -> bool { *n == DEFAULT_JITV2_INTRUN }

/// Most compile threads an unset `[jitv2] threads` gives: what was measured.
/// Four threads cut IRIX login time by 12-19% against one in the median and
/// single-CPU runs measured.
pub const AUTO_JITV2_THREADS_MAX: usize = 4;

/// Host CPUs held back for the emulator's own device threads (the graphics
/// compose, SCSI, ethernet, audio and timer threads) when the compile pool
/// is auto-sized. One is the smallest reserve that keeps the pool off the
/// device threads' backs on a small host.
pub const AUTO_JITV2_HOST_RESERVE: usize = 1;

/// The host's usable parallelism — the logical CPUs this process may run
/// on. `available_parallelism` honours the CPU affinity mask and cgroup
/// quotas, so a container or a pinned process sees its own budget rather
/// than the machine's.
pub fn host_parallelism() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

/// The compile-pool size for a guest with `guest_cpus` processors on a host
/// with `host_cpus` usable CPUs, and why that size.
///
/// The pool wants one worker per guest CPU — each CPU asks for its own
/// pages, and a single worker kept a 4-CPU Tezro's boot waiting on
/// compiles — capped at [`AUTO_JITV2_THREADS_MAX`], and on a host with
/// more usable CPUs than that cap it simply runs at the cap (below). The
/// host's CPU count caps it either way, one CPU held back for the device
/// threads: a worker needs a CPU of its own to run on, and the graphics
/// compose, SCSI, ethernet, audio and timer threads need one too.
///
/// The guest's own CPU threads are **not** subtracted from the pool's
/// budget. They are the ones waiting for the compiles: a guest CPU that
/// reaches a page with no compiled code does not block, it keeps running
/// the interpreter until the pool publishes the page (see the dispatch
/// gate in `iris-cpu/src/mips_exec.rs`). The measured boot profile left the
/// workers under half busy each while the guest's own threads ran at a
/// quarter of a CPU — so the host had room to spare during exactly the
/// phase the pool exists for, and a rule that also reserved the guest's
/// CPUs left most of a small host idle through it.
///
/// On a host with more usable CPUs than the cap, the guest's size stops
/// mattering: boot is compile-bound (four workers cut IRIX login time by
/// 12-19% against one), and tying a one-CPU guest to a single worker
/// idles the rest of a large host through exactly that phase. The small
/// host keeps the guest-tied size: there, extra workers measured slower
/// again on compute kernels (their compile churn shares the guest's
/// memory bandwidth and last-level cache), however much they helped
/// compile-starved ones.
///
/// Returns `(threads, reason)`; the reason is what `j2 threads` reports.
pub fn auto_jitv2_threads(guest_cpus: usize, host_cpus: usize) -> (usize, String) {
    // Never zero: a pool with no workers would compile nothing and the
    // guest would run the interpreter forever.
    let usable = host_cpus.saturating_sub(AUTO_JITV2_HOST_RESERVE).max(1);
    let want = if usable > AUTO_JITV2_THREADS_MAX {
        AUTO_JITV2_THREADS_MAX
    } else {
        guest_cpus.clamp(1, AUTO_JITV2_THREADS_MAX)
    };
    let threads = want.min(usable);
    let reason = if usable > AUTO_JITV2_THREADS_MAX {
        format!("auto: {threads} workers (the host's {host_cpus} usable CPUs have cores to spare beyond the guest's own)")
    } else if usable >= want {
        format!("auto: one worker per guest CPU ({want}); the host's {host_cpus} usable CPUs have room")
    } else {
        format!(
            "auto: {threads} of {want} workers — the host's {host_cpus} usable CPUs leave {usable} for the pool ({AUTO_JITV2_HOST_RESERVE} held back for the device threads)"
        )
    };
    (threads, reason)
}

/// The raster thread count for a board whose default is `default` when
/// `[graphics] threads` is unset: `default`, less one on a host with at
/// most four usable CPUs, and one on a host with at most two.
///
/// The boards' own front-end and raster threads (VPro's work and raster
/// threads, the O2 engine thread the count includes, Kona's `kona-hip`)
/// are not part of any budget here — they mostly wait on the workers —
/// but together with the guest CPU thread and the display refresh they
/// are always runnable while a frame draws. On a two-logical-CPU host
/// the default pool alone oversubscribes it several times over, and the
/// guest CPU thread — which transforms the geometry the workers shade —
/// pays for the context switches. One fewer worker on a four-logical-CPU
/// host (a desktop i3's two cores with hyperthreading) leaves the guest
/// CPU and the display a core to land on. An explicit `[graphics]
/// threads` is never reduced.
pub fn auto_graphics_threads(default: usize, host_cpus: usize) -> usize {
    let default = default.max(1);
    if host_cpus <= 2 {
        1
    } else if host_cpus <= 4 {
        default.saturating_sub(1).max(1)
    } else {
        default
    }
}

impl Default for Jitv2Config {
    fn default() -> Self {
        Self { threads: default_jitv2_threads(), compile: JitCompile::default(), intrun: DEFAULT_JITV2_INTRUN, cache: false, cache_dir: String::new() }
    }
}

impl Jitv2Config {
    /// Hand `[jitv2] cache` and `cache_dir` to the `iris_env` registry (the
    /// CLI and iris-gui call this before `Machine::new`). `cache = true` turns
    /// `IRIS_JIT_CACHE` on and a non-empty `cache_dir` sets
    /// `IRIS_JIT_CACHE_DIR`; false and blank leave the environment's values
    /// alone, as in `DebugConfig::apply_env`. The directory can only be given
    /// before the cache first looks it up; a later one is reported and ignored.
    ///
    /// `[jitv2] intrun` is applied to the codegen's run length here too,
    /// on every machine start (so iris-gui's Stop/Start picks up an edit),
    /// unless `IRIS_JIT_INTRUN` is set in the environment — the env var
    /// seeds the same knob at first compile and wins over the config file,
    /// so a shell-level override beats a saved machine setting.
    pub fn apply_env(&self) {
        #[cfg(feature = "jitv2")]
        if iris_env::JIT_INTRUN.get().is_none() {
            crate::cpu::jitv2::codegen::Codegen::set_interrupt_run(self.intrun);
        }
        if self.cache {
            iris_env::JIT_CACHE.set(true);
        }
        if !self.cache_dir.is_empty()
            && !iris_env::JIT_CACHE_DIR.set_first(self.cache_dir.as_str())
            && iris_env::JIT_CACHE_DIR.get() != Some(self.cache_dir.as_str())
        {
            eprintln!(
                "iris: [jitv2] cache_dir = {:?} comes too late, the cache already uses {:?}",
                self.cache_dir,
                iris_env::JIT_CACHE_DIR.get().unwrap_or("the default directory")
            );
        }
    }
}

/// `[clock]` section — CP0 Count/Compare timer frequency.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ClockConfig {
    /// CP0 Count frequency in MHz. Count ticks at a fixed rate; there is no
    /// runtime inference. None selects half the configured part's clock
    /// (`Part::count_hz`). IRIX reports twice the Count rate as CPU MHz,
    /// and the O2's PROM measures it the same way; host emulation throughput
    /// is independent of this setting.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fixed_mhz: Option<f64>,
}

impl ClockConfig {
    /// The Count rate for `cpu`: `fixed_mhz`, else half the part's clock.
    pub fn count_hz(&self, cpu: &Part) -> u64 {
        self.fixed_mhz.map_or(cpu.count_hz(), |mhz| (mhz * 1_000_000.0) as u64)
    }
}

impl Default for ClockConfig {
    fn default() -> Self {
        Self { fixed_mhz: None }
    }
}

// The real-time clocks' calendar arithmetic lives in `iris-time`: it needs
// no bus, no device and no thread, so it is testable on its own. It is
// re-exported here because `[rtc_offset]` is part of this file's
// configuration and every caller already reaches for `crate::config`.
pub use iris_time::{
    civil_from_days, days_from_civil, days_in_month, format_unix_utc, is_leap_year, parse_unix_utc, step_months, RtcOffset,
    RTC_MAX_UNIX, RTC_MIN_UNIX,
};

/// Host-side performance tuning (`[perf]` section).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct PerfConfig {
    #[serde(default)]
    pub thread_affinity: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_core: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rex3_core: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refresh_core: Option<u32>,
    /// macOS: keep full speed while the window is covered, at the cost of
    /// heat and battery. Off lets App Nap slow the machine down.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub full_speed_hidden: bool,
}

impl PerfConfig {
    /// Hand over what a machine's threads read as they start (the CLI and the
    /// front ends call this before each start, so a change needs no new process).
    pub fn apply(&self) {
        crate::thread_affinity::set_full_speed_hidden(self.full_speed_hidden);
    }
}

impl Default for PerfConfig {
    fn default() -> Self {
        Self {
            thread_affinity: false,
            cpu_core: None,
            rex3_core: None,
            refresh_core: None,
            full_speed_hidden: false,
        }
    }
}

/// Which host audio system the sound devices play through.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum AudioHost {
    /// The platform's usual one: CoreAudio on macOS and iOS, WASAPI on Windows, a
    /// PulseAudio server (or PipeWire's pipewire-pulse) on Linux and the
    /// other Unixes. `alsa` in an older configuration means this.
    #[default]
    #[serde(alias = "alsa")]
    #[value(alias = "alsa")]
    Default,
    /// A PulseAudio server, or PipeWire's pipewire-pulse (Unix).
    #[serde(alias = "pulseaudio")]
    #[value(alias = "pulseaudio")]
    Pulse,
    /// WASAPI (Windows).
    Wasapi,
    /// CoreAudio (macOS, iOS).
    Coreaudio,
    /// Nothing: the devices run and their sound is discarded in real time.
    Null,
}

/// Host audio output of one sound device.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioConfig {
    /// Host audio system to play through. Default: the platform's usual one.
    #[serde(default)]
    pub host: AudioHost,
    /// How much sound (ms) the stream holds before it plays, and keeps
    /// queued afterwards: the margin against the emulated device running
    /// late, and the latency added. Default 20.
    #[serde(default = "default_audio_prebuf_ms")]
    pub prebuf_ms: u64,
    /// How much (ms) the host's device should buffer. Unset: the host
    /// system's low-latency default.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latency_ms: Option<u64>,
    /// Speakers a multichannel card (the Tezro's) plays to: 2, 4, 6 or 8.
    /// The card folds its channels down to this many. Default 2.
    #[serde(default = "default_audio_channels", skip_serializing_if = "is_default_audio_channels")]
    pub channels: usize,
    /// What the machine's analog input records: `default`, the host's
    /// default input, or a host device by name. Unset or `off`: silence.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input: Option<String>,
    /// Where a digital card's output plays: `default`, a host device by
    /// name, or `off`. Unset: the default one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<String>,
    /// The first of that device's channels to play to, counted from 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_first: Option<usize>,
    /// Play into this WAV file instead of a sound card: 48 kHz 16-bit,
    /// written as the host stream would play it, in real time.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<std::path::PathBuf>,

    /// The older `cpal_buffer_frames`: the host buffer as a count of stereo
    /// frames, before it was said in milliseconds. `legacy` turns it into
    /// `latency_ms`. This table is not `deny_unknown_fields`, so an older
    /// file's key was read and silently thrown away rather than refused;
    /// keeping the field is what makes the setting survive.
    #[serde(default, rename = "cpal_buffer_frames", skip_serializing)]
    pub legacy_cpal_buffer_frames: Option<u32>,
}

impl AudioConfig {
    /// What the analog input records from the host: `input`, or silence when
    /// unset or when sound goes to no host system (`null`, a WAV file), so a
    /// headless run never opens the host's microphone.
    pub fn host_input(&self) -> &str {
        match &self.input {
            Some(i) if self.host != AudioHost::Null && self.file.is_none() => i,
            _ => crate::audio_input::OFF,
        }
    }

    /// The older fixed host buffer, in stereo frames, as the milliseconds the
    /// host device should buffer. The stream is 48 kHz, so a frame is 1/48 ms,
    /// rounded up so the buffer is never asked to be smaller than it was. An
    /// explicit `latency_ms` is the current spelling and wins.
    pub fn fold_buffer_frames(&mut self) {
        let Some(frames) = self.legacy_cpal_buffer_frames.take() else { return };
        if self.latency_ms.is_none() {
            self.latency_ms = Some(u64::from(frames).div_ceil(48).max(1));
        }
    }
}

/// An `audio` entry: the host output of a sound chip.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct AudioDevice {
    /// A host audio system (`default`, `pulse`, `wasapi`, `coreaudio` or `null`), or `file:PATH`: a 48 kHz 16-bit WAV file.
    #[serde(default = "default_audio_backend")]
    pub backend: String,
    #[serde(default = "default_audio_prebuf_ms")]
    pub prebuf_ms: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub latency_ms: Option<u64>,
    #[serde(default = "default_audio_channels")]
    pub channels: usize,
    /// What the analog input records: `default`, a host device by name, or `off`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input: Option<String>,
    /// The first of the input device's channels to take, counted from 1: a digital input's.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_first: Option<usize>,
    /// Where a digital output plays: `default`, a host device by name, or `off`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<String>,
    /// The first of the output device's channels to play to, counted from 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_first: Option<usize>,
}

fn default_audio_backend() -> String { "default".into() }

impl Default for AudioDevice {
    fn default() -> Self { AudioConfig::default().into() }
}

impl From<AudioConfig> for AudioDevice {
    fn from(a: AudioConfig) -> Self {
        let backend = a.file.map_or_else(|| a.host.to_possible_value().map_or_else(default_audio_backend, |v| v.get_name().into()), |f| format!("file:{}", f.display()));
        AudioDevice { backend, prebuf_ms: a.prebuf_ms, latency_ms: a.latency_ms, channels: a.channels, input: a.input, input_first: None, output: a.output, output_first: a.output_first }
    }
}

impl AudioDevice {
    pub fn config(&self) -> Result<AudioConfig, String> {
        let (host, file) = match self.backend.split_once(':') {
            Some(("file", path)) if !path.is_empty() => (AudioHost::Default, Some(path.into())),
            Some(_) => return Err(format!("backend \"{}\" is not a host audio system or file:PATH", self.backend)),
            None => (AudioHost::from_str(&self.backend, true).map_err(|_| format!("backend \"{}\" is not default, pulse, wasapi, coreaudio, null or file:PATH", self.backend))?, None),
        };
        if let Some(input) = &self.input {
            crate::audio_input::check(input)?;
        }
        if self.input_first == Some(0) {
            return Err("input_first: channels are counted from 1".into());
        }
        if let Some(output) = &self.output {
            crate::audio_output::check(output)?;
        }
        if self.output_first == Some(0) {
            return Err("output_first: channels are counted from 1".into());
        }
        Ok(AudioConfig { host, file, prebuf_ms: self.prebuf_ms, latency_ms: self.latency_ms, channels: self.channels, input: self.input.clone(), output: self.output.clone(), output_first: self.output_first, ..Default::default() })
    }
}

/// What the entry at a digital sound input asks for: the source and the first
/// of its channels, from 0. No entry is no cable.
pub fn digital_source(entry: Option<&DeviceModel>) -> (String, usize) {
    match entry {
        Some(DeviceModel::Audio(a)) => (a.input.clone().unwrap_or_else(|| crate::audio_input::OFF.into()), a.input_first.unwrap_or(1).saturating_sub(1)),
        _ => (crate::audio_input::OFF.into(), 0),
    }
}

/// What the entry at a digital sound output asks for. One that names no
/// `output`, and no entry, is no cable.
pub fn digital_output(entry: Option<&DeviceModel>) -> AudioConfig {
    let mut a = match entry {
        Some(DeviceModel::Audio(_)) => AudioConfig::at_port(entry),
        _ => AudioConfig::default(),
    };
    if a.output.is_none() && a.file.is_none() {
        a.output = Some(crate::audio_input::OFF.into());
    }
    a
}

impl AudioConfig {
    /// What the entry at a sound port asks for: no entry plays to the host, `none` keeps the chip and discards its sound.
    pub fn at_port(entry: Option<&DeviceModel>) -> AudioConfig {
        match entry {
            Some(DeviceModel::Audio(a)) => a.config().expect("audio backend: validate() should have caught this"),
            Some(DeviceModel::Empty) => AudioConfig { host: AudioHost::Null, ..Default::default() },
            _ => AudioConfig::default(),
        }
    }
}

fn default_audio_prebuf_ms() -> u64 { 20 }
fn default_audio_channels() -> usize { 2 }
fn is_default_audio_channels(n: &usize) -> bool { *n == 2 }

impl Default for AudioConfig {
    fn default() -> Self {
        Self { host: AudioHost::Default, prebuf_ms: default_audio_prebuf_ms(), latency_ms: None, channels: default_audio_channels(), input: None, output: None, output_first: None, file: None, legacy_cpal_buffer_frames: None }
    }
}

/// The built-in VNC server (`[vnc]` section). Off unless `listen` is set.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct VncConfig {
    /// Address to serve on, `host:port` (a bare port means 127.0.0.1).
    /// Without a password, keep it on loopback.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub listen: Option<String>,
    /// Most frames a second sent to a viewer (default 30).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_fps: Option<u32>,
    /// File holding the VNC password (first 8 bytes; a trailing newline is
    /// dropped). Without it the `IRIS_VNC_PASSWORD_FILE` and
    /// `IRIS_VNC_PASSWORD` environment variables are tried, then no password.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub password_file: Option<String>,
}

/// VINO video-in as the machine reads it: the `camera` entry at its video input. Also the older `[vino]` table.
#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct VinoConfig {
    pub source: VinoSource,
    pub standard: VinoStandard,
    /// The host camera to open, for `VinoSource::Camera`.
    pub camera_index: u32,
    pub fit: crate::dev::camera::Fit,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FuelSection {
    /// Persistent 16 MiB boot flash store; absent means volatile flash.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flash: Option<String>,
    /// L1 host console TCP port.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub l1_port: Option<u16>,
    /// L1 log, when the L1 is not the console.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub l1_log: Option<String>,
    /// Attach the PS/2 keyboard and mouse controller in the onboard IOC3 and
    /// feed it the host's keyboard and mouse.
    #[serde(default = "default_fuel_input")]
    pub ps2_input: bool,
    /// Connect a USB keyboard and mouse into the OHCI controller's first two
    /// root ports and send the host's keyboard and mouse to them instead of
    /// the PS/2 pair. Off by default: the Fuel's manual and its PROM treat
    /// PS/2 as the standard keyboard and mouse.
    #[serde(default)]
    pub usb_input: bool,
    /// L1 firmware revision as "major.minor.patch", reported to request
    /// 0x0005. Unset: 1.48.1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub l1_revision: Option<String>,
    /// Brick serial reported to L1 request 0x0004, at most 37 bytes. Unset:
    /// the marked synthetic `EMUN00`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub brick_serial: Option<String>,
}

fn default_fuel_input() -> bool { true }

impl Default for FuelSection {
    fn default() -> Self {
        Self {
            flash: None,
            l1_port: None,
            l1_log: None,
            ps2_input: true,
            usb_input: false,
            l1_revision: None,
            brick_serial: None,
        }
    }
}

impl FuelSection {
    /// Left out of a written config when nothing in it was set.
    fn is_default(&self) -> bool {
        self.flash.is_none()
            && self.l1_port.is_none()
            && self.l1_log.is_none()
            && self.ps2_input
            && !self.usb_input
            && self.l1_revision.is_none()
            && self.brick_serial.is_none()
    }
}

/// `[origin3200]`: the keys the Origin 3200 has beyond the shared ones.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Ip35Section {
    /// C-bricks: 1 or 2. Two are joined by the direct NUMAlink cable, with no
    /// router. The I-brick is cabled to the first. Unset: 1, or 2 on an Onyx
    /// 3000 with a V12, whose V-brick then has a C-brick of its own
    /// ([`MachineConfig::c_bricks`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub c_bricks: Option<u8>,
    /// Persistent 16 MiB boot flash of the first C-brick (the second keeps its
    /// own beside it, at the name with `.1` added). Absent means volatile.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flash: Option<String>,
    /// The first C-brick's L1 host console TCP port.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub l1_port: Option<u16>,
    /// L1 log, when the L1 is not the console.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub l1_log: Option<String>,
    /// L1 firmware revision as "major.minor.patch", reported to request
    /// 0x0005. Unset: 1.48.1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub l1_revision: Option<String>,
    /// Brick serial the first C-brick reports to L1 request 0x0004, at most 37
    /// bytes. Unset: the marked synthetic `EMUN00`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub brick_serial: Option<String>,
}

impl Default for Ip35Section {
    fn default() -> Self {
        Self {
            c_bricks: None,
            flash: None,
            l1_port: None,
            l1_log: None,
            l1_revision: None,
            brick_serial: None,
        }
    }
}

impl Ip35Section {
    /// Left out of a written config when nothing in it was set.
    fn is_default(&self) -> bool {
        self.c_bricks.is_none()
            && self.flash.is_none()
            && self.l1_port.is_none()
            && self.l1_log.is_none()
            && self.l1_revision.is_none()
            && self.brick_serial.is_none()
    }
}

/// The processor counts a Tezro board holds.
pub const TEZRO_CPUS: [u8; 3] = [1, 2, 4];

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TezroSection {
    /// Persistent 16 MiB boot flash store; absent means volatile flash.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flash: Option<String>,
    /// L1 host console TCP port.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub l1_port: Option<u16>,
    /// L1 log, when the L1 is not the console.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub l1_log: Option<String>,
}

impl TezroSection {
    /// Left out of a written config when nothing in it was set.
    fn is_default(&self) -> bool {
        self.flash.is_none() && self.l1_port.is_none() && self.l1_log.is_none()
    }
}

/// Top-level machine configuration.
///
/// Field order matters for TOML export: the `toml` serializer requires every
/// scalar/inline-value field to be emitted before any table or array-of-table
/// field, so all scalars are declared first and the table-valued fields
/// (`scsi`, `nfs`, `port_forward`) come last.
///
/// `deny_unknown_fields` makes typos and misplaced keys a hard parse error
/// instead of silently ignoring them. This catches a common footgun: writing
/// `mode = "pcap"` at the top level (because `[network]` was left commented
/// out) used to be silently dropped, so PCAP never engaged and networking
/// quietly stayed on NAT.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MachineConfig {
    /// The file's schema version, [`SCHEMA`]. Accepted and ignored: a stamp
    /// no older build knows would be refused by it, so this build reads one
    /// and writes none. A file stamped newer than this build is refused with
    /// what to do about it (see `parse_toml`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema: Option<u32>,

    /// Path to the PROM ROM image.
    #[serde(default = "default_prom")]
    pub prom: String,

    /// Path to the NVRAM file. The emulated DS1386 NVRAM is loaded from
    /// here at startup (if the file exists) and `iris-ci rtc-save` writes
    /// back to it by default. Per-config NVRAM files avoid the footgun
    /// where two configs (e.g. iris-irix53.toml and iris-irix65.toml)
    /// otherwise share `nvram.bin` and overwrite each other's PROM env.
    #[serde(default = "default_nvram")]
    pub nvram: String,

    /// Path to the Indigo2 (IP22/IP28) motherboard EEPROM file (93CS56 — NVRAM
    /// env vars + MAC, see `nveeprom` monitor command). Loaded at startup
    /// if the file exists; saved on Stop and by `nveeprom save` by default.
    /// Ignored on Indy (no such chip). Per-config files avoid the same
    /// cross-install footgun as `nvram`.
    #[serde(default = "default_nveeprom")]
    pub nveeprom: String,

    /// RAM bank sizes in MB, one per bank, up to [`MAX_BANKS`]. The profile
    /// supplies the bank count (`MachineProfile::memory_banks`); unused entries
    /// must be zero. Fuel uses two; Tezro and IP35 brick machines use eight.
    /// On the Indy and Indigo2 a bank is 0 (absent), 8, 16, 32, 64 or 128 MB
    /// (the IP28 also 256 or 512); on the O2 it is the kit in a DIMM pair, 32,
    /// 64, 128 or 256 MB, largest first from pair A. A config may list fewer
    /// than eight; the rest are 0, and a config is written back with the
    /// trailing zeros beyond the fourth trimmed.
    #[serde(default = "default_banks", with = "banks_serde")]
    pub banks: [u32; MAX_BANKS],

    /// Whether `banks` was given (in the config file or by `--bank0..3`), as
    /// opposed to left at the generic default, so that a value equal to the
    /// default still counts as chosen. Tezro and IP35 brick machines read it.
    #[serde(skip)]
    pub banks_set: bool,

    /// Whether `[jitv2] threads` was given (in the config file or by
    /// `--jitv2-threads`). When not, the pool follows the CPU count and the
    /// host's usable CPUs.
    #[serde(skip)]
    pub jitv2_threads_set: bool,

    /// Why the compile pool is sized as it is — the auto-sizing
    /// explanation, or "set explicitly". Not a config key: it is derived
    /// from the guest's CPU count and the host's parallelism, and reported
    /// by `j2 threads`.
    #[serde(skip)]
    pub jitv2_threads_reason: String,

    /// Window scale factor (1 = native, 2 = 2× for HiDPI/4K). CLI --2x overrides this.
    #[serde(default = "default_scale")]
    pub scale: u32,

    /// Suppress the standalone window and unplug the keyboard, so a PROM that
    /// finds none uses its serial console. Every graphics board stays fitted;
    /// leave graphics out with a `none` entry at `graphics`. Use `no_audio`
    /// independently to suppress host audio output.
    #[serde(default)]
    pub headless: bool,

    /// Disable audio output on machines with audio support, independently
    /// of headless mode and the selected graphics board.
    #[serde(default)]
    pub no_audio: bool,

    /// If Some(port), start the GDB RSP stub on that TCP port.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gdb_port: Option<u16>,

    /// TCP port of the monitor console on 127.0.0.1; None means the usual
    /// 8888 (`crate::monitor::DEFAULT_PORT`). Two iris processes running at
    /// once need different ports: the second can't bind the first's, and
    /// then has no monitor.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub monitor_port: Option<u16>,

    /// Physical host keyboard: `ansi` (default), `iso` or `jis`. Set `jis`
    /// with a Japanese keyboard and the PROM's `keybd` set to Japanese. See
    /// [`KeyboardLayout`].
    #[serde(default, skip_serializing_if = "is_default_keyboard")]
    pub keyboard: KeyboardLayout,

    /// If Some(path), load this static ELF32 MSB binary into RAM at startup and
    /// set PC to its entry point (bare-metal test binaries; see --load-elf).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub load_elf: Option<String>,

    /// Start a Perfetto trace into this file at startup (`--perfetto`;
    /// needs the `perfetto` feature). Categories and clock as for the
    /// monitor's `perfetto start`.
    #[serde(skip)]
    pub perfetto: Option<String>,
    #[serde(skip)]
    pub perfetto_cats: Option<String>,
    #[serde(skip)]
    pub perfetto_clock: Option<String>,

    /// The older test-device keys and `--test-device`, read by `legacy`; see
    /// src/dev/testdev.rs for the device.
    #[serde(default)]
    pub test_device: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub test_device_dump: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub test_device_run_config: Option<String>,

    /// cheritest convention: a guest write to CP0 register 26 triggers the same
    /// dump as the test device's DUMP register. Off by default and must stay
    /// that way for a normal boot — CP0 26 is ECC on a real R4400 and the PROM
    /// writes it during cache initialisation.
    #[serde(default)]
    pub cheritest_dump_hook: bool,

    /// NAT subnet in CIDR notation (e.g. "192.168.5.0/24").
    /// The gateway gets host .1 and the guest (IRIX) gets host .2.
    /// Defaults to "192.168.0.0/24" if not set.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nat_subnet: Option<String>,

    /// CI mode: opens a control socket for automation, applies speed-favoring
    /// fidelity shortcuts. Hides the host window unless ci_display is set;
    /// offscreen graphics remain active unless headless is explicitly set.
    #[serde(default)]
    pub ci: bool,

    /// Unix socket path or TCP host:port for CI control. Used only when `ci` is true.
    #[serde(default = "default_ci_socket")]
    pub ci_socket: String,

    /// With `ci`, keep the Newport window visible (deferred rendering) for
    /// interactive test development.
    #[serde(default)]
    pub ci_display: bool,

    /// Pixels of host trackpad/wheel movement that equal one PS/2 scroll
    /// detent. Lower = faster scroll; higher = slower. Default 40.
    /// Tune if scroll feels too fast or too slow on your hardware.
    #[serde(default = "default_scroll_pixels_per_line")]
    pub mouse_scroll_pixels_per_line: f64,

    /// Lock the window's aspect ratio to the emulated display (picture +
    /// status bar) while resizing, so it fills the window without letterbox
    /// bars. Set to false if you have a non-standard monitor and prefer free
    /// resizing — the display is then letterboxed to fit. Default: true.
    #[serde(default = "default_lock_aspect_ratio")]
    pub lock_aspect_ratio: bool,

    /// What draws the window: `wgpu` (the default in builds with the `wgpu`
    /// feature: the host GPU through wgpu, where boards compose their frames
    /// with no readback) or `gl` (the fallback, and the default without
    /// the feature). A window that cannot get a wgpu device draws with GL.
    /// The iris-gui front end has its own window and ignores this.
    #[serde(default)]
    pub renderer: UiRenderer,
    /// Wait for the host display's vertical sync when a frame is shown.
    /// Off, frames are shown at once and the guest's video timing is kept
    /// whatever the host monitor's rate. On, a present can hold the display
    /// thread for a host frame, which also delays the guest's retrace.
    #[serde(default)]
    pub vsync: bool,

    /// Optional file path that will receive every byte the guest emits on
    /// its serial console, added to if the file exists (see
    /// `serial_log_overwrite`). Useful for keeping a continuously-updated
    /// transcript of the install or test run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub serial_log: Option<String>,

    /// Start `serial_log` and the other serial logs over each run instead of
    /// adding to them, so a script tailing the file sees only this run.
    #[serde(default)]
    pub serial_log_overwrite: bool,

    /// Prefix each completed line of `serial_log` with a UTC ISO-8601 stamp.
    /// `off` (the default) writes raw bytes, byte-for-byte a transcript.
    #[serde(default)]
    pub serial_log_timestamps: crate::dev::serial_log::SerialLogTimestamps,

    // --- table / array-of-table fields: must be emitted after all scalars ---

    /// The placed devices, `[[devices]]`. Written even when empty, so a
    /// machine with no disks reads back without the default ones.
    #[serde(default)]
    pub devices: Vec<ConfiguredDevice>,

    /// The older `[scsi.N]` tables, until `legacy` turns them into devices.
    #[serde(default, rename = "scsi", skip_serializing)]
    pub legacy_scsi: Option<toml::Table>,
    /// The older `[vino]` table, until `legacy` turns it into a `camera` entry.
    #[serde(default, rename = "vino", skip_serializing)]
    pub legacy_vino: Option<VinoConfig>,
    /// The older `[audio]` table, until `legacy` turns it into an `audio` entry.
    #[serde(default, rename = "audio", skip_serializing)]
    pub legacy_audio: Option<AudioConfig>,
    /// `--scsiN` and `--cdromN`, until `legacy` merges them into the devices.
    #[serde(skip)]
    pub legacy_shorthands: Vec<ConfiguredDevice>,
    /// Which machine of this process the config built, set when it is built (0 before); never written back.
    #[serde(skip)]
    pub machine_id: u64,
    /// The older keys the config had and translated, which `old_keys_warning` names; never written back.
    #[serde(skip)]
    pub old_keys: Vec<&'static str>,
    /// The older per-channel serial keys, until `legacy` makes each an end of a `serial` device; never written back. A is
    /// `serial1` on the Octane and O2, `serial2` on the Indy and Indigo2.
    #[serde(default, skip_serializing)]
    pub serial_port_a: Option<u16>,
    #[serde(default, skip_serializing)]
    pub serial_port_b: Option<u16>,
    #[serde(default, skip_serializing)]
    pub serial_socket_a: Option<String>,
    #[serde(default, skip_serializing)]
    pub serial_socket_b: Option<String>,
    #[serde(default, skip_serializing)]
    pub serial_log_a: Option<String>,
    #[serde(default, skip_serializing)]
    pub serial_log_b: Option<String>,

    /// NFS share configuration. If present, the NAT's in-process NFS server
    /// (`src/net/nfsudp.rs`) exports `shared_dir` to the guest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub nfs: Option<NfsConfig>,

    /// Port forwarding rules (host port → guest port).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub port_forward: Vec<PortForwardConfig>,

    /// Built-in VNC server (`[vnc]` section).
    #[serde(default)]
    pub vnc: VncConfig,

    /// The NAT gateway's services (`[network]` section).
    #[serde(default)]
    pub network: NetworkSection,

    /// Defer SCSI status interrupts so wd33c93_loop exits before INT fires.
    /// Required for OpenBSD/NetBSD; disable if observing spurious SCSI timeouts.
    #[serde(default = "default_scsi_deferred_int")]
    pub scsi_deferred_int: bool,

    /// Machine platform profile (`[machine]` section).
    #[serde(default)]
    pub machine: MachineSection,

    /// Graphics options (`[graphics]` section).
    #[serde(default)]
    pub graphics: GraphicsSection,

    /// Misc debug/capture runtime tuning (`[debug]` section).
    #[serde(default)]
    pub debug: DebugConfig,

    /// jitv2 compile-pool tuning (`[jitv2]` section).
    #[serde(default)]
    pub jitv2: Jitv2Config,

    /// The O2 (`[o2]` section), used when `[machine] profile = "o2_ip32"`.
    #[serde(default, skip_serializing_if = "O2Section::is_default")]
    pub o2: O2Section,

    /// Deprecated `[impact]` section; see [`LegacyImpactSection`].
    #[serde(default, skip_serializing)]
    pub impact: Option<LegacyImpactSection>,

    /// The Octane (`[octane]` section), used when `[machine] profile = "octane_ip30"`.
    #[serde(default, skip_serializing_if = "OctaneSection::is_default")]
    pub octane: OctaneSection,
    /// The Origin 200 (`[origin200]` section), used when `[machine] profile = "origin200_ip29"`.
    #[serde(default, skip_serializing_if = "Ip27Section::is_default")]
    pub origin200: Ip27Section,
    /// The Origin 2000 deskside (`[origin2000]` section), used when `[machine] profile = "origin2000_ip27"`.
    #[serde(default, skip_serializing_if = "Ip27Section::is_default")]
    pub origin2000: Ip27Section,
    /// The Onyx2 deskside (`[onyx2]` section), used when `[machine] profile = "onyx2_ip27"`.
    #[serde(default, skip_serializing_if = "Ip27Section::is_default")]
    pub onyx2: Ip27Section,

    /// Serial console and flash storage for the Fuel.
    #[serde(default, skip_serializing_if = "FuelSection::is_default")]
    pub fuel: FuelSection,

    /// Processors, serial console and flash storage for the Tezro.
    #[serde(default, skip_serializing_if = "TezroSection::is_default")]
    pub tezro: TezroSection,

    /// C-bricks, serial console and flash storage for the Origin 3200
    /// (`[origin3200]`).
    #[serde(default, skip_serializing_if = "Ip35Section::is_default")]
    pub origin3200: Ip35Section,

    /// `[onyx3000]`: the keys of `[origin3200]`.
    #[serde(default, skip_serializing_if = "Ip35Section::is_default")]
    pub onyx3000: Ip35Section,

    /// Host performance tuning (`[perf]` section).
    #[serde(default)]
    pub perf: PerfConfig,

    /// CP0 Count/Compare clock tuning (`[clock]` section).
    #[serde(default)]
    pub clock: ClockConfig,

    /// Guest real-time clock offset from host time (`[rtc_offset]` section).
    #[serde(default, skip_serializing_if = "RtcOffset::is_zero")]
    pub rtc_offset: RtcOffset,

    /// The older `[ultra64]` section, read by `legacy`.
    #[serde(default)]
    pub ultra64: legacy::Ultra64Config,

    /// virtio-serial guest device (`[virtio_serial]`, `[[virtio_serial.port]]`).
    #[serde(default, skip_serializing_if = "VirtioSerialConfig::is_default")]
    pub virtio_serial: VirtioSerialConfig,

    /// virtio-9p shared directory (`[virtio_9p]`).
    #[serde(default, skip_serializing_if = "Virtio9pConfig::is_default")]
    pub virtio_9p: Virtio9pConfig,
}

fn default_scsi_deferred_int() -> bool { true }

/// The CI control socket when none is configured, for iris and iris-ci
/// alike: `iris.sock` in the host's temporary directory (`$TMPDIR`, or
/// `/tmp` when it is unset). On Windows, which takes a TCP address here,
/// a loopback port.
#[cfg(not(windows))]
pub fn default_ci_socket() -> String {
    ci_socket_in(&std::env::temp_dir())
}
#[cfg(windows)]
pub fn default_ci_socket() -> String { "127.0.0.1:19851".to_string() }

/// The default socket for the temporary directory `dir`.
#[cfg(not(windows))]
fn ci_socket_in(dir: &std::path::Path) -> String {
    // `ci_socket` is a String, so a TMPDIR that is not UTF-8 gives a path
    // with replacement characters; iris and iris-ci still agree on it.
    dir.join("iris.sock").to_string_lossy().into_owned()
}

/// What to add when a connect to `path` fails: when `path` is the default
/// Unix socket, that the default follows `TMPDIR`, so an iris started with
/// another `TMPDIR` listens somewhere else. Nothing for a TCP address (the
/// Windows default) or a path someone named.
pub fn default_ci_socket_hint(path: &str) -> Option<&'static str> {
    (path == default_ci_socket() && !ci_socket_is_tcp(path)).then_some(
        "that is the default socket, in $TMPDIR (else /tmp); iris must run with the same \
         TMPDIR, or give both the path (--ci-socket to iris, --socket or $IRIS_CI_SOCKET here)")
}

/// True when `ci_socket` is a TCP `host:port` address (Windows CI default).
pub fn ci_socket_is_tcp(path: &str) -> bool {
    let path = path.trim();
    if path.starts_with("tcp:") {
        return true;
    }
    // host:port heuristic (not a filesystem path)
    if path.contains(':') && !path.starts_with('\\') && !path.starts_with('/') {
        path.rsplit_once(':')
            .map(|(_, port)| port.parse::<u16>().is_ok())
            .unwrap_or(false)
    } else {
        false
    }
}

/// Normalize CI socket address to `host:port` for TCP clients.
pub fn ci_socket_tcp_addr(path: &str) -> String {
    let path = path.trim();
    if let Some(rest) = path.strip_prefix("tcp:") {
        rest.to_string()
    } else {
        path.to_string()
    }
}
fn default_scroll_pixels_per_line() -> f64 { 40.0 }
fn default_lock_aspect_ratio() -> bool { true }

/// `prom` when a config does not set it. A machine then uses `prom.bin` or its release
/// file name (`MachineProfile::release_prom_file`) if one is in the working directory,
/// else its built-in PROM.
pub const DEFAULT_PROM: &str = "prom.bin";
/// `nvram` when a config does not set it: the DS1386's file on the Indy, the
/// PROM's flash on the O2, the DS1685's RAM on the Octane.
pub const DEFAULT_NVRAM: &str = "nvram.bin";

fn default_prom() -> String {
    DEFAULT_PROM.to_string()
}

fn default_nvram() -> String {
    DEFAULT_NVRAM.to_string()
}

fn default_nveeprom() -> String {
    "nveeprom.bin".to_string()
}

/// The configuration schema this build reads, for the `schema` key.
///
/// Nothing writes the stamp yet, deliberately. A key an older build does not
/// know is a hard error under `deny_unknown_fields`, so `schema` has to be
/// accepted for a release before anything may write it; otherwise the stamp
/// meant to explain a newer file would itself be the thing that broke it.
/// Raise this when a change makes a file an older build cannot read, and only
/// then start writing it.
pub const SCHEMA: u32 = 1;

/// Maximum number of configurable banks, including Tezro and IP35 bricks.
pub const MAX_BANKS: usize = 8;

fn default_banks() -> [u32; MAX_BANKS] {
    banks_from4([128, 128, 0, 0])
}

/// Four bank sizes as a full `banks` array.
pub fn banks_from4(four: [u32; 4]) -> [u32; MAX_BANKS] {
    let mut banks = [0u32; MAX_BANKS];
    banks[..4].copy_from_slice(&four);
    banks
}

/// `banks` as TOML: any length from 1 to [`MAX_BANKS`] is read and padded
/// with zeros; it is written with at least four entries and no trailing
/// zeros beyond them, so a four-bank machine's config looks as it always has.
mod banks_serde {
    use super::MAX_BANKS;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(banks: &[u32; MAX_BANKS], ser: S) -> Result<S::Ok, S::Error> {
        let n = banks.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1).max(4);
        banks[..n].serialize(ser)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(de: D) -> Result<[u32; MAX_BANKS], D::Error> {
        let list = Vec::<u32>::deserialize(de)?;
        if list.is_empty() || list.len() > MAX_BANKS {
            return Err(serde::de::Error::custom(format!(
                "banks: {} entries; give 1 to {MAX_BANKS} bank sizes in MB", list.len()
            )));
        }
        let mut banks = [0u32; MAX_BANKS];
        banks[..list.len()].copy_from_slice(&list);
        Ok(banks)
    }
}

fn default_scale() -> u32 { 1 }

/// The disks of a config that names none: `scsi1.raw` and `cdrom4.iso`.
fn default_disks() -> Vec<ConfiguredDevice> {
    let disk = ScsiDeviceConfig { path: "scsi1.raw".to_string(), ..Default::default() };
    let cd = ScsiDeviceConfig { path: "cdrom4.iso".to_string(), cdrom: true, kind_field: ScsiKind::Cdrom, ..Default::default() };
    [("scsi0/t1", disk), ("scsi0/t4", cd)].map(|(at, d)| ConfiguredDevice { default: true, ..ConfiguredDevice::new(at, DeviceModel::Scsi(d)) }).into()
}

/// Refuse a configuration stamped by a newer build, naming what to do, rather
/// than letting it fail on whatever key that build added.
fn check_schema(table: &toml::Table) -> Result<(), String> {
    let Some(stamp) = table.get("schema") else { return Ok(()) };
    match stamp.as_integer() {
        Some(found) if (0..=i64::from(SCHEMA)).contains(&found) => Ok(()),
        Some(found) => Err(format!(
            "schema = {found}: this machine was written by a newer IRIS, which reads up to schema {SCHEMA}. Update IRIS to open it."
        )),
        None => Err(format!("schema = {stamp} is not a version number")),
    }
}

impl Default for MachineConfig {
    fn default() -> Self {
        Self {
            schema: None,
            prom: default_prom(),
            nvram: default_nvram(),
            nveeprom: default_nveeprom(),
            banks: default_banks(),
            banks_set: false,
            jitv2_threads_set: false,
            jitv2_threads_reason: String::new(),
            devices: default_disks(),
            legacy_scsi: None,
            legacy_vino: None,
            legacy_audio: None,
            legacy_shorthands: Vec::new(),
            machine_id: 0,
            old_keys: Vec::new(),
            serial_port_a: None,
            serial_port_b: None,
            serial_socket_a: None,
            serial_socket_b: None,
            serial_log_a: None,
            serial_log_b: None,
            scale: default_scale(),
            nfs: None,
            port_forward: vec![],
            headless: false,
            no_audio: false,
            gdb_port: None,
            monitor_port: None,
            keyboard: KeyboardLayout::default(),
            load_elf: None,
            perfetto: None,
            perfetto_cats: None,
            perfetto_clock: None,
            test_device: false,
            test_device_dump: None,
            test_device_run_config: None,
            cheritest_dump_hook: false,
            nat_subnet: None,
            ci: false,
            ci_socket: default_ci_socket(),
            ci_display: false,
            serial_log: None,
            serial_log_overwrite: false,
            serial_log_timestamps: Default::default(),
            vnc: VncConfig::default(),
            network: NetworkSection::default(),
            mouse_scroll_pixels_per_line: default_scroll_pixels_per_line(),
            lock_aspect_ratio: default_lock_aspect_ratio(),
            renderer: UiRenderer::default(),
            vsync: false,
            scsi_deferred_int: default_scsi_deferred_int(),
            machine: MachineSection::default(),
            graphics: GraphicsSection::default(),
            debug: DebugConfig::default(),
            jitv2: Jitv2Config::default(),
            o2: O2Section::default(),
            impact: None,
            octane: OctaneSection::default(),
            origin200: Ip27Section::default(),
            origin2000: Ip27Section::default(),
            onyx2: Ip27Section::default(),
            fuel: FuelSection::default(),
            tezro: TezroSection::default(),
            origin3200: Ip35Section::default(),
            onyx3000: Ip35Section::default(),
            perf: PerfConfig::default(),
            clock: ClockConfig::default(),
            rtc_offset: RtcOffset::default(),
            ultra64: Default::default(),
            virtio_serial: VirtioSerialConfig::default(),
            virtio_9p: Virtio9pConfig::default(),
        }
    }
}


fn is_default_keyboard(k: &KeyboardLayout) -> bool { *k == KeyboardLayout::default() }

impl MachineConfig {
    /// The TCP port of the serial console on 127.0.0.1, for a front end to connect to.
    pub fn console_port(&self) -> Option<u16> {
        crate::dev::serial_dev::console_port(self)
    }

    /// Parse a config file's text as [`try_load`](Self::try_load) does, for
    /// front ends that read the file themselves: remembers whether it set
    /// `banks` and `[jitv2] threads`, folds in older spellings and settles
    /// an unset thread count.
    pub fn from_toml_str(text: &str) -> Result<Self, toml::de::Error> {
        let mut cfg = Self::parse_toml(text)?;
        legacy::fold_all(&mut cfg, legacy::When::Chosen).map_err(<toml::de::Error as serde::de::Error>::custom)?;
        Ok(cfg)
    }

    /// Parse a config file's text, remembering whether it listed `banks`, and
    /// folding in the spellings older versions wrote.
    fn parse_toml(text: &str) -> Result<Self, toml::de::Error> {
        // Before any key: a file a newer build wrote should say so, not fail
        // on the first field this one never had. A text that is not even TOML
        // falls through to the parse below, which reports it as it always did.
        if let Ok(table) = toml::from_str::<toml::Table>(text) {
            check_schema(&table).map_err(<toml::de::Error as serde::de::Error>::custom)?;
        }
        let mut cfg = toml::from_str::<Self>(text).map_err(|e| legacy::name_replacement(e, text))?;
        let table = toml::from_str::<toml::Table>(text)?;
        cfg.banks_set = table.contains_key("banks");
        cfg.jitv2_threads_set = table.get("jitv2").and_then(|j| j.get("threads")).is_some();
        legacy::fold_all(&mut cfg, legacy::When::Load).map_err(<toml::de::Error as serde::de::Error>::custom)?;
        // A written `devices = []` is a machine with no disks.
        let none = matches!(table.get("devices"), Some(toml::Value::Array(a)) if a.is_empty());
        if !table.contains_key("scsi") && !none && cfg.devices.is_empty() {
            cfg.devices.splice(0..0, default_disks());
        }
        cfg.fold_machine_keys().map_err(<toml::de::Error as serde::de::Error>::custom)?;
        cfg.settle_jitv2_threads();
        Ok(cfg)
    }

    /// Move the `[machine]` keys a machine has beyond the shared ones into its own section, where
    /// the code reads them. A key the profile does not have is refused; one also set in the
    /// machine's older section wins over it.
    pub fn fold_machine_keys(&mut self) -> Result<(), String> {
        use MachineProfile as P;
        let p = self.machine.profile;
        let not_here = |key: &str| format!("machine.{key} is not a key of machine.profile {}", p.name());
        if let Some(nodes) = self.machine.nodes.take() {
            match p {
                P::Origin3200Ip35 => self.origin3200.c_bricks = Some(nodes),
                P::Onyx3000Ip35 => self.onyx3000.c_bricks = Some(nodes),
                P::Origin2000Ip27 => self.origin2000.nodes = nodes,
                P::Onyx2Ip27 => self.onyx2.nodes = nodes,
                _ if nodes == 1 => {}
                _ => return Err(format!("machine.nodes {nodes}: machine.profile {} has one node board", p.name())),
            }
        }
        if let Some(flash) = self.machine.flash.take() {
            let slot = match p {
                P::OctaneIp30 => &mut self.octane.flash,
                P::Origin200Ip29 => &mut self.origin200.flash,
                P::Origin2000Ip27 => &mut self.origin2000.flash,
                P::Onyx2Ip27 => &mut self.onyx2.flash,
                P::FuelIp34 => &mut self.fuel.flash,
                P::TezroIp53 => &mut self.tezro.flash,
                P::Origin3200Ip35 => &mut self.origin3200.flash,
                P::Onyx3000Ip35 => &mut self.onyx3000.flash,
                _ => return Err(not_here("flash")),
            };
            *slot = Some(flash);
        }
        if let Some(port) = self.machine.l1_port.take() {
            let slot = match p {
                P::FuelIp34 => &mut self.fuel.l1_port,
                P::TezroIp53 => &mut self.tezro.l1_port,
                P::Origin3200Ip35 => &mut self.origin3200.l1_port,
                P::Onyx3000Ip35 => &mut self.onyx3000.l1_port,
                _ => return Err(not_here("l1_port")),
            };
            *slot = Some(port);
        }
        if let Some(log) = self.machine.l1_log.take() {
            let slot = match p {
                P::FuelIp34 => &mut self.fuel.l1_log,
                P::TezroIp53 => &mut self.tezro.l1_log,
                P::Origin3200Ip35 => &mut self.origin3200.l1_log,
                P::Onyx3000Ip35 => &mut self.onyx3000.l1_log,
                _ => return Err(not_here("l1_log")),
            };
            *slot = Some(log);
        }
        if let Some(revision) = self.machine.l1_revision.take() {
            let slot = match p {
                P::FuelIp34 => &mut self.fuel.l1_revision,
                P::Origin3200Ip35 => &mut self.origin3200.l1_revision,
                P::Onyx3000Ip35 => &mut self.onyx3000.l1_revision,
                _ => return Err(not_here("l1_revision")),
            };
            *slot = Some(revision);
        }
        if let Some(serial) = self.machine.brick_serial.take() {
            let slot = match p {
                P::FuelIp34 => &mut self.fuel.brick_serial,
                P::Origin3200Ip35 => &mut self.origin3200.brick_serial,
                P::Onyx3000Ip35 => &mut self.onyx3000.brick_serial,
                _ => return Err(not_here("brick_serial")),
            };
            *slot = Some(serial);
        }
        let fuel = p == P::FuelIp34;
        if let Some(on) = self.machine.ps2_input.take() {
            if !fuel { return Err(not_here("ps2_input")); }
            self.fuel.ps2_input = on;
        }
        if let Some(on) = self.machine.usb_input.take() {
            if !fuel { return Err(not_here("usb_input")); }
            self.fuel.usb_input = on;
        }
        if let Some(store) = self.machine.controller_store.take() {
            let slot = match p {
                P::Origin200Ip29 => &mut self.origin200.controller_store,
                P::Origin2000Ip27 => &mut self.origin2000.controller_store,
                P::Onyx2Ip27 => &mut self.onyx2.controller_store,
                _ => return Err(not_here("controller_store")),
            };
            *slot = Some(store);
        }
        if let Some(image) = self.machine.io_prom.take() {
            let slot = match p {
                P::Origin200Ip29 => &mut self.origin200.io_prom,
                P::Origin2000Ip27 => &mut self.origin2000.io_prom,
                P::Onyx2Ip27 => &mut self.onyx2.io_prom,
                _ => return Err(not_here("io_prom")),
            };
            *slot = Some(image);
        }
        let o2 = p == P::O2Ip32;
        if let Some(mouse) = self.machine.mouse.take() {
            if !o2 { return Err(not_here("mouse")); }
            self.o2.mouse = mouse;
        }
        if let Some(on) = self.machine.arcs_fpu.take() {
            if !o2 { return Err(not_here("arcs_fpu")); }
            self.o2.arcs_fpu = on;
        }
        Ok(())
    }

    /// The config as a file spells it: what the profile's own section holds, as `[machine]` keys,
    /// and that section left out. The inverse of [`Self::fold_machine_keys`]; serialize the result.
    pub fn for_writing(&self) -> Self {
        use MachineProfile as P;
        let mut out = self.clone();
        let m = &mut out.machine;
        match self.machine.profile {
            P::O2Ip32 => {
                let o2 = std::mem::take(&mut out.o2);
                m.mouse = (!o2.mouse).then_some(false);
                m.arcs_fpu = o2.arcs_fpu.then_some(true);
            }
            P::OctaneIp30 => m.flash = std::mem::take(&mut out.octane).flash,
            P::Origin200Ip29 | P::Origin2000Ip27 | P::Onyx2Ip27 => {
                let section = std::mem::take(match self.machine.profile {
                    P::Origin200Ip29 => &mut out.origin200,
                    P::Origin2000Ip27 => &mut out.origin2000,
                    _ => &mut out.onyx2,
                });
                m.nodes = (section.nodes != default_ip27_nodes()).then_some(section.nodes);
                m.flash = section.flash;
                m.controller_store = section.controller_store;
                m.io_prom = section.io_prom;
            }
            P::FuelIp34 => {
                let fuel = std::mem::take(&mut out.fuel);
                m.flash = fuel.flash;
                m.l1_port = fuel.l1_port;
                m.l1_log = fuel.l1_log;
                m.ps2_input = (!fuel.ps2_input).then_some(false);
                m.usb_input = fuel.usb_input.then_some(true);
                m.l1_revision = fuel.l1_revision;
                m.brick_serial = fuel.brick_serial;
            }
            P::TezroIp53 => {
                let tezro = std::mem::take(&mut out.tezro);
                m.flash = tezro.flash;
                m.l1_port = tezro.l1_port;
                m.l1_log = tezro.l1_log;
            }
            P::Origin3200Ip35 | P::Onyx3000Ip35 => {
                let section = std::mem::take(if self.machine.profile == P::Onyx3000Ip35 { &mut out.onyx3000 } else { &mut out.origin3200 });
                m.nodes = section.c_bricks;
                m.flash = section.flash;
                m.l1_port = section.l1_port;
                m.l1_log = section.l1_log;
                m.l1_revision = section.l1_revision;
                m.brick_serial = section.brick_serial;
            }
            _ => {}
        }
        out
    }

    /// Give an unset `[jitv2] threads` a size that fits both the guest and
    /// the host, and record why (for `j2 threads`). Each CPU asks for its
    /// own pages, so the pool wants one worker per guest CPU, or the cap on a
    /// host with cores to spare; the host's usable CPUs cap that, one held
    /// back for the device threads; see
    /// [`auto_jitv2_threads`].
    pub fn settle_jitv2_threads(&mut self) {
        let (threads, reason) = self.jitv2_pool_size();
        self.jitv2.threads = threads;
        self.jitv2_threads_reason = reason;
    }

    /// The compile-pool size this configuration asks for, and why. An
    /// explicit `[jitv2] threads` (or `--jitv2-threads`) wins; otherwise
    /// the size follows the guest's CPU count and the host's usable CPUs
    /// (see [`auto_jitv2_threads`]).
    ///
    /// The machine builders ask here rather than reading
    /// [`Self::jitv2`]'s `threads` field, so a configuration built in code
    /// (never parsed, never settled) still gets the auto size.
    pub fn jitv2_pool_size(&self) -> (usize, String) {
        if self.jitv2_threads_set {
            // Not clamped here: an explicit 0 has to reach `validate`,
            // which rejects it. The pool itself clamps to at least one
            // worker (see `CompileQueue::set_thread_count`).
            let threads = self.jitv2.threads;
            return (threads, format!("set explicitly ({threads} worker(s))"));
        }
        auto_jitv2_threads(self.total_cpus(), host_parallelism())
    }

    /// The C-bricks of an Origin 3200 or an Onyx 3000: `c_bricks` of its
    /// section. Unset, one, except an Onyx 3000 with a V12: two, the V-brick
    /// on the second.
    pub fn c_bricks(&self) -> usize {
        let vbrick = self.machine.profile == MachineProfile::Onyx3000Ip35 && self.graphics_board().is_some_and(GraphicsBoard::is_vpro);
        self.ip35_section().c_bricks.map_or(if vbrick { 2 } else { 1 }, usize::from)
    }

    /// The node boards the machine has: the C-bricks of an Origin 3200 or an
    /// Onyx 3000, the nodes of an Origin 2000 or Onyx2, one elsewhere.
    pub fn node_boards(&self) -> usize {
        match self.machine.profile {
            MachineProfile::Origin3200Ip35 | MachineProfile::Onyx3000Ip35 => self.c_bricks(),
            MachineProfile::Origin2000Ip27 | MachineProfile::Onyx2Ip27 => self.ip27_section().map_or(1, |s| usize::from(s.nodes)),
            _ => 1,
        }
    }

    /// Fit `n` node boards, on a machine whose number of them can be chosen
    /// ([`MachineProfile::node_boards_vary`]); nothing elsewhere.
    pub fn set_node_boards(&mut self, n: u8) {
        match self.machine.profile {
            MachineProfile::Origin3200Ip35 => self.origin3200.c_bricks = Some(n),
            MachineProfile::Onyx3000Ip35 => self.onyx3000.c_bricks = Some(n),
            MachineProfile::Origin2000Ip27 => self.origin2000.nodes = n,
            MachineProfile::Onyx2Ip27 => self.onyx2.nodes = n,
            _ => {}
        }
    }

    /// The processors the machine runs: `[machine] cpus` on each node board.
    pub fn total_cpus(&self) -> usize {
        self.node_boards() * usize::from(self.machine.cpus())
    }

    /// Load from `iris.toml` if it exists, otherwise return defaults.
    ///
    /// A *missing* file is fine (defaults are used). A file that exists but
    /// fails to parse is **fatal**: previously we silently fell back to
    /// defaults, which hid config mistakes — e.g. a Windows pcap interface
    /// with unescaped backslashes would discard the entire config, so the
    /// emulator would quietly auto-pick a different interface and run with NAT
    /// instead of the settings the user wrote.
    pub fn load_toml(path: &str) -> Self {
        Self::try_load(path).unwrap_or_else(|e| {
            eprintln!("Configuration error: {e}");
            std::process::exit(1);
        })
    }

    /// [`MachineConfig::load_toml`] returning the parse error instead of
    /// exiting. A file that is not there is the defaults; a caller that was
    /// given the path on the command line checks that it exists first, as
    /// `load_config` does.
    pub fn try_load(path: &str) -> Result<Self, String> {
        let Ok(text) = std::fs::read_to_string(path) else {
            return Ok(Self::default());
        };
        match Self::parse_toml(&text) {
            Ok(cfg) => Ok(cfg),
            Err(e) => {
                let mut msg = format!("failed to parse {path}:\n{e}");
                // Common footgun: backslashes in a double-quoted string (Windows
                // pcap device names look like \Device\NPF_{GUID}).
                if text.contains("\\Device\\NPF") || e.to_string().contains("escape") {
                    msg.push_str(
                        "\n\nhint: backslashes are escape characters inside a \"double-quoted\" TOML string.\n\
                         For a Windows pcap interface, either use the numeric index from\n\
                         `iris --list-net-interfaces` (e.g. backend = \"pcap:1\") or a TOML\n\
                         'single-quoted' literal string:\n\
                         \n    backend = 'pcap:\\Device\\NPF_{...}'\n"
                    );
                }
                Err(msg)
            }
        }
    }

    /// Read the keys an older iris wrote, saying so (see `legacy`).
    pub fn fold_deprecated(&mut self) -> Result<(), String> {
        legacy::fold_all(self, legacy::When::Load)?;
        legacy::fold_all(self, legacy::When::Chosen)
    }

    /// The O2's memory as the kit in each DIMM pair from pair A: `banks` with
    /// the trailing zeros dropped.
    pub fn o2_kits(&self) -> Vec<u32> {
        let n = self.banks.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);
        self.banks[..n].to_vec()
    }

    /// The Tezro's memory: `banks` from locational bank 0, or the board's
    /// 4 GiB default when `banks` was never set (the generic default names a
    /// bank size no Tezro takes, so a `banks` equal to it is a mistake to
    /// report, not a request for the default).
    pub fn tezro_memory(&self) -> Result<Vec<u32>, String> {
        if !self.banks_set && self.banks == default_banks() {
            return Ok(crate::ip53_machine::DEFAULT_BANKS_MIB.to_vec());
        }
        let n = self.banks.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);
        if let Some(gap) = self.banks[..n].iter().position(|&b| b == 0) {
            return Err(format!("banks: bank {gap} is empty but a later bank is populated; fill the banks from 0"));
        }
        crate::ip53_machine::check_banks(&self.banks[..n]).map_err(|e| format!("banks: {e}"))?;
        Ok(self.banks[..n].to_vec())
    }

    /// The section that configures an IP35 brick machine: `[origin3200]` or `[onyx3000]`.
    pub fn ip35_section(&self) -> &Ip35Section {
        if self.machine.profile == MachineProfile::Onyx3000Ip35 { &self.onyx3000 } else { &self.origin3200 }
    }

    /// The memory of each C-brick of an Origin 3200 in MiB: `banks` from
    /// locational bank 0, or the C-brick's 512 MiB default (two 256 MiB banks)
    /// when `banks` was never set.
    pub fn ip35_banks(&self) -> Result<Vec<u32>, String> {
        if !self.banks_set && self.banks == default_banks() {
            return Ok(vec![256, 256]);
        }
        let n = self.banks.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);
        let banks = &self.banks[..n];
        if let Some(gap) = banks.iter().position(|&b| b == 0) {
            return Err(format!("banks: bank {gap} is empty but a later bank is populated; fill the banks from 0"));
        }
        let sizes = MachineProfile::Origin3200Ip35.bank_sizes();
        if let Some((bank, size)) = banks.iter().enumerate().find(|(_, size)| !sizes.contains(size)) {
            return Err(format!("banks: bank {bank} is {size} MB; a C-brick takes 256 or 512 MB banks"));
        }
        crate::dev::bedrock::check_banks(banks).map_err(|e| format!("banks: {e}"))?;
        Ok(banks.to_vec())
    }

    /// The machine's board: the config's own entry, else the graphics slot's default, none if the config says `none`.
    /// Reads the entries without placing them, so a front end may ask every frame.
    pub fn graphics_entry(&self) -> Option<BoardConfig> {
        let mut main = self.devices.iter().filter(|d| (matches!(d.device, DeviceModel::Board(_)) || d.names_graphics(self.machine.profile)) && !Self::is_head(d)).map(|d| &d.device);
        match main.clone().find(|d| matches!(d, DeviceModel::Board(_))).or(main.next()) {
            Some(DeviceModel::Board(b)) => Some(b.clone()),
            Some(_) => None,
            None => self.machine.profile.default_board().map(BoardConfig::new),
        }
    }

    /// `[graphics] threads` for this machine's board: the O2's engine draws
    /// on 3 in all unless told otherwise, VPro on 2 workers.
    pub fn graphics_threads(&self) -> usize {
        self.graphics.threads(if self.machine.profile == MachineProfile::O2Ip32 { O2_GRAPHICS_THREADS } else { VPRO_GRAPHICS_THREADS })
    }

    pub fn graphics_board(&self) -> Option<GraphicsBoard> {
        self.graphics_entry().map(|b| b.model)
    }

    /// Whether a new NVRAM for this machine starts with the PROM's console on
    /// the graphics board: an Onyx2 or Onyx 3000 with a board, a keyboard
    /// to work it with, and a window to show it in. Their PROMs would start a new store on the serial
    /// port (`Timekeeper::restart_on_console`); the Fuel's and the Tezro's
    /// choose the graphics console themselves when they find a keyboard.
    pub fn new_nvram_on_graphics_console(&self) -> bool {
        matches!(self.machine.profile, MachineProfile::Onyx2Ip27 | MachineProfile::Onyx3000Ip35)
            && !self.headless
            && (!self.ci || self.ci_display)
            && self.graphics_board().is_some()
            && crate::topology::DevicePlacement::lenient(self, &self.devices).keyboard().is_some()
    }

    pub fn host_display_size(&self) -> (u32, u32) {
        let main = self.devices.iter().find(|d| d.names_graphics(self.machine.profile));
        main.and_then(|d| match &d.device {
            DeviceModel::Board(b) => b.resolution.visible_size(),
            _ => None,
        }).unwrap_or((1280, 1024))
    }

    /// Make `board` (none: no board) the machine's graphics board.
    pub fn set_graphics(&mut self, board: Option<BoardConfig>) {
        self.devices.retain(|d| !d.names_graphics(self.machine.profile));
        self.devices.push(match board {
            Some(b) => ConfiguredDevice { at: None, ..ConfiguredDevice::new("", DeviceModel::Board(b)) },
            None => ConfiguredDevice::new("graphics", DeviceModel::Empty),
        });
    }

    /// Whether the machine has a second graphics head: a second Newport or a board beside the machine's own.
    pub fn has_second_head(&self) -> bool {
        let boards = || self.devices.iter().filter(|d| matches!(d.device, DeviceModel::Board(_)) && !Self::is_head(d));
        self.dual_head() || boards().any(|d| !d.names_graphics(self.machine.profile)) || boards().count() > 1
    }

    fn is_head(d: &ConfiguredDevice) -> bool {
        matches!(d.device, DeviceModel::Board(_)) && d.at.as_deref().is_some_and(|at| at.starts_with("gio"))
    }

    pub fn dual_head(&self) -> bool {
        self.devices.iter().any(Self::is_head)
    }

    pub fn set_dual_head(&mut self, on: bool) {
        if !on {
            self.devices.retain(|d| !Self::is_head(d));
        } else if !self.dual_head() {
            self.devices.push(ConfiguredDevice::new("gio0", DeviceModel::Board(BoardConfig::default())));
        }
    }

    /// Whether `raster = "auto"` means the GPU for this machine, where the
    /// front end can show a GPU raster's frames: every board in it that has
    /// a GPU raster is an IMPACT or a VPro. Newport stays on the CPU, which
    /// is as fast for its 2D work.
    pub fn auto_raster_prefers_gpu(&self) -> bool {
        let boards = self.gpu_raster_boards();
        self.graphics.raster == RasterUnit::Auto && !boards.is_empty() && boards.iter().all(|b| b.is_impact() || b.is_vpro())
    }

    /// The configured boards whose raster can run on the GPU (Newport,
    /// IMPACT, VPro): the machine's board and every other board entry.
    pub fn gpu_raster_boards(&self) -> Vec<GraphicsBoard> {
        let mut boards: Vec<GraphicsBoard> = Vec::new();
        let configured = self.graphics_board().into_iter().chain(self.devices.iter().filter_map(|d| match &d.device {
            DeviceModel::Board(b) => Some(b.model),
            _ => None,
        }));
        for board in configured.filter(|b| *b == GraphicsBoard::Newport || b.is_impact() || b.is_vpro()) {
            if !boards.contains(&board) {
                boards.push(board);
            }
        }
        boards
    }

    /// The GPU raster contract every board with one shares
    /// (`clanker/plans/gpu-hardening.md`, phase 1), checked on its own so
    /// that checked machine construction enforces it even without full
    /// config validation: the backend gate (`crate::wgpu::gate`), and no
    /// per-frame readback unless `gpu_present = "readback"` asks for it.
    pub(crate) fn validate_gpu_raster_gate(&self) -> Result<(), String> {
        let boards = self.gpu_raster_boards();
        // With `auto` it says how the frames are shown where the front end
        // takes the GPU, and is unused where it does not.
        if self.graphics.gpu_present.is_some()
            && (boards.is_empty() || self.graphics.raster == RasterUnit::Cpu)
        {
            return Err(
                "graphics.gpu_present applies only to a Newport, IMPACT or VPro board \
                 with graphics.raster = \"wgpu\" or \"auto\""
                    .into(),
            );
        }
        if self.graphics.raster != RasterUnit::Wgpu || boards.is_empty() {
            return Ok(());
        }
        if !cfg!(feature = "wgpu") {
            return Err("graphics.raster = \"wgpu\" needs a build with the wgpu feature".into());
        }
        #[cfg(feature = "wgpu")]
        for board in &boards {
            crate::wgpu::gate::check_backend_name(Self::raster_board(*board), &self.graphics.gpu_backend)?;
        }
        let visible_window = !self.headless && (!self.ci || self.ci_display);
        if visible_window
            && self.graphics.wgpu_present() == WgpuPresent::Direct
            && self.renderer != UiRenderer::Wgpu
        {
            let names: Vec<&str> = boards.iter().map(|b| Self::raster_board_name(*b)).collect();
            return Err(format!(
                "{} direct wgpu raster requires renderer = \"wgpu\"; select \
                 graphics.gpu_present = \"readback\" explicitly to read every frame back \
                 for the GL/CPU compositor",
                names.join(" and ")
            ));
        }
        Ok(())
    }

    fn raster_board_name(board: GraphicsBoard) -> &'static str {
        if board == GraphicsBoard::Newport { "Newport" } else if board.is_impact() { "IMPACT" } else { "VPro" }
    }

    #[cfg(feature = "wgpu")]
    fn raster_board(board: GraphicsBoard) -> crate::wgpu::gate::RasterBoard {
        use crate::wgpu::gate::RasterBoard;
        if board == GraphicsBoard::Newport { RasterBoard::Newport } else if board.is_impact() { RasterBoard::Impact } else { RasterBoard::Vpro }
    }

    /// The processor `[machine] cpu` names, resolved against the final
    /// machine profile. The bare-metal test rig (iris-bench) measures every
    /// part on one machine, so with the test device on any part will do.
    pub fn cpu_part(&self) -> Result<&'static Part, String> {
        let named = self.machine.cpu.as_deref();
        match self.machine.profile.part(named) {
            Err(_) if self.test_device || self.has_device("test_device") => named.and_then(|n| parts::find(parts::ALL, n))
                .ok_or_else(|| format!("unknown cpu {:?}", named.unwrap_or_default())),
            part => part,
        }
    }

    /// `cpu_part`, or the machine's default where the config names a part it
    /// does not take, for front-ends that show a config `validate` will refuse.
    pub fn cpu(&self) -> &'static Part {
        self.cpu_part().unwrap_or(self.machine.profile.cpus()[0])
    }

    /// The Config.EC field `[machine] clock_multiplier` sets, or `None` to leave the part's (EC 0, divide by 2).
    pub fn clock_ec(&self) -> Result<Option<u32>, String> {
        let Some(m) = self.machine.clock_multiplier else { return Ok(None) };
        let (ratios, names): (&[u8], &str) = match self.cpu().family {
            parts::Family::R4400 => (&[2, 3, 4, 6, 8], "2, 3, 4, 6 or 8"),
            parts::Family::R5000 => (&[2, 3, 4, 5, 6, 7, 8], "2 to 8"),
            _ => return Err(format!("[machine] clock_multiplier: the {} takes its clock divisor from the board", self.cpu().label())),
        };
        match ratios.iter().position(|r| *r == m) {
            Some(ec) => Ok(Some(ec as u32)),
            None => Err(format!("[machine] clock_multiplier = {m}: the {} runs at {names} times its system clock", self.cpu().label())),
        }
    }

    /// The PRId the guest reads: `[machine] prid`, else the part's.
    pub fn prid(&self) -> u32 {
        self.machine.prid.unwrap_or_else(|| self.cpu().prid())
    }

    pub fn set_cpu(&mut self, part: &Part) {
        self.machine.cpu = Some(part.name());
    }

    /// The table an IP27 product reads, named for it; `None` for the other
    /// machines.
    pub fn ip27_section(&self) -> Option<&Ip27Section> {
        match self.machine.profile {
            MachineProfile::Origin200Ip29 => Some(&self.origin200),
            MachineProfile::Origin2000Ip27 => Some(&self.origin2000),
            MachineProfile::Onyx2Ip27 => Some(&self.onyx2),
            _ => None,
        }
    }

    /// Refuse an IP27 table that is not the profile's own, and `nodes` outside what the product
    /// takes: one for the Origin 200, one or two for the desksides.
    fn validate_ip27_sections(&self) -> Result<(), String> {
        let profile = self.machine.profile;
        for (name, section) in [("origin200", &self.origin200), ("origin2000", &self.origin2000), ("onyx2", &self.onyx2)] {
            if section.is_default() || profile.table_name() == Some(name) {
                continue;
            }
            return Err(match profile.table_name().filter(|_| profile.is_ip27()) {
                Some(own) => format!("[{name}] does not apply to machine.profile {}, which reads [{own}]: rename the table", profile.name()),
                None => format!("[{name}] is set but machine.profile is {}", profile.name()),
            });
        }
        if profile == MachineProfile::Origin200Ip29 && self.origin200.nodes != default_ip27_nodes() {
            return Err("machine.nodes: an Origin 200 has one node board".into());
        }
        if let (Some(table), Some(section)) = (profile.table_name(), self.ip27_section()) {
            if matches!(profile, MachineProfile::Origin2000Ip27 | MachineProfile::Onyx2Ip27) && !(1..=2).contains(&section.nodes) {
                return Err(format!("machine.nodes {} is invalid (valid: 1, 2)", section.nodes));
            }
        }
        if profile == MachineProfile::Origin200Ip29 && self.origin200.io_prom.is_some() {
            return Err("machine.io_prom: an Origin 200 has no BaseIO card".into());
        }
        Ok(())
    }

    /// The SCSI devices this machine has a slot for, as (`scsi_slot(controller, id)`, index into `devices`); the first at a slot wins.
    pub fn disks(&self) -> Vec<(u8, usize)> {
        let placement = DevicePlacement::lenient(self, &self.devices);
        let mut out: Vec<(u8, usize)> = Vec::new();
        for (i, d) in self.devices.iter().enumerate() {
            let slot = placement.at(i).and_then(|at| scsi_target(&placement.slots, at)).map(|(c, id)| scsi_slot(c, id));
            if let Some(slot) = slot.filter(|s| d.device.scsi().is_some() && !out.iter().any(|o| o.0 == *s)) {
                out.push((slot, i));
            }
        }
        out.sort_unstable();
        out
    }

    /// The disks on Fibre Channel loops: each one's loop ID and its entry in `devices`.
    pub fn loop_disks(&self) -> Vec<(u8, usize)> {
        DevicePlacement::lenient(self, &self.devices).loop_disks(None)
    }

    /// Every NVMe card's options.
    pub fn nvmes(&self) -> impl Iterator<Item = &NvmeConfig> {
        self.devices.iter().filter_map(|d| match &d.device {
            DeviceModel::Nvme(n) => Some(n),
            _ => None,
        })
    }

    pub fn disk(&self, slot: u8) -> Option<&ScsiDeviceConfig> {
        let i = self.disks().into_iter().find(|d| d.0 == slot)?.1;
        self.devices[i].device.scsi()
    }

    pub fn disk_mut(&mut self, slot: u8) -> Option<&mut ScsiDeviceConfig> {
        let i = self.disks().into_iter().find(|d| d.0 == slot)?.1;
        self.devices[i].device.scsi_mut()
    }

    /// Whether a device of type `ty` is configured.
    pub fn has_device(&self, ty: &str) -> bool {
        self.devices.iter().any(|d| d.device.spec().name == ty)
    }

    /// Add an unplaced device of type `ty` with default options, or remove
    /// every one.
    pub fn set_device(&mut self, ty: &str, on: bool) {
        self.devices.retain(|d| d.device.spec().name != ty);
        if on {
            let table = toml::Table::from_iter([("type".to_string(), ty.into())]);
            self.devices.push(ConfiguredDevice::from_table(table).expect("a device type with no required options"));
        }
    }

    /// Put `dev` at `slot`, replacing what is there.
    pub fn set_disk(&mut self, slot: u8, dev: ScsiDeviceConfig) {
        self.remove_disk(slot);
        self.devices.push(ConfiguredDevice::new(&format!("scsi{}/t{}", slot / 16, slot % 16), DeviceModel::Scsi(dev)));
    }

    pub fn remove_disk(&mut self, slot: u8) {
        if let Some((_, i)) = self.disks().into_iter().find(|d| d.0 == slot) {
            self.devices.remove(i);
        }
    }

    /// Settle where each device goes once the command line has picked the machine; `--scsiN` and `--cdromN` images replace
    /// what is at their slot.
    pub fn resolve_slots(&mut self) -> Result<(), String> {
        self.fold_cards()?;
        legacy::merge_shorthands(self);
        DevicePlacement::new(self).map(drop).map_err(|e| match self.graphics_board() {
            Some(GraphicsBoard::V12) if self.machine.profile == MachineProfile::Onyx3000Ip35 && e.contains("no free slot for a graphics board") => {
                format!("{e}: a V12 goes in a V-brick on a C-brick of its own, so the Onyx 3000 needs machine.nodes = 2")
            }
            _ => e,
        })
    }

    /// Turn the older card flags (`[ultra64]`, `test_device`, `[virtio_*]`) into `[[devices]]`
    /// entries. A front end that reads a file itself calls this, so it sees what a run builds; a second fold adds nothing.
    pub fn fold_cards(&mut self) -> Result<(), String> {
        legacy::fold_all(self, legacy::When::Placed)
    }

    /// The config with every slot settled, as the command line settles it: what a front end
    /// that never ran `load_config` builds from.
    pub fn resolved(mut self) -> Result<MachineConfig, String> {
        self.resolve_slots()?;
        Ok(self)
    }

    pub fn validate(&self) -> Result<(), String> {
        self.validate_ip27_sections()?;
        self.cpu_part()?;
        self.machine.profile.accepts_cpus(self.machine.cpus())?;
        self.clock_ec()?;
        if self.machine.gio_timeout_aborts.is_some()
            && !matches!(self.machine.profile, MachineProfile::IndyIp24 | MachineProfile::Indigo2Ip22 | MachineProfile::Indigo2Ip28)
        {
            return Err(format!("[machine] gio_timeout_aborts: only the Indy and Indigo2 have the memory controller it changes, not {}",
                self.machine.profile.label()));
        }
        crate::dev::serial_dev::validate(self)?;
        let board = self.graphics_board();
        let p = self.machine.profile;
        for d in self.devices.iter().filter(|d| d.device.scsi().is_some_and(ScsiDeviceConfig::is_daynaport)) {
            let at = d.at.as_deref().unwrap_or_default();
            if !p.takes_daynaport() {
                let on = match p.product_name().filter(|_| p.is_ip27()) {
                    Some(p) => format!("the {p}"),
                    None => p.label().to_string(),
                };
                return Err(format!("[[devices]] daynaport at \"{at}\": not available on {on} (its Ethernet is built in)"));
            }
            if self.net_end().end()?.0 == NetMode::Stream {
                return Err(format!("[[devices]] daynaport at \"{at}\": cannot join a stream segment: the onboard Ethernet's backend names its peer"));
            }
        }
        for d in &self.devices {
            match &d.device {
                DeviceModel::TestDevice(t) => t.run().map(|_| ())?,
                DeviceModel::VirtioSerial(v) => v.check()?,
                DeviceModel::Virtio9p(v) => v.check()?,
                DeviceModel::Net(n) => n.check().map_err(|e| format!("[[devices]] net: {e}"))?,
                DeviceModel::Audio(a) => drop(a.config().map_err(|e| format!("[[devices]] audio: {e}"))?),
                _ => {}
            }
        }
        if self.scale < 1 || self.scale > 4 {
            return Err(format!("scale {} is invalid (valid: 1, 2, 3, 4)", self.scale));
        }
        let bank_count = self.machine.profile.memory_banks();
        for (i, &sz) in self.banks.iter().enumerate().skip(bank_count) {
            if sz != 0 {
                let hint = if self.machine.profile == MachineProfile::OctaneIp30 {
                    " (an entry is a bank of two DIMMs: eight 1 GB DIMMs are [2048, 2048, 2048, 2048])"
                } else {
                    ""
                };
                return Err(format!(
                    "bank{} size {} MB: {:?} has {} memory banks, so banks beyond the {}th must be 0{}",
                    i, sz, self.machine.profile, bank_count, bank_count, hint
                ));
            }
        }
        if self.machine.profile == MachineProfile::O2Ip32 {
            // A bank is the kit in a DIMM pair, filled from pair A.
            if let Some(gap) = self.banks[..bank_count].iter().position(|&b| b == 0) {
                if self.banks[gap..bank_count].iter().any(|&b| b != 0) {
                    return Err(format!("banks: DIMM pair {} is empty but a later pair is populated; fill the pairs from A", (b'A' + gap as u8) as char));
                }
            }
            crate::dev::crime_mem::check_kits(&self.o2_kits()).map_err(|e| format!("banks: {e}"))?;
        } else if self.machine.profile.is_ip27() {
            let name = self.machine.profile.product_name().unwrap_or_default();
            // The node has four banks of a DIMM pair each, filled from
            // bank 0 without a gap.
            let banks = &self.banks[..bank_count];
            if banks[0] == 0 {
                return Err(format!("banks: an {name} needs memory in bank 0"));
            }
            if let Some(gap) = banks.iter().position(|&b| b == 0) {
                if banks[gap..].iter().any(|&b| b != 0) {
                    return Err(format!("banks: bank {gap} is empty but a later bank is populated; fill the banks from 0"));
                }
            }
            for (i, &sz) in banks.iter().enumerate() {
                if !MachineProfile::Origin200Ip29.bank_sizes().contains(&sz) {
                    return Err(format!("bank{i} size {sz} MB is invalid for an {name} (valid: 64, 128, 256, 512)"));
                }
                // The stock PROM disables a 256 MB bank whenever the processor
                // clock is 180 MHz, which leaves a bank 0 of that size no memory.
                if sz == 256 && self.cpu() == &parts::R10000_180 {
                    return Err(format!("bank{i} size 256 MB: the PROM disables 256 MB banks on the 180 MHz R10000 module (use 128 and 128, or the r12000 module)"));
                }
            }
        } else if self.machine.profile == MachineProfile::FuelIp34 {
            if self.banks[..2] != [256, 256] {
                return Err("Fuel currently requires banks = [256, 256] (512 MiB)".into());
            }
            if let Some(text) = &self.fuel.l1_revision {
                crate::dev::l1::parse_revision(text).map_err(|e| format!("machine.l1_revision: {e}"))?;
            }
            if self.fuel.brick_serial.as_ref().is_some_and(|s| s.len() > 37 || s.contains('\0')) {
                return Err("machine.brick_serial must be at most 37 bytes with no NUL".into());
            }
        } else if self.machine.profile.is_ip35_bricks() {
            let section = self.ip35_section();
            let name = self.machine.profile.table_name().unwrap_or_default();
            let onyx = self.machine.profile == MachineProfile::Onyx3000Ip35;
            if let Some(count) = section.c_bricks.filter(|count| !(1..=2).contains(count)) {
                return Err(format!("machine.nodes {count} is invalid (valid: 1, 2)"));
            }
            if onyx {
                crate::ip35_machine::graphics_port(self)?;
                if board.is_none() {
                    return Err("the Onyx 3000 needs a graphics board: the Origin 3200 is the machine without one".into());
                }
                if let Some(product) = board.and_then(crate::dev::kona::KonaProduct::of_board) {
                    product.spec().check_host(crate::dev::kona::KonaHost::Onyx3000)?;
                }
            }
            self.ip35_banks()?;
            if let Some(text) = &section.l1_revision {
                crate::dev::l1::parse_revision(text).map_err(|e| format!("machine.l1_revision: {e}"))?;
            }
            if section.brick_serial.as_ref().is_some_and(|s| s.len() > 37 || s.contains('\0')) {
                return Err(format!("machine.brick_serial must be at most 37 bytes with no NUL"));
            }
        } else if self.machine.profile == MachineProfile::TezroIp53 {
            if !TEZRO_CPUS.contains(&self.machine.cpus()) {
                return Err(format!("[machine] cpus = {} is not a Tezro board's population (valid: {TEZRO_CPUS:?})", self.machine.cpus()));
            }
            crate::ip53_machine::chip(self.cpu()).accepts_cpus(self.machine.cpus())?;
            crate::ip53_machine::check_banks_for_cpus(&self.tezro_memory()?, usize::from(self.machine.cpus())).map_err(|e| format!("banks: {e}"))?;
        } else if self.machine.profile == MachineProfile::OctaneIp30 {
            // A HEART bank is a matched DIMM pair: 64 MB to 2 GB, filled from
            // bank 0 without a gap, 8 GB at most (SGI's memory upgrade guide).
            let banks = &self.banks[..bank_count];
            if banks[0] == 0 {
                return Err("banks: an Octane needs memory in bank 0".into());
            }
            if let Some(gap) = banks.iter().position(|&b| b == 0) {
                if banks[gap..].iter().any(|&b| b != 0) {
                    return Err(format!("banks: bank {gap} is empty but a later bank is populated; fill the banks from 0"));
                }
            }
            for (i, &sz) in banks.iter().enumerate() {
                if !MachineProfile::OctaneIp30.bank_sizes().contains(&sz) {
                    return Err(format!("bank{i} size {sz} MB is invalid for an Octane (valid: 64, 128, 256, 512, 1024, 2048)"));
                }
            }
        } else {
            for (i, &sz) in self.banks.iter().enumerate().take(bank_count) {
                if !MC_BANK_SIZES.contains(&sz) {
                    return Err(format!(
                        "bank{} size {} MB is invalid (valid: {:?})",
                        i, sz, MC_BANK_SIZES
                    ));
                }
                // The IP22/IP24 MC cannot express banks larger than 128 MB at its base
                // shift; only the IP28's can.
                if sz > 128 && !self.machine.profile.ip28() {
                    return Err(format!(
                        "bank{} size {} MB needs the IP28 (machine.profile = indigo2_ip28)",
                        i, sz
                    ));
                }
            }
        }
        if self.net_end().end()?.0 == NetMode::Off && matches!(self.machine.profile, MachineProfile::IndyIp24 | MachineProfile::Indigo2Ip22 | MachineProfile::Indigo2Ip28) {
            return Err("the Indy and Indigo2 always have their Ethernet: an empty ethernet slot is not available on them".into());
        }
        if let Some(ref s) = self.nat_subnet {
            if let Err(e) = parse_nat_subnet(s) {
                return Err(format!("nat_subnet \"{}\": {}", s, e));
            }
        }
        let emu_id = self.machine.emu_id;
        if emu_id > crate::identity::EMU_ID_MAX {
            return Err(format!("machine identity: emu_id must be 0 to {}, not {emu_id}", crate::identity::EMU_ID_MAX));
        }
        if emu_id != 0 && !matches!(self.machine.profile, MachineProfile::FuelIp34 | MachineProfile::TezroIp53) {
            return Err(format!("machine identity: emu_id = {emu_id} is not taken by this machine; only the Fuel and Tezro take it"));
        }
        let placement = DevicePlacement::new(self)?;
        if self.machine.profile == MachineProfile::TezroIp53 && self.machine.cpus() == 1 && placement.boards(false).any(|(_, at)| at.last_number() == Some(crate::ip53_machine::OPTION_WIDGET)) {
            return Err(format!("graphics board at xio{}: a one-processor Tezro has one XIO slot, the VPro's; the optional slot is on the two- and four-processor board (007-4564-001 p. 38)", crate::ip53_machine::OPTION_WIDGET));
        }
        if !matches!(self.machine.profile, MachineProfile::OctaneIp30 | MachineProfile::TezroIp53) && placement.boards(false).count() > 1 {
            // Onyx2 and Onyx 3000 pipes are real; iris builds one board.
            return Err(format!("iris builds one graphics board on the {}; `none` at graphics drops its default", placement.machine()));
        }
        if placement.heads().count() > 0 && !self.machine.profile.second_newport_beside(board) {
            return Err("an Indy's second Newport head needs a Newport board in the graphics slot".into());
        }
        if self.has_device("nvme") {
            self.machine.profile.refuse_nvme()?;
            let mut images = std::collections::HashSet::new();
            if let Some(n) = self.nvmes().filter(|n| !n.path.is_empty()).find(|n| !images.insert(n.path.as_str())) {
                return Err(format!("[[devices]] nvme: two cards use the image {}", n.path));
            }
        }
        if self.has_device("qla2200") && matches!(self.machine.profile, MachineProfile::O2Ip32 | MachineProfile::Origin3200Ip35 | MachineProfile::Onyx3000Ip35) {
            return Err(format!("[[devices]] qla2200: the {} cannot take a Fibre Channel adapter", placement.machine()));
        }
        let slots = (0..self.devices.len()).map(|i| placement.at(i).and_then(|p| scsi_target(&placement.slots, p)).map(|(c, id)| scsi_slot(c, id)));
        for (dev, id) in self.devices.iter().zip(slots).filter_map(|(d, s)| Some((d.device.scsi()?, s?))) {
            let id = &id;
            // A CD-ROM may legitimately start with an empty tray (no path, no
            // discs) and have media loaded at runtime; any discs list is valid
            // as a changer queue. So there is nothing CD-ROM-specific to check.
            if dev.is_daynaport() {
                if dev.cdrom || dev.overlay || dev.scratch {
                    return Err(format!(
                        "SCSI ID {}: kind = \"daynaport\" has no disk image, so cdrom / \
                         overlay / scratch don't apply", id));
                }
                if let Some(mac) = &dev.mac {
                    parse_mac(mac).map_err(|e| format!("SCSI ID {}: mac: {}", id, e))?;
                }
                if let Some(cidr) = &dev.subnet {
                    parse_nat_subnet(cidr)
                        .map_err(|e| format!("SCSI ID {}: subnet \"{}\": {}", id, cidr, e))?;
                }
                // Each DaynaPort runs its own NAT gateway. Sharing a subnet with
                // ec0 gives the guest two interfaces on one network and nothing
                // routes predictably.
                let dp = dev.daynaport_params(*id)
                    .map_err(|e| format!("SCSI ID {}: {}", id, e))?;
                let main = self.nat_subnet.as_deref()
                    .map(|c| parse_nat_subnet(c).map(|(g, c2, n)| NatSubnet {
                        gateway_ip: g, client_ip: c2, netmask: n }))
                    .transpose()?
                    .unwrap_or_default();
                if dp.subnet.gateway_ip == main.gateway_ip {
                    return Err(format!(
                        "SCSI ID {}: DaynaPort subnet {} collides with the machine's NAT subnet \
                         (ec0). Give the DaynaPort its own, e.g. subnet = \"192.168.10.0/24\".",
                        id, dp.subnet.gateway_ip));
                }
            }
        }
        if let Some(mhz) = self.clock.fixed_mhz {
            if !(mhz > 0.0) || !mhz.is_finite() {
                return Err(format!("clock.fixed_mhz {} is invalid (must be a positive number)", mhz));
            }
        }
        if self.graphics.threads == Some(0) {
            return Err("graphics.threads must be at least 1".into());
        }
        if self.renderer == UiRenderer::Wgpu && !cfg!(feature = "wgpu") {
            return Err("renderer = \"wgpu\" needs a build with the wgpu feature".into());
        }
        self.validate_gpu_raster_gate()?;
        if self.graphics.raster == RasterUnit::Wgpu && !cfg!(feature = "wgpu") {
            return Err("graphics.raster = \"wgpu\" needs a build with the wgpu feature".into());
        }
        if self.graphics.syphon {
            if !crate::dev::camera::SYPHON {
                return Err("graphics.syphon needs macOS and a build with the syphon feature".into());
            }
            if self.graphics_board().is_none() && self.machine.profile != MachineProfile::O2Ip32 {
                return Err("graphics.syphon: this machine has no graphics board, so no screen to publish".into());
            }
            if self.graphics.raster == RasterUnit::Wgpu && self.gpu_raster_boards().contains(&GraphicsBoard::Newport) {
                return Err("graphics.syphon needs a Newport board drawn on the CPU: graphics.raster = \"cpu\" or \"auto\"".into());
            }
        }
        if !["auto", "vulkan", "metal", "dx12", "gl"].contains(&self.graphics.gpu_backend.as_str()) {
            return Err(format!("graphics.gpu_backend {:?} must be auto, vulkan, metal, dx12 or gl", self.graphics.gpu_backend));
        }
        if !self.graphics.tile.is_power_of_two() || !(8..=256).contains(&self.graphics.tile) {
            return Err(format!("graphics.tile {} must be a power of two from 8 to 256", self.graphics.tile));
        }
        if self.jitv2.threads == 0 {
            return Err(
                "jitv2.threads must be at least 1 — 0 would silently degrade to no compile threads, everything sticky-fails to compile forever".into(),
            );
        }
        if !(1..=MAX_JITV2_INTRUN).contains(&self.jitv2.intrun) {
            return Err(format!(
                "jitv2.intrun must be from 1 to {MAX_JITV2_INTRUN} — how many guest instructions share one interrupt check in compiled code (1 = every instruction, the lowest-latency setting)",
            ));
        }
        if self.jitv2.compile == JitCompile::Sync {
            if cfg!(feature = "lightning") {
                return Err("jitv2.compile = \"sync\" is not available in a `lightning` build, which always compiles on the pool".into());
            }
            if self.total_cpus() > 1 {
                return Err("jitv2.compile = \"sync\" needs one CPU: several share the compile pool's threads".into());
            }
        }
        Ok(())
    }

    /// The station address when the `net` entry has no `mac`: the address
    /// `[machine] emu_id` gives on a machine that takes it, else
    /// [`DEFAULT_MAC`], which is also what emu_id 0 keeps.
    fn default_station_mac(&self) -> [u8; 6] {
        use crate::identity::{default_mac, KIND};
        match self.machine.profile {
            MachineProfile::FuelIp34 | MachineProfile::TezroIp53 if self.machine.emu_id != 0 => {
                default_mac(KIND, self.machine.emu_id, 0).expect("node 0 always holds the default address")
            }
            _ => DEFAULT_MAC,
        }
    }

    /// The system serial a Tezro's L1 answers with, the text its IRIX folds
    /// into the host id: `LEMU`, iris's kind and `[machine] emu_id`.
    pub fn tezro_system_serial(&self) -> String {
        crate::identity::system_serial(crate::identity::KIND, self.machine.emu_id)
    }

    /// Extract network-related settings into a `NetworkConfig`.
    /// Parses `nat_subnet` from CIDR — safe to unwrap because `validate()` already accepted it.
    pub fn network(&self) -> NetworkConfig {
        let nat_subnet = self.nat_subnet.as_deref().map(|cidr| {
            let (gateway_ip, client_ip, netmask) = parse_nat_subnet(cidr)
                .expect("nat_subnet: validate() should have caught this");
            NatSubnet { gateway_ip, client_ip, netmask }
        });
        let net = self.net_end();
        let (mode, arg) = net.end().expect("net backend: validate() should have caught this");
        let mac = net.mac.as_deref()
            .map(|s| parse_mac(s).expect("net mac: validate() should have caught this"))
            .unwrap_or_else(|| self.default_station_mac());
        NetworkConfig {
            nfs:          self.nfs.clone(),
            port_forward: self.port_forward.clone(),
            nat_subnet,
            mode,
            pcap_interface: arg.filter(|_| mode == NetMode::Pcap).map(String::from),
            nfs_pcap_ip:  self.network.nfs_pcap_ip,
            mac,
            tftp_dir:     self.network.tftp_dir.as_ref().map(std::path::PathBuf::from),
            rsh_dir:      self.network.rsh_dir.as_ref().map(std::path::PathBuf::from),
            rx_hold:      self.network.rx_hold.unwrap_or(true),
            stream:       arg.filter(|_| mode == NetMode::Stream).map(String::from),
            windows:      None,
        }
    }

    /// The device a file or the command line placed at port `alias`, not the port's default.
    fn port_device(&self, alias: &str) -> Option<DeviceModel> {
        DevicePlacement::lenient(self, &self.devices).port(alias).filter(|(_, d)| !d.default).map(|(_, d)| d.device.clone())
    }

    /// Put `device` at port `alias` in place of the entry there; none removes it.
    fn set_port_device(&mut self, alias: &str, device: Option<DeviceModel>) {
        let at = DevicePlacement::lenient(self, &self.devices).port(alias).filter(|(_, d)| !d.default).map(|(i, _)| i);
        match (at, device) {
            (Some(i), Some(d)) => self.devices[i].device = d,
            (Some(i), None) => { self.devices.remove(i); }
            (None, Some(d)) => self.devices.push(ConfiguredDevice::new(alias, d)),
            (None, None) => {}
        }
    }

    /// The `camera` entry at the video input, as VINO reads it: no entry, no source.
    pub fn vino(&self) -> VinoConfig {
        self.video_at("video")
    }

    /// The source plugged into the video input at `port`, a machine alias or a path.
    pub fn video_at(&self, port: &str) -> VinoConfig {
        match self.port_device(port) {
            Some(DeviceModel::Camera(c)) => {
                let (source, camera_index) = c.end().expect("camera: parse and set_vino build a valid backend");
                VinoConfig { source, standard: c.standard, camera_index, fit: c.fit }
            }
            _ => VinoConfig::default(),
        }
    }

    /// The first `camera` entry, whether at the machine's own video input or a
    /// video board's.
    pub fn any_camera(&self) -> Option<&CameraDevice> {
        self.devices.iter().find_map(|d| match &d.device {
            DeviceModel::Camera(c) => Some(c),
            _ => None,
        })
    }

    /// The `camera` entry at the machine's own video input.
    pub fn camera(&self) -> Option<CameraDevice> {
        match self.port_device("video") {
            Some(DeviceModel::Camera(c)) => Some(c.clone()),
            _ => None,
        }
    }

    /// Plug `vino`'s source into the video input; `Off` unplugs it.
    pub fn set_vino(&mut self, vino: VinoConfig) {
        self.set_video_at("video", vino)
    }

    /// Plug `vino`'s source into the input at `port`; `Off` unplugs it.
    pub fn set_video_at(&mut self, port: &str, vino: VinoConfig) {
        let backend = match vino.source {
            VinoSource::Camera => format!("webcam:{}", vino.camera_index),
            VinoSource::NamedCamera(name) => format!("webcam:{name}"),
            VinoSource::TestPattern => "test_pattern".into(),
            VinoSource::Syphon(name) => format!("syphon:{name}"),
            VinoSource::Black => "black".into(),
            VinoSource::Off => return self.set_port_device(port, None),
        };
        self.set_port_device(port, Some(DeviceModel::Camera(CameraDevice { backend, standard: vino.standard, fit: vino.fit })));
    }

    /// The sound port the machine's host output is set at: its sound chip's `audio`, else its first ICE1724 card's.
    fn audio_port(&self) -> Option<String> {
        Self::audio_port_in(&DevicePlacement::lenient(self, &self.devices))
    }

    fn audio_port_in(p: &DevicePlacement) -> Option<String> {
        let card = || p.placed().find(|(d, _)| matches!(d.device, DeviceModel::Ice1724)).map(|(_, at)| format!("{at}/audio"));
        p.slots.iter().any(|s| s.aliases.iter().any(|a| a == "audio")).then(|| "audio".into()).or_else(card)
    }

    /// Whether the machine's sound chip records from the host (`audio_input`).
    pub fn records_audio(&self) -> bool {
        use MachineProfile as P;
        !self.no_audio && (matches!(self.machine.profile, P::O2Ip32 | P::OctaneIp30 | P::Onyx2Ip27) || self.has_device("rad"))
    }

    /// The host output the entry at the machine's sound port asks for; none where the machine has no sound port.
    pub fn audio_output(&self) -> Option<AudioConfig> {
        let p = DevicePlacement::lenient(self, &self.devices);
        let at = Self::audio_port_in(&p)?;
        Some(AudioConfig::at_port(p.port(&at).filter(|(_, d)| !d.default).map(|(_, d)| &d.device)))
    }

    /// The sources of the onboard RAD's digital inputs, `adat` then `aes`.
    pub fn digital_inputs(&self) -> [(String, usize); 2] {
        let p = DevicePlacement::lenient(self, &self.devices);
        ["adat", "aes"].map(|at| digital_source(p.port(at).filter(|(_, d)| !d.default).map(|(_, d)| &d.device)))
    }

    /// Where the onboard RAD's digital outputs play, `adat` then `aes`.
    pub fn digital_outputs(&self) -> [AudioConfig; 2] {
        let p = DevicePlacement::lenient(self, &self.devices);
        ["adat", "aes"].map(|at| digital_output(p.port(at).filter(|(_, d)| !d.default).map(|(_, d)| &d.device)))
    }

    /// Keep what a digital port (`aes`, `adat`) records, or with `out` plays
    /// to, from the device's channel `first`, counted from 0.
    pub fn set_digital(&mut self, port: &str, out: bool, source: &str, first: usize) {
        let p = DevicePlacement::lenient(self, &self.devices);
        let end = format!("/{port}");
        let Some(at) = p.slots.iter().map(|s| s.path.to_string()).find(|at| at.ends_with(&end)) else { return };
        let mut entry = match p.port(&at).filter(|(_, d)| !d.default).map(|(_, d)| &d.device) {
            Some(DeviceModel::Audio(a)) => a.clone(),
            _ => AudioDevice::default(),
        };
        let first = (first > 0).then_some(first + 1);
        if out {
            // A card's AES output plays to the default device unasked, the others only if told to.
            let unsaid = source == crate::audio_input::DEFAULT && port == "aes" && self.has_device("rad");
            (entry.output, entry.output_first) = ((!unsaid).then(|| source.into()), first);
        } else {
            (entry.input, entry.input_first) = (Some(source.into()), first);
        }
        self.set_port_device(&at, Some(DeviceModel::Audio(entry)));
    }

    /// The machine's one serial port for MIDI, and what is on its MIDI In and MIDI Out: the port with a CoreMIDI
    /// `midi_raw`, else the last one that is neither the console nor has an entry. The others keep their listeners.
    pub fn midi_port(&self) -> Option<(u8, [MidiPlug; 2])> {
        let (p, console) = (DevicePlacement::lenient(self, &self.devices), crate::dev::serial_dev::console(self).ok().flatten());
        let ports = crate::dev::serial_dev::ports(self.machine.profile).iter().map(|s| s.0).filter(|n| Some(*n) != console);
        let entry = |n: u8| p.port(&format!("serial{n}")).filter(|(_, d)| !d.default).map(|(_, d)| &d.device);
        let midi = ports.clone().find_map(|n| match entry(n)? {
            DeviceModel::Serial(d) => Some((n, d.midi_plugs()?)),
            _ => None,
        });
        midi.or_else(|| ports.filter(|n| entry(*n).is_none()).last().map(|n| (n, [MidiPlug::Off, MidiPlug::Off])))
    }

    /// Put `plugs` on serial port `n`'s MIDI In and MIDI Out. With both off the port is what it is with no entry.
    pub fn set_midi(&mut self, n: u8, plugs: [MidiPlug; 2]) {
        let device = (plugs != [MidiPlug::Off, MidiPlug::Off]).then(|| DeviceModel::Serial(SerialDeviceConfig::midi_raw(plugs)));
        self.set_port_device(&format!("serial{n}"), device);
    }

    /// [`Self::audio_output`], the default where there is no sound port.
    pub fn audio(&self) -> AudioConfig {
        self.audio_output().unwrap_or_default()
    }

    /// Put `audio` on the machine's sound port; the default is an entry that says nothing.
    pub fn set_audio(&mut self, audio: AudioConfig) {
        let audio = AudioDevice::from(audio);
        if let Some(at) = self.audio_port() {
            self.set_port_device(&at, (audio != AudioDevice::default()).then_some(DeviceModel::Audio(audio)));
        }
    }

    /// The `net` entry at the Ethernet port: the one a file places there, else the default.
    pub fn net_end(&self) -> NetDevice {
        match self.port_device("ethernet") {
            Some(DeviceModel::Net(n)) => n,
            Some(DeviceModel::Empty) => NetDevice::of(NetMode::Off, None, None),
            _ => NetDevice::default(),
        }
    }

    /// Plug the Ethernet port into `mode`, with the interface or peer it takes; the port's MAC stays.
    pub fn set_net(&mut self, mode: NetMode, arg: Option<&str>) {
        self.set_net_end(NetDevice::of(mode, arg, self.net_end().mac));
    }

    /// Put `net` on the Ethernet port. An entry that says nothing is dropped, and `none` empties the port, MAC and all.
    pub fn set_net_end(&mut self, net: NetDevice) {
        let device = match net.end() {
            Ok((NetMode::Off, _)) => Some(DeviceModel::Empty),
            _ => (net != NetDevice::default()).then_some(DeviceModel::Net(net)),
        };
        self.set_port_device("ethernet", device);
    }
}

// ---------------------------------------------------------------------------
// CLI — all fields optional; presence overrides the TOML/default value.
// ---------------------------------------------------------------------------

/// Config file used when `--config` is not given. A missing one is not an
/// error (defaults are used); a missing *explicit* one is — see `load_config`.
pub const DEFAULT_CONFIG: &str = "iris.toml";

#[derive(Parser, Debug)]
#[command(name = "iris")]
pub struct Cli {
    /// Path to iris.toml config file [default: iris.toml]
    #[arg(long, default_value = DEFAULT_CONFIG)]
    pub config: String,

    /// Path to PROM image
    #[arg(long)]
    pub prom: Option<String>,

    /// The machine to emulate: a `[machine] profile` name such as
    /// `octane_ip30`. Overrides the config file. `--machine help` lists them.
    #[arg(long, value_name = "NAME")]
    pub machine: Option<String>,

    /// Same as `--machine indigo2_ip22`.
    #[arg(long, default_value_t = false, hide = true, conflicts_with = "machine")]
    pub ip22: bool,

    /// Path to NVRAM file (default: nvram.bin in cwd)
    #[arg(long)]
    pub nvram: Option<String>,

    /// Path to Indigo2 motherboard EEPROM file (default: nveeprom.bin in cwd)
    #[arg(long)]
    pub nveeprom: Option<String>,

    /// RAM bank 0 size in MB (0/8/16/32/64/128; IP28 also supports 256/512)
    #[arg(long)]
    pub bank0: Option<u32>,

    /// RAM bank 1 size in MB (0/8/16/32/64/128; IP28 also supports 256/512)
    #[arg(long)]
    pub bank1: Option<u32>,

    /// RAM bank 2 size in MB (0/8/16/32/64/128; IP28 also supports 256/512)
    #[arg(long)]
    pub bank2: Option<u32>,

    /// RAM bank 3 size in MB (0/8/16/32/64/128; IP28 also supports 256/512)
    #[arg(long)]
    pub bank3: Option<u32>,

    /// jitv2 compile-pool threads (default: 4 on a host with more than 5
    /// CPUs, else one per guest CPU, fewer on a small host; see jitv2.threads)
    #[arg(long = "jitv2-threads", value_name = "N")]
    pub jitv2_threads: Option<usize>,

    /// Where jitv2 compiles: `async` on the pool's threads (default) or `sync`
    /// on the CPU thread, so a run executes the same host code every time.
    /// One CPU only.
    #[arg(long = "jitv2-compile", value_name = "MODE")]
    pub jitv2_compile: Option<JitCompile>,

    /// Guest instructions per interrupt check in compiled code (default 1:
    /// every instruction; see jitv2.intrun)
    #[arg(long = "jitv2-intrun", value_name = "N")]
    pub jitv2_intrun: Option<u32>,

    /// SCSI ID 1 image path (HDD)
    #[arg(long)]
    pub scsi1: Option<String>,

    /// SCSI ID 2 image path (HDD)
    #[arg(long)]
    pub scsi2: Option<String>,

    /// SCSI ID 3 image path (HDD)
    #[arg(long)]
    pub scsi3: Option<String>,

    /// SCSI ID 4 image path (CD-ROM, primary disc)
    #[arg(long)]
    pub cdrom4: Option<String>,

    /// SCSI ID 5 image path (CD-ROM, primary disc)
    #[arg(long)]
    pub cdrom5: Option<String>,

    /// SCSI ID 6 image path (CD-ROM, primary disc)
    #[arg(long)]
    pub cdrom6: Option<String>,

    /// SCSI ID 7 image path (HDD)
    #[arg(long)]
    pub scsi7: Option<String>,

    /// Report every hard disk's write cache off (`write_cache = false` in each
    /// `hdd` and `nvme` device): every write is stored on the host's disk before the guest
    /// is told it is done, as on the drives SGI shipped. Slower. The default
    /// is a write cache, which can lose about 5 s of writes in a host crash
    /// (see STORAGE.md)
    #[arg(long, default_value_t = false)]
    pub no_write_cache: bool,

    /// Place a device: `[NAME:]TYPE[@SLOT][,KEY=VALUE]...`, as a
    /// `[[devices]]` entry. A named one replaces the file's device of that name
    #[arg(long = "device", value_name = "SPEC")]
    pub device: Vec<String>,

    /// Print the machine's slots as a tree, what is in each and where it came from, then exit
    #[arg(long = "list-slots", default_value_t = false)]
    pub list_slots: bool,

    /// Print the config as an iris.toml with only what differs from the machine's defaults, then exit; it is not validated
    #[arg(long = "config-show", default_value_t = false)]
    pub config_show: bool,

    /// Write that iris.toml to FILE, which must not exist, then exit; the config is not validated
    #[arg(long = "config-dump", value_name = "FILE")]
    pub config_dump: Option<String>,

    /// Build the configuration in a terminal UI (open, convert, edit and save iris.toml files), then run it; the other
    /// options change the first file it opens
    #[arg(long, default_value_t = false)]
    pub tui: bool,

    /// Additional ISO images for CD-ROM ID 4 (can be specified multiple times)
    #[arg(long = "cdrom4-extra", value_name = "ISO")]
    pub cdrom4_extra: Vec<String>,

    /// Additional ISO images for CD-ROM ID 5 (can be specified multiple times)
    #[arg(long = "cdrom5-extra", value_name = "ISO")]
    pub cdrom5_extra: Vec<String>,

    /// Additional ISO images for CD-ROM ID 6 (can be specified multiple times)
    #[arg(long = "cdrom6-extra", value_name = "ISO")]
    pub cdrom6_extra: Vec<String>,

    /// 2× window scaling for HiDPI/4K monitors
    #[arg(long = "2x", default_value_t = false)]
    pub scale2x: bool,

    /// Suppress the standalone window (platform-specific graphics/console behavior; audio unaffected)
    #[arg(long, default_value_t = false)]
    pub headless: bool,

    /// Disable host audio output; graphics is unaffected
    #[arg(long = "noaudio", default_value_t = false)]
    pub no_audio: bool,

    /// Enable NFS share: path to the directory to export (enables NFS)
    #[arg(long = "nfs-dir", value_name = "DIR")]
    pub nfs_dir: Option<String>,

    /// NAT subnet in CIDR notation (e.g. 192.168.5.0/24).
    /// Gateway gets .1, guest (IRIX) gets .2. Default: 192.168.0.0/24.
    #[arg(long = "nat-subnet", value_name = "CIDR")]
    pub nat_subnet: Option<String>,

    /// Check the configuration (`--config`, with any other options applied)
    /// without starting the machine: that it parses, that its settings agree,
    /// that its files and directories exist and its ports differ. Exits 0 if
    /// it would run, 1 with each problem on stderr if not.
    #[arg(long = "validate", default_value_t = false)]
    pub validate: bool,

    /// Print the host network interfaces libpcap can bridge onto, then exit.
    /// Requires a build with --features pcap.
    #[arg(long = "list-net-interfaces", default_value_t = false)]
    pub list_net_interfaces: bool,

    /// Print the IRIS_* environment variables that are set, with the values in
    /// effect (the config file's `[debug]` and `[jitv2]` settings applied),
    /// then exit. `--env all` lists every variable iris reads.
    #[arg(long = "env", value_name = "all", num_args = 0..=1, value_parser = ["all"])]
    pub env: Option<Option<String>>,

    /// Disable deferred SCSI status interrupts (default: enabled for OpenBSD/NetBSD compatibility).
    #[arg(long = "no-scsi-deferred-int", default_value_t = false)]
    pub no_scsi_deferred_int: bool,

    /// Emulated CPU: a family (`r4400`, `r5000`, `r10000`, `r12000`, `r14000` or `r16000`) or a chip (`r14000_600`); default: the machine's first. Overrides `[machine] cpu`.
    ///
    /// Every model is compiled into every build — each is its own
    /// monomorphisation, so the hot path carries no per-model branch — and this
    /// picks between them at construction. The `r5k` Cargo feature is removed.
    /// A family means the machine's chip of that family. The Indy and
    /// `indigo2_ip22` take `r4400` and `r5000`; the IP28 `r10000`; the Octane
    /// `r10000`, `r12000` and `r14000`; the O2 `r5000`, `r10000` and `r12000`;
    /// the SN0 machines `r10000` and `r12000`; the Fuel `r14000`; the Tezro
    /// `r16000`; the Origin 3200 and Onyx 3000 `r12000`.
    #[arg(long = "cpu", value_name = "MODEL")]
    pub cpu: Option<String>,

    /// Cache model: `auto` (default: `shadow` in a jitv2 build, else `full`),
    /// `full` or `shadow`. Overrides `[machine] cache`. The R10000 family is always
    /// `shadow`.
    #[arg(long = "cache", value_name = "MODEL")]
    pub cache: Option<CacheModel>,

    /// Moved to `--device`; read only so `legacy` can turn it into an entry.
    #[arg(long = "graphics", alias = "board", alias = "graphics-board", value_name = "BOARD", hide = true)]
    pub graphics: Option<String>,

    /// Where the raster unit runs: `cpu` (default), `wgpu` (the host GPU through wgpu compute; needs a build with the `wgpu` feature) or `auto` (the front end chooses; `cpu` here).
    #[arg(long = "raster", value_name = "UNIT")]
    pub raster: Option<RasterUnit>,

    /// wgpu raster presentation: `direct` (default, same-device wgpu) or explicit `readback` compatibility.
    #[arg(long = "gpu-present", alias = "newport-mode", value_name = "MODE")]
    pub gpu_present: Option<WgpuPresent>,

    /// What draws the window: `wgpu` (default in builds with the `wgpu` feature) or `gl`.
    #[arg(long = "renderer", value_name = "RENDERER")]
    pub renderer: Option<UiRenderer>,

    /// Enable GDB stub on the given TCP port (e.g. --gdb-port 1234).
    /// Connect with: `target remote localhost:<port>`
    #[arg(long = "gdb-port", value_name = "PORT")]
    pub gdb_port: Option<u16>,

    /// Monitor console port on 127.0.0.1 (default 8888). Give each iris
    /// running at once its own.
    #[arg(long = "monitor-port", value_name = "PORT")]
    pub monitor_port: Option<u16>,

    /// Serve the screen, keyboard and mouse over VNC on ADDR (`host:port`,
    /// or a port on 127.0.0.1; default 127.0.0.1:5900). Works with a
    /// window, with --ci, and on every graphics board.
    #[arg(long = "vnc", value_name = "ADDR", num_args = 0..=1, default_missing_value = "127.0.0.1:5900")]
    pub vnc: Option<String>,

    /// Ask VNC viewers for the password in FILE (first 8 bytes). Without it,
    /// IRIS_VNC_PASSWORD_FILE or IRIS_VNC_PASSWORD (the password itself) in
    /// the environment is used. Sets `vnc.password_file`.
    #[arg(long = "vnc-password-file", value_name = "FILE")]
    pub vnc_password_file: Option<String>,

    /// The older serial options, each an end of a `serial` device (see `legacy`).
    #[arg(long = "serial-port-a", value_name = "PORT", hide = true)]
    pub serial_port_a: Option<u16>,
    #[arg(long = "serial-port-b", value_name = "PORT", hide = true)]
    pub serial_port_b: Option<u16>,
    #[arg(long = "serial-socket-a", value_name = "PATH", hide = true)]
    pub serial_socket_a: Option<String>,
    #[arg(long = "serial-socket-b", value_name = "PATH", hide = true)]
    pub serial_socket_b: Option<String>,
    #[arg(long = "serial-log-a", value_name = "FILE", hide = true)]
    pub serial_log_a: Option<String>,
    #[arg(long = "serial-log-b", value_name = "FILE", hide = true)]
    pub serial_log_b: Option<String>,

    /// The older network and audio options, which become the `net` entry at the Ethernet port (see `legacy`).
    #[arg(long = "net-mode", value_name = "MODE", hide = true)]
    pub net_mode: Option<NetMode>,
    #[arg(long = "pcap-interface", value_name = "IFACE", hide = true)]
    pub pcap_interface: Option<String>,
    #[arg(long = "audio-host", value_enum, value_name = "HOST", hide = true)]
    pub audio_host: Option<AudioHost>,

    /// Physical host keyboard: `ansi` (default), `iso` or `jis`. Use `jis`
    /// for a Japanese keyboard with the PROM's `keybd` set to JP.
    #[arg(long = "keyboard", value_name = "LAYOUT")]
    pub keyboard: Option<KeyboardLayout>,

    /// Map the bare-metal test device into GIO expansion slot 0: SIGNATURE,
    /// PUTC (guest console → stdout), DUMP (machine state → JSON) and EXIT
    /// (terminate with the guest's exit code). Off by default.
    #[arg(long = "test-device", default_value_t = false)]
    pub test_device: bool,

    /// Where the test device writes its machine-state dump.
    #[arg(long = "test-device-dump", value_name = "FILE")]
    pub test_device_dump: Option<String>,

    /// Ask a bare-metal guest for a shorter run through the test device:
    /// `time_pct=N,repeats=N,groups=MASK`, any of them. Needs --test-device.
    #[arg(long = "test-device-run-config", value_name = "FIELDS")]
    pub test_device_run_config: Option<String>,

    /// cheritest convention: a guest write to CP0 register 26 dumps machine
    /// state. Needs --test-device. Never enable for a normal boot — CP0 26 is
    /// ECC on a real R4400 and the PROM writes it during cache init.
    #[arg(long = "cheritest-dump-hook", default_value_t = false)]
    pub cheritest_dump_hook: bool,

    /// Serve this directory read-only over TFTP at the gateway address, so the
    /// PROM can network-boot from it: `boot -f bootp()<file>`. Off when unset.
    #[arg(long = "tftp-dir", value_name = "DIR")]
    pub tftp_dir: Option<String>,

    /// Let the guest `rsh <gateway> cat|ls|echo|pwd` against this directory,
    /// read-only, through a built-in rsh server at the gateway (TCP 514).
    /// Nothing is executed on the host. Off when unset.
    #[arg(long = "rsh-dir", value_name = "DIR")]
    pub rsh_dir: Option<String>,

    /// Load a static ELF32 MSB (big-endian MIPS) binary into RAM before the
    /// CPU starts and set PC to its entry point, instead of booting the PROM.
    /// For bare-metal test binaries; see also the monitor's `loadelf`.
    #[arg(long = "load-elf", value_name = "FILE")]
    pub load_elf: Option<String>,

    /// Record a Perfetto trace into FILE from startup (build with
    /// `--features perfetto`). Open it at ui.perfetto.dev.
    #[arg(long, value_name = "FILE")]
    pub perfetto: Option<String>,

    /// Trace points to turn on from startup, e.g. `heart,l1d.*,-l1d.hit`; output goes to stderr.
    /// Same patterns as the monitor's `log`.
    #[arg(long = "log", value_name = "POINTS")]
    pub log: Option<String>,

    /// A monitor command to run once the machine is built, before the CPU starts, e.g.
    /// `--startup "rex trace /tmp/rex.txt"`. May be repeated.
    #[arg(long = "startup", value_name = "COMMAND")]
    pub startup: Vec<String>,

    /// Perfetto categories, e.g. `irq,gfx` or `all,-jit` [default: all]
    #[arg(long = "perfetto-cats", value_name = "LIST")]
    pub perfetto_cats: Option<String>,

    /// Perfetto timeline: `host` (ns) or `guest` (instructions) [default: host]
    #[arg(long = "perfetto-clock", value_name = "CLOCK")]
    pub perfetto_clock: Option<String>,

    /// CI mode: enable the control socket and apply speed-favoring fidelity
    /// shortcuts. Hides the window unless --ci-display is set; offscreen
    /// graphics remain active.
    #[arg(long, default_value_t = false)]
    pub ci: bool,

    /// Override the default control-socket path (iris.sock in $TMPDIR, else /tmp).
    #[arg(long = "ci-socket", value_name = "PATH")]
    pub ci_socket: Option<String>,

    /// With --ci, keep the Newport window visible for interactive test
    /// development (deferred rendering at 10–15 fps).
    #[arg(long = "ci-display", default_value_t = false)]
    pub ci_display: bool,

    /// Write every byte the guest emits on its serial console to this file.
    /// Useful for live tailing during an install.
    #[arg(long = "serial-log", value_name = "FILE")]
    pub serial_log: Option<String>,

    /// Start the serial logs over each run instead of adding to them.
    #[arg(long = "serial-log-overwrite", default_value_t = false)]
    pub serial_log_overwrite: bool,

    /// `off` (raw transcript), `wall` (prefix each completed serial-log line
    /// with a UTC ISO-8601 timestamp) or `ecs` (one JSON document a line).
    #[arg(long = "serial-log-timestamps", value_name = "MODE")]
    pub serial_log_timestamps: Option<crate::dev::serial_log::SerialLogTimestamps>,

    /// Override CP0 Count MHz (default: half the CPU's clock, e.g. 75 on a 150 MHz R4400).
    /// IRIX reports twice this rate as CPU MHz, e.g. --clock-fixed-mhz 50.
    #[arg(long = "clock-fixed-mhz", value_name = "MHZ")]
    pub clock_fixed_mhz: Option<f64>,
}

impl Cli {
    /// Merge CLI overrides into a base `MachineConfig`.
    pub fn apply(&self, mut cfg: MachineConfig) -> MachineConfig {
        // First, so the options after it and `--validate` see the machine chosen.
        if let Some(name) = &self.machine {
            cfg.machine.profile = MachineProfile::from_name(name).unwrap_or_else(|e| {
                eprintln!("iris: --machine: {e}");
                std::process::exit(1);
            });
        }
        if self.ip22 { cfg.machine.profile = MachineProfile::Indigo2Ip22; }
        if let Some(p) = &self.prom    { cfg.prom = p.clone(); }
        if let Some(p) = &self.nvram   { cfg.nvram = p.clone(); }
        if let Some(p) = &self.nveeprom { cfg.nveeprom = p.clone(); }
        if let Some(v) = self.bank0    { cfg.banks[0] = v; cfg.banks_set = true; }
        if let Some(v) = self.bank1    { cfg.banks[1] = v; cfg.banks_set = true; }
        if let Some(v) = self.bank2    { cfg.banks[2] = v; cfg.banks_set = true; }
        if let Some(v) = self.bank3    { cfg.banks[3] = v; cfg.banks_set = true; }
        if let Some(n) = self.jitv2_threads { cfg.jitv2.threads = n; cfg.jitv2_threads_set = true; }
        // After `--machine`, which can change the CPU count.
        cfg.settle_jitv2_threads();
        if let Some(m) = self.jitv2_compile { cfg.jitv2.compile = m; }
        if let Some(n) = self.jitv2_intrun { cfg.jitv2.intrun = n; }

        for (id, p, cdrom, discs) in [
            (1, &self.scsi1, false, &vec![]), (2, &self.scsi2, false, &vec![]), (3, &self.scsi3, false, &vec![]),
            (4, &self.cdrom4, true, &self.cdrom4_extra), (5, &self.cdrom5, true, &self.cdrom5_extra),
            (6, &self.cdrom6, true, &self.cdrom6_extra), (7, &self.scsi7, false, &vec![]),
        ] {
            if let Some(p) = p {
                legacy::shorthand(&mut cfg, id, p.clone(), cdrom, discs.clone());
            }
        }
        let bad = |e: String| -> ! {
            eprintln!("iris: {e}");
            std::process::exit(1);
        };
        // The file's older graphics keys, read against the machine the command line settled on.
        legacy::fold_all(&mut cfg, legacy::When::Chosen).unwrap_or_else(|e| bad(e));
        let board = self.graphics.as_deref().map(|b| legacy::graphics_flag(&mut cfg, b).unwrap_or_else(|e| bad(e)));
        for e in board.into_iter().chain(self.device.iter().map(|arg| ConfiguredDevice::from_arg(arg).unwrap_or_else(|e| bad(e)))) {
            // A device replaces the file's of its name or its slot; a board with no slot is for the graphics slot.
            let same = |d: &ConfiguredDevice| match (&d.name, &e.name) {
                (Some(a), Some(b)) => a == b,
                _ => d.at.is_some() && d.at == e.at || d.names_graphics(cfg.machine.profile) && e.names_graphics(cfg.machine.profile),
            };
            match cfg.devices.iter().position(same) {
                Some(i) => cfg.devices[i] = e,
                None => cfg.devices.push(e),
            }
        }
        // A flag beats the file, whether the file wrote an older key or an entry at the port.
        legacy::net_flags(&mut cfg, self.net_mode, self.pcap_interface.as_deref());
        legacy::audio_flag(&mut cfg, self.audio_host);

        if self.no_write_cache {
            for dev in cfg.devices.iter_mut().filter_map(|d| d.device.scsi_mut()).filter(|d| d.kind() == ScsiKind::Disk) {
                dev.write_cache = false;
            }
            cfg.devices.iter_mut().filter_map(|d| d.device.nvme_mut()).for_each(|n| n.write_cache = false);
        }

        // DevicePlacement by `MachineConfig::cpu_part` once the profile is final.
        if let Some(cpu) = &self.cpu { cfg.machine.cpu = Some(cpu.clone()); }
        if let Some(cache) = self.cache { cfg.machine.cache = cache; }
        if let Some(r) = self.raster { cfg.graphics.raster = r; }
        if let Some(m) = self.gpu_present { cfg.graphics.gpu_present = Some(m); }
        if let Some(r) = self.renderer { cfg.renderer = r; }
        if self.scale2x { cfg.scale = 2; }
        if self.headless  { cfg.headless  = true; }
        if self.no_audio  { cfg.no_audio  = true; }

        if self.no_scsi_deferred_int { cfg.scsi_deferred_int = false; }
        if self.ci         { cfg.ci         = true; }
        if let Some(p) = &self.ci_socket { cfg.ci_socket = p.clone(); }
        if self.ci_display { cfg.ci_display = true; }
        if let Some(p) = &self.serial_log { cfg.serial_log = Some(p.clone()); }
        if self.serial_log_overwrite { cfg.serial_log_overwrite = true; }
        if let Some(mode) = self.serial_log_timestamps { cfg.serial_log_timestamps = mode; }
        if let Some(mhz) = self.clock_fixed_mhz { cfg.clock.fixed_mhz = Some(mhz); }
        // NB: --ci does NOT imply --headless: the keyboard stays plugged in, and
        // main.rs simply skips the host window when ci && !ci_display.

        // NFS: --nfs-dir enables the in-core NFS export.
        if let Some(dir) = &self.nfs_dir {
            let base = cfg.nfs.get_or_insert_with(|| NfsConfig {
                shared_dir: dir.clone(),
                version: Default::default(),
            });
            base.shared_dir = dir.clone();
        }

        if let Some(p) = self.gdb_port { cfg.gdb_port = Some(p); }
        if let Some(p) = self.monitor_port { cfg.monitor_port = Some(p); }
        if let Some(a) = &self.vnc { cfg.vnc.listen = Some(a.clone()); }
        if let Some(f) = &self.vnc_password_file { cfg.vnc.password_file = Some(f.clone()); }
        cfg.serial_port_a = self.serial_port_a.or(cfg.serial_port_a);
        cfg.serial_port_b = self.serial_port_b.or(cfg.serial_port_b);
        cfg.serial_socket_a = self.serial_socket_a.clone().or(cfg.serial_socket_a.take());
        cfg.serial_socket_b = self.serial_socket_b.clone().or(cfg.serial_socket_b.take());
        cfg.serial_log_a = self.serial_log_a.clone().or(cfg.serial_log_a.take());
        cfg.serial_log_b = self.serial_log_b.clone().or(cfg.serial_log_b.take());
        if let Some(k) = self.keyboard { cfg.keyboard = k; }
        if let Some(ref p) = self.load_elf { cfg.load_elf = Some(p.clone()); }
        if let Some(ref p) = self.perfetto { cfg.perfetto = Some(p.clone()); }
        if let Some(ref p) = self.log { cfg.debug.log = p.clone(); }
        if !self.startup.is_empty() { cfg.debug.startup = self.startup.clone(); }
        if let Some(ref p) = self.perfetto_cats { cfg.perfetto_cats = Some(p.clone()); }
        if let Some(ref p) = self.perfetto_clock { cfg.perfetto_clock = Some(p.clone()); }
        if let Some(ref d) = self.tftp_dir { cfg.network.tftp_dir = Some(d.clone()); }
        if let Some(ref d) = self.rsh_dir { cfg.network.rsh_dir = Some(d.clone()); }
        if self.test_device { cfg.test_device = true; }
        if let Some(ref p) = self.test_device_dump { cfg.test_device_dump = Some(p.clone()); }
        if let Some(ref s) = self.test_device_run_config { cfg.test_device_run_config = Some(s.clone()); }
        if self.cheritest_dump_hook { cfg.cheritest_dump_hook = true; }
        if let Some(ref s) = self.nat_subnet { cfg.nat_subnet = Some(s.clone()); }

        cfg
    }
}

/// What `Cli::parse()` does, with `--help` headed by the emulator's name, the
/// way the banner, the monitor and the window title are. The name is not known
/// to clap's derive, which wants a constant, so it is set on the command here.
/// No machine is configured yet, so only the model-neutral words can appear.
fn parse_cli() -> Cli {
    let mut matches = Cli::command().about(crate::machine::emulator_name()).get_matches();
    Cli::from_arg_matches_mut(&mut matches).unwrap_or_else(|e| e.format(&mut Cli::command()).exit())
}

/// Parse CLI, load TOML, merge, and validate. Exits on error.
/// Returns (machine_config, window_scale) where window_scale is 1 or 2.
pub fn load_config() -> (MachineConfig, u32) {
    let cli = parse_cli();

    // --list-net-interfaces: print candidate PCAP interfaces and exit. Handled
    // here (before machine construction) since it only needs the parsed CLI.
    if cli.list_net_interfaces {
        #[cfg(feature = "pcap")]
        {
            print!("{}", crate::net::net_pcap::format_interfaces());
            std::process::exit(0);
        }
        #[cfg(not(feature = "pcap"))]
        {
            eprintln!("iris: --list-net-interfaces requires a build with --features pcap");
            std::process::exit(1);
        }
    }

    // A missing `iris.toml` is fine — that's the "just run it" path, and
    // load_toml falls back to defaults. But a config the user *named* on the
    // command line and that isn't there is a typo or a relative path resolved
    // against the wrong cwd, and silently booting a default machine instead
    // (different disks, no DaynaPort, whatever they configured) wastes a run
    // before anyone notices.
    if !cli.tui && cli.config != DEFAULT_CONFIG && !std::path::Path::new(&cli.config).exists() {
        eprintln!("Configuration error: --config {} does not exist", cli.config);
        std::process::exit(1);
    }

    if cli.machine.as_deref() == Some("help") {
        print!("{}", MachineProfile::list());
        std::process::exit(0);
    }

    if cli.validate {
        let toml_cfg = MachineConfig::try_load(&cli.config).unwrap_or_else(|e| {
            eprintln!("Configuration error: {e}");
            std::process::exit(1);
        });
        let mut cfg = cli.apply(toml_cfg);
        // A placement error is reported by the check below.
        let _ = cfg.resolve_slots();
        if let Some(line) = cfg.old_keys_warning() {
            eprintln!("{line}");
        }
        std::process::exit(crate::validate_config::report(&cli.config, &cfg));
    }

    let mut cfg = match cli.tui {
        // The builder applies the command line to the file it opens; a quit ends the process here.
        true => tui_config(&cli),
        false => cli.apply(MachineConfig::load_toml(&cli.config)),
    };
    if let Err(e) = cfg.resolve_slots() {
        eprintln!("Configuration error: {e}");
        std::process::exit(1);
    }
    if let Some(line) = cfg.old_keys_warning().filter(|_| !cli.config_show && cli.config_dump.is_none()) {
        eprintln!("{line}");
    }
    if let Some(all) = &cli.env {
        cfg.debug.apply_env();
        cfg.jitv2.apply_env();
        print!("{}", iris_env::listing(all.is_some()));
        std::process::exit(0);
    }
    if cli.list_slots {
        anstream::print!("{}", crate::tree::render(&cfg, crate::tree::Look::stdout(), false).expect("resolve_slots checked every slot"));
        std::process::exit(0);
    }
    if cli.config_show || cli.config_dump.is_some() {
        let done = match &cli.config_dump {
            Some(path) => cfg.dump_to(path),
            None => cfg.to_toml(Dump::Minimal).map(|text| print!("{text}")),
        };
        if let Err(e) = &done {
            eprintln!("iris: {e}");
        }
        std::process::exit(i32::from(done.is_err()));
    }
    let scale = cfg.scale;
    if let Err(e) = cfg.validate() {
        eprintln!("Configuration error: {}", e);
        std::process::exit(1);
    }
    (cfg, scale)
}

/// The config `iris --tui` builds, or the process ends: on a quit, or when the build has no builder.
fn tui_config(cli: &Cli) -> MachineConfig {
    #[cfg(feature = "tui")]
    match crate::tui::run(cli) {
        Ok(Some(cfg)) => return cfg,
        Ok(None) => std::process::exit(0),
        Err(e) => {
            eprintln!("iris: --tui: {e}");
            std::process::exit(1);
        }
    }
    #[cfg(not(feature = "tui"))]
    {
        let _ = cli;
        eprintln!("iris: --tui needs a build with the tui feature");
        std::process::exit(1);
    }
}

/// Parse a CIDR string like "192.168.5.0/24" and return
/// `(gateway_ip, client_ip, netmask)` where gateway=host .1, client=host .2.
///
/// Returns an error string on invalid input.
pub fn parse_nat_subnet(cidr: &str) -> Result<(std::net::Ipv4Addr, std::net::Ipv4Addr, std::net::Ipv4Addr), String> {
    let (addr_str, prefix_str) = cidr.split_once('/').ok_or("expected format IP/PREFIX (e.g. 192.168.5.0/24)")?;
    let base: std::net::Ipv4Addr = addr_str.parse().map_err(|_| format!("invalid IPv4 address \"{}\"", addr_str))?;
    let prefix: u8 = prefix_str.parse().map_err(|_| format!("invalid prefix length \"{}\"", prefix_str))?;
    if prefix > 30 {
        return Err(format!("prefix /{} is too small (minimum /30)", prefix));
    }
    let mask = if prefix == 0 { 0u32 } else { !0u32 << (32 - prefix) };
    let network = u32::from(base) & mask;
    if u32::from(base) != network {
        return Err(format!("address {} is not the network address for /{} (did you mean {}.0/{}?)",
            base, prefix,
            std::net::Ipv4Addr::from(network & 0xFFFFFF00),
            prefix));
    }
    let netmask = std::net::Ipv4Addr::from(mask);
    let gateway_ip = std::net::Ipv4Addr::from(network + 1);
    let client_ip  = std::net::Ipv4Addr::from(network + 2);
    Ok((gateway_ip, client_ip, netmask))
}

#[cfg(test)]
mod export_tests {
    use super::*;

    #[test]
    fn toml_export_roundtrips() {
        let mut cfg = MachineConfig::default();
        cfg.set_disk(4, ScsiDeviceConfig {
            path: "/abs/cd.chd".into(), cdrom: true, ..Default::default()
        });
        let s = toml::to_string_pretty(&cfg).expect("serialize");
        let back: MachineConfig = toml::from_str(&s).expect("deserialize");
        assert_eq!(back.devices.len(), cfg.devices.len());
        assert_eq!(back.disk(1).unwrap().path, cfg.disk(1).unwrap().path);
        assert_eq!(back.disk(4).unwrap().cdrom, true);
        println!("--- exported toml ---\n{s}");
    }

    #[test]
    fn newport_resident_wgpu_raster_requires_the_feature_and_direct_renderer() {
        let mut cfg = MachineConfig::default();
        cfg.graphics.raster = RasterUnit::Wgpu;
        cfg.renderer = UiRenderer::Gl;
        let error = cfg.validate().unwrap_err();
        if cfg!(feature = "wgpu") {
            assert!(error.contains("renderer = \"wgpu\""), "{error}");
        } else {
            assert!(error.contains("wgpu feature"), "{error}");
        }
        cfg.renderer = UiRenderer::Wgpu;
        if cfg!(feature = "wgpu") {
            cfg.validate().expect("direct Newport wgpu selection");
        } else {
            assert!(cfg.validate().unwrap_err().contains("wgpu feature"));
        }
    }

    #[test]
    fn newport_readback_mode_is_explicit_in_toml_and_cli() {
        let toml_cfg: MachineConfig = toml::from_str(
            "[graphics]\nraster = \"wgpu\"\ngpu_present = \"readback\"\n",
        ).unwrap();
        assert_eq!(toml_cfg.graphics.wgpu_present(), WgpuPresent::Readback);
        if cfg!(feature = "wgpu") {
            toml_cfg.validate().expect("explicit readback compatibility");
        } else {
            assert!(toml_cfg.validate().unwrap_err().contains("wgpu feature"));
        }

        let cli = Cli::try_parse_from([
            "iris", "--raster", "wgpu", "--newport-mode", "direct", "--renderer", "wgpu",
        ]).unwrap();
        let cfg = cli.apply(MachineConfig::default());
        assert_eq!(cfg.graphics.wgpu_present(), WgpuPresent::Direct);
        if cfg!(feature = "wgpu") {
            cfg.validate().expect("direct CLI selection");
        } else {
            assert!(cfg.validate().unwrap_err().contains("wgpu feature"));
        }
    }

    #[test]
    fn syphon_is_a_camera_and_an_output() {
        let toml = |s: &str| MachineConfig::from_toml_str(s).map_err(|e| e.to_string());
        let camera = |b: &str| toml(&format!("[machine]\nprofile = \"indy_ip24\"\n[[devices]]\ntype = \"camera\"\nat = \"video\"\nbackend = \"{b}\"\n"));
        // The Fuel takes one size of memory.
        let banks = |profile: &str| if profile == "fuel_ip34" { "banks = [256, 256]\n" } else { "" };
        let out = |profile: &str, more: &str| toml(&format!("{}[machine]\nprofile = \"{profile}\"\n[graphics]\nsyphon = true\n{more}", banks(profile))).and_then(|c| c.validate().map_err(|e| e.to_string()));
        if !crate::dev::camera::SYPHON {
            assert!(camera("syphon:VDMX/Main").unwrap_err().contains("needs macOS"));
            assert!(out("o2_ip32", "").unwrap_err().contains("needs macOS"));
            return;
        }
        let mut cfg = camera("syphon:VDMX/Main out: 1").unwrap();
        assert_eq!(cfg.vino().source, VinoSource::Syphon("VDMX/Main out: 1".into()));
        // What the settings page does to it keeps the name.
        cfg.set_vino(VinoConfig { standard: VinoStandard::Pal, ..cfg.vino() });
        assert_eq!(cfg.vino().source, VinoSource::Syphon("VDMX/Main out: 1".into()));
        assert!(camera("syphon:/Main").is_err() && camera("syphon:").is_err());

        assert_eq!(out("indy_ip24", ""), Ok(()));
        assert_eq!(out("o2_ip32", ""), Ok(()));
        assert_eq!(out("octane_ip30", ""), Ok(()));
        let v12 = "[[devices]]\ntype = \"vpro\"\nmodel = \"v12\"\n";
        let ir2 = "[[devices]]\ntype = \"kona\"\nmodel = \"ir2\"\n";
        for (profile, board) in [("indigo2_ip22", ""), ("indigo2_ip28", ""), ("fuel_ip34", v12), ("tezro_ip53", v12), ("onyx2_ip27", ir2), ("onyx3000_ip35", "")] {
            assert_eq!(out(profile, board), Ok(()), "{profile}");
        }
        assert!(out("origin200_ip29", "").unwrap_err().contains("no graphics board"));
        // A VPro may draw on the GPU all the same; Newport may not.
        let mut octane = toml("[machine]\nprofile = \"octane_ip30\"\n[graphics]\nraster = \"auto\"\n").unwrap();
        assert!(octane.auto_raster_prefers_gpu());
        octane.graphics.syphon = true;
        assert!(octane.auto_raster_prefers_gpu());
        if cfg!(feature = "wgpu") {
            assert_eq!(out("octane_ip30", "raster = \"wgpu\"\ngpu_present = \"readback\"\n"), Ok(()));
            assert!(out("indy_ip24", "raster = \"wgpu\"\ngpu_present = \"readback\"\n").unwrap_err().contains("Newport"));
        }
    }

    #[test]
    fn gpu_present_is_rejected_when_it_cannot_apply() {
        let mut cfg = MachineConfig::default();
        cfg.graphics.gpu_present = Some(WgpuPresent::Readback);
        let error = cfg.validate().unwrap_err();
        assert!(error.contains("applies only"), "{error}");
        // With the choice left to the front end it is kept for where the
        // GPU is taken, and the machine still builds where it is not.
        cfg.graphics.raster = RasterUnit::Auto;
        cfg.validate_gpu_raster_gate().expect("auto takes gpu_present");
        // A board with no GPU raster.
        cfg.graphics.raster = RasterUnit::Wgpu;
        cfg.set_graphics(Some(crate::devices::BoardConfig::new(GraphicsBoard::Extreme)));
        assert!(cfg.validate_gpu_raster_gate().unwrap_err().contains("applies only"));
    }

    #[test]
    fn the_window_draws_with_wgpu_when_the_build_has_it() {
        let expected = if cfg!(feature = "wgpu") { UiRenderer::Wgpu } else { UiRenderer::Gl };
        assert_eq!(MachineConfig::default().renderer, expected);
        let cfg: MachineConfig = toml::from_str("").unwrap();
        assert_eq!(cfg.renderer, expected);
        MachineConfig::default().validate().expect("the default renderer is valid in this build");
    }

    #[test]
    fn newport_mode_is_still_read_as_gpu_present() {
        let cfg: MachineConfig = toml::from_str("[graphics]
raster = \"wgpu\"
newport_mode = \"readback\"
").unwrap();
        assert_eq!(cfg.graphics.gpu_present, Some(WgpuPresent::Readback));
        let cli = Cli::try_parse_from(["iris", "--newport-mode", "readback"]).unwrap();
        assert_eq!(cli.apply(MachineConfig::default()).graphics.gpu_present, Some(WgpuPresent::Readback));
    }

    #[test]
    fn gpu_raster_gate_leaves_cpu_raster_and_boards_without_one_alone() {
        let mut cfg = MachineConfig::default();
        assert_eq!(cfg.graphics.raster, RasterUnit::Cpu);
        for board in [GraphicsBoard::Newport, GraphicsBoard::SolidImpact, GraphicsBoard::V10] {
            cfg.set_graphics(Some(crate::devices::BoardConfig::new(board)));
            cfg.graphics.gpu_backend = "metal".into();
            assert!(cfg.validate_gpu_raster_gate().is_ok(), "{board:?} on the CPU raster");
        }
        cfg.graphics.raster = RasterUnit::Wgpu;
        cfg.set_graphics(Some(crate::devices::BoardConfig::new(GraphicsBoard::Extreme)));
        assert!(cfg.validate_gpu_raster_gate().is_ok());
    }

    /// Every GPU raster board presents directly with the wgpu renderer, or
    /// reads frames back only when `gpu_present = "readback"` asks.
    #[test]
    fn every_gpu_raster_board_needs_the_wgpu_renderer_or_explicit_readback() {
        for board in [GraphicsBoard::Newport, GraphicsBoard::HighImpact, GraphicsBoard::V12] {
            let mut cfg = MachineConfig::default();
            cfg.set_graphics(Some(crate::devices::BoardConfig::new(board)));
            cfg.graphics.raster = RasterUnit::Wgpu;
            cfg.renderer = UiRenderer::Gl;
            let error = cfg.validate_gpu_raster_gate().unwrap_err();
            if !cfg!(feature = "wgpu") {
                assert!(error.contains("wgpu feature"), "{error}");
                continue;
            }
            assert!(error.contains("requires renderer = \"wgpu\"") && error.contains("gpu_present = \"readback\""), "{board:?}: {error}");
            cfg.graphics.gpu_present = Some(WgpuPresent::Readback);
            assert!(cfg.validate_gpu_raster_gate().is_ok(), "{board:?}: explicit readback");
            cfg.graphics.gpu_present = None;
            cfg.renderer = UiRenderer::Wgpu;
            assert!(cfg.validate_gpu_raster_gate().is_ok(), "{board:?}: direct");
            cfg.renderer = UiRenderer::Gl;
            cfg.headless = true;
            assert!(cfg.validate_gpu_raster_gate().is_ok(), "{board:?}: no window, no frames to read back");
        }
    }

    #[test]
    fn every_gpu_raster_board_rejects_unvalidated_backends() {
        for board in [GraphicsBoard::Newport, GraphicsBoard::MaxImpact, GraphicsBoard::V6] {
            let mut cfg = MachineConfig::default();
            cfg.set_graphics(Some(crate::devices::BoardConfig::new(board)));
            cfg.graphics.raster = RasterUnit::Wgpu;
            cfg.renderer = UiRenderer::Wgpu;
            cfg.graphics.gpu_backend = "gl".into();
            let error = cfg.validate_gpu_raster_gate().unwrap_err();
            if cfg!(feature = "wgpu") {
                assert!(error.contains("only validated Vulkan, D3D12 and Metal"), "{board:?}: {error}");
            } else {
                assert!(error.contains("wgpu feature"), "{error}");
            }
            if cfg!(feature = "wgpu") {
                cfg.graphics.gpu_backend = "metal".into();
                assert!(cfg.validate_gpu_raster_gate().is_ok(), "{board:?} on Metal");
            }
        }
    }

    /// IDs 1 to 15 are slots on the Octane's wide buses, and 1 to 7 on the
    /// narrow Indy; the controller's own ID 0 is no slot anywhere.
    #[test]
    fn scsi_id_limit_is_15_on_the_octane_and_7_elsewhere() {
        let disk = |profile: &str, at: &str| -> MachineConfig {
            MachineConfig::from_toml_str(&format!(
                "banks = [128, 0, 0, 0]\n[machine]\nprofile = \"{profile}\"\n[[devices]]\ntype = \"hdd\"\nat = \"{at}\"\npath = \"d.raw\"\n"
            )).expect("parse")
        };
        disk("octane_ip30", "scsi0/t15").validate().expect("id 15 on controller 0");
        disk("octane_ip30", "scsi1/t15").validate().expect("id 15 on controller 1");
        assert!(disk("octane_ip30", "scsi1/t0").validate().unwrap_err().contains("no slot scsi1/t0"));
        disk("indy_ip24", "scsi0/t7").validate().expect("id 7 on the Indy");
        assert!(disk("indy_ip24", "scsi0/t8").validate().unwrap_err().contains("no slot scsi0/t8"));
    }

    #[test]
    fn octane_graphics_defaults_to_solid_impact() {
        let octane = |t: &str| -> MachineConfig {
            let mut c: MachineConfig =
                toml::from_str(&format!("banks = [128, 0, 0, 0]\n[machine]\nprofile = \"octane_ip30\"\ncpu = \"r10000\"\n{t}"))
                    .expect("parse");
            c.devices.retain(|d| matches!(d.device, DeviceModel::Board(_) | DeviceModel::Empty));
            c
        };
        let cfg = octane("");
        assert_eq!(cfg.graphics_board(), Some(GraphicsBoard::SolidImpact));
        cfg.validate().expect("default Octane");
        let entry = |t: &str, m: &str| format!("[[devices]]\ntype = \"{t}\"\n{}", if m.is_empty() { String::new() } else { format!("model = \"{m}\"\n") });
        for (t, m, b) in [("impact", "solid", Some(GraphicsBoard::SolidImpact)),
                          ("impact", "maximpact", Some(GraphicsBoard::MaxImpact)), ("impact", "high", Some(GraphicsBoard::HighImpact)),
                          ("vpro", "v6", Some(GraphicsBoard::V6)), ("vpro", "v8", Some(GraphicsBoard::V8)),
                          ("vpro", "v10", Some(GraphicsBoard::V10)), ("vpro", "v12", Some(GraphicsBoard::V12))] {
            let cfg = octane(&entry(t, m));
            assert_eq!(cfg.graphics_board(), b, "{t} {m}");
            cfg.validate().expect(t);
        }
        let none = octane("[[devices]]\ntype = \"none\"\nat = \"graphics\"\n");
        assert_eq!(none.graphics_board(), None);
        none.validate().expect("no board");
        for (t, m) in [("express", "xz"), ("express", "extreme"), ("newport", "")] {
            assert!(octane(&entry(t, m)).validate().is_err(), "{t} {m} is not modelled on the Octane");
        }
        let err = MachineConfig::from_toml_str("[octane]\ngraphics = \"maximpact\"").unwrap_err().to_string();
        assert!(err.contains("[[devices]]"), "the retired key names its replacement: {err}");
        // Elsewhere the default stays Newport, and none is the Octane's alone.
        let mut cfg: MachineConfig = toml::from_str("").expect("parse");
        assert_eq!(cfg.graphics_board(), Some(GraphicsBoard::Newport));
        cfg.set_graphics(Some(BoardConfig::new(GraphicsBoard::V12)));
        assert!(cfg.validate().unwrap_err().contains("no free slot"), "no VPro in an Indy");
    }

    #[test]
    fn a_none_away_from_the_graphics_slot_leaves_the_board() {
        let cfg = MachineConfig::from_toml_str("[machine]\nprofile = \"onyx3000_ip35\"\n[[devices]]\ntype = \"none\"\nat = \"xio15/pci0/2\"\n").unwrap();
        assert_eq!(cfg.graphics_board(), Some(GraphicsBoard::Ir3));
    }

    #[test]
    fn write_cache_defaults_on_and_round_trips() {
        let cfg = MachineConfig::from_toml_str(r#"
            [scsi.1]
            path = "a.raw"
            [scsi.2]
            path = "b.raw"
            write_cache = false
        "#).expect("parse");
        assert!(cfg.disk(1).unwrap().write_cache, "the default");
        assert!(!cfg.disk(2).unwrap().write_cache);
        assert!(ScsiDeviceConfig::default().write_cache, "the default in code");
        let s = toml::to_string_pretty(&cfg).expect("serialize");
        let back: MachineConfig = toml::from_str(&s).expect("deserialize");
        assert!(back.disk(1).unwrap().write_cache && !back.disk(2).unwrap().write_cache, "survives export:\n{s}");
        assert!(MachineConfig::from_toml_str("[scsi.1]\nwrite_cache = \"fast\"\n").is_err());
    }

    /// `--device` adds a device, or replaces the file's device of its name.
    #[test]
    fn a_named_command_line_device_replaces_the_files() {
        use clap::Parser;
        let file = MachineConfig::from_toml_str("[[devices]]\ntype = \"hdd\"\nname = \"boot\"\nat = \"scsi0/t1\"\npath = \"a.raw\"\n").unwrap();
        let cfg = Cli::parse_from(["iris", "--device", "boot:hdd@scsi0/t2,path=b.raw", "--device", "cdrom@scsi0/t4"]).apply(file);
        let got: Vec<_> = cfg.devices.iter().filter_map(|d| Some((d.at.clone()?, d.device.scsi()?.path.clone()))).collect();
        assert_eq!(got, [("scsi0/t2".to_string(), "b.raw".to_string()), ("scsi0/t4".to_string(), String::new())]);
    }

    /// `--no-write-cache` turns the cache off for every disk, whatever the file says.
    #[test]
    fn no_write_cache_flag_turns_the_cache_off_for_every_disk() {
        use clap::Parser;
        let mut cfg = MachineConfig::default();
        cfg.set_disk(1, ScsiDeviceConfig { path: "a.raw".into(), ..Default::default() });
        cfg.set_disk(2, ScsiDeviceConfig { path: "b.raw".into(), write_cache: true, ..Default::default() });
        cfg.devices.push(ConfiguredDevice { at: None, ..ConfiguredDevice::new("", DeviceModel::Nvme(NvmeConfig { path: "n.raw".into(), ..Default::default() })) });
        let on = Cli::parse_from(["iris"]).apply(cfg.clone());
        assert!(on.disk(1).unwrap().write_cache && on.disk(2).unwrap().write_cache, "no flag, no change");
        let off = Cli::parse_from(["iris", "--no-write-cache"]).apply(cfg);
        assert!(!off.disk(1).unwrap().write_cache && !off.disk(2).unwrap().write_cache);
        assert!(on.nvmes().next().unwrap().write_cache, "the NVMe default");
        assert!(!off.nvmes().next().unwrap().write_cache, "NVMe too");
    }

    #[test]
    fn nvme_write_cache_defaults_on_and_round_trips() {
        let nvme = |extra: &str| MachineConfig::from_toml_str(&format!("[[devices]]\ntype = \"nvme\"\npath = \"a.raw\"\n{extra}")).expect("parse");
        assert!(nvme("").nvmes().next().unwrap().write_cache, "the default");
        assert!(NvmeConfig::default().write_cache, "the default in code");
        let off = nvme("write_cache = false\n");
        assert!(!off.nvmes().next().unwrap().write_cache);
        let s = toml::to_string_pretty(&off).expect("serialize");
        let back = MachineConfig::from_toml_str(&s).expect("deserialize");
        assert!(!back.nvmes().next().unwrap().write_cache, "survives export:\n{s}");
    }

    /// Two NVMe cards over one image would write over each other.
    #[test]
    fn two_nvme_cards_cannot_share_an_image() {
        let cards = |a: &str, b: &str| MachineConfig::from_toml_str(&format!(
            "[machine]\nprofile = \"octane_ip30\"\n[[devices]]\ntype = \"pci_cage\"\nname = \"cage\"\nat = \"pci_module\"\n\
             [[devices]]\ntype = \"nvme\"\nat = \"cage/pci0/1\"\npath = \"{a}\"\n\
             [[devices]]\ntype = \"nvme\"\nat = \"cage/pci0/2\"\npath = \"{b}\"\n"
        )).unwrap().validate();
        cards("a.raw", "b.raw").expect("two images");
        let e = cards("a.raw", "a.raw").unwrap_err();
        assert!(e.contains("nvme") && e.contains("a.raw"), "{e}");
    }

    #[test]
    fn scsi_kind_daynaport_parses_and_round_trips() {
        let cfg = MachineConfig::from_toml_str(r#"
            [scsi.3]
            kind = "daynaport"
            mac = "00:80:19:aa:bb:cc"
            subnet = "192.168.7.0/24"
        "#).expect("parse");
        let dev = &cfg.disk(3).unwrap();
        assert!(dev.is_daynaport());
        assert!(!dev.is_cdrom());
        cfg.validate().expect("validate");

        let params = dev.daynaport_params(3).expect("params");
        assert_eq!(params.mac, [0x00, 0x80, 0x19, 0xaa, 0xbb, 0xcc]);
        assert_eq!(params.subnet.gateway_ip, Ipv4Addr::new(192, 168, 7, 1));
        assert_eq!(params.subnet.client_ip,  Ipv4Addr::new(192, 168, 7, 2));

        let s = toml::to_string_pretty(&cfg).expect("serialize");
        let back: MachineConfig = toml::from_str(&s).expect("deserialize");
        assert!(back.disk(3).unwrap().is_daynaport(), "kind must survive export:\n{s}");
    }

    /// `cdrom = true` predates `kind`; it must keep working, and a plain disk
    /// must not start serializing a redundant `kind = "disk"`.
    #[test]
    fn cdrom_bool_still_selects_a_cdrom() {
        let cfg = MachineConfig::from_toml_str(r#"
            [scsi.4]
            path = "cd.iso"
            cdrom = true
            [scsi.1]
            path = "disk.raw"
        "#).expect("parse");
        assert!(cfg.disk(4).unwrap().is_cdrom());
        assert_eq!(cfg.disk(1).unwrap().kind(), ScsiKind::Disk);
        let s = toml::to_string_pretty(&cfg).expect("serialize");
        assert!(!s.contains("kind"), "default kind should not be emitted:\n{s}");
    }

    #[test]
    fn daynaport_defaults_to_its_own_subnet_and_a_derived_mac() {
        let cfg = MachineConfig::from_toml_str("[scsi.5]\nkind = \"daynaport\"\n").expect("parse");
        cfg.validate().expect("validate");
        let p = cfg.disk(5).unwrap().daynaport_params(5).expect("params");
        assert_eq!(p.mac, [0x00, 0x80, 0x19, 0x44, 0x50, 5]);
        // Not the driver's own 00:80:19:00:00:NN placeholder, or the acceptance
        // test can't tell a real MAC read from a made-up one.
        assert_ne!(p.mac, [0x00, 0x80, 0x19, 0x00, 0x00, 5]);
        assert_eq!(p.subnet.gateway_ip, Ipv4Addr::new(192, 168, 10, 1));
        assert_ne!(p.subnet.gateway_ip, NatSubnet::default().gateway_ip);
    }

    #[test]
    fn daynaport_rejects_a_subnet_that_collides_with_ec0() {
        let cfg = MachineConfig::from_toml_str(r#"
            nat_subnet = "192.168.10.0/24"
            [scsi.3]
            kind = "daynaport"
        "#).expect("parse");
        let err = cfg.validate().expect_err("subnet collision must be rejected");
        assert!(err.contains("collides"), "{err}");
    }

    #[test]
    fn daynaport_rejects_disk_only_options() {
        let cfg = MachineConfig::from_toml_str(
            "[scsi.3]\nkind = \"daynaport\"\noverlay = true\n").expect("parse");
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn the_test_device_run_config_comes_from_the_command_line_and_is_checked() {
        use crate::dev::testdev::RunConfig;
        let cli = |a: &[&str]| {
            let mut cfg = Cli::parse_from(["iris"].iter().chain(a)).apply(MachineConfig::default());
            cfg.resolve_slots().map(|_| cfg)
        };
        let run = |cfg: &MachineConfig| match &cfg.devices.iter().find(|d| d.device.spec().name == "test_device").unwrap().device {
            DeviceModel::TestDevice(t) => t.run(),
            _ => unreachable!(),
        };
        let cfg = cli(&["--test-device", "--test-device-run-config", "time_pct=10,repeats=3"]).unwrap();
        cfg.validate().expect("a valid run config");
        assert_eq!(run(&cfg), Ok(RunConfig { groups: 0, time_pct: 10, repeats: 3 }));
        assert_eq!(run(&cli(&["--test-device"]).unwrap()), Ok(RunConfig::ALL));
        let bad = cli(&["--test-device", "--test-device-run-config", "repeats=16"]).unwrap_err();
        assert!(bad.contains("run_config"), "{bad}");
        let alone = cli(&["--test-device-run-config", "time_pct=10"]).unwrap_err();
        assert!(alone.contains("needs test_device"), "{alone}");
    }

    #[test]
    fn parse_mac_accepts_both_separators_and_rejects_junk() {
        assert_eq!(parse_mac("00:80:19:12:34:56").unwrap(), [0, 0x80, 0x19, 0x12, 0x34, 0x56]);
        assert_eq!(parse_mac("00-80-19-12-34-56").unwrap(), [0, 0x80, 0x19, 0x12, 0x34, 0x56]);
        assert!(parse_mac("00:80:19:12:34").is_err());
        assert!(parse_mac("zz:80:19:12:34:56").is_err());
        assert!(parse_mac("01:80:19:12:34:56").is_err(), "multicast bit must be rejected");
    }

    #[test]
    fn jit_compile_defaults_to_the_pool() {
        let cfg = MachineConfig::default();
        assert_eq!(cfg.jitv2.compile, JitCompile::Async);
        let parsed: MachineConfig = toml::from_str("").expect("parse");
        assert_eq!(parsed.jitv2.compile, JitCompile::Async);
    }

    #[test]
    fn jitv2_threads_follow_the_guest_and_the_host_unless_set() {
        let parse = |t: &str| MachineConfig::parse_toml(t).expect("parse");
        // The auto size depends on the host, so compare against what this
        // host would choose rather than a fixed number.
        let auto = |guest: usize| auto_jitv2_threads(guest, host_parallelism()).0;
        assert_eq!(parse("").jitv2.threads, auto(1));
        assert_eq!(parse("[machine]\nprofile = \"tezro_ip53\"\ncpus = 2\n").jitv2.threads, auto(2));
        assert_eq!(parse("[machine]\nprofile = \"tezro_ip53\"\n").jitv2.threads, auto(4));
        assert_eq!(parse("[machine]\nprofile = \"tezro_ip53\"\n[jitv2]\nthreads = 1\n").jitv2.threads, 1);

        use clap::Parser;
        let cli = Cli::try_parse_from(["iris", "--machine", "tezro_ip53"]).expect("parse flags");
        assert_eq!(cli.apply(parse("")).jitv2.threads, auto(4), "--machine changes the CPU count");
        let cli = Cli::try_parse_from(["iris", "--machine", "tezro_ip53", "--jitv2-threads", "2"]).expect("parse flags");
        assert_eq!(cli.apply(parse("")).jitv2.threads, 2);
    }

    /// The auto pool size has to fit the host: the pool takes what the
    /// host's usable CPUs leave after the device threads' reserve — but
    /// never nothing, or nothing would ever compile. The guest's own CPU
    /// threads do not come out of the pool's budget: they are the ones
    /// waiting for the compiles, and they keep running the interpreter
    /// while the pool works.
    #[test]
    fn the_auto_pool_size_fits_the_host() {
        // A host with cores to spare beyond the cap: the pool runs at the
        // cap whatever the guest's size — boot is compile-bound, and a
        // small guest idling a large host through it helps no one.
        assert_eq!(auto_jitv2_threads(1, 16).0, AUTO_JITV2_THREADS_MAX);
        assert_eq!(auto_jitv2_threads(2, 16).0, AUTO_JITV2_THREADS_MAX);
        assert_eq!(auto_jitv2_threads(4, 16).0, 4);
        assert_eq!(auto_jitv2_threads(8, 16).0, AUTO_JITV2_THREADS_MAX);
        // A small host (4 logical CPUs, as an i3-4130 has): the guest's
        // CPUs do not come out of the pool's budget, only the device
        // threads' one-CPU reserve does.
        assert_eq!(auto_jitv2_threads(2, 4).0, 2);
        assert_eq!(auto_jitv2_threads(4, 4).0, 3);
        // Two logical CPUs: one CPU for the device threads, one for the
        // pool.
        assert_eq!(auto_jitv2_threads(2, 2).0, 1);
        assert_eq!(auto_jitv2_threads(1, 2).0, 1);
        // Never zero: a pool with no workers would compile nothing and the
        // guest would run the interpreter forever.
        assert_eq!(auto_jitv2_threads(4, 1).0, 1);
        // The reason says where the number came from.
        assert!(auto_jitv2_threads(2, 4).1.contains("one worker per guest CPU"));
        assert!(auto_jitv2_threads(1, 16).1.contains("cores to spare"), "{}", auto_jitv2_threads(1, 16).1);
        assert!(auto_jitv2_threads(4, 4).1.contains("3 of 4 workers"), "{}", auto_jitv2_threads(4, 4).1);
        assert!(auto_jitv2_threads(4, 4).1.contains("device threads"), "{}", auto_jitv2_threads(4, 4).1);
    }

    /// The auto raster size has to fit the host too: the board's own
    /// threads, the guest CPU and the refresh thread are runnable beside
    /// the workers, so a small host sheds one worker (four logical CPUs,
    /// as a desktop i3 has) or all but one (two logical CPUs). An explicit
    /// `[graphics] threads` is never reduced.
    #[test]
    fn the_auto_graphics_size_fits_the_host() {
        assert_eq!(auto_graphics_threads(2, 16), 2);
        assert_eq!(auto_graphics_threads(3, 16), 3);
        assert_eq!(auto_graphics_threads(3, 5), 3);
        assert_eq!(auto_graphics_threads(2, 4), 1);
        assert_eq!(auto_graphics_threads(3, 4), 2);
        assert_eq!(auto_graphics_threads(3, 3), 2);
        assert_eq!(auto_graphics_threads(2, 2), 1);
        assert_eq!(auto_graphics_threads(3, 1), 1);
        assert_eq!(auto_graphics_threads(1, 4), 1);
        assert_eq!(auto_graphics_threads(0, 4), 1);

        let mut cfg = MachineConfig::default();
        cfg.graphics.threads = Some(3);
        assert_eq!(cfg.graphics.threads(2), 3, "an explicit count wins over the auto size");
        assert_eq!(cfg.graphics_threads(), 3);
    }

    /// An explicitly set pool size wins over the auto size, and says so.
    #[test]
    fn an_explicit_pool_size_wins_and_says_so() {
        let parse = |t: &str| MachineConfig::parse_toml(t).expect("parse");
        let cfg = parse("[jitv2]\nthreads = 3\n");
        let (threads, reason) = cfg.jitv2_pool_size();
        assert_eq!(threads, 3);
        assert!(reason.contains("set explicitly"), "{reason}");
        assert!(cfg.jitv2_threads_reason.contains("set explicitly"), "{}", cfg.jitv2_threads_reason);
        // An explicit 0 is not silently clamped away: `validate` still
        // refuses it.
        let mut zero = MachineConfig::default();
        zero.devices.clear();
        zero.jitv2.threads = 0;
        zero.jitv2_threads_set = true;
        assert_eq!(zero.jitv2_pool_size().0, 0, "an explicit 0 must not be clamped");
        let err = zero.validate().unwrap_err();
        assert!(err.contains("jitv2.threads"), "{err}");
    }

    #[test]
    fn jit_compile_reads_from_toml_and_the_command_line() {
        let parsed: MachineConfig =
            toml::from_str("[jitv2]\ncompile = \"sync\"\n").expect("parse");
        assert_eq!(parsed.jitv2.compile, JitCompile::Sync);
        assert!(toml::from_str::<MachineConfig>("[jitv2]\ncompile = \"inline\"\n").is_err());

        use clap::Parser;
        let cli = Cli::try_parse_from(["iris", "--jitv2-compile", "sync"])
            .expect("parse flags");
        assert_eq!(cli.jitv2_compile, Some(JitCompile::Sync));
        assert!(Cli::try_parse_from(["iris", "--jitv2-compile", "never"]).is_err());
    }

    #[test]
    fn jitv2_intrun_defaults_to_every_instruction_and_reads_from_toml_and_the_command_line() {
        let parse = |t: &str| MachineConfig::parse_toml(t).expect("parse");
        assert_eq!(parse("").jitv2.intrun, 1);
        assert_eq!(parse("[jitv2]\nintrun = 8\n").jitv2.intrun, 8);
        assert_eq!(parse("[jitv2]\nintrun = 32\n").jitv2.intrun, MAX_JITV2_INTRUN);

        use clap::Parser;
        let cli = Cli::try_parse_from(["iris", "--jitv2-intrun", "2"]).expect("parse flags");
        assert_eq!(cli.apply(parse("")).jitv2.intrun, 2);
        let cli = Cli::try_parse_from(["iris", "--jitv2-intrun", "1"]).expect("parse flags");
        assert_eq!(cli.apply(parse("[jitv2]\nintrun = 32\n")).jitv2.intrun, 1, "the command line wins over the file");
    }

    #[test]
    fn jitv2_intrun_out_of_range_is_refused_not_clamped() {
        // Like an explicit pool size of 0: the value reaches validate()
        // untouched, and validate refuses it rather than the setter
        // silently clamping a user's saved setting.
        for bad in [0, MAX_JITV2_INTRUN + 1] {
            let mut cfg = MachineConfig::default();
            cfg.devices.clear();
            cfg.jitv2.intrun = bad;
            let err = cfg.validate().unwrap_err();
            assert!(err.contains("jitv2.intrun"), "{err}");
        }
        let mut cfg = MachineConfig::default();
        cfg.devices.clear();
        cfg.jitv2.intrun = 1;
        cfg.validate().expect("intrun 1 (check every instruction) is valid");
    }

    #[test]
    fn jitv2_intrun_serializes_only_when_not_the_default() {
        let mut cfg = MachineConfig::default();
        cfg.devices.clear();
        let text = cfg.to_toml(Dump::Full).expect("write");
        assert!(!text.contains("intrun"), "the default run length stays out of the file:\n{text}");
        cfg.jitv2.intrun = 8;
        let text = cfg.to_toml(Dump::Full).expect("write");
        assert!(text.contains("intrun = 8"), "a non-default run length is written:\n{text}");
        let back = MachineConfig::parse_toml(&text).expect("reparse");
        assert_eq!(back.jitv2.intrun, 8, "and reads back");
        let minimal = cfg.to_toml(Dump::Minimal).expect("write minimal");
        assert!(minimal.contains("intrun = 8"), "minimal dump keeps a non-default too:\n{minimal}");
    }

    /// `[jitv2] intrun` reaches the codegen at machine start, unless the
    /// env var is set (then the env seed wins and the config value is not
    /// applied over it).
    #[test]
    #[cfg(feature = "jitv2")]
    fn jitv2_intrun_applies_to_codegen_unless_the_env_var_is_set() {
        if iris_env::JIT_INTRUN.get().is_some() {
            return; // the env seed owns the knob in this process
        }
        let mut cfg = MachineConfig::default();
        cfg.jitv2.intrun = 3;
        cfg.jitv2.apply_env();
        assert_eq!(crate::cpu::jitv2::codegen::Codegen::interrupt_run(), 3);
        // Restore the process default for other tests in this binary.
        crate::cpu::jitv2::codegen::Codegen::set_interrupt_run(DEFAULT_JITV2_INTRUN);
    }

    /// The config defaults are copies of iris-cpu's: the two crates cannot
    /// share one constant (iris-cpu sits below the config), so pin the
    /// agreement here under the feature that builds both.
    #[test]
    #[cfg(feature = "jitv2")]
    fn jitv2_intrun_constants_agree_with_codegen() {
        assert_eq!(DEFAULT_JITV2_INTRUN, crate::cpu::jitv2::codegen::DEFAULT_INTERRUPT_RUN);
        assert_eq!(MAX_JITV2_INTRUN, crate::cpu::jitv2::codegen::MAX_INTERRUPT_RUN);
    }

    #[test]
    #[cfg(not(feature = "lightning"))]
    fn sync_compile_needs_one_cpu() {
        let mut cfg = MachineConfig::default();
        cfg.jitv2.compile = JitCompile::Sync;
        cfg.validate().expect("sync compile on the default machine");
        cfg.machine.profile = MachineProfile::OctaneIp30;
        cfg.machine.cpu = Some("r10000".into());
        cfg.machine.cpus = Some(2);
        assert!(cfg.validate().unwrap_err().contains("one CPU"));
    }

    #[test]
    fn indy_ip24_profile_validates_and_is_guinness() {
        let mut cfg = MachineConfig::default();
        cfg.machine.profile = MachineProfile::IndyIp24;
        cfg.validate().expect("indy_ip24 should validate");
        assert!(cfg.machine.profile.guinness());
    }

    #[test]
    fn indigo2_profile_validates_and_is_fullhouse() {
        let mut cfg = MachineConfig::default();
        cfg.machine.profile = MachineProfile::Indigo2Ip22;
        cfg.validate().expect("indigo2_ip22 should validate on default build");
        assert!(!cfg.machine.profile.guinness());
    }

    #[test]
    fn two_512_mb_banks_require_ip28() {
        let mut cfg = MachineConfig::default();
        cfg.banks = banks_from4([512, 512, 0, 0]);
        for profile in [MachineProfile::IndyIp24, MachineProfile::Indigo2Ip22] {
            cfg.machine.profile = profile;
            assert!(cfg.validate().unwrap_err().contains("512 MB needs the IP28"));
        }
        cfg.machine.profile = MachineProfile::Indigo2Ip28;
        cfg.machine.cpu = Some("r10000".into());
        cfg.validate().expect("IP28 accepts two 512 MB banks");
    }

    #[test]
    fn a_256_mb_bank_is_an_ip28_bank() {
        let mut cfg = MachineConfig::default();
        cfg.machine.profile = MachineProfile::Indigo2Ip22;
        cfg.banks = banks_from4([256, 128, 0, 0]);
        let err = cfg.validate().expect_err("the IP22 MC cannot express a 256 MB bank");
        assert!(err.contains("256 MB"), "{err}");
        {
            cfg.machine.profile = MachineProfile::Indigo2Ip28;
            cfg.machine.cpu = Some("r10000".into());
            cfg.validate().expect("the IP28 MC can");
        }
    }

    /// The O2 has two SCSI controllers like the Indigo2, scsi0 internal and
    /// scsi1 external. Its Ethernet is built in, so a DaynaPort is refused.
    #[test]
    fn o2_has_two_scsi_controllers_and_no_daynaport() {
        let mut cfg = MachineConfig::default();
        cfg.machine.profile = MachineProfile::O2Ip32;
        cfg.machine.cpu = Some("r10000".into());
        cfg.set_disk(scsi_slot(1, 2), ScsiDeviceConfig { path: "external.raw".into(), ..Default::default() });
        cfg.validate().expect("the O2 has two SCSI controllers");
        cfg.machine.profile = MachineProfile::IndyIp24;
        cfg.machine.cpu = None;
        assert!(cfg.validate().unwrap_err().contains("has no slot scsi1/t2"), "the Indy has one");
        cfg.machine.profile = MachineProfile::O2Ip32;
        cfg.machine.cpu = Some("r10000".into());
        cfg.set_disk(3, ScsiDeviceConfig { kind_field: ScsiKind::Daynaport, ..Default::default() });
        assert!(cfg.validate().unwrap_err().contains("daynaport"));
    }

    /// A `stream:` backend needs a parseable peer, on every machine.
    #[test]
    fn stream_mode_needs_a_peer() {
        for profile in [MachineProfile::default(), MachineProfile::O2Ip32, MachineProfile::OctaneIp30] {
            let mut cfg = MachineConfig::default();
            cfg.machine.profile = profile;
            if profile != MachineProfile::default() { cfg.set_cpu(profile.cpus()[0]); }
            cfg.set_net(NetMode::Stream, None);
            assert!(cfg.validate().unwrap_err().contains("backend stream:"), "{profile:?}");
            for bad in ["tcp:nope", "udp:127.0.0.1:7000"] {
                cfg.set_net(NetMode::Stream, Some(bad));
                assert!(cfg.validate().unwrap_err().contains("backend stream:"), "{profile:?}");
            }
            cfg.set_net(NetMode::Stream, Some("tcp:127.0.0.1:7000"));
            cfg.validate().unwrap_or_else(|e| panic!("{profile:?}: {e}"));
        }
        let mut cfg = MachineConfig::from_toml_str("[[devices]]\ntype = \"net\"\nat = \"ethernet\"\nbackend = \"stream:tcp:127.0.0.1:7000\"\n[scsi.4]\nkind = \"daynaport\"").unwrap();
        assert!(cfg.validate().unwrap_err().contains("cannot join a stream segment"));
        cfg.devices.retain(|d| d.device.scsi().is_none());
        assert_eq!(cfg.network().stream.as_deref(), Some("tcp:127.0.0.1:7000"));
    }

    /// `banks` reads one to eight entries and pads; it writes four or more
    /// with no trailing zeros past the fourth; banks a machine does not have
    /// must be 0; the O2 takes DIMM kits, largest first, and nothing else.
    #[test]
    fn banks_have_eight_slots_and_four_users() {
        let cfg: MachineConfig = toml::from_str("banks = [64, 64]").expect("short list pads");
        assert_eq!(cfg.banks, banks_from4([64, 64, 0, 0]));
        let s = toml::to_string(&MachineConfig::default()).expect("serialize");
        assert!(s.contains("banks = [128, 128, 0, 0]"), "four entries, no more:\n{s}");
        assert!(toml::from_str::<MachineConfig>("banks = [8, 8, 8, 8, 8, 8, 8, 8, 8]").is_err(), "nine is too many");

        let mut cfg = MachineConfig::default();
        cfg.banks[4] = 8;
        assert!(cfg.validate().unwrap_err().contains("has 4 memory banks"));

        let mut o2 = MachineConfig::default();
        o2.machine.profile = MachineProfile::O2Ip32;
        o2.machine.cpu = Some("r10000".into());
        o2.validate().expect("two 128 MB kits are an O2's 256 MB");
        o2.banks = banks_from4([256, 256, 256, 256]);
        o2.validate().expect("1 GB");
        assert_eq!(o2.o2_kits(), vec![256, 256, 256, 256]);
        o2.banks = banks_from4([8, 0, 0, 0]);
        assert!(o2.validate().unwrap_err().contains("no 8 MB kit"));
        o2.banks = banks_from4([128, 0, 128, 0]);
        assert!(o2.validate().unwrap_err().contains("pair B is empty"));
        o2.banks = banks_from4([64, 128, 0, 0]);
        assert!(o2.validate().unwrap_err().contains("largest kit goes in pair A"));
        o2.banks = default_banks();
        o2.set_net(NetMode::Pcap, None);
        o2.validate().expect("a bridged O2");
        o2.set_net(NetMode::Off, None);
        o2.validate().expect("an unplugged O2");
        let mut indy = MachineConfig::default();
        indy.set_net(NetMode::Off, None);
        assert!(indy.validate().unwrap_err().contains("always have their Ethernet"));
    }

    /// `try_load` returns a parse error, with the Windows backslash hint where
    /// it applies, instead of exiting; a file that is not there is the
    /// defaults.
    #[test]
    fn try_load_reports_parse_errors_and_tolerates_a_missing_file() {
        let dir = std::env::temp_dir().join(format!("iris-try-load-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("bad.toml");
        std::fs::write(&path, "pcap_interface = \"\\Device\\NPF_{X}\"\n").unwrap();
        let e = MachineConfig::try_load(path.to_str().unwrap()).unwrap_err();
        assert!(e.starts_with("failed to parse ") && e.contains("hint: backslashes"), "{e}");
        std::fs::write(&path, "scale =\n").unwrap();
        assert!(!MachineConfig::try_load(path.to_str().unwrap()).unwrap_err().contains("hint"));
        std::fs::write(&path, "scale = 2\n").unwrap();
        assert_eq!(MachineConfig::try_load(path.to_str().unwrap()).unwrap().scale, 2);
        assert_eq!(MachineConfig::try_load(dir.join("absent.toml").to_str().unwrap()).unwrap().scale, MachineConfig::default().scale);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `--machine` picks the profile, ahead of the config file's and of the
    /// options after it; `--ip22` is the same as `--machine indigo2_ip22`; a
    /// name that is not a profile lists the valid ones; `help` lists them with
    /// what each is.
    #[test]
    fn machine_picks_the_profile() {
        let apply = |args: &[&str]| {
            let mut a = vec!["iris"];
            a.extend_from_slice(args);
            Cli::parse_from(a).apply(toml::from_str("[machine]\nprofile = \"o2_ip32\"\ncpu = \"r10000\"").unwrap())
        };
        assert_eq!(apply(&[]).machine.profile, MachineProfile::O2Ip32);
        assert_eq!(apply(&["--machine", "octane_ip30"]).machine.profile, MachineProfile::OctaneIp30);
        assert_eq!(apply(&["--ip22"]).machine.profile, MachineProfile::Indigo2Ip22);
        assert!(Cli::try_parse_from(["iris", "--ip22", "--machine", "o2_ip32"]).is_err());
        let e = MachineProfile::from_name("vax").unwrap_err();
        assert_eq!(e, "unknown machine \"vax\" (valid: indy_ip24, indigo2_ip22, indigo2_ip28, o2_ip32, octane_ip30, origin200_ip29, origin2000_ip27, onyx2_ip27, fuel_ip34, tezro_ip53, origin3200_ip35, onyx3000_ip35)");
        let list = MachineProfile::list();
        assert_eq!(list.lines().count(), MachineProfile::EVERY.len());
        assert!(list.starts_with("indy_ip24     SGI Indy (IP24)\n"), "{list}");
        // Every name is what a config file calls the profile, and every
        // variant is listed (a new one breaks the match).
        for p in MachineProfile::EVERY {
            match p {
                MachineProfile::IndyIp24 | MachineProfile::Indigo2Ip22 | MachineProfile::Indigo2Ip28
                | MachineProfile::O2Ip32 | MachineProfile::OctaneIp30 | MachineProfile::Origin200Ip29 | MachineProfile::Origin2000Ip27 | MachineProfile::Onyx2Ip27 | MachineProfile::FuelIp34
                | MachineProfile::TezroIp53 | MachineProfile::Origin3200Ip35 | MachineProfile::Onyx3000Ip35 => {}
            }
            let cfg: MachineConfig = toml::from_str(&format!("[machine]\nprofile = \"{}\"", p.name())).unwrap();
            assert_eq!(cfg.machine.profile, p);
            assert_eq!(MachineProfile::from_name(p.name()), Ok(p));
        }
    }

    fn ip27_config(profile: &str, tables: &str) -> MachineConfig {
        MachineConfig::from_toml_str(&format!("[machine]\nprofile = \"{profile}\"\n{tables}")).unwrap()
    }

    /// `[machine]` holds what a machine has beyond the shared keys; `c_bricks` is `nodes`. A file
    /// written from the loaded config says the same there and has no table named for the machine.
    #[test]
    fn the_machine_section_holds_each_machines_own_keys() {
        let load = |text: &str| MachineConfig::from_toml_str(text).map_err(|e| e.to_string());
        let onyx = load("[machine]\nprofile = \"onyx3000_ip35\"\nc_bricks = 2\nflash = \"f\"\nconsole = \"serial2\"\nbrick_serial = \"S\"\n").unwrap();
        assert_eq!((onyx.c_bricks(), onyx.node_boards()), (2, 2));
        assert_eq!(onyx.onyx3000.flash.as_deref(), Some("f"));
        assert_eq!(onyx.machine.console.as_deref(), Some("serial2"), "a port name, kept in [machine]");
        assert_eq!(onyx.machine.nodes, None, "moved to the machine's section");
        let text = toml::to_string_pretty(&onyx.for_writing()).unwrap();
        assert!(text.contains("nodes = 2") && text.contains("console = \"serial2\"") && !text.contains("[onyx3000]"), "{text}");
        let back = load(&text).unwrap();
        assert_eq!((back.c_bricks(), back.onyx3000.brick_serial.as_deref()), (2, Some("S")));

        let onyx2 = load("[machine]\nprofile = \"onyx2_ip27\"\nnodes = 2\nio_prom = \"io6prom.img\"\n").unwrap();
        assert_eq!((onyx2.node_boards(), onyx2.onyx2.io_prom.as_deref()), (2, Some("io6prom.img")));
        let fuel = load("[machine]\nprofile = \"fuel_ip34\"\nps2_input = false\nusb_input = true\n").unwrap();
        assert!(!fuel.fuel.ps2_input && fuel.fuel.usb_input);
        let o2 = load("[machine]\nprofile = \"o2_ip32\"\nmouse = false\n").unwrap();
        assert!(!o2.o2.mouse);
        assert!(load("[machine]\nprofile = \"o2_ip32\"\ncontrol_port = 7000\n").unwrap_err().contains("control_port"));
        assert!(load("[o2]\ncontrol_port = 7000\n").unwrap_err().contains("control_port"));

        // The machine's older table still loads, and a `[machine]` key wins over it.
        let old = load("[machine]\nprofile = \"origin3200_ip35\"\n[origin3200]\nc_bricks = 2\nflash = \"old\"\n").unwrap();
        assert_eq!((old.c_bricks(), old.origin3200.flash.as_deref()), (2, Some("old")));
        let both = load("[machine]\nprofile = \"origin3200_ip35\"\nnodes = 1\n[origin3200]\nc_bricks = 2\n").unwrap();
        assert_eq!(both.c_bricks(), 1);

        // A key the machine does not have, a second node board on a machine of one.
        assert!(load("[machine]\nprofile = \"indy_ip24\"\nflash = \"f\"\n").unwrap_err().contains("machine.flash is not a key"));
        assert!(load("[machine]\nprofile = \"tezro_ip53\"\nnodes = 2\n").unwrap_err().contains("one node board"));
        load("[machine]\nprofile = \"tezro_ip53\"\nnodes = 1\n").unwrap();
    }

    #[test]
    fn a_second_newport_goes_beside_any_board_on_an_indigo2_only() {
        use MachineProfile::*;
        let xz = Some(GraphicsBoard::Xz);
        assert!(Indigo2Ip22.second_newport_beside(xz) && Indigo2Ip28.second_newport_beside(Some(GraphicsBoard::SolidImpact)));
        assert!(IndyIp24.second_newport_beside(Some(GraphicsBoard::Newport)) && !IndyIp24.second_newport_beside(xz));
        assert!(!OctaneIp30.second_newport_beside(Some(GraphicsBoard::Newport)));
    }

    #[test]
    fn a_boards_at_places_it() {
        let load = |profile: &str, machine: &str, rest: &str| {
            let mut cfg = MachineConfig::from_toml_str(&format!("[machine]\nprofile = \"{profile}\"\n{machine}\n{rest}")).unwrap();
            cfg.resolve_slots().and_then(|_| cfg.validate()).map(|_| cfg)
        };
        let board = |ty: &str, model: &str, at: &str| format!("[[devices]]\ntype = \"{ty}\"\nmodel = \"{model}\"\nat = \"{at}\"\n");
        let none = "[[devices]]\ntype = \"none\"\nat = \"graphics\"\n";
        let onyx = |nodes: u8, rest: String| load("onyx3000_ip35", &format!("nodes = {nodes}"), &rest);
        onyx(2, board("vpro", "v12", "node1/xio12") + none).unwrap();
        assert!(onyx(2, board("vpro", "v12", "xio11")).unwrap_err().contains("xio11 does not take the vpro v12"), "the I-brick's port B takes a pipe");
        let one = onyx(1, "[[devices]]\ntype = \"vpro\"\nmodel = \"v12\"\n".into()).unwrap_err();
        assert!(one.contains("no free slot for a graphics board") && one.contains("machine.nodes = 2"), "{one}");
        onyx(2, board("kona", "ir3", "node1/xio8") + none).unwrap();
        assert!(onyx(1, board("kona", "ir3", "node1/xio11") + none).unwrap_err().contains("has no slot node1/xio11"), "the second C-brick is not there");
        assert!(onyx(1, board("vpro", "v12", "xio8")).unwrap_err().contains("has no slot xio8"), "the I-brick's pipe port is B");
        assert!(onyx(2, board("vpro", "v12", "node1/xio10")).unwrap_err().contains("has no slot node1/xio10"), "10 is the host");
        assert!(onyx(2, board("vpro", "v12", "node1/xio12")).unwrap_err().contains("builds one graphics board"), "beside the default pipe");
        let v12 = onyx(2, "[[devices]]\ntype = \"vpro\"\nmodel = \"v12\"\n".into()).unwrap();
        assert_eq!(DevicePlacement::new(&v12).unwrap().graphics().unwrap().to_string(), "node1/xio8", "a V12 with no slot takes the V-brick");
        let tezro = |rest: String| load("tezro_ip53", "", &rest);
        tezro(board("vpro", "v12", "xio13")).unwrap();
        assert!(tezro(board("vpro", "v12", "xio11")).unwrap_err().contains("has no slot xio11"), "11 is the second PIC");
        assert_eq!(DevicePlacement::new(&tezro(board("vpro", "v12", "xio13")).unwrap()).unwrap().graphics().unwrap().to_string(), "xio13");
        assert_eq!(DevicePlacement::new(&tezro("[[devices]]\ntype = \"vpro\"\nmodel = \"v12\"\n".into()).unwrap()).unwrap().graphics().unwrap().to_string(), "xio12");
        let two = board("vpro", "v12", "xio13") + "[[devices]]\ntype = \"vpro\"\nmodel = \"v12\"\n";
        tezro(two).unwrap();
        let one = |rest: String| load("tezro_ip53", "cpus = 1", &rest);
        one(board("vpro", "v12", "xio12")).unwrap();
        assert!(one(board("vpro", "v12", "xio13")).unwrap_err().contains("one-processor Tezro has one XIO slot"), "refused by validate, not at Start");
        assert!(tezro(board("vpro", "v12", "xio8")).unwrap_err().contains("has no slot xio8"), "the interface board has two XIO slots");
        tezro(none.into()).unwrap();
        let o2 = |rest: &str| load("o2_ip32", "", rest).unwrap_err();
        assert!(o2("[[devices]]\ntype = \"vpro\"\nmodel = \"v12\"\n").contains("no free slot for a graphics board"));
        assert!(o2(&board("vpro", "v12", "graphics")).contains("no free slot for a graphics board on gbe"), "the built-in display takes nothing");
    }

    /// The graphics board is a placed device, so it holds its port: an Octane's default
    /// board is at xio12 and a machine with no board, or no slot for one, lists none.
    /// `workstation::build` settles the legacy card flags, as the GUI never runs `load_config`: two flags for
    /// one GIO slot clash only if the build resolved them.
    #[test]
    fn a_built_machine_resolves_the_legacy_card_flags() {
        let cfg = MachineConfig::from_toml_str("test_device = true\n[machine]\nprofile = \"indy_ip24\"\n[ultra64]\nenabled = true\n").unwrap();
        let e = crate::workstation::build(cfg).err().expect("the flags clash in gio0");
        assert!(e.contains("gio0 is taken by the ultra64"), "{e}");
    }

    /// The machines that cannot build a Fibre Channel adapter refuse one in `validate`.
    #[test]
    fn a_fibre_channel_card_is_refused_where_the_machine_cannot_build_it() {
        for profile in ["o2_ip32", "origin3200_ip35", "onyx3000_ip35"] {
            let mut cfg = MachineConfig::from_toml_str(&format!("[machine]\nprofile = \"{profile}\"\n[[devices]]\ntype = \"qla2200\"\n")).unwrap();
            let e = cfg.resolve_slots().and_then(|_| cfg.validate()).err().unwrap_or_default();
            assert!(e.contains("Fibre Channel"), "{profile}: {e}");
        }
    }

    #[test]
    fn a_second_head_is_a_second_newport_or_a_board_beside_the_main_one() {
        let octane = |extra: &str| MachineConfig::from_toml_str(&format!("[machine]\nprofile = \"octane_ip30\"\n{extra}")).unwrap();
        let vpro = |at: &str| format!("[[devices]]\ntype = \"vpro\"\nmodel = \"v12\"\n{at}");
        assert!(!octane("").has_second_head());
        assert!(!octane(&vpro("")).has_second_head(), "the main board, named without a slot");
        assert!(!octane(&vpro("at = \"slot_ab\"\n")).has_second_head(), "the main board, named by its slot");
        assert!(octane(&vpro("at = \"slot_cd\"\n")).has_second_head());
        let impact = |at: &str| format!("[[devices]]\ntype = \"impact\"\nmodel = \"solid\"\nat = \"{at}\"\n");
        assert!(!octane(&impact("slot_a")).has_second_head(), "an IMPACT in slot A is the main board");
        assert!(octane(&impact("slot_b")).has_second_head(), "a Solid IMPACT in slot B is a second");
        assert!(!octane(&vpro("at = \"slot_a\"\n")).has_second_head(), "a VPro in slot A takes the IMPACT's place");
        assert!(octane(&format!("{}{}", impact("slot_a"), vpro("at = \"slot_ab\"\n"))).has_second_head(), "an IMPACT with a VPro");
        let mut indy = MachineConfig::default();
        assert!(!indy.has_second_head());
        indy.set_dual_head(true);
        assert!(indy.has_second_head());
        // The second head sits beside the Indy's own Newport, which is still placed (by default) and still the main board.
        let placed = DevicePlacement::new(&indy).unwrap();
        assert_eq!(placed.board().map(|b| b.model), Some(GraphicsBoard::Newport), "the Indy keeps its own board");
        assert_eq!(placed.graphics().map(|at| at.to_string()).as_deref(), Some("gfx"));
        assert_eq!(placed.heads().count(), 1);
        assert_eq!(indy.graphics_board(), Some(GraphicsBoard::Newport));
        // Changing the main board leaves the second head where it is.
        indy.set_graphics(Some(crate::devices::BoardConfig::new(GraphicsBoard::Newport)));
        assert!(indy.dual_head());
    }

    #[test]
    fn the_graphics_board_is_a_placed_device() {
        let at = |profile: &str, rest: &str| -> Vec<String> {
            let mut cfg = MachineConfig::from_toml_str(&format!("[machine]\nprofile = \"{profile}\"\n{rest}")).unwrap();
            cfg.devices.retain(|d| matches!(d.device, DeviceModel::Board(_) | DeviceModel::Empty));
            DevicePlacement::new(&cfg).unwrap().graphics().map(|at| at.to_string()).into_iter().collect()
        };
        assert_eq!(at("octane_ip30", ""), ["xio12"]);
        assert_eq!(at("indy_ip24", ""), ["gfx"]);
        assert_eq!(at("onyx2_ip27", "[[devices]]\ntype = \"kona\"\nmodel = \"ir2\"\n"), ["xio8"]);
        assert_eq!(at("fuel_ip34", "[[devices]]\ntype = \"vpro\"\nmodel = \"v12\"\n"), ["xio13"]);
        for none in [at("octane_ip30", "[[devices]]\ntype = \"none\"\nat = \"graphics\"\n"), at("fuel_ip34", ""), at("o2_ip32", "")] {
            assert!(none.is_empty());
        }
        let mut cfg = MachineConfig::from_toml_str("[machine]\nprofile = \"octane_ip30\"\n").unwrap();
        cfg.devices.clear();
        let listing = crate::tree::render(&cfg, crate::tree::Look::PLAIN, false).unwrap();
        assert!(listing.lines().any(|l| l.contains("xio12 ") && l.contains("impact solid") && l.contains("default")), "{listing}");
        let mut none = cfg.clone();
        none.set_graphics(None);
        let listing = crate::tree::render(&none, crate::tree::Look::PLAIN, false).unwrap();
        assert!(listing.lines().any(|l| l.contains("xio12 ") && l.contains(" none ")), "{listing}");
        let indy = crate::tree::render(&MachineConfig::from_toml_str("").unwrap(), crate::tree::Look::PLAIN, false).unwrap();
        assert!(indy.contains("newport") && indy.contains("a graphics board (newport)"), "{indy}");
    }

    /// Each IP27 product reads the table named for it, and only that one.
    #[test]
    fn each_ip27_product_reads_its_own_table() {
        for (profile, table) in [("origin200_ip29", "origin200"), ("origin2000_ip27", "origin2000"), ("onyx2_ip27", "onyx2")] {
            let cfg = ip27_config(profile, &format!("[{table}]\nflash = \"f\"\ncontroller_store = \"c\"\n"));
            cfg.validate().unwrap();
            let section = cfg.ip27_section().unwrap();
            assert_eq!((section.flash.as_deref(), section.controller_store.as_deref()), (Some("f"), Some("c")), "{profile}");
            assert_eq!(cfg.machine.profile.table_name(), Some(table));
        }
        assert!(ip27_config("octane_ip30", "").ip27_section().is_none());
    }

    /// A table is written to a saved config only for the product that sets it.
    #[test]
    fn only_the_products_own_ip27_table_is_written() {
        let cfg = ip27_config("onyx2_ip27", "[onyx2]\nnodes = 2\n");
        let text = toml::to_string(&cfg).unwrap();
        assert!(text.contains("[onyx2]") && !text.contains("[origin"), "{text}");
        let back: MachineConfig = toml::from_str(&text).unwrap();
        assert_eq!(back.onyx2.nodes, 2);
        assert!(!toml::to_string(&ip27_config("origin200_ip29", "")).unwrap().contains("[origin"));
    }

    /// The Onyx2 once read `[origin2000]`; a file that still says so is told
    /// what to rename, and so is any other table that is not the profile's.
    #[test]
    fn a_table_for_another_ip27_product_is_refused() {
        let e = ip27_config("onyx2_ip27", "[origin2000]\nnodes = 2\n").validate().unwrap_err();
        assert!(e.contains("[origin2000]") && e.contains("reads [onyx2]") && e.contains("rename"), "{e}");
        let e = ip27_config("origin2000_ip27", "[origin200]\nflash = \"f\"\n").validate().unwrap_err();
        assert!(e.contains("[origin200]") && e.contains("reads [origin2000]"), "{e}");
        let e = ip27_config("origin200_ip29", "[origin2000]\nflash = \"f\"\n").validate().unwrap_err();
        assert!(e.contains("[origin2000]") && e.contains("reads [origin200]"), "{e}");
        let e = ip27_config("octane_ip30", "[onyx2]\nflash = \"f\"\n").validate().unwrap_err();
        assert!(e.contains("[onyx2]") && e.contains("octane_ip30"), "{e}");
    }

    /// Every machine's processors fit the per-CPU tables: a profile's node
    /// board limit times the most nodes a machine has.
    #[test]
    fn every_profile_fits_the_cpu_limit() {
        for p in MachineProfile::ALL {
            let cpus = usize::from(p.max_cpus());
            assert!(cpus <= crate::sn::MAX_NODE_CPUS, "{p:?}");
            assert!(cpus * crate::sn::MAX_NODES <= crate::traits::MAX_CPUS, "{p:?}");
        }
        assert!(usize::from(MachineProfile::OctaneIp30.max_cpus()) <= crate::dev::heart::HEART_CPUS);
    }

    /// The deskside tables take one or two node boards; the refusal names the table.
    #[test]
    fn the_deskside_has_one_or_two_node_boards() {
        for (profile, table) in [("origin2000_ip27", "origin2000"), ("onyx2_ip27", "onyx2")] {
            for nodes in [1, 2] {
                ip27_config(profile, &format!("[{table}]\nnodes = {nodes}\n")).validate().unwrap();
            }
            for nodes in [0, 3] {
                let e = ip27_config(profile, &format!("[{table}]\nnodes = {nodes}\n")).validate().unwrap_err();
                assert!(e.contains(&format!("machine.nodes {nodes} is invalid (valid: 1, 2)")), "{e}");
            }
        }
    }

    /// The three IP27 machines answer `is_ip27` and nothing else does, and a
    /// refusal that names the machine names the one configured.
    #[test]
    fn refusals_name_the_ip27_machine_configured() {
        let ip27_profiles: Vec<_> = MachineProfile::EVERY.into_iter().filter(|p| p.is_ip27()).collect();
        assert_eq!(ip27_profiles, [MachineProfile::Origin200Ip29, MachineProfile::Origin2000Ip27, MachineProfile::Onyx2Ip27]);
        for (profile, product) in [("origin200_ip29", "Origin 200"), ("origin2000_ip27", "Origin 2000"), ("onyx2_ip27", "Onyx2")] {
            let e = ip27_config(profile, "[scsi.4]\nkind = \"daynaport\"\n").validate().unwrap_err();
            assert!(e.contains(&format!("not available on the {product} ")), "{e}");
            let e = ip27_config(profile, "[[devices]]\ntype = \"vpro\"\nmodel = \"v12\"\n").validate().unwrap_err();
            assert!(e.contains(&format!("graphics board on the {product}")), "{e}");
            let e = ip27_config(profile, "[virtio_serial]\nenabled = true\n").resolve_slots().unwrap_err();
            assert!(e.contains(&format!("no free slot for virtio devices on the {product}")), "{e}");
        }
    }

    #[test]
    fn network_off_names_the_machines_that_take_it_and_a_second_controller_the_machine() {
        let mut cfg = ip27_config("indy_ip24", "");
        cfg.set_net(NetMode::Off, None);
        let e = cfg.validate().unwrap_err();
        assert!(e.contains("always have their Ethernet"), "{e}");
        ip27_config("onyx2_ip27", "[[devices]]\ntype = \"none\"\nat = \"ethernet\"\n").validate().unwrap();
        let e = ip27_config("indy_ip24", "[scsi.17]\npath = \"d.raw\"\n").validate().unwrap_err();
        assert!(e.contains("has no slot scsi1/t1"), "{e}");
    }

    #[test]
    fn the_origin_200_has_one_node() {
        let e = ip27_config("origin200_ip29", "[origin200]\nnodes = 2\n").validate().unwrap_err();
        assert!(e.contains("machine.nodes"), "{e}");
        ip27_config("origin200_ip29", "[origin200]\nnodes = 1\n").validate().unwrap();
    }

    #[test]
    fn the_origin_200_has_no_baseio_card_to_attach_an_io_prom() {
        let e = ip27_config("origin200_ip29", "[origin200]\nio_prom = \"io6prom.img\"\n").validate().unwrap_err();
        assert!(e.contains("machine.io_prom"), "{e}");
        for (profile, table) in [("origin2000_ip27", "origin2000"), ("onyx2_ip27", "onyx2")] {
            ip27_config(profile, &format!("[{table}]\nio_prom = \"io6prom.img\"\n")).validate().unwrap();
        }
    }

    /// A profile says which processors and counts it accepts, and `validate()`
    /// and the Octane constructor refuse a bad processor with the same words.
    #[test]
    fn a_profile_says_which_processors_it_accepts() {
        let accepts = |p: MachineProfile, cpu: &str| p.part(Some(cpu)).is_ok();
        assert!(accepts(MachineProfile::OctaneIp30, "r14000") && !accepts(MachineProfile::OctaneIp30, "r5000"));
        assert!(accepts(MachineProfile::IndyIp24, "r5000") && !accepts(MachineProfile::IndyIp24, "r10000"));
        assert!(accepts(MachineProfile::FuelIp34, "r14000") && !accepts(MachineProfile::FuelIp34, "r10000"));
        assert!(accepts(MachineProfile::TezroIp53, "r16000") && !accepts(MachineProfile::TezroIp53, "r14000"));

        // One processor on the workstations, one or two on the Octane and on
        // each Hub node board, one, two or four on the Tezro.
        for p in [MachineProfile::IndyIp24, MachineProfile::Indigo2Ip22, MachineProfile::Indigo2Ip28, MachineProfile::O2Ip32, MachineProfile::OctaneIp30, MachineProfile::Origin200Ip29, MachineProfile::Origin2000Ip27, MachineProfile::Onyx2Ip27, MachineProfile::TezroIp53] {
            for cpus in 0..=4u8 {
                let ok = match p {
                    MachineProfile::OctaneIp30 | MachineProfile::Origin200Ip29 | MachineProfile::Origin2000Ip27 | MachineProfile::Onyx2Ip27 => (1..=2).contains(&cpus),
                    MachineProfile::TezroIp53 => [1, 2, 4].contains(&cpus),
                    _ => cpus == 1,
                };
                assert_eq!(p.accepts_cpus(cpus).is_ok(), ok, "{p:?} with {cpus}");
            }
            if p.max_cpus() == 1 {
                assert_eq!(p.accepts_cpus(2).unwrap_err(), format!("[machine] cpus = 2: the {} has one processor", p.label()));
            }
        }

        let mut octane = MachineConfig::default();
        octane.machine.profile = MachineProfile::OctaneIp30;
        octane.machine.cpu = Some("r10000".into());
        octane.banks = banks_from4([128, 0, 0, 0]);
        octane.machine.cpus = Some(2);
        octane.validate().expect("two processors");
        octane.machine.cpus = Some(3);
        assert!(octane.validate().unwrap_err().contains("1 or 2"));
        // Two node boards of two processors each: the deskside's four.
        let mut deskside = MachineConfig::from_toml_str("[machine]\nprofile = \"origin2000_ip27\"\nnodes = 2\ncpus = 2\n").unwrap();
        deskside.validate().expect("two node boards of two processors");
        deskside.machine.cpus = Some(3);
        assert_eq!(deskside.validate().unwrap_err(), "[machine] cpus = 3: IRIX runs the SGI Origin 2000 (IP27) with 1 or 2 on each node board");
        // Each machine's refusal names that machine.
        assert_eq!(
            MachineProfile::TezroIp53.accepts_cpus(5).unwrap_err(),
            "[machine] cpus = 5: IRIX runs the SGI Tezro (IP53) with 1, 2 or 4"
        );
        octane.machine.cpus = Some(1);
        octane.machine.cpu = Some("r4400".into());
        assert!(octane.validate().unwrap_err().contains("takes [machine] cpu = r10000_195"));

        // The constructor refuses a processor with the words validate() does.
        let mut cfg = MachineConfig::default();
        cfg.machine.profile = MachineProfile::OctaneIp30;
        cfg.machine.cpu = Some("r4400".into());
        let from_validate = cfg.validate().unwrap_err();
        assert_eq!(crate::ip30_machine::OctaneMachine::new(&cfg).err(), Some(from_validate));
    }

    /// `--help` is headed by an expansion of IRIS, as the banner is, and not
    /// by a fixed description of one machine.
    #[test]
    fn help_is_headed_by_the_emulators_name() {
        let help = Cli::command().about(crate::machine::emulator_name()).render_help().to_string();
        let words: Vec<&str> = help.lines().next().unwrap().split_whitespace().collect();
        assert_eq!(words.len(), 4, "{help}");
        assert!(words[0].starts_with('I') && words[2].starts_with('I') && words[3].starts_with('S'), "{words:?}");
        assert_eq!(words[1], "Rust");
        assert!(!help.contains("SGI Indy"));
    }

    /// The Ethernet's host end and MAC are a `net` entry at `ethernet` on every machine. It is read from a file, set by
    /// `--device`, written back only when it says something.
    #[test]
    fn the_ethernet_is_a_net_entry_at_its_port() {
        let slot = |p: MachineProfile| DevicePlacement::lenient(&MachineConfig { machine: MachineSection { profile: p, ..Default::default() }, ..Default::default() }, &[]).port("ethernet").map(|d| d.1.default);
        for p in MachineProfile::EVERY {
            assert_eq!(slot(p), Some(true), "{p:?} has a default entry at its ethernet");
        }
        let mut cfg = MachineConfig::from_toml_str("[[devices]]\ntype = \"net\"\nat = \"hpc3/ethernet\"\nbackend = \"pcap:eth0\"\nmac = \"08:00:69:aa:bb:cc\"\n").unwrap();
        let net = cfg.network();
        assert_eq!((net.mode, net.pcap_interface.as_deref(), net.mac), (NetMode::Pcap, Some("eth0"), [0x08, 0x00, 0x69, 0xaa, 0xbb, 0xcc]));
        cfg.set_net(NetMode::Nat, None);
        assert_eq!(cfg.net_end().mac.as_deref(), Some("08:00:69:aa:bb:cc"), "the MAC stays with the port");
        cfg.set_net_end(NetDevice::default());
        assert!(!toml::to_string_pretty(&cfg.for_writing()).unwrap().contains("\"net\""), "an entry that says nothing is not written");
        let cli = Cli::parse_from(["iris", "--machine", "o2_ip32", "--device", "none@ethernet"]);
        assert_eq!(cli.apply(MachineConfig::default()).network().mode, NetMode::Off);
        let e = MachineConfig::from_toml_str("[[devices]]\ntype = \"net\"\nbackend = \"none\"\n").unwrap_err().to_string();
        assert!(e.contains("type = \"none\""), "{e}");
        let mut unplugged = MachineConfig::default();
        unplugged.set_net_end(NetDevice { backend: "pcap".into(), mac: Some("08:00:69:aa:bb:cc".into()) });
        unplugged.set_net(NetMode::Off, None);
        assert_eq!(unplugged.net_end(), NetDevice::of(NetMode::Off, None, None), "an unplugged port has no entry's MAC");
        assert_eq!(unplugged.network().mac, unplugged.default_station_mac());
        let none = MachineConfig::from_toml_str("[machine]\nprofile = \"octane_ip30\"\n[[devices]]\ntype = \"none\"\nat = \"ethernet\"\n").unwrap();
        assert_eq!(none.network().mode, NetMode::Off);
        let e = MachineConfig::from_toml_str("[[devices]]\ntype = \"net\"\nat = \"scsi0/t4\"\n").unwrap().resolved().unwrap_err();
        assert!(e.contains("does not take a net"), "{e}");
        assert!(MachineConfig::from_toml_str("[[devices]]\ntype = \"net\"\nbackend = \"tap:x\"\n").is_err());
    }

    /// The Indy's camera is a `camera` entry at its `video` input.
    #[test]
    fn the_indys_camera_is_a_camera_entry_at_its_video_input() {
        let indy = MachineConfig::from_toml_str("[[devices]]\ntype = \"camera\"\nat = \"video\"\nbackend = \"webcam:2\"\nstandard = \"pal\"\n").unwrap();
        let v = indy.vino();
        assert_eq!((v.source, v.camera_index, v.standard), (VinoSource::Camera, 2, VinoStandard::Pal));
        assert_eq!(MachineConfig::default().vino().source, VinoSource::Off, "no entry, no camera");
        let mut cfg = MachineConfig::default();
        cfg.set_vino(VinoConfig { source: VinoSource::TestPattern, ..Default::default() });
        assert_eq!(cfg.vino().source, VinoSource::TestPattern);
        cfg.set_vino(VinoConfig::default());
        assert!(cfg.devices.iter().all(|d| d.device.spec().name != "camera"), "Off removes the entry");
        let cli = Cli::parse_from(["iris", "--device", "camera@video,backend=black"]);
        assert_eq!(cli.apply(MachineConfig::default()).vino().source, VinoSource::Black);
        let at = |profile: &str, text: &str| MachineConfig::from_toml_str(&format!("[machine]\nprofile = \"{profile}\"\n{text}")).unwrap().resolved();
        let cam = "[[devices]]\ntype = \"camera\"\nat = \"video\"\n";
        assert!(at("o2_ip32", cam).unwrap_err().contains("has no slot video"), "the O2 models no video input");
        assert!(at("indigo2_ip22", cam).unwrap_err().contains("has no slot video"), "nor does the Indigo2");
        let named = MachineConfig::from_toml_str("[[devices]]\ntype = \"camera\"\nat = \"video\"\nbackend = \"webcam:My Camera: 2\"\n");
        if cfg!(target_os = "macos") {
            let mut named = named.unwrap();
            named.set_vino(named.vino());
            assert_eq!(named.vino().source, VinoSource::NamedCamera("My Camera: 2".into()));
        } else {
            assert!(named.is_err(), "no names there");
        }
        assert!(MachineConfig::from_toml_str("[[devices]]\ntype = \"camera\"\nbackend = \"webcam:\"\n").is_err());
    }

    /// A sound chip's host output is an `audio` entry at its `audio` port; an ICE1724 card brings a port of its own.
    #[test]
    fn a_sound_chips_host_output_is_an_audio_entry_at_its_port() {
        let text = "[[devices]]\ntype = \"audio\"\nat = \"audio\"\nbackend = \"file:out.wav\"\nchannels = 4\nlatency_ms = 15\n";
        for profile in ["indy_ip24", "indigo2_ip22", "o2_ip32", "octane_ip30", "onyx2_ip27"] {
            let cfg = MachineConfig::from_toml_str(&format!("[machine]\nprofile = \"{profile}\"\n{text}")).unwrap();
            let a = cfg.audio();
            assert_eq!((a.file.as_deref(), a.channels, a.latency_ms), (Some(std::path::Path::new("out.wav")), 4, Some(15)), "{profile}");
        }
        assert!(MachineConfig::from_toml_str(&format!("[machine]\nprofile = \"fuel_ip34\"\n{text}")).unwrap().resolved().unwrap_err().contains("has no slot audio"));
        let host = |b: &str| MachineConfig::from_toml_str(&format!("[[devices]]\ntype = \"audio\"\nbackend = \"{b}\"\n")).map(|c| c.audio().host);
        assert_eq!(host("pulseaudio").unwrap(), AudioHost::Pulse);
        assert!(host("oss").is_err() && host("tcp:1").is_err());
        let mut cfg = MachineConfig::default();
        assert_eq!(cfg.audio().host, AudioHost::Default);
        cfg.set_audio(AudioConfig { host: AudioHost::Pulse, input: Some("Loopback Audio".into()), ..Default::default() });
        let again = MachineConfig::from_toml_str(&toml::to_string_pretty(&cfg).unwrap()).unwrap().audio();
        assert_eq!((again.host, again.input.as_deref()), (AudioHost::Pulse, Some("Loopback Audio")));
        cfg.set_audio(AudioConfig::default());
        assert!(!toml::to_string_pretty(&cfg).unwrap().contains("\"audio\""), "the default says nothing");
        let none = MachineConfig::from_toml_str("[[devices]]\ntype = \"none\"\nat = \"audio\"\n").unwrap();
        assert_eq!(none.audio().host, AudioHost::Null, "an empty port keeps the chip and drops its sound");
        let card = "[machine]\nprofile = \"tezro_ip53\"\n[[devices]]\ntype = \"ice1724\"\nname = \"snd\"\nat = \"xio15/pci0/2/pci0/2\"\n";
        let card = MachineConfig::from_toml_str(&format!("{card}[[devices]]\ntype = \"audio\"\nat = \"snd/audio\"\nbackend = \"null\"\n")).unwrap();
        assert_eq!(card.audio().host, AudioHost::Null, "the card's own port takes an audio entry: {:?}", card.clone().resolved().err());
    }

    /// Every old `[o2]` key lands on the shared key it stood for, and the
    /// section keeps only what is the O2's alone.
    #[test]
    fn deprecated_o2_keys_fold_into_shared_settings() {
        let mut cfg: MachineConfig = toml::from_str(r#"
            [machine]
            profile = "o2_ip32"
            cpu = "r10000"
            [o2]
            prom = "o2prom.bin"
            flash = "o2flash.bin"
            ram_mb = 384
            serial_log = "o2.log"
            graphics = false
            cpu_mhz = 195
            net = false
            mouse = false
            forwards = [ { proto = "tcp", host_port = 2292, guest_port = 22 } ]
        "#).expect("parse");
        cfg.fold_deprecated().unwrap();
        assert_eq!(cfg.prom, "o2prom.bin");
        assert_eq!(cfg.nvram, "o2flash.bin");
        assert_eq!(cfg.banks, banks_from4([256, 128, 0, 0]), "384 MB, largest kits first");
        assert_eq!(cfg.serial_log.as_deref(), Some("o2.log"));
        assert!(cfg.headless);
        assert_eq!(cfg.clock.fixed_mhz, Some(97.5));
        assert_eq!(cfg.network().mode, NetMode::Off);
        assert_eq!(cfg.port_forward.len(), 1);
        assert_eq!(cfg.port_forward[0].host_port, 2292);
        assert!(!cfg.o2.mouse);
        cfg.validate().expect("the folded config is a valid O2");
        let s = toml::to_string_pretty(&cfg).expect("serialize");
        for gone in ["ram_mb =", "cpu_mhz =", "flash =", "forwards =", "graphics =", "net ="] {
            assert!(!s.contains(gone), "{gone} must not be written back:\n{s}");
        }

        // A shared key that is set wins over the old spelling.
        let mut cfg: MachineConfig = toml::from_str(r#"
            prom = "mine.bin"
            [machine]
            profile = "o2_ip32"
            [o2]
            prom = "old.bin"
        "#).expect("parse");
        cfg.fold_deprecated().unwrap();
        assert_eq!(cfg.prom, "mine.bin");
    }

    /// `[impact]` is dropped when empty; a populated gfx slot becomes the board.
    #[test]
    fn legacy_impact_section_loads_and_folds() {
        let cfg = MachineConfig::from_toml_str("[impact]\ngfx = \"none\"\nexp0 = \"none\"\nexp1 = \"none\"\n").unwrap();
        assert!(cfg.impact.is_none());
        assert_eq!(cfg.graphics_board(), Some(GraphicsBoard::Newport), "the Indy's own board");

        let text = "[machine]\nprofile = \"indigo2_ip22\"\n[impact]\ngfx = \"high\"\n";
        let cfg = MachineConfig::from_toml_str(text).unwrap();
        assert_eq!(cfg.graphics_board(), Some(GraphicsBoard::HighImpact));
        assert!(!toml::to_string(&cfg).unwrap().contains("[impact]"));
        assert_eq!(Cli::parse_from(["iris"]).apply(MachineConfig::parse_toml(text).unwrap()).graphics_board(), Some(GraphicsBoard::HighImpact), "a run reads it");

        // The GUI's settings file holds the same struct as JSON.
        let json = r#"{"impact":{"gfx":"none","exp0":"none","exp1":"none"}}"#;
        assert!(serde_json::from_str::<MachineConfig>(json).is_ok());
    }
}

#[cfg(test)]
mod rtc_offset_tests {
    use super::*;

    // The offset's own arithmetic is tested in `iris-time`; what belongs
    // here is the section inside a whole configuration.

    #[test]
    fn toml_section_parses_and_omits_when_zero() {
        let cfg: MachineConfig = toml::from_str("[rtc_offset]\nyears = -18\nhours = +2\n").unwrap();
        assert_eq!(cfg.rtc_offset, RtcOffset { years: -18, hours: 2, ..Default::default() });
        let out = toml::to_string(&MachineConfig::default()).unwrap();
        assert!(!out.contains("rtc_offset"));
        assert!(toml::from_str::<MachineConfig>("[rtc_offset]\nyear = 1\n").is_err());
        let mut cfg = MachineConfig::default();
        cfg.rtc_offset = RtcOffset { years: -3, seconds: 27, ..Default::default() };
        let text = toml::to_string_pretty(&cfg).unwrap();
        assert_eq!(toml::from_str::<MachineConfig>(&text).unwrap().rtc_offset, cfg.rtc_offset);
    }
}

#[cfg(test)]
mod ci_socket_tests {
    use super::*;

    /// The default socket is `iris.sock` in the temporary directory, and a
    /// configuration that names none gets it. iris-ci takes its default from
    /// the same function, so the two meet whenever they share `TMPDIR`.
    #[cfg(not(windows))]
    #[test]
    fn the_default_socket_is_in_the_temporary_directory() {
        let want = std::env::temp_dir().join("iris.sock");
        assert_eq!(std::path::Path::new(&default_ci_socket()), want);
        assert_eq!(MachineConfig::default().ci_socket, default_ci_socket());
        let parsed: MachineConfig = toml::from_str("").expect("parse");
        assert_eq!(parsed.ci_socket, default_ci_socket());
        assert!(!ci_socket_is_tcp(&default_ci_socket()));
    }

    /// Another temporary directory moves the socket into it.
    #[cfg(not(windows))]
    #[test]
    fn another_temporary_directory_moves_the_socket() {
        let dir = std::path::Path::new("/run/user/1000/iris-tmp");
        assert_eq!(ci_socket_in(dir), "/run/user/1000/iris-tmp/iris.sock");
        assert!(!ci_socket_is_tcp(&ci_socket_in(dir)));
    }

    /// A `TMPDIR` in the environment moves the default iris and iris-ci both
    /// use. `TMPDIR` is process-wide, so this test runs itself again as a
    /// child with it set, and the child prints what it resolves.
    #[cfg(unix)]
    #[test]
    fn a_tmpdir_in_the_environment_moves_the_default_socket() {
        const NAME: &str = "config::ci_socket_tests::a_tmpdir_in_the_environment_moves_the_default_socket";
        if iris_env::TEST_PRINT_CI_SOCKET.on() {
            println!("SOCKET={}", default_ci_socket());
            return;
        }
        let dir = "/run/iris-test-tmpdir";
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", NAME, "--nocapture", "--test-threads=1"])
            .env("TMPDIR", dir)
            .env(iris_env::TEST_PRINT_CI_SOCKET.name, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&out.stdout);
        // The test harness prints its own words on the same line.
        let got = stdout.split("SOCKET=").nth(1).and_then(|r| r.split_whitespace().next())
            .unwrap_or_else(|| panic!("child said {stdout}"));
        assert_eq!(got, "/run/iris-test-tmpdir/iris.sock");
    }

    /// The TMPDIR hint follows a failed connect to the default Unix socket
    /// only: not a path someone named, and not a TCP address such as the
    /// Windows default.
    #[test]
    fn the_tmpdir_hint_is_only_for_the_default_unix_socket() {
        let default = default_ci_socket();
        assert_eq!(default_ci_socket_hint(&default).is_some(), !ci_socket_is_tcp(&default));
        assert_eq!(default_ci_socket_hint("/elsewhere/iris.sock"), None);
        assert_eq!(default_ci_socket_hint("127.0.0.1:19851"), None);
    }
}

#[cfg(test)]
mod apply_env_tests {
    use super::{DebugConfig, Jitv2Config};

    /// A config that does not mention a setting leaves the registry alone:
    /// `IRIS_IDLE=0 iris --config foo.toml` must not park because the file
    /// says nothing about `no_idle`.
    #[test]
    fn a_config_that_says_nothing_changes_nothing() {
        let (idle, cache, dir) = (iris_env::IDLE.on(), iris_env::JIT_CACHE.on(), iris_env::JIT_CACHE_DIR.get());
        DebugConfig { no_idle: false, ..DebugConfig::default() }.apply_env();
        Jitv2Config { cache: false, cache_dir: String::new(), ..Jitv2Config::default() }.apply_env();
        assert_eq!(iris_env::IDLE.on(), idle);
        assert_eq!(iris_env::JIT_CACHE.on(), cache);
        assert_eq!(iris_env::JIT_CACHE_DIR.get(), dir);
    }

    /// `no_idle`, `cache` and `cache_dir` reach the registry. They are
    /// process-wide and would turn the idle park off and the code cache on
    /// for every other test here, so this runs itself again as a child.
    #[test]
    fn config_values_reach_the_registry() {
        const CHILD: &str = "IRIS_APPLY_ENV_TESTS_CHILD";
        const NAME: &str = "config::apply_env_tests::config_values_reach_the_registry";
        if std::env::var_os(CHILD).is_none() {
            let out = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", NAME, "--nocapture", "--test-threads=1"])
                .env(CHILD, "1")
                .env_remove(iris_env::IDLE.name)
                .env_remove(iris_env::JIT_CACHE.name)
                .env_remove(iris_env::JIT_CACHE_DIR.name)
                .output()
                .unwrap();
            assert!(
                out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"),
                "child failed:\n{}\n{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            return;
        }
        assert!(iris_env::IDLE.on() && !iris_env::JIT_CACHE.on());
        DebugConfig { no_idle: true, ..DebugConfig::default() }.apply_env();
        Jitv2Config { cache: true, cache_dir: "/nonexistent/iris-jit-cache".into(), ..Jitv2Config::default() }.apply_env();
        assert!(!iris_env::IDLE.on(), "no_idle turns the idle park off");
        assert!(iris_env::JIT_CACHE.on(), "cache turns the code cache on");
        assert_eq!(iris_env::JIT_CACHE_DIR.get(), Some("/nonexistent/iris-jit-cache"));
    }
}

#[cfg(test)]
mod ci_overlay_tests {
    use super::ScsiDeviceConfig;
    use std::time::Duration;

    /// Process IDs come round again, and a container gives iris the same one
    /// every time, so a later run must not take an earlier run's name and
    /// adopt its overlay.
    #[test]
    fn a_later_run_with_the_same_process_id_gets_its_own_overlay() {
        let first = ScsiDeviceConfig::ci_run_tag(2, Ok(Duration::from_nanos(1_000)));
        let later = ScsiDeviceConfig::ci_run_tag(2, Ok(Duration::from_nanos(2_000)));
        assert_ne!(first, later);
    }

    /// A host clock set before the epoch still names each run apart, and
    /// never as a run the same distance after it.
    #[test]
    fn a_clock_before_the_epoch_still_names_runs_apart() {
        let tag = |t| ScsiDeviceConfig::ci_run_tag(2, t);
        let (a, b) = (tag(Err(Duration::from_nanos(5_000))), tag(Err(Duration::from_nanos(4_000))));
        assert_ne!(a, b);
        assert_ne!(a, tag(Ok(Duration::from_nanos(5_000))));
        assert_ne!(tag(Err(Duration::ZERO)), tag(Ok(Duration::ZERO)));
    }

    #[test]
    fn one_run_keeps_one_name_per_disk_in_the_temporary_directory() {
        let a = ScsiDeviceConfig::ci_overlay_path(1);
        let path = std::path::Path::new(&a);
        assert!(path.is_absolute(), "{a}");
        assert_eq!(path.parent(), std::path::absolute(std::env::temp_dir()).ok().as_deref());
        assert_eq!(a, ScsiDeviceConfig::ci_overlay_path(1));
        assert_ne!(a, ScsiDeviceConfig::ci_overlay_path(2));
        assert!(a.contains(&format!("iris-ci-{}-", std::process::id())), "{a}");
    }
}

#[cfg(test)]
mod fuel_input_tests {
    use super::*;

    /// A config saved for another machine must not grow a `[fuel]` table,
    /// and a Fuel's own settings must survive a save and reload.
    #[test]
    fn only_a_configured_fuel_section_is_saved_and_it_round_trips() {
        let other = MachineConfig::default();
        let saved = toml::to_string(&other).unwrap();
        assert!(!saved.contains("[fuel]"), "{saved}");
        let mut fuel = MachineConfig::default();
        fuel.fuel.flash = Some("flash.bin".into());
        fuel.fuel.ps2_input = false;
        fuel.fuel.usb_input = true;
        let saved = toml::to_string(&fuel).unwrap();
        assert!(saved.contains("[fuel]"), "{saved}");
        let loaded: MachineConfig = toml::from_str(&saved).unwrap();
        assert_eq!(loaded.fuel.flash.as_deref(), Some("flash.bin"));
        assert!(!loaded.fuel.ps2_input && loaded.fuel.usb_input);
        assert!(MachineProfile::ALL.contains(&MachineProfile::FuelIp34));
    }

    /// PS/2 is the Fuel's standard keyboard and mouse and USB is opt-in;
    /// a `[fuel]` table that names neither key keeps both defaults.
    #[test]
    fn fuel_input_defaults_to_ps2_with_usb_opt_in() {
        let none: MachineConfig = toml::from_str("[fuel]\nflash = \"flash.bin\"\n").unwrap();
        assert!(none.fuel.ps2_input && !none.fuel.usb_input);
        assert!(MachineConfig::default().fuel.is_default());
        let off: MachineConfig = toml::from_str("[fuel]\nps2_input = false\n").unwrap();
        assert!(!off.fuel.is_default(), "a change is written back");
        let usb: MachineConfig = toml::from_str("[fuel]\nusb_input = true\n").unwrap();
        assert!(usb.fuel.ps2_input && usb.fuel.usb_input);
        assert!(!usb.fuel.is_default(), "an opt-in is written back");
    }

    /// The Fuel's processor is fixed, so `machine.cpu` may only name it (or the
    /// family, as the key did before the R14000 had a name); the default
    /// `r4400` is refused rather than silently ignored.
    fn identity_cfg(profile: &str, extra: &str) -> MachineConfig {
        toml::from_str(&format!("[machine]\nprofile = \"{profile}\"\n{extra}")).expect("parse")
    }

    /// The Tezro's id is the fold of the system serial its L1 answers with,
    /// LEMU, the kind, the emu_id and 0; the station address follows the
    /// emu_id unless the `net` entry's `mac` names one, and is never the id.
    #[test]
    fn the_tezro_takes_its_id_from_the_l1_system_serial() {
        use crate::identity::hostid_from_text;
        let cfg = identity_cfg("tezro_ip53", "");
        cfg.validate().unwrap();
        assert_eq!(cfg.tezro_system_serial(), "LEMU200000");
        assert_eq!(hostid_from_text(&cfg.tezro_system_serial()), 0xd520_0000);
        assert_eq!(cfg.network().mac, DEFAULT_MAC);
        let cfg = identity_cfg("tezro_ip53", "emu_id = 42\n");
        cfg.validate().unwrap();
        assert_eq!(cfg.tezro_system_serial(), "LEMU200420");
        assert_eq!(hostid_from_text(&cfg.tezro_system_serial()), 0xd520_0420);
        assert_eq!(cfg.network().mac, [0x08, 0x00, 0x69, 0xe2, 0x02, 0xa0]);
        let mut cfg = identity_cfg("tezro_ip53", "emu_id = 42\n");
        cfg.devices.push(ConfiguredDevice::new("ethernet", DeviceModel::Net(NetDevice { mac: Some("08:00:69:aa:bb:cc".into()), ..Default::default() })));
        assert_eq!(hostid_from_text(&cfg.tezro_system_serial()), 0xd520_0420);
        assert_eq!(cfg.network().mac, [0x08, 0x00, 0x69, 0xaa, 0xbb, 0xcc]);
        identity_cfg("tezro_ip53", "emu_id = 4095\n").validate().unwrap();
        let e = identity_cfg("tezro_ip53", "emu_id = 4096\n").validate().unwrap_err();
        assert!(e.contains("emu_id must be 0 to 4095, not 4096"), "{e}");
    }

    /// The Fuel's L1 answers the system serial request with the station
    /// address in hex and its IRIX takes the id from the address's last four
    /// bytes, so emu_id moves the address. Unset, the Fuel keeps the address
    /// it always had.
    #[test]
    fn the_fuel_takes_its_id_from_the_station_address() {
        use crate::identity::hostid_from_mac;
        let base = "banks = [256, 256]\n";
        let cfg: MachineConfig = toml::from_str(&format!("{base}[machine]\nprofile = \"fuel_ip34\"\n")).unwrap();
        cfg.validate().unwrap();
        assert_eq!(cfg.network().mac, DEFAULT_MAC);
        assert_eq!(hostid_from_mac(&cfg.network().mac), 0x6912_3456);
        let cfg: MachineConfig = toml::from_str(&format!("{base}[machine]\nprofile = \"fuel_ip34\"\nemu_id = 7\n")).unwrap();
        cfg.validate().unwrap();
        assert_eq!(cfg.network().mac, [0x08, 0x00, 0x69, 0xe2, 0x00, 0x70]);
        assert_eq!(hostid_from_mac(&cfg.network().mac), 0x69e2_0070);
        let mut cfg = cfg;
        cfg.devices.push(ConfiguredDevice::new("ethernet", DeviceModel::Net(NetDevice { mac: Some("08:00:69:aa:bb:cc".into()), ..Default::default() })));
        assert_eq!(cfg.network().mac, [0x08, 0x00, 0x69, 0xaa, 0xbb, 0xcc]);
    }

    /// A machine that does not take emu_id refuses one rather than ignoring
    /// it, and keeps the station address it had.
    #[test]
    fn emu_id_is_refused_where_it_sets_nothing() {
        let e = identity_cfg("octane_ip30", "emu_id = 7\n").validate().unwrap_err();
        assert!(e.contains("emu_id = 7 is not taken by this machine"), "{e}");
        let cfg = identity_cfg("octane_ip30", "emu_id = 0\n");
        cfg.validate().unwrap();
        assert_eq!(cfg.network().mac, DEFAULT_MAC);
    }

    #[test]
    fn emu_id_round_trips_and_stays_out_of_a_default_file() {
        let cfg = identity_cfg("tezro_ip53", "emu_id = 7\n");
        let back: MachineConfig = toml::from_str(&toml::to_string_pretty(&cfg).unwrap()).unwrap();
        assert_eq!(back.machine.emu_id, 7);
        let plain = toml::to_string_pretty(&MachineConfig::default()).unwrap();
        assert!(!plain.contains("emu_id"), "{plain}");
    }

    /// The L1 identity keys parse, validate and round trip; unset they are
    /// left out of a written config.
    #[test]
    fn fuel_l1_identity_keys_are_validated_and_round_trip() {
        let base = "banks = [256, 256]\n[machine]\nprofile = \"fuel_ip34\"\ncpu = \"r14000\"\n";
        let ok: MachineConfig = toml::from_str(&format!(
            "{base}[fuel]\nl1_revision = \"1.50.2\"\nbrick_serial = \"EMUN03\"\n"
        )).unwrap();
        ok.validate().unwrap();
        let saved = toml::to_string(&ok).unwrap();
        let back: MachineConfig = toml::from_str(&saved).unwrap();
        assert_eq!(back.fuel.l1_revision.as_deref(), Some("1.50.2"));
        assert_eq!(back.fuel.brick_serial.as_deref(), Some("EMUN03"));
        let plain: MachineConfig = toml::from_str(base).unwrap();
        plain.validate().unwrap();
        assert!(plain.fuel.l1_revision.is_none() && plain.fuel.brick_serial.is_none());
        let bad_rev: MachineConfig = toml::from_str(&format!("{base}[fuel]\nl1_revision = \"1.48\"\n")).unwrap();
        assert!(bad_rev.validate().unwrap_err().contains("machine.l1_revision"));
        let long = "x".repeat(38);
        let bad_serial: MachineConfig = toml::from_str(&format!("{base}[fuel]\nbrick_serial = \"{long}\"\n")).unwrap();
        assert!(bad_serial.validate().unwrap_err().contains("machine.brick_serial"));
    }

    #[test]
    fn fuel_takes_only_its_r14000() {
        let mut cfg = MachineConfig::default();
        cfg.machine.profile = MachineProfile::FuelIp34;
        cfg.banks.fill(0);
        cfg.banks[0] = 256;
        cfg.banks[1] = 256;
        cfg.devices.clear();
        // Leaving `cpu` out takes the Fuel's own part.
        cfg.machine.cpu = None;
        cfg.validate().unwrap();
        assert_eq!(cfg.cpu(), &crate::cpu::parts::R14000_500);
        for name in ["r14000", "r14000_500"] {
            cfg.machine.cpu = Some(name.into());
            cfg.validate().unwrap();
            assert_eq!(cfg.cpu(), &crate::cpu::parts::R14000_500, "{name}");
        }
        for name in ["r10000", "r12000_360", "r14000_600"] {
            cfg.machine.cpu = Some(name.into());
            assert!(cfg.validate().unwrap_err().contains("r14000_500"), "{name}");
        }
    }

    #[test]
    fn fuel_requires_its_fixed_memory_population_and_a_vpro_or_no_graphics() {
        let mut cfg = MachineConfig::default();
        cfg.machine.profile = MachineProfile::FuelIp34;
        cfg.banks.fill(0);
        cfg.banks[0] = 256;
        cfg.banks[1] = 256;
        cfg.devices.clear();
        assert_eq!(cfg.graphics_board(), None);
        cfg.set_net(NetMode::Off, None);
        cfg.validate().unwrap();
        cfg.set_net(NetMode::Pcap, None);
        cfg.validate().unwrap();
        cfg.set_graphics(Some(crate::devices::BoardConfig::new(GraphicsBoard::Newport)));
        assert!(cfg.validate().unwrap_err().contains("no free slot for a graphics board"));
        for board in [GraphicsBoard::V12, GraphicsBoard::V10] {
            cfg.set_graphics(Some(crate::devices::BoardConfig::new(board)));
            cfg.validate().unwrap();
        }
        cfg.set_graphics(Some(crate::devices::BoardConfig::new(GraphicsBoard::V6)));
        assert!(cfg.validate().unwrap_err().contains("no free slot for a graphics board"));
        cfg.set_graphics(None);
        cfg.banks[1] = 0;
        assert!(cfg.validate().unwrap_err().contains("256, 256"));
    }

    #[test]
    fn fuel_accepts_wide_scsi_ids_on_both_channels_without_changing_narrow_profiles() {
        let text = "banks = [256, 256]\n[machine]\nprofile = \"fuel_ip34\"\ncpu = \"r14000\"\n[scsi.15]\npath = \"disk.raw\"\n[scsi.31]\npath = \"disk1.raw\"\n";
        let mut cfg = MachineConfig::from_toml_str(text).unwrap();
        cfg.validate().unwrap();
        // The Octane's buses are wide as well; the Indy's WD33C93A is narrow.
        cfg.machine.profile = MachineProfile::IndyIp24;
        cfg.machine.cpu = Some("r4400".into());
        cfg.banks = default_banks();
        let e = cfg.validate().unwrap_err();
        assert!(e.contains("has no slot scsi0/t15"), "{e}");
    }
}

#[cfg(test)]
mod tezro_config_tests {
    use super::*;

    fn tezro() -> MachineConfig {
        let mut cfg = MachineConfig::default();
        cfg.machine.profile = MachineProfile::TezroIp53;
        cfg.set_cpu(&parts::R16000_700_EARLY);
        cfg.devices.clear();
        cfg
    }

    /// The audio controller is off unless an `ice1724` entry adds it, and survives a save.
    #[test]
    fn tezro_audio_is_opt_in_and_survives_a_save() {
        assert!(!tezro().has_device("ice1724"));
        let mut on = tezro();
        on.set_device("ice1724", true);
        let text = toml::to_string(&on).unwrap();
        assert!(MachineConfig::parse_toml(&text).unwrap().has_device("ice1724"), "{text}");
    }

    /// Left at the generic default, `banks` gives the Tezro its 4 GiB layout;
    /// a listed population is taken bank by bank.
    #[test]
    fn tezro_memory_defaults_to_the_4_gib_layout_and_takes_listed_banks() {
        let mut cfg = tezro();
        cfg.validate().unwrap();
        assert_eq!(cfg.tezro_memory().unwrap(), crate::ip53_machine::DEFAULT_BANKS_MIB);
        cfg.banks = [1024, 1024, 512, 0, 0, 0, 0, 0];
        cfg.validate().unwrap();
        assert_eq!(cfg.tezro_memory().unwrap(), [1024, 1024, 512]);
        cfg.banks = [1024, 512, 0, 0, 0, 0, 0, 0];
        assert!(cfg.validate().unwrap_err().contains("share one size"));
        cfg.banks = [1024, 0, 512, 0, 0, 0, 0, 0];
        assert!(cfg.validate().unwrap_err().contains("fill the banks"));
        cfg.banks = [256, 256, 0, 0, 0, 0, 0, 0];
        assert!(cfg.validate().unwrap_err().contains("512 or 1024"));
    }

    /// A `[machine]` with no `cpu` gets the Tezro's first part, the 700 MHz
    /// R16000, and so does the bare family name and its full name (`r16000_700`
    /// is the early part: it is the only 700 MHz one listed); a part name
    /// selects that part. `--cpu` overrides all of it.
    #[test]
    fn an_unset_cpu_defaults_to_the_first_part_and_a_bare_family_name_takes_it() {
        let load = |text: &str| MachineConfig::parse_toml(text).unwrap();
        let tezro = load("[machine]\nprofile = \"tezro_ip53\"\n");
        assert_eq!(tezro.cpu(), &parts::R16000_700_EARLY);
        tezro.validate().unwrap();
        for name in ["r16000", "r16000_700"] {
            let first = load(&format!("[machine]\nprofile = \"tezro_ip53\"\ncpu = \"{name}\"\n"));
            assert_eq!(first.cpu_part(), Ok(&parts::R16000_700_EARLY), "{name} takes the first part");
        }
        let fast = load("[machine]\nprofile = \"tezro_ip53\"\ncpu = \"r16000_800\"\n");
        assert_eq!(fast.cpu(), &parts::R16000_800);
        fast.validate().unwrap();
        let mut two = fast.clone();
        two.machine.cpus = Some(2);
        assert!(two.validate().unwrap_err().contains("4 processors only"), "the 800 MHz part with two");
        let cli = Cli::parse_from(["iris", "--cpu", "r16000_800"]);
        assert_eq!(cli.apply(tezro).cpu(), &parts::R16000_800, "--cpu names a part");
        let fuel = load("banks = [256, 256]\n[machine]\nprofile = \"fuel_ip34\"\n");
        assert_eq!(fuel.cpu(), &parts::R14000_500);
    }

    /// A part the Tezro lacks is one generic error that names the machine and
    /// the parts it takes, and so is a name that is not a part.
    #[test]
    fn a_part_the_tezro_lacks_is_refused_naming_its_parts() {
        let load = |cpu: &str| MachineConfig::parse_toml(&format!("[machine]\nprofile = \"tezro_ip53\"\ncpu = \"{cpu}\"\n")).unwrap();
        let parts = "SGI Tezro (IP53) takes [machine] cpu = r16000_700 or r16000_800 or r16000_900 or r16000_1000";
        for cpu in ["r4400", "r10000", "r12000_360", "r14000", "r16000_700_4mb", "r16000_800_8mb", "r16000_1000_16mb", "r16000_600"] {
            assert_eq!(load(cpu).validate().unwrap_err(), parts, "{cpu}");
        }
    }

    /// The file loader applies the same defaults as the text parser, and
    /// refuses an unknown CPU value when the config is checked.
    #[test]
    fn try_load_applies_tezro_defaults_and_cpu_errors() {
        let dir = std::env::temp_dir().join(format!("iris-tezro-try-load-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tezro.toml");
        let load = |text: &str| {
            std::fs::write(&path, text).unwrap();
            MachineConfig::try_load(path.to_str().unwrap()).unwrap()
        };
        let cfg = load("[machine]\nprofile = \"tezro_ip53\"\n");
        assert_eq!(cfg.cpu(), &parts::R16000_700_EARLY);
        assert!(!cfg.banks_set);
        assert_eq!(cfg.tezro_memory().unwrap().iter().sum::<u32>(), 4096);
        let e = load("[machine]\nprofile = \"tezro_ip53\"\ncpu = \"not_a_cpu\"\n").validate().unwrap_err();
        assert!(e.contains("SGI Tezro (IP53) takes"), "{e}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A `banks` equal to the generic default is a choice, not "unset": the
    /// Tezro takes no 128 MB bank, so `--bank0 128 --bank1 128` and a
    /// `banks = [128, 128, 0, 0]` line are refused rather than read as the
    /// board's 4 GiB default.
    #[test]
    fn tezro_honours_banks_that_equal_the_generic_default() {
        let cli = Cli::parse_from(["iris", "--bank0", "128", "--bank1", "128"]);
        let cfg = cli.apply(tezro());
        assert!(cfg.validate().unwrap_err().contains("512 or 1024"));

        let text = "banks = [128, 128, 0, 0]\n[machine]\nprofile = \"tezro_ip53\"\n";
        let cfg = MachineConfig::parse_toml(text).unwrap();
        assert!(cfg.validate().unwrap_err().contains("512 or 1024"));

        let cfg = MachineConfig::parse_toml("[machine]\nprofile = \"tezro_ip53\"\n").unwrap();
        assert_eq!(cfg.tezro_memory().unwrap(), crate::ip53_machine::DEFAULT_BANKS_MIB);
    }

    /// The processor is one of the Tezro's R16000 chips, with no graphics
    /// board or a V12.
    #[test]
    fn tezro_requires_an_r16000_and_takes_no_graphics_or_a_v12() {
        let mut cfg = tezro();
        cfg.set_cpu(&parts::R16000_700_EARLY);
        cfg.validate().unwrap();
        for cpu in [&parts::R4400_150, &parts::R5000_180, &parts::R12000_360, &parts::R14000_600] {
            cfg.set_cpu(cpu);
            let e = cfg.validate().unwrap_err();
            assert!(e.contains("SGI Tezro (IP53) takes") && e.contains("r16000_700"), "{}: {e}", cpu.name());
        }
        assert_eq!(MachineProfile::TezroIp53.cpus(), [&parts::R16000_700_EARLY, &parts::R16000_800, &parts::R16000_900, &parts::R16000_1000]);
        let mut cfg = tezro();
        assert_eq!(cfg.graphics_board(), None);
        cfg.set_graphics(Some(crate::devices::BoardConfig::new(GraphicsBoard::Newport)));
        assert!(cfg.validate().is_err());
        cfg.set_graphics(Some(crate::devices::BoardConfig::new(GraphicsBoard::V10)));
        assert!(cfg.validate().is_err(), "the V10 is not a Tezro board");
        for cpus in [1, 4] {
            cfg.set_graphics(Some(crate::devices::BoardConfig::new(GraphicsBoard::V12)));
            cfg.machine.cpus = Some(cpus);
            cfg.validate().unwrap();
        }
        let mut cfg = tezro();
        cfg.set_net(NetMode::Off, None);
        cfg.validate().unwrap();
    }

    /// `[machine] cpus` is the processors populated: four on a Tezro unless
    /// set, one elsewhere, and only the Octane and the Tezro take more.
    #[test]
    fn machine_cpus_defaults_to_four_on_the_tezro_and_one_elsewhere() {
        let mut cfg = tezro();
        assert_eq!(cfg.machine.cpus(), 4);
        cfg.validate().unwrap();
        for cpus in [1, 2] {
            cfg.machine.cpus = Some(cpus);
            cfg.validate().unwrap();
            assert_eq!(cfg.machine.cpus(), cpus);
        }
        assert_eq!(MachineConfig::default().machine.cpus(), 1);
        let loaded: MachineConfig = toml::from_str("[machine]\nprofile = \"tezro_ip53\"\ncpu = \"r10000\"\ncpus = 2\n").unwrap();
        assert_eq!(loaded.machine.cpus(), 2);
        let mut fuel = MachineConfig::default();
        fuel.machine.profile = MachineProfile::FuelIp34;
        fuel.set_cpu(&parts::R14000_500);
        fuel.machine.cpus = Some(2);
        assert!(fuel.validate().unwrap_err().contains("has one processor"));
    }

    /// The 700 MHz chip is populated as one, two or four processors, the 1000
    /// MHz chip as two or four, the 800 and 900 MHz chips as four only, and
    /// the refusal says so.
    #[test]
    fn each_chip_is_populated_with_the_counts_its_board_data_allows() {
        for &chip in crate::ip53_machine::CPUS {
            for cpus in 0..=5u8 {
                let mut cfg = tezro();
                cfg.set_cpu(chip);
                cfg.machine.cpus = Some(cpus);
                let counts: &[u8] = match chip {
                    c if c == &parts::R16000_700_EARLY => &[1, 2, 4],
                    c if c == &parts::R16000_1000 => &[2, 4],
                    _ => &[4],
                };
                let holds = counts.contains(&cpus);
                assert_eq!(cfg.validate().is_ok(), holds, "{} with {cpus}", chip.name());
            }
            if chip != &parts::R16000_700_EARLY {
                let mut cfg = tezro();
                cfg.set_cpu(chip);
                cfg.machine.cpus = Some(1);
                let e = cfg.validate().unwrap_err();
                let only = if chip == &parts::R16000_1000 { "2, 4 processors only" } else { "4 processors only" };
                assert!(e.contains(only) && e.contains(&chip.label()), "{e}");
            }
        }
    }

    #[test]
    fn tezro_refuses_a_processor_count_its_board_does_not_hold() {
        for cpus in [0, 3, 5] {
            let mut cfg = tezro();
            cfg.machine.cpus = Some(cpus);
            assert!(cfg.validate().unwrap_err().contains("[machine] cpus"), "{cpus}");
        }
    }

    /// The sample configuration in the repository root is a valid Tezro.
    #[test]
    fn the_sample_tezro_configuration_validates() {
        let cfg: MachineConfig = toml::from_str(include_str!("../tezro.toml.example")).unwrap();
        assert_eq!(cfg.machine.profile, MachineProfile::TezroIp53);
        cfg.validate().unwrap();
        assert_eq!(cfg.tezro_memory().unwrap().iter().sum::<u32>(), 4096);
    }

    /// A `[tezro]` table is written only when something in it was set, and
    /// what was set survives a save and reload.
    #[test]
    fn only_a_configured_tezro_section_is_saved_and_it_round_trips() {
        let saved = toml::to_string(&MachineConfig::default()).unwrap();
        assert!(!saved.contains("[tezro]"), "{saved}");
        let text = "[machine]\nprofile = \"tezro_ip53\"\ncpu = \"r16000\"\n[tezro]\nflash = \"flash.bin\"\n";
        let loaded: MachineConfig = toml::from_str(text).unwrap();
        assert_eq!(loaded.machine.profile, MachineProfile::TezroIp53);
        let again: MachineConfig = toml::from_str(&toml::to_string(&loaded).unwrap()).unwrap();
        assert_eq!(again.tezro.flash.as_deref(), Some("flash.bin"));
        assert!(MachineProfile::ALL.contains(&MachineProfile::TezroIp53));
    }
}
