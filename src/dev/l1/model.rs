//! Fuel's L1 controller protocol parser and reply model: packet framing, identity records, console
//! commands and power events. The UART registers and receive pacing live in the Ns16550 core.
//!
//! Ported from hw/misc/sgi-l1.c in jamesbraid/qemu-sgi-origami.

use super::*;

/// Firmware revision for request 0x0005: 1.48.1, what a real Fuel's L1 prints. A label; the model
/// copies replies, not code.
pub const DEFAULT_REVISION: [u32; 3] = [1, 48, 1];

/// Brick serial for request 0x0004: made up (`EMU`, board letter `N`, instance 0), as the real
/// format is unknown and it must not pass as an SGI serial.
pub const DEFAULT_BRICK_SERIAL: &str = "EMUN00";

/// Parse a "major.minor.patch" revision string, as a `[fuel] l1_revision`
/// override spells it. Each part is a decimal number.
pub fn parse_revision(text: &str) -> Result<[u32; 3], String> {
    let bad = || format!("L1 revision \"{text}\" must be major.minor.patch, each a decimal number");
    let mut parts = text.split('.');
    let mut rev = [0u32; 3];
    for slot in &mut rev {
        let part = parts.next().ok_or_else(bad)?;
        if part.is_empty() || !part.bytes().all(|b| b.is_ascii_digit()) {
            return Err(bad());
        }
        *slot = part.parse().map_err(|_| bad())?;
    }
    if parts.next().is_some() {
        return Err(bad());
    }
    Ok(rev)
}

/// The brick on a C-brick's XIO cable, reached through requests to `0x4ffff`.
///
/// Approximation: a stub of the I-brick's own L1; it answers only the module identity itself and
/// serves every other request as the C-brick's, sharing its revision and board records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttachedBrick {
    pub bay: u32,
    /// The brick type character: 0x49 for an I-brick.
    pub type_code: u32,
    /// The bay of the G-brick on the other Crosstown2 port, listed at port 2 after the C-brick
    /// (request 0xc). The port numbers and letter `G` are the model's choice; no real reply is
    /// captured.
    pub graphics_bay: Option<u32>,
}

/// The attached-brick destination in a request address, above the task bits.
const ATTACHED_KEY: u32 = 0x4ffff;

/// What a C-brick holds beside its node board: the processor modules, from
/// the product's row. The node board itself is `L1Config::node_board`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComputeNode {
    /// The node's position in the machine. It numbers the synthetic serials
    /// of the node board and the modules, so two nodes differ.
    pub index: u8,
    /// Bit n set when PIMM n is populated. Approximation: what a one-processor C-brick reports is not
    /// established; the PROM reset the module in a model run when two were reported and one
    /// processor ran.
    pub pimm_mask: u8,
    /// The module's identity as its board area names it.
    pub pimm: BoardIdentity,
}

#[derive(Clone, Debug)]
pub struct L1Config {
    pub rack: u32,
    pub bay: u32,
    pub node_position: u8,
    pub type_code: u32,
    pub revision: Option<[u32; 3]>,
    pub mac: [u8; 6],
    pub brick_serial: Option<String>,
    /// The system serial for request 0x0008; `None` answers the station address in hex, as the
    /// Fuel's L1 does. Every L1 of a machine gets the same text; board serials stay, as the PROM
    /// ties its NVRAM to the node board's.
    pub system_serial: Option<String>,
    pub auto_power: bool,
    /// First integer of the port-speed reply (request 0xa). The PROM uses it
    /// to select a display branch; it is not a link speed. Zero or one.
    pub port_speed_first: u32,
    /// Answer the router command-interpreter `brick` request. Only the brick
    /// types in `router_type_name` have a reply.
    pub router: bool,
    /// The CPU configuration the node board's record carries, if any.
    pub cpu_context: Option<CpuContext>,
    /// The node board's identity in component 0. Unset, the Fuel's system board answers as node and
    /// I/O board; set, it names this board with no I/O record, as QEMU's L1 does for an IP53 node.
    pub node_board: Option<BoardIdentity>,
    /// A brick on the XIO cable whose controller this one relays to.
    pub attached: Option<AttachedBrick>,
    /// Set on a C-brick: its processor modules at components 1 and 2, with
    /// marked synthetic serials. Needs `node_board`.
    pub compute_node: Option<ComputeNode>,
    /// The graphics board's identity in the board area of component `graphics_component`, which
    /// IRIX reads to name it; unset, nothing answers.
    pub graphics_board: Option<BoardIdentity>,
    /// The component that holds the graphics board's record: 2 on a Tezro, 3 on a Fuel (each
    /// established from what IRIX asks its L1 for when the VPro attaches).
    pub graphics_component: usize,
}

/// A board's identity as its board area names it: product name, part number
/// and revision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoardIdentity {
    pub name: &'static str,
    pub part: &'static str,
    pub revision: &'static str,
}
impl BoardIdentity {
    /// The Fuel's system board as the model names it: a placeholder, not a
    /// read record.
    pub const FUEL: Self = Self { name: "IP34", part: "030-1707-003", revision: "-G" };
}

/// The mode word and clocks an IP35 node board's EEPROM record carries; the PROM checks its
/// boot-flash block against them ("CPU configuration values from board EEPROM/PSC did not match").
/// QEMU's L1 encoding, which PROM 6.210 accepts; no factory record was read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuContext {
    /// The full 32-bit mode word, as the configuration block holds it.
    pub mode_word: u32,
    pub cpu_mhz: u32,
    pub hub_mhz: u32,
}
impl Default for L1Config {
    fn default() -> Self {
        Self {
            rack: 1,
            bay: 1,
            node_position: 0,
            type_code: 0x41,
            revision: Some(DEFAULT_REVISION),
            mac: [8, 0, 0x69, 0x12, 0x34, 0x56],
            brick_serial: Some(DEFAULT_BRICK_SERIAL.into()),
            system_serial: None,
            auto_power: true,
            port_speed_first: 0,
            router: false,
            cpu_context: None,
            node_board: None,
            attached: None,
            compute_node: None,
            graphics_board: None,
            graphics_component: 2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum L1Event {
    Power(bool),
    Reset,
    Shutdown,
}

pub(super) struct State {
    pub config: L1Config,
    pub queue: Arc<Mutex<VecDeque<u8>>>,
    frame: Vec<u8>,
    in_frame: bool,
    escape: bool,
    overflow: bool,
    pub records: [[Vec<u8>; 3]; 16],
    pub actions: Vec<L1Event>,
    pub output: Vec<u8>,
    pub powered: bool,
    console: bool,
    escaped: bool,
    command: Vec<u8>,
    port: u8,
    events: Option<u8>,
    power_down_pending: bool,
    /// One reassembly per subchannel.
    router: [Option<RouterAssembly>; 32],
}

/// A router message being reassembled from 0x3001, 0x3002 and 0x3003 chunks.
struct RouterAssembly {
    fragment_count: u8,
    fragments_left: u8,
    first_length: usize,
    expected: usize,
    received: usize,
    data: Vec<u8>,
}
const ROUTER_MAX_FRAGMENT: usize = 0x400;
const ROUTER_CHUNK_DATA: usize = 113;

/// Brick types for which the router interpreter reply exists.
fn router_type_name(type_code: u32) -> Option<&'static str> {
    match type_code {
        0x37 => Some("Chimera Server"),
        0x39 => Some("Chimera WS"),
        0x51 => Some("Rackmount WS"),
        _ => None,
    }
}
fn text_field(out: &mut Vec<u8>, text: &[u8]) {
    out.push(1);
    out.extend_from_slice(text);
    out.push(0);
}
pub(super) fn ints(values: &[u32]) -> Vec<u8> {
    let mut out = Vec::new();
    for v in values {
        out.push(0);
        out.extend_from_slice(&v.to_be_bytes());
    }
    out
}
fn word(p: &[u8]) -> u32 {
    u32::from_be_bytes(p[..4].try_into().unwrap())
}
fn arguments(mut p: &[u8], count: u8) -> Option<Vec<&[u8]>> {
    let mut fields = Vec::new();
    for _ in 0..count {
        let tag = *p.first()?;
        let len = match tag {
            0 => 5,
            1 => p[1..].iter().position(|b| *b == 0)? + 2,
            t if t & 0x80 != 0 => 1 + (t & 0x7f) as usize,
            _ => return None,
        };
        fields.push(p.get(..len)?);
        p = &p[len..];
    }
    if p.is_empty() {
        Some(fields)
    } else {
        None
    }
}
fn area_finish(mut area: Vec<u8>) -> Vec<u8> {
    while (area.len() + 1) % 8 != 0 {
        area.push(0);
    }
    let sum = area.iter().fold(0u8, |s, b| s.wrapping_add(*b));
    area.push(sum.wrapping_neg());
    area
}
fn ia_text(area: &mut Vec<u8>, text: &str) {
    area.push(0xc0 | text.len() as u8);
    area.extend_from_slice(text.as_bytes());
}
fn board(identity: BoardIdentity, serial: &str, mac: Option<[u8; 6]>, cpu: Option<CpuContext>) -> Vec<u8> {
    let mut b = vec![0; 6];
    for s in ["SYNTHETIC", identity.name, serial, identity.part] {
        ia_text(&mut b, s);
    }
    b.push(0);
    ia_text(&mut b, identity.revision);
    b.extend_from_slice(&[1, 0]);
    ia_text(&mut b, "00");
    if let Some(cpu) = cpu {
        // Format 2 and a one-byte binary 3 select the CPU fields: mode bits, Config0 to 3, clocks,
        // minimum versions. Only Config0 and the clocks are known; the rest are empty, not zero.
        b[0] = 2;
        b.extend_from_slice(&[1, 3, 0]);
        b.push(4);
        b.extend_from_slice(&cpu.mode_word.to_be_bytes());
        b.extend_from_slice(&[0, 0, 0]);
        for mhz in [cpu.hub_mhz, cpu.cpu_mhz] {
            b.push(4);
            b.extend_from_slice(&mhz.to_be_bytes());
        }
        b.extend_from_slice(&[0, 0, 0]);
    }
    for _ in 0..3 {
        b.extend_from_slice(&[4, 0, 0, 0, 0]);
    }
    if let Some(mac) = mac {
        ia_text(
            &mut b,
            &mac.iter().map(|v| format!("{v:02X}")).collect::<String>(),
        );
    }
    b.push(0xc1);
    // The count includes the checksum and padding, not a separate header.
    b[1] = (b.len() + 1).div_ceil(8) as u8;
    area_finish(b)
}
impl State {
    pub fn new(config: L1Config, queue: Arc<Mutex<VecDeque<u8>>>) -> Self {
        let mut records: [[Vec<u8>; 3]; 16] =
            std::array::from_fn(|_| std::array::from_fn(|_| Vec::new()));
        let chassis = area_finish(vec![0, 2, 0, 0xc2, b'N', b'A', 0xc2, b'N', b'A', 0xc1]);
        let identity = config.node_board.unwrap_or(BoardIdentity::FUEL);
        let node_serial = match config.compute_node {
            Some(node) => format!("EMUN{:02}", node.index),
            None => "EMUN00".into(),
        };
        records[0] = [chassis.clone(), board(identity, &node_serial, None, config.cpu_context), Vec::new()];
        if config.node_board.is_none() {
            records[1] = [chassis.clone(), board(identity, "EMUN00", Some(config.mac), None), Vec::new()];
        }
        if let Some(node) = config.compute_node {
            for pimm in 0..2u8 {
                if node.pimm_mask & (1 << pimm) != 0 {
                    let serial = format!("EMUD{:02}", node.index * 2 + pimm);
                    records[1 + pimm as usize] = [chassis.clone(), board(node.pimm, &serial, None, None), Vec::new()];
                }
            }
        }
        if let Some(graphics) = config.graphics_board {
            records[config.graphics_component.min(15)][1] = board(graphics, "EMUN00", None, None);
        }
        let powered = config.auto_power;
        let port = config.node_position << 5;
        Self {
            config,
            queue,
            frame: Vec::new(),
            in_frame: false,
            escape: false,
            overflow: false,
            records,
            actions: Vec::new(),
            output: Vec::new(),
            powered,
            console: powered,
            escaped: false,
            command: Vec::new(),
            port,
            events: None,
            power_down_pending: false,
            router: std::array::from_fn(|_| None),
        }
    }
    /// The protocol side for a snapshot: the frame being received, the console and power state,
    /// the event subchannel, the router messages being reassembled, and the reply bytes queued
    /// for the UART. The identity records and configuration are rebuilt from the machine's
    /// configuration; the actions and console output are drained by every call that makes them.
    pub fn save(&self) -> toml::Value {
        use crate::snapshot::StateTable;
        let router: Vec<toml::Value> = self
            .router
            .iter()
            .enumerate()
            .filter_map(|(channel, a)| {
                let a = a.as_ref()?;
                Some(
                    StateTable::new()
                        .u8("channel", channel as u8)
                        .u8("fragment_count", a.fragment_count)
                        .u8("fragments_left", a.fragments_left)
                        .u64("first_length", a.first_length as u64)
                        .u64("expected", a.expected as u64)
                        .u64("received", a.received as u64)
                        .u8s("data", &a.data)
                        .build(),
                )
            })
            .collect();
        let queue: Vec<u8> = self.queue.lock().iter().copied().collect();
        StateTable::new()
            .u8s("frame", &self.frame)
            .bool("in_frame", self.in_frame)
            .bool("escape", self.escape)
            .bool("overflow", self.overflow)
            .bool("powered", self.powered)
            .bool("console", self.console)
            .bool("escaped", self.escaped)
            .u8s("command", &self.command)
            .u8("port", self.port)
            .bool("events_on", self.events.is_some())
            .u8("events", self.events.unwrap_or(0))
            .bool("power_down_pending", self.power_down_pending)
            .value("router", toml::Value::Array(router))
            .u8s("queue", &queue)
            .build()
    }

    /// Replace the protocol state with a saved one, checked first: a refused load changes nothing.
    pub fn load(&mut self, v: &toml::Value) -> Result<(), String> {
        use crate::snapshot::{field, field_bool, field_bytes, field_u64, field_u8};
        let frame = field_bytes(v, "frame")?;
        if frame.len() > 258 {
            return Err(format!("frame: {} bytes, more than a frame", frame.len()));
        }
        let command = field_bytes(v, "command")?;
        if command.len() > 255 {
            return Err(format!("command: {} bytes, more than a line", command.len()));
        }
        let queue = field_bytes(v, "queue")?;
        if queue.len() > 4096 {
            return Err(format!("queue: {} bytes, more than the queue holds", queue.len()));
        }
        let mut router: [Option<RouterAssembly>; 32] = std::array::from_fn(|_| None);
        let toml::Value::Array(saved) = field(v, "router")? else {
            return Err("router: expected a list".into());
        };
        for a in saved {
            let channel = usize::from(field_u8(a, "channel")?);
            let slot = router.get_mut(channel).ok_or_else(|| format!("router: channel {channel} out of range"))?;
            let data = field_bytes(a, "data")?;
            let len = |key: &str| -> Result<usize, String> {
                let n = field_u64(a, key)?;
                usize::try_from(n).ok().filter(|&n| n <= ROUTER_MAX_FRAGMENT).ok_or_else(|| format!("router: {key} {n} too long"))
            };
            let (first_length, expected, received) = (len("first_length")?, len("expected")?, len("received")?);
            if data.len() > ROUTER_MAX_FRAGMENT || received > expected || first_length > data.len() {
                return Err(format!("router: channel {channel}'s message is inconsistent"));
            }
            *slot = Some(RouterAssembly {
                fragment_count: field_u8(a, "fragment_count")?,
                fragments_left: field_u8(a, "fragments_left")?,
                first_length,
                expected,
                received,
                data,
            });
        }
        let flags = ["in_frame", "escape", "overflow", "powered", "console", "escaped", "power_down_pending"]
            .map(|key| field_bool(v, key));
        let [in_frame, escape, overflow, powered, console, escaped, power_down_pending] = flags;
        let port = field_u8(v, "port")?;
        let events = field_bool(v, "events_on")?.then(|| field_u8(v, "events")).transpose()?;
        let (in_frame, escape, overflow, powered, console, escaped, power_down_pending) =
            (in_frame?, escape?, overflow?, powered?, console?, escaped?, power_down_pending?);
        self.in_frame = in_frame;
        self.escape = escape;
        self.overflow = overflow;
        self.powered = powered;
        self.console = console;
        self.escaped = escaped;
        self.power_down_pending = power_down_pending;
        self.frame = frame;
        self.command = command;
        self.port = port;
        self.events = events;
        self.router = router;
        self.actions.clear();
        self.output.clear();
        let mut q = self.queue.lock();
        q.clear();
        q.extend(queue);
        Ok(())
    }

    pub fn reset(&mut self) {
        // The event subchannel survives the controller's local boot if it is
        // one of the operating system's. The UART and packet parser reset.
        let events = self.events.filter(|&channel| channel >= 4);
        let records = std::mem::replace(
            &mut self.records,
            std::array::from_fn(|_| std::array::from_fn(|_| Vec::new())),
        );
        let queue = self.queue.clone();
        queue.lock().clear();
        *self = Self::new(self.config.clone(), queue);
        self.events = events;
        self.records = records;
    }
    fn emit(&mut self, payload: &[u8]) {
        if payload.len() > 128 {
            crate::dlog!(LogModule::L1, "L1 reply exceeds frame capacity");
            return;
        }
        let bytes = encode(payload);
        let mut queue = self.queue.lock();
        if queue.len() + bytes.len() <= 4096 {
            queue.extend(bytes);
        } else {
            crate::dlog!(LogModule::L1, "L1 receive queue full");
        }
    }
    fn reply(&mut self, channel: u8, code: i32, count: u8, fields: &[u8]) {
        let mut p = vec![0x20 | channel];
        p.extend_from_slice(&code.to_be_bytes());
        p.push(count);
        p.extend_from_slice(fields);
        self.emit(&p);
    }
    pub fn parse(&mut self, mut byte: u8) {
        if byte == 0x7e {
            if self.in_frame
                && !self.escape
                && !self.overflow
                && self.frame.len() >= 3
                && self.frame.iter().fold(0xffff, |v, b| fcs(v, *b)) == 0xf0b8
            {
                let payload = self.frame[..self.frame.len() - 2].to_vec();
                self.request(&payload);
            }
            self.in_frame = true;
            self.escape = false;
            self.overflow = false;
            self.frame.clear();
            return;
        }
        if !self.in_frame || self.overflow {
            return;
        }
        if byte == 0x7d {
            self.escape = true;
            return;
        }
        if self.escape {
            byte ^= 0x20;
            self.escape = false;
        }
        if self.frame.len() == 258 {
            self.overflow = true;
        } else {
            self.frame.push(byte);
        }
    }
    fn eeprom(&mut self, channel: u8, a: &[&[u8]]) {
        if a.len() < 4 || a[..4].iter().any(|v| v[0] != 0) {
            self.reply(channel, -100, 0, &[]);
            return;
        }
        let component = word(&a[0][1..]) as usize;
        let area = word(&a[1][1..]);
        let offset = word(&a[2][1..]) as usize;
        let requested = word(&a[3][1..]) as usize;
        if component >= 16 || self.records[component].iter().all(Vec::is_empty) {
            self.reply(channel, -104, 0, &[]);
            return;
        }
        if area > 4 {
            self.reply(channel, -105, 0, &[]);
            return;
        }
        let index = match area {
            1 => 0,
            2 => 1,
            4 => 2,
            _ => {
                self.reply(channel, -104, 0, &[]);
                return;
            }
        };
        let record = &self.records[component][index];
        if record.is_empty() {
            self.reply(channel, -104, 0, &[]);
            return;
        }
        let checksum_len = if area == 4 {
            record.len().min(64)
        } else {
            record.len()
        };
        if record[..checksum_len]
            .iter()
            .fold(0u8, |s, b| s.wrapping_add(*b))
            != 0
        {
            self.reply(channel, -107, 0, &[]);
            return;
        }
        if offset >= record.len() {
            self.reply(channel, -105, 0, &[]);
            return;
        }
        let len = requested.min(record.len() - offset);
        if len > 116 {
            crate::dlog!(LogModule::L1, "L1 EEPROM reply exceeds frame capacity");
            self.reply(channel, -105, 0, &[]);
            return;
        }
        let mut fields = ints(&[(record.len() - offset - len) as u32]);
        if requested != 0 {
            fields.push(0x80 | len as u8);
            fields.extend_from_slice(&record[offset..offset + len]);
        }
        self.reply(channel, 0, if requested == 0 { 1 } else { 2 }, &fields);
    }
    fn request(&mut self, p: &[u8]) {
        let channel = p[0] & 31;
        if self.config.router
            && p.len() >= 7
            && p[0] & 0xe0 == 0
            && word(&p[1..]) == 0
            && p[5] == 0x30
            && matches!(p[6], 1..=3)
        {
            self.router_chunk(p);
            return;
        }
        if p[0] & 0xe0 == 0x40 {
            self.port = (self.port & 0x60) | channel;
            if self.console && self.powered {
                self.output.extend_from_slice(&p[1..]);
            } else {
                crate::dlog!(LogModule::L1, "L1 console output while operator is in L1 mode");
            }
            return;
        }
        if p[0] & 0xe0 != 0 || p.len() < 7 {
            return;
        }
        let address = word(&p[1..]);
        let cmd = u16::from_be_bytes([p[5], p[6]]);
        let key = address >> 12;
        let attached = (key == ATTACHED_KEY).then_some(self.config.attached).flatten();
        if attached.is_none() && key != 0xffff && key != ((self.config.rack << 6) | self.config.bay) {
            crate::dlog!(LogModule::L1, "L1 unsupported destination {address:#x}");
            self.emit(&[0x20 | channel, 255, 255, 255, 255, 0, 0, 0, 8]);
            return;
        }
        let count = if p.len() == 7 { 0 } else { p[7] };
        let raw = if p.len() > 8 { &p[8..] } else { &[] };
        let task = address & 31;
        if task != 6 && task != 3 {
            crate::dlog!(LogModule::L1, "L1 unsupported task {task}");
            return;
        }
        let Some(a) = arguments(raw, count) else {
            self.reply(channel, -100, 0, &[]);
            return;
        };
        if task == 3 {
            if a.len() != 1 || a[0][0] != 1 {
                self.reply(channel, -100, 0, &[]);
                return;
            }
            let text = String::from_utf8_lossy(&a[0][1..a[0].len() - 1]);
            let (code, output) = self.run_line(&text, false);
            let mut fields = Vec::new();
            let mut n = 0;
            for line in output.split("\r\n").filter(|s| !s.is_empty()) {
                if fields.len() + line.len() + 2 > 121 {
                    break;
                }
                text_field(&mut fields, line.as_bytes());
                n += 1;
            }
            self.reply(channel, code, n, &fields);
            return;
        }
        let mut values = Vec::new();
        let mut fields = Vec::new();
        let mut field_count = 0;
        let mut error = 0;
        // Requests that neither the stock PROM nor IRIX sends are refused
        // as unknown, and logged.
        match cmd {
            // No debug switch set.
            1 => values.push(0),
            3 => {
                if let Some(brick) = attached {
                    values.extend([(self.config.rack << 6) | brick.bay, brick.type_code]);
                } else if self.config.type_code == 0 {
                    error = -104;
                } else {
                    values.extend([
                        (self.config.rack << 6) | self.config.bay,
                        self.config.type_code,
                    ]);
                }
            }
            4 => {
                if let Some(serial) = &self.config.brick_serial {
                    text_field(&mut fields, serial.as_bytes());
                    field_count = 1;
                } else {
                    error = -104;
                }
            }
            5 => {
                if let Some(rev) = self.config.revision {
                    values.extend(rev);
                } else {
                    crate::dlog!(LogModule::L1, "L1 revision metadata not configured");
                    error = -104;
                }
            }
            6 => {
                self.eeprom(channel, &a);
                return;
            }
            // Without a configured serial: the station address as twelve uppercase hex digits in
            // address order, no separators or OUI, which the stock PROM converts straight back into
            // the Ethernet address.
            8 => {
                let serial = self.config.system_serial.clone().unwrap_or_else(|| {
                    self.config.mac.iter().map(|b| format!("{b:02X}")).collect()
                });
                text_field(&mut fields, serial.as_bytes());
                field_count = 1;
            }
            // Not partitioned.
            9 => values.push(0),
            // The PROM's I/O interface set-up: the port-speed word, and the
            // letter of the brick on the XIO cable.
            0xa => values.extend([self.config.port_speed_first, self.config.attached.map_or(0, |brick| brick.type_code)]),
            // Zero: the PROM's partition check goes no further.
            0xb => values.push(0),
            // Ports 1 to 4 of the attached bricks, a rack-and-bay word and a type letter each. An
            // I/O brick's controller lists the asking C-brick at port 1 and a G-brick at port 2.
            0xc => match attached {
                Some(brick) => {
                    let named = |bay: u32| (self.config.rack << 6) | bay;
                    values.extend([named(self.config.bay), self.config.type_code]);
                    values.extend(brick.graphics_bay.map_or([0, 0], |bay| [named(bay), u32::from(b'G')]));
                    values.extend([0; 4]);
                }
                None => values.extend([0; 8]),
            },
            0xe => values.push((self.port >> 5) as u32 & 3),
            0x1007 => {
                if a.is_empty() {
                    error = -100;
                } else if a[0][0] != 0 {
                    error = -105;
                } else {
                    self.events = Some(word(&a[0][1..]) as u8);
                }
            }
            0x1009 => {
                if a.len() < 2 {
                    error = -100;
                } else if a[0][0] != 0 || a[1][0] != 0 || word(&a[1][1..]) & 15 > 2 {
                    error = -105;
                }
            }
            0x100a => self.events = None,
            0x100c => {
                if a.len() != 2 {
                    error = -100;
                }
            }
            0x2001 | 0x2005 | 0x2006 => {
                self.reply(channel, 0, 0, &[]);
                match cmd {
                    0x2001 => self.reset_node(),
                    0x2005 => self.power_down(true, false),
                    _ => {
                        self.power_down(false, false);
                        self.power_up(true);
                    }
                }
                return;
            }
            // The expander byte, which IRIX's VPro driver asks for, is only
            // on router and I/O bricks: refused on this one.
            0x2007 | 0x2008 => error = -108,
            _ => {
                crate::dlog!(LogModule::L1, "L1 unsupported request {cmd:#x}");
                error = -101;
            }
        }
        if !values.is_empty() {
            field_count = values.len() as u8;
            fields = ints(&values);
        }
        self.reply(channel, error, field_count, &fields);
    }
    /// The router replies are chunked and reassembled with the same three
    /// commands; a malformed chunk drops the pending message.
    fn router_chunk(&mut self, p: &[u8]) {
        let channel = p[0] & 0x1f;
        let slot = usize::from(channel);
        if p.len() < 10 {
            crate::dlog!(LogModule::L1, "L1 malformed router chunk");
            return;
        }
        let command = u16::from_be_bytes([p[5], p[6]]);
        let payload = &p[10..];
        let fragment_length = u16::from_be_bytes([p[8], p[9]]) as usize;
        match command {
            0x3001 => {
                let fragments = p[7];
                if self.router[slot].take().is_some() {
                    crate::dlog!(LogModule::L1, "L1 replacing pending router request");
                }
                if fragments == 0
                    || fragments >= 128
                    || fragment_length == 0
                    || fragment_length > ROUTER_MAX_FRAGMENT
                    || payload.len() > fragment_length
                {
                    crate::dlog!(LogModule::L1, "L1 unsupported router message start");
                    return;
                }
                self.router[slot] = Some(RouterAssembly {
                    fragment_count: fragments,
                    fragments_left: fragments,
                    first_length: 0,
                    expected: fragment_length,
                    received: payload.len(),
                    data: payload.to_vec(),
                });
            }
            0x3002 => {
                let ok = self.router[slot].as_ref().is_some_and(|a| {
                    a.fragments_left != 0
                        && a.received == a.expected
                        && fragment_length != 0
                        && fragment_length <= ROUTER_MAX_FRAGMENT - a.data.len()
                        && payload.len() <= fragment_length
                });
                let Some(a) = self.router[slot].as_mut().filter(|_| ok) else {
                    self.router[slot] = None;
                    crate::dlog!(LogModule::L1, "L1 invalid router next fragment");
                    return;
                };
                a.expected = fragment_length;
                a.received = payload.len();
                a.data.extend_from_slice(payload);
            }
            _ => {
                let ok = self.router[slot].as_ref().is_some_and(|a| {
                    a.received != a.expected
                        && payload.len() <= a.expected - a.received
                        && payload.len() <= ROUTER_MAX_FRAGMENT - a.data.len()
                });
                let Some(a) = self.router[slot].as_mut().filter(|_| ok) else {
                    self.router[slot] = None;
                    crate::dlog!(LogModule::L1, "L1 router continuation without valid message");
                    return;
                };
                a.received += payload.len();
                a.data.extend_from_slice(payload);
            }
        }
        self.router_complete(channel);
    }
    fn router_complete(&mut self, channel: u8) {
        let slot = usize::from(channel);
        let Some(a) = self.router[slot].as_mut() else { return };
        if a.received != a.expected {
            return;
        }
        if a.first_length == 0 {
            a.first_length = a.data.len();
        }
        a.fragments_left -= 1;
        if a.fragments_left != 0 {
            return;
        }
        let a = self.router[slot].take().unwrap();
        // Only the single-fragment layout has a known descriptor mapping.
        if a.fragment_count == 1 {
            self.router_reply(channel, &a.data[..a.first_length], a.fragment_count);
        } else {
            crate::dlog!(LogModule::L1, "L1 multi-fragment router dispatch is unsupported");
        }
    }
    fn router_reply(&mut self, channel: u8, request: &[u8], fragment_count: u8) {
        let Some(type_name) = router_type_name(self.config.type_code) else {
            crate::dlog!(LogModule::L1, "L1 unsupported or malformed router request");
            return;
        };
        let n = request.len();
        // Fixed header, an all-zero scalar block, then the string descriptor
        // (kind 0x0a, 1) carrying the interpreter command.
        let well_formed = n >= 37
            && usize::from(u16::from_be_bytes([request[0], request[1]])) == n
            && request[2] == 2
            && request[3] == 0
            && request[5] == 0x80 | fragment_count
            && request[6] == 0
            && request[7] == 0
            && word(&request[8..]) == 0x0fff_f003
            && request[16] == 2
            && request[20..28] == [0; 8]
            && request[28] == 0x0a
            && request[29] == 1
            && word(&request[32..]) == 52
            && usize::from(u16::from_be_bytes([request[30], request[31]])) == n - 36
            && request[n - 1] == 0;
        if !well_formed {
            crate::dlog!(LogModule::L1, "L1 unsupported or malformed router request");
            return;
        }
        // The captured form has one trailing space; the plain spelling is
        // accepted too. Anything else is refused.
        if !matches!(&request[36..], b"brick\0" | b"brick \0") {
            crate::dlog!(LogModule::L1, "L1 router command interpreter operation refused");
            return;
        }
        // The node is not partitioned (see request 9).
        let partition = "none";
        let serial = self.config.brick_serial.as_deref().unwrap_or("(null)");
        let mut text = format!(
            "rack: {:03}, slot: {:02}, partition: {partition}, type: {type_name} \
             [?MB flash], serial:{serial}, source: OTHER\n\n",
            self.config.rack, self.config.bay
        )
        .into_bytes();
        text.push(0);
        let total = 36 + text.len();
        let node_id = (self.config.rack << 6) | self.config.bay;
        let mut response = vec![0u8; 36];
        response[..2].copy_from_slice(&(total as u16).to_be_bytes());
        response[2] = 2;
        response[4] = request[4];
        response[5] = 0x81;
        response[6] = 1;
        // The reply goes back to the requesting channel on this node.
        response[8..12].copy_from_slice(&((node_id << 12) | (u32::from(channel) << 5) | 0x15).to_be_bytes());
        response[12..16].copy_from_slice(&((node_id << 12) | 3).to_be_bytes());
        response[16] = 2;
        response[17] = request[17];
        response[18..20].copy_from_slice(&request[18..20]);
        response[28] = 0x0a;
        response[29] = 1;
        response[30..32].copy_from_slice(&(text.len() as u16).to_be_bytes());
        response[32..36].copy_from_slice(&0x34u32.to_be_bytes());
        response.extend_from_slice(&text);
        if total > ROUTER_MAX_FRAGMENT {
            crate::dlog!(LogModule::L1, "L1 router brick response exceeds fragment limit");
            return;
        }
        for (i, part) in response.chunks(ROUTER_CHUNK_DATA).enumerate() {
            let mut chunk = vec![0x20 | channel, 0, 0, 0, 0, 0x30, if i == 0 { 1 } else { 3 }];
            if i == 0 {
                chunk.push(1);
                chunk.extend_from_slice(&(total as u16).to_be_bytes());
            } else {
                chunk.extend_from_slice(&[0, 0, 0]);
            }
            chunk.extend_from_slice(part);
            self.emit(&chunk);
        }
    }
    fn reset_node(&mut self) {
        if self.powered {
            self.actions.push(L1Event::Reset);
        }
    }
    fn power_down(&mut self, shutdown: bool, confirm: bool) {
        if self.powered {
            if confirm && !self.power_down_pending {
                self.power_down_pending = true;
                self.event(
                    0x8000,
                    0,
                    "Power Down: issue 'pwr d' again to immediately power down.",
                );
                return;
            }
            self.power_down_pending = false;
            self.powered = false;
            self.actions.push(L1Event::Power(false));
            if shutdown {
                self.actions.push(L1Event::Shutdown);
            }
        }
    }
    fn power_up(&mut self, restart: bool) {
        self.powered = true;
        self.power_down_pending = false;
        self.port &= 0x60;
        self.console = true;
        self.actions.push(L1Event::Power(true));
        if restart {
            self.actions.push(L1Event::Reset);
        }
    }
    pub fn event(&mut self, code: u32, number: u32, text: &str) {
        let Some(channel) = self.events else {
            return;
        };
        let mut p = vec![0x40 | (channel & 31)];
        p.extend_from_slice(
            &((self.config.rack << 18) | (self.config.bay << 12) | 4).to_be_bytes(),
        );
        p.extend_from_slice(&code.to_be_bytes());
        p.push(2);
        p.extend(ints(&[number]));
        text_field(
            &mut p,
            format!(
                "\r\n{:03}c{:02} ATTN: {text}\r\n",
                self.config.rack, self.config.bay
            )
            .as_bytes(),
        );
        if p.len() <= 127 {
            self.emit(&p);
        }
    }
    fn run_line(&mut self, line: &str, interactive: bool) -> (i32, String) {
        let words = line.split_whitespace().collect::<Vec<_>>();
        let local = if words.first() == Some(&"*") {
            &words[1..]
        } else {
            &words[..]
        };
        match local {
            ["pwr" | "power", "d" | "down"] => {
                self.power_down(true, interactive);
                (0, String::new())
            }
            ["pwr" | "power", "u" | "up"] => {
                if !self.powered {
                    self.power_up(true);
                }
                (0, String::new())
            }
            ["reset"] => {
                self.reset_node();
                (0, String::new())
            }
            ["l1"] => {
                self.escaped = false;
                (0, String::new())
            }
            _ => {
                crate::dlog!(LogModule::L1, "L1 unsupported operator command {line:?}");
                (-1, "ERROR: command not found.\r\n".into())
            }
        }
    }
    fn prompt(&mut self) {
        self.output.extend_from_slice(
            format!("{:03}c{:02}-L1>", self.config.rack, self.config.bay).as_bytes(),
        );
    }
    pub fn console_input(&mut self, byte: u8) {
        if self.console {
            if byte == 0x14 {
                self.console = false;
                self.escaped = true;
                self.output
                    .extend_from_slice(b"escaping to L1 system controller\r\n");
                self.prompt();
            } else if self.powered {
                self.emit(&[self.port & 31, byte]);
            } else {
                crate::dlog!(LogModule::L1, "L1 console input while powered off");
            }
        } else if byte == 4 {
            self.command.clear();
            self.console = true;
        } else if byte == b'\r' || byte == b'\n' {
            let line = String::from_utf8_lossy(&self.command).into_owned();
            self.command.clear();
            let (_, output) = self.run_line(&line, true);
            self.output.extend_from_slice(output.as_bytes());
            if self.escaped {
                self.console = true;
            } else {
                self.prompt();
            }
        } else if byte == 8 || byte == 127 {
            self.command.pop();
        } else if self.command.len() < 255 {
            self.command.push(byte);
        }
    }
}
