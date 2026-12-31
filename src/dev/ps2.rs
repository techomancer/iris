use std::collections::VecDeque;
use std::sync::{Arc, OnceLock};
use parking_lot::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use winit::keyboard::KeyCode;
use std::io::Write;
use crate::traits::{Device, Resettable, Saveable};
use crate::snapshot::{get_field, toml_u8, toml_bool, hex_u8};
use crate::devlog::LogModule;
use crate::config::KeyboardLayout;
use crate::irq::IrqLine;

enum Ps2Source {
    Keyboard,
    Mouse,       // motion packet byte — counted in mouse_queue_bytes
    MouseCmd,    // command-response byte (ACK, BAT, ID) — not counted
}

#[derive(PartialEq)]
enum CommandState {
    Idle,
    SetLeds,
    SetScancodeSet,
    WriteConfig,
    SetTypematic,
    MouseData,  // consuming one data byte for a mouse command (e.g. F3 sample rate, E8 resolution)
    AuxLoop,    // 0xD3: next data-port byte is echoed back as an AUX (mouse-source) byte
    SetKeyMode(u8), // set-3 per-key typematic/break mode
}

struct Ps2State {
    rx_queue: VecDeque<(u8, Ps2Source)>,
    mouse_queue_bytes: usize,
    next_write_is_mouse: bool,
    led_state: u8,
    scancode_set: u8,
    config: u8,           // 8042 controller configuration byte
    command_state: CommandState,
    scanning_enabled: bool,
    mouse_enabled: bool,
    last_read: u8,
    // Mouse mode: 0=standard, 3=IntelliMouse (wheel), 4=Explorer (wheel+5btn)
    mouse_id: u8,
    // Last two sample rates written, to detect knock sequences
    sample_rate_history: [u8; 2],
    /// The mouse command whose data byte comes next (0xF3 rate, 0xE8
    /// resolution), and what they last set: Status Request reports both.
    mouse_param_cmd: u8,
    mouse_rate: u8,
    mouse_res: u8,
    /// Set-3 key modes: bit 0 permits typematic makes, bit 1 permits breaks.
    key_modes: [u8; 256],
    held_keys: [bool; 256],
}

/// The most a mouse packet carries an axis.
const MOUSE_MAX: i32 = 127;

/// A place for the host's keyboard and mouse to go instead of the PS/2 ports,
/// for a machine whose real keyboard and mouse sit on another bus (the
/// I-brick's are USB). The UI and the monitor keep talking to the controller.
pub trait InputSink: Send + Sync {
    fn key(&self, key: KeyCode, pressed: bool);
    /// `buttons` as for [`Ps2Controller::push_mouse_input`], `dy` down-positive.
    fn mouse(&self, buttons: u8, dx: i32, dy: i32, dz: i32);
    fn mouse_enabled(&self) -> bool;
    fn mouse_pending(&self) -> usize;
}

/// Combined PS/2 Keyboard and Mouse Controller
pub struct Ps2Controller {
    /// Where the host's input goes when it does not go to the PS/2 ports.
    sink: OnceLock<Arc<dyn InputSink>>,
    state: Mutex<Ps2State>,
    /// The controller's interrupt: up while a byte waits to be read.
    irq: Option<IrqLine>,
    running: AtomicBool,
    /// Host keyboard shape (`KeyboardLayout as u8`). Host config, not guest
    /// state, so it is not in snapshots.
    layout: AtomicU8,
    /// Whether a keyboard is plugged in. Host config, not guest state, so it
    /// is not in snapshots.
    keyboard: AtomicBool,
    /// Whether an 8042 sits between the keyboard and the guest, so that
    /// command-byte bit 6 translates the keyboard's codes to set 1. Hosts
    /// that reach each device on its own port ([`Self::write_to`]) have no
    /// command byte and never translate.
    has_8042: bool,
}

/// Command-byte bit 6: the 8042 translates keyboard bytes to set 1.
const CTR_XLATE: u8 = 0x40;

/// The 8042's translation of the keyboard's bytes (scan code set 2) to set 1,
/// for the bytes below 0x80. Of the bytes above, the 8042 changes only 0x83
/// (F7) and 0x84 (SysRq); see [`xlate`].
#[rustfmt::skip]
static XLATE_TABLE: [u8; 128] = [
    0xff, 0x43, 0x41, 0x3f, 0x3d, 0x3b, 0x3c, 0x58, 0x64, 0x44, 0x42, 0x40, 0x3e, 0x0f, 0x29, 0x59,
    0x65, 0x38, 0x2a, 0x70, 0x1d, 0x10, 0x02, 0x5a, 0x66, 0x71, 0x2c, 0x1f, 0x1e, 0x11, 0x03, 0x5b,
    0x67, 0x2e, 0x2d, 0x20, 0x12, 0x05, 0x04, 0x5c, 0x68, 0x39, 0x2f, 0x21, 0x14, 0x13, 0x06, 0x5d,
    0x69, 0x31, 0x30, 0x23, 0x22, 0x15, 0x07, 0x5e, 0x6a, 0x72, 0x32, 0x24, 0x16, 0x08, 0x09, 0x5f,
    0x6b, 0x33, 0x25, 0x17, 0x18, 0x0b, 0x0a, 0x60, 0x6c, 0x34, 0x35, 0x26, 0x27, 0x19, 0x0c, 0x61,
    0x6d, 0x73, 0x28, 0x74, 0x1a, 0x0d, 0x62, 0x6e, 0x3a, 0x36, 0x1c, 0x1b, 0x75, 0x2b, 0x63, 0x76,
    0x55, 0x56, 0x77, 0x78, 0x79, 0x7a, 0x0e, 0x7b, 0x7c, 0x4f, 0x7d, 0x4b, 0x47, 0x7e, 0x7f, 0x6f,
    0x52, 0x53, 0x50, 0x4c, 0x4d, 0x48, 0x01, 0x45, 0x57, 0x4e, 0x51, 0x4a, 0x37, 0x49, 0x46, 0x54,
];

/// One keyboard byte as the translating 8042 passes it on.
fn xlate(b: u8) -> u8 {
    match b {
        0x00..=0x7f => XLATE_TABLE[b as usize],
        0x83 => 0x41,
        0x84 => 0x54,
        _ => b,
    }
}

impl Ps2Controller {
    /// A keyboard and a mouse, each on its own port, with no 8042 in front.
    pub fn new(irq: Option<IrqLine>) -> Self {
        Self::build(irq, false)
    }

    /// A keyboard and a mouse behind an 8042 (the Indy's and Indigo2's IOC),
    /// which translates the keyboard's codes while the guest asks it to.
    pub fn new_8042(irq: Option<IrqLine>) -> Self {
        Self::build(irq, true)
    }

    fn build(irq: Option<IrqLine>, has_8042: bool) -> Self {
        Self {
            sink: OnceLock::new(),
            state: Mutex::new(Ps2State {
                rx_queue: VecDeque::new(),
                mouse_queue_bytes: 0,
                next_write_is_mouse: false,
                led_state: 0,
                scancode_set: 2, // Default to Set 2
                config: 0x47,    // Default: kbd IRQ + mouse IRQ + SYS flag
                command_state: CommandState::Idle,
                scanning_enabled: false,  // keyboard starts disabled; PROM enables via 0xF4
                mouse_enabled: false,     // mouse starts disabled; PROM enables via 0xF4
                last_read: 0xAA, // pretend we finished BAT at startup
                mouse_id: 0,
                sample_rate_history: [0, 0],
                mouse_param_cmd: 0,
                mouse_rate: 100,
                mouse_res: 2,
                key_modes: [3; 256],
                held_keys: [false; 256],
            }),
            irq,
            running: AtomicBool::new(false),
            layout: AtomicU8::new(KeyboardLayout::Ansi as u8),
            keyboard: AtomicBool::new(true),
            has_8042,
        }
    }

    /// Queue bytes from the keyboard, as one sequence, through the 8042's
    /// translation when it is on. Translating, the 8042 swallows a break
    /// prefix (0xF0) and sets bit 7 of the byte after it instead.
    fn queue_kbd(&self, state: &mut Ps2State, bytes: &[u8]) {
        let translate = self.has_8042 && state.config & CTR_XLATE != 0;
        let mut brk = 0;
        for &b in bytes {
            let out = if !translate {
                b
            } else if b == 0xF0 {
                brk = 0x80;
                continue;
            } else {
                let t = xlate(b) | brk;
                brk = 0;
                t
            };
            if crate::devlog::devlog_is_active(LogModule::Ps2) {
                dlog!(LogModule::Ps2, "PS2: Pushed KB byte {:02x}", out);
            }
            state.rx_queue.push_back((out, Ps2Source::Keyboard));
        }
    }

    /// Send the host's keys and pointer to `sink` from now on. Once, at build.
    pub fn redirect_input(&self, sink: Arc<dyn InputSink>) {
        assert!(self.sink.set(sink).is_ok(), "input redirected twice");
    }

    /// Unplug the keyboard: its commands go unanswered and the host's keys go nowhere. The mouse stays.
    pub fn unplug_keyboard(&self) {
        self.keyboard.store(false, Ordering::Relaxed);
    }

    pub fn has_keyboard(&self) -> bool {
        self.keyboard.load(Ordering::Relaxed)
    }

    /// Set the host keyboard's physical shape; see [`KeyboardLayout`].
    pub fn set_layout(&self, layout: KeyboardLayout) {
        self.layout.store(layout as u8, Ordering::Relaxed);
    }

    /// Update interrupt state based on queue status
    fn update_interrupt(&self) {
        if let Some(line) = &self.irq {
            let state = self.state.lock();
            let len = state.rx_queue.len();
            drop(state);
            line.set(len > 0);
        }
    }

    /// Read a byte from the data port (0x40)
    pub fn read_data(&self) -> u8 {
        let mut state = self.state.lock();
        let val = if let Some((byte, src)) = state.rx_queue.pop_front() {
            if matches!(src, Ps2Source::Mouse) { state.mouse_queue_bytes -= 1; }
            state.last_read = byte;
            byte
        } else {
            state.last_read
        };
        drop(state);
        if crate::devlog::devlog_is_active(LogModule::Ps2) {
            dlog!(LogModule::Ps2, "PS2: Read Data -> {:02x}", val);
        }
        self.update_interrupt();
        val
    }

    /// Write a byte to the data port (0x40)
    pub fn write_data(&self, val: u8) {
        let mut state = self.state.lock();
        let dbg = crate::devlog::devlog_is_active(LogModule::Ps2);
        if state.command_state == CommandState::AuxLoop {
            if dbg { dlog!(LogModule::Ps2, "PS2: AUX Loopback (0xD3) echo <- {:02x}", val); }
            state.rx_queue.push_back((val, Ps2Source::MouseCmd));
            state.command_state = CommandState::Idle;
            drop(state);
            self.update_interrupt();
            return;
        }
        if state.next_write_is_mouse {
            // A mouse drops what it had left to send when a command arrives,
            // so its answer is the next thing the guest reads. IRIX looks for
            // the mouse behind at most 18 bytes of old movement, and one it
            // does not find then stays missing until the next boot.
            state.rx_queue.retain(|(_, src)| !matches!(src, Ps2Source::Mouse));
            state.mouse_queue_bytes = 0;
            if state.command_state == CommandState::MouseData {
                if dbg { dlog!(LogModule::Ps2, "PS2: Mouse data <- {:02x}", val); }
                dlog!(LogModule::Ps2, "PS2: Mouse Set Sample Rate value <- {:02x} (history: [{:02x}, {:02x}])",
                    val, state.sample_rate_history[0], state.sample_rate_history[1]);
                state.rx_queue.push_back((0xFA, Ps2Source::MouseCmd));
                if state.mouse_param_cmd == 0xE8 {
                    // Resolution, not a rate: it must not count towards a knock.
                    state.mouse_res = val & 3;
                    state.command_state = CommandState::Idle;
                    state.next_write_is_mouse = false;
                    drop(state);
                    self.update_interrupt();
                    return;
                }
                state.mouse_rate = val;
                // Track sample rate history to detect knock sequences.
                let prev = state.sample_rate_history[1];
                state.sample_rate_history[1] = state.sample_rate_history[0];
                state.sample_rate_history[0] = val;
                // 200→100→80: standard→IntelliMouse (ID 0x03)
                if prev == 200 && state.sample_rate_history[1] == 100 && val == 80 {
                    state.mouse_id = 3;
                    if dbg { dlog!(LogModule::Ps2, "PS2: IntelliMouse mode activated (ID=0x03)"); }
                // 200→200→80: IntelliMouse→Explorer (ID 0x04), only if already 0x03
                } else if prev == 200 && state.sample_rate_history[1] == 200 && val == 80 && state.mouse_id == 3 {
                    state.mouse_id = 4;
                    if dbg { dlog!(LogModule::Ps2, "PS2: IntelliMouse Explorer activated (ID=0x04)"); }
                }
                state.command_state = CommandState::Idle;
                state.next_write_is_mouse = false;
            } else {
                state.rx_queue.push_back((0xFA, Ps2Source::MouseCmd)); // ACK
                match val {
                    0xFF => {
                        if dbg { dlog!(LogModule::Ps2, "PS2: Mouse Reset <- {:02x}", val); }
                        if dbg { dlog!(LogModule::Ps2, "PS2: Mouse Reset (mouse_id={} -> 0)", state.mouse_id); }
                        state.mouse_enabled = false;
                        state.mouse_id = 0;
                        state.sample_rate_history = [0, 0];
                        state.mouse_rate = 100;
                        state.mouse_res = 2;
                        state.rx_queue.push_back((0xAA, Ps2Source::MouseCmd)); // BAT Success
                        state.rx_queue.push_back((0x00, Ps2Source::MouseCmd)); // ID
                        state.next_write_is_mouse = false;
                    }
                    0xF6 => {
                        if dbg { dlog!(LogModule::Ps2, "PS2: Mouse Set Defaults <- {:02x}", val); }
                        if dbg { dlog!(LogModule::Ps2, "PS2: Mouse Set Defaults (mouse_id={} preserved)", state.mouse_id); }
                        state.mouse_enabled = false;
                        // 0xF6 resets operating params (rate, resolution, scaling) but not
                        // the negotiated device mode — a real IntelliMouse stays in 4-byte
                        // mode through Set Defaults. Only 0xFF (Reset) clears it.
                        state.sample_rate_history = [0, 0];
                        state.mouse_rate = 100;
                        state.mouse_res = 2;
                        state.next_write_is_mouse = false;
                    }
                    0xF5 => {
                        if dbg { dlog!(LogModule::Ps2, "PS2: Mouse Disable Data Reporting <- {:02x}", val); }
                        state.mouse_enabled = false;
                        state.next_write_is_mouse = false;
                    }
                    0xF4 => {
                        if dbg { dlog!(LogModule::Ps2, "PS2: Mouse Enable Data Reporting <- {:02x}", val); }
                        state.mouse_enabled = true;
                        state.next_write_is_mouse = false;
                    }
                    0xF2 => {
                        if dbg { dlog!(LogModule::Ps2, "PS2: Mouse Read ID <- {:02x}", val); }
                        let id = state.mouse_id;
                        if dbg { dlog!(LogModule::Ps2, "PS2: Mouse Read ID -> 0x{:02x}", id); }
                        state.rx_queue.push_back((id, Ps2Source::MouseCmd));
                        state.next_write_is_mouse = false;
                    }
                    0xF3 => {
                        if dbg { dlog!(LogModule::Ps2, "PS2: Mouse Set Sample Rate <- {:02x}", val); }
                        state.mouse_param_cmd = 0xF3;
                        state.command_state = CommandState::MouseData;
                    }
                    0xE8 => {
                        if dbg { dlog!(LogModule::Ps2, "PS2: Mouse Set Resolution <- {:02x}", val); }
                        state.mouse_param_cmd = 0xE8;
                        state.command_state = CommandState::MouseData;
                    }
                    0xE9 => {
                        // Status Request: ACK, then three bytes. Drivers that
                        // probe for touchpads (OpenBSD's pms: E8 00 x4, then E9)
                        // wait for all of them.
                        if dbg { dlog!(LogModule::Ps2, "PS2: Mouse Status Request <- {:02x}", val); }
                        let status = if state.mouse_enabled { 0x20 } else { 0x00 };
                        let (res, rate) = (state.mouse_res, state.mouse_rate);
                        state.rx_queue.push_back((status, Ps2Source::MouseCmd));
                        state.rx_queue.push_back((res, Ps2Source::MouseCmd));
                        state.rx_queue.push_back((rate, Ps2Source::MouseCmd));
                        state.next_write_is_mouse = false;
                    }
                    _ => {
                        if dbg { dlog!(LogModule::Ps2, "PS2: Mouse unsupported <- {:02x}", val); }
                        state.next_write_is_mouse = false;
                    }
                }
            }
        } else if !self.has_keyboard() && !matches!(state.command_state, CommandState::WriteConfig | CommandState::MouseData) {
            // Nothing answers a keyboard command with no keyboard to hear it.
            return;
        } else {
            // Set-3 per-key mode commands accept scan codes until the next
            // command. IRIX exempts Caps Lock and Num Lock from typematic.
            if let CommandState::SetKeyMode(mode) = state.command_state {
                if val < 0xED {
                    state.key_modes[val as usize] = mode;
                    state.rx_queue.push_back((0xFA, Ps2Source::Keyboard));
                    drop(state);
                    self.update_interrupt();
                    return;
                }
                state.command_state = CommandState::Idle;
            }
            match state.command_state {
                CommandState::Idle => match val {
                    0xFF => {
                        if dbg { dlog!(LogModule::Ps2, "PS2: Keyboard Reset <- {:02x}", val); }
                        state.rx_queue.clear(); state.mouse_queue_bytes = 0;
                        state.led_state = 0;
                        state.scancode_set = 2;
                        state.key_modes = [3; 256];
                        state.held_keys = [false; 256];
                        state.scanning_enabled = true; // a keyboard scans after its self-test until Disable (0xF5)
                        state.command_state = CommandState::Idle;
                        state.rx_queue.push_back((0xFA, Ps2Source::Keyboard)); // ACK
                        state.rx_queue.push_back((0xAA, Ps2Source::Keyboard)); // BAT Success
                    }
                    0xED => {
                        if dbg { dlog!(LogModule::Ps2, "PS2: Keyboard Set LEDs <- {:02x}", val); }
                        state.rx_queue.push_back((0xFA, Ps2Source::Keyboard));
                        state.command_state = CommandState::SetLeds;
                    }
                    0xF0 => {
                        if dbg { dlog!(LogModule::Ps2, "PS2: Keyboard Set/Get Scancode Set <- {:02x}", val); }
                        state.rx_queue.push_back((0xFA, Ps2Source::Keyboard));
                        state.command_state = CommandState::SetScancodeSet;
                    }
                    0xF4 => {
                        if dbg { dlog!(LogModule::Ps2, "PS2: Keyboard Enable Scanning <- {:02x}", val); }
                        state.scanning_enabled = true;
                        state.rx_queue.push_back((0xFA, Ps2Source::Keyboard));
                    }
                    0xF5 => {
                        if dbg { dlog!(LogModule::Ps2, "PS2: Keyboard Disable Scanning <- {:02x}", val); }
                        state.scanning_enabled = false;
                        state.rx_queue.push_back((0xFA, Ps2Source::Keyboard));
                    }
                    0xF3 | 0x14 => {
                        if dbg { dlog!(LogModule::Ps2, "PS2: Keyboard Set Typematic Rate/Delay <- {:02x}", val); }
                        state.rx_queue.push_back((0xFA, Ps2Source::Keyboard));
                        state.command_state = CommandState::SetTypematic;
                    }
                    0xEE => {
                        if dbg { dlog!(LogModule::Ps2, "PS2: Keyboard Echo <- {:02x}", val); }
                        state.rx_queue.push_back((0xEE, Ps2Source::Keyboard));
                    }
                    0xF2 => {
                        if dbg { dlog!(LogModule::Ps2, "PS2: Keyboard Read ID <- {:02x}", val); }
                        // Through a translating 8042 the ID reads AB 41.
                        self.queue_kbd(&mut state, &[0xFA, 0xAB, 0x83]);
                    }
                    0xF6 => {
                        if dbg { dlog!(LogModule::Ps2, "PS2: Keyboard Reset to Defaults <- {:02x}", val); }
                        state.key_modes = [3; 256];
                        state.held_keys = [false; 256];
                        state.rx_queue.push_back((0xFA, Ps2Source::Keyboard));
                    }
                    0xF7..=0xFA => {
                        let mode = match val { 0xF7 => 1, 0xF8 => 2, 0xF9 => 0, _ => 3 };
                        state.key_modes.fill(mode);
                        state.rx_queue.push_back((0xFA, Ps2Source::Keyboard));
                    }
                    0xFB..=0xFD => {
                        let mode = match val { 0xFB => 1, 0xFC => 2, _ => 0 };
                        state.command_state = CommandState::SetKeyMode(mode);
                        state.rx_queue.push_back((0xFA, Ps2Source::Keyboard));
                    }
                    0x76 => {
                        if dbg { dlog!(LogModule::Ps2, "PS2: Keyboard Reset to Defaults <- {:02x}", val); }
                        state.rx_queue.push_back((0xFA, Ps2Source::Keyboard));
                    }
                    _ => {
                        if dbg { dlog!(LogModule::Ps2, "PS2: Keyboard unsupported <- {:02x}", val); }
                        state.rx_queue.push_back((0xFA, Ps2Source::Keyboard)); // Default ACK
                    }
                },
                CommandState::SetLeds => {
                    if dbg { dlog!(LogModule::Ps2, "PS2: Keyboard LEDs <- {:02x}", val); }
                    state.led_state = val;
                    state.rx_queue.push_back((0xFA, Ps2Source::Keyboard));
                    state.command_state = CommandState::Idle;
                }
                CommandState::SetScancodeSet => {
                    if val == 0 {
                        if dbg { dlog!(LogModule::Ps2, "PS2: Keyboard Get Scancode Set <- {:02x}", val); }
                        // Translated, sets 1, 2 and 3 read 43, 41 and 3F.
                        let current_set = state.scancode_set;
                        self.queue_kbd(&mut state, &[0xFA, current_set]);
                    } else {
                        if dbg { dlog!(LogModule::Ps2, "PS2: Keyboard Set Scancode Set <- {:02x}", val); }
                        state.scancode_set = val;
                        state.rx_queue.push_back((0xFA, Ps2Source::Keyboard));
                    }
                    state.command_state = CommandState::Idle;
                }
                CommandState::WriteConfig => {
                    if dbg { dlog!(LogModule::Ps2, "PS2: Config <- {:02x}", val); }
                    state.config = val;
                    state.command_state = CommandState::Idle;
                }
                CommandState::SetTypematic => {
                    if dbg { dlog!(LogModule::Ps2, "PS2: Keyboard Typematic <- {:02x}", val); }
                    state.rx_queue.push_back((0xFA, Ps2Source::Keyboard));
                    state.command_state = CommandState::Idle;
                }
                CommandState::MouseData => {
                    if dbg { dlog!(LogModule::Ps2, "PS2: Mouse data <- {:02x}", val); }
                    state.rx_queue.push_back((0xFA, Ps2Source::MouseCmd));
                    state.command_state = CommandState::Idle;
                }
                CommandState::AuxLoop => unreachable!("handled earlier in write_data"),
                CommandState::SetKeyMode(_) => unreachable!("handled before keyboard commands"),
            }
        }
        drop(state);
        self.update_interrupt();
    }

    /// Read from the status port (0x44)
    pub fn read_status(&self) -> u8 {
        let state = self.state.lock();
        let mut status = 0;
        if let Some((_, source)) = state.rx_queue.front() {
            status |= 0x01; // OBF (Output Buffer Full)
            // AUX bit reflects the port a byte arrived from, not whether it's
            // a motion packet — real hardware sets it for mouse command
            // responses (ACK/BAT/ID) too. Command responses (MouseCmd) share
            // this with generalized motion bytes (Mouse) but aren't counted
            // in mouse_queue_bytes, see the Ps2Source doc comments.
            if matches!(source, Ps2Source::Mouse | Ps2Source::MouseCmd) {
                status |= 0x20; // AUX (Mouse Data)
            }
        }
        status |= 0x04; // SYS (System Flag)
        if crate::devlog::devlog_is_active(LogModule::Ps2) {
            dlog!(LogModule::Ps2, "PS2: Read Status -> {:02x}", status);
        }
        status
    }

    /// Write to the command port (0x44)
    pub fn write_command(&self, val: u8) {
        let mut state = self.state.lock();
        match val {
            0xAA => {
                if crate::devlog::devlog_is_active(LogModule::Ps2) {
                    dlog!(LogModule::Ps2, "PS2: Command Self-Test (AA)");
                }
                state.rx_queue.push_back((0x55, Ps2Source::Keyboard)); // controller self-test pass
                if self.has_keyboard() {
                    state.rx_queue.push_back((0xAA, Ps2Source::Keyboard)); // keyboard BAT success
                }
                state.next_write_is_mouse = false;
            }
            0x20 => {
                if crate::devlog::devlog_is_active(LogModule::Ps2) {
                    dlog!(LogModule::Ps2, "PS2: Command Read Config");
                }
                let cfg = state.config;
                state.rx_queue.push_back((cfg, Ps2Source::Keyboard));
            }
            0x60 => {
                if crate::devlog::devlog_is_active(LogModule::Ps2) {
                    dlog!(LogModule::Ps2, "PS2: Command Write Config");
                }
                state.command_state = CommandState::WriteConfig;
            }
            0xD4 => {
                if crate::devlog::devlog_is_active(LogModule::Ps2) {
                    dlog!(LogModule::Ps2, "PS2: Command Write Mouse");
                }
                state.next_write_is_mouse = true;
            }
            0xA7 => {
                // Disable AUX (mouse) port: CTR bit 5 = 1.
                if crate::devlog::devlog_is_active(LogModule::Ps2) {
                    dlog!(LogModule::Ps2, "PS2: Command Disable AUX Port (A7)");
                }
                state.config |= 0x20;
                state.next_write_is_mouse = false;
            }
            0xA8 => {
                // Enable AUX (mouse) port: CTR bit 5 = 0.
                if crate::devlog::devlog_is_active(LogModule::Ps2) {
                    dlog!(LogModule::Ps2, "PS2: Command Enable AUX Port (A8)");
                }
                state.config &= !0x20;
            }
            0xAD => {
                // Disable keyboard port: CTR bit 4 = 1.
                if crate::devlog::devlog_is_active(LogModule::Ps2) {
                    dlog!(LogModule::Ps2, "PS2: Command Disable Keyboard Port (AD)");
                }
                state.config |= 0x10;
                state.next_write_is_mouse = false;
            }
            0xAE => {
                // Enable keyboard port: CTR bit 4 = 0.
                if crate::devlog::devlog_is_active(LogModule::Ps2) {
                    dlog!(LogModule::Ps2, "PS2: Command Enable Keyboard Port (AE)");
                }
                state.config &= !0x10;
            }
            0xD3 => {
                // AUX Loopback: no active multiplexing supported here, so the
                // next byte written to the data port is echoed straight back
                // tagged as AUX/mouse data. This is what i8042_check_mux()'s
                // mux probe actually tests for; leaving it unhandled means the
                // probe byte never comes back and the controller looks wedged.
                if crate::devlog::devlog_is_active(LogModule::Ps2) {
                    dlog!(LogModule::Ps2, "PS2: Command AUX Loopback (D3)");
                }
                state.command_state = CommandState::AuxLoop;
                state.next_write_is_mouse = false;
            }
            _ => {
                if crate::devlog::devlog_is_active(LogModule::Ps2) {
                    dlog!(LogModule::Ps2, "PS2: unsupported command {:02x}", val);
                }
                state.next_write_is_mouse = false;
            }
        }
        drop(state);
        self.update_interrupt();
    }

    /// Type one US-keymap character, independent of the host keyboard shape,
    /// as a press and release with Shift where needed.
    /// `\r` and `\n` are Enter, `\x1b` is Escape and `\x08` Backspace.
    /// False, and nothing sent, if there is no key for it.
    pub fn type_char(&self, ch: char) -> bool {
        let (k, shifted) = match ch {
            '\r' | '\n' => (KeyCode::Enter, false),
            '\x1b' => (KeyCode::Escape, false),
            '\x08' => (KeyCode::Backspace, false),
            c => match ascii_to_keycode(c) {
                Some(k) => k,
                None => return false,
            },
        };
        if shifted { self.push_kb_us(KeyCode::ShiftLeft, true); }
        self.push_kb_us(k, true);
        self.push_kb_us(k, false);
        if shifted { self.push_kb_us(KeyCode::ShiftLeft, false); }
        true
    }

    /// Send a byte straight to the keyboard (`mouse == false`) or the mouse,
    /// for a host with a separate port per device and no 8042 in front (the
    /// SGI O2's MACE). Same device behaviour as the data port, without
    /// controller commands in between.
    pub fn write_to(&self, val: u8, mouse: bool) {
        self.state.lock().next_write_is_mouse = mouse;
        self.write_data(val);
    }

    /// The oldest byte the keyboard (or the mouse) has sent, taken from the
    /// shared queue. For one-port-per-device hosts; see [`Self::write_to`].
    pub fn pop_from(&self, mouse: bool) -> Option<u8> {
        let mut state = self.state.lock();
        let i = state.rx_queue.iter().position(|(_, src)| matches!(src, Ps2Source::Keyboard) != mouse)?;
        let (byte, src) = state.rx_queue.remove(i)?;
        if matches!(src, Ps2Source::Mouse) {
            state.mouse_queue_bytes -= 1;
        }
        drop(state);
        self.update_interrupt();
        Some(byte)
    }

    /// Whether the guest has turned the mouse on: until it has, moves and
    /// clicks are dropped.
    pub fn mouse_enabled(&self) -> bool {
        if let Some(sink) = self.sink.get() {
            return sink.mouse_enabled();
        }
        let state = self.state.lock();
        state.mouse_enabled && state.config & 0x20 == 0
    }

    /// Mouse bytes queued that the guest has not read yet.
    pub fn mouse_pending(&self) -> usize {
        if let Some(sink) = self.sink.get() {
            return sink.mouse_pending();
        }
        self.state.lock().mouse_queue_bytes
    }

    /// Push a scancode byte to the keyboard queue (called from UI)
    pub fn push_kb(&self, key: KeyCode, pressed: bool) {
        self.push_kb_layout(key, pressed, self.layout.load(Ordering::Relaxed));
    }

    /// A synthetic key on a US keyboard, for clipboard/text injection. The
    /// guest still chooses its character map. Physical host input continues
    /// to use `push_kb` and the configured ANSI/ISO/JIS shape, unchanged.
    pub fn push_kb_us(&self, key: KeyCode, pressed: bool) {
        self.push_kb_layout(key, pressed, KeyboardLayout::Ansi as u8);
    }

    fn push_kb_layout(&self, key: KeyCode, pressed: bool, layout: u8) {
        if !self.has_keyboard() { return; }
        if let Some(sink) = self.sink.get() {
            return sink.key(key, pressed);
        }
        if !self.running.load(Ordering::Relaxed) { return; }
        let mut state = self.state.lock();
        if !state.scanning_enabled || state.config & 0x10 != 0 {
            return;
        }

        let mut seq: Vec<u8> = Vec::with_capacity(3);
        match state.scancode_set {
            1 => {
                if let Some(scancode) = self.map_keycode_set1(key) {
                    let val = scancode as u16;
                    if (val & 0xFF00) == 0xE000 {
                        seq.push(0xE0);
                    }
                    seq.push((val & 0xFF) as u8 | if pressed { 0 } else { 0x80 });
                }
            }
            2 => {
                if let Some(scancode) = self.map_keycode_set2(key) {
                    let val = scancode as u16;
                    if (val & 0xFF00) == 0xE000 {
                        seq.push(0xE0);
                    }
                    if !pressed {
                        seq.push(0xF0);
                    }
                    seq.push((val & 0xFF) as u8);
                }
            }
            3 => {
                if let Some(scancode) = self.map_keycode_set3(key, layout) {
                    let val = scancode as u8;
                    let mode = state.key_modes[val as usize];
                    let held = state.held_keys[val as usize];
                    state.held_keys[val as usize] = pressed;
                    // The host supplies typematic makes. X disables them
                    // with F8 and manages repeat itself, including keys
                    // whose repeat applications disable during a drag.
                    if (pressed && held && mode & 1 == 0) || (!pressed && mode & 2 == 0) {
                        return;
                    }
                    if !pressed {
                        seq.push(0xF0);
                    }
                    seq.push(val);
                }
            }
            _ => {}
        }
        self.queue_kbd(&mut state, &seq);
        drop(state);
        self.update_interrupt();
    }

    fn map_keycode_set2(&self, code: KeyCode) -> Option<ScancodeSet2> {
        match code {
            KeyCode::KeyA => Some(ScancodeSet2::A),
            KeyCode::KeyB => Some(ScancodeSet2::B),
            KeyCode::KeyC => Some(ScancodeSet2::C),
            KeyCode::KeyD => Some(ScancodeSet2::D),
            KeyCode::KeyE => Some(ScancodeSet2::E),
            KeyCode::KeyF => Some(ScancodeSet2::F),
            KeyCode::KeyG => Some(ScancodeSet2::G),
            KeyCode::KeyH => Some(ScancodeSet2::H),
            KeyCode::KeyI => Some(ScancodeSet2::I),
            KeyCode::KeyJ => Some(ScancodeSet2::J),
            KeyCode::KeyK => Some(ScancodeSet2::K),
            KeyCode::KeyL => Some(ScancodeSet2::L),
            KeyCode::KeyM => Some(ScancodeSet2::M),
            KeyCode::KeyN => Some(ScancodeSet2::N),
            KeyCode::KeyO => Some(ScancodeSet2::O),
            KeyCode::KeyP => Some(ScancodeSet2::P),
            KeyCode::KeyQ => Some(ScancodeSet2::Q),
            KeyCode::KeyR => Some(ScancodeSet2::R),
            KeyCode::KeyS => Some(ScancodeSet2::S),
            KeyCode::KeyT => Some(ScancodeSet2::T),
            KeyCode::KeyU => Some(ScancodeSet2::U),
            KeyCode::KeyV => Some(ScancodeSet2::V),
            KeyCode::KeyW => Some(ScancodeSet2::W),
            KeyCode::KeyX => Some(ScancodeSet2::X),
            KeyCode::KeyY => Some(ScancodeSet2::Y),
            KeyCode::KeyZ => Some(ScancodeSet2::Z),
            KeyCode::Digit0 => Some(ScancodeSet2::Key0),
            KeyCode::Digit1 => Some(ScancodeSet2::Key1),
            KeyCode::Digit2 => Some(ScancodeSet2::Key2),
            KeyCode::Digit3 => Some(ScancodeSet2::Key3),
            KeyCode::Digit4 => Some(ScancodeSet2::Key4),
            KeyCode::Digit5 => Some(ScancodeSet2::Key5),
            KeyCode::Digit6 => Some(ScancodeSet2::Key6),
            KeyCode::Digit7 => Some(ScancodeSet2::Key7),
            KeyCode::Digit8 => Some(ScancodeSet2::Key8),
            KeyCode::Digit9 => Some(ScancodeSet2::Key9),
            KeyCode::Minus => Some(ScancodeSet2::Minus),
            KeyCode::Equal => Some(ScancodeSet2::Equals),
            KeyCode::BracketLeft => Some(ScancodeSet2::LBracket),
            KeyCode::BracketRight => Some(ScancodeSet2::RBracket),
            KeyCode::Backslash => Some(ScancodeSet2::Backslash),
            KeyCode::IntlBackslash => Some(ScancodeSet2::IntlBackslash),
            KeyCode::IntlRo => Some(ScancodeSet2::IntlRo),
            KeyCode::IntlYen => Some(ScancodeSet2::IntlYen),
            KeyCode::NonConvert => Some(ScancodeSet2::NonConvert),
            KeyCode::Convert => Some(ScancodeSet2::Convert),
            KeyCode::KanaMode => Some(ScancodeSet2::KanaMode),
            KeyCode::Semicolon => Some(ScancodeSet2::Semicolon),
            KeyCode::Quote => Some(ScancodeSet2::Quote),
            KeyCode::Comma => Some(ScancodeSet2::Comma),
            KeyCode::Period => Some(ScancodeSet2::Period),
            KeyCode::Slash => Some(ScancodeSet2::Slash),
            KeyCode::Backquote => Some(ScancodeSet2::Backquote),
            KeyCode::Space => Some(ScancodeSet2::Space),
            KeyCode::Enter => Some(ScancodeSet2::Enter),
            KeyCode::Backspace => Some(ScancodeSet2::Backspace),
            KeyCode::Escape => Some(ScancodeSet2::Esc),
            KeyCode::Tab => Some(ScancodeSet2::Tab),
            KeyCode::ShiftLeft => Some(ScancodeSet2::LShift),
            KeyCode::ShiftRight => Some(ScancodeSet2::RShift),
            KeyCode::ControlLeft => Some(ScancodeSet2::LCtrl),
            KeyCode::ControlRight => Some(ScancodeSet2::RCtrl),
            KeyCode::AltLeft => Some(ScancodeSet2::LAlt),
            KeyCode::AltRight => Some(ScancodeSet2::RAlt),
            KeyCode::ArrowUp => Some(ScancodeSet2::Up),
            KeyCode::ArrowDown => Some(ScancodeSet2::Down),
            KeyCode::ArrowLeft => Some(ScancodeSet2::Left),
            KeyCode::ArrowRight => Some(ScancodeSet2::Right),
            KeyCode::F1 => Some(ScancodeSet2::F1),
            KeyCode::F2 => Some(ScancodeSet2::F2),
            KeyCode::F3 => Some(ScancodeSet2::F3),
            KeyCode::F4 => Some(ScancodeSet2::F4),
            KeyCode::F5 => Some(ScancodeSet2::F5),
            KeyCode::F6 => Some(ScancodeSet2::F6),
            KeyCode::F7 => Some(ScancodeSet2::F7),
            KeyCode::F8 => Some(ScancodeSet2::F8),
            KeyCode::F9 => Some(ScancodeSet2::F9),
            KeyCode::F10 => Some(ScancodeSet2::F10),
            KeyCode::F11 => Some(ScancodeSet2::F11),
            KeyCode::F12 => Some(ScancodeSet2::F12),
            KeyCode::Numpad0 => Some(ScancodeSet2::Keypad0),
            KeyCode::Numpad1 => Some(ScancodeSet2::Keypad1),
            KeyCode::Numpad2 => Some(ScancodeSet2::Keypad2),
            KeyCode::Numpad3 => Some(ScancodeSet2::Keypad3),
            KeyCode::Numpad4 => Some(ScancodeSet2::Keypad4),
            KeyCode::Numpad5 => Some(ScancodeSet2::Keypad5),
            KeyCode::Numpad6 => Some(ScancodeSet2::Keypad6),
            KeyCode::Numpad7 => Some(ScancodeSet2::Keypad7),
            KeyCode::Numpad8 => Some(ScancodeSet2::Keypad8),
            KeyCode::Numpad9 => Some(ScancodeSet2::Keypad9),
            KeyCode::NumpadAdd => Some(ScancodeSet2::KeypadPlus),
            KeyCode::NumpadSubtract => Some(ScancodeSet2::KeypadMinus),
            KeyCode::NumpadMultiply => Some(ScancodeSet2::KeypadStar),
            KeyCode::NumpadDivide => Some(ScancodeSet2::KeypadSlash),
            KeyCode::NumpadDecimal => Some(ScancodeSet2::KeypadPeriod),
            KeyCode::NumpadEnter => Some(ScancodeSet2::KeypadEnter),
            KeyCode::NumLock => Some(ScancodeSet2::NumLock),
            KeyCode::ScrollLock => Some(ScancodeSet2::ScrollLock),
            KeyCode::SuperLeft => Some(ScancodeSet2::LGUI),
            KeyCode::SuperRight => Some(ScancodeSet2::RGUI),
            KeyCode::ContextMenu => Some(ScancodeSet2::Apps),
            KeyCode::Home => Some(ScancodeSet2::Home),
            KeyCode::End => Some(ScancodeSet2::End),
            KeyCode::PageUp => Some(ScancodeSet2::PageUp),
            KeyCode::PageDown => Some(ScancodeSet2::PageDown),
            KeyCode::Insert => Some(ScancodeSet2::Insert),
            KeyCode::Delete => Some(ScancodeSet2::Delete),
            _ => None,
        }
    }

    fn map_keycode_set1(&self, code: KeyCode) -> Option<ScancodeSet1> {
        match code {
            KeyCode::KeyA => Some(ScancodeSet1::A),
            KeyCode::KeyB => Some(ScancodeSet1::B),
            KeyCode::KeyC => Some(ScancodeSet1::C),
            KeyCode::KeyD => Some(ScancodeSet1::D),
            KeyCode::KeyE => Some(ScancodeSet1::E),
            KeyCode::KeyF => Some(ScancodeSet1::F),
            KeyCode::KeyG => Some(ScancodeSet1::G),
            KeyCode::KeyH => Some(ScancodeSet1::H),
            KeyCode::KeyI => Some(ScancodeSet1::I),
            KeyCode::KeyJ => Some(ScancodeSet1::J),
            KeyCode::KeyK => Some(ScancodeSet1::K),
            KeyCode::KeyL => Some(ScancodeSet1::L),
            KeyCode::KeyM => Some(ScancodeSet1::M),
            KeyCode::KeyN => Some(ScancodeSet1::N),
            KeyCode::KeyO => Some(ScancodeSet1::O),
            KeyCode::KeyP => Some(ScancodeSet1::P),
            KeyCode::KeyQ => Some(ScancodeSet1::Q),
            KeyCode::KeyR => Some(ScancodeSet1::R),
            KeyCode::KeyS => Some(ScancodeSet1::S),
            KeyCode::KeyT => Some(ScancodeSet1::T),
            KeyCode::KeyU => Some(ScancodeSet1::U),
            KeyCode::KeyV => Some(ScancodeSet1::V),
            KeyCode::KeyW => Some(ScancodeSet1::W),
            KeyCode::KeyX => Some(ScancodeSet1::X),
            KeyCode::KeyY => Some(ScancodeSet1::Y),
            KeyCode::KeyZ => Some(ScancodeSet1::Z),
            KeyCode::Digit0 => Some(ScancodeSet1::Key0),
            KeyCode::Digit1 => Some(ScancodeSet1::Key1),
            KeyCode::Digit2 => Some(ScancodeSet1::Key2),
            KeyCode::Digit3 => Some(ScancodeSet1::Key3),
            KeyCode::Digit4 => Some(ScancodeSet1::Key4),
            KeyCode::Digit5 => Some(ScancodeSet1::Key5),
            KeyCode::Digit6 => Some(ScancodeSet1::Key6),
            KeyCode::Digit7 => Some(ScancodeSet1::Key7),
            KeyCode::Digit8 => Some(ScancodeSet1::Key8),
            KeyCode::Digit9 => Some(ScancodeSet1::Key9),
            KeyCode::Minus => Some(ScancodeSet1::Minus),
            KeyCode::Equal => Some(ScancodeSet1::Equals),
            KeyCode::BracketLeft => Some(ScancodeSet1::LBracket),
            KeyCode::BracketRight => Some(ScancodeSet1::RBracket),
            KeyCode::Backslash => Some(ScancodeSet1::Backslash),
            KeyCode::IntlBackslash => Some(ScancodeSet1::IntlBackslash),
            KeyCode::IntlRo => Some(ScancodeSet1::IntlRo),
            KeyCode::IntlYen => Some(ScancodeSet1::IntlYen),
            KeyCode::NonConvert => Some(ScancodeSet1::NonConvert),
            KeyCode::Convert => Some(ScancodeSet1::Convert),
            KeyCode::KanaMode => Some(ScancodeSet1::KanaMode),
            KeyCode::Semicolon => Some(ScancodeSet1::Semicolon),
            KeyCode::Quote => Some(ScancodeSet1::Quote),
            KeyCode::Comma => Some(ScancodeSet1::Comma),
            KeyCode::Period => Some(ScancodeSet1::Period),
            KeyCode::Slash => Some(ScancodeSet1::Slash),
            KeyCode::Backquote => Some(ScancodeSet1::Backquote),
            KeyCode::Space => Some(ScancodeSet1::Space),
            KeyCode::Enter => Some(ScancodeSet1::Enter),
            KeyCode::Backspace => Some(ScancodeSet1::Backspace),
            KeyCode::Escape => Some(ScancodeSet1::Esc),
            KeyCode::Tab => Some(ScancodeSet1::Tab),
            KeyCode::ShiftLeft => Some(ScancodeSet1::LShift),
            KeyCode::ShiftRight => Some(ScancodeSet1::RShift),
            KeyCode::ControlLeft => Some(ScancodeSet1::LCtrl),
            KeyCode::ControlRight => Some(ScancodeSet1::RCtrl),
            KeyCode::AltLeft => Some(ScancodeSet1::LAlt),
            KeyCode::AltRight => Some(ScancodeSet1::RAlt),
            KeyCode::ArrowUp => Some(ScancodeSet1::Up),
            KeyCode::ArrowDown => Some(ScancodeSet1::Down),
            KeyCode::ArrowLeft => Some(ScancodeSet1::Left),
            KeyCode::ArrowRight => Some(ScancodeSet1::Right),
            KeyCode::F1 => Some(ScancodeSet1::F1),
            KeyCode::F2 => Some(ScancodeSet1::F2),
            KeyCode::F3 => Some(ScancodeSet1::F3),
            KeyCode::F4 => Some(ScancodeSet1::F4),
            KeyCode::F5 => Some(ScancodeSet1::F5),
            KeyCode::F6 => Some(ScancodeSet1::F6),
            KeyCode::F7 => Some(ScancodeSet1::F7),
            KeyCode::F8 => Some(ScancodeSet1::F8),
            KeyCode::F9 => Some(ScancodeSet1::F9),
            KeyCode::F10 => Some(ScancodeSet1::F10),
            KeyCode::F11 => Some(ScancodeSet1::F11),
            KeyCode::F12 => Some(ScancodeSet1::F12),
            KeyCode::Numpad0 => Some(ScancodeSet1::Keypad0),
            KeyCode::Numpad1 => Some(ScancodeSet1::Keypad1),
            KeyCode::Numpad2 => Some(ScancodeSet1::Keypad2),
            KeyCode::Numpad3 => Some(ScancodeSet1::Keypad3),
            KeyCode::Numpad4 => Some(ScancodeSet1::Keypad4),
            KeyCode::Numpad5 => Some(ScancodeSet1::Keypad5),
            KeyCode::Numpad6 => Some(ScancodeSet1::Keypad6),
            KeyCode::Numpad7 => Some(ScancodeSet1::Keypad7),
            KeyCode::Numpad8 => Some(ScancodeSet1::Keypad8),
            KeyCode::Numpad9 => Some(ScancodeSet1::Keypad9),
            KeyCode::NumpadAdd => Some(ScancodeSet1::KeypadPlus),
            KeyCode::NumpadSubtract => Some(ScancodeSet1::KeypadMinus),
            KeyCode::NumpadMultiply => Some(ScancodeSet1::KeypadStar),
            KeyCode::NumpadDivide => Some(ScancodeSet1::KeypadSlash),
            KeyCode::NumpadDecimal => Some(ScancodeSet1::KeypadPeriod),
            KeyCode::NumpadEnter => Some(ScancodeSet1::KeypadEnter),
            KeyCode::NumLock => Some(ScancodeSet1::NumLock),
            KeyCode::ScrollLock => Some(ScancodeSet1::ScrollLock),
            KeyCode::SuperLeft => Some(ScancodeSet1::LGUI),
            KeyCode::SuperRight => Some(ScancodeSet1::RGUI),
            KeyCode::ContextMenu => Some(ScancodeSet1::Apps),
            KeyCode::Home => Some(ScancodeSet1::Home),
            KeyCode::End => Some(ScancodeSet1::End),
            KeyCode::PageUp => Some(ScancodeSet1::PageUp),
            KeyCode::PageDown => Some(ScancodeSet1::PageDown),
            KeyCode::Insert => Some(ScancodeSet1::Insert),
            KeyCode::Delete => Some(ScancodeSet1::Delete),
            _ => None,
        }
    }

    fn map_keycode_set3(&self, code: KeyCode, layout: u8) -> Option<ScancodeSet3> {
        match code {
            KeyCode::KeyA => Some(ScancodeSet3::A),
            KeyCode::KeyB => Some(ScancodeSet3::B),
            KeyCode::KeyC => Some(ScancodeSet3::C),
            KeyCode::KeyD => Some(ScancodeSet3::D),
            KeyCode::KeyE => Some(ScancodeSet3::E),
            KeyCode::KeyF => Some(ScancodeSet3::F),
            KeyCode::KeyG => Some(ScancodeSet3::G),
            KeyCode::KeyH => Some(ScancodeSet3::H),
            KeyCode::KeyI => Some(ScancodeSet3::I),
            KeyCode::KeyJ => Some(ScancodeSet3::J),
            KeyCode::KeyK => Some(ScancodeSet3::K),
            KeyCode::KeyL => Some(ScancodeSet3::L),
            KeyCode::KeyM => Some(ScancodeSet3::M),
            KeyCode::KeyN => Some(ScancodeSet3::N),
            KeyCode::KeyO => Some(ScancodeSet3::O),
            KeyCode::KeyP => Some(ScancodeSet3::P),
            KeyCode::KeyQ => Some(ScancodeSet3::Q),
            KeyCode::KeyR => Some(ScancodeSet3::R),
            KeyCode::KeyS => Some(ScancodeSet3::S),
            KeyCode::KeyT => Some(ScancodeSet3::T),
            KeyCode::KeyU => Some(ScancodeSet3::U),
            KeyCode::KeyV => Some(ScancodeSet3::V),
            KeyCode::KeyW => Some(ScancodeSet3::W),
            KeyCode::KeyX => Some(ScancodeSet3::X),
            KeyCode::KeyY => Some(ScancodeSet3::Y),
            KeyCode::KeyZ => Some(ScancodeSet3::Z),
            KeyCode::Digit0 => Some(ScancodeSet3::Key0),
            KeyCode::Digit1 => Some(ScancodeSet3::Key1),
            KeyCode::Digit2 => Some(ScancodeSet3::Key2),
            KeyCode::Digit3 => Some(ScancodeSet3::Key3),
            KeyCode::Digit4 => Some(ScancodeSet3::Key4),
            KeyCode::Digit5 => Some(ScancodeSet3::Key5),
            KeyCode::Digit6 => Some(ScancodeSet3::Key6),
            KeyCode::Digit7 => Some(ScancodeSet3::Key7),
            KeyCode::Digit8 => Some(ScancodeSet3::Key8),
            KeyCode::Digit9 => Some(ScancodeSet3::Key9),
            KeyCode::Minus => Some(ScancodeSet3::Minus),
            KeyCode::Equal => Some(ScancodeSet3::Equals),
            KeyCode::BracketLeft => Some(ScancodeSet3::LBracket),
            KeyCode::BracketRight => Some(ScancodeSet3::RBracket),
            // Sets 1 and 2 give the ANSI `\|` key and the ISO/JIS key left of
            // Enter one code; set 3 does not, and the host can't tell them apart.
            KeyCode::Backslash if layout != KeyboardLayout::Ansi as u8 =>
                Some(ScancodeSet3::NonUsHash),
            KeyCode::Backslash => Some(ScancodeSet3::Backslash),
            KeyCode::IntlBackslash => Some(ScancodeSet3::IntlBackslash),
            // An SGI JIS keyboard sends the US backslash code for its `¥|` key
            // (xkeyboard-config sgi_vndr/indy(jp106): <AE13> = <BKSL>).
            KeyCode::IntlYen => Some(ScancodeSet3::Backslash),
            KeyCode::IntlRo => Some(ScancodeSet3::IntlRo),
            KeyCode::NonConvert => Some(ScancodeSet3::NonConvert),
            KeyCode::Convert => Some(ScancodeSet3::Convert),
            KeyCode::KanaMode => Some(ScancodeSet3::KanaMode),
            KeyCode::Semicolon => Some(ScancodeSet3::Semicolon),
            KeyCode::Quote => Some(ScancodeSet3::Quote),
            KeyCode::Comma => Some(ScancodeSet3::Comma),
            KeyCode::Period => Some(ScancodeSet3::Period),
            KeyCode::Slash => Some(ScancodeSet3::Slash),
            KeyCode::Backquote => Some(ScancodeSet3::Backquote),
            KeyCode::Space => Some(ScancodeSet3::Space),
            KeyCode::Enter => Some(ScancodeSet3::Enter),
            KeyCode::Backspace => Some(ScancodeSet3::Backspace),
            KeyCode::Escape => Some(ScancodeSet3::Esc),
            KeyCode::Tab => Some(ScancodeSet3::Tab),
            KeyCode::ShiftLeft => Some(ScancodeSet3::LShift),
            KeyCode::ShiftRight => Some(ScancodeSet3::RShift),
            KeyCode::ControlLeft => Some(ScancodeSet3::LCtrl),
            KeyCode::ControlRight => Some(ScancodeSet3::RCtrl),
            KeyCode::AltLeft => Some(ScancodeSet3::LAlt),
            KeyCode::AltRight => Some(ScancodeSet3::RAlt),
            KeyCode::ArrowUp => Some(ScancodeSet3::Up),
            KeyCode::ArrowDown => Some(ScancodeSet3::Down),
            KeyCode::ArrowLeft => Some(ScancodeSet3::Left),
            KeyCode::ArrowRight => Some(ScancodeSet3::Right),
            KeyCode::F1 => Some(ScancodeSet3::F1),
            KeyCode::F2 => Some(ScancodeSet3::F2),
            KeyCode::F3 => Some(ScancodeSet3::F3),
            KeyCode::F4 => Some(ScancodeSet3::F4),
            KeyCode::F5 => Some(ScancodeSet3::F5),
            KeyCode::F6 => Some(ScancodeSet3::F6),
            KeyCode::F7 => Some(ScancodeSet3::F7),
            KeyCode::F8 => Some(ScancodeSet3::F8),
            KeyCode::F9 => Some(ScancodeSet3::F9),
            KeyCode::F10 => Some(ScancodeSet3::F10),
            KeyCode::F11 => Some(ScancodeSet3::F11),
            KeyCode::F12 => Some(ScancodeSet3::F12),
            KeyCode::Numpad0 => Some(ScancodeSet3::Keypad0),
            KeyCode::Numpad1 => Some(ScancodeSet3::Keypad1),
            KeyCode::Numpad2 => Some(ScancodeSet3::Keypad2),
            KeyCode::Numpad3 => Some(ScancodeSet3::Keypad3),
            KeyCode::Numpad4 => Some(ScancodeSet3::Keypad4),
            KeyCode::Numpad5 => Some(ScancodeSet3::Keypad5),
            KeyCode::Numpad6 => Some(ScancodeSet3::Keypad6),
            KeyCode::Numpad7 => Some(ScancodeSet3::Keypad7),
            KeyCode::Numpad8 => Some(ScancodeSet3::Keypad8),
            KeyCode::Numpad9 => Some(ScancodeSet3::Keypad9),
            KeyCode::NumpadAdd => Some(ScancodeSet3::KeypadPlus),
            KeyCode::NumpadSubtract => Some(ScancodeSet3::KeypadMinus),
            KeyCode::NumpadMultiply => Some(ScancodeSet3::KeypadStar),
            KeyCode::NumpadDivide => Some(ScancodeSet3::KeypadSlash),
            KeyCode::NumpadDecimal => Some(ScancodeSet3::KeypadPeriod),
            KeyCode::NumpadEnter => Some(ScancodeSet3::KeypadEnter),
            KeyCode::NumLock => Some(ScancodeSet3::NumLock),
            KeyCode::ScrollLock => Some(ScancodeSet3::ScrollLock),
            KeyCode::SuperLeft => Some(ScancodeSet3::LGUI),
            KeyCode::SuperRight => Some(ScancodeSet3::RGUI),
            KeyCode::ContextMenu => Some(ScancodeSet3::Apps),
            KeyCode::Home => Some(ScancodeSet3::Home),
            KeyCode::End => Some(ScancodeSet3::End),
            KeyCode::PageUp => Some(ScancodeSet3::PageUp),
            KeyCode::PageDown => Some(ScancodeSet3::PageDown),
            KeyCode::Insert => Some(ScancodeSet3::Insert),
            KeyCode::Delete => Some(ScancodeSet3::Delete),
            _ => None,
        }
    }

    /// Push mouse input to the PS/2 queue.
    ///
    /// Encodes the inputs as a standard 3-byte PS/2 packet, or a 4-byte
    /// IntelliMouse packet when that mode has been negotiated.
    ///
    /// - `buttons`: bits 0..4 = L, R, M, B4, B5
    /// - `dx`, `dy`: signed X/Y delta (Y is screen-down-positive; flipped here)
    /// - `dz`: scroll wheel delta (positive = scroll up/away from user)
    pub fn push_mouse_input(&self, buttons: u8, dx: i32, dy: i32, dz: i32) {
        if let Some(sink) = self.sink.get() {
            return sink.mouse(buttons, dx, dy, dz);
        }
        if !self.running.load(Ordering::Relaxed) { return; }
        let mut state = self.state.lock();
        if !state.mouse_enabled || state.config & 0x20 != 0 { return; }

        // A mouse reports at most 127 counts an axis in a packet: a larger
        // move leaves as several, the wheel with the first. IRIX 6.5.30
        // stops following the pointer after a 128-count packet (QEMU's
        // ps2.c caps packets the same way).
        let (mut dx, mut dy, mut dz) = (dx, -dy, dz); // PS/2 Y is up-positive
        loop {
            let (sx, sy) = (dx.clamp(-MOUSE_MAX, MOUSE_MAX), dy.clamp(-MOUSE_MAX, MOUSE_MAX));
            Self::queue_mouse_packet(&mut state, buttons, sx, sy, dz);
            (dx, dy, dz) = (dx - sx, dy - sy, 0);
            if dx == 0 && dy == 0 {
                break;
            }
        }
        drop(state);
        self.update_interrupt();
    }

    /// Queue one packet of at most [`MOUSE_MAX`] counts an axis (`sy` up).
    fn queue_mouse_packet(state: &mut Ps2State, buttons: u8, sx: i32, sy: i32, dz: i32) {
        let mut b0 = 0x08u8 | (buttons & 0x07);
        if sx < 0 { b0 |= 0x10; }
        if sy < 0 { b0 |= 0x20; }

        let mouse_id = state.mouse_id;
        let packet_size = if mouse_id >= 3 { 4 } else { 3 };

        // Coalesce into tail packet when queue is congested (≥8 pending packets),
        // the tail has the same button state and the sum still stays within a packet.
        let mouse_packets = state.mouse_queue_bytes / packet_size;
        let coalesced = if mouse_packets >= 8 {
            let len = state.rx_queue.len();
            let tail = len.wrapping_sub(packet_size);
            let tail_ok = len >= packet_size
                && (0..packet_size).all(|j| matches!(state.rx_queue[tail + j], (_, Ps2Source::Mouse)))
                && (state.rx_queue[tail].0 & 0x07) == (b0 & 0x07);
            let old = |i: usize, sign: u8| {
                state.rx_queue[tail + i].0 as i32 - if state.rx_queue[tail].0 & sign != 0 { 256 } else { 0 }
            };
            let (new_dx, new_dy) = if tail_ok { (old(1, 0x10) + sx, old(2, 0x20) + sy) } else { (0, 0) };
            if tail_ok && new_dx.abs() <= MOUSE_MAX && new_dy.abs() <= MOUSE_MAX {
                let mut new_b0 = 0x08u8 | (b0 & 0x07);
                if new_dx < 0 { new_b0 |= 0x10; }
                if new_dy < 0 { new_b0 |= 0x20; }
                state.rx_queue[tail].0     = new_b0;
                state.rx_queue[tail + 1].0 = new_dx as u8;
                state.rx_queue[tail + 2].0 = new_dy as u8;
                if mouse_id >= 3 {
                    // Decode stored sign-extended nibble back to i8, accumulate, re-encode.
                    let old_dz = (state.rx_queue[tail + 3].0 as i8) as i32;
                    let new_dz = (old_dz + (-dz)).clamp(-8, 7) as i8 as u8;
                    let new_dz = if new_dz & 0x08 != 0 { new_dz | 0xF0 } else { new_dz & 0x0F };
                    state.rx_queue[tail + 3].0 = new_dz;
                }
                true
            } else {
                false
            }
        } else {
            false
        };

        if !coalesced {
            state.rx_queue.push_back((b0, Ps2Source::Mouse));
            state.rx_queue.push_back((sx as u8, Ps2Source::Mouse));
            state.rx_queue.push_back((sy as u8, Ps2Source::Mouse));
            if mouse_id >= 3 {
                // Byte 3: 4-bit signed scroll, sign-extended to 8 bits.
                // Negate: our dz>0 = scroll up; PS/2 negative = scroll up.
                // ID 0x03: bits [7:4] are pure sign extension, no button bits.
                // ID 0x04: bits [4:5] = B4/B5, bits [6:7] = 0 (no sign extension).
                let scroll_raw = (-dz).clamp(-8, 7) as i8 as u8;
                let b3 = if mouse_id == 4 {
                    // Explorer: scroll nibble only, no sign extension in upper bits
                    (scroll_raw & 0x0F)
                        | (if buttons & 0x08 != 0 { 0x10 } else { 0 })
                        | (if buttons & 0x10 != 0 { 0x20 } else { 0 })
                } else {
                    // IntelliMouse: bits [7:4] sign-extend bit 3
                    let nibble = scroll_raw & 0x0F;
                    if nibble & 0x08 != 0 { nibble | 0xF0 } else { nibble }
                };
                state.rx_queue.push_back((b3, Ps2Source::Mouse));
            }
            state.mouse_queue_bytes += packet_size;
        }
    }

    pub fn is_state_locked(&self) -> bool {
        self.state.is_locked()
    }
}

impl Device for Ps2Controller {
    fn step(&self, _cycles: u64) {}
    fn stop(&self) { self.running.store(false, Ordering::Relaxed); }
    fn start(&self) { self.running.store(true, Ordering::Relaxed); }
    fn is_running(&self) -> bool { self.running.load(Ordering::Relaxed) }

    fn register_commands(&self) -> Vec<(String, String)> {
        vec![("ps2".to_string(), "PS/2 commands: ps2 type <ascii> | ps2 enter | ps2 esc | ps2 key <shift|ctrl|alt|delete|tab> <down|up> | ps2 mouse <dx> <dy> [buttons] | ps2 status".to_string())]
    }

    fn execute_command(&self, cmd: &str, args: &[&str], mut writer: Box<dyn Write + Send>) -> Result<(), String> {
        if cmd == "ps2" {
            if !args.is_empty() && args[0] == "type" {
                let text = args[1..].join(" ");
                let mut n = 0usize;
                for ch in text.chars() {
                    if self.type_char(ch) {
                        n += 1;
                    }
                }
                writeln!(writer, "PS/2: typed {} chars", n).unwrap();
                return Ok(());
            }
            if !args.is_empty() && args[0] == "enter" {
                self.push_kb(KeyCode::Enter, true);
                self.push_kb(KeyCode::Enter, false);
                writeln!(writer, "PS/2: pressed Enter").unwrap();
                return Ok(());
            }
            // Esc during "Starting up the system..." stops the PROM's autoboot.
            if !args.is_empty() && args[0] == "esc" {
                self.push_kb(KeyCode::Escape, true);
                self.push_kb(KeyCode::Escape, false);
                writeln!(writer, "PS/2: pressed Esc").unwrap();
                return Ok(());
            }
            // Hold a modifier across other input: programs that read the
            // modifier's state when they handle a key (IRIS GL getbutton)
            // miss the quick press / release `type` sends around a capital.
            if !args.is_empty() && args[0] == "key" {
                let key = match args.get(1).copied() {
                    Some("shift") => KeyCode::ShiftLeft,
                    Some("ctrl") => KeyCode::ControlLeft,
                    Some("alt") => KeyCode::AltLeft,
                    Some("delete") => KeyCode::Delete,
                    Some("tab") => KeyCode::Tab,
                    _ => return Err("Usage: ps2 key <shift|ctrl|alt|delete|tab> <down|up>".to_string()),
                };
                let down = match args.get(2).copied() {
                    Some("down") => true,
                    Some("up") => false,
                    _ => return Err("Usage: ps2 key <shift|ctrl|alt|delete|tab> <down|up>".to_string()),
                };
                self.push_kb(key, down);
                writeln!(writer, "PS/2: {} {}", args[1], if down { "down" } else { "up" }).unwrap();
                return Ok(());
            }
            if !args.is_empty() && args[0] == "mouse" {
                let n = |i: usize| args.get(i).and_then(|v| v.parse::<i32>().ok());
                let (Some(dx), Some(dy)) = (n(1), n(2)) else {
                    return Err("Usage: ps2 mouse <dx> <dy> [buttons: 1 left, 2 right, 4 middle]".to_string());
                };
                let buttons = n(3).unwrap_or(0) as u8;
                // A PS/2 packet carries at most 9-bit deltas, and the guest
                // accelerates fast motion: send the move as packets of at
                // most MOUSE_STEP mickeys an axis, one a millisecond (a hand
                // moving fast, well under 100 mickeys / ms), the last one
                // with what is left so the path stays straight.
                const MOUSE_STEP: i32 = 50;
                let steps = ((dx.abs().max(dy.abs()) + MOUSE_STEP - 1) / MOUSE_STEP).max(1);
                let (mut sent_x, mut sent_y) = (0, 0);
                for i in 1..=steps {
                    let (tx, ty) = (dx * i / steps, dy * i / steps);
                    self.push_mouse_input(buttons, tx - sent_x, ty - sent_y, 0);
                    (sent_x, sent_y) = (tx, ty);
                    if i < steps {
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    }
                }
                writeln!(writer, "PS/2: mouse {} {} buttons {} ({} packets)", dx, dy, buttons, steps).unwrap();
                return Ok(());
            }
            if !args.is_empty() && args[0] == "status" {
                let s = self.state.lock();
                writeln!(writer, "PS/2 state: running={} scanning_enabled={} mouse_enabled={} mouse_id={} rx_queue_len={} mouse_queue_bytes={} scancode_set={} config={:02x} last_read={:02x}",
                    self.running.load(Ordering::Relaxed),
                    s.scanning_enabled, s.mouse_enabled, s.mouse_id, s.rx_queue.len(),
                    s.mouse_queue_bytes, s.scancode_set, s.config, s.last_read).unwrap();
                return Ok(());
            }
            return Err("Usage: ps2 type <ascii> | ps2 enter | ps2 esc | ps2 key <shift|ctrl|alt|delete|tab> <down|up> | ps2 mouse <dx> <dy> [buttons] | ps2 status".to_string());
        }
        Err("Command not found".to_string())
    }
}

fn ascii_to_keycode(c: char) -> Option<(KeyCode, bool)> {
    use KeyCode::*;
    let unshifted = |k| Some((k, false));
    let shifted   = |k| Some((k, true));
    match c {
        'a' => unshifted(KeyA), 'b' => unshifted(KeyB), 'c' => unshifted(KeyC), 'd' => unshifted(KeyD),
        'e' => unshifted(KeyE), 'f' => unshifted(KeyF), 'g' => unshifted(KeyG), 'h' => unshifted(KeyH),
        'i' => unshifted(KeyI), 'j' => unshifted(KeyJ), 'k' => unshifted(KeyK), 'l' => unshifted(KeyL),
        'm' => unshifted(KeyM), 'n' => unshifted(KeyN), 'o' => unshifted(KeyO), 'p' => unshifted(KeyP),
        'q' => unshifted(KeyQ), 'r' => unshifted(KeyR), 's' => unshifted(KeyS), 't' => unshifted(KeyT),
        'u' => unshifted(KeyU), 'v' => unshifted(KeyV), 'w' => unshifted(KeyW), 'x' => unshifted(KeyX),
        'y' => unshifted(KeyY), 'z' => unshifted(KeyZ),
        'A' => shifted(KeyA), 'B' => shifted(KeyB), 'C' => shifted(KeyC), 'D' => shifted(KeyD),
        'E' => shifted(KeyE), 'F' => shifted(KeyF), 'G' => shifted(KeyG), 'H' => shifted(KeyH),
        'I' => shifted(KeyI), 'J' => shifted(KeyJ), 'K' => shifted(KeyK), 'L' => shifted(KeyL),
        'M' => shifted(KeyM), 'N' => shifted(KeyN), 'O' => shifted(KeyO), 'P' => shifted(KeyP),
        'Q' => shifted(KeyQ), 'R' => shifted(KeyR), 'S' => shifted(KeyS), 'T' => shifted(KeyT),
        'U' => shifted(KeyU), 'V' => shifted(KeyV), 'W' => shifted(KeyW), 'X' => shifted(KeyX),
        'Y' => shifted(KeyY), 'Z' => shifted(KeyZ),
        '0' => unshifted(Digit0), '1' => unshifted(Digit1), '2' => unshifted(Digit2), '3' => unshifted(Digit3),
        '4' => unshifted(Digit4), '5' => unshifted(Digit5), '6' => unshifted(Digit6), '7' => unshifted(Digit7),
        '8' => unshifted(Digit8), '9' => unshifted(Digit9),
        ' ' => unshifted(Space), '-' => unshifted(Minus), '=' => unshifted(Equal),
        '/' => unshifted(Slash), '.' => unshifted(Period), ',' => unshifted(Comma),
        ';' => unshifted(Semicolon),
        '"' => shifted(Quote), '\'' => unshifted(Quote),
        ':' => shifted(Semicolon),
        '<' => shifted(Comma), '>' => shifted(Period), '?' => shifted(Slash),
        '!' => shifted(Digit1), '@' => shifted(Digit2), '#' => shifted(Digit3),
        '$' => shifted(Digit4), '%' => shifted(Digit5), '^' => shifted(Digit6),
        '&' => shifted(Digit7), '*' => shifted(Digit8), '(' => shifted(Digit9),
        ')' => shifted(Digit0), '_' => shifted(Minus), '+' => shifted(Equal),
        _ => None,
    }
}

impl Resettable for Ps2Controller {
    fn power_on(&self) {
        self.running.store(true, Ordering::Relaxed);
        let mut state = self.state.lock();
        state.rx_queue.clear(); state.mouse_queue_bytes = 0;
        state.next_write_is_mouse = false;
        state.led_state = 0;
        state.scancode_set = 2;
        state.config = 0x47;
        state.command_state = CommandState::Idle;
        state.scanning_enabled = false;
        state.mouse_enabled = false;
        state.last_read = 0xAA;
        state.mouse_id = 0;
        state.sample_rate_history = [0, 0];
        state.mouse_param_cmd = 0;
        state.mouse_rate = 100;
        state.mouse_res = 2;
        state.key_modes = [3; 256];
        state.held_keys = [false; 256];
    }
}

impl Saveable for Ps2Controller {
    fn save_state(&self) -> toml::Value {
        let state = self.state.lock();
        let mut tbl = toml::map::Map::new();
        
        let queue: Vec<toml::Value> = state.rx_queue.iter().map(|(byte, src)| {
            let src_val = match src { Ps2Source::Keyboard => 0, Ps2Source::Mouse => 1, Ps2Source::MouseCmd => 2 };
            let mut entry = toml::map::Map::new();
            entry.insert("byte".into(), hex_u8(*byte));
            entry.insert("src".into(), toml::Value::Integer(src_val));
            toml::Value::Table(entry)
        }).collect();
        tbl.insert("rx_queue".into(), toml::Value::Array(queue));

        tbl.insert("next_write_is_mouse".into(), toml::Value::Boolean(state.next_write_is_mouse));
        tbl.insert("led_state".into(), hex_u8(state.led_state));
        tbl.insert("scancode_set".into(), hex_u8(state.scancode_set));
        tbl.insert("config".into(), hex_u8(state.config));
        
        let cmd_state = match state.command_state {
            CommandState::Idle => 0,
            CommandState::SetLeds => 1,
            CommandState::SetScancodeSet => 2,
            CommandState::WriteConfig => 3,
            CommandState::SetTypematic => 4,
            CommandState::MouseData => 5,
            CommandState::AuxLoop => 6,
            CommandState::SetKeyMode(_) => 7,
        };
        tbl.insert("command_state".into(), toml::Value::Integer(cmd_state));
        if let CommandState::SetKeyMode(mode) = state.command_state {
            tbl.insert("key_mode".into(), hex_u8(mode));
        }
        tbl.insert("key_modes".into(), toml::Value::Array(state.key_modes.iter().map(|v| hex_u8(*v)).collect()));
        tbl.insert("held_keys".into(), toml::Value::Array(state.held_keys.iter().map(|v| toml::Value::Boolean(*v)).collect()));
        
        tbl.insert("scanning_enabled".into(), toml::Value::Boolean(state.scanning_enabled));
        tbl.insert("mouse_enabled".into(), toml::Value::Boolean(state.mouse_enabled));
        tbl.insert("last_read".into(), hex_u8(state.last_read));
        tbl.insert("mouse_id".into(), hex_u8(state.mouse_id));
        tbl.insert("mouse_param_cmd".into(), hex_u8(state.mouse_param_cmd));
        tbl.insert("mouse_rate".into(), hex_u8(state.mouse_rate));
        tbl.insert("mouse_res".into(), hex_u8(state.mouse_res));
        tbl.insert("sample_rate_history".into(), toml::Value::Array(vec![
            hex_u8(state.sample_rate_history[0]),
            hex_u8(state.sample_rate_history[1]),
        ]));

        toml::Value::Table(tbl)
    }

    fn load_state(&self, v: &toml::Value) -> Result<(), String> {
        let mut state = self.state.lock();
        
        if let Some(q) = get_field(v, "rx_queue") {
            if let toml::Value::Array(arr) = q {
                state.rx_queue.clear(); state.mouse_queue_bytes = 0;
                for item in arr {
                    if let (Some(b), Some(s)) = (get_field(item, "byte"), get_field(item, "src")) {
                        let byte = toml_u8(b).unwrap_or(0);
                        let src = match s.as_integer().unwrap_or(0) {
                            1 => Ps2Source::Mouse,
                            2 => Ps2Source::MouseCmd,
                            _ => Ps2Source::Keyboard,
                        };
                        if matches!(src, Ps2Source::Mouse) { state.mouse_queue_bytes += 1; }
                        state.rx_queue.push_back((byte, src));
                    }
                }
            }
        }

        if let Some(x) = get_field(v, "next_write_is_mouse") { state.next_write_is_mouse = toml_bool(x).unwrap_or(false); }
        if let Some(x) = get_field(v, "led_state") { state.led_state = toml_u8(x).unwrap_or(0); }
        if let Some(x) = get_field(v, "scancode_set") { state.scancode_set = toml_u8(x).unwrap_or(2); }
        if let Some(x) = get_field(v, "config") { state.config = toml_u8(x).unwrap_or(0x47); }
        
        if let Some(x) = get_field(v, "command_state") {
            state.command_state = match x.as_integer().unwrap_or(0) {
                1 => CommandState::SetLeds,
                2 => CommandState::SetScancodeSet,
                3 => CommandState::WriteConfig,
                4 => CommandState::SetTypematic,
                5 => CommandState::MouseData,
                6 => CommandState::AuxLoop,
                7 => CommandState::SetKeyMode(get_field(v, "key_mode").and_then(toml_u8).unwrap_or(3) & 3),
                _ => CommandState::Idle,
            };
        }

        state.key_modes = [3; 256];
        state.held_keys = [false; 256];
        if let Some(toml::Value::Array(arr)) = get_field(v, "key_modes") {
            for (dst, src) in state.key_modes.iter_mut().zip(arr) { *dst = toml_u8(src).unwrap_or(3) & 3; }
        }
        if let Some(toml::Value::Array(arr)) = get_field(v, "held_keys") {
            for (dst, src) in state.held_keys.iter_mut().zip(arr) { *dst = toml_bool(src).unwrap_or(false); }
        }

        if let Some(x) = get_field(v, "scanning_enabled") { state.scanning_enabled = toml_bool(x).unwrap_or(false); }
        if let Some(x) = get_field(v, "mouse_enabled") { state.mouse_enabled = toml_bool(x).unwrap_or(false); }
        if let Some(x) = get_field(v, "last_read") { state.last_read = toml_u8(x).unwrap_or(0xAA); }
        if let Some(x) = get_field(v, "mouse_id") { state.mouse_id = toml_u8(x).unwrap_or(0); }
        if let Some(x) = get_field(v, "mouse_param_cmd") { state.mouse_param_cmd = toml_u8(x).unwrap_or(0); }
        if let Some(x) = get_field(v, "mouse_rate") { state.mouse_rate = toml_u8(x).unwrap_or(100); }
        if let Some(x) = get_field(v, "mouse_res") { state.mouse_res = toml_u8(x).unwrap_or(2); }
        if let Some(toml::Value::Array(arr)) = get_field(v, "sample_rate_history") {
            if arr.len() == 2 {
                state.sample_rate_history[0] = toml_u8(&arr[0]).unwrap_or(0);
                state.sample_rate_history[1] = toml_u8(&arr[1]).unwrap_or(0);
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Recorder {
        events: Mutex<Vec<String>>,
    }
    impl InputSink for Recorder {
        fn key(&self, key: KeyCode, pressed: bool) {
            self.events.lock().push(format!("key {key:?} {pressed}"));
        }
        fn mouse(&self, buttons: u8, dx: i32, dy: i32, dz: i32) {
            self.events.lock().push(format!("mouse {buttons} {dx} {dy} {dz}"));
        }
        fn mouse_enabled(&self) -> bool {
            true
        }
        fn mouse_pending(&self) -> usize {
            7
        }
    }

    /// With a sink set, keys, typed text and the pointer go to it and the
    /// PS/2 queue stays empty, even with the guest's scanning enabled.
    #[test]
    fn redirected_input_bypasses_the_ps2_queue() {
        let p = Ps2Controller::new(None);
        p.start();
        p.write_to(0xF4, false);
        assert_eq!(p.pop_from(false), Some(0xFA));
        let sink = Arc::new(Recorder::default());
        p.redirect_input(sink.clone());
        p.push_kb(KeyCode::KeyA, true);
        assert!(p.type_char('b'));
        p.push_mouse_input(1, 2, 3, 0);
        assert_eq!(
            *sink.events.lock(),
            ["key KeyA true", "key KeyB true", "key KeyB false", "mouse 1 2 3 0"]
        );
        assert_eq!(p.pop_from(false), None);
        assert!(p.mouse_enabled());
        assert_eq!(p.mouse_pending(), 7);
    }

    /// With the keyboard unplugged its commands get no answer and the host's
    /// keys go nowhere, while the mouse still answers.
    #[test]
    fn an_unplugged_keyboard_is_silent_and_the_mouse_is_not() {
        let p = Ps2Controller::new(None);
        p.start();
        p.write_to(0xF4, false);
        assert_eq!(p.pop_from(false), Some(0xFA), "a plugged keyboard acknowledges");
        p.unplug_keyboard();
        p.write_to(0xFF, false);
        p.push_kb(KeyCode::KeyA, true);
        assert_eq!(p.pop_from(false), None);
        p.write_command(0xAA);
        assert_eq!(p.pop_from(false), Some(0x55), "the controller's self-test passes");
        assert_eq!(p.pop_from(false), None, "no keyboard reports its BAT");
        p.write_to(0xFF, true);
        assert_eq!(p.pop_from(true), Some(0xFA));
    }

    /// A keyboard Reset leaves scanning on, so a driver that resets the keyboard and
    /// never sends Enable still gets keys.
    #[test]
    fn a_reset_keyboard_delivers_keys_without_an_enable() {
        let p = Ps2Controller::new(None);
        p.start();
        p.write_to(0xFF, false);
        assert_eq!((p.pop_from(false), p.pop_from(false)), (Some(0xFA), Some(0xAA)));
        p.push_kb(KeyCode::KeyA, true);
        assert!(p.pop_from(false).is_some());
        p.write_to(0xF5, false);
        p.push_kb(KeyCode::KeyA, false);
        assert_eq!(p.pop_from(false), Some(0xFA), "Disable is acknowledged");
        assert_eq!(p.pop_from(false), None, "and then the keys stop");
    }

    /// `ps2 key delete` and `ps2 key tab` press those keys, so a guest can be sent
    /// Ctrl+Alt+Delete and Ctrl+Tab.
    #[test]
    fn the_key_command_presses_delete_and_tab() {
        let p = Ps2Controller::new(None);
        let sink = Arc::new(Recorder::default());
        p.redirect_input(sink.clone());
        for key in ["delete", "tab"] {
            for state in ["down", "up"] {
                p.execute_command("ps2", &["key", key, state], Box::new(std::io::sink())).unwrap();
            }
        }
        assert_eq!(*sink.events.lock(), ["key Delete true", "key Delete false", "key Tab true", "key Tab false"]);
    }

    /// `type_char` sends what the keys themselves would: Shift around a
    /// shifted character, Enter for a newline, and nothing for a character
    /// with no key.
    #[test]
    fn type_char_matches_pressing_the_keys() {
        let scanning = || {
            let p = Ps2Controller::new(None);
            p.start();
            p.write_to(0xF4, false); // enable scanning
            assert_eq!(p.pop_from(false), Some(0xFA));
            p
        };
        let (typed, pressed) = (scanning(), scanning());
        assert!(typed.type_char('A'));
        assert!(typed.type_char('\r'));
        let (k, shifted) = ascii_to_keycode('A').unwrap();
        assert!(shifted);
        pressed.push_kb(KeyCode::ShiftLeft, true);
        pressed.push_kb(k, true);
        pressed.push_kb(k, false);
        pressed.push_kb(KeyCode::ShiftLeft, false);
        pressed.push_kb(KeyCode::Enter, true);
        pressed.push_kb(KeyCode::Enter, false);
        let drain = |p: &Ps2Controller| std::iter::from_fn(|| p.pop_from(false)).collect::<Vec<u8>>();
        let (a, b) = (drain(&typed), drain(&pressed));
        assert!(!a.is_empty());
        assert_eq!(a, b);
        assert!(!typed.type_char('\u{e9}'), "no key for it");
        assert_eq!(drain(&typed), Vec::<u8>::new(), "and nothing sent");
    }

    #[test]
    fn synthetic_us_keys_ignore_host_shape_without_changing_physical_keys() {
        for layout in KeyboardLayout::ALL {
            for set in 1..=3 {
                let p = Ps2Controller::new(None);
                p.set_layout(layout);
                p.start();
                for byte in [0xf0, set, 0xfa, 0xf4] { p.write_to(byte, false); }
                let drain = || std::iter::from_fn(|| p.pop_from(false)).collect::<Vec<_>>();
                drain();
                p.push_kb_us(KeyCode::Backslash, true);
                p.push_kb_us(KeyCode::Backslash, false);
                let expected = match set {
                    1 => vec![0x2b, 0xab],
                    2 => vec![0x5d, 0xf0, 0x5d],
                    _ => vec![0x5c, 0xf0, 0x5c],
                };
                assert_eq!(drain(), expected, "synthetic {layout:?}, set {set}");
                p.push_kb(KeyCode::Backslash, true);
                p.push_kb(KeyCode::Backslash, false);
                let physical = if set == 3 && layout != KeyboardLayout::Ansi {
                    vec![0x53, 0xf0, 0x53]
                } else { expected };
                assert_eq!(drain(), physical, "physical {layout:?}, set {set}");
            }
        }
    }

    /// A host with a port per device talks to each without 8042 commands,
    /// and takes only that device's bytes from the shared queue.
    #[test]
    fn each_device_has_its_own_port_without_an_8042() {
        let ps2 = Ps2Controller::new(None);
        ps2.start();
        ps2.write_to(0xF4, false); // keyboard: enable scanning
        ps2.write_to(0xF4, true);  // mouse: enable data reporting
        assert_eq!(ps2.pop_from(true), Some(0xFA), "the mouse's ACK");
        assert_eq!(ps2.pop_from(true), None);
        assert_eq!(ps2.pop_from(false), Some(0xFA), "the keyboard's ACK");
        assert_eq!(ps2.pop_from(false), None);
    }

    /// The interrupt is up exactly while a byte waits to be read.
    #[test]
    fn the_irq_line_follows_the_receive_queue() {
        let (probe, line) = crate::irq::LevelProbe::line();
        let ps2 = Ps2Controller::new(Some(line));
        ps2.start();
        ps2.write_data(0xF4); // enable scanning: answered with an ACK
        assert!(probe.level(), "the ACK is waiting");
        assert_eq!(ps2.read_data(), 0xFA);
        assert!(!probe.level(), "and once read, the line drops");
    }

    /// An 8042 set up as NetBSD's pckbc and pckbd leave it: ports on, then
    /// translation on (read back), the keyboard in set 2, scanning on.
    fn netbsd_8042() -> Ps2Controller {
        let ps2 = Ps2Controller::new_8042(None);
        ps2.start();
        ps2.write_command(0x60);
        ps2.write_data(0x04); // KC8_CPU
        ps2.write_command(0x60);
        ps2.write_data(0x44); // KC8_CPU | KC8_TRANS
        ps2.write_command(0x20);
        assert_eq!(ps2.read_data(), 0x44, "the command byte reads back");
        for b in [0xF0, 2, 0xF4] {
            ps2.write_data(b);
            assert_eq!(ps2.read_data(), 0xFA);
        }
        ps2
    }

    fn drain(ps2: &Ps2Controller) -> Vec<u8> {
        std::iter::from_fn(|| ps2.pop_from(false)).collect()
    }

    fn tap(ps2: &Ps2Controller, k: KeyCode) -> Vec<u8> {
        ps2.push_kb(k, true);
        ps2.push_kb(k, false);
        drain(ps2)
    }

    #[test]
    fn translating_8042_sends_set_1_make_and_break() {
        let ps2 = netbsd_8042();
        assert_eq!(tap(&ps2, KeyCode::KeyA), [0x1E, 0x9E], "a: no F0, break has bit 7");
        assert_eq!(tap(&ps2, KeyCode::Enter), [0x1C, 0x9C]);
        assert_eq!(tap(&ps2, KeyCode::ArrowUp), [0xE0, 0x48, 0xE0, 0xC8]);
        assert_eq!(tap(&ps2, KeyCode::ArrowDown), [0xE0, 0x50, 0xE0, 0xD0]);
        assert_eq!(tap(&ps2, KeyCode::ArrowLeft), [0xE0, 0x4B, 0xE0, 0xCB]);
        assert_eq!(tap(&ps2, KeyCode::ArrowRight), [0xE0, 0x4D, 0xE0, 0xCD]);
        assert_eq!(tap(&ps2, KeyCode::ControlRight), [0xE0, 0x1D, 0xE0, 0x9D]);
    }

    #[test]
    fn without_translation_the_8042_passes_set_2() {
        let ps2 = netbsd_8042();
        ps2.write_command(0x60);
        ps2.write_data(0x04);
        assert_eq!(tap(&ps2, KeyCode::KeyA), [0x1C, 0xF0, 0x1C]);
        assert_eq!(tap(&ps2, KeyCode::ArrowUp), [0xE0, 0x75, 0xE0, 0xF0, 0x75]);
    }

    #[test]
    fn a_port_without_an_8042_never_translates() {
        // The O2's MACE and the IOC3/IOC4 ports have no command byte; the
        // power-on value (bit 6 set) must not translate there.
        let ps2 = Ps2Controller::new(None);
        ps2.start();
        assert_ne!(ps2.state.lock().config & CTR_XLATE, 0);
        ps2.write_to(0xF4, false);
        assert_eq!(ps2.pop_from(false), Some(0xFA));
        assert_eq!(tap(&ps2, KeyCode::KeyA), [0x1C, 0xF0, 0x1C]);
    }

    #[test]
    fn translating_8042_turns_set_2_into_set_1_for_every_key() {
        let ps2 = netbsd_8042();
        let mut compared = 0;
        for xt in (0x01..0x80).chain(0x81..0x100) {
            let Some(k) = crate::keysym::from_xt(xt) else { continue };
            let (Some(s1), Some(_)) = (ps2.map_keycode_set1(k), ps2.map_keycode_set2(k)) else { continue };
            let s1 = s1 as u16;
            let mut want = Vec::new();
            for brk in [0, 0x80] {
                if s1 & 0xFF00 == 0xE000 { want.push(0xE0); }
                want.push((s1 & 0xFF) as u8 | brk);
            }
            assert_eq!(tap(&ps2, k), want, "{k:?}");
            compared += 1;
        }
        assert!(compared > 90, "only {compared} keys compared");
    }

    #[test]
    fn translating_8042_translates_the_keyboard_s_replies() {
        let ps2 = netbsd_8042();
        ps2.write_data(0xF2);
        assert_eq!(drain(&ps2), [0xFA, 0xAB, 0x41], "Read ID");
        ps2.write_data(0xF0);
        ps2.write_data(0x00);
        assert_eq!(drain(&ps2), [0xFA, 0xFA, 0x41], "Get Scancode Set: 2");
        ps2.write_data(0xEE);
        assert_eq!(drain(&ps2), [0xEE], "Echo");
        // The controller's own bytes are not the keyboard's.
        ps2.write_command(0x20);
        assert_eq!(drain(&ps2), [0x44], "Read Command Byte");
    }

    #[test]
    fn set3_make_break_suppresses_host_repeat_and_preserves_release() {
        let ps2 = Ps2Controller::new(None);
        ps2.start();
        for b in [0xF0, 3, 0xF4, 0xF8] {
            ps2.write_data(b);
            assert_eq!(ps2.read_data(), 0xFA);
        }
        let scan = ps2.map_keycode_set3(KeyCode::Space, KeyboardLayout::Ansi as u8).unwrap() as u8;
        ps2.push_kb(KeyCode::Space, true);
        for _ in 0..10 { ps2.push_kb(KeyCode::Space, true); }
        ps2.push_kb(KeyCode::Space, false);
        assert_eq!(ps2.state.lock().rx_queue.len(), 3);
        assert_eq!([ps2.read_data(), ps2.read_data(), ps2.read_data()], [scan, 0xF0, scan]);
        ps2.push_kb(KeyCode::Space, true);
        assert_eq!(ps2.read_data(), scan, "press again after release");
    }

    #[test]
    fn set3_per_key_modes_and_snapshot_preserve_console_repeat() {
        let ps2 = Ps2Controller::new(None);
        ps2.start();
        let space = ps2.map_keycode_set3(KeyCode::Space, KeyboardLayout::Ansi as u8).unwrap() as u8;
        for b in [0xF0, 3, 0xFA, 0xFC, space, 0xF4] {
            ps2.write_data(b);
            assert_eq!(ps2.read_data(), 0xFA);
        }
        ps2.push_kb(KeyCode::Space, true);
        let saved = ps2.save_state();
        let dst = Ps2Controller::new(None);
        dst.start();
        dst.load_state(&saved).unwrap();
        assert_eq!(saved, dst.save_state());
        dst.push_kb(KeyCode::Space, true);
        dst.push_kb(KeyCode::Space, false);
        assert_eq!(dst.state.lock().rx_queue.len(), 3, "a key in make/break mode does not repeat");
        assert!(dst.state.lock().scanning_enabled, "FC sets a key mode; it does not disable scanning");
        while dst.read_status() & 1 != 0 { dst.read_data(); }
        let a = dst.map_keycode_set3(KeyCode::KeyA, KeyboardLayout::Ansi as u8).unwrap() as u8;
        dst.push_kb(KeyCode::KeyA, true);
        dst.push_kb(KeyCode::KeyA, true);
        dst.push_kb(KeyCode::KeyA, false);
        assert_eq!([dst.read_data(), dst.read_data(), dst.read_data(), dst.read_data()], [a, a, 0xF0, a], "console typematic remains enabled");
    }

    /// Phase 1.7 round-trip: a fresh PS/2 controller loaded from a captured
    /// save_state must re-serialize byte-identically. Mutates rx_queue,
    /// command_state, and assorted flag/byte fields so the test exercises every
    /// branch of load_state.
    #[test]
    fn save_load_round_trip() {
        let src = Ps2Controller::new(None);
        {
            let mut s = src.state.lock();
            s.rx_queue.push_back((0xfa, Ps2Source::Keyboard));
            s.rx_queue.push_back((0x42, Ps2Source::Mouse));
            s.rx_queue.push_back((0xee, Ps2Source::MouseCmd));
            s.mouse_queue_bytes = 1;
            s.next_write_is_mouse = true;
            s.led_state = 0x07;
            s.scancode_set = 1;
            s.config = 0x65;
            s.command_state = CommandState::SetTypematic;
            s.scanning_enabled = true;
            s.mouse_enabled = true;
            s.last_read = 0x12;
            s.mouse_param_cmd = 0xE8;
            s.mouse_rate = 40;
            s.mouse_res = 3;
        }
        let v1 = src.save_state();

        let dst = Ps2Controller::new(None);
        dst.load_state(&v1).expect("load_state");
        let v2 = dst.save_state();

        assert_eq!(v1, v2, "Ps2Controller save_state mismatch after load_state round-trip");
    }

    /// Linux's i8042_check_mux() (i8042.c) probes for active multiplexing by
    /// issuing 0xD3 (I8042_CMD_AUX_LOOP) before each of three magic bytes and
    /// expecting an exact echo back through the AUX/mouse data path. The third
    /// probe byte (0xA4) must come back unchanged too — that's specifically
    /// what tells Linux no mux is present and to fall back cleanly, instead of
    /// hanging (no response queued) or being misread as MUXERR.
    #[test]
    fn aux_loopback_probe_echoes_verbatim() {
        let ps2 = Ps2Controller::new(None);
        ps2.start();

        for probe in [0xF0u8, 0x56, 0xA4] {
            ps2.write_command(0xD3);
            ps2.write_data(probe);

            let status = ps2.read_status();
            assert_eq!(status & 0x01, 0x01, "OBF should be set after AUX loopback echo");
            assert_eq!(status & 0x20, 0x20, "echoed byte must be tagged as AUX/mouse source");

            let echoed = ps2.read_data();
            assert_eq!(echoed, probe, "0xD3 must echo the written byte verbatim");
        }
    }

    /// Linux's i8042_toggle_aux() (i8042.c) probes AUX-port disable/enable by
    /// sending 0xA7, reading CTR back via 0x20 and checking bit 5 (AUXDIS) is
    /// set, then sending 0xA8 and checking bit 5 clears. If either check
    /// fails, i8042_check_aux() aborts with -ENODEV and mouse support is
    /// disabled outright — so the bit must actually track the command, not
    /// just be a fixed/ignored part of the config byte.
    #[test]
    fn aux_port_disable_enable_toggles_ctr_bit5() {
        let ps2 = Ps2Controller::new(None);
        ps2.start();

        ps2.write_command(0xA7);
        ps2.write_command(0x20);
        assert_eq!(ps2.read_data() & 0x20, 0x20, "CTR bit 5 must be set after 0xA7 (AUX disable)");

        ps2.write_command(0xA8);
        ps2.write_command(0x20);
        assert_eq!(ps2.read_data() & 0x20, 0, "CTR bit 5 must clear after 0xA8 (AUX enable)");
    }

    /// Same toggle for the keyboard port: 0xAD sets CTR bit 4 (KBDDIS), 0xAE
    /// clears it.
    #[test]
    fn kbd_port_disable_enable_toggles_ctr_bit4() {
        let ps2 = Ps2Controller::new(None);
        ps2.start();

        ps2.write_command(0xAD);
        ps2.write_command(0x20);
        assert_eq!(ps2.read_data() & 0x10, 0x10, "CTR bit 4 must be set after 0xAD (KBD disable)");

        ps2.write_command(0xAE);
        ps2.write_command(0x20);
        assert_eq!(ps2.read_data() & 0x10, 0, "CTR bit 4 must clear after 0xAE (KBD enable)");
    }

    /// The movement a guest has not read is gone once it sends the mouse a
    /// command; what the keyboard has sent is not.
    #[test]
    fn a_mouse_command_is_answered_ahead_of_unread_movement() {
        for ps2 in [Ps2Controller::new(None), netbsd_8042()] {
            ps2.start();
            for mouse in [false, true] {
                ps2.write_to(0xF4, mouse);
                assert_eq!(ps2.pop_from(mouse), Some(0xFA));
            }
            ps2.push_kb(KeyCode::KeyA, true);
            for i in 0..20 {
                ps2.push_mouse_input(0, if i % 2 == 0 { 100 } else { -100 }, 60, 0);
            }
            assert!(ps2.mouse_pending() > 18);
            ps2.write_to(0xF2, true);
            assert_eq!(ps2.mouse_pending(), 0);
            assert_eq!([(); 3].map(|_| ps2.pop_from(true)), [Some(0xFA), Some(0), None]);
            assert!(ps2.pop_from(false).is_some(), "the key is still there");
            ps2.push_mouse_input(0, 5, 0, 0);
            assert_eq!(ps2.mouse_pending(), 3, "and the mouse still reports");
        }
    }

    /// The mouse's queued packets as (dx, dy), PS/2 Y up, read through the
    /// sign bits of the first byte.
    fn mouse_packets(ps2: &Ps2Controller) -> Vec<(i32, i32)> {
        let bytes: Vec<u8> = std::iter::from_fn(|| ps2.pop_from(true)).collect();
        bytes.chunks(3).map(|p| {
            let d = |byte: u8, negative: bool| byte as i32 - if negative { 256 } else { 0 };
            (d(p[1], p[0] & 0x10 != 0), d(p[2], p[0] & 0x20 != 0))
        }).collect()
    }

    /// A move larger than a mouse reports at once leaves as several packets,
    /// none past 127 counts an axis, adding up to the move. IRIX 6.5.30 stops
    /// following the pointer after one 128-count packet: later small moves
    /// are lost until a large move the other way.
    #[test]
    fn a_large_move_is_sent_as_packets_of_at_most_127() {
        let ps2 = Ps2Controller::new(None);
        ps2.start();
        { ps2.state.lock().mouse_enabled = true; }
        ps2.push_mouse_input(0, 200, -300, 0);
        let packets = mouse_packets(&ps2);
        assert!(packets.iter().all(|&(x, y)| x.abs() <= 127 && y.abs() <= 127), "{packets:?}");
        let total = packets.iter().fold((0, 0), |(a, b), &(x, y)| (a + x, b + y));
        assert_eq!(total, (200, 300), "{packets:?}");
    }

    /// Merging a move into a backed-up queue's last packet stays within 127
    /// counts an axis too, and loses none of the move.
    #[test]
    fn a_merged_move_stays_within_127() {
        let ps2 = Ps2Controller::new(None);
        ps2.start();
        { ps2.state.lock().mouse_enabled = true; }
        for _ in 0..12 {
            ps2.push_mouse_input(0, 100, 0, 0);
        }
        let packets = mouse_packets(&ps2);
        assert!(packets.iter().all(|&(x, y)| x.abs() <= 127 && y.abs() <= 127), "{packets:?}");
        assert_eq!(packets.iter().map(|p| p.0).sum::<i32>(), 1200, "{packets:?}");
    }

    /// A disabled AUX port must actually stop motion packets from reaching
    /// the queue, not just report the CTR bit for the boot-time probe.
    #[test]
    fn disabled_aux_port_blocks_mouse_packets() {
        let ps2 = Ps2Controller::new(None);
        ps2.start();
        { ps2.state.lock().mouse_enabled = true; }

        ps2.write_command(0xA7); // disable AUX port
        ps2.push_mouse_input(0, 5, 5, 0);
        assert_eq!(ps2.state.lock().rx_queue.len(), 0, "mouse packet must be dropped while AUX port disabled");

        ps2.write_command(0xA8); // re-enable AUX port
        ps2.push_mouse_input(0, 5, 5, 0);
        assert!(ps2.state.lock().rx_queue.len() > 0, "mouse packet should be queued once AUX port re-enabled");
    }

    /// Status Request (0xE9): an ACK, then three bytes (status, resolution,
    /// sample rate). OpenBSD's pms probes for a touchpad with `E8 00` four
    /// times and then `E9`, and waits for all three. Setting the resolution
    /// must not count as a sample-rate write towards the IntelliMouse knock.
    #[test]
    fn mouse_status_request_reports_resolution_and_rate() {
        let ps2 = Ps2Controller::new(None);
        ps2.start();
        let mouse = |b: u8| {
            ps2.write_command(0xD4);
            ps2.write_data(b);
            ps2.read_data()
        };
        for b in [0xE8, 0x03, 0xF3, 40] {
            assert_eq!(mouse(b), 0xFA);
        }
        assert_eq!(mouse(0xE9), 0xFA);
        assert_eq!([ps2.read_data(), ps2.read_data(), ps2.read_data()], [0x00, 3, 40]);
        // The knock (rates 200, 100, 80) still selects IntelliMouse with
        // resolution writes in between.
        for b in [0xF3, 200, 0xE8, 0x00, 0xF3, 100, 0xE8, 0x00, 0xF3, 80] {
            assert_eq!(mouse(b), 0xFA);
        }
        assert_eq!(mouse(0xF2), 0xFA, "Get Device ID");
        assert_eq!(ps2.read_data(), 3, "IntelliMouse");
    }

    /// Set-3 make codes for the JIS keys, against xkeyboard-config
    /// sgi_vndr/indy(jp106) (X keycode - 8). IRIX drives the keyboard in set 3.
    #[test]
    fn jis_keys_set3() {
        let make = |ps2: &Ps2Controller, k: KeyCode| -> Vec<u8> {
            ps2.state.lock().rx_queue.clear();
            ps2.push_kb(k, true);
            ps2.state.lock().rx_queue.iter().map(|(b, _)| *b).collect()
        };
        let ps2 = Ps2Controller::new(None);
        ps2.start();
        { let mut s = ps2.state.lock(); s.scanning_enabled = true; s.scancode_set = 3; }

        assert_eq!(make(&ps2, KeyCode::Backslash), [0x5C], "ANSI \\| key");
        ps2.set_layout(KeyboardLayout::Jis);
        assert_eq!(make(&ps2, KeyCode::Backslash), [0x53], "JIS ]}} key (<AC12> = 91)");
        assert_eq!(make(&ps2, KeyCode::IntlYen), [0x5C], "JIS yen key (<AE13> = <BKSL> = 100)");
        assert_eq!(make(&ps2, KeyCode::IntlRo), [0x51], "JIS ro key (<AB11> = 89)");
        assert_eq!(make(&ps2, KeyCode::NonConvert), [0x85]);
        assert_eq!(make(&ps2, KeyCode::Convert), [0x86]);
        assert_eq!(make(&ps2, KeyCode::KanaMode), [0x87]);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum ScancodeSet1 {
    Esc = 0x01,
    Key1 = 0x02,
    Key2 = 0x03,
    Key3 = 0x04,
    Key4 = 0x05,
    Key5 = 0x06,
    Key6 = 0x07,
    Key7 = 0x08,
    Key8 = 0x09,
    Key9 = 0x0A,
    Key0 = 0x0B,
    Minus = 0x0C,
    Equals = 0x0D,
    Backspace = 0x0E,
    Tab = 0x0F,
    Q = 0x10,
    W = 0x11,
    E = 0x12,
    R = 0x13,
    T = 0x14,
    Y = 0x15,
    U = 0x16,
    I = 0x17,
    O = 0x18,
    P = 0x19,
    LBracket = 0x1A,
    RBracket = 0x1B,
    Enter = 0x1C,
    LCtrl = 0x1D,
    A = 0x1E,
    S = 0x1F,
    D = 0x20,
    F = 0x21,
    G = 0x22,
    H = 0x23,
    J = 0x24,
    K = 0x25,
    L = 0x26,
    Semicolon = 0x27,
    Quote = 0x28,
    Backquote = 0x29,
    LShift = 0x2A,
    Backslash = 0x2B,
    Z = 0x2C,
    X = 0x2D,
    C = 0x2E,
    V = 0x2F,
    B = 0x30,
    N = 0x31,
    M = 0x32,
    Comma = 0x33,
    Period = 0x34,
    Slash = 0x35,
    RShift = 0x36,
    KeypadStar = 0x37,
    LAlt = 0x38,
    Space = 0x39,
    CapsLock = 0x3A,
    F1 = 0x3B,
    F2 = 0x3C,
    F3 = 0x3D,
    F4 = 0x3E,
    F5 = 0x3F,
    F6 = 0x40,
    F7 = 0x41,
    F8 = 0x42,
    F9 = 0x43,
    F10 = 0x44,
    NumLock = 0x45,
    ScrollLock = 0x46,
    Keypad7 = 0x47,
    Keypad8 = 0x48,
    Keypad9 = 0x49,
    KeypadMinus = 0x4A,
    Keypad4 = 0x4B,
    Keypad5 = 0x4C,
    Keypad6 = 0x4D,
    KeypadPlus = 0x4E,
    Keypad1 = 0x4F,
    Keypad2 = 0x50,
    Keypad3 = 0x51,
    Keypad0 = 0x52,
    KeypadPeriod = 0x53,
    IntlBackslash = 0x56, // ISO 102nd key (< > |), left of Z on European keyboards
    F11 = 0x57,
    F12 = 0x58,
    // JIS 106/109 keys
    KanaMode = 0x70,
    IntlRo = 0x73,     // \ _ left of right Shift
    Convert = 0x79,    // Henkan
    NonConvert = 0x7B, // Muhenkan
    IntlYen = 0x7D,    // ¥ | left of Backspace

    // Extended
    KeypadEnter = 0xE01C,
    RCtrl = 0xE01D,
    KeypadSlash = 0xE035,
    RAlt = 0xE038,
    Home = 0xE047,
    Up = 0xE048,
    PageUp = 0xE049,
    Left = 0xE04B,
    Right = 0xE04D,
    End = 0xE04F,
    Down = 0xE050,
    PageDown = 0xE051,
    Insert = 0xE052,
    Delete = 0xE053,
    LGUI = 0xE05B,
    RGUI = 0xE05C,
    Apps = 0xE05D,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum ScancodeSet2 {
    F9 = 0x01,
    F5 = 0x03,
    F3 = 0x04,
    F1 = 0x05,
    F2 = 0x06,
    F12 = 0x07,
    F10 = 0x09,
    F8 = 0x0A,
    F6 = 0x0B,
    F4 = 0x0C,
    Tab = 0x0D,
    Backquote = 0x0E,
    LAlt = 0x11,
    LShift = 0x12,
    LCtrl = 0x14,
    Q = 0x15,
    Key1 = 0x16,
    Z = 0x1A,
    S = 0x1B,
    A = 0x1C,
    W = 0x1D,
    Key2 = 0x1E,
    C = 0x21,
    X = 0x22,
    D = 0x23,
    E = 0x24,
    Key4 = 0x25,
    Key3 = 0x26,
    Space = 0x29,
    V = 0x2A,
    F = 0x2B,
    T = 0x2C,
    R = 0x2D,
    Key5 = 0x2E,
    N = 0x31,
    B = 0x32,
    H = 0x33,
    G = 0x34,
    Y = 0x35,
    Key6 = 0x36,
    M = 0x3A,
    J = 0x3B,
    U = 0x3C,
    Key7 = 0x3D,
    Key8 = 0x3E,
    Comma = 0x41,
    K = 0x42,
    I = 0x43,
    O = 0x44,
    Key0 = 0x45,
    Key9 = 0x46,
    Period = 0x49,
    Slash = 0x4A,
    L = 0x4B,
    Semicolon = 0x4C,
    P = 0x4D,
    Minus = 0x4E,
    Quote = 0x52,
    LBracket = 0x54,
    Equals = 0x55,
    CapsLock = 0x58,
    RShift = 0x59,
    Enter = 0x5A,
    RBracket = 0x5B,
    Backslash = 0x5D,
    IntlBackslash = 0x61, // ISO 102nd key (< > |), left of Z on European keyboards
    KanaMode = 0x13,   // JIS
    IntlRo = 0x51,     // JIS \ _ left of right Shift
    Convert = 0x64,    // JIS Henkan
    NonConvert = 0x67, // JIS Muhenkan
    IntlYen = 0x6A,    // JIS ¥ | left of Backspace
    Backspace = 0x66,
    Keypad1 = 0x69,
    Keypad4 = 0x6B,
    Keypad7 = 0x6C,
    KeypadPeriod = 0x71,
    Keypad0 = 0x70,
    Keypad2 = 0x72,
    Keypad5 = 0x73,
    Keypad6 = 0x74,
    Keypad8 = 0x75,
    Esc = 0x76,
    NumLock = 0x77,
    F11 = 0x78,
    KeypadPlus = 0x79,
    Keypad3 = 0x7A,
    KeypadMinus = 0x7B,
    KeypadStar = 0x7C,
    Keypad9 = 0x7D,
    ScrollLock = 0x7E,
    F7 = 0x83,

    // Extended
    End = 0xE069,
    Left = 0xE06B,
    Home = 0xE06C,
    Insert = 0xE070,
    Delete = 0xE071,
    Down = 0xE072,
    Right = 0xE074,
    Up = 0xE075,
    PageDown = 0xE07A,
    PageUp = 0xE07D,
    RAlt = 0xE011,
    RCtrl = 0xE014,
    KeypadSlash = 0xE04A,
    KeypadEnter = 0xE05A,
    LGUI = 0xE01F,
    RGUI = 0xE027,
    Apps = 0xE02F,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ScancodeSet3 {
    A = 0x1C,
    B = 0x32,
    C = 0x21,
    D = 0x23,
    E = 0x24,
    F = 0x2B,
    G = 0x34,
    H = 0x33,
    I = 0x43,
    J = 0x3B,
    K = 0x42,
    L = 0x4B,
    M = 0x3A,
    N = 0x31,
    O = 0x44,
    P = 0x4D,
    Q = 0x15,
    R = 0x2D,
    S = 0x1B,
    T = 0x2C,
    U = 0x3C,
    V = 0x2A,
    W = 0x1D,
    X = 0x22,
    Y = 0x35,
    Z = 0x1A,
    Key0 = 0x45,
    Key1 = 0x16,
    Key2 = 0x1E,
    Key3 = 0x26,
    Key4 = 0x25,
    Key5 = 0x2E,
    Key6 = 0x36,
    Key7 = 0x3D,
    Key8 = 0x3E,
    Key9 = 0x46,
    Backquote = 0x0E,
    Minus = 0x4E,
    Equals = 0x55,
    Backslash = 0x5C,
    IntlBackslash = 0x13, // ISO 102nd key (< > |), left of Z on European keyboards
    // Codes from xkeyboard-config sgi_vndr/indy (X keycode - 8).
    NonUsHash = 0x53,  // key left of Enter on ISO (# ~) and JIS (] }) boards
    IntlRo = 0x51,     // JIS \ _ left of right Shift
    NonConvert = 0x85, // JIS Muhenkan
    Convert = 0x86,    // JIS Henkan
    KanaMode = 0x87,   // JIS Katakana/Hiragana
    Backspace = 0x66,
    Space = 0x29,
    Tab = 0x0D,
    CapsLock = 0x14,
    LShift = 0x12,
    LCtrl = 0x11,
    LAlt = 0x19,
    RShift = 0x59,
    RCtrl = 0x58,
    RAlt = 0x39,
    Enter = 0x5A,
    Esc = 0x08,
    F1 = 0x07,
    F2 = 0x0F,
    F3 = 0x17,
    F4 = 0x1F,
    F5 = 0x27,
    F6 = 0x2F,
    F7 = 0x37,
    F8 = 0x3F,
    F9 = 0x47,
    F10 = 0x4F,
    F11 = 0x56,
    F12 = 0x5E,
    PrintScreen = 0x57,
    ScrollLock = 0x5F,
    Pause = 0x62,
    Insert = 0x67,
    Home = 0x6E,
    PageUp = 0x6F,
    Delete = 0x64,
    End = 0x65,
    PageDown = 0x6D,
    Up = 0x63,
    Left = 0x61,
    Down = 0x60,
    Right = 0x6A,
    NumLock = 0x76,
    KeypadSlash = 0x77,
    KeypadStar = 0x7E,
    KeypadMinus = 0x84,
    KeypadPlus = 0x7C,
    KeypadEnter = 0x79,
    KeypadPeriod = 0x71,
    Keypad0 = 0x70,
    Keypad1 = 0x69,
    Keypad2 = 0x72,
    Keypad3 = 0x7A,
    Keypad4 = 0x6B,
    Keypad5 = 0x73,
    Keypad6 = 0x74,
    Keypad7 = 0x6C,
    Keypad8 = 0x75,
    Keypad9 = 0x7D,
    LBracket = 0x54,
    RBracket = 0x5B,
    Semicolon = 0x4C,
    Quote = 0x52,
    Comma = 0x41,
    Period = 0x49,
    Slash = 0x4A,
    LGUI = 0x8B,
    RGUI = 0x8C,
    Apps = 0x8D,
}
