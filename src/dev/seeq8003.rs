// SEEQ 8003 / 80C03 Ethernet Data Link Controller emulation
//
// The Indy's and Indigo2's onboard Ethernet, behind HPC3's Ethernet DMA. Its
// frames go to the backend `[network]` selects (the NAT gateway, by default at
// 192.168.0.1 on `nat_subnet`, a PCAP bridge or a stream segment), which runs
// on the `seeq-net` thread.
//
// RX DMA buffer layout (per IRIX if_ec2.c / seeq.h):
//   [2 bytes pad][ethernet frame][1 byte SEEQ status]
// The status byte (SEQ_RS_GOOD etc.) is appended as the last DMA byte,
// not read from a register on a per-frame basis.
//
// Register model: the SEEQ status registers (rx_stat/tx_stat) hold device-level
// OLD/NEW status for interrupt acknowledgement only.

use crate::irq::IrqLine;
use std::io::Write;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use crate::traits::CyclesPtr;
use crate::devlog::LogModule;
use parking_lot::Mutex;
use std::thread;
use std::time::Duration;


use crate::net::{eth_summary, mac_str, GatewayConfig, Link, NatControl, Rings};
use crate::traits::{BusRead8, BusRead16, BusRead32, BusRead64, BUS_OK, BUS_ERR, BusDevice, Device, DmaClient, DmaStatus, Resettable, RxRoom, Saveable};
use crate::snapshot::{get_field, toml_u8, u8_slice_to_toml, load_u8_slice, hex_u8};

// ── Register offsets (A2:A0) ──────────────────────────────────────────────────
pub const SEEQ_STATION_ADDR_0: u32 = 0x00;
pub const SEEQ_STATION_ADDR_1: u32 = 0x01;
pub const SEEQ_STATION_ADDR_2: u32 = 0x02;
pub const SEEQ_STATION_ADDR_3: u32 = 0x03;
pub const SEEQ_STATION_ADDR_4: u32 = 0x04;
pub const SEEQ_STATION_ADDR_5: u32 = 0x05;
pub const SEEQ_RX_REG: u32 = 0x06; // Read: RX Status  Write: RX Command
pub const SEEQ_TX_REG: u32 = 0x07; // Read: TX Status  Write: TX Command

// ── RX Command bits (written to SEEQ_RX_REG) ─────────────────────────────────
// From seeq.h: SEQ_RC_*
pub mod rx_cmd {
    pub const INTOVERFLOW: u8 = 0x01; // interrupt on overflow
    pub const INTCRC:      u8 = 0x02; // interrupt on CRC error
    pub const INTDRIBBLE:  u8 = 0x04; // interrupt on dribble error
    pub const INTSHORT:    u8 = 0x08; // interrupt on short frame
    pub const INTEOF:      u8 = 0x10; // interrupt on good end-of-frame
    // bits 5 unused
    pub const MATCH1:      u8 = 0x40; // match mode bit 1
    pub const MATCH0:      u8 = 0x80; // match mode bit 0

    pub const MATCH_MASK:       u8 = MATCH1 | MATCH0;
    pub const MATCH_DISABLE:    u8 = 0x00; // receiver disabled
    pub const MATCH_PROMISCUOUS:u8 = 0x40; // SEQ_RC_RALL: receive all
    pub const MATCH_STA_BCAST:  u8 = 0x80; // SEQ_RC_RSB: station + broadcast
    pub const MATCH_STA_MULTI:  u8 = 0xC0; // SEQ_RC_RSMB: station + broadcast + multicast
}

// ── RX Status bits (read from SEEQ_RX_REG) ───────────────────────────────────
// From seeq.h: SEQ_RS_*
pub mod rx_stat {
    pub const OLD:      u8 = 0x80; // 1 = status already read (stale), 0 = new
    pub const GOOD:     u8 = 0x20; // good frame received (SEQ_RS_GOOD)
    pub const END:      u8 = 0x10; // end of frame seen   (SEQ_RS_END)
    pub const SHORT:    u8 = 0x08; // short frame         (SEQ_RS_SHORT)
    pub const DRIBBLE:  u8 = 0x04; // dribble error       (SEQ_RS_DRBL)
    pub const CRC:      u8 = 0x02; // CRC error           (SEQ_RS_CRC)
    pub const OVERFLOW: u8 = 0x01; // overflow            (SEQ_RS_OFLOW)
}

// ── TX Command bits (written to SEEQ_TX_REG) ─────────────────────────────────
// From seeq.h: SEQ_XC_* (bank select in bits 7:5)
pub mod tx_cmd {
    pub const BANK_MASK:  u8 = 0x60; // bits 6:5 = register bank select
    pub const BANK0:      u8 = 0x00; // SEQ_XC_REGBANK0: station addr
    pub const BANK1:      u8 = 0x20; // SEQ_XC_REGBANK1: multicast lsb
    pub const BANK2:      u8 = 0x40; // SEQ_XC_REGBANK2: multicast msb, ctl
    pub const INTGOOD:    u8 = 0x08; // SEQ_XC_INTGOOD:  interrupt on successful tx
    pub const INT16TRY:   u8 = 0x04; // SEQ_XC_INT16TRY: interrupt on 16 retries
    pub const INTCOLL:    u8 = 0x02; // SEQ_XC_INTCOLL:  interrupt on collision
    pub const INTUFLOW:   u8 = 0x01; // SEQ_XC_INTUFLOW: interrupt on underflow
}

// ── TX Status bits (read from SEEQ_TX_REG) ───────────────────────────────────
// From seeq.h: SEQ_XS_*
pub mod tx_stat {
    pub const OLD:     u8 = 0x80; // 1 = status already read (stale), 0 = new
    pub const LATECOL: u8 = 0x10; // late collision
    pub const SUCCESS: u8 = 0x08; // successful transmission (SEQ_XS_SUCCESS)
    pub const R16:     u8 = 0x04; // 16 retries (SEQ_XS_16TRY)
    pub const COLL:    u8 = 0x02; // collision   (SEQ_XS_COLL)
    pub const UFLOW:   u8 = 0x01; // underflow   (SEQ_XS_UFLOW)
}

// ── Status byte appended to RX DMA buffer (SEQ_RS_GOOD etc.) ─────────────────
// This is the byte the SEEQ appends at the end of the DMA'd frame data.
// IRIX reads it as: rstat = *((caddr_t)eh + rlen)
const RX_STATUS_GOOD: u8 = rx_stat::GOOD | rx_stat::END; // 0x30


// ── 80C03 bank-select bits in tx_cmd ──────────────────────────────────────────
// Written to SEEQ_TX_REG; selects which registers are exposed at addrs 0-5.
pub mod bank {
    pub const MASK: u8 = 0x60;
    pub const B0:   u8 = 0x00; // Station address (write) / collision counters (read)
    pub const B1:   u8 = 0x20; // Multicast hash LSB
    pub const B2:   u8 = 0x40; // Multicast hash MSB + control register
}

// ── 80C03 read-mode register layout (regs 0-5, all banks read-mode is the same) ──
// reg 0-1: coll_xmit[0-1]  (TX collision counter, per-packet)
// reg 2-3: coll_total[0-1] (total collision counter)
// reg 4:   fill / unused
// reg 5:   flags — SEQ_XS_NO_SQE(0x01) | SEQ_XS_NO_CARRIER(0x02)
//
// coll_xmit[0] == 0  → driver detects SGI EDLC (80C03)
// flags = SEQ_XS_NO_SQE (bit 0) → carrier present, no SQE heartbeat (normal 10base-T)
pub mod edlc_flags {
    pub const NO_SQE:     u8 = 0x01; // SQE absent (normal for 10base-T)
    pub const NO_CARRIER: u8 = 0x02; // No carrier detected (fault)
}

// ── Internal register state ───────────────────────────────────────────────────
/// The most a partial transmit frame may hold before it is given up on (a jumbo frame is 9 KB).
const TX_PARTIAL_MAX: usize = 16 * 1024;

pub struct SeeqState {
    pub rx_cmd:   u8,
    pub rx_stat:  u8,
    pub tx_cmd:   u8,
    pub tx_stat:  u8,
    station_addr: [u8; 6],
    // 80C03 bank 1: multicast hash filter (48-bit, 6 bytes)
    mcast_lsb:    [u8; 6],
    // 80C03 bank 2: multicast hash MSB (2 bytes), pktgap, ctl
    mcast_msb:    [u8; 2],
    pktgap:       u8,
    ctl:          u8,
    /// Interrupt pending — set when an unacknowledged interrupt is outstanding.
    pub intpend:  bool,
    /// Diagnostic tallies for the receive pump, printed by `seeq status`.
    /// Which of these stops moving at a stall says whether frames are being
    /// lost to a stopped channel, there are none to give, or we are
    /// delivering into a guest that has stopped reaping them.
    rx_delivered: u64,
    rx_lost: u64,
    /// Frames cut short by the receive buffer (HPC3's RBO).
    rx_truncated: u64,
    rx_nothing: u64,
    /// Frames the address filter dropped, and of those, how many arrived
    /// while the receiver was off (rx_cmd match mode 0, as during the
    /// driver's reset of the interface). Nothing else reports either.
    rx_filtered: u64,
    rx_disabled: u64,
    /// Receive FIFO overflows: frames cut off because the channel stopped.
    rx_overflows: u64,
    /// Receive hold (see `RX_HOLD_LAST_MAX`): how often a frame was held for
    /// room, and how often a hold ran out.
    rx_holds: u64,
    rx_hold_timeouts: u64,
    /// Monotonic lock counter — incremented on every mutex acquisition.
    /// Prefix all debug messages with this to correlate across threads.
    pub ts:       u32,
}


// ── Ring-buffer capacity (number of frames) ───────────────────────────────────
const CHAN_CAPACITY: usize = 256;

// Max RX frames the enet thread drains from the ring per loop iteration before
// yielding to TX/interrupt work. Lets it clear a burst of address-filtered
// chatter (a busy LAN in promiscuous PCAP mode floods the ring with frames the
// guest rejects) in one pass, so chatter can't pin the ring full and starve the
// guest's own frames. Bounded so TX and interrupt servicing still run.
const RX_DRAIN_CAP: usize = 256;

// ── Receive hold (host side; a model choice, not hardware behaviour) ─────────
//
// On the wire, a frame that reaches the SEEQ while HPC3's receive channel is
// stopped is lost (inferred, strong, from the HPC3 and SEEQ documents: nothing
// can hold a frame across a stopped channel). The emulated network's far end
// has no wire rate, so it can deliver a burst far faster than a guest re-arms
// its ring, and IRIX answers a ring the channel overran in the middle of its
// interrupt pass by resetting the interface and losing every frame in it.
//
// So, unless `[network] rx_hold = false`, frames for the guest wait in the
// link's ring, off the virtual wire, while the next frame would fill the
// descriptor that ends the chain although the driver still has frames to reap
// and is about to move the end on. Nothing is paced: frames flow as fast as
// descriptors free up. A frame that reaches a channel that is already stopped
// is not held: the hardware loses it, and a held one would reach the guest
// after a restart or reinit. A hold gives up after this long, for a driver
// that has reaped everything it will but left the end where it is (no
// buffers): the frame then fills it and the channel stops where the driver
// expects. A driver that stays out of buffers pays this once per restart.
const RX_HOLD_LAST_MAX: Duration = Duration::from_millis(100);

// ── Transmit gap (host side; a model choice, not hardware behaviour) ─────────
//
// On the wire, a frame takes 51 us to 1.2 ms to go out at 10 Mbit/s, so HPC3
// cannot finish a frame the driver queued a few instructions earlier. IRIX 5.3
// depends on that: it queues a packet, moves the end-of-chain mark on, then
// reads the channel's ACTIVE bit. If the channel has stopped, it restarts it
// at the first descriptor after NBDP without TXD, and walks the ring until it
// finds one. If the packet just queued is already sent, every descriptor has
// TXD, and the walk loops for ever (the kernel hangs in the Ethernet start
// routine, at splimp). The emulated channel can do that whenever the CPU
// thread is held up between the two steps.
//
// So a frame does not start until the CPU has run this many cycles since the
// previous frame ended, or while the CPU is parked in its idle loop. A packet
// queued while the channel is active then cannot be sent before the driver
// reads ACTIVE. The gap is small next to the wire time, so it limits only
// small-frame rates (about 20,000 frames for each 100 guest MIPS).
const TX_GAP_CYCLES: u64 = 5_000;
// How long the enet thread waits for the gap to pass: it starts short and
// doubles, so a CPU stopped in the monitor costs few wake-ups.
const TX_GAP_POLL_MIN: Duration = Duration::from_micros(10);
const TX_GAP_POLL_MAX: Duration = Duration::from_millis(1);

// ── Main device struct ────────────────────────────────────────────────────────
pub struct Seeq8003 {
    state:    Arc<Mutex<SeeqState>>,
    /// The interrupt line. Driven with SeeqState's lock held, so whatever it
    /// leads into must not take that lock again.
    irq: Option<IrqLine>,
    rx_dma:   Option<Arc<dyn DmaClient>>,
    tx_dma:   Option<Arc<dyn DmaClient>>,
    in_reset: Arc<AtomicBool>, // CH_RESET edge — lock-free check in pump thread
    /// The enet thread is holding a frame for room (see `RX_HOLD_LAST_MAX`).
    rx_holding: Arc<AtomicBool>,
    /// How long a hold lasts before the frame goes in (`RX_HOLD_LAST_MAX`;
    /// tests shorten it).
    hold_last_max: Duration,
    config:   GatewayConfig,
    running:  Arc<AtomicBool>,
    /// The enet thread of the current run. `stop` waits for it.
    enet:     Mutex<Option<thread::JoinHandle<()>>>,
    /// The network backend: see [`Net`].
    net:      Mutex<Net>,
    /// Activity heartbeat — shared with Rex3 display thread.
    heartbeat: Arc<AtomicU64>,
    /// The CPU's cycle counter, for the transmit gap (`TX_GAP_CYCLES`).
    /// Unset (tests, a machine that does not wire it): no gap.
    cpu_cycles: Arc<OnceLock<CyclesPtr>>,
    /// The machine's parking: a parked CPU's count stands still.
    parking: Arc<OnceLock<Arc<crate::cpu::smp::Parking>>>,
}

/// The network backend behind the Ethernet. Each `start` runs a fresh
/// backend with new rings, through the [`Session`](crate::net::Session) the
/// NICs share.
struct Net {
    session: crate::net::Session,
    /// enet waits on this for frames from the backend; `kick_*` notifies it.
    rx_wake: Option<Arc<crate::net::Wake>>,
    /// The running backend's status report, for a backend that has one.
    reporter: Option<Arc<dyn crate::net::NetBackend + Send + Sync>>,
    frames: Option<Arc<AtomicU64>>,
    /// The backend's controls, which every link of the run shares. A SEEQ
    /// with no link has a set of its own, so the monitor's `net` commands work.
    nat: Arc<NatControl>,
}

/// Lock a SeeqState mutex and bump the timestamp in one step.
macro_rules! lock_state {
    ($mutex:expr) => {{
        let mut st = $mutex.lock();
        st.ts = st.ts.wrapping_add(1);
        st
    }};
}

/// Result of a TX pump: applied under SeeqState lock.
enum TxPumpResult {
    Nothing,
    Sent { dma_irq: bool },
}

/// Result of an RX pump: applied under SeeqState lock.
enum RxPumpResult {
    Nothing,
    Filtered, // frame rejected by address_filter (not for the guest) and discarded
    /// Reached the chip while it could not take it, and was lost.
    Lost,
    Delivered { dma_irq: bool, frame_len: usize },
    /// Longer than its receive buffer: HPC3 stopped the channel (RBO) and
    /// the frame went in cut short. Not a good frame.
    Truncated { dma_irq: bool },
    /// The channel stopped part way through the frame for no reason of its
    /// own (no buffer overflow): the SEEQ's receive FIFO was not drained.
    Overflowed,
    /// Held off the wire for room (host side): the frame stays in the ring.
    Held,
}

// ── Seeq8003 ─────────────────────────────────────────────────────────────────
impl Seeq8003 {
    pub fn new(irq: Option<IrqLine>,
               rx_dma: Option<Arc<dyn DmaClient>>,
               tx_dma: Option<Arc<dyn DmaClient>>,
               heartbeat: Arc<AtomicU64>) -> Self {
        Self::with_config(irq, rx_dma, tx_dma, GatewayConfig::default(), heartbeat)
    }

    pub fn with_config(irq: Option<IrqLine>,
                       rx_dma: Option<Arc<dyn DmaClient>>,
                       tx_dma: Option<Arc<dyn DmaClient>>,
                       config: GatewayConfig,
                       heartbeat: Arc<AtomicU64>) -> Self {
        Self {
            state: Arc::new(Mutex::new(SeeqState {
                rx_cmd:       0,
                rx_stat:      rx_stat::OLD, // initially stale / no new status
                tx_cmd:       0,
                tx_stat:      tx_stat::OLD | tx_stat::SUCCESS, // ready
                station_addr: [0; 6],
                mcast_lsb:    [0; 6],
                mcast_msb:    [0; 2],
                pktgap:       0,
                ctl:          0,
                intpend:      false,
                rx_delivered: 0,
                rx_lost: 0,
                rx_truncated: 0,
                rx_nothing: 0,
                rx_filtered: 0,
                rx_disabled: 0,
                rx_overflows: 0,
                rx_holds: 0,
                rx_hold_timeouts: 0,
                ts:           0,
            })),
            irq, rx_dma, tx_dma,
            in_reset: Arc::new(AtomicBool::new(false)),
            rx_holding: Arc::new(AtomicBool::new(false)),
            hold_last_max: RX_HOLD_LAST_MAX,
            config,
            running:  Arc::new(AtomicBool::new(false)),
            enet:     Mutex::new(None),
            net:      Mutex::new(Net { session: Default::default(), rx_wake: None, reporter: None, frames: None, nat: NatControl::new() }),
            heartbeat,
            cpu_cycles: Arc::new(OnceLock::new()),
            parking: Arc::new(OnceLock::new()),
        }
    }

    /// Give the transmit gap (`TX_GAP_CYCLES`) the CPU's cycle counter. The
    /// CPU is built after this device, so it comes in here, once.
    pub fn set_cpu_cycles(&self, cycles: CyclesPtr, parking: Arc<crate::cpu::smp::Parking>) {
        let _ = self.cpu_cycles.set(cycles);
        let _ = self.parking.set(parking);
    }

    /// Whether the transmit gap holds the next frame back: the CPU has not
    /// run `TX_GAP_CYCLES` since the last frame ended (`last_end`) and is not
    /// parked (`idle-pause`; without it an idle CPU spins and its count moves).
    fn tx_gap_holds(cpu_cycles: &OnceLock<CyclesPtr>, parking: &OnceLock<Arc<crate::cpu::smp::Parking>>, last_end: Option<u64>) -> bool {
        let (Some(c), Some(end)) = (cpu_cycles.get(), last_end) else { return false };
        #[cfg(feature = "idle-pause")]
        if parking.get().is_some_and(|p| p.any_parked()) { return false; }
        #[cfg(not(feature = "idle-pause"))]
        let _ = parking;
        c.get().wrapping_sub(end) < TX_GAP_CYCLES
    }

    /// Connect to the backend `[network]` selected. It runs from `start` to
    /// `stop`. Attach before the first `start`: a SEEQ with no link has no
    /// network.
    pub fn attach(&self, link: Link) {
        let mut net = self.net.lock();
        net.nat = link.nat();
        net.rx_wake = Some(link.rx_wake());
        net.frames = Some(link.frames());
        net.session.attach(link);
    }

    fn raise_interrupt(state: &mut SeeqState, dma_irq: bool, irq: &Option<IrqLine>) {
        // Interrupt when status is NEW (OLD=0) and the corresponding IRQ enable bit is set.
        let rx_irq = (state.rx_stat & rx_stat::OLD) == 0 && {
            let enabled = state.rx_cmd & 0x1f;
            let status  = state.rx_stat & 0x1f;
            enabled & status != 0
        };
        let tx_irq = (state.tx_stat & tx_stat::OLD) == 0 && {
            let enabled = state.tx_cmd & 0x0f;
            let status  = state.tx_stat & 0x0f;
            enabled & status != 0
        };
        // dma_irq: DMA channel raised its own IRQ (xie), independent of SEEQ status.
        //
        // HPC3 holds its Ethernet interrupt until the driver writes CLRINT
        // (inferred from the HPC3 specification: a status bit readable until
        // written, which every driver clears and then scans its rings). So
        // this only raises; `reset_interrupt` lowers it. A PIO read of a SEEQ
        // status register clears the SEEQ's own INT pin, not HPC3's output.
        if (tx_irq || rx_irq || dma_irq) && !state.intpend {
            state.intpend = true;
            if let Some(irq) = irq { irq.set(true); }
        }
    }

    /// Shared NAT control/stats handle (debug toggles, table reset, and the
    /// guest-frame counter the GUI's network indicator samples).
    pub fn nat_control(&self) -> Arc<NatControl> {
        self.net.lock().nat.clone()
    }

    /// Guest frames the backend has processed (see `Workstation::net_frames`).
    pub fn frames(&self) -> Option<Arc<AtomicU64>> {
        self.net.lock().frames.clone()
    }

    /// NAT addresses this gateway hands the guest: (client_ip, gateway_ip,
    /// netmask) — i.e. what the guest's ec0 should be configured as.
    pub fn gateway_addrs(&self) -> (std::net::Ipv4Addr, std::net::Ipv4Addr, std::net::Ipv4Addr) {
        (self.config.client_ip, self.config.gateway_ip, self.config.netmask)
    }

    /// Deassert the interrupt line. Called when the driver writes CLRINT.
    /// Mark both status registers as OLD so raise_interrupt won't immediately re-raise.
    pub fn reset_interrupt(&self) {
        let mut st = lock_state!(self.state);
        st.rx_stat |= rx_stat::OLD;
        st.tx_stat |= tx_stat::OLD;
        st.intpend = false;
        dlog_dev!(LogModule::Seeq, "[ts={}] raise_interrupt caller=reset_interrupt(CLRINT) rx_stat={:02x} rx_cmd={:02x} tx_stat={:02x} tx_cmd={:02x}", st.ts, st.rx_stat, st.rx_cmd, st.tx_stat, st.tx_cmd);
        if let Some(ref irq) = self.irq { irq.set(false); }
    }

    /// Raise the interrupt for a condition HPC3 signals itself (a receive
    /// buffer overflow that CLRINT does not clear).
    pub fn raise_dma_interrupt(&self) {
        let mut st = lock_state!(self.state);
        Self::raise_interrupt(&mut st, true, &self.irq);
    }

    /// Returns true if an unacknowledged interrupt is pending.
    pub fn is_interrupt_pending(&self) -> bool {
        lock_state!(self.state).intpend
    }

    fn address_filter_state(st: &SeeqState, frame: &[u8]) -> bool {
        Self::address_filter(st.rx_cmd, &st.station_addr, frame)
    }

    fn address_filter(rx_cmd: u8, station_addr: &[u8; 6], frame: &[u8]) -> bool {
        if frame.len() < 6 { return false; }
        const BCAST: [u8; 6] = [0xff; 6];
        let dst = &frame[0..6];
        match rx_cmd & rx_cmd::MATCH_MASK {
            rx_cmd::MATCH_DISABLE     => false,
            rx_cmd::MATCH_PROMISCUOUS => true,
            rx_cmd::MATCH_STA_BCAST  =>
                dst == BCAST || dst == station_addr.as_ref(),
            rx_cmd::MATCH_STA_MULTI  =>
                dst == BCAST || dst == station_addr.as_ref() || dst[0] & 1 != 0,
            _ => dst == BCAST || dst == station_addr.as_ref(),
        }
    }

    /// Drain TX DMA into a frame and push it to the NAT thread.
    /// Runs WITHOUT SeeqState lock. Returns a TxPumpResult to be applied under SeeqState lock.
    ///
    /// `partial` holds the bytes of a frame whose last descriptor has not been
    /// reached yet. The poll can catch a chain the driver is still extending
    /// (the channel stops at the end of what is there and is started again),
    /// and the bytes it read are gone from the channel: kept here, they join
    /// the rest of the frame; dropped, the rest goes out as a frame of its own,
    /// starting in the middle of a packet.
    fn pump_tx(tx_dma: &Arc<dyn DmaClient>,
               tx_prod: &mut rtrb::Producer<Vec<u8>>,
               tx_wake: &Arc<crate::net::Wake>,
               in_reset: &Arc<AtomicBool>,
               partial: &mut Vec<u8>) -> TxPumpResult {
        if in_reset.load(Ordering::Relaxed) { partial.clear(); return TxPumpResult::Nothing; }
        let mut frame = std::mem::take(partial);
        if frame.capacity() == 0 { frame.reserve(1518); }
        let mut got_eop = false;
        let mut dma_st = DmaStatus::ok();
        // Bulk reads stop at the packet-end unit, as the per-byte loop did.
        // A short read (fewer bytes than the scratch) is the channel
        // running dry or stopping, and ends this poll as `None` did: bytes
        // past it belong to the next poll's frame.
        let mut scratch = [0u8; 512];
        while let Some((n, dst)) = tx_dma.read_bulk(&mut scratch) {
            if n == 0 { break; }
            frame.extend_from_slice(&scratch[..n]);
            dma_st = dst;
            if dst.eop() { got_eop = true; break; }
            // No frame is this long: the channel is not delivering one.
            if frame.len() > TX_PARTIAL_MAX { frame.clear(); }
            if n < scratch.len() { break; }
        }
        if frame.is_empty() { return TxPumpResult::Nothing; }
        if !got_eop { *partial = frame; return TxPumpResult::Nothing; }

        dlog_dev!(LogModule::Seeq, "SEEQ TX {} dma_st={:#x}", eth_summary(&frame), dma_st.0);

        crate::pf_instant!(crate::perfetto::events::ENET_TX, frame.len());
        let _ = tx_prod.push(frame);
        tx_wake.notify();

        TxPumpResult::Sent { dma_irq: dma_st.irq() }
    }

    /// Inject one pending RX frame into guest RAM via HPC3 RX DMA.
    /// Runs WITHOUT SeeqState lock. Address filter uses snapshots taken before this call.
    /// Returns an RxPumpResult to be applied under SeeqState lock.
    fn pump_rx(rx_dma: &Arc<dyn DmaClient>,
               rx_cons: &mut rtrb::Consumer<Vec<u8>>,
               rx_cmd_snap: u8,
               station_addr_snap: [u8; 6],
               in_reset: &Arc<AtomicBool>,
               hold: bool,
               hold_last: bool) -> RxPumpResult {
        let frame = match rx_cons.peek() {
            Ok(f) => f,
            Err(_) => return RxPumpResult::Nothing,
        };

        dlog_dev!(LogModule::Seeq, "SEEQ pump_rx: got frame {} bytes", frame.len());

        if !Self::address_filter(rx_cmd_snap, &station_addr_snap, frame) {
            dlog_dev!(LogModule::Seeq, "SEEQ pump_rx: address filter dropped {}", eth_summary(frame));
            let _ = rx_cons.pop(); // discard filtered frame
            crate::pf_instant!(crate::perfetto::events::ENET_RX_FILTERED);
            return RxPumpResult::Filtered;
        }

        // Only the last descriptor is worth waiting for. A stopped channel
        // loses the frame, as the hardware does.
        if hold && hold_last && rx_dma.rx_room() == RxRoom::Last {
            return RxPumpResult::Held;
        }

        dlog_dev!(LogModule::Seeq, "SEEQ RX {} → guest DMA", eth_summary(frame));

        // The frame is on the wire now: whatever happens next, it has left
        // the ring. A frame that reaches a chip in reset or a stopped receive
        // channel is lost (inferred, strong: neither the SEEQ's 16-byte FIFO
        // nor HPC3, which resets its FIFO pointers when the channel starts,
        // can hold a frame across a stop). Whether the loss also loads
        // overflow status and interrupts is unknown, so it does neither.
        let frame = rx_cons.pop().expect("peek succeeded so pop must succeed");
        if in_reset.load(Ordering::Relaxed) {
            dlog_dev!(LogModule::Seeq, "SEEQ pump_rx: in reset, frame lost: {}", eth_summary(&frame));
            crate::pf_instant!(crate::perfetto::events::ENET_RX_LOST);
            return RxPumpResult::Lost;
        }
        let dst = rx_dma.write(0, false); // pad[0]
        if dst.refused() {
            dlog_dev!(LogModule::Seeq, "SEEQ pump_rx: receive channel stopped ({:#x}), frame lost: {}", dst.0, eth_summary(&frame));
            crate::pf_instant!(crate::perfetto::events::ENET_RX_LOST);
            return RxPumpResult::Lost;
        }
        crate::pf_instant!(crate::perfetto::events::ENET_RX, frame.len());
        // Any write can end the frame's DMA with an interrupt (a frame longer
        // than its buffer stops the channel mid-frame), so keep every status.
        // The bulk write stops where the channel stops (overflow, EOX or
        // refused); the bytes it could not take would only have been
        // refused against the stopped channel, and the status byte below
        // still collects that refusal exactly as the per-byte writes did.
        let mut dma_st = dst | rx_dma.write(0, false); // pad[1]
        let (_, bulk_st) = rx_dma.write_bulk(&frame, false);
        dma_st |= bulk_st;
        // Status byte — eop=true so DmaStatus::EOP is set; also catches EOX/IRQ if chain ended.
        // HPC3 hands the descriptor back to the host as this write completes.
        dma_st |= rx_dma.write(RX_STATUS_GOOD as u32, true);

        dlog_dev!(LogModule::Seeq, "SEEQ pump_rx: frame delivered ({} bytes to DMA) dma_st={:#x} irq={}",
                  2 + frame.len() + 1, dma_st.0, dma_st.irq());
        // Inferred: once a frame has started, a channel that stops taking its
        // bytes leaves them in the SEEQ's 16-byte FIFO, which must be read
        // every 800 ns, so the frame overflows. A frame longer than its buffer
        // is HPC3's own receive buffer overflow instead.
        if dma_st.0 & DmaStatus::OVERFLOW != 0 {
            return RxPumpResult::Truncated { dma_irq: dma_st.irq() };
        }
        if dma_st.not_active() {
            return RxPumpResult::Overflowed;
        }

        RxPumpResult::Delivered { dma_irq: dma_st.irq(), frame_len: frame.len() }
    }

    /// The SEEQ's receive FIFO overflowed: load overflow status, which also
    /// stops HPC3's receive channel, and interrupt if overflow interrupts are
    /// enabled (receive command bit 0).
    pub fn rx_overflow(&self) {
        if let Some(dma) = &self.rx_dma { dma.overflow(); }
        let mut st = lock_state!(self.state);
        Self::load_rx_overflow(&mut st);
        Self::raise_interrupt(&mut st, false, &self.irq);
    }

    /// Load overflow status. The chip loads receive status for an overflow
    /// only when receive command bit 0 is set (established, SEEQ 8003 data
    /// sheet); otherwise the frame is discarded without trace. The data
    /// sheet's old/new write protection is not modelled for any receive
    /// status, so it is not applied here either.
    fn load_rx_overflow(st: &mut SeeqState) {
        st.rx_overflows += 1;
        if st.rx_cmd & rx_cmd::INTOVERFLOW != 0 {
            st.rx_stat = rx_stat::OVERFLOW;
        }
    }

    /// Return current RX status byte without side-effects (no OLD-marking).
    /// Used by HPC3 to mirror SEEQ status into rx_ctrl\[7:0\].
    pub fn get_rx_status(&self) -> u8 {
        lock_state!(self.state).rx_stat
    }

    /// Return current TX status byte without side-effects (no OLD-marking).
    /// Used by HPC3 to mirror SEEQ status into tx_ctrl\[7:0\].
    pub fn get_tx_status(&self) -> u8 {
        lock_state!(self.state).tx_stat
    }

    /// Wake the enet thread immediately to drain pending TX data.
    /// Call this when the TX DMA channel is activated with a descriptor ready.
    pub fn kick_tx(&self) {
        self.kick_enet();
    }

    /// Wake the enet thread to deliver any pending RX frames.
    /// Call this when the RX DMA channel is activated so queued frames aren't lost.
    pub fn kick_rx(&self) {
        self.kick_enet();
    }

    /// Wake the enet thread if it is holding a frame for room: the guest has
    /// done something (read the receive control register, as drivers do after
    /// re-arming) that may have made some.
    pub fn kick_if_holding(&self) {
        if self.rx_holding.load(Ordering::Relaxed) {
            self.kick_enet();
        }
    }

    /// Pretend the enet thread is holding a frame, for tests of what wakes it.
    #[cfg(test)]
    pub(crate) fn hold_for_test(&self) {
        self.rx_holding.store(true, Ordering::Relaxed);
    }

    fn kick_enet(&self) {
        if let Some(w) = self.net.lock().rx_wake.as_ref() {
            w.notify();
        }
    }

    /// Assert CH_RESET (rising edge): hold device in reset state.
    /// Does not clear registers — deassert_reset does that
    pub fn assert_reset(&self) {
        self.in_reset.store(true, Ordering::Relaxed);
    }

    /// Deassert CH_RESET (falling edge): clear registers.
    /// Clears command registers, marks both status registers as OLD (stale),
    /// re-evaluates the interrupt line.
    /// Does NOT touch station_addr, NAT connections, rx_queue, or tx_frame.
    pub fn deassert_reset(&self) {
        self.in_reset.store(false, Ordering::Relaxed);
        let mut st = lock_state!(self.state);
        st.rx_stat = rx_stat::OLD;
        st.tx_stat = tx_stat::OLD;
        st.rx_cmd  = 0;
        st.tx_cmd  = 0;
        st.ctl     = 0;
        dlog_dev!(LogModule::Seeq, "[ts={}] raise_interrupt caller=deassert_reset rx_stat={:02x} rx_cmd={:02x} tx_stat={:02x} tx_cmd={:02x}", st.ts, st.rx_stat, st.rx_cmd, st.tx_stat, st.tx_cmd);
        Self::raise_interrupt(&mut st, false, &self.irq);
    }

    /// Immediate reset (legacy): assert then immediately deassert.
    pub fn reset(&self) {
        self.assert_reset();
        self.deassert_reset();
    }

    pub fn read(&self, addr: u32) -> BusRead8 {
        let mut st = lock_state!(self.state);
        let val = match addr {
            SEEQ_STATION_ADDR_0..=SEEQ_STATION_ADDR_5 => {
                // 80C03: regs 0-5 are read-only collision counters / flags regardless of bank.
                // reg 0-1: coll_xmit (0 → driver identifies this as SGI 80C03 EDLC)
                // reg 2-3: coll_total (0)
                // reg 4:   fill (0)
                // reg 5:   flags — NO_SQE set (carrier present, no SQE = normal 10base-T)
                let idx = (addr - SEEQ_STATION_ADDR_0) as usize;
                if idx == 5 { edlc_flags::NO_SQE } else { 0x00 }
            }
            SEEQ_RX_REG => {
                let v = st.rx_stat;
                st.rx_stat |= rx_stat::OLD; // mark as read / stale
                dlog_dev!(LogModule::Seeq, "[ts={}] raise_interrupt caller=read_rx_reg rx_stat={:02x} rx_cmd={:02x} tx_stat={:02x} tx_cmd={:02x}", st.ts, st.rx_stat, st.rx_cmd, st.tx_stat, st.tx_cmd);
                Self::raise_interrupt(&mut st, false, &self.irq);
                v
            }
            SEEQ_TX_REG => {
                let v = st.tx_stat;
                st.tx_stat |= tx_stat::OLD;
                dlog_dev!(LogModule::Seeq, "[ts={}] raise_interrupt caller=read_tx_reg rx_stat={:02x} rx_cmd={:02x} tx_stat={:02x} tx_cmd={:02x}", st.ts, st.rx_stat, st.rx_cmd, st.tx_stat, st.tx_cmd);
                Self::raise_interrupt(&mut st, false, &self.irq);
                v
            }
            _ => 0,
        };
        dlog_dev!(LogModule::Seeq, "[ts={}] SEEQ R[{:x}] -> {:02x}", st.ts, addr, val);
        BusRead8::ok(val)
    }

    pub fn write(&self, addr: u32, val: u8) -> u32 {
        let mut st = lock_state!(self.state);
        dlog_dev!(LogModule::Seeq, "[ts={}] SEEQ W[{:x}] <- {:02x}", st.ts, addr, val);
        match addr {
            SEEQ_STATION_ADDR_0..=SEEQ_STATION_ADDR_5 => {
                // 80C03: bank select in tx_cmd bits 6:5 determines what regs 0-5 address.
                let idx = (addr - SEEQ_STATION_ADDR_0) as usize;
                match st.tx_cmd & bank::MASK {
                    bank::B0 => {
                        st.station_addr[idx] = val;
                        if idx == 5 {
                            dlog_dev!(LogModule::Seeq, "[ts={}] SEEQ station addr: {}", st.ts, mac_str(&st.station_addr));
                        }
                    }
                    bank::B1 => {
                        st.mcast_lsb[idx] = val;
                    }
                    bank::B2 => {
                        // bank 2: regs 0-1=mcast_msb, reg 2=pktgap, reg 3=ctl, regs 4-5=unused
                        match idx {
                            0 | 1 => st.mcast_msb[idx] = val,
                            2     => st.pktgap = val,
                            3     => st.ctl = val,
                            _     => {}
                        }
                    }
                    _ => {}
                }
            }
            SEEQ_RX_REG => {
                st.rx_cmd = val;
                dlog_dev!(LogModule::Seeq, "[ts={}] raise_interrupt caller=write_rx_reg rx_stat={:02x} rx_cmd={:02x} tx_stat={:02x} tx_cmd={:02x}", st.ts, st.rx_stat, st.rx_cmd, st.tx_stat, st.tx_cmd);
                Self::raise_interrupt(&mut st, false, &self.irq);
            }
            SEEQ_TX_REG => {
                st.tx_cmd = val;
                dlog_dev!(LogModule::Seeq, "[ts={}] raise_interrupt caller=write_tx_reg rx_stat={:02x} rx_cmd={:02x} tx_stat={:02x} tx_cmd={:02x}", st.ts, st.rx_stat, st.rx_cmd, st.tx_stat, st.tx_cmd);
                Self::raise_interrupt(&mut st, false, &self.irq);
            }
            _ => {}
        }
        BUS_OK
    }

    pub fn register_locks(self: &Arc<Self>) {
        use crate::locks::register_mutex_fn;
        register_mutex_fn("seeq::state", self, |s| s.state.is_locked());
        register_mutex_fn("seeq::net", self, |s| s.net.is_locked());
        register_mutex_fn("seeq::nat_ctl::snapshot", self, |s| s.net.try_lock().map_or(false, |n| n.nat.snapshot.is_locked()));
    }
}

// ── Device ────────────────────────────────────────────────────────────────────
impl Device for Seeq8003 {
    fn step(&self, _cycles: u64) {
        // DMA pumps run in the seeq-enet thread; nothing to do here.
    }

    fn start(&self) {
        if self.running.swap(true, Ordering::SeqCst) { return; }

        // The backend for this run; the previous one has ended first.
        let started = self.net.lock().session.start("seeq-net");
        let Some((Some(rings), reporter)) = started else {
            self.running.store(false, Ordering::SeqCst);
            return;
        };
        self.net.lock().reporter = reporter;
        let Rings { to_net: tx_prod, from_net: rx_cons, tx_wake: tx_wake_enet, rx_wake: rx_wake_enet } = rings;

        // ── seeq-enet thread: DMA pump loop ───────────────────────────────────
        // Polls TX DMA, pushes frames to NAT; receives frames from NAT, writes to RX DMA.
        // Waits on rx_wake (signalled by NAT when it enqueues an RX frame) with a 1ms
        // timeout so TX DMA is also polled periodically.
        //
        // Lock ordering — to avoid deadlock:
        //   CPU thread: rx_chan/tx_chan lock → SeeqState lock (CTRL register reads)
        //   Enet thread: DMA ops (chan lock, released per-op) → SeeqState lock (apply results)
        // The pumps run WITHOUT SeeqState lock; we take it once after to apply results atomically.
        let running_enet  = self.running.clone();
        let in_reset_enet = self.in_reset.clone();
        let tx_dma        = self.tx_dma.clone();
        let rx_dma        = self.rx_dma.clone();
        let state_enet    = self.state.clone();
        let irq      = self.irq.clone();
        let heartbeat_enet = self.heartbeat.clone();
        let rx_holding    = self.rx_holding.clone();
        let hold          = self.config.rx_hold;
        let hold_last_max = self.hold_last_max;
        let cpu_cycles    = self.cpu_cycles.clone();
        let parking       = self.parking.clone();
        let enet = thread::Builder::new().name("seeq-enet".into()).spawn(move || {
            let mut tx_prod = tx_prod;
            let mut rx_cons = rx_cons;
            // A frame's bytes read so far, its last descriptor not yet in sight (see `pump_tx`).
            let mut tx_partial: Vec<u8> = Vec::new();
            // The CPU's cycle count when the last frame ended, and whether the
            // last pass left a frame waiting for the gap (see `TX_GAP_CYCLES`).
            let mut tx_last_end: Option<u64> = None;
            let mut tx_gapped = false;
            let mut gap_poll = TX_GAP_POLL_MIN;
            // Whether the last pass moved a frame. While frames are moving we go
            // straight round again: a wake-up that arrived while we were busy is
            // lost (the condvar has no memory), so waiting here would pace a
            // burst at one frame per timeout.
            let mut busy = false;
            // How long an idle pass waits for a wake before polling TX DMA.
            // Backs off from 1ms to ENET_POLL_MAX while nothing moves so an
            // idle network costs ~20 wakeups/s instead of 1000. The real wake
            // paths — kick_tx from HPC3 when the CPU arms the TX channel, and
            // rx_wake from NAT when a frame arrives — never lose a notify
            // (Wake keeps it pending for the next wait), so the timeout is a
            // safety net for a re-armed descriptor chain that arrives while
            // the channel stays active. Any notify or activity drops it back
            // to 1ms, so bursts still drain at speed.
            const ENET_POLL_MAX: Duration = Duration::from_millis(50);
            let mut poll = Duration::from_millis(1);
            // When the frame now held on the last descriptor was first held.
            let mut held_last_since: Option<std::time::Instant> = None;
            while running_enet.load(Ordering::Relaxed) {
                let mut notified = false;
                // Wait for an RX frame from NAT (or a TX kick), or the poll
                // timeout to check TX DMA.
                if !busy {
                    notified = rx_wake_enet.wait(if tx_gapped { gap_poll } else { poll });
                }

                // Snapshot rx_cmd and station_addr for address filtering outside state lock.
                let (rx_cmd_snap, station_addr_snap) = {
                    let st = lock_state!(state_enet);
                    (st.rx_cmd, st.station_addr)
                };

                // Run DMA pumps WITHOUT holding SeeqState lock.
                // Each DMA call takes the channel lock internally and releases it.
                // This breaks the ABBA deadlock:
                //   Old: SeeqState → chan lock  (enet thread)
                //   Old: chan lock → SeeqState  (CPU thread reading CTRL)
                // A frame not yet started waits for the transmit gap. Only a
                // channel with work makes the wait short.
                let gap = tx_partial.is_empty() && Self::tx_gap_holds(&cpu_cycles, &parking, tx_last_end);
                let tx_result = match tx_dma {
                    Some(ref dma) if !gap =>
                        Self::pump_tx(dma, &mut tx_prod, &tx_wake_enet, &in_reset_enet, &mut tx_partial),
                    _ => TxPumpResult::Nothing,
                };
                if matches!(tx_result, TxPumpResult::Sent { .. }) {
                    tx_last_end = cpu_cycles.get().map(|c| c.get());
                }
                let was_gapped = tx_gapped;
                tx_gapped = gap && tx_dma.as_ref().is_some_and(|d| d.is_active());
                gap_poll = if !tx_gapped { TX_GAP_POLL_MIN }
                           else if was_gapped { (gap_poll * 2).min(TX_GAP_POLL_MAX) }
                           else { gap_poll };

                // Drain the RX ring: discard leading chatter (frames the guest's
                // address_filter rejects) cheaply so a busy LAN can't pin the ring
                // full and starve the guest's own frames, then handle at most one
                // for-guest frame this iteration (one delivery per interrupt).
                // Bounded by RX_DRAIN_CAP so TX and interrupt servicing still run.
                let mut filtered = 0;
                let rx_result = if let Some(ref dma) = rx_dma {
                    let mut r = RxPumpResult::Nothing;
                    for _ in 0..RX_DRAIN_CAP {
                        let hold_last = held_last_since.map_or(true, |t| t.elapsed() < hold_last_max);
                        match Self::pump_rx(dma, &mut rx_cons, rx_cmd_snap, station_addr_snap, &in_reset_enet, hold, hold_last) {
                            RxPumpResult::Filtered => { filtered += 1; continue }   // chatter discarded; keep draining
                            other => { r = other; break; }        // Delivered / Lost / Held / Nothing
                        }
                    }
                    r
                } else { RxPumpResult::Nothing };

                // The overflow stops the channel, which takes the channel lock:
                // do it before SeeqState is taken (see the lock order above).
                if matches!(rx_result, RxPumpResult::Overflowed) {
                    if let Some(ref dma) = rx_dma { dma.overflow(); }
                }

                // Now take SeeqState lock once to apply all results atomically.
                let mut st = lock_state!(state_enet);
                let mut dma_irq = false;
                st.rx_filtered += filtered;
                if rx_cmd_snap & rx_cmd::MATCH_MASK == rx_cmd::MATCH_DISABLE {
                    st.rx_disabled += filtered;
                }

                let tx_activity = !matches!(tx_result, TxPumpResult::Nothing);
                let tx_moved = matches!(tx_result, TxPumpResult::Sent { .. });
                match tx_result {
                    TxPumpResult::Sent { dma_irq: irq } => {
                        dlog_dev!(LogModule::Seeq, "[ts={}] SEEQ TX complete dma_irq={}", st.ts, irq);
                        st.tx_stat = tx_stat::SUCCESS;
                        dma_irq |= irq;
                    }
                    TxPumpResult::Nothing => {}
                }

                let held = matches!(rx_result, RxPumpResult::Held);
                if !held {
                    if let Some(t) = held_last_since.take() {
                        st.rx_hold_timeouts += (t.elapsed() >= hold_last_max) as u64;
                    }
                }
                if held && !rx_holding.swap(true, Ordering::Relaxed) {
                    st.rx_holds += 1;
                } else if !held {
                    rx_holding.store(false, Ordering::Relaxed);
                }
                let rx_activity = !matches!(rx_result, RxPumpResult::Nothing | RxPumpResult::Held);
                let rx_moved = matches!(rx_result, RxPumpResult::Delivered { .. } | RxPumpResult::Truncated { .. } | RxPumpResult::Lost);
                match rx_result {
                    RxPumpResult::Delivered { dma_irq: irq, frame_len } => {
                        dlog_dev!(LogModule::Seeq, "[ts={}] SEEQ RX delivered {} bytes dma_irq={}", st.ts, frame_len, irq);
                        st.rx_delivered += 1;
                        st.rx_stat = rx_stat::GOOD | rx_stat::END;
                        dma_irq |= irq;
                    }
                    RxPumpResult::Truncated { dma_irq: irq } => {
                        dlog_dev!(LogModule::Seeq, "[ts={}] SEEQ RX frame cut short by the receive buffer", st.ts);
                        st.rx_truncated += 1;
                        dma_irq |= irq;
                    }
                    RxPumpResult::Overflowed => {
                        dlog_dev!(LogModule::Seeq, "[ts={}] SEEQ RX FIFO overflow: the channel stopped mid-frame", st.ts);
                        Self::load_rx_overflow(&mut st);
                    }
                    RxPumpResult::Held => {
                        held_last_since.get_or_insert_with(std::time::Instant::now);
                    }
                    RxPumpResult::Lost => {
                        st.rx_lost += 1;
                    }
                    // Filtered never reaches here (the drain loop consumes it), but
                    // keep the match exhaustive over RxPumpResult.
                    RxPumpResult::Nothing | RxPumpResult::Filtered => { st.rx_nothing += 1; }
                }

                // Only call raise_interrupt if something actually happened this iteration.
                // Calling it unconditionally on every idle loop spin is wasteful and can
                // re-raise a stale interrupt that the driver already cleared via CLRINT.
                // Signal heartbeat activity bits for the display thread.
                if tx_activity { heartbeat_enet.fetch_or(crate::status::hb::ENET_TX, Ordering::Relaxed); }
                if rx_activity { heartbeat_enet.fetch_or(crate::status::hb::ENET_RX, Ordering::Relaxed); }

                let did_something = tx_activity || rx_activity || dma_irq;
                busy = tx_moved || rx_moved;
                // Idle-poll backoff (see the wait above): reset while the
                // guest or the network is active, grow while idle.
                // While holding, poll at the floor: the guest makes room by
                // writing descriptors in memory, which wakes nobody.
                if notified || did_something || held {
                    poll = Duration::from_millis(1);
                } else if poll < ENET_POLL_MAX {
                    poll = (poll * 2).min(ENET_POLL_MAX);
                }
                if did_something {
                    dlog_dev!(LogModule::Seeq, "[ts={}] raise_interrupt caller=enet_thread dma_irq={} rx_stat={:02x} rx_cmd={:02x} tx_stat={:02x} tx_cmd={:02x}", st.ts, dma_irq, st.rx_stat, st.rx_cmd, st.tx_stat, st.tx_cmd);
                    Self::raise_interrupt(&mut st, dma_irq, &irq);
                }
            }
        }).expect("seeq-enet spawn");
        *self.enet.lock() = Some(enet);
    }

    fn stop(&self) {
        self.running.store(false, Ordering::SeqCst);
        self.net.lock().session.stop();
        // The enet thread can sleep for 50 ms before it looks at `running`. A
        // `start` in that time would set the flag again and leave two threads
        // sharing the channels. No lock is held: the thread needs them to finish.
        self.kick_enet();
        let enet = self.enet.lock().take();
        if let Some(t) = enet { let _ = t.join(); }
    }

    fn is_running(&self) -> bool { self.running.load(Ordering::Relaxed) }

    fn register_commands(&self) -> Vec<(String, String)> {
        vec![
            ("seeq".into(), "seeq status".into()),
            ("net".into(),  "net status [tcp|udp|icmp|all] | net interfaces".into()),
        ]
    }

    fn execute_command(&self, cmd: &str, args: &[&str], mut w: Box<dyn Write + Send>) -> Result<(), String> {
        match cmd {
            "seeq" => {
                match args.first().copied() {
                    Some("status") | None => {
                        let st = lock_state!(self.state);
                        writeln!(w, "Station MAC : {}", mac_str(&st.station_addr)).ok();
                        writeln!(w, "Gateway MAC : {}", mac_str(&self.config.gateway_mac)).ok();
                        writeln!(w, "Gateway IP  : {}", self.config.gateway_ip).ok();
                        writeln!(w, "Client IP   : {}", self.config.client_ip).ok();
                        writeln!(w, "Netmask     : {}", self.config.netmask).ok();
                        writeln!(w, "intpend={} rx_delivered={} rx_lost={} rx_truncated={} rx_nothing={}",
                                 st.intpend, st.rx_delivered, st.rx_lost, st.rx_truncated, st.rx_nothing).ok();
                        writeln!(w, "rx_filtered={} (receiver off: {}) rx_overflows={}", st.rx_filtered, st.rx_disabled, st.rx_overflows).ok();
                        writeln!(w, "rx_hold={} rx_holds={} rx_hold_timeouts={}", self.config.rx_hold, st.rx_holds, st.rx_hold_timeouts).ok();
                        writeln!(w, "rx_cmd={:#04x} rx_stat={:#04x} tx_cmd={:#04x} tx_stat={:#04x}",
                                 st.rx_cmd, st.rx_stat, st.tx_cmd, st.tx_stat).ok();
                        writeln!(w, "threads: {}", if self.is_running() { "running" } else { "stopped" }).ok();
                    }
                    _ => return Err("usage: seeq status".into()),
                }
            }
            "net" => {
                match args.first().copied() {
                    Some("status") | None => {
                        // net status [tcp|udp|icmp|all]
                        // A backend with a report of its own shows it in place of the NAT tables.
                        let reporter = self.net.lock().reporter.clone();
                        if let Some(reporter) = reporter {
                            reporter.report(&mut *w).ok();
                            return Ok(());
                        }
                        let proto = args.get(1).copied().unwrap_or("all");
                        let ctl = self.nat_control();
                        let snap = ctl.snapshot.lock();
                        let show_tcp  = matches!(proto, "tcp"  | "all");
                        let show_udp  = matches!(proto, "udp"  | "all");
                        let show_icmp = matches!(proto, "icmp" | "all");

                        if show_tcp {
                            writeln!(w, "TCP NAT ({} entries):", snap.tcp.len()).ok();
                            if snap.tcp.is_empty() {
                                writeln!(w, "  (none)").ok();
                            }
                            for e in &snap.tcp {
                                let in_flight = e.server_seq.wrapping_sub(e.server_seq_acked);
                                writeln!(w, "  client:{} → {}:{} age={}s{}",
                                         e.client_port, e.remote_ip, e.remote_port, e.age_secs,
                                         if e.fin_wait { " [fin_wait]" } else { "" }).ok();
                                writeln!(w, "    srv_seq={:#010x} srv_acked={:#010x} in_flight={} cli_win={} cli_seq={:#010x} rtx={}/{}B",
                                         e.server_seq, e.server_seq_acked, in_flight, e.client_win, e.client_seq,
                                         e.rtx_count, e.rtx_bytes).ok();
                            }
                        }
                        if show_udp {
                            writeln!(w, "UDP NAT ({} entries):", snap.udp.len()).ok();
                            if snap.udp.is_empty() {
                                writeln!(w, "  (none)").ok();
                            }
                            for e in &snap.udp {
                                writeln!(w, "  client:{} → {}:{} age={}s",
                                         e.client_port, e.remote_ip, e.remote_port, e.age_secs).ok();
                            }
                        }
                        if show_icmp {
                            writeln!(w, "ICMP NAT ({} entries):", snap.icmp.len()).ok();
                            if snap.icmp.is_empty() {
                                writeln!(w, "  (none)").ok();
                            }
                            for e in &snap.icmp {
                                writeln!(w, "  ident={} → {} age={}s",
                                         e.ident, e.remote_ip, e.age_secs).ok();
                            }
                        }
                    }
                    Some("interfaces") | Some("ifaces") => {
                        // List host interfaces available for PCAP bridging.
                        #[cfg(feature = "pcap")]
                        {
                            write!(w, "{}", crate::net::net_pcap::format_interfaces()).ok();
                        }
                        #[cfg(not(feature = "pcap"))]
                        {
                            writeln!(w, "PCAP support not built in (rebuild with --features pcap).").ok();
                        }
                    }
                    _ => return Err("usage: net status [tcp|udp|icmp|all] | net interfaces".into()),
                }
            }
            _ => return Err("not found".into()),
        }
        Ok(())
    }
}

// ============================================================================
// Resettable + Saveable for Seeq8003
// ============================================================================

impl Resettable for Seeq8003 {
    /// Reset SEEQ registers and request NAT flush.
    /// Must be called with threads stopped.
    fn power_on(&self) {
        // Clear/reset the hardware registers via the existing reset() method.
        self.reset();
        {
            let mut st = lock_state!(self.state);
            st.intpend = false;
            if let Some(ref irq) = self.irq { irq.set(false); }
        }
        // Signal the NAT thread to flush all TCP/UDP/ICMP tables on its next loop.
        self.nat_control().reset_nat.store(true, Ordering::Release);
    }
}

impl Saveable for Seeq8003 {
    fn save_state(&self) -> toml::Value {
        let st = self.state.lock();
        let mut tbl = toml::map::Map::new();
        tbl.insert("station_addr".into(), u8_slice_to_toml(&st.station_addr));
        tbl.insert("rx_cmd".into(),  hex_u8(st.rx_cmd));
        tbl.insert("rx_stat".into(), hex_u8(st.rx_stat));
        tbl.insert("tx_cmd".into(),  hex_u8(st.tx_cmd));
        tbl.insert("tx_stat".into(), hex_u8(st.tx_stat));
        toml::Value::Table(tbl)
    }

    fn load_state(&self, v: &toml::Value) -> Result<(), String> {
        let mut st = self.state.lock();
        if let Some(r) = get_field(v, "station_addr") { load_u8_slice(r, &mut st.station_addr); }
        if let Some(x) = get_field(v, "rx_cmd")  { if let Some(n) = toml_u8(x) { st.rx_cmd  = n; } }
        if let Some(x) = get_field(v, "rx_stat") { if let Some(n) = toml_u8(x) { st.rx_stat = n; } }
        if let Some(x) = get_field(v, "tx_cmd")  { if let Some(n) = toml_u8(x) { st.tx_cmd  = n; } }
        if let Some(x) = get_field(v, "tx_stat") { if let Some(n) = toml_u8(x) { st.tx_stat = n; } }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A frame waits until the CPU has run `TX_GAP_CYCLES` since the last
    /// one ended, so IRIX 5.3 reads ACTIVE before a packet it just queued can
    /// go out. With no counter wired, or no frame sent yet, nothing waits;
    /// nor while the machine's CPU is parked (`idle-pause`), whose count
    /// stands still.
    #[test]
    fn a_frame_waits_for_the_cpu_to_run_the_transmit_gap() {
        let parking = OnceLock::new();
        let _ = parking.set(Arc::new(crate::cpu::smp::Parking::new()));
        let unwired = OnceLock::new();
        assert!(!Seeq8003::tx_gap_holds(&unwired, &parking, Some(0)), "no counter: no gap");

        let word = Box::into_raw(Box::new(1_000u64));
        let cycles = OnceLock::new();
        let _ = cycles.set(CyclesPtr::new(word));
        assert!(!Seeq8003::tx_gap_holds(&cycles, &parking, None), "no frame sent yet: no gap");
        assert!(Seeq8003::tx_gap_holds(&cycles, &parking, Some(1_000)), "the CPU has not moved");
        #[cfg(feature = "idle-pause")]
        {
            let p = parking.get().unwrap();
            p.parked.store(1, std::sync::atomic::Ordering::SeqCst);
            assert!(!Seeq8003::tx_gap_holds(&cycles, &parking, Some(1_000)), "a parked CPU opens the gap");
            p.parked.store(0, std::sync::atomic::Ordering::SeqCst);
        }
        unsafe { std::ptr::write_volatile(word, 1_000 + TX_GAP_CYCLES - 1) };
        assert!(Seeq8003::tx_gap_holds(&cycles, &parking, Some(1_000)), "one cycle short");
        unsafe { std::ptr::write_volatile(word, 1_000 + TX_GAP_CYCLES) };
        assert!(!Seeq8003::tx_gap_holds(&cycles, &parking, Some(1_000)), "the gap has passed");
        drop(unsafe { Box::from_raw(word) });
    }

    /// Phase 1.7 round-trip: a fresh Seeq loaded from a captured save_state
    /// must re-serialize byte-identically. Mutates station_addr and the four
    /// rx/tx command/status registers.
    #[test]
    fn save_load_round_trip() {
        let src = Seeq8003::new(None, None, None, Arc::new(AtomicU64::new(0)));
        {
            let mut st = src.state.lock();
            st.station_addr = [0x08, 0x00, 0x69, 0x12, 0x34, 0x56];
            st.rx_cmd  = 0x18;
            st.rx_stat = 0xa1;
            st.tx_cmd  = 0x40;
            st.tx_stat = 0x82;
        }
        let v1 = src.save_state();

        let dst = Seeq8003::new(None, None, None, Arc::new(AtomicU64::new(0)));
        dst.load_state(&v1).expect("load_state");
        let v2 = dst.save_state();

        assert_eq!(v1, v2, "Seeq8003 save_state mismatch after load_state round-trip");
    }

    /// HPC3's Ethernet interrupt stays up until CLRINT: reading a SEEQ status
    /// register or writing a command does not drop it.
    #[test]
    fn only_clrint_lowers_the_interrupt() {
        use crate::irq::LevelProbe;
        let (probe, line) = LevelProbe::line();
        let seeq = Seeq8003::new(Some(line), None, None, Arc::new(AtomicU64::new(0)));
        seeq.write(SEEQ_RX_REG, 0xbf);
        seeq.raise_dma_interrupt();
        seeq.read(SEEQ_RX_REG);
        seeq.read(SEEQ_TX_REG);
        seeq.write(SEEQ_RX_REG, 0xbf);
        assert!(probe.level() && seeq.is_interrupt_pending(), "the interrupt dropped without CLRINT");
        seeq.reset_interrupt();
        assert!(!probe.level() && !seeq.is_interrupt_pending());
    }

    /// A receive channel that takes every frame and counts them, unless
    /// stopped. It can also be told to fail part way through a frame, and
    /// `chan` stands in for the real channel's lock.
    struct Ring {
        filled: Mutex<usize>,
        stopped: Mutex<bool>,
        /// What `rx_room` says while not stopped.
        room: Mutex<RxRoom>,
        /// After this many writes, the first write returns `.1` and every
        /// later one `.2`.
        fault: Mutex<Option<(usize, u32, u32)>>,
        writes: Mutex<usize>,
        overflows: Mutex<usize>,
        chan: Mutex<()>,
    }

    impl Default for Ring {
        fn default() -> Self {
            Self {
                filled: Mutex::new(0), stopped: Mutex::new(false), room: Mutex::new(RxRoom::Room),
                fault: Mutex::new(None), writes: Mutex::new(0), overflows: Mutex::new(0), chan: Mutex::new(()),
            }
        }
    }

    impl DmaClient for Ring {
        fn read(&self) -> Option<(u32, DmaStatus)> { None }
        fn write(&self, _val: u32, eop: bool) -> DmaStatus {
            if *self.stopped.lock() { return DmaStatus(DmaStatus::NOT_ACTIVE); }
            let n = { let mut w = self.writes.lock(); *w += 1; *w };
            if let Some((after, first, rest)) = *self.fault.lock() {
                if n == after + 1 { return DmaStatus(first); }
                if n > after + 1 { return DmaStatus(rest); }
            }
            if eop { *self.filled.lock() += 1; }
            DmaStatus::ok()
        }
        fn rx_room(&self) -> RxRoom {
            if *self.stopped.lock() { RxRoom::Stopped } else { *self.room.lock() }
        }
        fn overflow(&self) {
            let _chan = self.chan.lock();
            *self.overflows.lock() += 1;
            *self.stopped.lock() = true;
        }
    }

    #[test]
    fn a_restart_keeps_the_port_forwards() {
        let (_hold, port, config) = Link::forward_on_a_held_port();
        let seeq = Seeq8003::with_config(None, None, None, config.clone(), Arc::new(AtomicU64::new(0)));
        seeq.attach(Link::with_gateway(config).unwrap().unwrap());
        Link::assert_restart_keeps_the_forward(port, &|| seeq.start(), &|| seeq.stop());
    }

    /// A transmit channel that hands out scripted reads: `Some(eop)` is a byte
    /// (the frame's last when `eop`), `None` is the channel running dry.
    struct Script(Mutex<std::collections::VecDeque<Option<bool>>>, Mutex<u8>);

    impl DmaClient for Script {
        fn read(&self) -> Option<(u32, DmaStatus)> {
            let step = self.0.lock().pop_front()??;
            let mut n = self.1.lock();
            *n += 1;
            Some((*n as u32, if step { DmaStatus(DmaStatus::EOP) } else { DmaStatus::ok() }))
        }
        fn write(&self, _val: u32, _eop: bool) -> DmaStatus { DmaStatus::ok() }
    }

    /// A poll that catches a chain the driver is still extending reads part of
    /// a frame and finds the channel dry. Those bytes belong to the frame that
    /// the next poll completes; dropped, the rest would go out as a frame of
    /// its own, starting in the middle of a packet.
    #[test]
    fn a_frame_the_channel_runs_dry_in_is_kept_for_the_next_poll() {
        let script = Arc::new(Script(
            Mutex::new([Some(false), Some(false), Some(false), None, Some(false), Some(true)].into_iter().collect()),
            Mutex::new(0),
        ));
        let dma: Arc<dyn DmaClient> = script;
        let (mut prod, mut cons) = rtrb::RingBuffer::<Vec<u8>>::new(4);
        let wake = crate::net::Wake::new();
        let in_reset = Arc::new(AtomicBool::new(false));
        let mut partial = Vec::new();

        let r = Seeq8003::pump_tx(&dma, &mut prod, &wake, &in_reset, &mut partial);
        assert!(matches!(r, TxPumpResult::Nothing));
        assert!(cons.pop().is_err(), "a cut-off frame was sent");
        assert_eq!(partial, [1, 2, 3]);

        let r = Seeq8003::pump_tx(&dma, &mut prod, &wake, &in_reset, &mut partial);
        assert!(matches!(r, TxPumpResult::Sent { .. }));
        assert_eq!(cons.pop().unwrap(), [1, 2, 3, 4, 5], "the frame is its bytes from both polls");
        assert!(partial.is_empty());
    }

    /// Wait for a condition another thread brings about. Fails the test
    /// rather than hanging if it never does.
    fn wait_for<F: Fn() -> bool>(what: &str, done: F) {
        assert!(crate::test_board::until(done), "timed out waiting for {what}");
    }

    /// A SEEQ on a loopback link with `ring` as its receive channel, running,
    /// and the end that injects frames.
    fn running(ring: &Arc<Ring>, rx_cmd: u8) -> (Arc<Seeq8003>, rtrb::Producer<Vec<u8>>, Arc<crate::net::Wake>) {
        let seeq = Arc::new(Seeq8003::new(None, Some(ring.clone()), None, Arc::new(AtomicU64::new(0))));
        seeq.write(SEEQ_RX_REG, rx_cmd);
        let (link, _sent, inject) = Link::loopback();
        let wake = link.rx_wake();
        seeq.attach(link);
        seeq.start();
        (seeq, inject, wake)
    }

    /// A restart straight after a stop leaves no thread of the old run: it
    /// would share the channels with the new one and lose half the frames.
    #[test]
    fn stop_ends_the_enet_thread_before_a_restart() {
        let ring = Arc::new(Ring::default());
        let (seeq, _inject, _wake) = running(&ring, 0);
        // Long enough for the thread's idle wait to have grown to its longest.
        std::thread::sleep(Duration::from_millis(200));
        // The test's own, the SEEQ's and, while it runs, the enet thread's.
        assert_eq!(Arc::strong_count(&ring), 3);
        seeq.stop();
        assert_eq!(Arc::strong_count(&ring), 2, "the enet thread outlived stop");
    }

    /// Frames the address filter drops while the receiver is off are
    /// counted, since nothing else reports them.
    #[test]
    fn frames_dropped_with_the_receiver_off_are_counted() {
        let ring = Arc::new(Ring::default());
        let (seeq, mut inject, wake) = running(&ring, 0);
        for _ in 0..3 {
            inject.push(vec![0xff; 60]).unwrap();
        }
        wake.notify();
        wait_for("the frames to be filtered", || seeq.state.lock().rx_filtered == 3);
        seeq.stop();
        let st = seeq.state.lock();
        assert_eq!((st.rx_filtered, st.rx_disabled, *ring.filled.lock()), (3, 3, 0));
    }

    /// Frames wait off the wire while the next one would end the ring, and
    /// all arrive once it has room. The enet thread is woken by a control
    /// register read (`kick_if_holding`), not by a poll.
    #[test]
    fn frames_wait_off_the_wire_while_the_ring_is_about_to_end() {
        let ring = Arc::new(Ring::default());
        *ring.room.lock() = RxRoom::Last;
        let (seeq, mut inject, wake) = running(&ring, rx_cmd::MATCH_STA_BCAST);
        for _ in 0..3 {
            inject.push(vec![0xff; 60]).unwrap();
        }
        wake.notify();
        wait_for("the hold", || seeq.state.lock().rx_holds > 0);
        assert_eq!((inject.slots(), *ring.filled.lock()), (CHAN_CAPACITY - 3, 0), "frames left the ring while held");
        *ring.room.lock() = RxRoom::Room;
        seeq.kick_if_holding();
        wait_for("the frames", || *ring.filled.lock() == 3);
        seeq.stop();
        assert_eq!(seeq.state.lock().rx_hold_timeouts, 0);
    }

    /// A frame that reaches a stopped channel is lost, not held across a
    /// restart, whether or not the hold is on.
    #[test]
    fn a_stopped_channel_is_not_waited_for() {
        let ring = Arc::new(Ring::default());
        *ring.stopped.lock() = true;
        let (seeq, mut inject, wake) = running(&ring, rx_cmd::MATCH_STA_BCAST);
        inject.push(vec![0xff; 60]).unwrap();
        wake.notify();
        wait_for("the frame to be lost", || seeq.state.lock().rx_lost == 1);
        seeq.stop();
        assert_eq!(seeq.state.lock().rx_holds, 0);
    }

    /// Frames that reach a stopped receive channel are lost, not queued: three
    /// frames sent while it is stopped never arrive, and
    /// the next one after it restarts does.
    #[test]
    fn frames_reaching_a_stopped_channel_are_lost() {
        let ring = Arc::new(Ring::default());
        *ring.stopped.lock() = true;
        let (seeq, mut inject, wake) = running(&ring, rx_cmd::MATCH_STA_BCAST);
        for _ in 0..3 {
            inject.push(vec![0xff; 60]).unwrap();
        }
        wake.notify();
        wait_for("the frames to be lost", || seeq.state.lock().rx_lost == 3);
        *ring.stopped.lock() = false;
        inject.push(vec![0xff; 60]).unwrap();
        wake.notify();
        wait_for("the next frame", || *ring.filled.lock() == 1);
        seeq.stop();
        assert_eq!((seeq.state.lock().rx_lost, *ring.filled.lock()), (3, 1));
    }

    /// An overflow found by the enet thread stops the channel and loads
    /// overflow status, while another thread does what a control register
    /// read does: take the channel's lock, then the SEEQ's state. The enet
    /// thread must not hold the state when it takes the channel's lock.
    #[test]
    fn an_overflow_found_by_the_enet_thread_does_not_deadlock() {
        let ring = Arc::new(Ring::default());
        *ring.fault.lock() = Some((3, DmaStatus::NOT_ACTIVE, DmaStatus::NOT_ACTIVE));
        let (seeq, mut inject, wake) = running(&ring, rx_cmd::MATCH_STA_BCAST | rx_cmd::INTOVERFLOW);
        let done = Arc::new(AtomicBool::new(false));
        let reader = {
            let (seeq, ring, done) = (seeq.clone(), ring.clone(), done.clone());
            thread::spawn(move || {
                while !done.load(Ordering::Relaxed) {
                    let _chan = ring.chan.lock();
                    seeq.get_rx_status();
                }
            })
        };
        inject.push(vec![0xff; 60]).unwrap();
        wake.notify();
        wait_for("the overflow", || seeq.state.lock().rx_overflows == 1);
        done.store(true, Ordering::Relaxed);
        reader.join().unwrap();
        seeq.stop();
        let st = seeq.state.lock();
        assert_eq!((*ring.overflows.lock(), st.rx_delivered, st.rx_stat), (1, 0, rx_stat::OVERFLOW));
    }

    /// A frame the receive buffer cut short (HPC3 stopped the channel with
    /// its own overflow) is not a good frame: no good status, counted apart.
    #[test]
    fn a_frame_cut_short_by_the_buffer_is_not_delivered() {
        let ring = Arc::new(Ring::default());
        *ring.fault.lock() = Some((10, DmaStatus::OVERFLOW | DmaStatus::IRQ, DmaStatus::NOT_ACTIVE));
        let (seeq, mut inject, wake) = running(&ring, rx_cmd::MATCH_STA_BCAST);
        inject.push(vec![0xff; 60]).unwrap();
        wake.notify();
        wait_for("the frame", || seeq.state.lock().rx_truncated == 1);
        seeq.stop();
        let st = seeq.state.lock();
        assert_eq!((st.rx_delivered, st.rx_overflows, st.rx_stat), (0, 0, rx_stat::OLD));
    }

    /// Overflow status is loaded only when the driver set receive command
    /// bit 0; without it the chip discards the frame and leaves no status.
    #[test]
    fn overflow_status_needs_the_overflow_enable() {
        let seeq = Seeq8003::new(None, None, None, Arc::new(AtomicU64::new(0)));
        seeq.write(SEEQ_RX_REG, rx_cmd::MATCH_STA_BCAST);
        seeq.rx_overflow();
        assert_eq!(seeq.get_rx_status(), rx_stat::OLD);
        seeq.write(SEEQ_RX_REG, rx_cmd::MATCH_STA_BCAST | rx_cmd::INTOVERFLOW);
        seeq.rx_overflow();
        assert_eq!(seeq.get_rx_status(), rx_stat::OVERFLOW);
    }

    /// A hold gives up after `hold_last_max`, so a driver that leaves the
    /// end of its ring in place still gets the frame.
    #[test]
    fn a_hold_on_the_last_descriptor_gives_up() {
        let ring = Arc::new(Ring::default());
        *ring.room.lock() = RxRoom::Last;
        let mut seeq = Seeq8003::new(None, Some(ring.clone()), None, Arc::new(AtomicU64::new(0)));
        seeq.hold_last_max = Duration::ZERO;
        let seeq = Arc::new(seeq);
        seeq.write(SEEQ_RX_REG, rx_cmd::MATCH_STA_BCAST);
        let (link, _sent, mut inject) = Link::loopback();
        let wake = link.rx_wake();
        seeq.attach(link);
        inject.push(vec![0xff; 60]).unwrap();
        seeq.start();
        wake.notify();
        wait_for("the held frame to go", || *ring.filled.lock() == 1);
        wait_for("the timeout to be counted", || seeq.state.lock().rx_hold_timeouts == 1);
        seeq.stop();
        assert_eq!(seeq.state.lock().rx_holds, 1);
    }
}
