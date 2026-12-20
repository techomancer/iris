# SN machine snapshots: what is saved, what is refused, and the next stages

Status: stages 1 to 3 built 2026-12-20: every SN machine with one or two nodes saves, except the Onyx2 and Onyx 3000 with an InfiniteReality pipe (open).

## Layout

`sn::Machine<C, F>` implements the six `Workstation` hooks once for every SN
product. The chip `C` and node flash `F` implement `sn::NodeSnapshot`; the board
I/O hands over an `sn::IoSnapshot` in `BoardIo::snapshot` (`None` = refused).

- States: `cpu`, `cpu1`, ... (as the Octane), and `board`: `clock_ns`,
  `nodes[]` (`chip`, `flash`, and `l1` on IP35), `io` (one table per named
  part, `Cow<'static, str>` names) and `cards` (only when PCI cards are
  attached). VPro boards go in `Image.boards` (`IoSnapshot::vpro`).
- Memory lists are joined across nodes: each list holds node 0's words, then
  node 1's (`Machine::memory_lens` sums the nodes'; `apply_image` splits by each
  chip's `memory_lens`). Lists: 0 = node memory (`Physical::bank_words`), 1 = MD ECC back
  door, 2 = MD directory back door. Bedrock has list 0 only: its MD back doors
  are sparse and saved in its state. `ChunksManifest.bank_chunks` has four lists,
  so a multi-node machine must concatenate per node, not add lists.
- Files: `flash.bin` (node 0's 1 MiB NodeFlash, 16 MiB IP35 flash),
  `flashN.bin` for node N. An IP35 flash erase in flight is saved as its deadline.
- Disks: `IoSnapshot::disk_slots` pairs each bus with a `DiskPlacement`
  (`Targets` for SCSI, `LoopIds` for the Origin 3200's QL2200); attached cards
  add their own buses and manifest slots.
- Load order: power on everything, CPUs, memory, flash contents, then
  `load_board`: clock first, cards, I/O parts in list order (Bridge last; the
  Tezro's PICs last), then per node L1, flash state and the chip (Hub: NI, IO, MD, then PI, then a decode remap
  to the loaded node number and CALIAS).

## Refusals

- `BoardIo::snapshot` is `None` or carries a refusal (Onyx 3000 with an IR3
  G-brick)
  (IP27 `pci_devices` refuses when `ModuleController::saveable` is `None`;
  both controllers save now). Onyx2 with a Kona pipe: refused in `onyx2()`.
- The deskside parts are added in `ip27_machine::add_snapshot_parts`: BaseIO
  flash (AmdCore save/load) and MediaIO IOC3/RAD1 before the Bridge, Crossbows
  after it. No `sync_links` as on the Octane: the Bridge asks the Xbow live.
- Two nodes need nothing beyond each chip's state: vector requests run inside
  the launching store, the decode is rebuilt by each chip's load (the last
  load's remap maps both ends), Hub NI link status is saved per node, and a
  Bedrock PI's RT clock state (held/origin) is saved, so `set_rt_clocks` need
  not run again after the load.
- `IoSnapshot::blockers`, asked at save: the IP35 presence join holding a CPU
  for its partner (`presence.snapshot_blocker`), an OHCI frame in progress or a
  USB function without saved state (`Ohci::snapshot_blocker`), and attached
  cards without state.
- Hub PI: the PROM's liveness poll holding a slice (`Pi::snapshot_blocker`).
- Any machine: `snapshot::write` refuses a CPU state whose `cache.held_lines`
  is set (PROM cache-as-RAM). Before 2026-12-20 that saved and failed at load.

## Device notes (IP35)

- OHCI keeps its frame phase across stop/start now (`phase`), so a save does
  not shift the frame clock.
- BCM5701 doorbell marks are raw CPU cycle counts and the CPU state carries no
  cycle counter; `senders_ran_past` treats `now < mark` as a reset, so after a
  load a held reply can only be released early, never stall.
- After any save or load the NAT gateway is rebuilt and forgets the guest's
  MAC: a port forward (telnet) accepted before the guest sends a frame is
  dropped (`net/fwd.rs`, "guest MAC not yet known"). Not IP35-specific; seen
  on a live Tezro 2026-12-20. Open.

## Test gotchas

- The real IP27 PROM stays in its cache phase for far more than a debug test
  can step (200M instructions were not enough). The machine test uses a
  counting stand-in PROM (`sn::tests::a_restored_machine_continues`, shared
  by IP27 and IP35; the IP35 tests turn MD memory on first, as the PROM would); a live release boot reaches
  the menu in under a minute and save/load there worked (hinv and SCSI after).
- `save_in` stops the machine and restarts it only if the lifecycle is not
  Idle. A test machine is Idle, so after a refused save its clock stays stopped
  and the PROM's Hub RT delay loops never end.
- `apply_image` expects a stopped machine (`snapshot::restore` stops first);
  a test calling it directly must `stop()` or the restored clock keeps running.

## Next

- InfiniteReality pipes: Onyx2 graphics (Kona) has `save_chunks` but nothing
  wires it in; the Onyx 3000's IR3 G-brick the same.
- `Origin2000Module::power_on` does not reset the UST control byte to 0xff,
  though its doc says the port reads all ones from power-on (found 2026-12-20).
- The NAT forgetting the guest MAC after a save or load (see Device notes).

## Checks

- The shared test renumbers node 1 before running; a load that leaves node 1
  at number 0 is caught by the run-on memory comparison (checked by breaking
  it on purpose).
- Live checks 2026-12-20, two nodes: Origin 2000 2x2 CPUs, Origin 3200 two
  C-bricks, Onyx 3000 with V12 (needs two C-bricks) at the PROM menu.
- Live check 2026-12-20, IRIX 6.5 on the Onyx 3000 (two C-bricks, 4 CPUs
  each, 2 GB, V12; disk on an overlay): saved with all 8 CPUs at 99% user and
  a counter loop running (3 s, 66 MB), loaded twice. Each load resumed the
  counter and clock at the saved point with all spinners alive, a file written
  after the save was gone, the NIC pinged. Telnet came back only after the
  guest sent a frame (the NAT MAC issue under Next).
- Live checks 2026-12-20: Fuel, two-CPU Tezro and Origin 3200 at the PROM
  menu (save, Command Monitor, load, hinv); Tezro with IRIX up (save, write a
  file, load: the file is gone, the NIC and disk work).
