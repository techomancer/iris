# SN machine snapshots: what is saved, what is refused, and the next stages

Status: stage 1 built 2026-12-20: Origin 200, and one-node Origin 2000 and Onyx2 without a pipe. Stages 2 and 3 open.

## Layout

`sn::Machine<C, F>` implements the six `Workstation` hooks once for every SN
product. The chip `C` and node flash `F` implement `sn::NodeSnapshot`; the board
I/O hands over an `sn::IoSnapshot` in `BoardIo::snapshot` (`None` = refused).

- States: `cpu`, `cpu1`, ... (as the Octane), and `board`: `clock_ns`,
  `nodes[]` (`chip`, `flash`) and `io` (one table per named part).
- Memory lists: 0 = node memory (`Physical::bank_words`), 1 = MD ECC back
  door, 2 = MD directory back door. `ChunksManifest.bank_chunks` has four lists,
  so a multi-node machine must concatenate per node, not add lists.
- Files: `flash.bin` (node 0's 1 MiB NodeFlash), `flashN.bin` for node N.
- Load order: power on everything, CPUs, memory, flash contents, then
  `load_board`: clock first, I/O parts in list order (Bridge last), then per
  node flash state and the chip (Hub: NI, IO, MD, then PI, then a decode remap
  to the loaded node number and CALIAS).

## Refusals

- More than one node (stage 3).
- `BoardIo::snapshot` is `None` (every IP35 builder) or carries a refusal
  (IP27 `pci_devices` refuses when `ModuleController::saveable` is `None`;
  both controllers save now). Onyx2 with a Kona pipe: refused in `onyx2()`.
- The deskside parts are added in `ip27_machine::add_snapshot_parts`: BaseIO
  flash (AmdCore save/load) and MediaIO IOC3/RAD1 before the Bridge, Crossbows
  after it. No `sync_links` as on the Octane: the Bridge asks the Xbow live.
- Bedrock and the IP35 flash refuse in their `NodeSnapshot`.
- Hub PI: the PROM's liveness poll holding a slice (`Pi::snapshot_blocker`).
- Any machine: `snapshot::write` refuses a CPU state whose `cache.held_lines`
  is set (PROM cache-as-RAM). Before 2026-12-20 that saved and failed at load.

## Test gotchas

- The real IP27 PROM stays in its cache phase for far more than a debug test
  can step (200M instructions were not enough). The machine test uses a
  counting stand-in PROM (`ip29_machine/tests.rs`); a live release boot reaches
  the menu in under a minute and save/load there worked (hinv and SCSI after).
- `save_in` stops the machine and restarts it only if the lifecycle is not
  Idle. A test machine is Idle, so after a refused save its clock stays stopped
  and the PROM's Hub RT delay loops never end.
- `apply_image` expects a stopped machine (`snapshot::restore` stops first);
  a test calling it directly must `stop()` or the restored clock keeps running.

## Next

- Onyx2 graphics (Kona) has `save_chunks` but nothing wires it in.
- `Origin2000Module::power_on` does not reset the UST control byte to 0xff,
  though its doc says the port reads all ones from power-on (found 2026-12-20).
- Stage 2: IP35 (Bedrock units, its flash, L1, PIC, IOC4, BCM5701).
- Stage 3: multi-node (concatenate lists per node; peers' NI link state).
