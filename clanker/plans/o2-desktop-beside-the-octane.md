# Plan: the O2's desktop beside the Octane's

Status: **worked through 2027-01-01.** Steps 2 and 6 changed the emulator;
steps 1, 3, 4, 5 and 7 ended in a measurement and no change; step 0 is open.
The same look at the other boards changed the VPro and left three to measure.

The report: logged in on the emulated O2, the desktop feels slower and less
lively than on the emulated Octane.

## How it was measured

- The Mac app's tree of 2027-01-01, the command-line `iris` built with the app's
  features (`lightning,jitv2,idle-pause,gpujit,syphon,hostgl`), Apple M2 Pro
  (8 + 4 cores), nothing else busy.
- APFS clones of the user's two system disks and their settings: O2 R5000
  180 MHz, 512 MB, `threads = 6`; Octane 2 x R12000 360 MHz, 2 GB, V12 on the CPU
  raster, `threads = 6`, DIVO. Sound off, camera a test pattern, no MIDI device.
- IRIX 6.5.30 on both, the stock `guest` account on the 4Dwm desktop, commands
  over telnet under `timex`, the monitor's `speed` sampled meanwhile.
- Pointer: one `ps2 mouse 6 0` packet, then `ptr pos` (the hardware cursor
  register) polled until it changes; 150 packets at random phase. Steady
  movement: 500 packets of 2 pixels, 8 ms apart.
- Host side: `sample PID 5 1`, per thread the share of samples whose leaf is not
  a wait.

**Not measured: the window.** The Mac's screen was locked throughout, and then
nothing drawn through Metal is shown or can be captured. Everything below ends
at the board's registers and memory. Step 0 is what is left.

## Numbers, before any change

| | O2 | Octane | Octane, one CPU |
|---|---|---|---|
| Guest speed, idle at the desktop | 2.5 MIPS | 10-16 MIPS (45-70 at the login screen, 1,100 for the first minute) | |
| `nawk` loop, 1.5 M turns (user code) | 3.46 s | 3.72 s | 3.34 s |
| 300 x `expr` + `true` (fork, exec) | 3.11 s (2.13 s system) | 1.84 s | 1.83 s |
| `find` over 22,800 files | 3.18 s | 2.59 s | 2.61 s |
| `xlsfonts`, `xdpyinfo`, `xlsclients` | 0.14 s | 0.08 s | 0.09 s |
| 5 x `xterm -e true` | 0.56 s | 0.36 s | 0.43 s |
| `xterm` scrolling 24,000 lines | 1.32 s | 0.92 s | 0.98 s |
| Mouse packet to cursor register, mean | 24.6 ms, even from 12 to 36 | 13.7 ms, most at 10-12 | 10.0 ms |
| Cursor updates in steady movement | 49.5 a second | 62.7 a second | |

On the O2 a Toolchest menu is drawn 20 ms after the click, an Icon Catalog page
in 0.35 s, a shell window from the Toolchest in 0.45 s.

## What it was

1. **Not the second processor.** The Octane with one CPU is as fast as with
   two. (The first reading of the table, that the second processor did the X
   server's work, was wrong.)
2. **IRIX on the O2 does more.** Its pages are 4 KB and the R5000 has 48 TLB
   entries; the Octane's are 16 KB and 64. Exceptions taken for the same work:

   | | O2: all, TLB refills | Octane, one CPU: all, TLB refills |
   |---|---|---|
   | 300 x fork and exec | 201,730, 139,485 | 60,417, 25,816 |
   | 80 MB touched | 122,882, 83,545 | 6,145, 2,395 |
   | 5 x `xterm` | 195,585, 179,068 | 45,058, 34,039 |
   | `nawk` loop | 29,700, 13,836 | 7,170, 2,569 |

   A refill and its return cost the emulator 82 ns in the bench (`sys/tlb_miss`,
   12.2 M a second on the R5000 core, 12.5 M on the R10000's), an exception 227
   ns: 200,000 of them are under 50 ms of the 1.57 s the fork loop takes. The
   rest is the kernel's own work on four times as many pages (TLB store
   exceptions 26,064 to 4,805; 77,889 to 492 for the 80 MB), which a real O2
   does too.
   The same loop with 256 MB instead of 512 takes the same time.
3. **The pointer is IRIX's.** Traced on the O2 (temporary timestamps): IRIX has
   read the three bytes of a packet 0.06 to 0.4 ms after it is sent; it writes
   the cursor register only in the handler of GBE's retrace interrupt (40 us
   after the interrupt), and not at the first retrace after the packet unless
   the packet came more than about 10 ms before it; in steady movement it
   writes in five frames of six, which is 50 a second. The frame is composed
   0.5 ms after the write, so the new position is in it. The Octane has the
   same 10 ms and writes its cursor when it has the position. Idle parking is
   not in it (22 ms with `idle off`). The second timing interrupt, which IRIX
   moves from line to line (934 to 984), comes where the beam position it then
   reads says.
4. **The O2's 2D drawing was the emulator's.** Below.

## Steps and what came of them

0. **The same in the app, screen unlocked.** Open. Pointer to picture, frames
   presented while a window is dragged, the app's own settings (`vm_scale`
   0.75, the filter, Syphon) on and off.
1. **The O2's pointer.** Closed, nothing to change: point 3.
2. **CRIME copies and text by rows.** Done
   ([o2-crime-row-transfers.md](../perf/o2-crime-row-transfers.md)): the X
   server's screen copies 17.6 to 0.42 ns a pixel, its text spans by words.
   `xterm` scrolling 1.32 s to 0.69-0.78 s (the Octane's was 0.92), the
   engine's thread 78 % to 37 %, its buffer empty. Left: a store to an engine
   register is about a tenth of the CPU thread (`write_data_impl`) and 5 % in
   CRIME while X draws; the CPU thread is the limit now.
3. **Pages that come back.** Closed, nothing to change. A loop of the same
   three programs compiles 6,779 pages the first time round (start-up, login
   and 600 turns), 100 in the second 600 turns and 44 in the third: it
   settles. Of 6,500 compiles 2,786 were of a page seen before with the same
   bytes and more entry points (22 ms of a pool thread each), 86 of them
   already covered. First runs cost little: `xterm` 0.13 s the first time and
   0.11 the second, `perl` 0.41 and 0.36. `[jitv2] cache = true`, warm (304 MB
   on disk): login 4.1 s against 3.7-3.8 without, first runs the same.
4. **The timer thread.** Closed, nothing to change. 12 to 19 % of a core is
   the spin before each deadline (20 us where the host keeps time), about
   4,000 times a second for the sound devices' timers, playing or not.
   Stopping those while nothing plays would take it away; they also move the
   counters IRIX reads.
5. **The Octane's processors at rest.** Closed, nothing to change. The first
   minute is `PARK_WARMUP`, which keeps a start from being taken for an idle
   loop (`IRIS_IDLE_WARMUP_SECS` shortens it).
6. **The O2's video thread.** Done: it is woken by a register write only when
   the write changes what it has to do, or while a field waits for IRIX.
7. **Another processor for the O2.** Not tried. An R10000 or R12000 module has
   64 TLB entries, not larger pages; it needs an IRIX installed for it.

## The other boards

- **VPro.** Done
  ([gfx-impact-vpro-raster-opts.md](../perf/gfx-impact-vpro-raster-opts.md)):
  the same per-pixel copy, and a fill that went a pixel at a time for the X
  server's colour-index windows. `xterm` scrolling 0.77-0.92 s to 0.63-0.70 s,
  `odyssey-work` 98 % to 78 % of a core.
- **IMPACT, Newport, GR2.** Read, not measured: each copies a pixel at a time
  (the note has the functions). No IRIX for them here; a bench for each first.
- **KONA.** Rows already.

## After the changes

| | O2 | Octane |
|---|---|---|
| `xterm` scrolling 24,000 lines | 0.69-0.78 s | 0.63-0.70 s |
| 300 x `expr` + `true` | 3.05 s | not run again |

What is left of the difference is point 2.
