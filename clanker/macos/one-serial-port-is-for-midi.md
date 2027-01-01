# One serial port is for MIDI, and its In and Out are chosen apart

Status: design, 2026-12-31 (macOS 27).

- `MachineConfig::midi_port()` names the port: the one with a CoreMIDI
  `midi_raw` entry, else the last that is neither the console nor has an
  entry. The monitor (`midi-port`) and `serial_dev::midi_port` ask it, and a
  front end that offers the choice must too. Every other port keeps its
  listener, and so does this one while both of its sides are off.
- In and Out each have a list of their own, as the RAD's inputs and outputs
  have. A Mac used for music showed 27 MIDI inputs and 27 outputs, and only 13
  names in both, most of them made by music programs; one list of "devices"
  would leave out half. A bus (IAC) also returns what is played into it, so
  with one entry for both sides a guest that passes MIDI through loops.
- The `CoreMidi` client is opened when the first side is plugged in, not with
  the machine: it starts the MIDI server. It then stays with the port, also
  while both sides are off: `CoreMidi::named` forgets an `Arc` of each one it
  makes, and its timer with it. A side that does not change keeps its virtual
  port, or the programs that use it lose it.
- Nothing reads the guest's bytes while the port is a plain line, and a device
  that is plugged in starts with an empty parser. It misses no message but one
  that is under way: IRIX 6.5.30 does not use running status (bytes recorded on
  an Octane with a `log:` end on the port, 2027-01-01). Following the bytes all
  the time was tried first. It costs every byte of a uucp or SLIP line a parse,
  and text with bytes above 7F leaves a status that makes notes of what comes.
- The names are cached and read again after CoreMIDI says something changed
  (see [coremidi-needs-a-run-loop-thread.md](coremidi-needs-a-run-loop-thread.md)):
  reading 54 names takes 20 to 40 ms, too slow for each time the settings are
  drawn. `plug` reads them again too: CoreMIDI lists a port as soon as it is
  made and says so about 0.25 s later. For that long a program stays connected
  to the port that was there before, so a test waits for the new one
  (`jacks[In].at`), not for "not there" to go.
