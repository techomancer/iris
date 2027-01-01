# MIDI in IRIX

A keyboard, a sequencer or a music program on the host can play into IRIX, and
IRIX can play to them. The MIDI goes over one of the machine's serial ports, as
it does on a real SGI with a MIDI interface. This guide sets that up in IRIX
6.5 and plays IRIX's own synthesizer.

There are two ends to connect:

1. In IRIS, a MIDI device of the host goes on a serial port of the machine.
2. In IRIX, `startmidi` makes that serial port a MIDI interface.

## 1. Put a MIDI device on the serial port

In the machine's configuration file:

```toml
[[devices]]
type = "midi_raw"
at = "serial2"
path = "coremidi"                       # macOS: a port named IRIS for every music program
# path = "coremidi:IAC Driver Bus 1"    # macOS: a device or a bus that is there
# path = "/dev/snd/midiC1D0"            # Linux: a MIDI port (amidi -l lists them)
```

With `coremidi`, choose *IRIS* as the MIDI output in the music program to play
into IRIX, and as its MIDI input to hear what IRIX plays.
[HELP.md](../HELP.md#midi) has the other choices.

## 2. Start MIDI in IRIX

In a shell, as root:

```sh
/usr/sbin/startmidi -n Mac -d /dev/ttyd2 -p rs232 &
```

| | |
|---|---|
| `-n Mac` | The interface's name, which IRIX's programs show. Any name will do. |
| `-d /dev/ttyd2` | The serial port, by IRIX's name for it. |
| `-p rs232` | A plain RS-232 port. Left out, IRIX expects the clock signal of a Macintosh MIDI box. |
| `&` | On some machines `startmidi` goes on running, and the interface is there only as long as it does. |

`serial2` is `/dev/ttyd2` on most machines. IRIX numbers the ports as it finds
them, though: on a Tezro, `serial1` and `serial2` were `/dev/ttyd3` and
`/dev/ttyd4`.

`/usr/sbin/startmidi` with nothing after it lists the interfaces. `Mac` must be
there now, beside IRIX's own `Software Synth`.

## 3. Have it at every start

The interface is gone when IRIX restarts. This line, typed once as root, makes a
start script that brings it back each time:

```sh
echo '/usr/sbin/startmidi -n Mac -d /dev/ttyd2 -p rs232 &' > /etc/rc2.d/S99macmidi
```

Do not leave out the `&` inside the quotes: where `startmidi` goes on running,
IRIX would wait for it and never finish starting.

To undo it, remove `/etc/rc2.d/S99macmidi`.

## 4. Play IRIX's synthesizer

IRIX has a General MIDI synthesizer built in:

```sh
midisynth -a -t -1 &
```

`-a` has it listen to every MIDI interface and not only to its own, and `-t -1`
keeps it from ending when nothing has used it for a while. Start it after
`startmidi`: it hears the interfaces that are there when it starts.

`synthpanel` is its control panel, where the sounds are chosen. Drums are on
channel 10. It plays on IRIX's default sound output, which the Audio Panel
(`audiopanel`) sets.

To see what arrives, start it as `midisynth -a -v` instead: it prints each
message that it hears.

### Less delay

While other notes are sounding, a new one waits about 29 ms in the synthesizer.
Two lines in the file `midisynth.startup`, in the home directory of whoever starts
it, bring that down to 22 ms:

```
midisynth*processLength: 128
midisynth*stereoQueueSize: 768
```

End `midisynth` and start it again afterwards. With 512 in place of 768 it is
15 ms, but the sound can have short gaps when other programs keep the host busy.
Nothing below 512 works: the synthesizer ignores it and stays at its usual 1,024.

## Leave the interface alone while it is in use

Do not run `stopmidi` while a program has the interface open. IRIX (seen with
6.5.30) then loses count of who is listening, and an interface that is made
afterwards can stay silent. In a test IRIX itself also panicked, about once in
1,300 times. End the programs that use MIDI first.

## When nothing arrives

- **Is the interface there?** `/usr/sbin/startmidi` lists it.
- **Did the program start before it?** Most programs look for MIDI interfaces
  when they start. Start the program again.
- **Is it the right serial port?** If `serial2` is not `/dev/ttyd2` on this
  machine, try the other `/dev/ttydN`.
- **Does the music program send to IRIS?** On macOS, *IRIS* must be chosen and
  switched on as a MIDI output there.
- **Was the interface stopped while something listened?** Restart IRIX.

MIDI hardware, and what the serial chips do with it, is in
[MIDI over SGI serial ports](peripherals/midi.md).
