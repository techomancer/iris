# Never remove an IRIX MIDI interface that a program listens to

Measured on 2026-12-31 with IRIX 6.5.30 on an emulated Octane (one R12000) and
small libmd programs; the kernel driver is `nsmidi`. Nothing here is the
emulator's doing.

## What happens

A program has an interface open for reading. The interface is removed
(`stopmidi -n NAME`, or `mdUnRegister` for an internal one) and one is made
again, of the same name or another that takes its slot.

- **The new one counts a listener too few.** As soon as the old listener closes
  its port or ends, the new interface loses one from its count. With one real
  listener it then counts none: messages are kept instead of delivered, and the
  listener hears nothing. It is enough to remove and make it again once more,
  with no old listener left.
- **The kernel may panic.** A timer wakes readers every millisecond
  (`midi_timercallback`, `midi_read_ready_urbs`) and can come upon the
  interface while `midi_register` is still filling it in:
  `PANIC: KERNEL FAULT`, `Bad addr: 0x48`. One panic in about 1,275 times, and
  one in a batch of other experiments. 1,000 times with no listener, and 1,000
  times with a program that only sends, were fine.

## Messages nobody reads (internal interfaces)

- They are kept. The first program that listens gets them all, however old.
- While they wait, `mdClosePort` in the program that sent them does not return.
  A signal ends it; so does leaving without it (`exit` closes the port).
- An input port of the sender's own counts as a listener and is never given the
  sender's own messages, so opening one turns both off.
- A listener that does not read stops the interface for every listener after
  about 1,500 messages. `select` on the output port's descriptor tells.
- A listener that is killed with `kill -9` leaves nothing behind.

## Rule

Make an interface once and leave it: a program that serves one (a network MIDI
daemon, say) finds the last run's with `mdGetName` and uses it again. In tests,
end every listener before `stopmidi`.

`midisynth -a` listens to the interfaces that are there when it starts, so make
them first. Start it from a script or the desktop: from a telnet login it ends
with the login, `nohup` or not.
