#!/usr/bin/env python3
"""Check a real serial Magellan-protocol Spaceball (5000 FLX) on the host, with no emulator.

Powers the device from DTR and RTS, sends the start-up sequence IRIX sends
(z m0 nH q00 p00 z vQ m3), then does one of:

  (default)  an axis test: six prompted moves (slide right, lift, push away,
             tilt away, twist clockwise, roll right), each held ~3 s; reports
             which packet slot (Tx Ty Tz Rx Ry Rz) and sign each landed in,
             then prints button presses until Ctrl+C.
  --live     the six slots and keys, live, until Ctrl+C.
  --watch    only the health check, until Ctrl+C.

  spaceball-check.py [PORT] [--live | --watch] [--log FILE]

Health check, in every mode: the device is asked "mQ" (motion mode?) twice a
second. m3 = fine; m0 = it reset (counted, and the start-up sequence is sent
again); no answer = it stopped talking. Changes of CTS and RI (the FLX cable
loops RTS and DTR back on them) are reported; DSR and CD, unconnected on that
cable and noisy, go to the log only. Every byte in and out is logged with a
timestamp (default: spaceball-HHMMSS.log in the temp directory).

Needs pyserial and read/write access to the port (usually the dialout group).
"""

import argparse, os, re, statistics, sys, tempfile, threading, time

import serial

INIT = ("z", "m0", "nH", "q00", "p00", "z", "vQ", "m3")
ACTIONS = [
    ("slide RIGHT", "push the ball sideways to your right, no tilt"),
    ("LIFT UP", "pull the ball straight up"),
    ("push AWAY from you", "slide it forward, towards the far side of the desk"),
    ("TILT forward (top away)", "rock the top of the ball away from you"),
    ("TWIST clockwise (seen from above)", "turn it like a knob, clockwise"),
    ("ROLL right (top to your right)", "rock the top of the ball towards your right"),
]
# A mode answer, possibly run on from a packet the reset cut short (no CR between).
MODE_AT_END = re.compile(rb"m([0-9])$")

T0 = time.time()
LOG = None


def log(msg):
    LOG.write(f"{time.time() - T0:9.3f} {msg}\n")


def say(msg):
    print(f"\n  [{time.time() - T0:7.1f}s] {msg}")
    log("** " + msg)


def decode(nibbles):
    v = 0
    for c in nibbles:
        v = v << 4 | (c & 15)
    return v


def fmt(a):
    return " ".join(f"{x:+6d}" for x in a)


class Ball:
    def __init__(self, port):
        self.s = serial.Serial(port, 9600, bytesize=8, parity="N", stopbits=2, timeout=0.05)
        self.lock = threading.Lock()
        self.axes = [0] * 6
        self.samples = []
        self.rec = False
        self.packets = 0
        self.last_rx = time.time()
        self.mode_reply = None
        self.mode_asked = False
        self.resets = 0
        self.silences = 0
        self.dead = False

    def send(self, cmd):
        log(f"> {cmd}")
        self.s.write(cmd.encode() + b"\r")

    def lines(self):
        try:
            return {"CTS": int(self.s.cts), "DSR": int(self.s.dsr), "RI": int(self.s.ri), "CD": int(self.s.cd)}
        except OSError as e:
            return {"error": str(e)}

    def init(self):
        for cmd in INIT:
            self.send(cmd)
            time.sleep(0.15)

    def power(self):
        self.s.dtr = self.s.rts = False
        time.sleep(0.3)
        self.s.dtr = self.s.rts = True
        time.sleep(1.0)
        self.s.reset_input_buffer()
        self.init()

    def health(self):
        old = self.lines()
        log(f"modem {old}")
        while True:
            time.sleep(0.5)
            new = self.lines()
            if new != old:
                loud = [k for k in ("CTS", "RI", "error") if old.get(k) != new.get(k)]
                (say if loud else log)(f"modem lines {old} -> {new}")
                old = new
            with self.lock:
                reply, self.mode_reply = self.mode_reply, None
                asked = self.mode_asked
            if asked:
                if reply is None:
                    if not self.dead:
                        self.dead = True
                        self.silences += 1
                        say(f"NO ANSWER to mQ: the device stopped talking ({new}); still asking")
                elif reply != "m3":
                    self.resets += 1
                    self.dead = False
                    say(f"device answered {reply!r}: it RESET (reset #{self.resets}); sending the start-up again")
                    self.init()
                elif self.dead:
                    self.dead = False
                    say("the device answers again (m3), no reset seen")
            with self.lock:
                self.mode_asked = True
            self.send("mQ")

    def reader(self):
        buf = b""
        while True:
            try:
                got = self.s.read(64)
            except serial.SerialException as e:
                say(f"port error: {e}")
                return
            if got:
                log(f"< {got!r}")
            buf += got
            while b"\r" in buf:
                line, buf = buf.split(b"\r", 1)
                self.last_rx = time.time()
                if line[:1] == b"d" and len(line) == 25:
                    a = [decode(line[1 + i * 4:5 + i * 4]) - 32768 for i in range(6)]
                    with self.lock:
                        self.axes = a
                        self.packets += 1
                        if self.rec:
                            self.samples.append(a)
                elif line[:1] == b"k" and len(line) == 4:
                    k = decode(line[3:4]) << 8 | decode(line[2:3]) << 4 | decode(line[1:2])
                    print(f"\n  keys: {k:#05x} -> buttons {[i + 1 for i in range(12) if k >> i & 1]}")
                elif m := MODE_AT_END.search(line):
                    if len(line) > 2:
                        say(f"cut-off data before the mode answer: {line[:-2]!r}")
                    with self.lock:
                        self.mode_reply = "m" + m.group(1).decode()
                elif line:
                    say(f"device says: {line!r}")


def axis_test(b):
    b.samples, b.rec = [], True
    time.sleep(3)
    b.rec = False
    rest = b.samples
    base = [statistics.mean(s[i] for s in rest) for i in range(6)] if rest else [0] * 6
    noise = [max(abs(s[i] - base[i]) for s in rest) for i in range(6)] if rest else [0] * 6
    print(f"at rest: {len(rest)} packets, mean {fmt([round(x) for x in base])}")
    print(f"         worst noise         {fmt(noise)}")
    print("(a still ball after z sends few or no packets; that is normal)\n")

    results = []
    for name, how in ACTIONS:
        input(f">>> {name}: {how}.\n    Press Enter, then do it and HOLD it for ~3 s (keep the other motions small) ")
        b.samples, b.rec = [], True
        t0 = time.time()
        while time.time() - t0 < 3.5:
            with b.lock:
                a = list(b.axes)
            print(f"\r    {fmt(a)}", end="", flush=True)
            time.sleep(0.05)
        b.rec = False
        print()
        s = b.samples
        if not s:
            print("    no packets at all: nothing moved, or the device stopped talking\n")
            results.append((name, None))
            continue
        # per slot: the median of the strongest half of the samples, minus rest
        dev = []
        for i in range(6):
            v = sorted((x[i] - base[i] for x in s), key=abs, reverse=True)
            dev.append(statistics.median(v[: max(1, len(v) // 2)]))
        order = sorted(range(6), key=lambda i: abs(dev[i]), reverse=True)
        top, second = order[0], order[1]
        ratio = abs(dev[top]) / max(1, abs(dev[second]))
        sign = "+" if dev[top] > 0 else "-"
        print(f"    {len(s)} packets; held values {fmt([round(x) for x in dev])}")
        print(f"    => slot s{top} {sign}  (next strongest s{second}, {ratio:.1f}x weaker)\n")
        results.append((name, (top, sign, ratio, [round(x) for x in dev])))

    print("\nsummary (slots s0..s5 are Tx Ty Tz Rx Ry Rz):")
    for name, r in results:
        if r is None:
            print(f"  {name:36s} -> nothing")
        else:
            top, sign, ratio, dev = r
            warn = "" if ratio >= 2 else "   (unclear: mixed with another slot)"
            print(f"  {name:36s} -> s{top} {sign}  {ratio:4.1f}x{warn}   {fmt(dev)}")
    print(f"\n{b.resets} resets, {b.silences} silences during the test (log {LOG.name})")
    print("\npress the buttons now if you want to check them; Ctrl+C to quit")
    while True:
        time.sleep(1)


def main():
    global LOG
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("port", nargs="?", default="/dev/ttyUSB0")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--live", action="store_true", help="show the six slots live")
    mode.add_argument("--watch", action="store_true", help="health check only")
    ap.add_argument("--log", help="byte log (default: spaceball-HHMMSS.log in the temp directory)")
    args = ap.parse_args()

    path = args.log or os.path.join(tempfile.gettempdir(), time.strftime("spaceball-%H%M%S.log"))
    LOG = open(path, "w", buffering=1)
    b = Ball(args.port)
    print(f"opening {args.port}, powering the device and sending the start-up sequence")
    print("hands OFF the ball for a moment ...")
    threading.Thread(target=b.reader, daemon=True).start()
    b.power()
    time.sleep(1.0)
    threading.Thread(target=b.health, daemon=True).start()
    print(f"logging to {path}; modem lines {b.lines()}")

    try:
        if args.watch or args.live:
            print("Ctrl+C to stop" + ("; move the ball or leave it" if args.watch else ""))
            while True:
                with b.lock:
                    a, n = list(b.axes), b.packets
                extra = f"quiet {time.time() - b.last_rx:4.1f}s" if args.live else ("SILENT" if b.dead else "ok    ")
                print(f"\r  {fmt(a)}   pkts {n:6d}  resets {b.resets}  silences {b.silences}  {extra}",
                      end="", flush=True)
                time.sleep(0.05 if args.live else 0.1)
        else:
            axis_test(b)
    except KeyboardInterrupt:
        print(f"\n{b.resets} resets, {b.silences} silences in {time.time() - T0:.0f} s (log {path})")


if __name__ == "__main__":
    main()
