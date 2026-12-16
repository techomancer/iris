#!/usr/bin/env python3
"""Show what USB 6DOF devices (3Dconnexion SpaceNavigator, SpacePilot, ...) really send.

Reads every 3Dconnexion hidraw node at once (or the ones named) and shows,
live, each device's six axes and buttons with the minimum and maximum seen,
plus the report IDs and lengths that arrive. Ctrl+C prints a summary.
Every report is logged raw with a timestamp (default: hid6dof-HHMMSS.log in
the temp directory), so odd behaviour can be looked at afterwards.

  hid6dof-probe.py [/dev/hidrawN ...] [--log FILE]

Decoding follows the common 3Dconnexion layout: report 1 = X Y Z, report 2 =
Rx Ry Rz (16-bit signed, little-endian), report 3 = button bits. A report 1
long enough for six axes is decoded as all six (some firmware sends that).
Reading hidraw needs access to the node (often the plugdev or input group);
other programs reading the same device, such as iris, are not disturbed.
"""

import argparse, glob, os, select, struct, sys, tempfile, time

NAMES = ["X", "Y", "Z", "Rx", "Ry", "Rz"]


def find():
    out = []
    for sysdir in sorted(glob.glob("/sys/class/hidraw/hidraw*")):
        try:
            ue = open(os.path.join(sysdir, "device/uevent")).read()
        except OSError:
            continue
        name = next((l.split("=", 1)[1] for l in ue.splitlines() if l.startswith("HID_NAME=")), "")
        hid = next((l.split("=", 1)[1] for l in ue.splitlines() if l.startswith("HID_ID=")), "")
        if "3dconnexion" in name.lower() or ":0000256F:" in hid.upper():
            out.append("/dev/" + os.path.basename(sysdir))
    return out


def name_of(node):
    try:
        ue = open(f"/sys/class/hidraw/{os.path.basename(node)}/device/uevent").read()
        return next((l.split("=", 1)[1] for l in ue.splitlines() if l.startswith("HID_NAME=")), node)
    except OSError:
        return node


class Dev:
    def __init__(self, node):
        self.node = node
        self.name = name_of(node)
        self.fd = os.open(node, os.O_RDONLY | os.O_NONBLOCK)
        self.axes = [0] * 6
        self.lo = [0] * 6
        self.hi = [0] * 6
        self.buttons = 0
        self.seen_buttons = 0
        self.reports = {}   # (id, len) -> count
        self.moved_by_button = 0   # axis reports that arrived while a button was down and axes were at rest

    def take(self, r):
        rid = r[0] if r else -1
        self.reports[(rid, len(r))] = self.reports.get((rid, len(r)), 0) + 1
        if rid == 1 and len(r) >= 13:
            vals, first = struct.unpack("<6h", r[1:13]), 0
        elif rid == 1 and len(r) >= 7:
            vals, first = struct.unpack("<3h", r[1:7]), 0
        elif rid == 2 and len(r) >= 7:
            vals, first = struct.unpack("<3h", r[1:7]), 3
        elif rid == 3:
            self.buttons = int.from_bytes(r[1:], "little")
            self.seen_buttons |= self.buttons
            return
        else:
            return
        for k, v in enumerate(vals):
            a = first + k
            self.axes[a] = v
            self.lo[a] = min(self.lo[a], v)
            self.hi[a] = max(self.hi[a], v)
        if self.buttons and any(vals):
            self.moved_by_button += 1


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("nodes", nargs="*")
    ap.add_argument("--log")
    args = ap.parse_args()
    nodes = args.nodes or find()
    if not nodes:
        sys.exit("no 3Dconnexion hidraw node found; name one, e.g. /dev/hidraw1")
    devs = [Dev(n) for n in nodes]
    path = args.log or os.path.join(tempfile.gettempdir(), time.strftime("hid6dof-%H%M%S.log"))
    log = open(path, "w", buffering=1)
    t0 = time.time()
    for d in devs:
        print(f"{d.node}: {d.name}")
        log.write(f"# {d.node} {d.name}\n")
    print(f"logging to {path}")
    print("move each axis to its stops, press each button; Ctrl+C for the summary\n")
    print("\n" * (len(devs) * 3))
    last = 0
    try:
        while True:
            ready, _, _ = select.select([d.fd for d in devs], [], [], 0.05)
            for d in devs:
                if d.fd in ready:
                    try:
                        r = os.read(d.fd, 64)
                    except BlockingIOError:
                        continue
                    log.write(f"{time.time() - t0:9.3f} {os.path.basename(d.node)} {r.hex()}\n")
                    d.take(r)
            if time.time() - last > 0.05:
                last = time.time()
                out = [f"\x1b[{len(devs) * 3}A"]
                for d in devs:
                    out.append(f"{d.name[:28]:28s} now " + " ".join(f"{n}{v:+5d}" for n, v in zip(NAMES, d.axes))
                               + f"  buttons {d.buttons:#08x}\x1b[K")
                    out.append(f"{'':28s} min " + " ".join(f"{n}{v:+5d}" for n, v in zip(NAMES, d.lo)) + "\x1b[K")
                    out.append(f"{'':28s} max " + " ".join(f"{n}{v:+5d}" for n, v in zip(NAMES, d.hi)) + "\x1b[K")
                print("\n".join(out), flush=True)
    except KeyboardInterrupt:
        pass
    print("\nsummary")
    for d in devs:
        print(f"  {d.node} {d.name}")
        for n, lo, hi in zip(NAMES, d.lo, d.hi):
            print(f"    {n:2s} {lo:+5d} .. {hi:+5d}")
        print(f"    buttons seen: {[b + 1 for b in range(32) if d.seen_buttons >> b & 1]}")
        print(f"    reports (id, length): {dict(sorted(d.reports.items()))}")
        print(f"    axis reports with nonzero values while a button was down: {d.moved_by_button}")
    print(f"log: {path}")


if __name__ == "__main__":
    main()
