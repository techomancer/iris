#!/usr/bin/env python3
"""A fake spacenavd for testing the `spaceball` serial device with no 6DOF hardware.

Serves scripted motion on a Unix socket in spacenavd's protocol 0 (eight
native-endian int32: type, then X Y Z Rx Ry Rz period for motion, or the
button number for press/release). Point a `spaceball` device at it:

    [[devices]]
    type = "spaceball"
    at = "serial1"
    path = "spacenavd:/tmp/spnav.sock"

  fake-spacenavd.py SOCKET [--script sweep|spin|idle] [--only y,ry]
                    [--noise N] [--rate HZ] [--amp N] [--secs S] [--once]

sweep: each axis in turn +amp, 0, -amp, 0 (1 s each), then buttons 1..4
       pressed and released; repeats. --only limits it to some axes.
spin:  a steady rotation about Ry (amp) with a small wobble.
idle:  connected, at rest.
--noise adds random jitter to every axis, as a real cap has. Use it when
watching IRIX's Spaceball confidence test: an event that leaves Tx unchanged
does not show there (see clanker/devices/spaceball-5000-flx-on-a-usb-adapter.md).
Each step is logged with a timestamp on stdout.
"""

import argparse, math, os, random, socket, struct, sys, time

MOTION, PRESS, RELEASE = 0, 1, 2
NAMES = ["x", "y", "z", "rx", "ry", "rz"]


def ev(kind, *vals):
    v = list(vals) + [0] * (7 - len(vals))
    return struct.pack("=8i", kind, *v)


def log(msg):
    print(f"{time.strftime('%H:%M:%S')}.{int(time.time() * 1000) % 1000:03d} {msg}", flush=True)


def sweep(amp, only=None):
    """Yields (label, axes, buttons-to-press, buttons-to-release) steps of one second."""
    while True:
        for i, n in enumerate(NAMES):
            if only and n not in only:
                continue
            for sign in (1, 0, -1, 0):
                a = [0] * 6
                a[i] = sign * amp
                yield f"{n} {'+' if sign > 0 else '-' if sign < 0 else '0'}", a, [], []
        for b in range(4):
            yield f"button {b + 1} down", [0] * 6, [b], []
            yield f"button {b + 1} up", [0] * 6, [], [b]


def serve(conn, args):
    period = 1.0 / args.rate
    t0 = time.monotonic()
    last = time.monotonic()
    if args.script == "spin":
        log(f"spin: ry = {args.amp}")
        while time.monotonic() - t0 < args.secs:
            now = time.monotonic()
            # A little wobble so every packet differs and the device keeps sending.
            ry = int(args.amp + 20 * math.sin(now * 3))
            a = [0, 0, 0, 0, ry, 0]
            if args.noise:
                a = [v + random.randint(-args.noise, args.noise) for v in a]
            conn.sendall(ev(MOTION, *a, int((now - last) * 1000)))
            last = now
            time.sleep(period)
        conn.sendall(ev(MOTION, 0, 0, 0, 0, 0, 0, 0))
        log("spin: done, at rest")
        return
    if args.script == "idle":
        while time.monotonic() - t0 < args.secs:
            time.sleep(0.5)
        return
    for label, axes, press, release in sweep(args.amp, args.only.split(",") if args.only else None):
        if time.monotonic() - t0 >= args.secs:
            break
        log(label)
        for b in press:
            conn.sendall(ev(PRESS, b))
        for b in release:
            conn.sendall(ev(RELEASE, b))
        end = time.monotonic() + 1.0
        while time.monotonic() < end:
            now = time.monotonic()
            jit = [a + random.randint(-args.noise, args.noise) for a in axes] if args.noise else axes
            conn.sendall(ev(MOTION, *jit, int((now - last) * 1000)))
            last = now
            time.sleep(period)
    conn.sendall(ev(MOTION, 0, 0, 0, 0, 0, 0, 0))
    log("sweep: done, at rest")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("socket")
    p.add_argument("--script", default="sweep", choices=["sweep", "spin", "idle"])
    p.add_argument("--rate", type=float, default=60.0)
    p.add_argument("--amp", type=int, default=350)
    p.add_argument("--secs", type=float, default=1e9)
    p.add_argument("--only", default="", help="axes to sweep, e.g. y,ry")
    p.add_argument("--noise", type=int, default=0, help="random jitter on every axis, in host counts")
    p.add_argument("--once", action="store_true", help="exit after the first client")
    args = p.parse_args()
    try:
        os.unlink(args.socket)
    except FileNotFoundError:
        pass
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(args.socket)
    srv.listen(1)
    log(f"listening on {args.socket}")
    while True:
        conn, _ = srv.accept()
        log("client connected")
        try:
            serve(conn, args)
        except (BrokenPipeError, ConnectionResetError):
            log("client went away")
        finally:
            conn.close()
        if args.once:
            break


if __name__ == "__main__":
    main()
