#!/usr/bin/env python3
"""Write a VPro video format source (.vfs) with CVT reduced-blanking timing.

IRIX's video format compiler (vfc) turns the source into a .vfo the VPro
driver loads with setmon. This picks the timing: the VESA CVT
reduced-blanking rules (160-pixel horizontal blank, 460 us minimum vertical
blank), with the refresh lowered until the pixel clock fits the board's
202.6 MHz ceiling, the limit vfc enforces from the VPro board rules.

    tools/vfs-cvt.py 2560 1440            # fastest refresh that fits
    tools/vfs-cvt.py 2560 1440 --hz 50    # this refresh, or fail
    tools/vfs-cvt.py 2560 1600 -o 2560x1600_45rb.vfs

Compile and install it in the guest (see docs/octane-ip30.md):

    vfc -c chip=/usr/gfx/ucode/vfc/rules/VPro_Chip.def,board=/usr/gfx/ucode/vfc/rules/VPro_Board.def \\
        -o NAME.vfo NAME.vfs
    cp NAME.vfo /usr/gfx/ucode/ODSY/vof/; setmon -x NAME   # then restart X
"""
import argparse
import math
import sys

CLOCK_MAX_MHZ = 202.6   # VPro video clock ceiling
CLOCK_STEP_MHZ = 0.25   # CVT clock granularity
H_FRONT, H_SYNC, H_BACK = 48, 32, 80
V_FRONT = 3
V_BLANK_MIN_US = 460.0
V_BACK_MIN = 6
MAX_LINES = 2048        # VPro: active lines
IRIS_MAX_WIDTH = 2560   # widest mode iris models


def vsync_lines(w, h):
    """CVT's vertical sync width, which encodes the aspect ratio."""
    for (aw, ah), lines in (((4, 3), 4), ((16, 9), 5), ((16, 10), 6), ((5, 4), 7), ((15, 9), 7)):
        if w * ah == h * aw:
            return lines
    return 10


def timing(w, h, hz):
    vs = vsync_lines(w, h)
    htot = w + H_FRONT + H_SYNC + H_BACK
    line_us = (1e6 / hz - V_BLANK_MIN_US) / h
    vblank = max(math.floor(V_BLANK_MIN_US / line_us) + 1, V_FRONT + vs + V_BACK_MIN)
    vtot = h + vblank
    clock = math.floor(htot * vtot * hz / 1e6 / CLOCK_STEP_MHZ) * CLOCK_STEP_MHZ
    return dict(htot=htot, vtot=vtot, vsync=vs, vback=vblank - V_FRONT - vs, clock=clock,
                hz=clock * 1e6 / (htot * vtot))


def source(name, w, h, t):
    def rep(n, body):
        return f"repeat {n}\n{{\n{body}}}\n"
    line = "Length = 1.0H;\nLow = 0.0 usec;\nHigh = HorizontalSync;\n"
    return f"""/* {w}x{h} at {t['hz']:.2f} Hz, CVT reduced blanking, {t['clock']} MHz pixel clock.
   Written by tools/vfs-cvt.py for the VPro (vfc with VPro_Chip.def and VPro_Board.def). */

General {{
FormatName = "{name}";
FieldsPerFrame          = 1;
FramesPerSecond         = {t['hz']:.4f};
TotalLinesPerFrame      = {t['vtot']};
TotalPixelsPerLine      = {t['htot']};
ActiveLinesPerFrame     = {h};
ActivePixelsPerLine     = {w};
}}
Active Line {{
HorizontalBackPorch     = {H_BACK} pixels;
HorizontalSync          = {H_SYNC} pixels;
HorizontalFrontPorch    = {H_FRONT} pixels;
}}
Field
{{
Vertical Sync =
{{
{{
Length = 1.0H;
Low = 0.0 usec;
}}
{rep(t['vsync'] - 1, "Length = 1.0H;" + chr(10))}}}
Initial Low;
Vertical Back Porch =
{{
{{
Length = 1.0H;
High = HorizontalSync;
}}
{rep(t['vback'] - 1, line)}}}
Initial High;
Active =
{{
{rep(h, line)}}}
Vertical Front Porch =
{{
{rep(V_FRONT, line)}}}
}}
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("width", type=int)
    ap.add_argument("height", type=int)
    ap.add_argument("--hz", type=float, help="refresh rate (default: the fastest that fits, at most 60)")
    ap.add_argument("--name", help="format name (default WxH_RATErb)")
    ap.add_argument("-o", "--output", help="write here instead of standard output")
    a = ap.parse_args()
    w, h = a.width, a.height
    if h > MAX_LINES:
        sys.exit(f"{h} lines: the VPro shows at most {MAX_LINES}")
    if w > IRIS_MAX_WIDTH:
        print(f"warning: iris shows at most {IRIS_MAX_WIDTH} pixels of a line", file=sys.stderr)
    if w % 16:
        sys.exit(f"{w} pixels: use a multiple of 16")
    if a.hz:
        t = timing(w, h, a.hz)
        if t["clock"] > CLOCK_MAX_MHZ:
            sys.exit(f"{w}x{h} at {a.hz} Hz needs {t['clock']} MHz, over the VPro's {CLOCK_MAX_MHZ} MHz")
    else:
        hz = 60
        while (t := timing(w, h, hz))["clock"] > CLOCK_MAX_MHZ:
            hz -= 1
            if hz < 24:
                sys.exit(f"{w}x{h} does not fit the VPro's {CLOCK_MAX_MHZ} MHz at 24 Hz")
    name = a.name or f"{w}x{h}_{round(t['hz'])}rb"
    text = source(name, w, h, t)
    if a.output:
        with open(a.output, "w") as f:
            f.write(text)
    else:
        sys.stdout.write(text)
    print(f"{name}: {t['htot']}x{t['vtot']} total, {t['clock']} MHz, {t['hz']:.3f} Hz", file=sys.stderr)


if __name__ == "__main__":
    main()
