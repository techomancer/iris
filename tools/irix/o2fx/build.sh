#!/bin/sh
# Build o2fx on IRIX 6.5 with MIPSpro cc. Usage: sh build.sh
missing=0
for h in dmedia/audio.h dmedia/vl.h dmedia/dm_buffer.h GL/glx.h X11/Intrinsic.h Xm/Xm.h; do
    if [ ! -f /usr/include/$h ]; then
        echo "missing /usr/include/$h"
        missing=1
    fi
done
if [ $missing -ne 0 ]; then
    echo "Install dmedia_dev, gl_dev, x_dev and motif_dev from the IRIX development CDs."
    exit 1
fi
cc -n32 -mips3 -O2 -o o2fx o2fx.c iriscall.s -lvl -ldmedia -laudio -lGLU -lGL -lXm -lXt -lX11 -lm || exit 1
echo "Built. Run it with: ./o2fx"
