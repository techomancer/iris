#!/bin/sh
# cidtest.sh OUTDIR: GL drawing under a grid of small windows, so the GL
# window's visible region is many rectangles (on the O2: the clip-ID
# plane). Saves the screen (scrsave) while each case holds; compare the
# windows' areas between machines. Needs glprim and xcover built.
OUT=${1:?outdir}; mkdir -p $OUT
for c in "tri:--smooth" "tex:-p none --scene tex" "lines:-p lines --smooth" "copy:-p none --scene copycolor"; do
    n=${c%%:*}; o=${c#*:}
    ./glprim --size 128x128 --delay 4000 --hold 6000 $o > $OUT/cid_$n.log 2>&1 &
    sleep 1
    # The grid goes over wherever the window manager put the window.
    o=`sed -n 's/.*window origin \([0-9]*\),\([0-9]*\).*/\1 \2/p' $OUT/cid_$n.log`
    set -- $o
    ./xcover 12000 `expr $1 - 24` `expr $2 - 24` 176 176 12 24 > $OUT/cid_$n.cover &
    sleep 8
    /usr/sbin/scrsave $OUT/cid_$n.rgb
    wait
done
echo done
