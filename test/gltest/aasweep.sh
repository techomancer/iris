#!/bin/sh
# aasweep.sh OUTDIR: every aatest variant into OUTDIR (NAME.ppm + NAME.txt).
OUT=${1:?outdir}
mkdir -p $OUT
for m in "" "--ymajor" "--neg" "--ymajor --neg" "--ends"; do
    n=`echo x$m | tr -d ' -'`
    ./aatest $OUT/$n.ppm $m > $OUT/$n.txt
done
ls $OUT
