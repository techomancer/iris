#!/bin/sh
# Get IRIX ready for the DIVO board of IRIS. Run it once as root, then reboot.
# Usage: sh setup.sh
#
# IRIX 6.5.30 has only the update of SGI's DIVO software (divo_6530m), which
# leaves out what its first CD brings. This makes up what IRIS's board needs of
# that, and leaves alone what is there. The pixel layouts are IRIS's own: a
# real board cannot use them.
u=${DIVO_UCODE:-/usr/dmedia/ucode/DIVO}
c=${DIVO_IOCONFIG:-/var/sysgen/ioconfig}

if [ ! -d $u ]; then
    echo "Install divo_6530m from the IRIX 6.5.30 overlays first."
    exit 1
fi
# The kernel's description of the two drivers: the update brings the drivers and
# the line that asks for them, and not these. The next start builds a kernel
# with them.
m=${DIVO_MASTER:-/var/sysgen/master.d}
if [ -d $m -a ! -f $m/divo ]; then
    printf '* DIVO, written for IRIS\nsc divo_ - - kdsp,dms\n$$$\n' > $m/divo && echo "made $m/divo"
fi
if [ -d $m -a ! -f $m/divo_al ]; then
    printf '* DIVO audio, written for IRIS\nsc divo_al_ - - divo,kdsp\n$$$\n' > $m/divo_al && echo "made $m/divo_al"
fi
if [ ! -f $u/rpc_in.mcs -a -f $u/rpc2_in.mcs ]; then
    cp $u/rpc2_in.mcs $u/rpc_in.mcs && echo "made rpc_in.mcs"
fi
if [ -d $c ] && grep '^[ 	]*12[ 	][ 	]*10[ 	]' $c/* >/dev/null 2>&1; then :; else
    printf '# Digital Video Option\n\t12\t10\t-1\t-1\t-1\t0\t0x6d687767\n' > $c/divo && echo "made $c/divo"
fi

# layout NAME NUMBER HEADER: a file for each way. 64 bytes of header (how many
# pixels are in how many words, the samples and bits of each part) and 1280 for
# the board, which has "IRIS" and the number.
layout() {
    for way in p:P u:U; do
        f=$u/$1.`echo $way | cut -c1`b
        [ -f $f ] && continue
        dd if=/dev/zero of=$f bs=1344 count=1 2>/dev/null
        printf "DIVO`echo $way | cut -c3`OBV" | dd of=$f conv=notrunc 2>/dev/null
        printf "\\001" | dd of=$f bs=1 seek=9 conv=notrunc 2>/dev/null
        n=3
        for w in $3; do
            printf "\\000\\000\\000\\0$w" | dd of=$f bs=4 seek=$n conv=notrunc 2>/dev/null
            n=`expr $n + 1`
        done
        printf "IRIS\\00$2" | dd of=$f bs=64 seek=1 conv=notrunc 2>/dev/null
        echo "made $f"
    done
}
# The numbers are octal, as printf has them: 10 is 8 bits.
layout 242_8   1 "2 1 2 4 2 0 10 10 10 0"
layout R242_8  2 "2 1 2 4 2 0 10 10 10 0"
layout 444_8   3 "4 3 4 4 4 0 10 10 10 0"
layout R444_8  4 "4 3 4 4 4 0 10 10 10 0"
layout 4444_8  5 "1 1 4 4 4 4 10 10 10 10"
layout R4444_8 6 "1 1 4 4 4 4 10 10 10 10"
layout 0444_8  7 "1 1 4 4 4 0 10 10 10 0"
layout R0444_8 6 "1 1 4 4 4 0 10 10 10 0"
