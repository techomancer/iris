#!/bin/sh
# Build the GL tests on IRIX with MIPSpro cc (stock IRIX has no bash).
# Usage: sh irix.sh [target...]   targets: gltest glprim pixtest blendtest glstate seltest xgetpix xresize xclick cicopy gepeek toktest dettex bdinfo rdist linetest fogtest pttest ximgtest quanttest lodtest xcover aatest readdraw arrcopy vaprobe pbprobe pblist (default: all)

targets="$*"
[ -z "$targets" ] && targets="gltest glprim pixtest blendtest glstate seltest xgetpix xresize xclick cicopy gepeek toktest dettex bdinfo rdist linetest fogtest pttest ximgtest quanttest lodtest xcover aatest readdraw arrcopy vaprobe pbprobe pblist"

status=0
for t in $targets; do
    case $t in
        gltest) src=main.c; libs="-lX11 -lGL -lm" ;;
        glprim) src=glprim.c; libs="-lX11 -lGL -lm" ;;
        pixtest) src=pixtest.c; libs="-lX11 -lGL -lm" ;;
        blendtest) src=blendtest.c; libs="-lX11 -lGL" ;;
        glstate) src=glstate.c; libs="-lX11 -lGL -lm" ;;
        seltest) src=seltest.c; libs="-lX11 -lGL" ;;
        xgetpix) src=xgetpix.c; libs="-lX11" ;;
        xresize) src=xresize.c; libs="-lX11" ;;
        xclick) src=xclick.c; libs="-lXtst -lXext -lX11" ;;
        cicopy) src=cicopy.c; libs="-lX11 -lGL" ;;
        gepeek) src=gepeek.c; libs="-lX11 -lGL" ;;
        toktest) src=toktest.c; libs="-lX11 -lGL" ;;
        linetest) src=linetest.c; libs="-lX11 -lGL -lm" ;;
        dettex) src=dettex.c; libs="-lX11 -lGL -lm" ;;
        bdinfo) src=bdinfo.c; libs="" ;;
        rdist) src=rdist.c; libs="-lX11 -lGL -lm" ;;
        fogtest) src=fogtest.c; libs="-lX11 -lGL" ;;
        pttest) src=pttest.c; libs="-lX11 -lGL" ;;
        ximgtest) src=ximgtest.c; libs="-lXext -lX11" ;;
        quanttest) src=quanttest.c; libs="-lX11 -lGL" ;;
        lodtest) src=lodtest.c; libs="-lX11 -lGL -lm" ;;
        xcover) src=xcover.c; libs="-lX11" ;;
        aatest) src=aatest.c; libs="-lX11 -lGL" ;;
        readdraw) src=readdraw.c; libs="-lX11 -lGL" ;;
        arrcopy) src=arrcopy.c; libs="-lX11 -lGL" ;;
        vaprobe) src=vaprobe.c; libs="-lX11 -lGL" ;;
        pbprobe) src=pbprobe.c; libs="-lX11 -lGL" ;;
        pblist) src=pblist.c; libs="-lX11 -lGL" ;;
        *) echo "unknown target $t"; exit 2 ;;
    esac
    echo "cc -o $t $src"
    cc -o $t $src -mips3 -n32 $libs || status=1
done
[ $status -eq 0 ] && echo "Done. Run ./gltest or ./glprim --help"
exit $status
