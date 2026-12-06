#!/bin/sh
# imgsweep.sh: glprim cases whose pictures are compared between two
# machines (an emulated board and the real one), one GL readback each.
# Run in the guest from glprim's directory:
#   sh imgsweep.sh OUTDIR [GROUP...]
# GROUPs: tex texenv texfilt texwrap texmisc raster depth stencil visual
# (default: all). Each case writes OUTDIR/NAME_front.ppm and NAME.log; the
# host compares two OUTDIRs with imgsweep-compare.sh.
# Texture cases run twice, the second time with GLCRMTEXUSEONCE set, which
# makes the O2's libGLcore load maps unsubtiled (Texture.mode bit 24 clear);
# other boards ignore the variable.
OUT=${1:?outdir}; shift
GROUPS=${*:-"tex texenv texfilt texwrap texmisc raster depth stencil visual"}
G=${GLPRIM:-./glprim}
mkdir -p $OUT
has() { case " $GROUPS " in *" $1 "*) return 0 ;; esac; return 1; }
run() {
    name=$1; shift
    $G --size 128x128 --hold 0 --read front --readout $OUT/$name "$@" > $OUT/$name.log 2>&1
    echo "$name: rc $?"
}
tex() {
    name=$1; shift
    unset GLCRMTEXUSEONCE
    run $name "$@"
    GLCRMTEXUSEONCE=1; export GLCRMTEXUSEONCE
    run ${name}_once "$@"
    unset GLCRMTEXUSEONCE
}

if has tex; then
    for f in alpha4 alpha8 alpha12 alpha16 luminance4 luminance8 luminance12 luminance16 \
             luminance4_alpha4 luminance6_alpha2 luminance8_alpha8 luminance12_alpha4 \
             luminance12_alpha12 luminance16_alpha16 intensity4 intensity8 intensity12 \
             intensity16 r3_g3_b2 rgb4 rgb5 rgb8 rgb10 rgb12 rgb16 rgba2 rgba4 rgb5_a1 \
             rgba8 rgb10_a2 rgba12 rgba16; do
        tex tex_ifmt_$f -p none --scene tex --texifmt $f --texsize 32
    done
    for f in rgba rgb luminance luminance_alpha alpha intensity; do
        tex tex_fmt_$f -p none --scene tex --texfmt $f --texsize 32
    done
    for s in 1 2 4 8 16 32 64 128 256 512 1024 64x8 8x64 256x32 32x256 512x128 128x512; do
        tex tex_size_$s -p none --scene tex --texsize $s
    done
    tex tex_abgr -p none --scene tex --texabgr --texsize 32
    tex tex_ushort -p none --scene tex --texushort --texsize 32
fi
if has texenv; then
    for e in replace modulate decal blend; do
        for f in rgba rgb luminance_alpha alpha intensity; do
            tex texenv_${e}_$f -p none --scene texmod --texenv $e --texfmt $f --texsize 16
        done
    done
fi
if has texfilt; then
    for mag in nearest linear; do
        for min in nearest linear nearest_mipmap_nearest linear_mipmap_nearest nearest_mipmap_linear linear_mipmap_linear; do
            tex texfilt_${min}_$mag -p none --scene tex --texsize 64 --texfilter $min,$mag
            tex texfilt_persp_${min}_$mag -p none --scene tex --persp --texsize 64 --texfilter $min,$mag
        done
    done
fi
if has texwrap; then
    for w in repeat,repeat clamp,repeat repeat,clamp clamp,clamp border,border clamp,border; do
        n=`echo $w | tr , _`
        tex texwrap_$n -p none --scene tex --texwrap $w --texfilter linear,linear
        tex texwrap_${n}_border -p none --scene tex --texwrap $w --texborder --texfilter linear,linear
    done
    tex texwrap_bcolor -p none --scene tex --texwrap clamp --texbcolor 1,1,0,1 --texfilter linear,linear
fi
if has texmisc; then
    tex texmisc_sub -p none --scene tex --texsize 64 --texsubrect 32,8,32,8
    tex texmisc_copyfull -p none --scene tex --texcopy full
    tex texmisc_copysub -p none --scene tex --texsize 64 --texcopy sub
    for m in obj eye sphere; do tex texmisc_gen_$m -p none --scene tex --texgen $m --texsize 32; done
    tex texmisc_lines -p none --scene tex --texlines --texsize 32
    tex texmisc_fog -p none --scene tex --texfog --texsize 32
fi
if has raster; then
    for op in clear and and_reverse copy and_inverted noop xor or nor equiv invert or_reverse \
              copy_inverted or_inverted nand set; do
        run raster_logicop_$op --smooth --logicop $op
    done
    for m in 1000 0100 0010 0001 1110 0111; do run raster_colormask_$m --smooth --colormask $m; done
    run raster_nodither --smooth --nodither
    run raster_dither --smooth
    run raster_stipple --stipple test
    run raster_scissor --smooth --scissor 20,30,60,50
    run raster_viewport --smooth --viewport 10,20,80,60
    for p in points lines lloop lstrip triangles tstrip tfan quads qstrip polygon; do
        run raster_prim_$p -p $p --smooth
    done
    run raster_linestipple -p lines --linestipple 2,0x0f0f
    run raster_linewidth -p lines --linewidth 3
    run raster_linesmooth -p lines --linesmooth --blendfunc src_alpha,one_minus_src_alpha
    run raster_pointsize -p points --pointsize 5
    run raster_pointsmooth -p points --pointsize 5 --pointsmooth --blendfunc src_alpha,one_minus_src_alpha
    run raster_polyline --polymode line --smooth
    run raster_polypoint --polymode point --smooth
    run raster_cull --cull back --cw
    for f in never less equal lequal greater notequal gequal always; do
        run raster_alpha_$f --smooth --alpha 0.5 --alphafunc $f,0.5
    done
    for b in one,zero src_alpha,one_minus_src_alpha one,one dst_color,zero zero,src_color \
             one_minus_dst_color,one src_alpha_saturate,one; do
        run raster_blend_`echo $b | tr , _` --smooth --alpha 0.5 --blendfunc $b
    done
    for sc in blend blendsmooth alphatest clipplane fogexp fogexp2 fog lit litlocal litrgb twoside \
              litcmat litnorm dlist copycolor copydepth; do
        run scene_$sc -p none --scene $sc
    done
fi
if has depth; then
    for f in never less equal lequal greater notequal gequal always; do
        run depth_$f -p none --scene depth --depthfunc $f
    done
    run depth_mask0 -p none --scene depth --depthmask 0
fi
if has stencil; then
    run stencil_scene -p none --scene stencil
    for f in never less equal lequal greater notequal gequal always; do
        run stencil_$f -p none --scene stencil --stencilfunc $f,1
    done
    # The main primitive under each op (stencil cleared to 0, ref 5) and
    # each function against ref 1, colour and stencil read back.
    for op in keep zero replace incr decr invert; do
        run stencilop_$op --smooth --stencilfunc always,5 --stencilop $op,$op,$op --read front,stencil
    done
    for f in never less equal lequal greater notequal gequal always; do
        run stencilfunc_$f --smooth --stencilfunc $f,1 --stencilop keep,keep,incr --read front,stencil
    done
fi
if has visual; then
    $G --listvisuals > $OUT/visuals.txt 2>&1
    for v in 3,3,2 4,4,4 4,4,4,4 5,5,5 5,5,5,1 8,8,8 8,8,8,8 12,12,12 12,12,12,12; do
        n=`echo $v | tr , _`
        run visual_${n}_quad -p none --scene quadrants --visual $v
        run visual_${n}_tri --smooth --visual $v
        run visual_${n}_db --smooth --visual $v --db
        run visual_${n}_pbuf --smooth --visual $v --pbuffer
        tex visual_${n}_tex -p none --scene tex --visual $v --texsize 32
    done
fi
echo done
