#!/bin/bash
# Compare two imgsweep.sh result directories (host side):
#   test/gltest/imgsweep-compare.sh REFERENCE CANDIDATE [DIFFDIR]
# Lists each case whose readback differs, with the count of differing
# pixels and the largest channel difference; with DIFFDIR, writes
# NAME.png = reference | candidate | difference for each.
A=${1:?reference}; B=${2:?candidate}; D=$3
[ -n "$D" ] && mkdir -p "$D"
same=0; diff=0; miss=0
for f in "$A"/*_front.ppm "$A"/*_stencil.pgm "$A"/*_depth.pgm; do
    [ -f "$f" ] || continue
    n=$(basename "$f"); n=${n%.p?m}; n=${n%_front}
    g="$B/$(basename "$f")"
    if [ ! -f "$g" ]; then echo "  missing $n"; miss=$((miss+1)); continue; fi
    if cmp -s "$f" "$g"; then same=$((same+1)); continue; fi
    diff=$((diff+1))
    ae=$(compare -metric AE "$f" "$g" null: 2>&1 | cut -d' ' -f1)
    pk=$(compare -metric PAE "$f" "$g" null: 2>&1 | grep -o '(.*)' | tr -d '()')
    printf "  %-44s %7s px  peak %s\n" "$n" "$ae" "$pk"
    [ -n "$D" ] && magick "$f" "$g" \( "$f" "$g" -compose difference -composite -auto-level \) +append "$D/$n.png"
done
for g in "$B"/*_front.ppm "$B"/*_stencil.pgm; do [ -f "$g" ] || continue; [ -f "$A/$(basename "$g")" ] || echo "  only in candidate: $(basename "$g")"; done
echo "same $same, differ $diff, missing $miss"
