#!/bin/sh
# Host side of the filesystem test, on the directory iris shares over NFS.
#   sh host.sh prepare DIR     make the files the guest reads
#   sh host.sh check DIR       check the files the guest wrote (after "nfs"
#                              and "mixed" of run.sh)
# Needs ./fstest built for the host (or FSTEST=path).
F=${FSTEST:-./fstest}
D=$2
fails=0
[ -d "$D" ] || { echo "usage: host.sh prepare|check DIR"; exit 2; }
t() {
	name=$1; shift
	out=$("$@" 2>&1 | grep '^fstest:' | tail -1)
	case "$out" in
	"fstest: PASS"*) echo "PASS host $name: ${out#fstest: PASS }" ;;
	*) echo "FAIL host $name: ${out:-no output}"; fails=$((fails+1)) ;;
	esac
}
case "$1" in
prepare)
	t "make a file"        $F write $D/host.big 67108864 21
	t "make a tree"        $F tree $D/host.tree 200 22
	;;
check)
	t "guest file"         $F check $D/guest.big 33554432 11
	t "guest odd file"     $F check $D/guest.odd 3000001 12
	t "guest tree"         $F treecheck $D/guest.tree 200 14
	[ -f $D/guest.back ] && t "round trip" $F check $D/guest.back 67108864 21
	[ -f $D/guest.mix ] && t "file written under load" $F check $D/guest.mix 16777216 33
	;;
*)	echo "usage: host.sh prepare|check DIR"; exit 2 ;;
esac
echo "$fails failure(s)"
exit $fails
