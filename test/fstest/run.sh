#!/bin/sh
# Guest-side filesystem, NFS and network integrity test (IRIX sh).
#
#   sh run.sh [GROUPS...]     groups: disk remount rand tree raw nfs net mixed all
#
# Needs ./fstest (cc -n32 -O2 -o fstest fstest.c), ./nettest for "net" and
# "mixed" (../net/nettest.c, with `nettest serve 15555` on the host) and
# ./dktest for "raw" (../dktest).
#   DISK_DIR   a directory on the filesystem under test
#   DISK_DEV   its block device, if "remount" may unmount it (nothing else on
#              it: keep these programs on another filesystem)
#   RAW_DISK   scsi node for dktest, whose contents it OVERWRITES
#   NFS_DIR    a directory on an NFS mount (the host share)
#   BIG        size of the large files (default 256 MB)
# After "nfs", run host.sh on the host: it checks the files the guest wrote.
# One PASS/FAIL/SKIP line per case; exit status = number of failures.
BIG=${BIG:-268435456}
GW=${GW:-192.168.0.1}
PORT=${PORT:-15555}
D=$DISK_DIR
N=$NFS_DIR
F=./fstest
fails=0

pass() { echo "PASS $*"; }
fail() { echo "FAIL $*"; fails=`expr $fails + 1`; }
skip() { echo "SKIP $*"; }

# t NAME CMD... : run fstest or nettest, keep its result line
t() {
	name=$1; shift
	out=`"$@" 2>&1 | egrep '^(fstest|nettest):' | tail -1`
	res=`echo "$out" | sed 's/^[a-z]*: [A-Z]* //'`
	case "$out" in
	*": PASS"*) pass "$name: $res" ;;
	*) fail "$name: ${res:-no output}" ;;
	esac
}

g_disk() {
	[ -n "$D" ] || { skip "disk (DISK_DIR unset)"; return; }
	t "buffered write"         $F write  $D/big $BIG 1 1048576
	t "buffered read"          $F check  $D/big $BIG 1 1048576
	t "direct read 64K"        $F dcheck $D/big $BIG 1 65536
	t "direct read 4M"         $F dcheck $D/big $BIG 1 4194304
	t "direct write 4M"        $F dwrite $D/big2 $BIG 2 4194304
	t "direct read back"       $F dcheck $D/big2 $BIG 2 1048576
	t "direct write 4K"        $F dwrite $D/dsmall 8388608 3 4096
	t "direct read 4K"         $F dcheck $D/dsmall 8388608 3 4096
	t "odd size, odd blocks"   $F write  $D/odd 10000001 4 5003
	t "odd size read"          $F check  $D/odd 10000001 4 7001
	t "mmap read"              $F mcheck $D/odd 10000001 4
	cp $D/big $D/bigcopy
	t "cp of a large file"     $F dcheck $D/bigcopy $BIG 1 1048576
	rm -f $D/bigcopy
}

# Everything again from the disk itself, after an unmount.
g_remount() {
	[ -n "$DISK_DEV" ] || { skip "remount (DISK_DEV unset)"; return; }
	mnt=`df $DISK_DEV | tail -1 | sed 's/.* //'`
	t "tree before remount"    $F tree $D/keep 500 9
	sync
	if umount $mnt && mount $DISK_DEV $mnt; then
		pass "umount and mount"
	else
		fail "umount and mount"
		return
	fi
	t "tree after remount"     $F treecheck $D/keep 500 9
	[ -f $D/big2 ] && t "large file after remount" $F check $D/big2 $BIG 2 1048576
	t "remove the tree"        $F treerm $D/keep 500 9
	umount $mnt
	if xfs_check $DISK_DEV > /tmp/fst.check 2>&1 && [ ! -s /tmp/fst.check ]; then
		pass "xfs_check"
	else
		fail "xfs_check: `head -3 /tmp/fst.check | tr '\n' ' '`"
	fi
	mount $DISK_DEV $mnt
}

g_rand() {
	[ -n "$D" ] || { skip "rand (DISK_DIR unset)"; return; }
	t "random I/O 32M"         $F rand $D/rand 33554432 5 3000
}

g_tree() {
	[ -n "$D" ] || { skip "tree (DISK_DIR unset)"; return; }
	t "make 1000 files"        $F tree $D/tree 1000 6
	t "check 1000 files"       $F treecheck $D/tree 1000 6
	( cd $D && tar cf - tree ) | ( mkdir -p $D/untar && cd $D/untar && tar xf - )
	t "tar pipe copy"          $F treecheck $D/untar/tree 1000 6
	t "remove"                 $F treerm $D/tree 1000 6
	rm -rf $D/untar
}

g_raw() {
	[ -n "$RAW_DISK" ] || { skip "raw (RAW_DISK unset)"; return; }
	for args in "-a" "-s 0 8192" "-R 300"; do
		./dktest -d $RAW_DISK $args > /tmp/fst.dk 2>&1
		rc=$?
		if [ $rc = 0 ] && egrep -i 'mismatch|fail|error' /tmp/fst.dk | egrep -vi '(^|[^0-9])0 (error|fail|mismatch)|(error|fail|mismatch)[a-z]*: *0' > /tmp/fst.dke; then
			rc=1
		fi
		if [ $rc = 0 ]; then
			pass "dktest $args"
		else
			fail "dktest $args: `head -2 /tmp/fst.dke | tr '\n' ' '`"
		fi
	done
}

# The files stay for host.sh; the ones it made are checked if they are there.
g_nfs() {
	[ -n "$N" ] || { skip "nfs (NFS_DIR unset)"; return; }
	t "nfs write 32M"          $F write $N/guest.big 33554432 11 65536
	t "nfs read 32M"           $F check $N/guest.big 33554432 11 65536
	t "nfs odd write"          $F write $N/guest.odd 3000001 12 5003
	t "nfs random I/O"         $F rand  $N/guest.rand 4194304 13 400
	rm -rf $N/guest.tree
	t "nfs tree"               $F tree  $N/guest.tree 200 14
	if mkdir $N/guest.tree 2>&1 | grep 'exists' > /dev/null; then
		pass "nfs mkdir of an existing directory says so"
	else
		fail "nfs mkdir of an existing directory: `mkdir $N/guest.tree 2>&1`"
	fi
	t "nfs treecheck"          $F treecheck $N/guest.tree 200 14
	if [ -f $N/host.big ]; then
		t "nfs read of a host file" $F check $N/host.big 67108864 21 32768
		t "nfs read of a host tree" $F treecheck $N/host.tree 200 22
		if [ -n "$D" ]; then
			cp $N/host.big $D/fromhost
			t "host file copied to disk" $F dcheck $D/fromhost 67108864 21 1048576
			cp $D/fromhost $N/guest.back
			rm -f $D/fromhost
		fi
	else
		skip "host files (run host.sh prepare first)"
	fi
}

g_net() {
	[ -x ./nettest ] || { skip "net (no ./nettest)"; return; }
	t "tcp sink 32M"           ./nettest sink   $GW $PORT 33554432
	t "tcp source 32M"         ./nettest source $GW $PORT 33554432
	t "tcp echo 8M"            ./nettest echo   $GW $PORT 8388608
	for size in 8 18 19 46 47 511 512 513 1024 1471 1472 1473; do
		t "udp 100x$size"  ./nettest udp $GW $PORT 100 $size
	done
	t "udp 50x8192"            ./nettest udp $GW $PORT 50 8192
	t "udp 20x60000"           ./nettest udp $GW $PORT 20 60000
}

# Disk, NFS and TCP at once.
g_mixed() {
	[ -n "$D" ] && [ -n "$N" ] || { skip "mixed (DISK_DIR or NFS_DIR unset)"; return; }
	$F dwrite $D/mix1 134217728 31 1048576 > /tmp/fst.m1 2>&1 &
	$F rand $D/mix2 16777216 32 2000 > /tmp/fst.m2 2>&1 &
	$F write $N/guest.mix 16777216 33 32768 > /tmp/fst.m3 2>&1 &
	./nettest sink $GW $PORT 16777216 > /tmp/fst.m4 2>&1 &
	./nettest source $GW $PORT 16777216 > /tmp/fst.m5 2>&1 &
	wait
	for i in 1 2 3 4 5; do
		t "mixed job $i"   cat /tmp/fst.m$i
	done
	t "mixed: disk file"       $F dcheck $D/mix1 134217728 31 1048576
	t "mixed: nfs file"        $F check $N/guest.mix 16777216 33 32768
}

groups=${*:-all}
[ "$groups" = all ] && groups="disk rand tree remount raw nfs net mixed"
for g in $groups; do
	g_$g
done
echo "$fails failure(s)"
exit $fails
