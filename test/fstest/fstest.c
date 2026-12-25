/*
 * fstest - filesystem data integrity and throughput, from either end.
 *
 * One program for the guest (IRIX 5.3/6.5, MIPSpro cc) and the host (Linux,
 * macOS): plain C89 and POSIX files, so a file written by the guest over NFS
 * can be checked on the host and the other way round.
 *     cc -n32 -O2 -o fstest fstest.c          (IRIX)
 *     gcc -O2 -o fstest fstest.c              (Linux/macOS)
 *
 *     fstest write FILE BYTES SEED [BLK]    write FILE in BLK pieces, fsync
 *     fstest check FILE BYTES SEED [BLK]    read it back and verify
 *     fstest dwrite|dcheck ...              the same with direct I/O (IRIX):
 *                                           no buffer cache, and the buffer
 *                                           moves by the smallest alignment
 *                                           the filesystem takes
 *     fstest mcheck FILE BYTES SEED         verify through mmap
 *     fstest rand FILE BYTES SEED OPS       OPS random overwrites and reads,
 *                                           any offset, 1 byte to 128 KB, then
 *                                           a full verify
 *     fstest tree DIR FILES SEED            FILES small files (0 to 40000
 *                                           bytes), a third renamed, a fifth
 *                                           truncated
 *     fstest treecheck DIR FILES SEED       verify what `tree` left
 *     fstest treerm DIR FILES SEED          remove it
 *
 * Data: the big-endian word at offset o is mix(seed, o / 4), so data from
 * another file, another offset or an earlier run is told from the right data,
 * and an error names the offset. Sizes are below 2 GB.
 *
 * One result line per run:
 *     fstest: PASS <mode> <bytes> bytes <ms> ms <KB/s> KB/s
 *     fstest: FAIL <mode> <reason>
 * Exit status 0 on PASS, 1 on FAIL, 2 on usage.
 */
#include <sys/types.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/mman.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define MAXBLK (4 * 1024 * 1024)
#define RANDMAX (128 * 1024)

typedef unsigned int u32;

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
#define TO_BE(w) __builtin_bswap32(w)
#else
#define TO_BE(w) (w)			/* IRIX */
#endif

static const char *mode = "";
static char *iobuf;			/* page aligned, MAXBLK + one page */

static long
now_ms(void)
{
	static long base;
	struct timeval tv;

	gettimeofday(&tv, (void *)0);
	if (base == 0)
		base = (long)tv.tv_sec;
	return ((long)tv.tv_sec - base) * 1000L + (long)tv.tv_usec / 1000L;
}

static void
fail(const char *what, const char *name, long n)
{
	int e = errno;

	printf("fstest: FAIL %s %s: %s at %ld (errno %d %s)\n", mode, name, what, n, e, strerror(e));
	exit(1);
}

static void
pass(double bytes, long ms)
{
	if (ms < 1)
		ms = 1;
	printf("fstest: PASS %s %.0f bytes %ld ms %.0f KB/s\n", mode, bytes, ms, bytes / 1.024 / ms);
	exit(0);
}

static u32
mix(u32 seed, u32 n)
{
	u32 x = n * 0x9e3779b1U + seed * 0x85ebca6bU + 0x27d4eb2fU;

	x ^= x >> 15;
	x *= 0x2c1b3c6dU;
	x ^= x >> 12;
	return x;
}

static int
byte_at(u32 seed, long off)
{
	return (int)(mix(seed, (u32)(off >> 2)) >> (24 - 8 * (int)(off & 3))) & 0xff;
}

static void
fill(char *p, u32 seed, long off, long n)
{
	while (n > 0 && (off & 3)) {
		*p++ = (char)byte_at(seed, off++);
		n--;
	}
	while (n >= 4) {
		u32 w = mix(seed, (u32)(off >> 2));
		p[0] = (char)(w >> 24);
		p[1] = (char)(w >> 16);
		p[2] = (char)(w >> 8);
		p[3] = (char)w;
		p += 4;
		off += 4;
		n -= 4;
	}
	while (n-- > 0)
		*p++ = (char)byte_at(seed, off++);
}

/* Report the first wrong byte and how far the damage runs. */
static void
verify(const char *p, u32 seed, long off, long n, const char *name)
{
	long i = 0, bad = 0, first = -1, last = 0;

	/* Whole words first, or the guest's CPU, not its disk, sets the pace. */
	if (((off | (long)(p - iobuf)) & 3) == 0) {
		for (; i + 4 <= n; i += 4) {
			u32 w = mix(seed, (u32)((off + i) >> 2));
			if (*(const u32 *)(p + i) != TO_BE(w))
				break;
		}
	}
	for (; i < n; i++) {
		if ((p[i] & 0xff) != byte_at(seed, off + i)) {
			if (first < 0)
				first = i;
			last = i;
			bad++;
		}
	}
	if (bad) {
		printf("fstest: FAIL %s %s: %ld wrong bytes in %ld..%ld, first is %02x not %02x (read of %ld at %ld)\n",
		    mode, name, bad, off + first, off + last,
		    p[first] & 0xff, byte_at(seed, off + first), n, off);
		exit(1);
	}
}

static long
xwrite(int fd, const char *p, long n)
{
	long done = 0;
	int r;

	while (done < n) {
		r = write(fd, p + done, n - done);
		if (r < 0 && errno == EINTR)
			continue;
		if (r <= 0)
			break;
		done += r;
	}
	return done;
}

static long
xread(int fd, char *p, long n)
{
	long done = 0;
	int r;

	while (done < n) {
		r = read(fd, p + done, n - done);
		if (r < 0 && errno == EINTR)
			continue;
		if (r <= 0)
			break;
		done += r;
	}
	return done;
}

static void
seqio(const char *name, long bytes, u32 seed, long blk, int writing, int direct)
{
	long off, n, t0, slide = 0, step = 0, minio = 1;
	int fd, flags = writing ? O_RDWR | O_CREAT | O_TRUNC : O_RDONLY;
	struct stat st;

#ifdef O_DIRECT
	if (direct)
		flags |= O_DIRECT;
#endif
	if ((fd = open(name, flags, 0644)) < 0)
		fail("open", name, 0L);
#ifdef F_DIOINFO
	if (direct) {
		struct dioattr da;
		if (fcntl(fd, F_DIOINFO, &da) < 0)
			fail("F_DIOINFO", name, 0L);
		step = da.d_mem;
		minio = da.d_miniosz;
		if (blk > (long)da.d_maxiosz)
			blk = da.d_maxiosz;
	}
#else
	if (direct)
		minio = 4096;
#endif
	blk -= blk % minio;
	bytes -= bytes % minio;
	if (blk <= 0)
		blk = minio;
	if (!writing) {
		if (fstat(fd, &st) < 0 || (long)st.st_size != bytes)
			fail("wrong size", name, (long)st.st_size);
	}
	t0 = now_ms();
	for (off = 0; off < bytes; off += n) {
		n = bytes - off > blk ? blk : bytes - off;
		if (writing) {
			fill(iobuf + slide, seed, off, n);
			if (xwrite(fd, iobuf + slide, n) != n)
				fail("write", name, off);
		} else {
			memset(iobuf + slide, 0x5a, n);
			if (xread(fd, iobuf + slide, n) != n)
				fail("read", name, off);
			verify(iobuf + slide, seed, off, n, name);
		}
		slide = step ? (slide + step) % 4096 : 0;
	}
	if (writing && fsync(fd) < 0)
		fail("fsync", name, bytes);
	if (close(fd) < 0)
		fail("close", name, bytes);
	pass((double)bytes, now_ms() - t0);
}

static void
mcheck(const char *name, long bytes, u32 seed)
{
	char *p;
	long t0 = now_ms();
	int fd = open(name, O_RDONLY);

	if (fd < 0)
		fail("open", name, 0L);
	p = (char *)mmap((void *)0, bytes, PROT_READ, MAP_SHARED, fd, 0);
	if (p == (char *)-1)
		fail("mmap", name, bytes);
	verify(p, seed, 0L, bytes, name);
	pass((double)bytes, now_ms() - t0);
}

static u32 rstate;

static u32
rnd(void)
{
	rstate = rstate * 1103515245U + 12345U;
	return (rstate >> 8) & 0xffffff;
}

/* A shadow byte per 512-byte cell holds how often the cell was rewritten;
 * its data then comes from seed + count. A write may start and end anywhere:
 * the bytes it leaves alone in its first and last cell are rewritten too,
 * read back from the file first, as a program editing a file does. */
static void
randio(const char *name, long bytes, u32 seed, long ops)
{
	long cells = bytes / 512, c, i, k, off, n, t0;
	unsigned char *gen;
	double moved = 0;
	int fd;

	bytes = cells * 512;
	if ((gen = (unsigned char *)calloc(cells, 1)) == 0)
		fail("no memory", name, cells);
	if ((fd = open(name, O_RDWR | O_CREAT | O_TRUNC, 0644)) < 0)
		fail("open", name, 0L);
	rstate = seed;
	for (off = 0; off < bytes; off += n) {
		n = bytes - off > 65536 ? 65536 : bytes - off;
		fill(iobuf, seed, off, n);
		if (xwrite(fd, iobuf, n) != n)
			fail("write", name, off);
	}
	t0 = now_ms();
	for (i = 0; i < ops; i++) {
		if (rnd() & 1) {
			/* whole cells, written with one call at a cell offset */
			c = (long)(rnd() % cells);
			k = 1 + rnd() % (RANDMAX / 512);
			if (rnd() & 3)
				k = 1 + k % 8;
			if (c + k > cells)
				k = cells - c;
			for (n = 0; n < k; n++) {
				gen[c + n]++;
				fill(iobuf + n * 512, seed + gen[c + n], (c + n) * 512, 512L);
			}
			/* split at a random byte: two unaligned writes */
			n = rnd() % (k * 512);
			if (lseek(fd, c * 512, SEEK_SET) < 0 || xwrite(fd, iobuf, n) != n ||
			    xwrite(fd, iobuf + n, k * 512 - n) != k * 512 - n)
				fail("random write", name, c * 512);
			moved += k * 512;
		} else {
			off = (long)((((double)rnd() * 256.0) + (rnd() & 255)) / 4294967296.0 * bytes);
			n = 1 + rnd() % RANDMAX;
			if (off + n > bytes)
				n = bytes - off;
			if (lseek(fd, off, SEEK_SET) < 0 || xread(fd, iobuf, n) != n)
				fail("random read", name, off);
			for (k = 0; k < n; k += c) {
				c = 512 - (off + k) % 512;
				if (c > n - k)
					c = n - k;
				verify(iobuf + k, seed + gen[(off + k) / 512], off + k, c, name);
			}
			moved += n;
		}
		if (i % 64 == 63 && fsync(fd) < 0)
			fail("fsync", name, i);
	}
	i = now_ms() - t0;
	close(fd);
	if ((fd = open(name, O_RDONLY)) < 0)
		fail("reopen", name, 0L);
	for (off = 0; off < bytes; off += 512) {
		if (off % 65536 == 0) {
			n = bytes - off > 65536 ? 65536 : bytes - off;
			if (xread(fd, iobuf, n) != n)
				fail("final read", name, off);
		}
		verify(iobuf + off % 65536, seed + gen[off / 512], off, 512L, name);
	}
	pass(moved, i);
}

/* what: 0 make, 1 check, 2 remove */
static void
tree(const char *dir, long files, u32 seed, int what)
{
	char name[1024], tmp[1024];
	long i, n, t0 = now_ms();
	double total = 0;
	int fd;

	if (strlen(dir) > 900)
		fail("name too long", dir, 0L);
	if (what == 0 && mkdir(dir, 0755) < 0 && errno != EEXIST)
		fail("mkdir", dir, 0L);
	for (i = 0; i < files; i++) {
		if (i % 100 == 0) {
			sprintf(name, "%s/d%ld", dir, i / 100);
			if (what == 0 && mkdir(name, 0755) < 0 && errno != EEXIST)
				fail("mkdir", name, i);
		}
		sprintf(name, "%s/d%ld/f%ld", dir, i / 100, i);
		n = (long)(mix(seed, (u32)i) % 40001U);
		if (what == 0) {
			sprintf(tmp, "%s/d%ld/t%ld", dir, i / 100, i);
			if ((fd = open(i % 3 ? name : tmp, O_RDWR | O_CREAT | O_TRUNC, 0644)) < 0)
				fail("create", name, i);
			fill(iobuf, seed + (u32)i, 0L, n);
			if (xwrite(fd, iobuf, n) != n)
				fail("write", name, i);
			if (i % 5 == 0 && ftruncate(fd, n / 2) < 0)
				fail("ftruncate", name, i);
			if (close(fd) < 0)
				fail("close", name, i);
			if (i % 3 == 0 && rename(tmp, name) < 0)
				fail("rename", name, i);
		} else if (what == 1) {
			if (i % 5 == 0)
				n /= 2;
			if ((fd = open(name, O_RDONLY)) < 0)
				fail("open", name, i);
			if (xread(fd, iobuf, 40002L) != n)
				fail("wrong length", name, i);
			verify(iobuf, seed + (u32)i, 0L, n, name);
			close(fd);
		} else {
			if (unlink(name) < 0)
				fail("unlink", name, i);
			if (i % 100 == 99 || i == files - 1) {
				sprintf(name, "%s/d%ld", dir, i / 100);
				if (rmdir(name) < 0)
					fail("rmdir", name, i);
			}
		}
		total += n;
	}
	if (what == 2 && rmdir(dir) < 0)
		fail("rmdir", dir, 0L);
	if (what == 0)
		sync();
	pass(total, now_ms() - t0);
}

int
main(int argc, char **argv)
{
	const char *name;
	long n, extra;
	u32 seed;
	char *raw;

	if (argc < 5) {
		fprintf(stderr, "usage: fstest write|check|dwrite|dcheck FILE BYTES SEED [BLK]\n"
		    "       fstest mcheck FILE BYTES SEED\n"
		    "       fstest rand FILE BYTES SEED OPS\n"
		    "       fstest tree|treecheck|treerm DIR FILES SEED\n");
		return 2;
	}
	mode = argv[1];
	name = argv[2];
	n = atol(argv[3]);
	seed = (u32)atol(argv[4]);
	extra = argc > 5 ? atol(argv[5]) : 65536;
	if (n <= 0 || extra <= 0) {
		fprintf(stderr, "fstest: sizes and counts must be positive\n");
		return 2;
	}
	if ((raw = (char *)malloc(MAXBLK + 3 * 4096)) == 0)
		fail("no memory", name, 0L);
	iobuf = raw + (4096 - (unsigned long)raw % 4096);
	if (strcmp(mode, "rand") == 0)
		randio(name, n, seed, extra);
	if (extra > MAXBLK)
		extra = MAXBLK;
	if (strcmp(mode, "write") == 0)
		seqio(name, n, seed, extra, 1, 0);
	if (strcmp(mode, "check") == 0)
		seqio(name, n, seed, extra, 0, 0);
	if (strcmp(mode, "dwrite") == 0)
		seqio(name, n, seed, extra, 1, 1);
	if (strcmp(mode, "dcheck") == 0)
		seqio(name, n, seed, extra, 0, 1);
	if (strcmp(mode, "mcheck") == 0)
		mcheck(name, n, seed);
	if (strcmp(mode, "tree") == 0)
		tree(name, n, seed, 0);
	if (strcmp(mode, "treecheck") == 0)
		tree(name, n, seed, 1);
	if (strcmp(mode, "treerm") == 0)
		tree(name, n, seed, 2);
	fprintf(stderr, "fstest: unknown mode %s\n", mode);
	return 2;
}
