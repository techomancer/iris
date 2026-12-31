/*
 * order [SECONDS]: does the machine keep the memory order an SGI multiprocessor promises?
 *   cc -n32 -mips4 -O2 -o order order.c
 * Two processes on two CPUs share memory and use no SYNC. On an R10000 family machine every count of violations is 0.
 *   message: one writes a value and then a flag; the other must never see the flag before the value
 *   lock:    both add to a counter under a lock taken with LL/SC and let go with a plain store; no addition may be lost
 *   ring:    one fills a ring and moves its head; the other must find each entry filled
 *   dekker:  each writes its own flag and reads the other's; at least one must see the other's (an x86 host may miss some)
 */
#include <stdio.h>
#include <stdlib.h>
#include <sys/types.h>
#include <sys/prctl.h>
#include <sys/sysmp.h>
#include <sys/wait.h>
#include <sys/time.h>
#include <signal.h>
#include <mutex.h>
#define N 512
typedef struct { volatile int v; int pad[63]; } cell;
static cell x[N], y[N], go, ready, stop, lock, head, tail;
static volatile int ring[1024], r0[N], r1[N], counter;
static long bad, seen, turns;
static double secs = 3;
static double now(void) { struct timeval t; gettimeofday(&t); return t.tv_sec + t.tv_usec * 1e-6; }
static void message(void *w)
{
    int i, r;
    if (w) { for (r = 1; !stop.v; r++) for (i = 0; i < N; i++) { x[i].v = r; y[i].v = r; } return; }
    while (!stop.v) for (i = 0; i < N; i++) { int f = y[i].v, d = x[i].v; seen++; if (d < f) bad++; }
}
static void take(void) { while (__test_and_set((unsigned long *)&lock.v, 1)) ; }
static void add(void *w)
{
    long n = 0;
    while (!stop.v) { take(); counter = counter + 1; lock.v = 0; n++; }
    if (w) r0[0] = n; else r1[0] = n;
}
static void queue(void *w)
{
    int n = 0;
    if (w) { while (!stop.v) { if (n - tail.v < 1024) { ring[n & 1023] = n; n++; head.v = n; } } return; }
    while (!stop.v) { while (n < head.v) { if (ring[n & 1023] != n) bad++; n++; seen++; tail.v = n; } }
}
static void dekker(void *w)
{
    int i, t;
    for (t = 1; !stop.v; t += 2) {
        if (w) {
            ready.v = t; while (go.v < t && !stop.v) ;
            for (i = 0; i < N; i++) { x[i].v = t; r0[i] = y[i].v; }
            ready.v = t + 1; while (go.v < t + 1 && !stop.v) ;
        } else {
            go.v = t; while (ready.v < t && !stop.v) ;
            for (i = 0; i < N; i++) { y[i].v = t; r1[i] = x[i].v; }
            while (ready.v < t + 1 && !stop.v) ;
            if (stop.v) break;
            for (i = 0; i < N; i++) { seen++; if (r0[i] < t && r1[i] < t) bad++; }
            go.v = t + 1;
        }
    }
}
static void run(char *name, void (*f)(void *))
{
    int pid; double t; stop.v = go.v = ready.v = lock.v = head.v = tail.v = 0; counter = 0; bad = seen = 0; bzero(x, sizeof x); bzero(y, sizeof y);
    if ((pid = sproc((void (*)(void *))f, PR_SALL, (void *)1)) < 0) { perror("sproc"); exit(1); }
    sysmp(MP_MUSTRUN_PID, 1, pid); sysmp(MP_MUSTRUN, 0);
    signal(SIGALRM, SIG_DFL); { int q = sproc((void (*)(void *))f, PR_SALL, (void *)0); if (q < 0) { perror("sproc"); exit(1); } sysmp(MP_MUSTRUN_PID, 0, q);
    t = now(); while (now() - t < secs) sginap(10); stop.v = 1; wait(0); wait(0); }
    if (f == add) { seen = r0[0] + r1[0]; bad = seen - counter; }
    printf("%-8s %11ld tries, %9ld violations%s\n", name, seen, bad, bad ? "" : "  - in order"); fflush(stdout);
}
int main(int c, char **v)
{
    if (c > 1) secs = atof(v[1]);
    if (sysmp(MP_NPROCS) < 2) { printf("one CPU: nothing to test\n"); return 0; }
    run("message", message); run("ring", queue); run("lock", add); run("dekker", dekker);
    return 0;
}
