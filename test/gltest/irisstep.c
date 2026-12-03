/* irisstep: one IRIS GL call family a step, to see which GE tokens the
 * library sends for it and what it reads back (IRIX 4.0.5 onwards; plain
 * IRIS GL, no OpenGL). Run under `gr2 trace` and split the trace at the
 * markers.
 *
 *   irisstep [STEP...]     (no steps: all of them, in this order)
 *
 * Before each step the program sends cmov2i(7777, n) (n = the step's
 * number, from 1): two V3 cmov words 7777.0 = 0x45F30800 and n as a float,
 * then finish(). Each step prints what the library returned, so a wrong
 * readback shows up on stdout as well as in the trace.
 */
#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <gl/gl.h>
#include <gl/device.h>

static int nstep;

static void marker(const char *name)
{
    nstep++;
    cmov2i(7777, nstep);
    finish();
    printf("%2d %s\n", nstep, name);
    fflush(stdout);
}

static void s_getcpos(void)
{
    Screencoord x, y;
    cmov2i(33, 44);
    getcpos(&x, &y);
    printf("   getcpos (33, 44) -> (%d, %d)\n", x, y);
}

static void s_getmatrix(void)
{
    Matrix m;
    int i;
    pushmatrix();
    translate(10.0, 20.0, 30.0);
    scale(2.0, 3.0, 4.0);
    getmatrix(m);
    printf("   getmatrix:");
    for (i = 0; i < 16; i++)
        printf(" %g", m[i / 4][i % 4]);
    printf("\n");
    popmatrix();
}

static void s_getgpos(void)
{
    Coord x, y, z, w;
    move(1.0, 2.0, 3.0);
    getgpos(&x, &y, &z, &w);
    printf("   getgpos (1 2 3) -> %g %g %g %g\n", x, y, z, w);
}

static void s_color(void)
{
    color(5);
    printf("   getcolor 5 -> %ld\n", (long) getcolor());
    cpack(0x00336699);
    printf("   cpack -> getcolor %#lx\n", (unsigned long) getcolor());
}

static void s_writemask(void)
{
    writemask(0x0f);
    printf("   getwritemask 0x0f -> %#lx\n", (unsigned long) getwritemask());
    writemask(0xfff);
}

static void s_rectf(void)
{
    color(RED);
    rectfi(10, 10, 60, 40);
    color(GREEN);
    rectf(70.0, 10.0, 120.0, 40.0);
}

static void s_poly(void)
{
    static float v[4][2] = { {130, 10}, {180, 10}, {180, 40}, {130, 40} };
    int i;
    color(BLUE);
    bgnpolygon();
    for (i = 0; i < 4; i++)
        v2f(v[i]);
    endpolygon();
}

static void s_lines(void)
{
    color(YELLOW);
    move2i(10, 50);
    draw2i(180, 50);
    bgnline();
    { float a[2] = {10, 55}, b[2] = {180, 70}; v2f(a); v2f(b); }
    endline();
}

static void s_charstr(void)
{
    color(WHITE);
    cmov2i(10, 80);
    charstr("Hello 4.0.5");
    printf("   strwidth -> %ld, getheight -> %ld\n", (long) strwidth("Hello 4.0.5"), (long) getheight());
}

static void s_readpixels(void)
{
    Colorindex buf[8];
    int i, n;
    color(3);
    rectfi(0, 0, 7, 3);
    cmov2i(0, 0);
    n = readpixels(8, buf);
    printf("   readpixels %d:", n);
    for (i = 0; i < 8; i++)
        printf(" %d", buf[i]);
    printf("\n");
}

static void s_lrectread(void)
{
    unsigned long buf[4];
    long n;
    n = lrectread(0, 0, 3, 0, buf);
    printf("   lrectread %ld: %#lx %#lx %#lx %#lx\n", n, buf[0], buf[1], buf[2], buf[3]);
}

static void s_fullscrn(void)
{
    fullscrn();
    color(RED);
    rectfi(0, 0, 20, 20);
    endfullscrn();
}

static void s_pupdraw(void)
{
    drawmode(PUPDRAW);
    color(1);
    rectfi(10, 90, 60, 120);
    color(0);
    rectfi(10, 90, 60, 120);
    drawmode(NORMALDRAW);
}

static void s_overdraw(void)
{
    drawmode(OVERDRAW);
    color(1);
    rectfi(70, 90, 120, 120);
    color(0);
    rectfi(70, 90, 120, 120);
    drawmode(NORMALDRAW);
}

static void s_clear(void)
{
    color(BLACK);
    clear();
}

static void s_ortho(void)
{
    ortho2(-0.5, 199.5, -0.5, 149.5);
    viewport(0, 199, 0, 149);
}

static struct { const char *name; void (*fn)(void); } steps[] = {
    { "clear", s_clear },
    { "ortho", s_ortho },
    { "getcpos", s_getcpos },
    { "getmatrix", s_getmatrix },
    { "getgpos", s_getgpos },
    { "color", s_color },
    { "writemask", s_writemask },
    { "rectf", s_rectf },
    { "poly", s_poly },
    { "lines", s_lines },
    { "charstr", s_charstr },
    { "readpixels", s_readpixels },
    { "lrectread", s_lrectread },
    { "fullscrn", s_fullscrn },
    { "pupdraw", s_pupdraw },
    { "overdraw", s_overdraw },
};
#define NSTEPS (sizeof(steps) / sizeof(steps[0]))

int main(int argc, char **argv)
{
    int i, j;
    prefposition(100, 299, 100, 249);
    foreground();
    winopen("irisstep");
    s_ortho();
    color(BLACK);
    clear();
    if (argc < 2) {
        for (i = 0; i < NSTEPS; i++) {
            marker(steps[i].name);
            steps[i].fn();
        }
    } else {
        for (j = 1; j < argc; j++) {
            for (i = 0; i < NSTEPS && strcmp(steps[i].name, argv[j]); i++)
                ;
            if (i == NSTEPS) {
                fprintf(stderr, "irisstep: no step %s\n", argv[j]);
                return 2;
            }
            marker(steps[i].name);
            steps[i].fn();
        }
    }
    marker("end");
    sleep(getenv("IRISSTEP_HOLD") ? atoi(getenv("IRISSTEP_HOLD")) : 2);
    return 0;
}
