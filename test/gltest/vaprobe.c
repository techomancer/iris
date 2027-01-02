/*
 * vaprobe: sends glDrawArrays with many combinations of arrays, each after a
 * marker colour (0.125, 0.25, 0.5, id/256), so a recording of the command
 * stream can be cut up by case. Nothing is checked.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <GL/gl.h>
#include <GL/glx.h>

#define N 80
static GLfloat vf[N * 4], cf[N * 4], nf[N * 3], tf[N * 4];
static GLdouble vd[N * 4], cd[N * 4], nd[N * 3], td[N * 4];
static GLshort vs[N * 4], ns[N * 3], ts[N * 4], cs[N * 4];
static GLint vi_[N * 4], ni[N * 3], ti[N * 4], ci[N * 4];
static GLubyte cub[N * 4];
static GLbyte nb[N * 3], cb[N * 4];
static GLushort cus[N * 4];
static GLuint cui[N * 4];
static GLboolean ef[N];
static GLfloat inter[N * 12];
static struct { GLfloat v[2]; GLfloat pad[2]; } strided[N];

static void mark(int id)
{
    glColor4f(0.125f, 0.25f, 0.5f, id / 256.0f);
}

static void off(void)
{
    glDisableClientState(GL_VERTEX_ARRAY);
    glDisableClientState(GL_COLOR_ARRAY);
    glDisableClientState(GL_NORMAL_ARRAY);
    glDisableClientState(GL_TEXTURE_COORD_ARRAY);
    glDisableClientState(GL_EDGE_FLAG_ARRAY);
    glDisableClientState(GL_INDEX_ARRAY);
}

#define V(size, type, p) (glEnableClientState(GL_VERTEX_ARRAY), glVertexPointer(size, type, 0, p))
#define C(size, type, p) (glEnableClientState(GL_COLOR_ARRAY), glColorPointer(size, type, 0, p))
#define NR(type, p) (glEnableClientState(GL_NORMAL_ARRAY), glNormalPointer(type, 0, p))
#define T(size, type, p) (glEnableClientState(GL_TEXTURE_COORD_ARRAY), glTexCoordPointer(size, type, 0, p))
#define DRAW(id, mode, first, n) (mark(id), glDrawArrays(mode, first, n), glFinish(), off())

int main(void)
{
    static int attr[] = { GLX_RGBA, GLX_DOUBLEBUFFER, GLX_RED_SIZE, 8, GLX_GREEN_SIZE, 8, GLX_BLUE_SIZE, 8, None };
    Display *dpy = XOpenDisplay(NULL);
    XVisualInfo *vi;
    XSetWindowAttributes swa;
    Window win;
    GLXContext ctx;
    int i, k;

    if (dpy == NULL) return 200;
    vi = glXChooseVisual(dpy, DefaultScreen(dpy), attr);
    if (vi == NULL) return 201;
    swa.colormap = XCreateColormap(dpy, RootWindow(dpy, vi->screen), vi->visual, AllocNone);
    swa.border_pixel = 0;
    swa.override_redirect = True;
    win = XCreateWindow(dpy, RootWindow(dpy, vi->screen), 400, 300, 256, 256, 0, vi->depth, InputOutput, vi->visual,
                        CWColormap | CWBorderPixel | CWOverrideRedirect, &swa);
    XMapRaised(dpy, win);
    XSync(dpy, False);
    sleep(2);
    ctx = glXCreateContext(dpy, vi, NULL, True);
    if (ctx == NULL || !glXMakeCurrent(dpy, win, ctx)) return 202;
    glViewport(0, 0, 256, 256);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glOrtho(0, 256, 0, 256, -1000, 1000);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();

    for (i = 0; i < N; i++) {
        for (k = 0; k < 4; k++) {
            vf[4 * i + k] = (float)(10 * (k + 1) + i);             /* 10+i, 20+i, 30+i, 40+i */
            vd[4 * i + k] = vf[4 * i + k];
            vs[4 * i + k] = (GLshort)vf[4 * i + k];
            vi_[4 * i + k] = (GLint)vf[4 * i + k];
            cf[4 * i + k] = (float)(k + 1) / 8.0f + i / 1024.0f;   /* 0.125.., 0.25.., 0.375.., 0.5.. */
            cd[4 * i + k] = cf[4 * i + k];
            cub[4 * i + k] = (GLubyte)(0x10 * (k + 1) + i);
            cb[4 * i + k] = (GLbyte)(0x10 * (k + 1) + i);
            cus[4 * i + k] = (GLushort)(0x1000 * (k + 1) + i);
            cs[4 * i + k] = (GLshort)(0x1000 * (k + 1) + i);
            cui[4 * i + k] = (GLuint)(0x10000000 * (k + 1) + i);
            ci[4 * i + k] = (GLint)(0x10000000 * (k + 1) + i);
            tf[4 * i + k] = (float)(1000 * (k + 1) + i);           /* 1000+i, 2000+i, ... */
            td[4 * i + k] = tf[4 * i + k];
            ts[4 * i + k] = (GLshort)tf[4 * i + k];
            ti[4 * i + k] = (GLint)tf[4 * i + k];
        }
        for (k = 0; k < 3; k++) {
            nf[3 * i + k] = (float)(100 * (k + 1) + i);            /* 100+i, 200+i, 300+i */
            nd[3 * i + k] = nf[3 * i + k];
            nb[3 * i + k] = (GLbyte)(0x20 * (k + 1) + i);
            ns[3 * i + k] = (GLshort)(0x2000 * (k + 1) + i);
            ni[3 * i + k] = (GLint)(0x20000000 * (k + 1) + i);
        }
        ef[i] = (GLboolean)(i & 1);
        strided[i].v[0] = 10.0f + i; strided[i].v[1] = 20.0f + i; strided[i].pad[0] = strided[i].pad[1] = 7777.0f;
        /* T2F_C4F_N3F_V3F */
        inter[12 * i + 0] = 1000.0f + i; inter[12 * i + 1] = 2000.0f + i;
        for (k = 0; k < 4; k++) inter[12 * i + 2 + k] = (float)(k + 1) / 8.0f + i / 1024.0f;
        for (k = 0; k < 3; k++) inter[12 * i + 6 + k] = (float)(100 * (k + 1) + i);
        for (k = 0; k < 3; k++) inter[12 * i + 9 + k] = (float)(10 * (k + 1) + i);
    }

    V(2, GL_FLOAT, vf); DRAW(1, GL_QUADS, 0, 4);
    V(3, GL_FLOAT, vf); DRAW(2, GL_TRIANGLES, 0, 3);
    V(4, GL_FLOAT, vf); DRAW(3, GL_TRIANGLES, 0, 3);
    C(3, GL_FLOAT, cf); V(2, GL_FLOAT, vf); DRAW(4, GL_QUADS, 0, 4);
    C(4, GL_FLOAT, cf); V(3, GL_FLOAT, vf); DRAW(5, GL_TRIANGLES, 0, 3);
    NR(GL_FLOAT, nf); V(3, GL_FLOAT, vf); DRAW(6, GL_TRIANGLES, 0, 3);
    T(2, GL_FLOAT, tf); V(3, GL_FLOAT, vf); DRAW(7, GL_QUADS, 0, 4);
    T(2, GL_FLOAT, tf); C(4, GL_FLOAT, cf); NR(GL_FLOAT, nf); V(3, GL_FLOAT, vf); DRAW(8, GL_QUADS, 0, 4);
    C(4, GL_UNSIGNED_BYTE, cub); V(2, GL_FLOAT, vf); DRAW(9, GL_QUADS, 0, 4);
    C(3, GL_UNSIGNED_BYTE, cub); V(3, GL_FLOAT, vf); DRAW(10, GL_TRIANGLES, 0, 3);
    V(2, GL_SHORT, vs); DRAW(11, GL_QUADS, 0, 4);
    V(3, GL_SHORT, vs); DRAW(12, GL_TRIANGLES, 0, 3);
    V(2, GL_INT, vi_); DRAW(13, GL_QUADS, 0, 4);
    V(3, GL_DOUBLE, vd); DRAW(14, GL_TRIANGLES, 0, 3);
    V(2, GL_DOUBLE, vd); DRAW(15, GL_QUADS, 0, 4);
    NR(GL_BYTE, nb); V(3, GL_FLOAT, vf); DRAW(16, GL_TRIANGLES, 0, 3);
    NR(GL_SHORT, ns); V(3, GL_FLOAT, vf); DRAW(17, GL_TRIANGLES, 0, 3);
    NR(GL_INT, ni); V(3, GL_FLOAT, vf); DRAW(18, GL_TRIANGLES, 0, 3);
    NR(GL_DOUBLE, nd); V(3, GL_FLOAT, vf); DRAW(19, GL_TRIANGLES, 0, 3);
    T(1, GL_FLOAT, tf); V(2, GL_FLOAT, vf); DRAW(20, GL_QUADS, 0, 4);
    T(3, GL_FLOAT, tf); V(2, GL_FLOAT, vf); DRAW(21, GL_QUADS, 0, 4);
    T(4, GL_FLOAT, tf); V(2, GL_FLOAT, vf); DRAW(22, GL_QUADS, 0, 4);
    T(2, GL_SHORT, ts); V(2, GL_FLOAT, vf); DRAW(23, GL_QUADS, 0, 4);
    T(2, GL_INT, ti); V(2, GL_FLOAT, vf); DRAW(24, GL_QUADS, 0, 4);
    T(2, GL_DOUBLE, td); V(2, GL_FLOAT, vf); DRAW(25, GL_QUADS, 0, 4);
    C(4, GL_UNSIGNED_SHORT, cus); V(2, GL_FLOAT, vf); DRAW(26, GL_QUADS, 0, 4);
    C(4, GL_DOUBLE, cd); V(2, GL_FLOAT, vf); DRAW(27, GL_QUADS, 0, 4);
    C(3, GL_BYTE, cb); V(2, GL_FLOAT, vf); DRAW(28, GL_QUADS, 0, 4);
    C(4, GL_INT, ci); V(2, GL_FLOAT, vf); DRAW(29, GL_QUADS, 0, 4);
    C(4, GL_UNSIGNED_INT, cui); V(2, GL_FLOAT, vf); DRAW(30, GL_QUADS, 0, 4);
    C(4, GL_SHORT, cs); V(2, GL_FLOAT, vf); DRAW(31, GL_QUADS, 0, 4);
    C(3, GL_FLOAT, cf); V(2, GL_FLOAT, vf); DRAW(32, GL_QUADS, 0, 40);
    NR(GL_FLOAT, nf); C(3, GL_FLOAT, cf); V(2, GL_FLOAT, vf); DRAW(33, GL_QUADS, 0, 4);
    NR(GL_FLOAT, nf); C(3, GL_FLOAT, cf); V(2, GL_FLOAT, vf); DRAW(34, GL_QUADS, 0, 40);
    T(2, GL_FLOAT, tf); NR(GL_FLOAT, nf); C(3, GL_FLOAT, cf); V(2, GL_FLOAT, vf); DRAW(35, GL_QUADS, 0, 40);
    V(2, GL_FLOAT, vf); DRAW(36, GL_QUADS, 0, 32);
    V(2, GL_FLOAT, vf); DRAW(37, GL_POINTS, 0, 33);
    V(2, GL_FLOAT, vf); DRAW(38, GL_QUADS, 0, 64);
    V(2, GL_FLOAT, vf); DRAW(39, GL_QUADS, 8, 4);
    glEnableClientState(GL_EDGE_FLAG_ARRAY); glEdgeFlagPointer(0, ef); V(2, GL_FLOAT, vf); DRAW(40, GL_QUADS, 0, 4);
    glEnableClientState(GL_INDEX_ARRAY); glIndexPointer(GL_FLOAT, 0, cf); V(2, GL_FLOAT, vf); DRAW(41, GL_QUADS, 0, 4);
    glInterleavedArrays(GL_T2F_C4F_N3F_V3F, 0, inter); DRAW(42, GL_QUADS, 0, 4);
    glEnableClientState(GL_VERTEX_ARRAY); glVertexPointer(2, GL_FLOAT, sizeof strided[0], strided); DRAW(43, GL_QUADS, 0, 4);
    V(2, GL_FLOAT, vf); DRAW(44, GL_LINE_STRIP, 0, 5);
    V(2, GL_FLOAT, vf); DRAW(45, GL_POLYGON, 0, 5);
    C(3, GL_FLOAT, cf); V(2, GL_FLOAT, vf); DRAW(46, GL_QUADS, 0, 16);
    C(3, GL_FLOAT, cf); V(2, GL_FLOAT, vf); DRAW(47, GL_POINTS, 0, 17);
    NR(GL_FLOAT, nf); C(3, GL_FLOAT, cf); V(2, GL_FLOAT, vf); DRAW(48, GL_POINTS, 0, 11);
    mark(255);
    glFinish();
    printf("sent\n");
    return 0;
}
