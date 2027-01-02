/*
 * arrcopy: small self-checking tests of vertex arrays, copies from the frame
 * buffer into a texture, and a texture shared by two contexts.
 * Usage: arrcopy va|ct|sh [--hold MS]
 * Output: "PASS name" or "FAIL name: detail" per check; exit = failures.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <GL/gl.h>
#include <GL/glx.h>

#define W 256
static Display *dpy;
static Window win;
static XVisualInfo *vi;
static GLXContext a, b;
static int fails = 0;

static void check(const char *name, int x, int y, int r, int g, int bl)
{
    unsigned char p[4];
    GLenum e;

    glFinish();
    glReadBuffer(GL_BACK);
    p[0] = p[1] = p[2] = p[3] = 77;
    glReadPixels(x, y, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, p);
    e = glGetError();
    if (abs(p[0] - r) <= 8 && abs(p[1] - g) <= 8 && abs(p[2] - bl) <= 8 && e == 0) printf("PASS %s\n", name);
    else {
        printf("FAIL %s: at %d,%d got %d,%d,%d want %d,%d,%d, GL error 0x%x\n", name, x, y, p[0], p[1], p[2], r, g, bl, (unsigned)e);
        fails++;
    }
    fflush(stdout);
}

static void view(void)
{
    glViewport(0, 0, W, W);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glOrtho(0, W, 0, W, -1, 1);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    glDisable(GL_DEPTH_TEST);
    glDrawBuffer(GL_BACK);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
}

static void clear(float r, float g, float bl)
{
    glClearColor(r, g, bl, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
}

static void tquad(float s, float t)
{
    glBegin(GL_QUADS);
    glTexCoord2f(0, 0); glVertex2f(64, 64);
    glTexCoord2f(s, 0); glVertex2f(192, 64);
    glTexCoord2f(s, t); glVertex2f(192, 192);
    glTexCoord2f(0, t); glVertex2f(64, 192);
    glEnd();
}

static GLuint solid_tex(int size, int r, int g, int bl)
{
    unsigned char *m = (unsigned char *)malloc(size * size * 4);
    GLuint t;
    int i;

    for (i = 0; i < size * size; i++) {
        m[4 * i] = r; m[4 * i + 1] = g; m[4 * i + 2] = bl; m[4 * i + 3] = 255;
    }
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, size, size, 0, GL_RGBA, GL_UNSIGNED_BYTE, m);
    glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_REPLACE);
    free(m);
    return t;
}

static void test_va(void)
{
    static GLfloat v[8] = { 64, 64, 192, 64, 192, 192, 64, 192 };
    static GLfloat col[12] = { 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1 };
    static GLuint idx[4] = { 0, 1, 2, 3 };
    static GLfloat many[10 * 10 * 6 * 2];
    int i, j, n = 0;

    glEnableClientState(GL_VERTEX_ARRAY);
    glVertexPointer(2, GL_FLOAT, 0, v);
    clear(0, 0, 0); glColor3f(0, 1, 0);
    glDrawArrays(GL_QUADS, 0, 4);
    check("glDrawArrays quad", 128, 128, 0, 255, 0);
    check("glDrawArrays outside", 20, 20, 0, 0, 0);
    clear(0, 0, 0); glColor3f(1, 0, 0);
    glDrawElements(GL_QUADS, 4, GL_UNSIGNED_INT, idx);
    check("glDrawElements quad", 128, 128, 255, 0, 0);
    clear(0, 0, 0);
    glEnableClientState(GL_COLOR_ARRAY);
    glColorPointer(3, GL_FLOAT, 0, col);
    glDrawArrays(GL_TRIANGLE_FAN, 0, 4);
    glDisableClientState(GL_COLOR_ARRAY);
    check("colour array", 128, 128, 0, 0, 255);
    clear(0, 0, 0); glColor3f(1, 1, 0);
    glBegin(GL_QUADS);
    for (i = 0; i < 4; i++) glArrayElement(i);
    glEnd();
    check("glArrayElement", 128, 128, 255, 255, 0);
    for (j = 0; j < 10; j++)
        for (i = 0; i < 10; i++) {
            float x0 = 64 + 12.8f * i, y0 = 64 + 12.8f * j, x1 = x0 + 12.8f, y1 = y0 + 12.8f;
            many[n++] = x0; many[n++] = y0; many[n++] = x1; many[n++] = y0; many[n++] = x1; many[n++] = y1;
            many[n++] = x0; many[n++] = y0; many[n++] = x1; many[n++] = y1; many[n++] = x0; many[n++] = y1;
        }
    glVertexPointer(2, GL_FLOAT, 0, many);
    clear(0, 0, 0); glColor3f(0, 1, 1);
    glDrawArrays(GL_TRIANGLES, 0, 600);
    check("glDrawArrays 200 triangles, middle", 128, 128, 0, 255, 255);
    check("glDrawArrays 200 triangles, corner", 70, 186, 0, 255, 255);
    glDisableClientState(GL_VERTEX_ARRAY);
}

static void test_ct(void)
{
    GLuint t;

    clear(1, 0, 0);
    glFinish();
    t = solid_tex(64, 0, 0, 255);
    glReadBuffer(GL_BACK);
    glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, 64, 64);
    clear(0, 0, 0);
    glEnable(GL_TEXTURE_2D); tquad(1, 1); glDisable(GL_TEXTURE_2D);
    check("glCopyTexSubImage2D whole 64x64", 128, 128, 255, 0, 0);

    clear(0, 1, 0);
    t = solid_tex(64, 0, 0, 255);
    glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 16, 16, 100, 100, 32, 32);
    clear(0, 0, 0);
    glEnable(GL_TEXTURE_2D); tquad(1, 1); glDisable(GL_TEXTURE_2D);
    check("glCopyTexSubImage2D part, inside", 129, 129, 0, 255, 0);
    check("glCopyTexSubImage2D part, outside", 73, 73, 0, 0, 255);

    clear(1, 1, 0);
    t = solid_tex(64, 0, 0, 255);
    glCopyTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 0, 0, 64, 64, 0);
    clear(0, 0, 0);
    glEnable(GL_TEXTURE_2D); tquad(1, 1); glDisable(GL_TEXTURE_2D);
    check("glCopyTexImage2D 64x64", 128, 128, 255, 255, 0);

    clear(1, 0, 1);
    t = solid_tex(256, 0, 0, 255);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, 256, 256);
    clear(0, 0, 0);
    glEnable(GL_TEXTURE_2D); tquad(1, 1); glDisable(GL_TEXTURE_2D);
    check("glCopyTexSubImage2D 256x256, linear", 128, 128, 255, 0, 255);
}

static void test_sh(void)
{
    GLuint t;

    b = glXCreateContext(dpy, vi, a, True);
    if (b == NULL) { printf("FAIL shared context: not created\n"); fails++; return; }
    t = solid_tex(64, 255, 255, 0);
    glFinish();
    if (!glXMakeCurrent(dpy, win, b)) { printf("FAIL shared context: not made current\n"); fails++; return; }
    view();
    clear(0, 0, 0);
    glEnable(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_REPLACE);
    tquad(1, 1);
    glDisable(GL_TEXTURE_2D);
    check("texture of context A drawn in context B", 128, 128, 255, 255, 0);
    glXMakeCurrent(dpy, win, a);
    clear(0, 0, 0);
    glEnable(GL_TEXTURE_2D);
    glBindTexture(GL_TEXTURE_2D, t);
    tquad(1, 1);
    glDisable(GL_TEXTURE_2D);
    check("the same texture back in context A", 128, 128, 255, 255, 0);
}

int main(int argc, char **argv)
{
    static int attr[] = { GLX_RGBA, GLX_DOUBLEBUFFER, GLX_RED_SIZE, 8, GLX_GREEN_SIZE, 8, GLX_BLUE_SIZE, 8, None };
    XSetWindowAttributes swa;
    int hold = 0, i;
    const char *what = argc > 1 ? argv[1] : "va";

    for (i = 2; i + 1 < argc; i++) if (!strcmp(argv[i], "--hold")) hold = atoi(argv[i + 1]);
    dpy = XOpenDisplay(NULL);
    if (dpy == NULL) { fprintf(stderr, "no display\n"); return 200; }
    vi = glXChooseVisual(dpy, DefaultScreen(dpy), attr);
    if (vi == NULL) { fprintf(stderr, "no visual\n"); return 201; }
    swa.colormap = XCreateColormap(dpy, RootWindow(dpy, vi->screen), vi->visual, AllocNone);
    swa.border_pixel = 0;
    swa.override_redirect = True;
    win = XCreateWindow(dpy, RootWindow(dpy, vi->screen), 400, 300, W, W, 0, vi->depth, InputOutput, vi->visual,
                        CWColormap | CWBorderPixel | CWOverrideRedirect, &swa);
    XMapRaised(dpy, win);
    XSync(dpy, False);
    sleep(2);
    a = glXCreateContext(dpy, vi, NULL, True);
    if (a == NULL || !glXMakeCurrent(dpy, win, a)) { fprintf(stderr, "no context\n"); return 202; }
    printf("visual 0x%lx depth %d, renderer %s, version %s\n", (unsigned long)vi->visualid, vi->depth, (const char *)glGetString(GL_RENDERER), (const char *)glGetString(GL_VERSION));
    view();
    if (!strcmp(what, "va")) test_va();
    else if (!strcmp(what, "ct")) test_ct();
    else if (!strcmp(what, "sh")) test_sh();
    else { fprintf(stderr, "usage: arrcopy va|ct|sh [--hold MS]\n"); return 203; }
    glXSwapBuffers(dpy, win);
    glFinish();
    if (hold > 0) usleep(hold * 1000);
    printf("%d failed\n", fails);
    return fails > 255 ? 255 : fails;
}
