/*
 * o2fx: live video effects for the O2, with a Motif panel and OSC control.
 *
 * Video comes in through the Video Library, is drawn by OpenGL in a window of
 * its own, and is controlled from the panel or by OSC messages over UDP.
 *
 *   sh build.sh
 *   ./o2fx
 *
 * Options:
 *   -l PORT        listen for OSC on this UDP port (default 9000)
 *   -o HOST:PORT   send OSC there (default 192.168.0.1:9001, the Mac)
 *   -n NODE        video source node (default: any)
 *   -s WxH         output size, at most 1024x1024 (default 640x480)
 *   -S             do not offer the output to IRIS as a Syphon source
 *   -W             offer what the screen shows of the output window, with what
 *                  lies over it, instead of the picture itself
 *
 * OSC: every control in the table below has an address. A slider takes 0 to 1
 * from one end to the other, a switch 0 or 1, the shape a number from 0.
 *   /preset/recall N, /preset/store N   N from 1 to 8
 *   /refresh                            sends the value of every control
 *   /beat [STRENGTH]                    a kick, up to 1; 0 does nothing
 *   /rubber/poke X Y                    pokes the rubber there, 0 to 1 each
 * /picture/hd 1 takes the picture from IRIS in 1024x576 whole frames, not from
 * the video board. /finish/glide is how long a slider or a preset takes to
 * get where it is sent; shapes melt into each other over that time.
 * A drag in the output pokes the rubber too.
 * A control moved on the panel is sent; one moved by OSC is not sent back.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <bstring.h>
#include <unistd.h>
#include <errno.h>
#include <malloc.h>
#include <signal.h>
#include <math.h>
#include <sys/types.h>
#include <sys/time.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <netdb.h>
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/Intrinsic.h>
#include <Xm/Xm.h>
#include <Xm/DrawingA.h>
#include <Xm/Form.h>
#include <Xm/Frame.h>
#include <Xm/Label.h>
#include <Xm/PushB.h>
#include <Xm/RowColumn.h>
#include <Xm/Scale.h>
#include <Xm/ToggleB.h>
#include <Xm/Protocols.h>
#include <dmedia/dmedia.h>
#include <dmedia/dm_params.h>
#include <dmedia/dm_image.h>
#include <dmedia/dm_buffer.h>
#include <dmedia/vl.h>
#include <GL/gl.h>
#include <GL/glu.h>
#include <GL/glx.h>

#define VERSION 6
#define MAX_WIN 1024
#define SPARE_BUFFERS 4
#define PRESETS 8
#define SYPHON_PORT 5797
#define PI 3.14159265358979
/* The HD input: IRIS's own service for the Mac's picture in whole frames, by
 * a system call that IRIX does not have. Anywhere else it fails. */
#define HD_W 1024
#define HD_H 576
#define HD_CALL 3001
#define HD_GRAB 1
#define HD_ROWS 2
#define OUT_ROWS 3
#define OUT_SHOW 4
#define HD_NEED_PAGE 0x3000
#define HD_STRIP 32             /* rows at a time: as many pages, which the TLB holds */

/* ------------------------------------------------------------- controls */

enum { SLIDER, SWITCH, CHOICE };
enum { FULL, SPIN, CUBE, TILES, WAVE, KALEIDOSCOPE, TUNNEL, BLOB, RING, RIBBONS, RUBBER,
       LAKE, SILK, BUBBLES, AURORA, SHAPES };
static char *shape_name[SHAPES] = { "Full", "Spin", "Cube", "Tiles", "Wave", "Kaleidoscope", "Tunnel",
                                     "Chrome blob", "Chrome ring", "Ribbons", "Rubber", "Lake", "Silk", "Bubbles", "Aurora" };

enum {
    P_BRIGHT, P_RED, P_GREEN, P_BLUE, P_MIRROR, P_FLIP, P_FREEZE, P_SMOOTH, P_CROP, P_SWAP, P_HD,
    P_SHAPE, P_SIZE, P_SPEED, P_AMOUNT, P_BACKDROP,
    P_TRAILS, P_KEEP, P_ZOOM, P_TURN, P_SHIFT_X, P_SHIFT_Y,
    P_MOSAIC, P_POSTER, P_STUTTER, P_GLOW, P_HUE, P_GLIDE, P_FADE,
    PARAMS
};

struct param {
    char *group, *label, *osc;
    int kind;
    float low, high, start;     /* what the effect uses; a slider goes from low to high */
    float value;                /* where it is set */
    float at;                   /* how far it has glided there */
    float use;                  /* what the picture is drawn with */
    Widget w;
    int stale;                  /* set when the panel does not show `value` yet */
};

/* The panel, the OSC addresses and the presets all come from this table. */
static struct param par[PARAMS] = {
    { "Picture", "Brightness", "/picture/brightness", SLIDER, 0.0, 1.0, 1.0 },
    { "Picture", "Red", "/picture/red", SLIDER, 0.0, 1.0, 1.0 },
    { "Picture", "Green", "/picture/green", SLIDER, 0.0, 1.0, 1.0 },
    { "Picture", "Blue", "/picture/blue", SLIDER, 0.0, 1.0, 1.0 },
    { "Picture", "Mirror", "/picture/mirror", SWITCH, 0.0, 1.0, 0.0 },
    { "Picture", "Upside down", "/picture/flip", SWITCH, 0.0, 1.0, 0.0 },
    { "Picture", "Freeze", "/picture/freeze", SWITCH, 0.0, 1.0, 0.0 },
    { "Picture", "Smooth", "/picture/smooth", SWITCH, 0.0, 1.0, 1.0 },
    { "Picture", "Crop bars", "/picture/crop", SWITCH, 0.0, 1.0, 1.0 },
    { "Picture", "Swap fields", "/picture/swap", SWITCH, 0.0, 1.0, 0.0 },
    { "Picture", "HD input", "/picture/hd", SWITCH, 0.0, 1.0, 0.0 },
    { "Shape", "Shape", "/shape/type", CHOICE, 0.0, SHAPES - 1, 0.0 },
    { "Shape", "Size", "/shape/size", SLIDER, 0.2, 2.0, 1.0 },
    { "Shape", "Speed", "/shape/speed", SLIDER, -180.0, 180.0, 45.0 },
    { "Shape", "Amount", "/shape/amount", SLIDER, 0.0, 1.0, 0.5 },
    { "Shape", "Backdrop", "/shape/backdrop", SLIDER, 0.0, 1.0, 0.0 },
    { "Trails", "Trails", "/trails/on", SWITCH, 0.0, 1.0, 0.0 },
    { "Trails", "Length", "/trails/length", SLIDER, 0.5, 1.0, 0.9 },
    { "Trails", "Zoom", "/trails/zoom", SLIDER, 0.9, 1.1, 1.02 },
    { "Trails", "Turn", "/trails/turn", SLIDER, -10.0, 10.0, 1.0 },
    { "Trails", "Drift across", "/trails/x", SLIDER, -0.05, 0.05, 0.0 },
    { "Trails", "Drift up", "/trails/y", SLIDER, -0.05, 0.05, 0.0 },
    { "Finish", "Mosaic", "/finish/mosaic", SLIDER, 1.0, 48.0, 1.0 },
    { "Finish", "Posterise", "/finish/posterise", SLIDER, 0.0, 7.0, 0.0 },
    { "Finish", "Stutter", "/finish/stutter", SLIDER, 1.0, 30.0, 1.0 },
    { "Finish", "Glow", "/finish/glow", SLIDER, 0.0, 1.0, 0.0 },
    { "Finish", "Colour drift", "/finish/colours", SLIDER, 0.0, 1.0, 0.0 },
    { "Finish", "Glide", "/finish/glide", SLIDER, 0.0, 10.0, 0.0 },
    { "Finish", "Fade out", "/finish/fade", SLIDER, 0.0, 1.0, 0.0 }
};
#define SET(p) (par[p].value)
#define V(p) (par[p].use)
#define ON(p) (par[p].value >= 0.5f)

static float preset[PRESETS][PARAMS];
static int preset_used[PRESETS];

/* ---------------------------------------------------------------- state */

static int node = VL_ANY, win_w = 640, win_h = 480;

static VLServer svr;
static VLPath path = -1;
static VLNode src, drn;
static DMbufferpool pool;
static int vid_w, vid_h;

static XtAppContext app;
static Widget top, store_button, status_area;
static Display *dpy;
static Window win;
static GLXContext ctx;
static Atom wm_delete;
static GLuint tex_back;
static GLuint tex_glow;
static int glow_w, glow_h, back_w, back_h;

/* Video is interlaced: a picture is a field, every other line of a frame, and
 * the next one has the lines between. The newest of each kind is kept. */
static struct field {
    GLuint tex;
    int w, h;                   /* the part of the texture in use */
    int tex_w, tex_h;
    int have;
} field[3];                     /* the third is the HD input's */
#define HD 2
static int hd = 0;              /* the picture comes from there */
static int newest = 0;          /* which of them came last */
static struct field *cur;       /* the one being drawn */
static float cur_light, cur_line;       /* its share of the light; its place, in lines */

static int osc_fd = -1, listen_port = 9000, syphon = 1;
static struct sockaddr_in osc_to, syphon_to;

/* The picture is drawn out of sight, where no window can cover it, and is
 * given to IRIS from there; the window shows a copy. Without a pbuffer or
 * without IRIS it is drawn in the window. */
static int hidden = 0, by_window = 0;
static GLXPbufferSGIX pbuf;
static GLXContext pbuf_ctx;
static GLXFBConfigSGIX pbuf_config;
static GLenum target = GL_BACK; /* the buffer it is drawn in */
static unsigned int *out_pixels;

static int last_shape = FULL;   /* the shape that melts into the present one */
static float melted = 1.0f;     /* how far it has */
static float hue = 0.0f;
static int rough = 0;           /* drawing small, for the glow */

static float beat = 0.0f;       /* the last kick, dying away */

static volatile int quit = 0;

static double now(void)
{
    struct timeval tv;

    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec * 1e-6;
}

static void on_signal(int sig)
{
    (void)sig;
    quit = 1;
}

static void close_video(void)
{
    if (svr == NULL) return;
    if (path != -1) {
        vlEndTransfer(svr, path);
        vlDestroyPath(svr, path);
    }
    vlCloseVideo(svr);
    svr = NULL;
}

static void die(const char *what)
{
    fprintf(stderr, "o2fx: %s\n", what);
    close_video();
    exit(1);
}

static void die_vl(const char *what)
{
    fprintf(stderr, "o2fx: %s: %s\n", what, vlStrError(vlGetErrno()));
    close_video();
    exit(1);
}

static void die_dm(const char *what)
{
    int code;
    char detail[DM_MAX_ERROR_DETAIL];
    const char *msg = dmGetError(&code, detail);

    fprintf(stderr, "o2fx: %s: %s %s\n", what, msg ? msg : "unknown error", msg ? detail : "");
    close_video();
    exit(1);
}

static void check_gl(const char *where)
{
    GLenum e = glGetError();

    if (e != GL_NO_ERROR) {
        fprintf(stderr, "o2fx: GL error in %s: %s\n", where, (const char *)gluErrorString(e));
        close_video();
        exit(1);
    }
}

/* ------------------------------------------------------------------ OSC */

static int osc_pad(char *m, int n)
{
    do m[n++] = 0; while (n & 3);
    return n;
}

static void osc_send(int p)
{
    char m[128];
    int n = (int)strlen(par[p].osc);
    union { float f; unsigned int i; } u;

    if (osc_fd < 0) return;
    strcpy(m, par[p].osc);
    n = osc_pad(m, n);
    strcpy(m + n, par[p].kind == SLIDER ? ",f" : ",i");
    n = osc_pad(m, n + 2);
    if (par[p].kind == SLIDER) u.f = (SET(p) - par[p].low) / (par[p].high - par[p].low);
    else u.i = (unsigned int)(SET(p) + 0.5f);
    u.i = htonl(u.i);
    memcpy(m + n, &u, 4);
    sendto(osc_fd, m, n + 4, 0, (struct sockaddr *)&osc_to, sizeof osc_to);
}

static void send_all(void)
{
    int i;

    for (i = 0; i < PARAMS; i++) osc_send(i);
}

/* A control's new value, as the effect uses it. */
static void set_param(int p, float v)
{
    /* Written so that a NaN fails it too. */
    if (!(v >= par[p].low)) v = par[p].low;
    if (v > par[p].high) v = par[p].high;
    if (par[p].kind != SLIDER) v = (float)(int)(v + 0.5f);
    par[p].value = v;
    par[p].stale = 1;
}

static void save_presets(void);

static void store_preset(int n)
{
    int i;

    if (n < 0 || n >= PRESETS) return;
    for (i = 0; i < PARAMS; i++) preset[n][i] = SET(i);
    preset_used[n] = 1;
    save_presets();
}

static void recall_preset(int n)
{
    int i;

    if (n < 0 || n >= PRESETS || !preset_used[n]) return;
    for (i = 0; i < PARAMS; i++) set_param(i, preset[n][i]);
    send_all();
}

/* Where the text at `at` ends, with its padding; -1 if it does not. */
static int osc_text(const char *m, int len, int at)
{
    while (at < len && m[at]) at++;
    if (at >= len) return -1;
    at = (at + 4) & ~3;
    return at <= len ? at : -1;
}

static void kick(float strength);
static void poke(float x, float y, float strength);

static void osc_message(const char *m, int len)
{
    int types, args, i, n = 0;
    float v = 1.0f;             /* a message with no value is a button */
    float two[2];
    union { float f; unsigned int i; } u;

    types = osc_text(m, len, 0);
    if (types < 0) return;
    if (types < len && m[types] == ',') {
        args = osc_text(m, len, types);
        if (args < 0) return;
        for (i = types + 1; m[i] && n < 2; i++) {
            switch (m[i]) {
            case 'f':
            case 'i':
                if (args + 4 > len) return;
                memcpy(&u, m + args, 4);
                args += 4;
                u.i = ntohl(u.i);
                two[n++] = m[i] == 'f' ? u.f : (float)(int)u.i;
                break;
            case 'F': two[n++] = 0.0f; break;
            case 'T': case 'I': two[n++] = 1.0f; break;
            default: return;
            }
        }
        if (n > 0) v = two[0];
    }
    for (i = 0; i < PARAMS; i++) {
        if (strcmp(m, par[i].osc) == 0) {
            if (par[i].kind == SLIDER) v = par[i].low + v * (par[i].high - par[i].low);
            set_param(i, v);
            return;
        }
    }
    if (strcmp(m, "/refresh") == 0) send_all();
    else if (strcmp(m, "/beat") == 0) kick(v);
    else if (strcmp(m, "/rubber/poke") == 0 && n == 2) poke(two[0], two[1], 1.0f);
    else if (!(v >= 1.0f && v <= PRESETS)) return;
    else if (strcmp(m, "/preset/recall") == 0) recall_preset((int)v - 1);
    else if (strcmp(m, "/preset/store") == 0) store_preset((int)v - 1);
}

/* A message, or a bundle of messages and bundles. Times are not kept: what
 * comes is done at once. */
static void osc_packet(const char *m, int len, int depth)
{
    unsigned int n;
    int at = 16;

    if (len < 16 || memcmp(m, "#bundle", 8) != 0) {
        if (len > 0 && m[0] == '/') osc_message(m, len);
        return;
    }
    if (depth > 4) return;
    while (at + 4 <= len) {
        memcpy(&n, m + at, 4);
        n = ntohl(n);
        at += 4;
        if (n > (unsigned int)(len - at)) return;
        osc_packet(m + at, (int)n, depth + 1);
        at += (int)n;
    }
}

static void read_osc(void)
{
    static char m[8192];
    struct timeval none;
    fd_set r;
    int n, i;

    if (osc_fd < 0) return;
    for (i = 0; i < 200; i++) {
        FD_ZERO(&r);
        FD_SET(osc_fd, &r);
        none.tv_sec = none.tv_usec = 0;
        if (select(osc_fd + 1, &r, NULL, NULL, &none) <= 0) return;
        n = (int)recv(osc_fd, m, sizeof m, 0);
        if (n > 0) osc_packet(m, n, 0);
    }
}

static void open_osc(const char *to)
{
    char host[128];
    const char *colon = strrchr(to, ':');
    struct hostent *h;
    struct sockaddr_in me;

    if (colon == NULL || colon == to || colon - to >= (int)sizeof host || atoi(colon + 1) < 1 || atoi(colon + 1) > 65535)
        die("-o needs HOST:PORT");
    memcpy(host, to, colon - to);
    host[colon - to] = 0;
    memset(&osc_to, 0, sizeof osc_to);
    osc_to.sin_family = AF_INET;
    osc_to.sin_port = htons((unsigned short)atoi(colon + 1));
    osc_to.sin_addr.s_addr = inet_addr(host);
    if (osc_to.sin_addr.s_addr == (unsigned int)-1) {
        h = gethostbyname(host);
        if (h == NULL) die("-o: no such host");
        memcpy(&osc_to.sin_addr, h->h_addr, 4);
    }
    syphon_to = osc_to;
    syphon_to.sin_port = htons(SYPHON_PORT);

    osc_fd = socket(AF_INET, SOCK_DGRAM, 0);
    memset(&me, 0, sizeof me);
    me.sin_family = AF_INET;
    me.sin_port = htons((unsigned short)listen_port);
    me.sin_addr.s_addr = htonl(INADDR_ANY);
    if (osc_fd < 0 || bind(osc_fd, (struct sockaddr *)&me, sizeof me) < 0) {
        perror("o2fx: no OSC");
        if (osc_fd >= 0) close(osc_fd);
        osc_fd = -1;
    }
}

/* Tell IRIS where the output is, so that it publishes it to the Mac's
 * applications as "o2fx" (it needs `syphon = true` under [graphics]). */
static void tell_syphon(int gone)
{
    static int fd = -1;
    static double last = 0;
    static char was[64];
    char place[64], msg[128];
    int x, y;
    Window child;

    if (!syphon || hidden) return;
    if (fd < 0 && (fd = socket(AF_INET, SOCK_DGRAM, 0)) < 0) return;
    if (gone) {
        sprintf(msg, "end %lu", (unsigned long)win);
    } else {
        XTranslateCoordinates(dpy, win, DefaultRootWindow(dpy), 0, 0, &x, &y, &child);
        sprintf(place, "%d %d %d %d", x, y, win_w, win_h);
        if (strcmp(place, was) == 0 && now() - last < 1.0) return;
        strcpy(was, place);
        last = now();
        sprintf(msg, "window %lu %s o2fx", (unsigned long)win, place);
    }
    sendto(fd, msg, strlen(msg), 0, (struct sockaddr *)&syphon_to, sizeof syphon_to);
}

/* -------------------------------------------------------------- presets */

static char *preset_file(void)
{
    static char name[1024];
    char *home = getenv("HOME");

    sprintf(name, "%.1000s/.o2fx", home ? home : ".");
    return name;
}

static void save_presets(void)
{
    FILE *f = fopen(preset_file(), "w");
    int n, i;

    if (f == NULL) {
        perror(preset_file());
        return;
    }
    for (n = 0; n < PRESETS; n++)
        for (i = 0; preset_used[n] && i < PARAMS; i++)
            fprintf(f, "%d %s %g\n", n + 1, par[i].osc, preset[n][i]);
    if (fclose(f) != 0) perror(preset_file());
}

static void load_presets(void)
{
    FILE *f = fopen(preset_file(), "r");
    char line[256], osc[64];
    int n, i;
    float v;

    for (n = 0; n < PRESETS; n++)
        for (i = 0; i < PARAMS; i++) preset[n][i] = par[i].start;
    if (f == NULL) return;
    while (fgets(line, sizeof line, f)) {
        if (sscanf(line, "%d %63s %f", &n, osc, &v) != 3 || n < 1 || n > PRESETS) continue;
        for (i = 0; i < PARAMS; i++)
            if (strcmp(osc, par[i].osc) == 0) {
                preset[n - 1][i] = v;
                preset_used[n - 1] = 1;
            }
    }
    fclose(f);
}

/* ---------------------------------------------------------------- panel */

static void on_slider(Widget w, XtPointer which, XtPointer call)
{
    int p = (int)(long)which;
    XmScaleCallbackStruct *c = (XmScaleCallbackStruct *)call;

    (void)w;
    SET(p) = par[p].low + (par[p].high - par[p].low) * c->value / 1000.0f;
    osc_send(p);
}

static void on_switch(Widget w, XtPointer which, XtPointer call)
{
    int p = (int)(long)which;

    (void)w;
    SET(p) = ((XmToggleButtonCallbackStruct *)call)->set ? 1.0f : 0.0f;
    osc_send(p);
}

static void on_choice(Widget w, XtPointer which, XtPointer call)
{
    (void)w;
    (void)call;
    SET(P_SHAPE) = (float)(long)which;
    osc_send(P_SHAPE);
}

static void on_preset(Widget w, XtPointer which, XtPointer call)
{
    int n = (int)(long)which;

    (void)w;
    (void)call;
    if (XmToggleButtonGetState(store_button)) {
        store_preset(n);
        XmToggleButtonSetState(store_button, False, False);
    } else {
        recall_preset(n);
    }
}

static void on_reset(Widget w, XtPointer which, XtPointer call)
{
    int i;

    (void)w;
    (void)which;
    (void)call;
    for (i = 0; i < PARAMS; i++) set_param(i, par[i].start);
    send_all();
}

static void on_beat(Widget w, XtPointer which, XtPointer call)
{
    (void)w;
    (void)which;
    (void)call;
    kick(1.0f);
}

static void on_quit(Widget w, XtPointer which, XtPointer call)
{
    (void)w;
    (void)which;
    (void)call;
    quit = 1;
}

/* A manager, label or button with a text of its own. */
static Widget make(WidgetClass class, Widget parent, char *name, char *text)
{
    XmString s = XmStringCreateLocalized(text);
    Widget w = XtVaCreateManagedWidget(name, class, parent, XmNlabelString, s, NULL);

    XmStringFree(s);
    return w;
}

/* Under `above`, or at the top of the form it is in, from `left` to `right`
 * in hundredths of the width, which it follows. */
static void place(Widget w, Widget above, int left, int right)
{
    XtVaSetValues(w, XmNleftAttachment, XmATTACH_POSITION, XmNleftPosition, left,
                  XmNrightAttachment, XmATTACH_POSITION, XmNrightPosition, right, NULL);
    if (above == NULL) XtVaSetValues(w, XmNtopAttachment, XmATTACH_FORM, NULL);
    else XtVaSetValues(w, XmNtopAttachment, XmATTACH_WIDGET, XmNtopWidget, above, NULL);
}

/* Control p under `above`, or beside `beside`. Returns what is at its place in
 * the column. */
static Widget make_control(Widget column, int p, Widget above, Widget beside)
{
    struct param *q = &par[p];
    XmString s;
    Widget row, menu, b;
    Arg a[3];
    int i;

    switch (q->kind) {
    case SLIDER:
        row = XtVaCreateManagedWidget("row", xmFormWidgetClass, column, NULL);
        b = make(xmLabelWidgetClass, row, "name", q->label);
        XtVaSetValues(b, XmNleftAttachment, XmATTACH_FORM, XmNtopAttachment, XmATTACH_FORM,
                      XmNbottomAttachment, XmATTACH_FORM, XmNrightAttachment, XmATTACH_POSITION, XmNrightPosition, 35,
                      XmNalignment, XmALIGNMENT_BEGINNING, NULL);
        q->w = XtVaCreateManagedWidget("slider", xmScaleWidgetClass, row, XmNorientation, XmHORIZONTAL,
                                       XmNminimum, 0, XmNmaximum, 1000, XmNwidth, 190,
                                       XmNleftAttachment, XmATTACH_POSITION, XmNleftPosition, 35,
                                       XmNrightAttachment, XmATTACH_FORM, XmNtopAttachment, XmATTACH_FORM,
                                       XmNbottomAttachment, XmATTACH_FORM, NULL);
        XtAddCallback(q->w, XmNvalueChangedCallback, on_slider, (XtPointer)(long)p);
        XtAddCallback(q->w, XmNdragCallback, on_slider, (XtPointer)(long)p);
        place(row, above, 0, 100);
        break;
    case SWITCH:
        q->w = make(xmToggleButtonWidgetClass, column, "switch", q->label);
        XtVaSetValues(q->w, XmNalignment, XmALIGNMENT_BEGINNING, NULL);
        XtAddCallback(q->w, XmNvalueChangedCallback, on_switch, (XtPointer)(long)p);
        row = q->w;
        if (beside == NULL) {
            place(row, above, 0, 50);
        } else {
            place(row, NULL, 50, 100);
            XtVaSetValues(row, XmNtopAttachment, XmATTACH_OPPOSITE_WIDGET, XmNtopWidget, beside, XmNtopOffset, 0, NULL);
        }
        break;
    default:
        menu = XmCreatePulldownMenu(column, "shapes", NULL, 0);
        for (i = 0; i < SHAPES; i++) {
            b = make(xmPushButtonWidgetClass, menu, "shape", shape_name[i]);
            XtAddCallback(b, XmNactivateCallback, on_choice, (XtPointer)(long)i);
        }
        s = XmStringCreateLocalized(q->label);
        XtSetArg(a[0], XmNsubMenuId, menu);
        XtSetArg(a[1], XmNlabelString, s);
        q->w = XmCreateOptionMenu(column, "choice", a, 2);
        XtManageChild(q->w);
        XmStringFree(s);
        row = q->w;
        place(row, above, 0, 100);
        break;
    }
    q->stale = 1;
    return row;
}

/* Bring the panel up to what OSC and the presets set. */
static void show_values(void)
{
    WidgetList kids;
    Widget menu;
    int i;

    for (i = 0; i < PARAMS; i++) {
        if (!par[i].stale) continue;
        par[i].stale = 0;
        switch (par[i].kind) {
        case SLIDER:
            XmScaleSetValue(par[i].w, (int)(1000.0f * (SET(i) - par[i].low) / (par[i].high - par[i].low) + 0.5f));
            break;
        case SWITCH:
            XmToggleButtonSetState(par[i].w, ON(i), False);
            break;
        case CHOICE:
            XtVaGetValues(par[i].w, XmNsubMenuId, &menu, NULL);
            XtVaGetValues(menu, XmNchildren, &kids, NULL);
            XtVaSetValues(par[i].w, XmNmenuHistory, kids[(int)SET(i)], NULL);
            break;
        }
    }
}

/* The line at the bottom. A label would clear itself and draw again a moment
 * later, with a picture put out between the two: it would flash. This draws
 * letters and ground at once. */
static char status_text[160] = "Waiting for video";

static void draw_status(void)
{
    static GC gc = NULL;
    static XmFontList font;
    XmString s;
    Dimension width;

    if (!XtIsRealized(status_area)) return;
    if (gc == NULL) {
        XGCValues v;

        XtVaGetValues(status_area, XmNforeground, &v.foreground, XmNbackground, &v.background, NULL);
        XtVaGetValues(store_button, XmNfontList, &font, NULL);
        gc = XCreateGC(dpy, XtWindow(status_area), GCForeground | GCBackground, &v);
    }
    s = XmStringCreateLocalized(status_text);
    width = XmStringWidth(font, s);
    XmStringDrawImage(dpy, XtWindow(status_area), font, s, gc, 4, 2, width, XmALIGNMENT_BEGINNING, XmSTRING_DIRECTION_L_TO_R, NULL);
    /* What a longer text left behind it. */
    XClearArea(dpy, XtWindow(status_area), 4 + width, 0, 0, 0, False);
    XmStringFree(s);
}

static void on_status(Widget w, XtPointer which, XtPointer call)
{
    (void)w;
    (void)which;
    (void)call;
    draw_status();
}

static void set_status(const char *text)
{
    if (strcmp(text, status_text) == 0) return;
    strncpy(status_text, text, sizeof status_text - 1);
    draw_status();
}

static void open_panel(int *argc, char **argv)
{
    static String fallback[] = {
        "*sgiMode: True",
        "*useSchemes: all",
        "*frame.marginWidth: 6",
        "*frame.marginHeight: 6",
        "*presets.packing: PACK_TIGHT",
        NULL
    };
    Widget form, side[2], frame = NULL, column = NULL, row, b, above = NULL, beside = NULL, last;
    Position x;
    Dimension wide, high;
    char *group = "", text[8];
    Pixel ground;
    int i, half = 0;

    top = XtAppInitialize(&app, "O2fx", NULL, 0, argc, argv, fallback, NULL, 0);
    dpy = XtDisplay(top);
    XtVaSetValues(top, XmNtitle, "o2fx", XmNdeleteResponse, XmDO_NOTHING, NULL);
    XmAddWMProtocolCallback(top, XmInternAtom(dpy, "WM_DELETE_WINDOW", False), on_quit, NULL);

    form = XtVaCreateManagedWidget("form", xmFormWidgetClass, top, XmNhorizontalSpacing, 6, XmNverticalSpacing, 6, NULL);
    status_area = XtVaCreateManagedWidget("status", xmDrawingAreaWidgetClass, form, XmNheight, 24,
                                          XmNleftAttachment, XmATTACH_FORM, XmNrightAttachment, XmATTACH_FORM,
                                          XmNbottomAttachment, XmATTACH_FORM, NULL);
    XtAddCallback(status_area, XmNexposeCallback, on_status, NULL);
    XtVaGetValues(form, XmNbackground, &ground, NULL);
    XtVaSetValues(status_area, XmNbackground, ground, NULL);
    row = XtVaCreateManagedWidget("presets", xmRowColumnWidgetClass, form, XmNorientation, XmHORIZONTAL,
                                  XmNleftAttachment, XmATTACH_FORM, XmNrightAttachment, XmATTACH_FORM,
                                  XmNbottomAttachment, XmATTACH_WIDGET, XmNbottomWidget, status_area, NULL);
    for (i = 0; i < PRESETS; i++) {
        sprintf(text, "%d", i + 1);
        b = make(xmPushButtonWidgetClass, row, "preset", text);
        XtAddCallback(b, XmNactivateCallback, on_preset, (XtPointer)(long)i);
    }
    store_button = make(xmToggleButtonWidgetClass, row, "store", "Store");
    b = make(xmPushButtonWidgetClass, row, "reset", "Reset");
    XtAddCallback(b, XmNactivateCallback, on_reset, NULL);
    b = make(xmPushButtonWidgetClass, row, "beat", "Beat");
    XtAddCallback(b, XmNarmCallback, on_beat, NULL);    /* as it goes down */
    b = last = make(xmPushButtonWidgetClass, row, "quit", "Quit");
    XtAddCallback(b, XmNactivateCallback, on_quit, NULL);

    for (i = 0; i < 2; i++)
        side[i] = XtVaCreateManagedWidget("side", xmFormWidgetClass, form, XmNverticalSpacing, 6, XmNtopAttachment, XmATTACH_FORM,
                                          XmNbottomAttachment, XmATTACH_WIDGET, XmNbottomWidget, row,
                                          XmNleftAttachment, XmATTACH_POSITION, XmNleftPosition, i * 50,
                                          XmNrightAttachment, XmATTACH_POSITION, XmNrightPosition, 50 + i * 50, NULL);
    for (i = 0; i < PARAMS; i++) {
        if (strcmp(group, par[i].group) != 0) {
            group = par[i].group;
            if (strcmp(group, "Trails") == 0) {
                half = 1;
                frame = NULL;
            }
            b = frame;
            frame = XtVaCreateManagedWidget("frame", xmFrameWidgetClass, side[half], NULL);
            place(frame, b, 0, 100);
            above = beside = NULL;
            b = make(xmLabelWidgetClass, frame, "title", group);
            XtVaSetValues(b, XmNchildType, XmFRAME_TITLE_CHILD, NULL);
            column = XtVaCreateManagedWidget("column", xmFormWidgetClass, frame, XmNverticalSpacing, 3, NULL);
        }
        /* Switches go two in a row. */
        if (par[i].kind != SWITCH) beside = NULL;
        b = make_control(column, i, above, beside);
        if (beside == NULL) above = b;
        beside = par[i].kind == SWITCH && beside == NULL ? b : NULL;
    }
    show_values();
    XtRealizeWidget(top);
    /* No smaller than all of it, but the sliders may be shorter. */
    XtVaGetValues(last, XmNx, &x, XmNwidth, &wide, NULL);
    XtVaGetValues(top, XmNheight, &high, NULL);
    XtVaSetValues(top, XmNminWidth, (int)x + (int)wide + 12, XmNminHeight, (int)high, NULL);
}

/* ---------------------------------------------------------------- video */

static void set_control(int control, int value, const char *name)
{
    VLControlValue v;

    v.intVal = value;
    if (vlSetControl(svr, path, drn, control, &v) < 0) die_vl(name);
}

static void open_video(void)
{
    VLControlValue v;
    DMparams *spec;

    svr = vlOpenVideo("");
    if (svr == NULL) die("vlOpenVideo failed: is there a video board?");
    src = vlGetNode(svr, VL_SRC, VL_VIDEO, node);
    if (src == -1) die_vl("video source");
    drn = vlGetNode(svr, VL_DRN, VL_MEM, VL_ANY);
    if (drn == -1) die_vl("memory drain");
    path = vlCreatePath(svr, VL_ANY, src, drn);
    if (path == -1) die_vl("vlCreatePath");
    if (vlSetupPaths(svr, &path, 1, VL_SHARE, VL_SHARE) < 0) die_vl("vlSetupPaths");

    /* Each field as it comes: 60 pictures a second. */
    set_control(VL_CAP_TYPE, VL_CAPTURE_FIELDS, "VL_CAP_TYPE");
    set_control(VL_FORMAT, VL_FORMAT_RGB, "VL_FORMAT");
    set_control(VL_PACKING, VL_PACKING_ABGR_8, "VL_PACKING");
    set_control(VL_LAYOUT, VL_LAYOUT_LINEAR, "VL_LAYOUT");
    if (vlGetControl(svr, path, drn, VL_SIZE, &v) < 0) die_vl("VL_SIZE");
    vid_w = v.xyVal.x;
    vid_h = v.xyVal.y;

    if (dmParamsCreate(&spec) != DM_SUCCESS || dmBufferSetPoolDefaults(spec, 0, 0, DM_FALSE, DM_TRUE) != DM_SUCCESS)
        die_dm("pool format");
    if (vlDMPoolGetParams(svr, path, drn, spec) < 0) die_vl("vlDMPoolGetParams");
    if (dmParamsSetInt(spec, DM_BUFFER_COUNT, dmParamsGetInt(spec, DM_BUFFER_COUNT) + SPARE_BUFFERS) != DM_SUCCESS)
        die_dm("buffer count");
    if (dmBufferCreatePool(spec, &pool) != DM_SUCCESS) die_dm("dmBufferCreatePool");
    dmParamsDestroy(spec);
    if (vlDMPoolRegister(svr, path, drn, pool) < 0) die_vl("vlDMPoolRegister");
    if (vlSelectEvents(svr, path, VLTransferCompleteMask | VLTransferFailedMask | VLStreamPreemptedMask) < 0)
        die_vl("vlSelectEvents");
}

/* 1 for a picture with a frame's lower lines. The numbers go by turns. */
static int kind_of(DMbuffer b)
{
    return (int)(dmBufferGetUSTMSCpair(b).msc & 1) == 0;
}

/* The newest captured picture of each kind, or NULL, freeing older ones.
 * Returns how many came. */
static int newest_pictures(DMbuffer out[2])
{
    VLEvent ev;
    DMbuffer b;
    int came = 0, k;

    out[0] = out[1] = NULL;
    while (vlEventRecv(svr, path, &ev) == 0) {
        switch (ev.reason) {
        case VLTransferComplete:
            if (vlEventToDMBuffer(&ev, &b) < 0) die_vl("vlEventToDMBuffer");
            k = kind_of(b);
            if (out[k] != NULL) dmBufferFree(out[k]);
            out[k] = b;
            newest = k;
            came++;
            break;
        case VLTransferFailed:
            if (vlBeginTransfer(svr, path, 0, NULL) < 0) die_vl("vlBeginTransfer");
            break;
        case VLStreamPreempted:
            die("another program took the video input");
            break;
        }
    }
    if (vlGetErrno() != VLAgain && !came) die_vl("vlEventRecv");
    return came;
}

/* ------------------------------------------------------------------- GL */

extern int iris_call(int number, ...);  /* iriscall.s */

static GLuint make_texture(int w, int h, int *tw, int *th)
{
    GLuint t;
    GLint max;

    for (*tw = 1; *tw < w; *tw *= 2) ;
    for (*th = 1; *th < h; *th *= 2) ;
    glGetIntegerv(GL_MAX_TEXTURE_SIZE, &max);
    if (*tw > max || *th > max) die("the picture is larger than the largest texture");
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8_EXT, *tw, *th, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    check_gl("make_texture");
    return t;
}

static void size_output(void)
{
    if (tex_back != 0) glDeleteTextures(1, &tex_back);
    tex_back = make_texture(win_w, win_h, &back_w, &back_h);
    glClearColor(0.0f, 0.0f, 0.0f, 0.0f);
    glReadBuffer(target);
    glClear(GL_COLOR_BUFFER_BIT);
    glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, win_w, win_h);
    check_gl("size_output");
}

static Bool is_map(Display *d, XEvent *e, XPointer arg)
{
    (void)d;
    return e->type == MapNotify && e->xmap.window == *(Window *)arg;
}

static void open_output(void)
{
    static int attr[] = { GLX_RGBA, GLX_DOUBLEBUFFER, GLX_RED_SIZE, 8, GLX_GREEN_SIZE, 8, GLX_BLUE_SIZE, 8, GLX_DEPTH_SIZE, 1, None };
    static int attr_any[] = { GLX_RGBA, GLX_DOUBLEBUFFER, GLX_RED_SIZE, 1, GLX_GREEN_SIZE, 1, GLX_BLUE_SIZE, 1, GLX_DEPTH_SIZE, 1, None };
    XVisualInfo *vi;
    XSetWindowAttributes swa;
    XSizeHints hints;
    XEvent e;

    vi = glXChooseVisual(dpy, DefaultScreen(dpy), attr);
    if (vi == NULL) vi = glXChooseVisual(dpy, DefaultScreen(dpy), attr_any);
    if (vi == NULL) die("no double-buffered RGB visual");
    ctx = glXCreateContext(dpy, vi, NULL, True);
    if (ctx == NULL) die("glXCreateContext failed");
    swa.colormap = XCreateColormap(dpy, RootWindow(dpy, vi->screen), vi->visual, AllocNone);
    swa.border_pixel = 0;
    swa.event_mask = StructureNotifyMask | ButtonPressMask | ButtonMotionMask;
    win = XCreateWindow(dpy, RootWindow(dpy, vi->screen), 0, 0, win_w, win_h, 0, vi->depth, InputOutput,
                        vi->visual, CWColormap | CWBorderPixel | CWEventMask, &swa);
    hints.flags = PMaxSize | PMinSize;
    hints.min_width = hints.min_height = 64;
    hints.max_width = hints.max_height = MAX_WIN;
    XSetStandardProperties(dpy, win, "o2fx output", "o2fx output", None, NULL, 0, &hints);
    wm_delete = XInternAtom(dpy, "WM_DELETE_WINDOW", False);
    XSetWMProtocols(dpy, win, &wm_delete, 1);
    XMapWindow(dpy, win);
    XIfEvent(dpy, &e, is_map, (XPointer)&win);
    if (!glXMakeCurrent(dpy, win, ctx)) die("glXMakeCurrent failed");
}

static int x_error;             /* the last X error, for calls that may fail */

static int note_x_error(Display *d, XErrorEvent *e)
{
    (void)d;
    x_error = e->error_code;
    return 0;
}

/* The drawable the effects draw in. */
static void draw_there(void)
{
    if (!glXMakeCurrent(dpy, hidden ? pbuf : win, hidden ? pbuf_ctx : ctx)) die("glXMakeCurrent failed");
}

/* A pbuffer as large as the window. 0 if there is none to be had. */
static int size_hidden(void)
{
    static int attr[] = { GLX_PRESERVED_CONTENTS_SGIX, True, None };
    XErrorHandler old;
    int ok;

    if (pbuf != None) {
        glXMakeCurrent(dpy, win, ctx);
        glXDestroyGLXPbufferSGIX(dpy, pbuf);
    }
    if (out_pixels != NULL) free(out_pixels);
    out_pixels = (unsigned int *)memalign(4096, win_w * win_h * 4);
    if (out_pixels == NULL) die("out of memory");
    x_error = 0;
    old = XSetErrorHandler(note_x_error);
    pbuf = glXCreateGLXPbufferSGIX(dpy, pbuf_config, win_w, win_h, attr);
    XSync(dpy, False);
    ok = pbuf != None && x_error == 0;
    if (ok) {
        ok = glXMakeCurrent(dpy, pbuf, pbuf_ctx);
        XSync(dpy, False);
        ok = ok && x_error == 0 && glGetError() == GL_NO_ERROR;
    }
    XSetErrorHandler(old);
    if (!ok) {
        pbuf = None;
        glXMakeCurrent(dpy, win, ctx);
    }
    return ok;
}

/* Draw out of sight from now on, if IRIS takes the picture and the O2 has a
 * pbuffer with 8 bits of each colour and a depth buffer. */
static void open_hidden(void)
{
    static int attr[] = { GLX_RENDER_TYPE_SGIX, GLX_RGBA_BIT_SGIX, GLX_DRAWABLE_TYPE_SGIX, GLX_PBUFFER_BIT_SGIX,
                          GLX_X_RENDERABLE_SGIX, False, GLX_RED_SIZE, 8, GLX_GREEN_SIZE, 8, GLX_BLUE_SIZE, 8,
                          GLX_DEPTH_SIZE, 1, None };
    GLXFBConfigSGIX *c;
    const char *no = NULL;
    int n = 0, twice = 0;

    if (!syphon || by_window) return;
    if ((n = iris_call(HD_CALL, OUT_SHOW, 0, 0, 0, 0)) < 0) {
        no = n == -ENODEV ? "this IRIS has no Syphon" : "this IRIS does not take pictures";
    } else {
        n = 0;
        c = glXChooseFBConfigSGIX(dpy, DefaultScreen(dpy), attr, &n);
        if (c == NULL || n < 1) {
            no = "no pbuffer with 8-bit colours and depth";
        } else {
            pbuf_config = c[0];
            glXGetFBConfigAttribSGIX(dpy, pbuf_config, GLX_DOUBLEBUFFER, &twice);
            pbuf_ctx = glXCreateContextWithConfigSGIX(dpy, pbuf_config, GLX_RGBA_TYPE_SGIX, ctx, True);
            if (pbuf_ctx == NULL) no = "no context for the pbuffer";
            else if (!size_hidden()) no = "the pbuffer cannot be used";
        }
    }
    if (no != NULL) {
        fprintf(stderr, "o2fx: %s: Syphon gets what the screen shows of the output window\n", no);
        return;
    }
    hidden = 1;
    target = twice ? GL_BACK : GL_FRONT;
}

/* Give the finished picture to IRIS, and put a copy in the window. */
static void show_hidden(void)
{
    static const char name[] = "o2fx";
    int y, x, rows, strip = 131072 / (win_w * 4), tries, got = 0;
    volatile char *page;

    glReadBuffer(target);
    glReadPixels(0, 0, win_w, win_h, GL_RGBA, GL_UNSIGNED_BYTE, out_pixels);
    /* As GL has them, the bottom row first. */
    for (y = 0; y < win_h && got >= 0; y += strip) {
        rows = win_h - y < strip ? win_h - y : strip;
        for (tries = 0; tries < 100; tries++) {
            page = (volatile char *)(out_pixels + y * win_w);
            for (x = 0; x < rows * win_w * 4; x += 4096) (void)page[x];
            (void)page[rows * win_w * 4 - 1];
            got = iris_call(HD_CALL, OUT_ROWS, win_w, win_h, y, rows, out_pixels + y * win_w);
            if (got != -HD_NEED_PAGE) break;
        }
    }
    for (tries = 0; tries < 100 && got >= 0; tries++) {
        (void)*(volatile const char *)name;
        got = iris_call(HD_CALL, OUT_SHOW, win_w, win_h, name, (int)sizeof name - 1);
        if (got != -HD_NEED_PAGE) break;
        got = 0;
    }
    if (!glXMakeCurrent(dpy, win, ctx)) die("glXMakeCurrent failed");
    glViewport(0, 0, win_w, win_h);
    glDrawBuffer(GL_BACK);
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    glRasterPos2f(-1.0f, -1.0f);
    glDrawPixels(win_w, win_h, GL_RGBA, GL_UNSIGNED_BYTE, out_pixels);
}

/* A picture of w x h into its texture, coarser for the mosaic and with fewer
 * colours for the posterise. */
static void upload(unsigned int *from, int w, int h, struct field *f)
{
    static unsigned int *small = NULL;
    unsigned int *to, *line, mask;
    int step = (int)(V(P_MOSAIC) + 0.5f), cut = (int)(V(P_POSTER) + 0.5f), down, x, y;

    glBindTexture(GL_TEXTURE_2D, f->tex);
    if (step <= 1 && cut == 0) {
        f->w = w;
        f->h = h;
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, from);
    } else {
        if (small == NULL) small = (unsigned int *)malloc(HD_W * HD_H * 4);
        if (small == NULL) die("out of memory");
        /* A field has half the lines, so a square block takes half as many. */
        down = f == &field[HD] ? step : step / 2;
        if (down < 1) down = 1;
        f->w = w / step;
        f->h = h / down;
        mask = (0xffu << cut) & 0xffu;
        mask |= mask << 8;
        mask |= mask << 16;
        to = small;
        for (y = 0; y < f->h; y++) {
            line = from + (y * down + down / 2) * w + step / 2;
            for (x = 0; x < f->w; x++, line += step) *to++ = *line & mask;
        }
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, f->w, f->h, GL_RGBA, GL_UNSIGNED_BYTE, small);
    }
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, step > 1 ? GL_NEAREST : GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, step > 1 ? GL_NEAREST : GL_LINEAR);
    f->have = 1;
}

/* A captured field. Takes the buffer over. */
static void upload_field(DMbuffer b, struct field *f)
{
    unsigned int *from = (unsigned int *)dmBufferMapData(b);

    if (from == NULL) die_dm("dmBufferMapData");
    upload(from, vid_w, vid_h, f);
    dmBufferFree(b);
}

/* ------------------------------------------------------------- HD input */

static unsigned int *hd_pixels;
static int hd_number = 0;       /* the last frame taken */
static const char *hd_wrong = NULL;

/* The number of the newest frame; hd_number if there is no newer, -1 when
 * there will be none. */
static int hd_newest(void)
{
    int n = iris_call(HD_CALL, HD_GRAB, HD_W, HD_H, hd_number);

    if (n >= 0) return n;
    hd_wrong = n == -ENODEV ? "HD input: the machine has no camera entry"
             : n == -EIO ? "HD input: IRIS cannot open the camera; see its log"
             : "HD input: this IRIS does not have it";
    return -1;
}

/* Frame n into hd_pixels; 0 if it has gone meanwhile. */
static int hd_take(int n)
{
    int y, x, tries, got = -1, rows;
    volatile char *page;

    if (hd_pixels == NULL && (hd_pixels = (unsigned int *)memalign(4096, HD_W * HD_H * 4)) == NULL) die("out of memory");
    for (y = 0; y < HD_H; y += HD_STRIP) {
        rows = HD_H - y < HD_STRIP ? HD_H - y : HD_STRIP;
        for (tries = 0; tries < 100; tries++) {
            /* The call needs the pages in the TLB, and writable. */
            for (x = 0; x < rows * HD_W * 4; x += 4096) {
                page = (volatile char *)(hd_pixels + y * HD_W) + x;
                *page = *page;
            }
            got = iris_call(HD_CALL, HD_ROWS, n, y, rows, hd_pixels + y * HD_W);
            if (got != -HD_NEED_PAGE) break;
        }
        if (got != rows) return 0;
    }
    hd_number = n;
    return 1;
}

/* -------------------------------------------------------------- effects */

/* A wide picture comes with bars above and below, as video is 4 by 3. Crop
 * leaves them out; then what it is drawn on is made wide too, or takes the
 * middle of it. */
#define WIDE (16.0f / 9.0f)
#define CUT (cur == &field[HD] || ON(P_CROP))    /* the HD input has no bars */
static float cur_across = 1.0f; /* how much of the width is used */

/* What is drawn next is `shape` times as wide as high. */
static void onto(float shape)
{
    cur_across = shape < WIDE ? shape / WIDE : 1.0f;
}

/* How high the picture is, where one with its bars has a height of 1. */
static float height(void)
{
    return CUT ? 0.75f : 1.0f;
}

/* The place s across and t up the picture, both 0 to 1. */
static void at_picture(float s, float t)
{
    if (CUT) {
        s = 0.5f + (s - 0.5f) * cur_across;
        t = 0.5f + (t - 0.5f) * (cur == &field[HD] ? 0.996f : 0.745f);   /* a little inside the bars */
    }
    if (ON(P_MIRROR)) s = 1.0f - s;
    if (!ON(P_FLIP)) t = 1.0f - t;      /* the video's first line is its top one */
    t += cur_line / vid_h;
    glTexCoord2f(s * cur->w / cur->tex_w, t * cur->h / cur->tex_h);
}

static void picture_quad(float w, float h)
{
    glBegin(GL_QUADS);
    at_picture(0.0f, 0.0f); glVertex2f(-w, -h);
    at_picture(1.0f, 0.0f); glVertex2f(w, -h);
    at_picture(1.0f, 1.0f); glVertex2f(w, h);
    at_picture(0.0f, 1.0f); glVertex2f(-w, h);
    glEnd();
}

static void flat_view(void)
{
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
}

static void deep_view(void)
{
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    gluPerspective(45.0, (double)win_w / win_h, 0.5, 40.0);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    glTranslatef(0.0f, 0.0f, -3.0f);
}

/* The last picture put out, moved a little and dimmed. */
static void draw_trails(void)
{
    float aspect = (float)win_w / win_h, s = (float)win_w / back_w, t = (float)win_h / back_h;

    flat_view();
    glTranslatef(V(P_SHIFT_X), V(P_SHIFT_Y), 0.0f);
    glScalef(V(P_ZOOM) / aspect, V(P_ZOOM), 1.0f);
    glRotatef(V(P_TURN), 0.0f, 0.0f, 1.0f);
    glColor3f(V(P_KEEP), V(P_KEEP), V(P_KEEP));
    glBindTexture(GL_TEXTURE_2D, tex_back);
    glBegin(GL_QUADS);
    glTexCoord2f(0.0f, 0.0f); glVertex2f(-aspect, -1.0f);
    glTexCoord2f(s, 0.0f);    glVertex2f(aspect, -1.0f);
    glTexCoord2f(s, t);       glVertex2f(aspect, 1.0f);
    glTexCoord2f(0.0f, t);    glVertex2f(-aspect, 1.0f);
    glEnd();
}

static void draw_wave(float angle)
{
    float high = V(P_AMOUNT) * 0.4f, a = angle * (float)PI / 180.0f;
    float x, y;
    int i, j, k;

    for (j = 0; j < 16; j++) {
        glBegin(GL_TRIANGLE_STRIP);
        for (i = 0; i <= 24; i++)
            for (k = 1; k >= 0; k--) {
                x = i / 24.0f;
                y = (j + k) / 16.0f;
                at_picture(x, y);
                glVertex3f((x * 2.0f - 1.0f) * 4.0f / 3.0f, (y * 2.0f - 1.0f) * height(),
                           high * (float)(sin(x * 9.0 + a * 3.0) + sin(y * 7.0 + a * 2.0)) * 0.5f);
            }
        glEnd();
    }
}

/* Wedges of the picture, every other one turned over. */
static void draw_kaleidoscope(float angle)
{
    int n = 2 * (2 + (int)(V(P_AMOUNT) * 6.0f + 0.5f)), i;
    float step = (float)PI / n * 2.0f, turn = angle * (float)PI / 180.0f, a, at;

    glScalef((float)win_h / win_w, 1.0f, 1.0f);
    glBegin(GL_TRIANGLE_FAN);
    at_picture(0.5f, 0.5f);
    glVertex2f(0.0f, 0.0f);
    for (i = 0; i <= n; i++) {
        a = i * step;
        at = turn + (i & 1 ? step : 0.0f);
        at_picture(0.5f + 0.5f * (float)cos(at), 0.5f + 0.5f * (float)sin(at));
        glVertex2f(2.2f * (float)cos(a), 2.2f * (float)sin(a));
    }
    glEnd();
}

static void draw_tunnel(float angle)
{
    float a, z, move = angle / 90.0f, dark;
    int i, j, k;

    move -= (float)floor(move);
    glTranslatef(0.0f, 0.0f, 3.0f);
    glRotatef(angle * V(P_AMOUNT), 0.0f, 0.0f, 1.0f);
    for (j = 7; j >= 0; j--) {
        glBegin(GL_TRIANGLE_STRIP);
        for (i = 0; i <= 16; i++)
            for (k = 0; k < 2; k++) {
                a = i * (float)PI / 8.0f;
                z = (j + k - move) * 1.5f;
                dark = 1.0f - z / 12.0f;
                if (dark > 1.0f) dark = 1.0f;
                if (dark < 0.0f) dark = 0.0f;
                dark *= cur_light;
                glColor3f(V(P_BRIGHT) * V(P_RED) * dark, V(P_BRIGHT) * V(P_GREEN) * dark, V(P_BRIGHT) * V(P_BLUE) * dark);
                at_picture(i <= 8 ? i / 8.0f : 2.0f - i / 8.0f, (float)k);
                glVertex3f(1.3f * (float)cos(a), 1.3f * (float)sin(a), -z);
            }
        glEnd();
    }
}

/* A colour round the wheel, 0 to 1. */
static void wheel(float at, float light)
{
    at *= 2.0f * (float)PI;
    glColor3f(light * V(P_RED) * (0.6f + 0.4f * (float)cos(at)), light * V(P_GREEN) * (0.6f + 0.4f * (float)cos(at - 2.1f)),
              light * V(P_BLUE) * (0.6f + 0.4f * (float)cos(at + 2.1f)));
}

/* Liquid metal: a ball or a ring that waves run over, with the picture as
 * what it reflects. The points and normals are worked out here, turned, as
 * the reflection depends on how they face. */
#define AROUND 36
#define ALONG 22

static struct { float p[3], n[3], shine; } metal[ALONG + 1][AROUND + 1];

static void shape_metal(int ring, float angle)
{
    float a = angle * (float)PI / 180.0f, run = V(P_AMOUNT) * (ring ? 0.35f : 0.30f) * (1.0f + beat);
    /* The ring sways instead of turning over, so that its hole shows. */
    float turn = ring ? 0.75f * (float)sin(a * 0.6f) : a * 0.6f, tip = ring ? 0.55f * (float)sin(a * 0.41f + 1.0f) : 0.9f + a * 0.25f;
    float cy = (float)cos(turn), sy = (float)sin(turn), cx = (float)cos(tip), sx = (float)sin(tip);
    float su[AROUND + 1], cu[AROUND + 1], x, y, z, t, w, u[3], v[3], n[3], len;
    int i, j, k, i0, i1, j0, j1;

    for (i = 0; i <= AROUND; i++) {
        su[i] = (float)sin(i * 2.0 * PI / AROUND);
        cu[i] = (float)cos(i * 2.0 * PI / AROUND);
    }
    for (j = 0; j <= ALONG; j++) {
        float sv = (float)sin(j * (ring ? 2.0 : 1.0) * PI / ALONG), cv = (float)cos(j * (ring ? 2.0 : 1.0) * PI / ALONG);

        for (i = 0; i <= AROUND; i++) {
            if (ring) {
                x = cu[i]; y = su[i]; z = sv;
            } else {
                x = sv * cu[i]; y = cv; z = sv * su[i];
            }
            w = run * (float)(sin(x * 3.1 + a * 2.0) + sin(y * 2.7 - a * 1.6) + sin(z * 2.9 + a * 1.3 + x)) / 3.0f;
            if (ring) {
                t = 0.34f * (1.0f + 1.6f * w);
                x = (0.80f + t * cv) * cu[i];
                y = (0.80f + t * cv) * su[i];
                z = t * sv;
            } else {
                x *= 1.0f + w; y *= 1.0f + w; z *= 1.0f + w;
            }
            t = x * cy + z * sy;
            z = z * cy - x * sy;
            metal[j][i].p[0] = t;
            metal[j][i].p[1] = y * cx - z * sx;
            metal[j][i].p[2] = y * sx + z * cx;
        }
    }
    for (j = 0; j <= ALONG; j++)
        for (i = 0; i <= AROUND; i++) {
            i0 = i == 0 ? AROUND - 1 : i - 1;
            i1 = i == AROUND ? 1 : i + 1;
            j0 = j == 0 ? (ring ? ALONG - 1 : 0) : j - 1;
            j1 = j == ALONG ? (ring ? 1 : ALONG) : j + 1;
            for (k = 0; k < 3; k++) {
                u[k] = metal[j][i1].p[k] - metal[j][i0].p[k];
                v[k] = metal[j1][i].p[k] - metal[j0][i].p[k];
            }
            n[0] = u[1] * v[2] - u[2] * v[1];
            n[1] = u[2] * v[0] - u[0] * v[2];
            n[2] = u[0] * v[1] - u[1] * v[0];
            if (!ring && (j == 0 || j == ALONG))        /* a pole has no way round */
                for (k = 0; k < 3; k++) n[k] = metal[j][i].p[k];
            len = (float)sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
            if (len < 1e-6f) len = 1e-6f;
            for (k = 0; k < 3; k++) metal[j][i].n[k] = n[k] / len;
            /* A lamp up on the left, near the eye. */
            w = metal[j][i].n[0] * -0.36f + metal[j][i].n[1] * 0.48f + metal[j][i].n[2] * 0.80f;
            metal[j][i].shine = w > 0.0f ? (float)pow(w, 60.0) : 0.0f;
        }
}

static void metal_view(void)
{
    float size = V(P_SIZE) * (1.0f + 0.12f * beat) * 0.85f;

    deep_view();
    glScalef(size, size, size);
}

static void draw_metal(float light)
{
    int i, j, k;
    float *n, edge;

    metal_view();
    for (j = 0; j < ALONG; j++) {
        glBegin(GL_TRIANGLE_STRIP);
        for (i = 0; i <= AROUND; i++)
            for (k = 0; k < 2; k++) {
                n = metal[j + k][i].n;
                edge = light * (0.72f + 0.28f * n[1]);
                glColor3f(edge * V(P_RED), edge * V(P_GREEN), edge * V(P_BLUE));
                at_picture(0.5f + 0.48f * n[0], 0.5f + 0.48f * n[1]);
                glVertex3fv(metal[j + k][i].p);
            }
        glEnd();
    }
}

/* The lamp's highlight on the metal, added over it. */
static void draw_shine(float light)
{
    int i, j, k;
    float c;

    metal_view();
    glDisable(GL_TEXTURE_2D);
    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ONE);
    for (j = 0; j < ALONG; j++) {
        for (c = 0.0f, i = 0; i <= AROUND; i++) c += metal[j][i].shine + metal[j + 1][i].shine;
        if (c < 0.02f) continue;
        glBegin(GL_TRIANGLE_STRIP);
        for (i = 0; i <= AROUND; i++)
            for (k = 0; k < 2; k++) {
                c = metal[j + k][i].shine * light;
                glColor3f(c, c, c);
                glVertex3fv(metal[j + k][i].p);
            }
        glEnd();
    }
    glDisable(GL_BLEND);
    glEnable(GL_TEXTURE_2D);
}

/* A train of pictures, each a moment behind the one before on a path that
 * never quite repeats, and its mirror image. After ElectroPaint. */
static void draw_ribbons(float angle, float light)
{
    int n = 10 + (int)(V(P_AMOUNT) * 26.0f + 0.5f), i, side;
    float size = V(P_SIZE) * (1.0f + 0.25f * beat), t, far, dim, h = CUT ? 0.26f : 0.34f;

    for (i = n - 1; i >= 0; i--) {
        t = angle / 60.0f - i * 0.055f;
        far = 0.75f + 0.45f * (float)sin(t * 0.71f);
        dim = light * (1.0f - 0.75f * i / n);
        for (side = 0; side < 2; side++) {
            deep_view();
            if (side) glScalef(-1.0f, 1.0f, 1.0f);
            glRotatef(70.0f * t + 60.0f * (float)sin(t * 0.43f), 0.0f, 0.0f, 1.0f);
            glTranslatef(far, 0.0f, -0.02f * i);
            glRotatef(110.0f * (float)sin(t * 0.57f), 0.0f, 1.0f, 0.0f);
            glRotatef(140.0f * (float)sin(t * 0.37f + 1.0f), 1.0f, 0.0f, 0.0f);
            glScalef(size, size, size);
            wheel(t * 0.16f, dim * 1.0f);
            glBindTexture(GL_TEXTURE_2D, cur->tex);
            picture_quad(0.46f, h);
            glDisable(GL_TEXTURE_2D);
            wheel(t * 0.16f + 0.5f, dim);
            glBegin(GL_LINE_LOOP);
            glVertex2f(-0.46f, -h); glVertex2f(0.46f, -h);
            glVertex2f(0.46f, h);   glVertex2f(-0.46f, h);
            glEnd();
            glEnable(GL_TEXTURE_2D);
        }
    }
}

/* A sheet of rubber: points joined to their neighbours by springs and, more
 * weakly, to where they belong. */
#define RUB_X 24
#define RUB_Y 18

static struct { float d[3], v[3]; } rubber[RUB_Y + 1][RUB_X + 1];

static void poke(float x, float y, float strength)
{
    float dx, dy, g;
    int i, j;

    if (!(x >= -1.0f && x <= 2.0f && y >= -1.0f && y <= 2.0f)) return;
    for (j = 0; j <= RUB_Y; j++)
        for (i = 0; i <= RUB_X; i++) {
            dx = (float)i / RUB_X - x;
            dy = (float)j / RUB_Y - y;
            g = strength * (float)exp(-(dx * dx + dy * dy) * 40.0f);
            rubber[j][i].v[0] -= g * dx * 0.7f;
            rubber[j][i].v[1] -= g * dy * 0.7f;
            rubber[j][i].v[2] -= g * 0.16f;
        }
}

static void kick(float strength)
{
    if (!(strength > 0.0f)) return;
    if (strength > 1.0f) strength = 1.0f;
    if (strength > beat) beat = strength;
    if ((int)SET(P_SHAPE) == RUBBER) poke(0.2f + 0.6f * (float)drand48(), 0.2f + 0.6f * (float)drand48(), strength);
}

static void move_rubber(void)
{
    float loose = V(P_AMOUNT), pull = 0.30f - 0.18f * loose, home = 0.030f - 0.024f * loose, keep = 0.92f + 0.065f * loose, f;
    int i, j, k;

    for (j = 0; j <= RUB_Y; j++)
        for (i = 0; i <= RUB_X; i++)
            for (k = 0; k < 3; k++) {
                f = rubber[j][i == 0 ? 0 : i - 1].d[k] + rubber[j][i == RUB_X ? i : i + 1].d[k]
                    + rubber[j == 0 ? 0 : j - 1][i].d[k] + rubber[j == RUB_Y ? j : j + 1][i].d[k] - 4.0f * rubber[j][i].d[k];
                rubber[j][i].v[k] = (rubber[j][i].v[k] + pull * f - home * rubber[j][i].d[k]) * keep;
            }
    for (j = 0; j <= RUB_Y; j++)
        for (i = 0; i <= RUB_X; i++)
            for (k = 0; k < 3; k++) {
                f = rubber[j][i].d[k] + rubber[j][i].v[k];
                rubber[j][i].d[k] = f > 1.2f ? 1.2f : f < -1.2f ? -1.2f : f;
            }
}

static void draw_rubber(float angle, float light)
{
    float a = angle * (float)PI / 180.0f, c, x, y;
    int i, j, k, i0, i1, j0, j1;

    glRotatef(14.0f * (float)sin(a * 0.7f), 0.0f, 1.0f, 0.0f);
    glRotatef(9.0f * (float)sin(a * 0.5f + 1.0f), 1.0f, 0.0f, 0.0f);
    for (j = 0; j < RUB_Y; j++) {
        glBegin(GL_TRIANGLE_STRIP);
        for (i = 0; i <= RUB_X; i++)
            for (k = 1; k >= 0; k--) {
                x = (float)i / RUB_X;
                y = (float)(j + k) / RUB_Y;
                /* Slopes facing the lamp are lighter. */
                i0 = i == 0 ? 0 : i - 1; i1 = i == RUB_X ? i : i + 1;
                j0 = j + k == 0 ? 0 : j + k - 1; j1 = j + k == RUB_Y ? j + k : j + k + 1;
                c = 0.82f + 2.2f * (rubber[j + k][i1].d[2] - rubber[j + k][i0].d[2] - rubber[j1][i].d[2] + rubber[j0][i].d[2]);
                c = light * (c > 1.0f ? 1.0f : c < 0.25f ? 0.25f : c);
                glColor3f(c * V(P_RED), c * V(P_GREEN), c * V(P_BLUE));
                at_picture(x, y);
                glVertex3f((x * 2.0f - 1.0f) * 4.0f / 3.0f + rubber[j + k][i].d[0], (y * 2.0f - 1.0f) * height() + rubber[j + k][i].d[1],
                           rubber[j + k][i].d[2]);
            }
        glEnd();
    }
}

/* A place past the picture's edge, folded back into it. */
static float fold(float x)
{
    return x < 0.0f ? -x : x > 1.0f ? 2.0f - x : x;
}

/* Quiet ones. */

/* The picture over still water that shifts a little. */
#define SHORE (-0.25f)

static void draw_lake(float angle, float light, float wide)
{
    float a = angle * (float)PI / 180.0f, zoom = 1.0f / (V(P_SIZE) < 1.0f ? 1.0f : V(P_SIZE));
    float across = zoom * (wide < WIDE ? 1.0f : WIDE / wide), high, low, p, y, t, dim, move, x;
    float chop = 0.004f + 0.05f * V(P_AMOUNT) + 0.05f * beat;
    int i, j, k;

    if (across > 1.0f) across = 1.0f;
    /* What is above the shore, in shape: the width shows `across` of it. */
    high = across * (1.0f - SHORE) * 0.5f * (CUT ? WIDE : 4.0f / 3.0f) / wide;
    if (high > 0.95f) high = 0.95f;
    low = 0.5f - high * 0.5f;
    onto(WIDE);
    flat_view();
    glBegin(GL_QUADS);
    at_picture(0.5f - across * 0.5f, low);        glVertex2f(-1.0f, SHORE);
    at_picture(0.5f + across * 0.5f, low);        glVertex2f(1.0f, SHORE);
    at_picture(0.5f + across * 0.5f, low + high); glVertex2f(1.0f, 1.0f);
    at_picture(0.5f - across * 0.5f, low + high); glVertex2f(-1.0f, 1.0f);
    glEnd();
    for (j = 0; j < 36; j++) {
        glBegin(GL_TRIANGLE_STRIP);
        for (i = 0; i <= 10; i++)
            for (k = 0; k < 2; k++) {
                p = (j + k) / 36.0f;
                p *= p;                 /* finer towards the shore, as far off */
                x = i / 10.0f;
                y = SHORE + (-1.0f - SHORE) * p;
                move = chop * (0.15f + p) * (float)(sin(16.0 / (p + 0.2) + a * 1.7 + x * 2.0) + 0.6 * sin(23.0 / (p + 0.25) - a * 1.1 - x * 5.0));
                t = low + high * fold(1.15f * p * (1.0f + SHORE) / (1.0f - SHORE) + move * 0.8f + 0.01f);
                dim = light * (0.70f - 0.45f * p) * (1.0f + 5.0f * move);
                if (dim < 0.0f) dim = 0.0f;
                glColor3f(0.75f * dim * V(P_RED), 0.88f * dim * V(P_GREEN), dim * V(P_BLUE));
                at_picture(fold(0.5f + (x - 0.5f) * across + move * 0.5f), t);
                glVertex2f(x * 2.0f - 1.0f, y);
            }
        glEnd();
    }
}

/* The whole output as slow silk: the picture flows within it. */
static void draw_silk(float angle, float light, float wide)
{
    float a = angle * (float)PI / 180.0f * 0.35f, far = 0.02f + 0.13f * V(P_AMOUNT), zoom = 0.5f / (0.5f + 0.5f * V(P_SIZE));
    float x, y, u, v, c;
    int i, j, k;

    onto(wide);
    flat_view();
    for (j = 0; j < 18; j++) {
        glBegin(GL_TRIANGLE_STRIP);
        for (i = 0; i <= 24; i++)
            for (k = 1; k >= 0; k--) {
                x = i / 24.0f;
                y = (j + k) / 18.0f;
                u = (float)(sin(y * 5.1 + a) + sin(x * 3.7 + y * 2.3 - a * 0.73));
                v = (float)(sin(x * 4.3 - a * 0.81) + sin(y * 3.1 - x * 2.9 + a * 0.57));
                /* Folds that face the light, and those that do not. */
                c = 0.78f + (0.10f + 0.12f * V(P_AMOUNT) + 0.10f * beat) * (float)(sin(x * 6.0 + u * 1.6 + a * 0.9) * cos(y * 4.0 + v * 1.6));
                c = light * (c > 1.0f ? 1.0f : c);
                glColor3f(c * V(P_RED), c * V(P_GREEN), c * V(P_BLUE));
                at_picture(fold(0.5f + (x - 0.5f) * 2.0f * zoom + far * u * 0.5f), fold(0.5f + (y - 0.5f) * 2.0f * zoom + far * v * 0.5f));
                glVertex2f(x * 2.0f - 1.0f, y * 2.0f - 1.0f);
            }
        glEnd();
    }
}

/* Round, soft-edged pictures that rise and sway, some near, some far. */
static void draw_bubbles(float angle, float light, float wide)
{
    int n = 7 + (int)(V(P_AMOUNT) * 17.0f + 0.5f), i, j, k;
    float a = angle * (float)PI / 180.0f, x, y, size, near, rest, c, s, d, dim;
    static float at[3] = { 0.0f, 0.82f, 1.0f }, bright[3] = { 0.80f, 1.0f, 0.0f };

    onto(1.0f);
    flat_view();
    glScalef(1.0f / wide, 1.0f, 1.0f);
    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ONE);
    for (i = 0; i < n; i++) {
        /* Numbers of its own that look like chance. */
        near = (float)fmod(i * 0.61803 + 0.31, 1.0);
        rest = (float)fmod(i * 0.75488 + 0.12, 1.0);
        size = (0.12f + 0.26f * near * near) * V(P_SIZE) * (1.0f + 0.15f * beat);
        y = (float)fmod(rest + a * (0.018 + 0.030 * near) + 1000.0, 1.0);
        y = (y * 2.0f - 1.0f) * (1.0f + size);
        x = ((float)fmod(i * 0.56984 + 0.07, 1.0) * 2.0f - 1.0f) * wide + 0.10f * (float)sin(a * (0.21 + 0.2 * rest) + i);
        dim = light * (0.85f - 0.45f * near);
        for (k = 0; k < 2; k++) {
            glBegin(GL_TRIANGLE_STRIP);
            for (j = 0; j <= 20; j++) {
                c = (float)cos(j * PI / 10.0);
                s = (float)sin(j * PI / 10.0);
                d = dim * bright[k];
                glColor3f(d * V(P_RED), d * V(P_GREEN), d * V(P_BLUE));
                at_picture(0.5f + 0.5f * at[k] * c, 0.5f + 0.5f * at[k] * s);
                glVertex2f(x + size * at[k] * c, y + size * at[k] * s);
                d = dim * bright[k + 1];
                glColor3f(d * V(P_RED), d * V(P_GREEN), d * V(P_BLUE));
                at_picture(0.5f + 0.5f * at[k + 1] * c, 0.5f + 0.5f * at[k + 1] * s);
                glVertex2f(x + size * at[k + 1] * c, y + size * at[k + 1] * s);
            }
            glEnd();
        }
    }
    glDisable(GL_BLEND);
}

/* Curtains of light. The picture gives them their colours. */
static void draw_aurora(float angle, float light)
{
    float a = angle * (float)PI / 180.0f * 0.5f, x, sway, base, high, c;
    static float up[4] = { -0.06f, 0.0f, 0.35f, 1.0f }, glow[4] = { 0.0f, 1.0f, 0.45f, 0.0f };
    int n = 2 + (int)(V(P_AMOUNT) * 3.0f + 0.5f), i, j, k, m, pass;

    onto(WIDE);
    flat_view();
    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ONE);
    for (pass = 0; pass < 2; pass++) {
        /* Some light of their own, so that a dark picture has curtains too. */
        if (pass == 0) glDisable(GL_TEXTURE_2D);
        else glEnable(GL_TEXTURE_2D);
        for (m = 0; m < n; m++)
            for (k = 0; k < 3; k++) {
                glBegin(GL_TRIANGLE_STRIP);
                for (i = 0; i <= 40; i++) {
                    x = i / 40.0f;
                    sway = (float)(sin(x * 5.0 + a * 0.9 + m * 2.1) + 0.5 * sin(x * 11.0 - a * 1.3 + m));
                    base = -0.55f + 0.32f * m + 0.13f * sway;
                    high = V(P_SIZE) * (0.75f + 0.25f * (float)sin(x * 7.0 - a * 0.7 + m * 1.3)) * (1.0f + 0.3f * beat);
                    c = light * (pass ? 0.9f : 0.22f) * (0.55f + 0.45f * (float)sin(x * 13.0 + a * 1.9 + m * 4.0 + 2.0 * sway)) * (1.0f - 0.15f * m);
                    for (j = 0; j < 2; j++) {
                        wheel(0.36f + 0.11f * m + 0.17f * up[k + j] + 0.03f * sway, c * glow[k + j]);
                        at_picture(fold(x + 0.03f * sway), 0.25f + 0.12f * m + 0.12f * up[k + j]);
                        glVertex2f(x * 2.2f - 1.1f + 0.05f * sway, base + high * up[k + j]);
                    }
                }
                glEnd();
            }
    }
    glDisable(GL_BLEND);
}

/* Deep blue to purple, as every backdrop was. */
static void draw_backdrop(void)
{
    float c = V(P_BACKDROP);

    flat_view();
    glDisable(GL_TEXTURE_2D);
    glBegin(GL_QUADS);
    glColor3f(0.45f * c, 0.10f * c, 0.55f * c); glVertex2f(-1.0f, -1.0f);
    glColor3f(0.30f * c, 0.08f * c, 0.60f * c); glVertex2f(1.0f, -1.0f);
    glColor3f(0.00f, 0.02f * c, 0.20f * c);     glVertex2f(1.0f, 1.0f);
    glColor3f(0.02f * c, 0.00f, 0.12f * c);     glVertex2f(-1.0f, 1.0f);
    glEnd();
    glEnable(GL_TEXTURE_2D);
}

static void draw_shape(int shape, float angle)
{
    static float face[6][4] = {
        { 0, 0, 1, 0 }, { 90, 0, 1, 0 }, { 180, 0, 1, 0 }, { 270, 0, 1, 0 }, { 90, 1, 0, 0 }, { -90, 1, 0, 0 }
    };
    float size = V(P_SIZE) * (1.0f + 0.12f * beat), light = V(P_BRIGHT) * cur_light, wide = (float)win_w / win_h;
    int n, i, j;

    glColor3f(light * V(P_RED), light * V(P_GREEN), light * V(P_BLUE));
    glBindTexture(GL_TEXTURE_2D, cur->tex);
    onto(WIDE);
    switch (shape) {
    case FULL:                     /* full */
        flat_view();
        if (!CUT) picture_quad(size, size);
        else if (wide < WIDE) picture_quad(size, size * wide / WIDE);
        else picture_quad(size * WIDE / wide, size);
        break;
    case SPIN:                     /* spin: the amount tips it over as well */
        deep_view();
        glScalef(size, size, size);
        glRotatef(angle, 0.0f, 1.0f, 0.0f);
        glRotatef(angle * V(P_AMOUNT), 0.0f, 0.0f, 1.0f);
        picture_quad(4.0f / 3.0f, height());
        break;
    case CUBE:                     /* cube */
        deep_view();
        glScalef(size * 0.7f, size * 0.7f, size * 0.7f);
        glRotatef(20.0f + angle * V(P_AMOUNT), 1.0f, 0.0f, 0.0f);
        glRotatef(angle, 0.0f, 1.0f, 0.0f);
        glEnable(GL_CULL_FACE);
        onto(1.0f);
        for (i = 0; i < 6; i++) {
            glPushMatrix();
            glRotatef(face[i][0], face[i][1], face[i][2], face[i][3]);
            glTranslatef(0.0f, 0.0f, 1.0f);
            picture_quad(1.0f, 1.0f);
            glPopMatrix();
        }
        glDisable(GL_CULL_FACE);
        break;
    case TILES:                     /* tiles: 2 x 2 to 8 x 8 */
        n = 2 + (int)(V(P_AMOUNT) * 6.0f + 0.5f);
        onto(wide);
        for (j = 0; j < n; j++)
            for (i = 0; i < n; i++) {
                flat_view();
                glTranslatef((2 * i + 1.0f) / n - 1.0f, (2 * j + 1.0f) / n - 1.0f, 0.0f);
                picture_quad(size / n, size / n);
            }
        break;
    case WAVE:
        deep_view();
        glScalef(size, size, 1.0f);
        draw_wave(angle);
        break;
    case KALEIDOSCOPE:
        flat_view();
        glScalef(size, size, 1.0f);
        onto(1.0f);
        draw_kaleidoscope(angle);
        break;
    case TUNNEL:
        deep_view();
        glScalef(size, size, 1.0f);
        draw_tunnel(angle);
        break;
    case BLOB:
    case RING:
        onto(4.0f / 3.0f);
        draw_metal(light);
        break;
    case RIBBONS:
        draw_ribbons(angle, light);
        break;
    case RUBBER:
        deep_view();
        glScalef(size * 0.9f, size * 0.9f, size * 0.9f);
        draw_rubber(angle, light);
        break;
    case LAKE:
        draw_lake(angle, light, wide);
        break;
    case SILK:
        draw_silk(angle, light, wide);
        break;
    case BUBBLES:
        draw_bubbles(angle, light, wide);
        break;
    case AURORA:
        draw_aurora(angle, light);
        break;
    }
}

/* A field where its lines belong: a quarter of a field's line up or down from
 * the middle, or the picture bobs. */
static void draw_field(int shape, int k, float light, float angle)
{
    cur = &field[k];
    cur_light = light;
    cur_line = k == HD ? 0.0f : k == (ON(P_SWAP) ? 1 : 0) ? 0.25f : -0.25f;
    draw_shape(shape, angle);
}

/* The newest field; or, smooth, both at half light each, so that a thin line
 * that only one of them has does not flicker. */
static void draw_one(int shape, float light, int add, float angle)
{
    int metal = shape == BLOB || shape == RING, deep = metal || shape == WAVE || shape == RUBBER;
    int many = shape == RIBBONS || shape == BUBBLES || shape == AURORA;     /* one field does */
    int k = hd && field[HD].have ? HD : newest;

    if (!field[k].have) return;
    if (deep) {                 /* what folds over itself */
        glEnable(GL_DEPTH_TEST);
        glDepthFunc(GL_LEQUAL);
        glClear(GL_DEPTH_BUFFER_BIT);
    }
    if (metal) shape_metal(shape == RING, angle);
    glBlendFunc(GL_ONE, GL_ONE);
    if (add) glEnable(GL_BLEND);
    if (k != HD && !many && !rough && ON(P_SMOOTH) && field[0].have && field[1].have) {
        draw_field(shape, 0, 0.5f * light, angle);
        glEnable(GL_BLEND);
        draw_field(shape, 1, 0.5f * light, angle);
    } else {
        draw_field(shape, k, light, angle);
    }
    glDisable(GL_BLEND);
    if (metal) draw_shine(light * V(P_BRIGHT));
    glDisable(GL_DEPTH_TEST);
}

static void draw_picture(float angle)
{
    int shape = (int)V(P_SHAPE);

    if (melted >= 1.0f) {
        draw_one(shape, 1.0f, 0, angle);
    } else {
        draw_one(last_shape, 1.0f - melted, 0, angle);
        draw_one(shape, melted, 1, angle);
    }
}

/* ---- Glow: the picture drawn small, its lights kept, blurred, and laid over
 * the whole. Small, it costs little. */
#define GLOW_W 128
#define GLOW_H 96

static void glow_quad(float dx, float dy)
{
    float s = (float)GLOW_W / glow_w, t = (float)GLOW_H / glow_h;

    glBegin(GL_QUADS);
    glTexCoord2f(0.0f, 0.0f); glVertex2f(-1.0f + dx, -1.0f + dy);
    glTexCoord2f(s, 0.0f);    glVertex2f(1.0f + dx, -1.0f + dy);
    glTexCoord2f(s, t);       glVertex2f(1.0f + dx, 1.0f + dy);
    glTexCoord2f(0.0f, t);    glVertex2f(-1.0f + dx, 1.0f + dy);
    glEnd();
}

static void take_glow(void)
{
    glReadBuffer(target);
    glBindTexture(GL_TEXTURE_2D, tex_glow);
    glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, GLOW_W, GLOW_H);
}

static void make_glow(float angle)
{
    static float way[2][4][2] = { { { 1, 1 }, { -1, 1 }, { 1, -1 }, { -1, -1 } }, { { 1.4f, 0 }, { -1.4f, 0 }, { 0, 1.4f }, { 0, -1.4f } } };
    float far;
    int round, i;

    glViewport(0, 0, GLOW_W, GLOW_H);
    glScissor(0, 0, GLOW_W, GLOW_H);
    glEnable(GL_SCISSOR_TEST);
    glClear(GL_COLOR_BUFFER_BIT);
    rough = 1;
    draw_picture(angle);
    rough = 0;
    take_glow();
    flat_view();
    glEnable(GL_BLEND);
    glBlendFunc(GL_DST_COLOR, GL_ZERO);         /* by itself: the dark goes darker */
    glColor3f(1.0f, 1.0f, 1.0f);
    glow_quad(0.0f, 0.0f);
    take_glow();
    glBlendFunc(GL_ONE, GL_ONE);
    glColor3f(0.25f, 0.25f, 0.25f);
    for (round = 0; round < 5; round++) {
        far = 0.8f + round;
        glClear(GL_COLOR_BUFFER_BIT);
        for (i = 0; i < 4; i++) glow_quad(way[round & 1][i][0] * far * 2.0f / GLOW_W, way[round & 1][i][1] * far * 2.0f / GLOW_H);
        take_glow();
    }
    glDisable(GL_BLEND);
    glClear(GL_COLOR_BUFFER_BIT);
    glDisable(GL_SCISSOR_TEST);
    glViewport(0, 0, win_w, win_h);
}

static void draw(float angle)
{
    glDrawBuffer(target);
    glViewport(0, 0, win_w, win_h);
    glDisable(GL_BLEND);
    glEnable(GL_TEXTURE_2D);
    glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_MODULATE);
    if (V(P_GLOW) > 0.01f && win_w >= GLOW_W && win_h >= GLOW_H) make_glow(angle);
    glClear(GL_COLOR_BUFFER_BIT);
    if (ON(P_TRAILS)) draw_trails();
    else if (V(P_BACKDROP) > 0.0f) draw_backdrop();
    draw_picture(angle);
    if (ON(P_TRAILS)) {
        glReadBuffer(target);
        glBindTexture(GL_TEXTURE_2D, tex_back);
        glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, win_w, win_h);
    }
    /* After the trails, so that these do not feed on themselves. */
    if (V(P_GLOW) > 0.01f && win_w >= GLOW_W && win_h >= GLOW_H) {
        flat_view();
        glEnable(GL_BLEND);
        glBlendFunc(GL_ONE, GL_ONE);
        glBindTexture(GL_TEXTURE_2D, tex_glow);
        glColor3f(V(P_GLOW), V(P_GLOW), V(P_GLOW));
        glow_quad(0.0f, 0.0f);
        glDisable(GL_BLEND);
    }
    if (V(P_FADE) > 0.0f) {
        flat_view();
        glDisable(GL_TEXTURE_2D);
        glEnable(GL_BLEND);
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
        glColor4f(0.0f, 0.0f, 0.0f, V(P_FADE));
        glRectf(-1.0f, -1.0f, 1.0f, 1.0f);
    }
}

/* Bring what the picture is drawn with dt seconds nearer to what is set. */
static void glide(float dt)
{
    float over = SET(P_GLIDE), part = over < 0.05f ? 1.0f : 1.0f - (float)exp(-4.0f * dt / over), turn;
    int i, k;

    for (i = 0; i < PARAMS; i++) {
        if (par[i].kind != SLIDER) continue;
        par[i].at += (SET(i) - par[i].at) * part;
        if (fabs(SET(i) - par[i].at) < 0.001 * (par[i].high - par[i].low)) par[i].at = SET(i);
        V(i) = par[i].at;
    }
    if (SET(P_SHAPE) != V(P_SHAPE)) {
        last_shape = (int)V(P_SHAPE);
        V(P_SHAPE) = SET(P_SHAPE);
        melted = 0.0f;
    }
    melted = over < 0.05f ? 1.0f : melted + dt / over;
    if (melted > 1.0f) melted = 1.0f;
    /* The colours go round once a minute. */
    hue = (float)fmod(hue + dt / 60.0, 1.0);
    for (k = 0; k < 3; k++) {
        turn = 0.60f + 0.40f * (float)cos(2.0 * PI * (hue - k / 3.0));
        V(P_RED + k) *= 1.0f - V(P_HUE) + V(P_HUE) * turn;
    }
}

/* ------------------------------------------------------------ main loop */

static void handle_x(void)
{
    XtInputMask m;
    XEvent e;

    while ((m = XtAppPending(app)) != 0 && !quit) {
        if (!(m & XtIMXEvent)) {
            XtAppProcessEvent(app, m);
            continue;
        }
        XtAppNextEvent(app, &e);
        if (e.xany.window != win) {
            XtDispatchEvent(&e);
        } else if (e.type == ConfigureNotify) {
            if (e.xconfigure.width != win_w || e.xconfigure.height != win_h) {
                win_w = e.xconfigure.width > MAX_WIN ? MAX_WIN : e.xconfigure.width;
                win_h = e.xconfigure.height > MAX_WIN ? MAX_WIN : e.xconfigure.height;
                if (hidden && !size_hidden()) die("no pbuffer of that size: try -W");
                size_output();
            }
        } else if (e.type == ButtonPress) {
            poke((float)e.xbutton.x / win_w, 1.0f - (float)e.xbutton.y / win_h, 1.0f);
        } else if (e.type == MotionNotify) {
            poke((float)e.xmotion.x / win_w, 1.0f - (float)e.xmotion.y / win_h, 0.3f);
        } else if (e.type == ClientMessage && (Atom)e.xclient.data.l[0] == wm_delete) {
            quit = 1;
        }
    }
}

/* Everything that moves goes on to time t; then the picture. */
static void put_picture(double t)
{
    static double last = 0.0, angle = 0.0, steps = 0.0;
    double dt = last == 0.0 || t - last > 0.5 ? 1.0 / 60.0 : t - last;

    last = t;
    glide((float)dt);
    angle = fmod(angle + V(P_SPEED) * dt * (1.0 + 3.0 * beat), 36000000.0);
    beat *= (float)exp(-5.0 * dt);
    if (beat < 0.01f) beat = 0.0f;
    for (steps += dt * 60.0; steps >= 1.0; steps -= 1.0)
        if ((int)V(P_SHAPE) == RUBBER || melted < 1.0f) move_rubber();
    draw((float)angle);
    if (hidden) show_hidden();
    glXSwapBuffers(dpy, win);
    if (hidden) draw_there();
}

/* The HD input on or off, as its switch says. The board rests meanwhile. */
static void choose_input(void)
{
    DMbuffer b[2];
    int k;

    if (ON(P_HD) == hd) return;
    if (!hd) {
        hd_number = 0;
        hd_wrong = NULL;
        if (hd_newest() < 0) {
            set_param(P_HD, 0.0f);
            osc_send(P_HD);
            return;
        }
        field[HD].have = 0;
        vlEndTransfer(svr, path);
        newest_pictures(b);
        for (k = 0; k < 2; k++)
            if (b[k] != NULL) dmBufferFree(b[k]);
        hd = 1;
    } else {
        hd = 0;
        if (vlBeginTransfer(svr, path, 0, NULL) < 0) die_vl("vlBeginTransfer");
    }
}

static void run(void)
{
    DMbuffer b[2];
    struct timeval tv;
    fd_set r;
    char text[160], from[32];
    double t, since, taken = 0.0;
    int vfd, xfd = ConnectionNumber(dpy), top_fd, drawn = 0, came, count = 0, hold, shown = 0, k, n, frames = 0, first = 1;

    if (vlPathGetFD(svr, path, &vfd) < 0) die_vl("vlPathGetFD");
    if (vlBeginTransfer(svr, path, 0, NULL) < 0) die_vl("vlBeginTransfer");
    since = now();
    while (!quit) {
        handle_x();
        read_osc();
        choose_input();
        show_values();
        tell_syphon(0);
        t = now();
        if (t - since >= 1.0) {
            from[0] = 0;
            if (hd) sprintf(from, " (HD: %.0f new)", frames / (t - since));
            if (hd_wrong != NULL) strcpy(text, hd_wrong);
            else if (drawn == 0) strcpy(text, "No video is arriving");
            else if (osc_fd < 0) sprintf(text, "%.0f pictures a second%s.  No OSC: port %d is taken", drawn / (t - since), from, listen_port);
            else sprintf(text, "Version %d.  %.0f pictures a second%s.  OSC in %d, out %s:%d", VERSION, drawn / (t - since), from,
                         listen_port, inet_ntoa(osc_to.sin_addr), (int)ntohs(osc_to.sin_port));
            set_status(text);
            drawn = frames = 0;
            since = t;
        }
        hold = (int)(V(P_STUTTER) + 0.5f);
        if (hd) {
            /* Whether or not there is a new one, what is done to it goes on:
             * the swap waits for the screen, so this runs at its rate. */
            if ((n = hd_newest()) < 0) {
                set_param(P_HD, 0.0f);
                osc_send(P_HD);
                continue;
            }
            if (n != 0 && n != hd_number && (!field[HD].have || (!ON(P_FREEZE) && t - taken >= (hold - 1) / 60.0)) && hd_take(n)) {
                upload(hd_pixels, HD_W, HD_H, &field[HD]);
                frames++;
                taken = t;
            }
            put_picture(now());
            if (first) check_gl("drawing");
            first = 0;
            drawn++;
            continue;
        }
        if ((came = newest_pictures(b)) != 0) {
            /* Freeze and stutter keep the picture; what is done to it goes on.
             * Stutter lets two through, one of each kind. */
            if (hold < 2) hold = 1;
            count = (count + came) % hold;
            for (k = 0; k < 2; k++) {
                if (b[k] == NULL) continue;
                if (field[k].have && (ON(P_FREEZE) || count >= 2 || (k != newest && !ON(P_SMOOTH)))) dmBufferFree(b[k]);
                else upload_field(b[k], &field[k]);
            }
            if (ON(P_FREEZE) || count >= 2) newest = shown;
            shown = newest;
            put_picture(now());
            if (first) check_gl("drawing");
            first = 0;
            drawn++;
            continue;
        }
        XFlush(dpy);
        FD_ZERO(&r);
        FD_SET(vfd, &r);
        FD_SET(xfd, &r);
        top_fd = vfd > xfd ? vfd : xfd;
        if (osc_fd >= 0) {
            FD_SET(osc_fd, &r);
            if (osc_fd > top_fd) top_fd = osc_fd;
        }
        tv.tv_sec = 0;
        tv.tv_usec = 50000;     /* the panel has timers of its own */
        select(top_fd + 1, &r, NULL, NULL, &tv);
    }
}

static void usage(void)
{
    fprintf(stderr, "usage: o2fx [-l port] [-o host:port] [-n node] [-s WxH] [-S] [-W]\n");
    exit(2);
}

int main(int argc, char **argv)
{
    char *to = "192.168.0.1:9001";
    int c, i;

    for (i = 0; i < PARAMS; i++) SET(i) = par[i].at = V(i) = par[i].start;
    load_presets();
    while ((c = getopt(argc, argv, "l:o:n:s:SW")) != -1) {
        switch (c) {
        case 'l': listen_port = atoi(optarg); if (listen_port < 1 || listen_port > 65535) usage(); break;
        case 'o': to = optarg; break;
        case 'n': node = atoi(optarg); break;
        case 's':
            if (sscanf(optarg, "%dx%d", &win_w, &win_h) != 2 || win_w < 64 || win_h < 64 || win_w > MAX_WIN || win_h > MAX_WIN)
                usage();
            break;
        case 'S': syphon = 0; break;
        case 'W': by_window = 1; break;
        default: usage();
        }
    }
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);
    signal(SIGHUP, on_signal);

    argc = 1;                   /* Xt would take -n for -name */
    open_panel(&argc, argv);
    open_osc(to);
    open_output();
    open_video();
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    for (i = 0; i < 2; i++) field[i].tex = make_texture(vid_w, vid_h, &field[i].tex_w, &field[i].tex_h);
    field[HD].tex = make_texture(HD_W, HD_H, &field[HD].tex_w, &field[HD].tex_h);
    tex_glow = make_texture(GLOW_W, GLOW_H, &glow_w, &glow_h);
    open_hidden();
    size_output();
    run();
    if (hidden) iris_call(HD_CALL, OUT_SHOW, 0, 0, 0, 0);
    tell_syphon(1);
    close_video();
    return 0;
}
