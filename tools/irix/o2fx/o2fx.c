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
 *   /show/auto N                        goes through the presets, 0 off, or
 *                                       every 4, 8, 16 or 32 beats: 1 to 4
 *   /title TEXT                         the words of Chrome titles; | starts a line
 *   /mesh/levels L L ...                levels for the sound mesh, up to 32
 *   /mesh/level/N L                     one of them, N from 1
 * /picture/hd 1 takes the picture from IRIS in 1024x576 whole frames, not from
 * the video board. /finish/glide is how long a slider or a preset takes to
 * get where it is sent; shapes melt into each other over that time.
 *   /input/next                         the machine's next video source
 *   /input/select N                     its source N, from 1
 *   /input/name TEXT                    the source called that in IRIS
 *   /input/list                         sends /input/item N TEXT for each
 * IRIS changes the source, for the video board too. The one that is on is
 * sent as /input/current TEXT when it changes and on /refresh.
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
#include <Xm/TextF.h>
#include <Xm/ToggleB.h>
#include <Xm/Protocols.h>
#include <dmedia/audio.h>
#include <dmedia/dmedia.h>
#include <dmedia/dm_params.h>
#include <dmedia/dm_image.h>
#include <dmedia/dm_buffer.h>
#include <dmedia/vl.h>
#include <GL/gl.h>
#include <GL/glu.h>
#include <GL/glx.h>

#define VERSION 25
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
#define IN_CHOOSE 5
#define IN_NAMED 6
#define IN_NAME 7
#define HD_NEED_PAGE 0x3000
#define HD_STRIP 32             /* rows at a time: as many pages, which the TLB holds */

/* ------------------------------------------------------------- controls */

enum { SLIDER, SWITCH, CHOICE };
enum { FULL, SHATTER, CUBE, KALEIDOSCOPE, RUBBER, PARTICLES, LAKE, AURORA, SLITS, BLOCK, RIBBONS, FAN,
       NET, MESH, CITY, WORMHOLE, MORPH, TITLES, SHAPES };
static char *shape_name[SHAPES] = {
    "Full", "Shatter", "Cube", "Kaleidoscope", "Rubber", "Particles", "Lake", "Aurora", "Slit scan", "Time block",
    "Ribbons", "Blades", "Vmesh", "Sound mesh", "City", "Wormhole", "Morph", "Chrome titles"
};

enum { SWAY, STILL, OVER, STREETS, VIEWS };
enum { PLAIN, VIVID, WINDOWS, WALLS };         /* what City does to the picture */
static char *view_name[VIEWS] = { "Sway", "Still", "Fly over", "Streets" };
#define AUTOS   5
static char *auto_name[AUTOS] = { "Off", "Every 4 beats", "Every 8 beats", "Every 16 beats", "Every 32 beats" };
static char *walls_name[WALLS] = { "Plain video", "Vivid video", "Lit windows" };

enum {
    P_BRIGHT, P_RED, P_GREEN, P_BLUE, P_MIRROR, P_FLIP, P_FREEZE, P_SMOOTH, P_CROP, P_SWAP, P_HD,
    P_SHAPE, P_VIEW, P_WALLS, P_SIZE, P_SPEED, P_AMOUNT, P_BACKDROP,
    P_TRAILS, P_KEEP, P_ZOOM, P_TURN, P_SHIFT_X, P_SHIFT_Y,
    P_MOSAIC, P_POSTER, P_STUTTER, P_GLOW, P_RAYS, P_HUE, P_GLIDE, P_FADE,
    P_AUTO,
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
    { "Shape", "View", "/shape/view", CHOICE, 0.0, VIEWS - 1, 0.0 },
    { "Shape", "City walls", "/shape/walls", CHOICE, 0.0, WALLS - 1, 0.0 },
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
    { "Finish", "Light rays", "/finish/rays", SLIDER, 0.0, 1.0, 0.0 },
    { "Finish", "Colour drift", "/finish/colours", SLIDER, 0.0, 1.0, 0.0 },
    { "Finish", "Glide", "/finish/glide", SLIDER, 0.0, 10.0, 0.0 },
    { "Finish", "Fade out", "/finish/fade", SLIDER, 0.0, 1.0, 0.0 },
    { "Show", "Autopilot", "/show/auto", CHOICE, 0.0, AUTOS - 1, 0.0 }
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
static Widget top, store_button, beat_button, status_area;
static Display *dpy;
static Window win;
static GLXContext ctx;
static Atom wm_delete;
static GLuint tex_back;
static GLuint tex_glow;
static GLuint tex_rays;
static GLuint tex_half = 0;     /* the aurora, drawn at half the size */
static int half_w, half_h;
static int past_new = 0;        /* the video has a picture the past does not */
static float past_due = 0.0f;   /* 60ths of a second since it took one */
static int have_half = 0;       /* this picture's is in there */
#define GLOW_W 128              /* the glow is made this small */
#define GLOW_H 96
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
static void next_solid(void);
static void hit_glass(float strength);
static int title_stale = 1;     /* the panel does not show the title yet */
static Widget title_field;

static void set_title(const char *text);
static char *title_now(void);
static void osc_send_text(const char *address, int n, const char *text);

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

/* The autopilot goes from preset to preset, and stays on through them. */
static float auto_beats = 0.0f;         /* since it last did */
static double auto_heard = -10.0;       /* the last beat */
static double auto_melt = -10.0;        /* when it last did */
static int preset_on = 0;

static void recall_preset(int n)
{
    int i;

    if (n < 0 || n >= PRESETS || !preset_used[n]) return;
    for (i = 0; i < PARAMS; i++)
        if (i != P_AUTO) set_param(i, preset[n][i]);
    preset_on = n;
    auto_beats = 0.0f;
    send_all();
}

static void autopilot(double t, double dt)
{
    float was;
    int k, n;

    if (!ON(P_AUTO)) {
        auto_beats = 0.0f;
        return;
    }
    /* With no beats, 120 a minute. */
    if (t - auto_heard > 3.0) auto_beats += (float)(2.0 * dt);
    if (auto_beats < (float)(2 << (int)SET(P_AUTO))) return;
    for (k = 1; k < PRESETS; k++) {
        n = (preset_on + k) % PRESETS;
        /* Words are for when they are wanted. */
        if (!preset_used[n] || (int)preset[n][P_SHAPE] == TITLES) continue;
        was = SET(P_GLIDE);
        recall_preset(n);
        set_param(P_GLIDE, was);      /* as slow as it was set */
        osc_send(P_GLIDE);
        auto_melt = t;
        return;
    }
}

/* Where the text at `at` ends, with its padding; -1 if it does not. */
static int osc_text(const char *m, int len, int at)
{
    while (at < len && m[at]) at++;
    if (at >= len) return -1;
    at = (at + 4) & ~3;
    return at <= len ? at : -1;
}

static void input_choose(int n);
static void input_named(const char *name, int len);
static void input_list(void);
static void input_tell(void);
static void kick(float strength);
static void poke(float x, float y, float strength);

/* Levels of sound, low notes first, for the sound mesh. */
#define BANDS 32
static float band[BANDS];
static int bands = 0;           /* how many there are */
static double band_time = -10.0;        /* when one last came */
static double osc_time = -10.0;         /* and over OSC */

static void set_band(int n, float v)
{
    if (n < 0 || n >= BANDS) return;
    if (now() - band_time > 1.0) {      /* a new start */
        memset(band, 0, sizeof band);
        bands = 0;
    }
    band_time = now();
    if (n >= bands) bands = n + 1;
    band[n] = !(v > 0.0f) ? 0.0f : v > 1.0f ? 1.0f : v;         /* a NaN is 0 */
}

/* The level at x across, 0 to 1. */
static float band_at(float x)
{
    int i;

    if (bands < 2) return band[0];
    x *= bands - 1;
    i = (int)x;
    if (i > bands - 2) i = bands - 2;
    x -= i;
    return band[i] + (band[i + 1] - band[i]) * x;
}

/*
 * Sound mesh also listens to the machine's own sound input, through the
 * Audio Library: the last 1024 frames as a spectrum in HEARD bands, each
 * from its note to the next, as loud as it is beside the loudest of late.
 * Levels sent over OSC come first. The port is open only while it is used.
 */
#define FFT     1024
#define HEARD   24

static ALport ear = NULL;
static double ear_used = 0.0, ear_failed = -100.0;
static float ear_rate = 44100.0f, ear_last[FFT], ear_loudest;

static void ear_open(void)
{
    ALconfig c;
    ALpv pv;

    if (ear != NULL || now() - ear_failed < 5.0) return;
    if ((c = alNewConfig()) != NULL) {
        alSetSampFmt(c, AL_SAMPFMT_TWOSCOMP);
        alSetWidth(c, AL_SAMPLE_16);
        alSetChannels(c, AL_STEREO);
        alSetQueueSize(c, 8 * FFT);
        ear = alOpenPort("o2fx", "r", c);
        alFreeConfig(c);
    }
    if (ear == NULL) {
        ear_failed = now();
        return;
    }
    pv.param = AL_RATE;
    if (alGetParams(AL_DEFAULT_INPUT, &pv, 1) >= 0 && alFixedToDouble(pv.value.ll) >= 4000.0) ear_rate = (float)alFixedToDouble(pv.value.ll);
    memset(ear_last, 0, sizeof ear_last);
    ear_loudest = -40.0f;
}

/* Let the input go when nothing has listened for a while. */
static void ear_rest(void)
{
    if (ear == NULL || now() - ear_used < 2.0) return;
    alClosePort(ear);
    ear = NULL;
}

/* The transform of re and im, in place. */
static void transform(float *re, float *im)
{
    static float cs[FFT / 2], sn[FFT / 2];
    static int ready = 0;
    float tr, ti;
    int i, j, k, m, step;

    if (!ready) {
        for (i = 0; i < FFT / 2; i++) {
            cs[i] = (float)cos(2.0 * PI * i / FFT);
            sn[i] = (float)-sin(2.0 * PI * i / FFT);
        }
        ready = 1;
    }
    for (i = 1, j = 0; i < FFT; i++) {
        for (k = FFT >> 1; j & k; k >>= 1) j ^= k;
        j ^= k;
        if (i < j) {
            tr = re[i]; re[i] = re[j]; re[j] = tr;
            ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    for (m = 1, step = FFT / 2; m < FFT; m <<= 1, step >>= 1)
        for (k = 0; k < m; k++)
            for (i = k; i < FFT; i += 2 * m) {
                j = i + m;
                tr = re[j] * cs[k * step] - im[j] * sn[k * step];
                ti = re[j] * sn[k * step] + im[j] * cs[k * step];
                re[j] = re[i] - tr;
                im[j] = im[i] - ti;
                re[i] += tr;
                im[i] += ti;
            }
}

static void hear(void)
{
    static short in[2 * FFT];
    static float re[FFT], im[FFT], level[HEARD];
    static double before = 0.0;
    double t = now();
    float db[HEARD], top = -200.0f, lo, hi, p, most;
    int n, i, k, got = 0;

    ear_used = t;
    ear_open();
    if (ear == NULL) return;
    while ((n = alGetFilled(ear)) > 0) {
        if (n > FFT) n = FFT;
        if (alReadFrames(ear, in, n) < 0) return;
        memmove(ear_last, ear_last + n, (FFT - n) * sizeof(float));
        for (i = 0; i < n; i++) ear_last[FFT - n + i] = (in[2 * i] + in[2 * i + 1]) / 65536.0f;
        got += n;
        if (got >= 8 * FFT) break;      /* never held up by it */
    }
    if (got == 0 || t - osc_time < 1.0) return;
    for (i = 0; i < FFT; i++) {
        re[i] = ear_last[i] * (0.5f - 0.5f * (float)cos(2.0 * PI * i / FFT));
        im[i] = 0.0f;
    }
    transform(re, im);
    for (k = 0; k < HEARD; k++) {
        lo = 50.0f * (float)pow(220.0, k / (double)HEARD) * FFT / ear_rate;
        hi = 50.0f * (float)pow(220.0, (k + 1) / (double)HEARD) * FFT / ear_rate;
        most = 0.0f;
        for (i = (int)(lo + 0.5f); i < (int)(hi + 0.5f) && i < FFT / 2; i++) {
            p = re[i] * re[i] + im[i] * im[i];
            if (p > most) most = p;
        }
        if (hi - lo < 1.5f) {           /* a narrow one, between two lines */
            p = 0.5f * (lo + hi);
            i = (int)p;
            p -= i;
            most = (1.0f - p) * (re[i] * re[i] + im[i] * im[i]) + p * (re[i + 1] * re[i + 1] + im[i + 1] * im[i + 1]);
        }
        /* A sine at full level is 0 dB; high notes are quieter in music, and
         * are lifted for it. */
        db[k] = 10.0f * (float)log10(most * 16.0 / ((double)FFT * FFT) + 1e-20) + 0.9f * k;
        if (db[k] > top) top = db[k];
    }
    if (t - before > 1.0) before = t;
    ear_loudest -= 4.0f * (float)(t - before);
    before = t;
    if (ear_loudest < -45.0f) ear_loudest = -45.0f;     /* hiss stays low */
    if (top > ear_loudest) ear_loudest = top;
    if (top < -65.0f) return;           /* silence: the picture shapes it */
    for (k = 0; k < HEARD; k++) {
        p = 1.0f + (db[k] - ear_loudest) / 36.0f;
        p = p < 0.0f ? 0.0f : p;
        level[k] = p > level[k] ? p : 0.75f * level[k] + 0.25f * p;
        set_band(k, level[k]);
    }
    bands = HEARD;
}

/* All levels in one message; it says how many there are. */
static void osc_levels(const char *m, int len, int types, int args)
{
    union { float f; unsigned int i; } u;
    int i;

    for (i = 0; i < BANDS && (m[types + 1 + i] == 'f' || m[types + 1 + i] == 'i'); i++) {
        if (args + 4 > len) return;
        memcpy(&u, m + args, 4);
        args += 4;
        u.i = ntohl(u.i);
        if (i == 0) band_time = -10.0;
        osc_time = now();
        set_band(i, m[types + 1 + i] == 'f' ? u.f : (float)(int)u.i);
    }
}

static void osc_message(const char *m, int len)
{
    int types, args, i, n = 0;
    float v = 1.0f;             /* a message with no value is a button */
    float two[2];
    union { float f; unsigned int i; } u;
    union { double d; long long l; unsigned long long u; } w;

    types = osc_text(m, len, 0);
    if (types < 0) return;
    if (types < len && m[types] == ',') {
        args = osc_text(m, len, types);
        if (args < 0) return;
        if (strcmp(m, "/input/name") == 0) {
            if (m[types + 1] == 's' && osc_text(m, len, args) > 0) input_named(m + args, (int)strlen(m + args));
            return;
        }
        if (strcmp(m, "/title") == 0) {
            if (m[types + 1] == 's' && osc_text(m, len, args) > 0) set_title(m + args);
            return;
        }
        if (strcmp(m, "/mesh/levels") == 0) {
            osc_levels(m, len, types, args);
            return;
        }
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
            case 'd':
            case 'h':
                if (args + 8 > len) return;
                memcpy(&u, m + args, 4);
                w.u = (unsigned long long)ntohl(u.i) << 32;
                memcpy(&u, m + args + 4, 4);
                w.u |= ntohl(u.i);
                args += 8;
                two[n++] = m[i] == 'd' ? (float)w.d : (float)w.l;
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
    if (strncmp(m, "/mesh/level/", 12) == 0) {
        if (n > 0) {
            set_band(atoi(m + 12) - 1, v);
            osc_time = now();
        }
        return;
    }
    if (strcmp(m, "/refresh") == 0) {
        send_all();
        input_tell();
        osc_send_text("/title", 0, title_now());
    }
    else if (strcmp(m, "/input/list") == 0) input_list();
    else if (strcmp(m, "/input/next") == 0) {
        if (v > 0.0f) input_choose(0);      /* not as a button comes up */
    }
    else if (strcmp(m, "/input/select") == 0) {
        if (v >= 1.0f && v < 1000.0f) input_choose((int)v);
    }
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
    static struct { int n, p; float v; } show[] = {
        /* Over the hills of the picture by night, in colours that change. */
        { 1, P_SHAPE, NET }, { 1, P_VIEW, OVER }, { 1, P_BACKDROP, 0.457f }, { 1, P_HUE, 0.464f },
        { 2, P_SHAPE, CITY }, { 2, P_VIEW, STREETS }, { 2, P_WALLS, WINDOWS }, { 2, P_AMOUNT, 0.6f }, { 2, P_GLOW, 0.35f }, { 2, P_BACKDROP, 0.3f },
        { 3, P_SHAPE, WORMHOLE }, { 3, P_AMOUNT, 0.6f }, { 3, P_GLOW, 0.35f }, { 3, P_SPEED, 60.0f },
        { 4, P_SHAPE, SHATTER }, { 4, P_RAYS, 0.35f }, { 4, P_BACKDROP, 0.25f },
        { 5, P_SHAPE, MORPH }, { 5, P_BACKDROP, 0.4f }, { 5, P_GLOW, 0.3f },
        { 6, P_SHAPE, RIBBONS }, { 6, P_TRAILS, 1.0f }, { 6, P_GLOW, 0.3f },
        { 7, P_SHAPE, MESH }, { 7, P_VIEW, OVER }, { 7, P_AMOUNT, 0.6f }, { 7, P_HUE, 0.4f }, { 7, P_BACKDROP, 0.35f }, { 7, P_GLOW, 0.3f },
        { 8, P_SHAPE, TITLES }, { 8, P_RAYS, 0.8f }, { 8, P_BACKDROP, 0.3f }, { 8, P_GLOW, 0.3f }
    };
    FILE *f = fopen(preset_file(), "r");
    char line[256], osc[64];
    int n, i;
    float v;

    for (n = 0; n < PRESETS; n++)
        for (i = 0; i < PARAMS; i++) preset[n][i] = par[i].start;
    /* What each number is until another is stored there. */
    for (i = 0; i < (int)(sizeof show / sizeof show[0]); i++) preset[show[i].n - 1][show[i].p] = show[i].v;
    for (n = 0; n < PRESETS; n++) {
        preset[n][P_HD] = 1.0f;
        preset_used[n] = 1;
    }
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
    int p = (int)((struct param *)which - par);
    XmScaleCallbackStruct *c = (XmScaleCallbackStruct *)call;

    (void)w;
    SET(p) = par[p].low + (par[p].high - par[p].low) * c->value / 1000.0f;
    osc_send(p);
}

static void on_switch(Widget w, XtPointer which, XtPointer call)
{
    int p = (int)((struct param *)which - par);

    (void)w;
    SET(p) = ((XmToggleButtonCallbackStruct *)call)->set ? 1.0f : 0.0f;
    osc_send(p);
}

static void on_choice(Widget w, XtPointer which, XtPointer call)
{
    static struct { char **names; int count, p; } menu[4] = {
        { shape_name, SHAPES, P_SHAPE }, { view_name, VIEWS, P_VIEW }, { walls_name, WALLS, P_WALLS }, { auto_name, AUTOS, P_AUTO }
    };
    int p = P_SHAPE, i, k;

    (void)w;
    (void)call;
    for (k = 0; k < 4; k++)
        for (i = 0; i < menu[k].count; i++)
            if ((char **)which == &menu[k].names[i]) {
                p = menu[k].p;
                SET(p) = (float)i;
            }
    osc_send(p);
}

static void on_title(Widget w, XtPointer which, XtPointer call)
{
    char *text = XmTextFieldGetString(w);

    (void)which;
    (void)call;
    set_title(text);
    XtFree(text);
    osc_send_text("/title", 0, title_now());
}

static void on_preset(Widget w, XtPointer which, XtPointer call)
{
    int n = *(int *)which;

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

static void on_input(Widget w, XtPointer a, XtPointer b)
{
    input_choose(0);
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
    char **names;
    XmString s;
    Widget row, menu, b;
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
        XtAddCallback(q->w, XmNvalueChangedCallback, on_slider, (XtPointer)q);
        XtAddCallback(q->w, XmNdragCallback, on_slider, (XtPointer)q);
        place(row, above, 0, 100);
        break;
    case SWITCH:
        q->w = make(xmToggleButtonWidgetClass, column, "switch", q->label);
        XtVaSetValues(q->w, XmNalignment, XmALIGNMENT_BEGINNING, NULL);
        XtAddCallback(q->w, XmNvalueChangedCallback, on_switch, (XtPointer)q);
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
        names = p == P_VIEW ? view_name : p == P_WALLS ? walls_name : p == P_AUTO ? auto_name : shape_name;
        for (i = 0; i <= (int)q->high; i++) {
            b = make(xmPushButtonWidgetClass, menu, "shape", names[i]);
            XtAddCallback(b, XmNactivateCallback, on_choice, (XtPointer)&names[i]);
        }
        s = XmStringCreateLocalized(q->label);
        q->w = XtVaCreateManagedWidget("choice", xmRowColumnWidgetClass, column, XmNrowColumnType, XmMENU_OPTION,
                                       XmNsubMenuId, menu, XmNlabelString, s, NULL);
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
    static int lit = 0;
    static Pixel plain, pressed;
    WidgetList kids;
    Widget menu;
    int i;

    /* The Beat button lights with every beat, wherever it came from. */
    if ((beat > 0.35f) != lit) {
        if (plain == pressed) XtVaGetValues(beat_button, XmNbackground, &plain, XmNarmColor, &pressed, NULL);
        lit = !lit;
        XtVaSetValues(beat_button, XmNbackground, lit ? pressed : plain, NULL);
    }

    if (title_stale) XmTextFieldSetString(title_field, title_now());
    title_stale = 0;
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
    static int number[PRESETS];
    static String fallback[] = {
        "*sgiMode: True",
        "*useSchemes: all",
        "*frame.marginWidth: 6",
        "*frame.marginHeight: 6",
        "*presets.packing: PACK_TIGHT",
        NULL
    };
    Widget form, words, side[2], frame = NULL, column = NULL, row, b, above = NULL, beside = NULL, last;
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
        number[i] = i;
        sprintf(text, "%d", i + 1);
        b = make(xmPushButtonWidgetClass, row, "preset", text);
        XtAddCallback(b, XmNactivateCallback, on_preset, (XtPointer)&number[i]);
    }
    store_button = make(xmToggleButtonWidgetClass, row, "store", "Store");
    b = make(xmPushButtonWidgetClass, row, "reset", "Reset");
    XtAddCallback(b, XmNactivateCallback, on_reset, NULL);
    b = beat_button = make(xmPushButtonWidgetClass, row, "beat", "Beat");
    XtAddCallback(b, XmNarmCallback, on_beat, NULL);    /* as it goes down */
    b = make(xmPushButtonWidgetClass, row, "input", "Input");
    XtAddCallback(b, XmNactivateCallback, on_input, NULL);
    b = last = make(xmPushButtonWidgetClass, row, "quit", "Quit");
    XtAddCallback(b, XmNactivateCallback, on_quit, NULL);

    words = XtVaCreateManagedWidget("words", xmFormWidgetClass, form, XmNleftAttachment, XmATTACH_FORM, XmNrightAttachment, XmATTACH_FORM,
                                    XmNbottomAttachment, XmATTACH_WIDGET, XmNbottomWidget, row, NULL);
    b = make(xmLabelWidgetClass, words, "name", "Title, then Return");
    XtVaSetValues(b, XmNleftAttachment, XmATTACH_FORM, XmNtopAttachment, XmATTACH_FORM, XmNbottomAttachment, XmATTACH_FORM, NULL);
    title_field = XtVaCreateManagedWidget("words", xmTextFieldWidgetClass, words, XmNmaxLength, 40, XmNleftAttachment, XmATTACH_WIDGET,
                                          XmNleftWidget, b, XmNrightAttachment, XmATTACH_FORM, NULL);
    XtAddCallback(title_field, XmNactivateCallback, on_title, NULL);

    for (i = 0; i < 2; i++)
        side[i] = XtVaCreateManagedWidget("side", xmFormWidgetClass, form, XmNverticalSpacing, 6, XmNtopAttachment, XmATTACH_FORM,
                                          XmNbottomAttachment, XmATTACH_WIDGET, XmNbottomWidget, words,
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
    if (tex_half != 0) glDeleteTextures(1, &tex_half);
    tex_half = make_texture(win_w / 2, win_h / 2, &half_w, &half_h);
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
/* The picture in small, where the processor can see it: colours for the
 * particles and the meshes. */
#define TINY_W 64
#define TINY_H 48

static unsigned char tiny[TINY_H][TINY_W][3];

static int uses_tiny(int shape)
{
    return shape == PARTICLES || shape == FAN || shape == NET || shape == MESH || shape == CITY;
}

/* Those that take their colours from the small one and show no picture. An HD
 * picture is not put in its texture for them: that is a third of the work. */
static int no_picture(int shape)
{
    return shape == FAN || shape == NET || shape == MESH;
}

static int none_shown(void)
{
    return no_picture((int)V(P_SHAPE)) && (melted >= 1.0f || no_picture(last_shape));
}

static void take_tiny(unsigned int *from, int w, int h)
{
    unsigned char *a;
    int x, y, dx = w / TINY_W / 4, dy = h / TINY_H / 4, i, j, k, rgb[3];

    for (y = 0; y < TINY_H; y++)
        for (x = 0; x < TINY_W; x++) {
            a = (unsigned char *)(from + (y * h / TINY_H) * w + x * w / TINY_W);
            /* Eight points of it, or a sharp picture would flicker here. */
            rgb[0] = rgb[1] = rgb[2] = 4;
            for (j = 0; j < 4; j++, a += dy * w * 4)
                for (i = j & 1; i < 4; i += 2)
                    for (k = 0; k < 3; k++) rgb[k] += a[i * dx * 4 + k];
            for (k = 0; k < 3; k++) tiny[y][x][k] = (unsigned char)(rgb[k] >> 3);
        }
}

static int hd_late = 0;         /* the HD texture is older than hd_pixels */

static void upload(unsigned int *from, int w, int h, struct field *f)
{
    static int since = 0;
    static unsigned int *small = NULL;
    unsigned int *to, *line, mask;
    int step = (int)(V(P_MOSAIC) + 0.5f), cut = (int)(V(P_POSTER) + 0.5f), down, x, y;

    /* Now and then when nothing uses it, to have one if the picture freezes. */
    if (uses_tiny((int)V(P_SHAPE)) || (melted < 1.0f && uses_tiny(last_shape)) || ++since >= 15) {
        since = 0;
        take_tiny(from, w, h);
    }
    if (f == &field[HD]) {
        hd_late = none_shown();
        if (hd_late) {
            f->have = 1;
            return;
        }
    }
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
    past_new = 1;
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

/* --------------------------------------------------------- video source */

static char input_note[300];    /* for the status line, until input_until */
static double input_until = 0.0;

/* The name of source n, or of the one that is on for 0. Its number, or the
 * error negated. */
static int input_name(int n, char *name, int size)
{
    int tries, got = -1, x;

    for (tries = 0; tries < 100; tries++) {
        for (x = 0; x < size; x += 1024) ((volatile char *)name)[x] = 0;    /* IRIS writes only to pages that are there */
        ((volatile char *)name)[size - 1] = 0;
        got = iris_call(HD_CALL, IN_NAME, n, name, size);
        if (got != -HD_NEED_PAGE) break;
    }
    return got;
}

/* Send `address`, with n before the text if there is one. */
static void osc_send_text(const char *address, int n, const char *text)
{
    char m[512];
    int at, v = htonl(n);

    if (osc_fd < 0 || strlen(address) + strlen(text) > 400) return;
    strcpy(m, address);
    at = osc_pad(m, (int)strlen(m));
    strcpy(m + at, n > 0 ? ",is" : ",s");
    at = osc_pad(m, at + (int)strlen(m + at));
    if (n > 0) {
        memcpy(m + at, &v, 4);
        at += 4;
    }
    strcpy(m + at, text);
    at = osc_pad(m, at + (int)strlen(text));
    sendto(osc_fd, m, at, 0, (struct sockaddr *)&osc_to, sizeof osc_to);
}

static void input_tell(void)
{
    char name[256];

    if (input_name(0, name, sizeof name) > 0) osc_send_text("/input/current", 0, name);
}

/* What came of a change: show it, and say it if it worked. */
static void input_changed(int got)
{
    char name[256];

    if (got >= 0 && input_name(0, name, sizeof name) > 0) {
        sprintf(input_note, "Input: %s", name);
        osc_send_text("/input/current", 0, name);
    } else {
        strcpy(input_note, got == -ENODEV ? "Input: the machine has no camera entry"
                         : got == -EINVAL ? "Input: there is no such source, or this IRIS cannot change it"
                         : "Input: IRIS could not change it");
    }
    set_status(input_note);
    input_until = now() + 3.0;
}

static void input_choose(int n)
{
    input_changed(iris_call(HD_CALL, IN_CHOOSE, n));
}

static void input_named(const char *name, int len)
{
    char copy[256];
    int tries, got = -1;

    if (len < 1 || len > (int)sizeof copy) return;
    memcpy(copy, name, len);
    for (tries = 0; tries < 100; tries++) {
        copy[0] = copy[0];
        got = iris_call(HD_CALL, IN_NAMED, copy, len);
        if (got != -HD_NEED_PAGE) break;
    }
    input_changed(got);
}

static void input_list(void)
{
    char name[256];
    int n;

    for (n = 1; n < 100 && input_name(n, name, sizeof name) > 0; n++) osc_send_text("/input/item", n, name);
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
static void in_picture(float *s, float *t)
{
    if (CUT) {
        *s = 0.5f + (*s - 0.5f) * cur_across;
        *t = 0.5f + (*t - 0.5f) * (cur == &field[HD] ? 0.996f : 0.745f);   /* a little inside the bars */
    }
    if (ON(P_MIRROR)) *s = 1.0f - *s;
    if (!ON(P_FLIP)) *t = 1.0f - *t;    /* the video's first line is its top one */
}

static void at_picture(float s, float t)
{
    in_picture(&s, &t);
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

/* Which way each point of the metal faces, and what the lamp makes of it.
 * `round` when its two ends meet, `poles` when each end is one point. */
static void light_metal(int round, int poles)
{
    float u[3], v[3], n[3], len, w;
    int i, j, k, i0, i1, j0, j1;

    for (j = 0; j <= ALONG; j++)
        for (i = 0; i <= AROUND; i++) {
            i0 = i == 0 ? AROUND - 1 : i - 1;
            i1 = i == AROUND ? 1 : i + 1;
            j0 = j == 0 ? (round ? ALONG - 1 : 0) : j - 1;
            j1 = j == ALONG ? (round ? 1 : ALONG) : j + 1;
            for (k = 0; k < 3; k++) {
                u[k] = metal[j][i1].p[k] - metal[j][i0].p[k];
                v[k] = metal[j1][i].p[k] - metal[j0][i].p[k];
            }
            n[0] = u[1] * v[2] - u[2] * v[1];
            n[1] = u[2] * v[0] - u[0] * v[2];
            n[2] = u[0] * v[1] - u[1] * v[0];
            if (poles && (j == 0 || j == ALONG))        /* a pole has no way round */
                for (k = 0; k < 3; k++) n[k] = metal[j][i].p[k];
            len = (float)sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
            if (len < 1e-5f) {          /* all in one point: straight out */
                for (k = 0; k < 3; k++) n[k] = metal[j][i].p[k];
                len = (float)sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]) + 1e-6f;
            }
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

static void poke_parts(float x, float y, float strength);

static void poke(float x, float y, float strength)
{
    float dx, dy, g;
    int i, j;

    if (!(x >= -1.0f && x <= 2.0f && y >= -1.0f && y <= 2.0f)) return;
    if ((int)SET(P_SHAPE) == PARTICLES) {
        poke_parts(x, y, strength);
        return;
    }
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

/* The picture as points of light, each on a weak spring to its place. */
static struct { float d[3], v[3]; } part[TINY_H][TINY_W];

static float some(void)         /* -1 to 1; quicker than drand48 */
{
    static unsigned int seed = 12345;

    seed = seed * 1664525u + 1013904223u;
    return (float)(int)(seed >> 16) / 32768.0f - 1.0f;
}

static void burst(float strength)
{
    float x, y, go = 0.034f * strength;
    int i, j;

    for (j = 0; j < TINY_H; j++)
        for (i = 0; i < TINY_W; i++) {
            x = 2.0f * i / TINY_W - 1.0f;
            y = 2.0f * j / TINY_H - 1.0f;
            part[j][i].v[0] += go * (x * 0.8f + some());
            part[j][i].v[1] += go * (y * 0.8f + some());
            part[j][i].v[2] += go * (0.5f + 1.3f * some());
        }
}

static void poke_parts(float x, float y, float strength)
{
    float dx, dy, g;
    int i, j;

    for (j = 0; j < TINY_H; j++)
        for (i = 0; i < TINY_W; i++) {
            dx = (i + 0.5f) / TINY_W - x;
            dy = (j + 0.5f) / TINY_H - y;
            g = dx * dx + dy * dy;
            if (g > 0.04f) continue;
            g = strength * (0.04f - g) * 25.0f;
            part[j][i].v[0] += g * (dx * 0.5f + 0.02f * some());
            part[j][i].v[1] += g * (dy * 0.5f + 0.02f * some());
            part[j][i].v[2] += g * 0.08f * (1.0f + some());
        }
}

/* The amount is how loosely they hang. */
static void move_parts(void)
{
    float home = 0.012f - 0.0095f * V(P_AMOUNT), keep = 0.90f + 0.055f * V(P_AMOUNT), *d, *v;
    int i, j, k;

    for (j = 0; j < TINY_H; j++)
        for (i = 0; i < TINY_W; i++) {
            d = part[j][i].d;
            v = part[j][i].v;
            for (k = 0; k < 3; k++) {
                v[k] = (v[k] - home * d[k]) * keep;
                d[k] += v[k];
                if (d[k] > 4.0f) d[k] = 4.0f;
                else if (d[k] < -4.0f) d[k] = -4.0f;
            }
        }
}

static void kick(float strength)
{
    if (!(strength > 0.0f)) return;
    if (strength > 1.0f) strength = 1.0f;
    if (strength > beat) beat = strength;
    if ((int)SET(P_SHAPE) == RUBBER) poke(0.2f + 0.6f * (float)drand48(), 0.2f + 0.6f * (float)drand48(), strength);
    if ((int)SET(P_SHAPE) == PARTICLES) burst(strength);
    if ((int)SET(P_SHAPE) == MORPH) next_solid();
    if ((int)SET(P_SHAPE) == SHATTER) hit_glass(strength);
    auto_beats += 1.0f;
    auto_heard = now();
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

/* The aurora out of tex_half, over what is there. */
static void draw_half(float light)
{
    float s = (float)(win_w / 2) / half_w, t = (float)(win_h / 2) / half_h;

    flat_view();
    glBindTexture(GL_TEXTURE_2D, tex_half);
    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ONE);
    glColor3f(light, light, light);
    glBegin(GL_QUADS);
    glTexCoord2f(0.0f, 0.0f); glVertex2f(-1.0f, -1.0f);
    glTexCoord2f(s, 0.0f);    glVertex2f(1.0f, -1.0f);
    glTexCoord2f(s, t);       glVertex2f(1.0f, 1.0f);
    glTexCoord2f(0.0f, t);    glVertex2f(-1.0f, 1.0f);
    glEnd();
    glDisable(GL_BLEND);
}

/* ---- The past: the last two seconds of the video, every picture a texture.
 * The O2 has no texture memory of its own to run out of: textures are in main
 * memory, and 16 MB of moving video goes in there beside everything else. */
#define PAST 64
#define PAST_SIZE 256

static GLuint past_tex[PAST];
static int past_last = 0, past_count = 0;

static int uses_past(int shape)
{
    return shape == SLITS || shape == BLOCK;
}

/* The picture as it was `age` pictures ago, or the oldest there is. */
static void bind_past(int age)
{
    if (age < 0) age = 0;
    if (age >= past_count) age = past_count - 1;
    glBindTexture(GL_TEXTURE_2D, past_tex[(past_last + PAST - age) % PAST]);
}

/* Take the newest picture in, 30 times a second at most, the board's fields
 * being 60. It is drawn small and copied, all of it on the graphics side. */
static void keep_past(void)
{
    int k = hd && field[HD].have ? HD : newest, i, w, h;

    if (!field[k].have || (past_count > 0 && (!past_new || past_due < 1.9f))) return;
    if (win_w < PAST_SIZE || win_h < PAST_SIZE) return;
    if (past_tex[0] == 0)
        for (i = 0; i < PAST; i++) past_tex[i] = make_texture(PAST_SIZE, PAST_SIZE, &w, &h);
    past_new = 0;
    past_due = 0.0f;
    cur = &field[k];
    cur_line = 0.0f;
    glViewport(0, 0, PAST_SIZE, PAST_SIZE);
    flat_view();
    onto(WIDE);
    glDisable(GL_BLEND);
    glEnable(GL_TEXTURE_2D);
    glColor3f(1.0f, 1.0f, 1.0f);
    glBindTexture(GL_TEXTURE_2D, cur->tex);
    picture_quad(1.0f, 1.0f);
    past_last = (past_last + 1) % PAST;
    if (past_count < PAST) past_count++;
    glReadBuffer(target);
    glBindTexture(GL_TEXTURE_2D, past_tex[past_last]);
    glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, PAST_SIZE, PAST_SIZE);
    glViewport(0, 0, win_w, win_h);
}

static void tint(float light)
{
    glColor3f(light * V(P_RED), light * V(P_GREEN), light * V(P_BLUE));
}

/* Back and forth between 0 and 1. */
static float there_and_back(float x)
{
    x = (float)fmod(x, 2.0);
    return fold(x < 0.0f ? x + 2.0f : x);
}

/* Every line of the picture from another moment: what moves bends. The
 * moments roll through the picture; the amount is how far back they go. */
#define SLIT_ROWS 96

static void draw_slits(float angle, float light, float wide)
{
    float shape = CUT ? WIDE : 4.0f / 3.0f, size = V(P_SIZE), across = wide < shape ? wide / shape : 1.0f, a, b, t0, t1;
    float back = V(P_AMOUNT) * (PAST - 1);
    int i;

    flat_view();
    glScalef(size, size, 1.0f);
    tint(light);
    a = 0.5f - 0.5f * across;
    b = 0.5f + 0.5f * across;
    for (i = 0; i < SLIT_ROWS; i++) {
        t0 = (float)i / SLIT_ROWS;
        t1 = (float)(i + 1) / SLIT_ROWS;
        bind_past((int)(there_and_back(1.0f - t0 + angle / 720.0f) * back + 0.5f));
        glBegin(GL_QUADS);
        glTexCoord2f(a, t0); glVertex2f(-1.0f, 2.0f * t0 - 1.0f);
        glTexCoord2f(b, t0); glVertex2f(1.0f, 2.0f * t0 - 1.0f);
        glTexCoord2f(b, t1); glVertex2f(1.0f, 2.0f * t1 - 1.0f);
        glTexCoord2f(a, t1); glVertex2f(-1.0f, 2.0f * t1 - 1.0f);
        glEnd();
    }
}

/* The video as a solid: now in front, two seconds ago at the back, and along
 * the sides what each edge of the picture showed in between. The amount is
 * how long the block is; a beat stretches it. */
static void draw_block(float angle, float light)
{
    float w = CUT ? 0.96f : 0.8f, h = CUT ? 0.54f : 0.6f, size = V(P_SIZE) * 0.95f;
    float half = (0.15f + 0.95f * V(P_AMOUNT)) * (1.0f + 0.6f * beat), z0, z1, e = 0.004f;
    int slices = past_count > 1 ? past_count - 1 : 1, i;

    deep_view();
    glTranslatef(0.0f, 0.0f, -0.6f);
    glScalef(size, size, size);
    glRotatef(24.0f + 8.0f * (float)sin(angle * PI / 410.0), 1.0f, 0.0f, 0.0f);
    glRotatef(52.0f * (float)sin(angle * PI / 360.0), 0.0f, 1.0f, 0.0f);   /* the live side stays in view */
    bind_past(0);
    tint(light);
    glBegin(GL_QUADS);
    glTexCoord2f(0.0f, 0.0f); glVertex3f(-w, -h, half);
    glTexCoord2f(1.0f, 0.0f); glVertex3f(w, -h, half);
    glTexCoord2f(1.0f, 1.0f); glVertex3f(w, h, half);
    glTexCoord2f(0.0f, 1.0f); glVertex3f(-w, h, half);
    glEnd();
    bind_past(PAST);
    tint(light * 0.8f);
    glBegin(GL_QUADS);
    glTexCoord2f(1.0f, 0.0f); glVertex3f(w, -h, -half);
    glTexCoord2f(0.0f, 0.0f); glVertex3f(-w, -h, -half);
    glTexCoord2f(0.0f, 1.0f); glVertex3f(-w, h, -half);
    glTexCoord2f(1.0f, 1.0f); glVertex3f(w, h, -half);
    glEnd();
    for (i = 0; i < slices; i++) {
        z0 = half - 2.0f * half * i / slices;
        z1 = half - 2.0f * half * (i + 1) / slices;
        bind_past(i);
        glBegin(GL_QUADS);
        tint(light * 0.85f);
        glTexCoord2f(1.0f - e, 0.0f); glVertex3f(w, -h, z0);
        glTexCoord2f(1.0f - e, 0.0f); glVertex3f(w, -h, z1);
        glTexCoord2f(1.0f - e, 1.0f); glVertex3f(w, h, z1);
        glTexCoord2f(1.0f - e, 1.0f); glVertex3f(w, h, z0);
        glTexCoord2f(e, 0.0f); glVertex3f(-w, -h, z1);
        glTexCoord2f(e, 0.0f); glVertex3f(-w, -h, z0);
        glTexCoord2f(e, 1.0f); glVertex3f(-w, h, z0);
        glTexCoord2f(e, 1.0f); glVertex3f(-w, h, z1);
        tint(light);
        glTexCoord2f(0.0f, 1.0f - e); glVertex3f(-w, h, z0);
        glTexCoord2f(1.0f, 1.0f - e); glVertex3f(w, h, z0);
        glTexCoord2f(1.0f, 1.0f - e); glVertex3f(w, h, z1);
        glTexCoord2f(0.0f, 1.0f - e); glVertex3f(-w, h, z1);
        tint(light * 0.6f);
        glTexCoord2f(0.0f, e); glVertex3f(-w, -h, z1);
        glTexCoord2f(1.0f, e); glVertex3f(w, -h, z1);
        glTexCoord2f(1.0f, e); glVertex3f(w, -h, z0);
        glTexCoord2f(0.0f, e); glVertex3f(-w, -h, z0);
        glEnd();
    }
}

/* The picture in 3072 lights, the bright ones nearer. */
static void draw_particles(float angle, float light)
{
    static float most = 0.0f;
    float a = angle * (float)PI / 180.0f, size = V(P_SIZE), loose = V(P_AMOUNT), px[TINY_W], py[TINY_H], wx[TINY_W], wy[TINY_H];
    float range[2], big, x, y, z, u, c, e, red, green, blue;
    int col[TINY_W], line[TINY_H], i, j;
    unsigned char *from;

    if (most == 0.0f) {
        range[0] = range[1] = 1.0f;
        glGetFloatv(GL_POINT_SIZE_RANGE, range);
        most = range[1] < 1.0f ? 1.0f : range[1];
    }
    for (i = 0; i < TINY_W; i++) {
        x = (i + 0.5f) / TINY_W;
        px[i] = (x * 2.0f - 1.0f) * 4.0f / 3.0f;
        wx[i] = 0.10f * loose * (float)sin(x * 8.0 + a * 1.3);
        u = 0.5f;
        in_picture(&x, &u);
        col[i] = x <= 0.0f ? 0 : x >= 0.999f ? TINY_W - 1 : (int)(x * TINY_W);
    }
    for (j = 0; j < TINY_H; j++) {
        y = (j + 0.5f) / TINY_H;
        py[j] = (y * 2.0f - 1.0f) * height();
        wy[j] = 0.10f * loose * (float)sin(y * 7.0 - a * 0.9);
        u = 0.5f;
        in_picture(&u, &y);
        line[j] = y <= 0.0f ? 0 : y >= 0.999f ? TINY_H - 1 : (int)(y * TINY_H);
    }
    deep_view();
    glScalef(size, size, size);
    glRotatef(28.0f * (float)sin(a * 0.5), 0.0f, 1.0f, 0.0f);
    glRotatef(12.0f * (float)sin(a * 0.37 + 1.0), 1.0f, 0.0f, 0.0f);
    red = light * V(P_RED) * (1.0f + 0.5f * beat) / 255.0f;
    green = light * V(P_GREEN) * (1.0f + 0.5f * beat) / 255.0f;
    blue = light * V(P_BLUE) * (1.0f + 0.5f * beat) / 255.0f;
    glDisable(GL_TEXTURE_2D);
    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ONE);
    big = size * (rough ? GLOW_H : win_h) / 80.0f;
    if (big < 1.0f) big = 1.0f;
    if (big <= most) {
        glPointSize(big);
        glBegin(GL_POINTS);
    } else {
        glBegin(GL_QUADS);
    }
    e = 0.016f;
    for (j = 0; j < TINY_H; j++)
        for (i = 0; i < TINY_W; i++) {
            from = tiny[line[j]][col[i]];
            c = (from[0] + 2 * from[1] + from[2]) / 1020.0f;
            x = px[i] + part[j][i].d[0];
            y = py[j] + part[j][i].d[1];
            z = part[j][i].d[2] + wx[i] + wy[j] + 0.45f * loose * (c - 0.5f);
            glColor3f(from[0] * red, from[1] * green, from[2] * blue);
            if (big <= most) {
                glVertex3f(x, y, z);
            } else {
                glVertex3f(x - e, y - e, z);
                glVertex3f(x + e, y - e, z);
                glVertex3f(x + e, y + e, z);
                glVertex3f(x - e, y + e, z);
            }
        }
    glEnd();
    glEnable(GL_TEXTURE_2D);
}

/* After the look of ElectroPaint, David Tristram's screensaver; none of its
 * code is here. A fan of flat blades, each doing what the one before it did a
 * moment ago, and the same again in a mirror. The colours are taken from a
 * spot wandering over the picture. The amount is how many and how far apart;
 * a beat throws them open. */
#define BLADES 64

static void draw_blades(float angle, float light)
{
    float a = angle * (float)PI / 90.0f, size = V(P_SIZE) * (1.0f + 0.15f * beat), wider = V(P_AMOUNT);
    float gap = 0.05f + 0.07f * wider, turn[BLADES], u, s, t, c, most, red, green, blue, far, len, w;
    int n = 20 + (int)(wider * (BLADES - 20)), i, k, side;
    unsigned char *from;

    turn[0] = 40.0f * a * 0.35f;
    for (i = 1; i < n; i++) {
        u = a - i * gap;
        turn[i] = turn[i - 1] + (9.0f + 14.0f * (float)sin(u * 0.31)) * (1.0f + 1.2f * beat);
    }
    deep_view();
    glScalef(size, size, size);
    glRotatef(20.0f * (float)sin(a * 0.13), 1.0f, 0.0f, 0.0f);
    glRotatef(25.0f * (float)sin(a * 0.17), 0.0f, 1.0f, 0.0f);
    glDisable(GL_TEXTURE_2D);
    /* From the back, so that the newest lies on top. */
    for (i = n - 1; i >= 0; i--) {
        u = a - i * gap;
        s = 0.5f + 0.46f * (float)sin(u * 0.43);
        t = 0.5f + 0.46f * (float)sin(u * 0.61 + 1.0);
        in_picture(&s, &t);
        k = (int)(t * TINY_H);
        k = k < 0 ? 0 : k >= TINY_H ? TINY_H - 1 : k;
        from = tiny[k][(int)(s * TINY_W) < 0 ? 0 : (int)(s * TINY_W) >= TINY_W ? TINY_W - 1 : (int)(s * TINY_W)];
        /* Pure and bright, whatever the picture's own light. */
        c = (from[0] + from[1] + from[2]) / 3.0f;
        red = c + (from[0] - c) * 1.9f;
        green = c + (from[1] - c) * 1.9f;
        blue = c + (from[2] - c) * 1.9f;
        red = red < 0.0f ? 0.0f : red;
        green = green < 0.0f ? 0.0f : green;
        blue = blue < 0.0f ? 0.0f : blue;
        most = red > green ? red : green;
        most = blue > most ? blue : most;
        c = light * (0.55f + 0.45f * most / 255.0f) * (1.0f - 0.6f * i / n) / (most < 24.0f ? 24.0f : most);
        red *= c * V(P_RED);
        green *= c * V(P_GREEN);
        blue *= c * V(P_BLUE);
        far = 0.42f + 0.34f * (float)sin(u * 0.53) + 0.25f * beat;
        len = 0.42f + 0.22f * (float)sin(u * 0.37 + 2.0);
        w = 0.10f + 0.07f * (float)sin(u * 0.71 + 0.5);
        for (side = 0; side < 2; side++) {
            glPushMatrix();
            if (side) glScalef(-1.0f, 1.0f, 1.0f);
            glTranslatef(0.0f, 0.0f, 0.4f - 1.6f * i / n);
            glRotatef(turn[i], 0.0f, 0.0f, 1.0f);
            glTranslatef(far, 0.0f, 0.0f);
            glRotatef(80.0f * (float)sin(u * 0.47), 1.0f, 0.0f, 0.0f);
            glRotatef(60.0f * (float)sin(u * 0.29 + 1.5), 0.0f, 1.0f, 0.0f);
            glRotatef(70.0f * (float)sin(u * 0.23), 0.0f, 0.0f, 1.0f);
            for (k = 0; k < 2; k++) {
                if (k == 0) glColor3f(red, green, blue);
                else glColor3f(0.35f * light + 0.65f * red, 0.35f * light + 0.65f * green, 0.35f * light + 0.65f * blue);
                glBegin(k == 0 ? GL_QUADS : GL_LINE_LOOP);
                glVertex2f(-len, -w);
                glVertex2f(len, -w);
                glVertex2f(len, w);
                glVertex2f(-len, w);
                glEnd();
            }
            glPopMatrix();
        }
    }
    glEnable(GL_TEXTURE_2D);
}

/* What the picture did across its width, as a mesh that rolls away: the
 * newest reading in front, the oldest far off. Bright columns stand higher,
 * and those where something moves higher still. The speed is how fast it
 * rolls, the amount how high it stands; a beat sends a ridge down it. While
 * levels of sound come in, they are most of it. */
#define MESH_X 44
#define MESH_Z 36

static float mesh[MESH_Z + 1][MESH_X + 1];
static int mesh_front = 0;      /* the newest row; the older ones follow it */

/*
 * Lines with soft edges, which the O2 draws as fast as others. They are
 * tested against the depth but leave none, or their edges would hide what
 * comes next, and are taken as a little nearer than the surface they lie on,
 * whichever way it slopes. Returns whether the shape was being added to what is there, for end_lines.
 */
static int fine_lines(void)
{
    int add = glIsEnabled(GL_BLEND);

    glEnable(GL_LINE_SMOOTH);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, add ? GL_ONE : GL_ONE_MINUS_SRC_ALPHA);
    glDepthMask(GL_FALSE);
    glDepthRange(0.0, 0.9985);
    return add;
}

static void end_lines(int add)
{
    glDepthRange(0.0, 1.0);
    glDepthMask(GL_TRUE);
    glDisable(GL_LINE_SMOOTH);
    glBlendFunc(GL_ONE, GL_ONE);
    if (!add) glDisable(GL_BLEND);
}

/* Blue, cyan, green, yellow, red, and white at the top. */
static void by_height(float h, float c)
{
    static float ramp[7][3] = {
        { 0.10f, 0.15f, 0.85f }, { 0.0f, 0.65f, 1.0f }, { 0.0f, 0.95f, 0.45f }, { 0.75f, 1.0f, 0.0f },
        { 1.0f, 0.60f, 0.0f }, { 1.0f, 0.12f, 0.05f }, { 1.0f, 1.0f, 1.0f }
    };
    int i;

    h = h < 0.0f ? 0.0f : h > 0.999f ? 5.994f : h * 6.0f;
    i = (int)h;
    h -= i;
    glColor3f(c * V(P_RED) * (ramp[i][0] + (ramp[i + 1][0] - ramp[i][0]) * h),
              c * V(P_GREEN) * (ramp[i][1] + (ramp[i + 1][1] - ramp[i][1]) * h),
              c * V(P_BLUE) * (ramp[i][2] + (ramp[i + 1][2] - ramp[i][2]) * h));
}

static void read_mesh(void)
{
    static unsigned char was[TINY_H][TINY_W];
    int sound = bands > 0 && now() - band_time < 1.0;
    float bright[MESH_X + 1], moved[MESH_X + 1], s, t, low = 1.0f, high = 0.0f, to, *old = mesh[mesh_front], *row;
    unsigned char *c;
    int i, j, k, v, sum, change;

    for (i = 0; i <= MESH_X; i++) {
        s = (float)i / MESH_X;
        t = 0.5f;
        in_picture(&s, &t);
        k = (int)(s * TINY_W);
        k = k < 0 ? 0 : k >= TINY_W ? TINY_W - 1 : k;
        sum = change = 0;
        for (j = 7; j < TINY_H - 7; j++) {      /* clear of a letterbox */
            c = tiny[j][k];
            v = (c[0] + 2 * c[1] + c[2]) >> 2;
            sum += v;
            change += v > was[j][k] ? v - was[j][k] : was[j][k] - v;
        }
        bright[i] = sum / (255.0f * (TINY_H - 14));
        moved[i] = change / (255.0f * (TINY_H - 14));
        if (bright[i] < low) low = bright[i];
        if (bright[i] > high) high = bright[i];
    }
    for (j = 0; j < TINY_H; j++)
        for (i = 0; i < TINY_W; i++) {
            c = tiny[j][i];
            was[j][i] = (unsigned char)((c[0] + 2 * c[1] + c[2]) >> 2);
        }
    if (high - low < 0.15f) high = low + 0.15f;         /* a plain picture stays flat */
    mesh_front = (mesh_front + MESH_Z) % (MESH_Z + 1);
    row = mesh[mesh_front];
    for (i = 0; i <= MESH_X; i++) {
        to = (bright[i] - low) / (high - low);
        to = 0.55f * to * to + 5.0f * moved[i];
        if (sound) to = 0.25f * to + 0.85f * band_at((float)i / MESH_X);
        to += 0.45f * beat * (0.6f + 0.4f * (float)sin(i * 1.9));
        if (to > 1.0f) to = 1.0f;
        row[i] = old[i] + (to - old[i]) * 0.55f;
    }
}

/* The view of a camera low over a mesh; the size is how near it brings it. */
static void over_view(void)
{
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    gluPerspective(45.0 / (V(P_SIZE) < 0.5f ? 0.5f : V(P_SIZE)), (double)win_w / win_h, 0.1, 40.0);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
}

/* How far apart the rows are for the camera that goes over them. */
#define OVER_STEP 0.12f

static void draw_mesh(float angle, float light)
{
    static float last = 0.0f, due = 0.0f, pulse[MESH_X + 1];
    float a = angle * (float)PI / 180.0f, size = V(P_SIZE), tall = 0.15f + 1.5f * V(P_AMOUNT);
    float x[MESH_X + 1], z0, z1, c, d, live[MESH_X + 1], n, m, *near, *far;
    int i, j, k, add = 0, view = (int)SET(P_VIEW), over = view >= OVER;

    hear();
    due += (float)fabs(angle - last) / (over ? 6.0f : 2.4f);
    last = angle;
    if (due > 4.0f) due = 4.0f;
    for (; due >= 1.0f; due -= 1.0f) read_mesh();
    for (i = 0; i <= MESH_X; i++) x[i] = (2.0f * i / MESH_X - 1.0f) * 1.75f;
    if (over) {
        /* What is heard comes out of the dark; so that it is seen at once,
         * all the land rises and falls with it too. */
        for (i = 0; i <= MESH_X; i++) {
            x[i] *= 1.35f * 0.75f * win_w / win_h;
            pulse[i] += (mesh[mesh_front][i] - pulse[i]) * (rough ? 0.0f : 0.3f);
            live[i] = 0.55f + 0.85f * pulse[i];
        }
        over_view();
        glRotatef(24.0f, 1.0f, 0.0f, 0.0f);
        glTranslatef(0.0f, -(1.2f * tall + 0.4f), 0.0f);
    } else {
        for (i = 0; i <= MESH_X; i++) live[i] = 1.0f;
        if (view == STILL) a = 0.0f;
        deep_view();
        glTranslatef(0.0f, -0.35f, 0.1f);
        glScalef(size, size, size);
        glRotatef(24.0f + 5.0f * (float)sin(a * 0.21), 1.0f, 0.0f, 0.0f);
        glRotatef(20.0f * (float)sin(a * 0.15), 0.0f, 1.0f, 0.0f);
    }
    glDisable(GL_TEXTURE_2D);
    /* All of it dark first, so that it hides what is behind, then the lines;
     * the glow does without those along the way. */
    for (k = 0; k < 3; k++) {
        if (k == 1) add = fine_lines();
        if (k == 1 && rough) continue;
        for (j = MESH_Z - 1; j >= 0; j--) {
            near = mesh[(mesh_front + j) % (MESH_Z + 1)];
            far = mesh[(mesh_front + j + 1) % (MESH_Z + 1)];
            z0 = 1.1f - (j + due) * 0.105f;
            z1 = z0 - 0.105f;
            c = (j + due) / (MESH_Z + 0.5f);
            if (over) {
                z0 = -(MESH_Z - j - due) * OVER_STEP;
                z1 = z0 + OVER_STEP;           /* the older row is the nearer */
                c = c > 1.0f ? 0.0f : 1.0f - c;
            }
            c = light * (1.0f - c * c);
            d = (k == 0 ? 0.16f : 0.7f) * c;
            if (k == 2) {
                glBegin(GL_LINE_STRIP);
                for (i = 0; i <= MESH_X; i++) {
                    n = near[i] * live[i];
                    by_height(n, c);
                    glVertex3f(x[i], n * tall, z0);
                }
                glEnd();
                continue;
            }
            glBegin(k == 0 ? GL_TRIANGLE_STRIP : GL_LINES);
            for (i = 0; i <= MESH_X; i += k + 1) {
                m = far[i] * live[i];
                n = near[i] * live[i];
                by_height(m, d);
                glVertex3f(x[i], m * tall, z1);
                by_height(n, d);
                glVertex3f(x[i], n * tall, z0);
            }
            glEnd();
        }
    }
    end_lines(add);
    glEnable(GL_TEXTURE_2D);
}

/* The picture itself as a mesh: every crossing stands as high as the picture
 * is bright there, and has its colour. The amount is how high; a beat lifts
 * it. */
#define NET_X 52
#define NET_Y 34

static struct { float x, y, z, c[3]; } net[NET_Y + 1][NET_X + 1];

/* The small picture between its points: colours from 0 to 1. */
static void tiny_at(float s, float t, float *c)
{
    unsigned char *a, *b;
    int i, j, k;

    in_picture(&s, &t);
    s = s * TINY_W - 0.5f;
    t = t * TINY_H - 0.5f;
    s = s < 0.0f ? 0.0f : s > TINY_W - 1.01f ? TINY_W - 1.01f : s;
    t = t < 0.0f ? 0.0f : t > TINY_H - 1.01f ? TINY_H - 1.01f : t;
    i = (int)s;
    j = (int)t;
    s -= i;
    t -= j;
    a = tiny[j][i];
    b = tiny[j + 1][i];
    for (k = 0; k < 3; k++)
        c[k] = ((a[k] * (1.0f - s) + a[k + 3] * s) * (1.0f - t) + (b[k] * (1.0f - s) + b[k + 3] * s) * t) / 255.0f;
}

/* The rows as they lie: on Fly over the picture comes again and again, every
 * other time turned over, so that its edges meet. */
#define NET_FAR 46

static struct { int row; float y, light; } lie[NET_FAR + 1];

static void net_point(int j, int i, float c, float least)
{
    int k = lie[j].row;
    float *n = net[k][i].c;

    c *= lie[j].light;
    glColor3f(c * V(P_RED) * (least + n[0]), c * V(P_GREEN) * (least + n[1]), c * V(P_BLUE) * (least + n[2]));
    glVertex3f(net[k][i].x, lie[j].y, net[k][i].z);
}

/* Up to NET_FAR rows from just ahead into the dark, seen by a camera that
 * looks one way and goes on over them. */
static int over_net(float angle, float tall)
{
    float gone = angle * 0.12f, step = 2.0f * height() / NET_Y * 1.7f, d;
    int first = (int)floor(gone), j, k;

    for (j = 0; j <= NET_FAR; j++) {
        k = (first + j) % (2 * NET_Y);
        if (k < 0) k += 2 * NET_Y;
        lie[j].row = k > NET_Y ? 2 * NET_Y - k : k;
        lie[j].y = (j - (gone - first)) * step;
        d = lie[j].y / ((NET_FAR - 1) * step);
        d = d < 0.0f ? 0.0f : d > 1.0f ? 1.0f : d;
        lie[j].light = 1.0f - d * d;
    }
    over_view();
    glRotatef(-66.0f, 1.0f, 0.0f, 0.0f);
    glTranslatef(0.0f, 0.0f, -(0.85f * tall + 0.45f));
    glScalef(1.7f * 0.75f * win_w / win_h, 1.0f, 1.0f);
    return NET_FAR;
}


static void draw_net(float angle, float light)
{
    static float high[NET_Y + 3][NET_X + 3];
    float a = angle * (float)PI / 180.0f, size = V(P_SIZE), tall = (0.10f + 1.1f * V(P_AMOUNT)) * (1.0f + 0.6f * beat), h;
    int i, j, add, view = (int)SET(P_VIEW), rows = NET_Y;

    for (j = 0; j <= NET_Y; j++)
        for (i = 0; i <= NET_X; i++) {
            tiny_at((float)i / NET_X, (float)j / NET_Y, net[j][i].c);
            high[j + 1][i + 1] = 0.30f * net[j][i].c[0] + 0.59f * net[j][i].c[1] + 0.11f * net[j][i].c[2];
            net[j][i].x = (2.0f * i / NET_X - 1.0f) * 4.0f / 3.0f;
            net[j][i].y = (2.0f * j / NET_Y - 1.0f) * height();
        }
    /* Each height with its neighbours', for slopes instead of steps. */
    for (j = 0; j <= NET_Y; j++) {
        high[j + 1][0] = high[j + 1][1];
        high[j + 1][NET_X + 2] = high[j + 1][NET_X + 1];
    }
    memcpy(high[0], high[1], sizeof high[0]);
    memcpy(high[NET_Y + 2], high[NET_Y + 1], sizeof high[0]);
    for (j = 0; j <= NET_Y; j++)
        for (i = 0; i <= NET_X; i++) {
            h = 4.0f * high[j + 1][i + 1] + 2.0f * (high[j][i + 1] + high[j + 2][i + 1] + high[j + 1][i] + high[j + 1][i + 2])
              + high[j][i] + high[j][i + 2] + high[j + 2][i] + high[j + 2][i + 2];
            h *= tall / 16.0f;
            /* It follows a little late, or noise would make it shiver. */
            net[j][i].z += (h - net[j][i].z) * (rough ? 0.0f : 0.4f);
        }
    if (view >= OVER) {
        rows = over_net(angle, tall);
    } else {
        for (j = 0; j <= NET_Y; j++) {
            lie[j].row = j;
            lie[j].y = net[j][0].y;
            lie[j].light = 1.0f;
        }
        if (view == STILL) a = 0.0f;
        deep_view();
        glScalef(size, size, size);
        glRotatef(-44.0f + 8.0f * (float)sin(a * 0.31), 1.0f, 0.0f, 0.0f);
        glRotatef(24.0f * (float)sin(a * 0.4), 0.0f, 0.0f, 1.0f);
        glTranslatef(0.0f, 0.0f, -0.35f * tall);
    }
    glDisable(GL_TEXTURE_2D);
    /* All of it dark first, to hide what is behind; then the lines. */
    for (j = rows - 1; j >= 0; j--) {
        glBegin(GL_TRIANGLE_STRIP);
        for (i = 0; i <= NET_X; i++) {
            net_point(j + 1, i, 0.22f * light, 0.0f);
            net_point(j, i, 0.22f * light, 0.0f);
        }
        glEnd();
    }
    add = fine_lines();
    if (!rough)
        for (i = 0; i <= NET_X; i += 2) {
            glBegin(GL_LINE_STRIP);
            for (j = rows; j >= 0; j--) net_point(j, i, 0.8f * light, 0.10f);
            glEnd();
        }
    for (j = rows; j >= 0; j--) {
        glBegin(GL_LINE_STRIP);
        for (i = 0; i <= NET_X; i++) net_point(j, i, 1.15f * light, 0.10f);
        glEnd();
    }
    end_lines(add);
    glEnable(GL_TEXTURE_2D);
}

/* ------------------------------------------------- city, titles, morph */

/*
 * City: blocks on a grid with a street down the middle. A tower is as high as
 * the note of its column is loud or, without sound, as the picture is bright
 * there. The fronts are one great screen for the picture. */
#define CITY_X  14
#define CITY_Z  18

/* Rows of windows, some of them dark, for the walls. */
static void use_windows(void)
{
    static GLuint tex = 0;
    static unsigned char m[64][64][4];
    unsigned int u = 12345;
    int x, y, v, lit[8][8];

    if (tex != 0) {
        glBindTexture(GL_TEXTURE_2D, tex);
        return;
    }
    for (y = 0; y < 8; y++)
        for (x = 0; x < 8; x++) {
            u = u * 1103515245u + 12345u;
            v = (int)(u >> 16) & 255;
            lit[y][x] = v < 70 ? 45 : 170 + v / 3;
        }
    for (y = 0; y < 64; y++)
        for (x = 0; x < 64; x++) {
            v = (x & 7) < 1 || (x & 7) > 6 || (y & 7) < 2 ? 16 : lit[y / 8][x / 8];
            m[y][x][0] = m[y][x][1] = m[y][x][2] = (unsigned char)v;
            m[y][x][3] = 255;
        }
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_LINEAR);
    gluBuild2DMipmaps(GL_TEXTURE_2D, GL_RGBA, 64, 64, GL_RGBA, GL_UNSIGNED_BYTE, m);
}

/* The walls again, to multiply what is there by twice the picture itself or
 * by twice the windows. Gives whether it was adding. */
static int second_walls(int how)
{
    int add = glIsEnabled(GL_BLEND);

    glEnable(GL_BLEND);
    glBlendFunc(GL_DST_COLOR, GL_SRC_COLOR);
    if (how == WINDOWS) use_windows();
    return add;
}

static void end_walls(int add)
{
    glBindTexture(GL_TEXTURE_2D, cur->tex);
    glBlendFunc(GL_ONE, GL_ONE);
    if (!add) glDisable(GL_BLEND);
}

/* A wall from x0, z0 to x1, z1, with the picture from s0 to s1 and up to t. */
static void wall(float x0, float z0, float x1, float z1, float h, float s0, float s1, float t, float light, int again, int how, int seed)
{
    float a, b;

    if (again && how == WINDOWS) {
        a = (seed & 7) / 8.0f;
        b = ((seed >> 3) & 7) / 8.0f;
        glTexCoord2f(a, b);                 glVertex3f(x0, 0.0f, z0);
        glTexCoord2f(a + 0.5f, b);          glVertex3f(x1, 0.0f, z1);
        glTexCoord2f(a + 0.5f, b + h);      glVertex3f(x1, h, z1);
        glTexCoord2f(a, b + h);             glVertex3f(x0, h, z0);
        return;
    }
    if (!again) glColor3f(light * V(P_RED), light * V(P_GREEN), light * V(P_BLUE));
    at_picture(s0, 0.0f);   glVertex3f(x0, 0.0f, z0);
    at_picture(s1, 0.0f);   glVertex3f(x1, 0.0f, z1);
    at_picture(s1, t);      glVertex3f(x1, h, z1);
    at_picture(s0, t);      glVertex3f(x0, h, z0);
}

/*
 * Down in the streets. They run half way between the towers, one to each unit;
 * the way goes four blocks on, three to the right, four on and three to the
 * left, for ever. */
#define BEND    0.4f            /* how early a corner is begun */
#define SEE     8               /* blocks */

static void way_at(float u, float *x, float *z)
{
    static int leg[4] = { 4, 3, 4, 3 }, dx[5] = { 0, 1, 0, -1, 0 }, dz[5] = { 1, 0, 1, 0, 1 };
    float bend = BEND * (float)PI / 2.0f, all = 14.0f - 8.0f * BEND + 4.0f * bend, n, s, t, a, b;
    int i;

    n = (float)floor(u / all);
    u -= n * all;
    *x = 0.5f;
    *z = 0.5f + 8.0f * n;
    for (i = 0; i < 3; i++) {
        s = leg[i] - 2.0f * BEND + bend;
        if (u < s) break;
        u -= s;
        *x += dx[i] * leg[i];
        *z += dz[i] * leg[i];
    }
    s = leg[i] - 2.0f * BEND;
    if (u < s) {
        a = BEND + u;
        b = 0.0f;
    } else {
        t = (u - s) / BEND;
        a = BEND + s + BEND * (float)sin(t);
        b = BEND * (1.0f - (float)cos(t));
    }
    *x += dx[i] * a + dx[i + 1] * b;
    *z += dz[i] * a + dz[i + 1] * b;
}

/* Which way to look at u, in radians: 0 is on, more is to the right. */
static float look_at(float u)
{
    float x0, z0, x1, z1;

    way_at(u - 0.25f, &x0, &z0);
    way_at(u + 0.75f, &x1, &z1);
    return (float)atan2(x1 - x0, z1 - z0);
}

static void draw_streets(float angle, float light)
{
    static float high[32][32];
    static int held_x[32][32], held_z[32][32];
    static struct { float x, z, h, t, light, c[3]; int ix, iz, seed; } b[(2 * SEE + 1) * (2 * SEE + 1)], *q;
    float u = angle * 0.024f, x, z, way, fx, fz, rx, rz, d, side, to, h, e, w = 0.27f, across, tall = 0.6f + 4.0f * V(P_AMOUNT), eye, field = 62.0f / (V(P_SIZE) < 0.6f ? 0.6f : V(P_SIZE)), red = V(P_RED), green = V(P_GREEN), blue = V(P_BLUE), s;
    int how = (int)SET(P_WALLS), sound, n = 0, i, k, m, ix, iz, pass, add = 0, more = 0;
    unsigned int v;

    hear();
    sound = bands > 0 && now() - band_time < 1.0;
    way_at(u, &x, &z);
    way = look_at(u);
    fx = (float)sin(way);
    fz = (float)cos(way);
    rx = fz;
    rz = -fx;
    eye = 0.42f + 0.10f * (float)sin(u * 0.7);
    across = (float)tan(field * PI / 360.0) * win_w / win_h;

    /* The towers that may be in sight. */
    for (iz = (int)floor(z) - SEE; iz <= (int)floor(z) + SEE; iz++)
        for (ix = (int)floor(x) - SEE; ix <= (int)floor(x) + SEE; ix++) {
            d = (ix - x) * fx + (iz - z) * fz;
            side = (float)fabs((ix - x) * rx + (iz - z) * rz);
            if (d < -0.4f || side > d * across + 0.9f || d * d + side * side > (float)SEE * SEE || n >= (int)(sizeof b / sizeof b[0])) continue;
            q = &b[n++];
            q->ix = ix;
            q->iz = iz;
            q->x = (float)ix;
            q->z = (float)iz;
            v = (unsigned int)iz * 73856093u ^ (unsigned int)ix * 19349663u;
            v = (v ^ (v >> 13)) * 1274126177u;
            q->seed = (int)(v >> 20);
            tiny_at(there_and_back((ix + 0.5f) / 4.0f), there_and_back((iz + 0.5f) / 4.0f), q->c);
            to = sound ? band_at(((v >> 8) & 255) / 255.0f) : 0.30f * q->c[0] + 0.59f * q->c[1] + 0.11f * q->c[2];
            to = 0.15f + (0.45f + 0.75f * ((v >> 16) & 255) / 255.0f) * (to * (0.35f + 0.65f * to) + 0.30f * beat);
            i = ix & 31;
            k = iz & 31;
            if (held_x[k][i] != ix || held_z[k][i] != iz) {
                held_x[k][i] = ix;
                held_z[k][i] = iz;
                high[k][i] = to;
            }
            if (!rough) high[k][i] += (to - high[k][i]) * (to > high[k][i] ? 0.35f : 0.12f);
            h = high[k][i];
            q->t = h > 1.0f ? 1.0f : 0.15f + 0.85f * h;
            q->h = 0.55f + h * tall;
            d = (float)sqrt(d * d + side * side) / SEE;
            q->light = d < 1.0f ? light * (1.0f - d * d) : 0.0f;
        }

    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    gluPerspective(field, (double)win_w / win_h, 0.05, 20.0);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    glRotatef(14.0f * (look_at(u + 0.3f) - look_at(u - 0.3f)), 0.0f, 0.0f, 1.0f);   /* into the bend */
    glRotatef(-9.0f, 1.0f, 0.0f, 0.0f);
    glRotatef(way * 180.0f / (float)PI, 0.0f, 1.0f, 0.0f);
    glScalef(1.0f, 1.0f, -1.0f);            /* on is into the screen */
    glTranslatef(-x, -eye, -z);

    for (pass = 0; pass < (how == PLAIN ? 1 : 2); pass++) {
        if (pass == 1) {
            add = second_walls(how);
            glColor3f(1.0f, 1.0f, 1.0f);
        }
        glBegin(GL_QUADS);
        for (q = b; q < b + n; q++) {
            e = (float)fabs(x - q->x) > w ? (x > q->x ? w : -w) : 0.0f;
            if (e != 0.0f) {
                s = (float)(q->iz - 4 * (int)floor(q->iz / 4.0f));
                m = (int)floor(q->iz / 4.0f) & 1;
                s = m ? 4.0f - s : s;
                to = m ? -1.0f : 1.0f;
                wall(q->x + e, q->z - w, q->x + e, q->z + w, q->h, (s + to * 0.03f) / 4.0f, (s + to * 0.97f) / 4.0f, q->t, 0.72f * q->light, pass, how, q->seed);
            }
            e = (float)fabs(z - q->z) > w ? (z > q->z ? w : -w) : 0.0f;
            if (e != 0.0f) {
                s = (float)(q->ix - 4 * (int)floor(q->ix / 4.0f));
                m = (int)floor(q->ix / 4.0f) & 1;
                s = m ? 4.0f - s : s;
                to = m ? -1.0f : 1.0f;
                wall(q->x - w, q->z + e, q->x + w, q->z + e, q->h, (s + to * 0.03f) / 4.0f, (s + to * 0.97f) / 4.0f, q->t, q->light, pass, how, q->seed >> 3);
            }
        }
        glEnd();
        if (pass == 1) end_walls(add);
    }
    glDisable(GL_TEXTURE_2D);
    if (!rough) {
        more = fine_lines();
        /* The edges that can be seen: up a corner, over the top, and down. */
        for (q = b; q < b + n; q++) {
            d = 1.1f * q->light;
            glColor3f(d * red * (0.15f + q->c[0]), d * green * (0.15f + q->c[1]), d * blue * (0.15f + q->c[2]));
            for (m = 0; m < 2; m++) {
                e = m ? z - q->z : x - q->x;
                if (fabs(e) <= w) continue;
                e = e > 0.0f ? w : -w;
                glBegin(GL_LINE_STRIP);
                for (k = 0; k < 4; k++) {
                    to = k < 2 ? -w : w;
                    glVertex3f(q->x + (m ? to : e), k == 1 || k == 2 ? q->h : 0.0f, q->z + (m ? e : to));
                }
                glEnd();
            }
        }
        /* The middle of the streets, in dashes, and the foot of the walls. */
        glBegin(GL_LINES);
        for (q = b; q < b + n; q++) {
            d = 0.8f * q->light;
            glColor3f(0.10f * d * red, 0.50f * d * green, d * blue);
            for (k = 0; k < 2; k++) {
                to = -0.25f + 0.5f * k;
                glVertex3f(q->x + 0.5f, 0.0f, q->z + to - 0.1f);
                glVertex3f(q->x + 0.5f, 0.0f, q->z + to + 0.1f);
                glVertex3f(q->x + to - 0.1f, 0.0f, q->z + 0.5f);
                glVertex3f(q->x + to + 0.1f, 0.0f, q->z + 0.5f);
            }
            e = x > q->x ? w : -w;
            glVertex3f(q->x + e, 0.0f, q->z - w);
            glVertex3f(q->x + e, 0.0f, q->z + w);
            e = z > q->z ? w : -w;
            glVertex3f(q->x - w, 0.0f, q->z + e);
            glVertex3f(q->x + w, 0.0f, q->z + e);
        }
        glEnd();
        end_lines(more);
    }
    glEnable(GL_TEXTURE_2D);
}

static void draw_city(float angle, float light)
{
    static float high[CITY_Z][CITY_X];
    static int held[CITY_Z];
    float a = angle * (float)PI / 180.0f, size = V(P_SIZE), tall = 0.5f + 4.5f * V(P_AMOUNT), gone, turn = 0.0f, eye = 0.0f;
    float c[CITY_Z][CITY_X][3], z[CITY_Z], fog[CITY_Z], x, x0, x1, z0, z1, h, d, to, grain, s, side, red = V(P_RED), green = V(P_GREEN), blue = V(P_BLUE);
    int view = (int)SET(P_VIEW), over = view == OVER, sound, first, i, k, m, r, at[CITY_Z], add, how = (int)SET(P_WALLS), pass;
    unsigned int u;

    if (view == STREETS) {
        draw_streets(angle, light);
        return;
    }

    hear();
    sound = bands > 0 && now() - band_time < 1.0;
    gone = over ? angle * 0.045f : 0.0f;
    first = (int)floor(gone);
    for (k = 0; k < CITY_Z; k++) {
        r = first + k;
        m = at[k] = (r % CITY_Z + CITY_Z) % CITY_Z;
        if (held[m] != r) {             /* a new row, far off in the dark */
            held[m] = r;
            for (i = 0; i < CITY_X; i++) high[m][i] = 0.0f;
        }
        z[k] = over ? -(k + 0.5f - (gone - first)) : 0.5f * (CITY_Z - 1) - k;
        fog[k] = over ? -z[k] / (CITY_Z - 0.5f) : 0.55f * k / (CITY_Z - 1);
        fog[k] = fog[k] < 0.0f ? 1.0f : light * (1.0f - fog[k] * fog[k]);
        for (i = 0; i < CITY_X; i++) {
            tiny_at((i + 0.5f) / CITY_X, there_and_back((r + 0.5f) / CITY_Z), c[k][i]);
            u = (unsigned int)r * 73856093u ^ (unsigned int)i * 19349663u;
            u = (u ^ (u >> 13)) * 1274126177u;
            grain = 0.45f + 0.75f * ((u >> 16) & 255) / 255.0f;
            to = sound ? band_at(i / (CITY_X - 1.0f)) : 0.30f * c[k][i][0] + 0.59f * c[k][i][1] + 0.11f * c[k][i][2];
            to = 0.06f + grain * (to * (0.35f + 0.65f * to) + 0.30f * beat);
            if (!rough) high[m][i] += (to - high[m][i]) * (to > high[m][i] ? 0.35f : 0.12f);
        }
    }
    if (over) {
        over_view();
        glRotatef(9.0f, 1.0f, 0.0f, 0.0f);
        glTranslatef(0.0f, -(0.9f + 0.28f * tall), 0.0f);
    } else {
        turn = view == STILL ? 0.0f : 32.0f * (float)sin(a * 0.3);
        deep_view();
        glTranslatef(0.0f, -0.20f, 0.0f);
        glScalef(0.165f * size, 0.165f * size, 0.165f * size);
        glRotatef(27.0f, 1.0f, 0.0f, 0.0f);
        glRotatef(turn, 0.0f, 1.0f, 0.0f);
        eye = -16.0f / (size < 0.3f ? 0.3f : size) * (float)sin(turn * PI / 180.0);
    }
    /* The walls that can be seen: the front, and the one towards the eye. */
    for (add = pass = 0; pass < (how == PLAIN ? 1 : 2); pass++) {
        if (pass == 1) {
            add = second_walls(how);
            glColor3f(1.0f, 1.0f, 1.0f);
        }
        glBegin(GL_QUADS);
        for (k = 0; k < CITY_Z; k++) {
            z0 = z[k] + 0.33f;
            z1 = z[k] - 0.33f;
            for (i = 0; i < CITY_X; i++) {
                x = i - 0.5f * (CITY_X - 1) + (i < CITY_X / 2 ? -0.35f : 0.35f);
                x0 = x - 0.33f;
                x1 = x + 0.33f;
                h = high[at[k]][i];
                to = h > 1.0f ? 1.0f : h;
                h *= tall;
                s = (float)i / CITY_X;
                r = at[k] * 5 + i * 11;
                wall(x0, z0, x1, z0, h, s, s + 1.0f / CITY_X, to, fog[k], pass, how, r);
                if (eye > x0 && eye < x1) continue;
                side = eye < x0 ? x0 : x1;
                wall(side, z0, side, z1, h, s, s + 1.0f / CITY_X, to, 0.38f * fog[k], pass, how, r >> 1);
            }
        }
        glEnd();
        if (pass == 1) end_walls(add);
    }
    glDisable(GL_TEXTURE_2D);
    /* The roofs, then the edges and the streets in light. */
    for (m = 0; m < (rough ? 1 : 2); m++) {
        if (m == 1) add = fine_lines();
        if (m == 0) glBegin(GL_QUADS);
        for (k = 0; k < CITY_Z; k++) {
            z0 = z[k] + 0.33f;
            z1 = z[k] - 0.33f;
            for (i = 0; i < CITY_X; i++) {
                x = i - 0.5f * (CITY_X - 1) + (i < CITY_X / 2 ? -0.35f : 0.35f);
                x0 = x - 0.33f;
                x1 = x + 0.33f;
                h = high[at[k]][i] * tall;
                d = fog[k] * (m == 0 ? 0.55f : 1.1f);
                s = m == 0 ? 0.03f : 0.15f;
                glColor3f(d * red * (s + c[k][i][0]), d * green * (s + c[k][i][1]), d * blue * (s + c[k][i][2]));
                if (m == 1) glBegin(GL_LINE_LOOP);
                glVertex3f(x0, h, z0);
                glVertex3f(x1, h, z0);
                glVertex3f(x1, h, z1);
                glVertex3f(x0, h, z1);
                if (m == 1) glEnd();
            }
        }
        if (m == 0) glEnd();
    }
    if (!rough) {
        glBegin(GL_LINES);
        for (k = 0; k < CITY_Z; k++) {
            d = 0.45f * fog[k];
            glColor3f(0.10f * d * red, 0.45f * d * green, d * blue);
            glVertex3f(-0.5f * CITY_X - 0.35f, 0.0f, z[k] - 0.5f);
            glVertex3f(0.5f * CITY_X + 0.35f, 0.0f, z[k] - 0.5f);
        }
        for (i = 0; i <= CITY_X + 1; i++) {
            x = i <= CITY_X / 2 ? i - 0.5f * CITY_X - 0.35f : i - 1 - 0.5f * CITY_X + 0.35f;
            d = 0.45f * fog[0];
            glColor3f(0.10f * d * red, 0.45f * d * green, d * blue);
            glVertex3f(x, 0.0f, z[0] + 0.5f);
            d = 0.45f * fog[CITY_Z - 1];
            glColor3f(0.10f * d * red, 0.45f * d * green, d * blue);
            glVertex3f(x, 0.0f, z[CITY_Z - 1] - 0.5f);
        }
        glEnd();
        end_lines(add);
    }
    glEnable(GL_TEXTURE_2D);
}

/*
 * Chrome titles. A letter is one or more lines on a grid 4 wide and 6 high,
 * each point two digits; a line that ends where it began is closed. An a, b
 * or c after a point makes its corner a curve that begins 1, 1.5 or 2 before
 * it. The lines are drawn wide, with a slope along their edges, and deep.
 */
static char *letter[64] = {
    "", "0206 0001", "0406 2426", "", "", "", "4004a06a36a34a02a00a30a42", "0406", "1605b01b10", "0615b11b00", "",
    "0343 2125", "1100", "0333", "0001", "0046", "0306c46c40c00c03", "051610", "0506b46b43b0040",
    "0506b46b43b13 1343b40b00b01", "30360242", "46060343b40b00b01", "4546b06c00b40b43b03", "064610",
    "2303b06b46b43b23 2303b00b40b43b23", "0100b40c46b06b03b43", "0102 0405", "", "", "", "", "0506b46b44b24b23 2021",
    "", "002640 1232", "030646b43b03 0343b40b0003", "4546c06c00c40c41", "000646c40c00", "46060040 0333",
    "460600 0333", "4546c06c00c40c4323", "0006 4046 0343", "0006", "4640c00c01", "0006 460340", "060040",
    "0006234640", "00064046", "0306c46c40c00c03", "000646b43b03", "0306c46c40c00c03 2240", "000646b43b03 2340",
    "4546b06b03b43b40b00b01", "0646 2620", "0600c40c46", "062046", "0610233046", "0046 0640", "062346 2320",
    "06460040", "", "", "", "", ""
};

#define STEPS   5               /* pieces in a curve, at most */
#define TITLE   40              /* characters */
#define FRONT   0.30f           /* half as wide as the flat of a line */
#define WIDTH   0.56f           /* and with its slopes */

struct corner { float x, y, nx, ny, nz; int z; };       /* z: 0 front, 1 shoulder, 2 back */
struct glyph { int n, done; float wide; struct corner *c; };

static char title[TITLE + 1] = "O2FX";
static double title_time = 0.0;         /* when it began to fly in */

/* Take the first of `text` that there are letters for. */
static void set_title(const char *text)
{
    int n = 0, c;

    for (; *text && n < TITLE; text++) {
        c = (unsigned char)*text;
        if (c >= 'a' && c <= 'z') c += 'A' - 'a';
        if (c == '|' || c == '\n') c = '|';
        else if (c < 32 || c >= 96 || (c != ' ' && letter[c - 32][0] == 0)) continue;
        title[n++] = (char)c;
    }
    title[n] = 0;
    title_time = now();
    title_stale = 1;
}

static char *title_now(void)
{
    return title;
}

static void corner(struct glyph *g, float x, float y, int z, float nx, float ny, float nz)
{
    struct corner *c = &g->c[g->n++];

    c->x = x; c->y = y; c->z = z;
    c->nx = nx; c->ny = ny; c->nz = nz;
}

/* Between the edge a-b at the front and c-d further out: the slope, and the
 * wall behind it. The way out is na at one end and nb at the other. */
static void slope(struct glyph *g, float *a, float *b, float *c, float *d, float *na, float *nb)
{
    corner(g, a[0], a[1], 0, 0.7f * na[0], 0.7f * na[1], 0.71f);
    corner(g, b[0], b[1], 0, 0.7f * nb[0], 0.7f * nb[1], 0.71f);
    corner(g, d[0], d[1], 1, 0.7f * nb[0], 0.7f * nb[1], 0.71f);
    corner(g, c[0], c[1], 1, 0.7f * na[0], 0.7f * na[1], 0.71f);
    corner(g, c[0], c[1], 1, na[0], na[1], 0.0f);
    corner(g, d[0], d[1], 1, nb[0], nb[1], 0.0f);
    corner(g, d[0], d[1], 2, nb[0], nb[1], 0.0f);
    corner(g, c[0], c[1], 2, na[0], na[1], 0.0f);
}

/* Read a line of a letter into p, its curves in `steps` pieces each. Gives
 * the points; *text is left at the next line. */
#define POINTS  64

static int read_line(char **text, int steps, float p[POINTS][2])
{
    float c[16][3], in[2], out[2], a, b, len, t, u, w[4];
    char *s = *text;
    int corners, i, j, k, n = 0;

    for (corners = 0; s[0] >= '0' && s[1] >= '0' && corners < 16; corners++) {
        c[corners][0] = (float)(s[0] - '0');
        c[corners][1] = (float)(s[1] - '0');
        c[corners][2] = 0.0f;
        s += 2;
        if (*s >= 'a') c[corners][2] = 1.0f + 0.5f * (*s++ - 'a');
    }
    if (*s == ' ') s++;
    *text = s;
    for (i = 0; i < corners && n + steps + 1 < POINTS; i++) {
        if (c[i][2] == 0.0f || i == 0 || i == corners - 1) {
            p[n][0] = c[i][0];
            p[n++][1] = c[i][1];
            continue;
        }
        /* As far along each side as there is room for beside the next curve. */
        for (j = 0; j < 2; j++) {
            k = j == 0 ? i - 1 : i + 1;
            a = c[k][0] - c[i][0];
            b = c[k][1] - c[i][1];
            len = (float)sqrt(a * a + b * b);
            t = c[i][2] + c[k][2] > len ? len * c[i][2] / (c[i][2] + c[k][2]) : c[i][2];
            (j == 0 ? in : out)[0] = a * t / len;
            (j == 0 ? in : out)[1] = b * t / len;
        }
        for (j = 0; j <= steps; j++) {          /* very nearly part of a circle */
            t = (float)j / steps;
            u = 1.0f - t;
            w[0] = u * u * u;
            w[1] = 3.0f * u * u * t * 0.448f;
            w[2] = 3.0f * u * t * t * 0.448f;
            w[3] = t * t * t;
            for (k = 0; k < 2; k++) p[n][k] = c[i][k] + in[k] * (w[0] + w[1]) + out[k] * (w[2] + w[3]);
            /* Two curves may meet at a point. */
            if (n == 0 || fabs(p[n][0] - p[n - 1][0]) + fabs(p[n][1] - p[n - 1][1]) > 0.01) n++;
        }
    }
    /* Or a curve may end where the line does. */
    if (n > 2 && fabs(p[n - 1][0] - p[n - 2][0]) + fabs(p[n - 1][1] - p[n - 2][1]) < 0.01) n--;
    return n;
}

static struct glyph *glyph_of(int ch, int steps)
{
    static struct glyph all[STEPS + 1][64];
    struct glyph *g = &all[steps][(ch - 32) & 63];
    char *s = letter[(ch - 32) & 63];
    static float p[POINTS][2], n[POINTS][2], m[POINTS][2];
    float in[2][2][2], out[2][2][2], way[2][2][2], tip[2], len, dot, end = WIDTH - FRONT, dx, dy, w;
    int count, closed, i, j, k, q;

    if (g->done) return g;
    g->done = 1;
    g->wide = 2.0f;                     /* a space */
    if (*s == 0) return g;
    g->c = (struct corner *)malloc((strlen(s) / 2 * (STEPS + 1) * 20 + 80) * sizeof(struct corner));
    if (g->c == NULL) die("out of memory");
    g->wide = 0.0f;
    while (*s) {
        count = read_line(&s, steps, p);
        for (i = 0; i < count; i++)
            if (p[i][0] > g->wide) g->wide = p[i][0];
        closed = p[0][0] == p[count - 1][0] && p[0][1] == p[count - 1][1];
        for (i = 0; i < count - 1; i++) {       /* to the left of each piece */
            dx = p[i + 1][0] - p[i][0];
            dy = p[i + 1][1] - p[i][1];
            len = (float)sqrt(dx * dx + dy * dy);
            n[i][0] = -dy / len;
            n[i][1] = dx / len;
        }
        for (i = 0; i < count; i++) {           /* where two meet, between them */
            j = i > 0 ? i - 1 : closed ? count - 2 : 0;
            k = i < count - 1 ? i : closed ? 0 : count - 2;
            dot = 1.0f + n[j][0] * n[k][0] + n[j][1] * n[k][1];
            if (dot < 0.4f) dot = 0.4f;
            m[i][0] = (n[j][0] + n[k][0]) / dot;
            m[i][1] = (n[j][1] + n[k][1]) / dot;
        }
        for (i = 0; i < count - 1; i++) {
            dx = n[i][1];
            dy = -n[i][0];
            for (j = 0; j < 2; j++)             /* its two ends */
                for (k = 0; k < 2; k++) {       /* left and right */
                    w = k == 0 ? 1.0f : -1.0f;
                    /* Round a curve the light goes round too. */
                    q = i + j;
                    len = (float)sqrt(m[q][0] * m[q][0] + m[q][1] * m[q][1]);
                    dot = m[q][0] / len * n[i][0] + m[q][1] / len * n[i][1];
                    way[j][k][0] = w * (dot > 0.95f ? m[q][0] / len : n[i][0]);
                    way[j][k][1] = w * (dot > 0.95f ? m[q][1] / len : n[i][1]);
                    for (q = 0; q < 2; q++) {
                        in[j][k][q] = p[i + j][q] + w * FRONT * m[i + j][q];
                        out[j][k][q] = p[i + j][q] + w * WIDTH * m[i + j][q];
                    }
                    if (!closed && j == 0 && i == 0) {
                        out[j][k][0] -= end * dx;
                        out[j][k][1] -= end * dy;
                    }
                    if (!closed && j == 1 && i == count - 2) {
                        out[j][k][0] += end * dx;
                        out[j][k][1] += end * dy;
                    }
                }
            corner(g, in[0][0][0], in[0][0][1], 0, 0.0f, 0.0f, 1.0f);
            corner(g, in[0][1][0], in[0][1][1], 0, 0.0f, 0.0f, 1.0f);
            corner(g, in[1][1][0], in[1][1][1], 0, 0.0f, 0.0f, 1.0f);
            corner(g, in[1][0][0], in[1][0][1], 0, 0.0f, 0.0f, 1.0f);
            slope(g, in[0][0], in[1][0], out[0][0], out[1][0], way[0][0], way[1][0]);
            slope(g, in[0][1], in[1][1], out[0][1], out[1][1], way[0][1], way[1][1]);
            tip[0] = -dx;
            tip[1] = -dy;
            if (!closed && i == 0) slope(g, in[0][0], in[0][1], out[0][0], out[0][1], tip, tip);
            tip[0] = dx;
            tip[1] = dy;
            if (!closed && i == count - 2) slope(g, in[1][0], in[1][1], out[1][0], out[1][1], tip, tip);
        }
    }
    return g;
}

/* One letter of the word: where its middle is, and how it is turned. */
static void draw_letter(struct glyph *g, float x, float y, float half, float deep, float yaw, float light, float sweep, int pass)
{
    float cy = (float)cos(yaw), sy = (float)sin(yaw), nx, nz, px, py, d, z;
    struct corner *c;
    int i, k, any, shine = pass == 2;
    float s[4];

    for (i = 0; i < g->n; i += 4) {
        c = g->c + i;
        /* Of a slope its outer edge, of a wall the one at the back. */
        if (pass == 1 && c->nz > 0.9f) continue;
        if (pass == 1) c += 2;
        for (any = k = 0; k < (pass == 1 ? 2 : 4); k++, c++) {
            px = (x + c->x - 0.5f * g->wide) / half;
            py = (y + c->y - 3.0f) / half;
            nx = c->nx * cy + c->nz * sy;
            nz = c->nz * cy - c->nx * sy;
            if (shine) {                /* a glint that runs along, and the lamp */
                if (c->z == 2 || c->nz < 0.1f) break;
                d = 1.0f - 3.5f * (float)fabs(px + 0.5f * py - sweep);
                d = d > 0.0f ? 0.9f * d * d : 0.0f;
                z = -0.36f * nx + 0.60f * c->ny + 0.71f * nz;
                if (z > 0.9f) d += (z - 0.9f) * 6.0f;
                s[k] = d * light;
                if (s[k] > 0.01f) any = 1;
                continue;
            }
            d = light * (0.80f + 0.20f * c->ny + (c->nz > 0.9f ? 0.12f : 0.0f)) * (nz > 0.0f ? 1.0f : 0.5f);
            if (c->z == 2) d *= 0.35f;
            glColor3f(d * V(P_RED), d * V(P_GREEN), d * V(P_BLUE));
            at_picture(there_and_back(0.5f + 0.34f * px + 0.20f * nx), there_and_back(0.5f + 0.5f * py + 0.24f * c->ny));
            z = c->z == 0 ? deep : c->z == 1 ? deep - 0.30f : -deep;
            glVertex3f(c->x - 0.5f * g->wide, c->y - 3.0f, z);
        }
        if (!any) continue;
        for (c = g->c + i, k = 0; k < 4; k++, c++) {
            glColor3f(s[k], s[k], s[k]);
            glVertex3f(c->x - 0.5f * g->wide, c->y - 3.0f, c->z == 0 ? deep : deep - 0.30f);
        }
    }
}

static void draw_titles(float angle, float light)
{
    char line[TITLE + 1][TITLE + 1], *p, *space;
    float wide[TITLE + 1], widest = 1.0f, a = angle * (float)PI / 180.0f, size = V(P_SIZE), deep = 0.4f + 2.2f * V(P_AMOUNT), scale, x, y, t, e, turn, sweep, r[4];
    double since = now() - title_time;
    int lines = 0, n = 0, i, k, m, pass, count, steps, add = 0;
    unsigned int u;
    struct glyph *g;

    n = (int)strlen(title);
    steps = n <= 10 ? STEPS : n <= 20 ? 4 : 3;
    n = 0;
    /* In lines of about a dozen, or where there is a bar. */
    for (p = title; *p || n > 0; ) {
        if (*p == 0 || *p == '|' || (*p == ' ' && n >= 1)) {
            space = strpbrk(*p ? p + 1 : p, " |");
            k = space ? (int)(space - p) - 1 : *p ? (int)strlen(p + 1) : 0;
            if (*p != ' ' || n + 1 + k > 12) {
                line[lines++][n] = 0;
                n = 0;
                if (*p) p++;
                continue;
            }
        }
        if (*p != ' ' || n > 0) line[lines][n++] = *p;
        p++;
    }
    if (lines == 0) return;
    for (i = 0; i < lines; i++) {
        for (wide[i] = -2.1f, p = line[i]; *p; p++) wide[i] += glyph_of(*p, steps)->wide + 2.1f;
        if (wide[i] > widest) widest = wide[i];
    }
    t = (float)win_w / win_h * 1.02f;
    scale = 2.0f * t / (widest + 1.2f);
    if (scale > 2.0f / (8.2f * lines)) scale = 2.0f / (8.2f * lines);
    if (scale > 0.17f) scale = 0.17f;
    scale *= size;
    turn = 26.0f * (float)sin(a * 0.8);
    sweep = 3.4f * (float)fmod(now() * 0.28, 1.0) - 1.7f;
    deep_view();
    glRotatef(5.0f * (float)sin(a * 0.53), 1.0f, 0.0f, 0.0f);
    glRotatef(turn, 0.0f, 1.0f, 0.0f);
    glScalef(scale, scale, scale);
    /* The letters, their edges once more as smooth lines, and the shine. */
    for (pass = 0; pass < (rough ? 1 : 3); pass++) {
        if (pass == 1) {
            add = fine_lines();
            glEnable(GL_TEXTURE_2D);
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
            glDepthRange(0.0, 0.99998);     /* not those inside where two cross */
        }
        if (pass == 2) {
            end_lines(add);
            glDisable(GL_TEXTURE_2D);
            glEnable(GL_BLEND);
            glBlendFunc(GL_ONE, GL_ONE);
        }
        for (count = i = 0; i < lines; i++) {
            x = -0.5f * wide[i];
            y = 8.2f * (0.5f * (lines - 1) - i);
            for (p = line[i]; *p; p++, count++) {
                g = glyph_of(*p, steps);
                e = 1.0f - ((float)since - 0.08f * count) / 0.9f;
                e = e < 0.0f ? 0.0f : e;
                if (g->n > 0 && e < 1.0f) {
                    /* Each blows its own way on a beat. */
                    u = (unsigned int)(count + 1) * 2654435761u;
                    for (m = 0; m < 4; m++) r[m] = ((u >> (m * 8)) & 255) / 127.5f - 1.0f;
                    e = e * e * e;
                    t = beat * beat;
                    glPushMatrix();
                    glTranslatef(x + 0.5f * g->wide + 7.0f * t * r[0], y + 6.0f * t * r[1], 5.0f * t * (r[2] + 0.6f) - 60.0f * e);
                    t = 9.0f * e + 2.2f * t * r[3];
                    glRotatef(t * 180.0f / (float)PI, 0.0f, 1.0f, 0.0f);
                    glBegin(pass == 1 ? GL_LINES : GL_QUADS);
                    draw_letter(g, x + 0.5f * g->wide, y, 0.5f * widest, deep * 0.5f, t + turn * (float)PI / 180.0f,
                                light * (1.0f - e), sweep, pass);
                    glEnd();
                    glPopMatrix();
                }
                x += g->wide + 2.1f;
            }
        }
    }
    glDisable(GL_BLEND);
    glEnable(GL_TEXTURE_2D);
}

/*
 * Morph: the metal again, on its way from one solid to another. They are all
 * made once, with a point of each for every point of the others.
 */
#define SOLIDS  4               /* ball, ring, cube, star */

static float solid[SOLIDS][ALONG + 1][AROUND + 1][3];
static float melt_from[ALONG + 1][AROUND + 1][3], melt_now[ALONG + 1][AROUND + 1][3];
static float melt_at = 1.0f, melt_rest = 0.0f;
static int melt_to = 0;

static void make_solids(void)
{
    static float way[12][3];
    float x, y, z, r, g = 0.5257f, h = 0.8507f, t;
    double u, v;
    int i, j, k;

    for (i = 0; i < 4; i++) {           /* the corners of an icosahedron */
        x = i & 1 ? g : -g;
        y = i & 2 ? h : -h;
        way[i][0] = x;     way[i][1] = y;     way[i][2] = 0.0f;
        way[i + 4][0] = 0.0f; way[i + 4][1] = x; way[i + 4][2] = y;
        way[i + 8][0] = y; way[i + 8][1] = 0.0f; way[i + 8][2] = x;
    }
    for (j = 0; j <= ALONG; j++)
        for (i = 0; i <= AROUND; i++) {
            u = 2.0 * PI * (i % AROUND) / AROUND;
            v = PI * j / ALONG;
            x = (float)(sin(v) * cos(u));
            y = (float)cos(v);
            z = (float)(sin(v) * sin(u));
            if (j == 0 || j == ALONG) x = z = 0.0f;
            solid[0][j][i][0] = 0.95f * x;
            solid[0][j][i][1] = 0.95f * y;
            solid[0][j][i][2] = 0.95f * z;
            t = 0.80f - 0.34f * (float)cos(2.0 * v);    /* from the hole, over the top */
            solid[1][j][i][0] = t * (float)cos(u);
            solid[1][j][i][1] = 0.34f * (float)sin(2.0 * v);
            solid[1][j][i][2] = t * (float)sin(u);
            r = 0.82f / (float)pow(pow(fabs(x), 9.0) + pow(fabs(y), 9.0) + pow(fabs(z), 9.0), 1.0 / 9.0);
            solid[2][j][i][0] = r * x;
            solid[2][j][i][1] = r * y;
            solid[2][j][i][2] = r * z;
            for (r = 0.0f, k = 0; k < 12; k++) {
                t = x * way[k][0] + y * way[k][1] + z * way[k][2];
                if (t > r) r = t;
            }
            r = 0.50f + 0.85f * (float)pow(r, 9.0);
            solid[3][j][i][0] = r * x;
            solid[3][j][i][1] = r * y;
            solid[3][j][i][2] = r * z;
        }
    memcpy(melt_now, solid[0], sizeof melt_now);
    memcpy(melt_from, solid[0], sizeof melt_from);
}

/* On to the next, from whatever it is now. */
static void next_solid(void)
{
    if (melt_at < 0.5f) return;
    memcpy(melt_from, melt_now, sizeof melt_from);
    melt_to = (melt_to + 1) % SOLIDS;
    melt_at = 0.0f;
    melt_rest = 0.0f;
}

/* A sixtieth of a second. With no beats it goes on by itself. */
static void move_morph(void)
{
    if (melt_at < 1.0f) {
        melt_at += 1.0f / 50.0f;
        if (melt_at > 1.0f) melt_at = 1.0f;
    } else if ((melt_rest += 1.0f / 60.0f) > 3.0f) {
        next_solid();
    }
}

static void shape_morph(float angle)
{
    static int made = 0;
    float a = angle * (float)PI / 180.0f, e, w, run, x, y, z, t;
    float cy = (float)cos(a * 0.7f), sy = (float)sin(a * 0.7f), cx = (float)cos(0.6f + a * 0.31f), sx = (float)sin(0.6f + a * 0.31f);
    int i, j, k;

    if (!made) make_solids();
    made = 1;
    e = melt_at * melt_at * (3.0f - 2.0f * melt_at);
    /* It runs most while it is on its way. */
    run = V(P_AMOUNT) * (0.10f + 0.9f * e * (1.0f - e) + 0.25f * beat);
    for (j = 0; j <= ALONG; j++)
        for (i = 0; i <= AROUND; i++) {
            for (k = 0; k < 3; k++) melt_now[j][i][k] = melt_from[j][i][k] + (solid[melt_to][j][i][k] - melt_from[j][i][k]) * e;
            x = melt_now[j][i][0];
            y = melt_now[j][i][1];
            z = melt_now[j][i][2];
            w = 1.0f + run * (float)(sin(x * 3.1 + a * 2.0) + sin(y * 3.7 - a * 1.6) + sin(z * 2.9 + a * 1.3)) / 3.0f;
            x *= w;
            y *= w;
            z *= w;
            t = x * cy + z * sy;
            z = z * cy - x * sy;
            metal[j][i].p[0] = t;
            metal[j][i].p[1] = y * cx - z * sx;
            metal[j][i].p[2] = y * sx + z * cx;
        }
    light_metal(0, 0);
}

/* --------------------------------------------------- shatter, wormhole */

/*
 * Shatter: a beat breaks the picture like glass, round a point, and the
 * pieces fly out and come back. They all go by one number, how far out they
 * are; each has a way and a turn of its own.
 */
#define SPOKES  15
#define BREAKS  7

struct shard { int n; float p[10][2], c[2], go[3], axis[3], spin; };

static struct shard shard[SPOKES * BREAKS];
static int shards = 0;
static float glass_out = 0.0f, glass_go = 0.0f, glass_rest = 0.0f;

/* What of the piece is inside: x or y no more than 1 on the side of `sign`. */
static void cut_shard(struct shard *q, int axis, float sign)
{
    float was[10][2], a, b, t;
    int i, j, k, n = q->n;

    memcpy(was, q->p, sizeof was);
    q->n = 0;
    for (i = 0; i < n; i++) {
        j = (i + 1) % n;
        a = 1.0f - sign * was[i][axis];
        b = 1.0f - sign * was[j][axis];
        if (a >= 0.0f && q->n < 10) {
            q->p[q->n][0] = was[i][0];
            q->p[q->n++][1] = was[i][1];
        }
        if ((a >= 0.0f) != (b >= 0.0f) && q->n < 10) {
            t = a / (a - b);
            for (k = 0; k < 2; k++) q->p[q->n][k] = was[i][k] + (was[j][k] - was[i][k]) * t;
            q->n++;
        }
    }
}

static void break_glass(void)
{
    static float ring[BREAKS + 1] = { 0.0f, 0.13f, 0.32f, 0.58f, 0.92f, 1.35f, 1.95f, 5.0f };
    float way[SPOKES], far[BREAKS + 1][SPOKES], at[2], x, y, len;
    struct shard *q;
    int i, j, k, m;

    at[0] = 0.55f * some();
    at[1] = 0.45f * some();
    for (i = 0; i < SPOKES; i++) {
        way[i] = 2.0f * (float)PI * (i + 0.33f * some()) / SPOKES;
        for (j = 0; j <= BREAKS; j++) far[j][i] = ring[j] * (j == BREAKS ? 1.0f : 1.0f + 0.17f * some());
    }
    for (shards = j = 0; j < BREAKS; j++)
        for (i = 0; i < SPOKES; i++) {
            q = &shard[shards];
            q->n = 0;
            for (k = 0; k < 4; k++) {           /* across is as far as 16:9 makes it */
                if (j == 0 && k == 3) break;
                m = k == 1 || k == 2 ? (i + 1) % SPOKES : i;
                len = far[k < 2 ? j + 1 : j][m];
                q->p[k][0] = at[0] + len * (float)cos(way[m]) / WIDE;
                q->p[k][1] = at[1] + len * (float)sin(way[m]);
                q->n++;
            }
            for (k = 0; k < 4 && q->n >= 3; k++) cut_shard(q, k & 1, k < 2 ? 1.0f : -1.0f);
            if (q->n < 3) continue;
            for (x = y = 0.0f, k = 0; k < q->n; k++) {
                x += q->p[k][0] / q->n;
                y += q->p[k][1] / q->n;
            }
            q->c[0] = x;
            q->c[1] = y;
            x = (x - at[0]) * WIDE;
            y -= at[1];
            len = (float)sqrt(x * x + y * y) + 0.25f;
            q->go[0] = 1.1f * x / len + 0.35f * some();
            q->go[1] = 0.9f * y / len + 0.35f * some();
            q->go[2] = 0.35f + 0.75f * (some() + 1.0f) / (0.6f + len);
            for (len = 0.01f, k = 0; k < 3; k++) {
                q->axis[k] = some();
                len += q->axis[k] * q->axis[k];
            }
            q->axis[0] += 0.1f;
            len = (float)sqrt(q->axis[0] * q->axis[0] + q->axis[1] * q->axis[1] + q->axis[2] * q->axis[2]) + 1e-6f;
            for (k = 0; k < 3; k++) q->axis[k] /= len;
            q->spin = 2.6f * some() + 1.2f;
            shards++;
        }
}

static void hit_glass(float strength)
{
    if (glass_out <= 0.0f) break_glass();
    if (glass_go < 0.075f * strength) glass_go = 0.075f * strength;
    glass_rest = 0.0f;
}

/* A sixtieth of a second: out fast, back slowly. Left alone it breaks now
 * and then. */
static void move_glass(void)
{
    if (glass_out > 0.0f || glass_go > 0.0f) {
        glass_go -= 0.0030f * glass_out + 0.0007f;
        if (glass_go < 0.0f) glass_go *= 0.91f;
        glass_out += glass_go;
        if (glass_out > 1.8f) glass_out = 1.8f;
        if (glass_out <= 0.0f) glass_out = glass_go = 0.0f;
    } else if ((glass_rest += 1.0f / 60.0f) > 4.0f) {
        hit_glass(0.9f);
    }
}

static void draw_glass(float light, float wide)
{
    static float seen[SPOKES * BREAKS][10][3], face[SPOKES * BREAKS][3];
    float out = glass_out, far = 0.25f + 0.95f * V(P_AMOUNT), w, h = 1.2426f * V(P_SIZE), c, s, x, y, u, e, d, n[3], a[3], b[3];
    float red = V(P_RED), green = V(P_GREEN), blue = V(P_BLUE);
    struct shard *q;
    int i, j, k, add;

    w = h * (CUT && wide > WIDE ? WIDE : wide);
    if (CUT && wide < WIDE) h = w / WIDE;
    deep_view();
    glColor3f(light * red, light * green, light * blue);
    if (out <= 0.0f || shards == 0) {
        picture_quad(w, h);
        return;
    }
    for (i = 0, q = shard; i < shards; i++, q++) {
        c = (float)cos(q->spin * out * far);
        s = (float)sin(q->spin * out * far);
        a[0] = q->axis[0];
        a[1] = q->axis[1];
        a[2] = q->axis[2];
        for (j = 0; j < q->n; j++) {            /* turned about its middle */
            x = (q->p[j][0] - q->c[0]) * w;
            y = (q->p[j][1] - q->c[1]) * h;
            u = (a[0] * x + a[1] * y) * (1.0f - c);
            seen[i][j][0] = x * c - a[2] * y * s + a[0] * u + q->c[0] * w + q->go[0] * out * far;
            seen[i][j][1] = y * c + a[2] * x * s + a[1] * u + q->c[1] * h + (q->go[1] - 0.25f * out) * out * far;
            seen[i][j][2] = (a[0] * y - a[1] * x) * s + a[2] * u + q->go[2] * out * far;
        }
        face[i][0] = a[1] * s + a[0] * a[2] * (1.0f - c);
        face[i][1] = -a[0] * s + a[1] * a[2] * (1.0f - c);
        face[i][2] = c + a[2] * a[2] * (1.0f - c);
    }
    glBegin(GL_TRIANGLES);
    for (i = 0, q = shard; i < shards; i++, q++) {
        d = light * (0.50f + 0.50f * (float)fabs(face[i][2]));
        glColor3f(d * red, d * green, d * blue);
        for (j = 1; j < q->n - 1; j++)
            for (k = 0; k < 3; k++) {
                add = k == 0 ? 0 : j + k - 1;
                at_picture(0.5f + 0.5f * q->p[add][0], 0.5f + 0.5f * q->p[add][1]);
                glVertex3fv(seen[i][add]);
            }
    }
    glEnd();
    glDisable(GL_TEXTURE_2D);
    /* How thick the glass is, behind the picture. */
    e = 0.045f * V(P_SIZE);
    glBegin(GL_QUADS);
    for (i = 0, q = shard; i < shards; i++, q++) {
        for (k = 0; k < 3; k++) n[k] = face[i][k] * -e;
        for (j = 0; j < q->n; j++) {
            k = (j + 1) % q->n;
            a[0] = seen[i][j][0]; a[1] = seen[i][j][1]; a[2] = seen[i][j][2];
            b[0] = seen[i][k][0]; b[1] = seen[i][k][1]; b[2] = seen[i][k][2];
            d = light * (0.25f + 0.75f * (float)fabs(a[0] - b[0]) / ((float)fabs(a[0] - b[0]) + (float)fabs(a[1] - b[1]) + 0.001f));
            glColor3f(0.45f * d * red, 0.85f * d * green, 0.80f * d * blue);
            glVertex3fv(a);
            glVertex3fv(b);
            glColor3f(0.10f * d * red, 0.30f * d * green, 0.32f * d * blue);
            glVertex3f(b[0] + n[0], b[1] + n[1], b[2] + n[2]);
            glVertex3f(a[0] + n[0], a[1] + n[1], a[2] + n[2]);
        }
    }
    glEnd();
    if (!rough) {                               /* its edges */
        add = fine_lines();
        d = light * (out < 0.1f ? 10.0f * out : 1.0f);
        glColor4f(0.80f * light, 0.95f * light, light, 0.65f * d);
        for (i = 0, q = shard; i < shards; i++, q++) {
            glBegin(GL_LINE_LOOP);
            for (j = 0; j < q->n; j++) glVertex3fv(seen[i][j]);
            glEnd();
        }
        end_lines(add);
    }
    /* And a flash from those that are turned to the lamp. */
    add = glIsEnabled(GL_BLEND);
    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ONE);
    glBegin(GL_TRIANGLES);
    for (i = 0, q = shard; i < shards; i++, q++) {
        d = (float)fabs(-0.40f * face[i][0] + 0.52f * face[i][1] + 0.755f * face[i][2]);
        d = (d - 0.90f) * 9.0f * light * (out < 0.25f ? 4.0f * out : 1.0f);
        if (d < 0.02f) continue;
        glColor3f(d, d, d);
        for (j = 1; j < q->n - 1; j++) {
            glVertex3fv(seen[i][0]);
            glVertex3fv(seen[i][j]);
            glVertex3fv(seen[i][j + 1]);
        }
    }
    glEnd();
    if (!add) glDisable(GL_BLEND);
    glEnable(GL_TEXTURE_2D);
}

/*
 * Wormhole: a ride through a tube that bends, with the picture round the
 * inside. The low notes run down it towards the eye. The amount is how much
 * it bends.
 */
#define HOLE    26              /* rings that are seen */
#define ROUND   28              /* sides */
#define PIECE   0.4f            /* from ring to ring */
#define NOTES   48

static float hole_note[NOTES];

static void move_hole(void)
{
    float low = 0.0f;
    int i;

    if (bands > 3 && now() - band_time < 1.0) low = 0.25f * (band[0] + band[1] + band[2] + band[3]);
    low *= low;
    for (i = NOTES - 1; i > 0; i--) hole_note[i] = hole_note[i - 1];
    hole_note[0] = beat > low ? beat : low;
}

/* Turn a towards b by r. */
static void lean(float *a, float *b, float r)
{
    float c = (float)cos(r), s = (float)sin(r), t;
    int k;

    for (k = 0; k < 3; k++) {
        t = a[k] * c + b[k] * s;
        b[k] = b[k] * c - a[k] * s;
        a[k] = t;
    }
}

static float bend_at(float u)
{
    return (float)(0.62 * sin(u * 0.31) + 0.48 * sin(u * 0.74 + 1.0));
}

static void draw_hole(float angle, float light)
{
    static float ring[HOLE][ROUND + 1][3];
    float on[3], right[3], up[3], at[3], mid[HOLE][3], lit[HOLE], u = angle * 0.05f, part, step, w, p, d, a, wide = V(P_AMOUNT) * 1.3f, r;
    int first = (int)floor(u / PIECE), i, j, k, m, n;

    hear();
    part = u / PIECE - first;
    for (k = 0; k < 3; k++) on[k] = right[k] = up[k] = at[k] = 0.0f;
    on[2] = -1.0f;
    right[0] = up[1] = 1.0f;
    for (j = 0; j < HOLE; j++) {
        w = (first + j) * PIECE;
        step = j == 0 ? -part : j == 1 ? 1.0f - part : 1.0f;
        if (j > 0) {
            lean(on, right, wide * PIECE * step * bend_at(w));
            lean(on, up, wide * PIECE * step * 0.8f * bend_at(w * 0.83f + 40.0f));
        }
        for (k = 0; k < 3; k++) mid[j][k] = at[k] += on[k] * PIECE * step;
        d = (j - part) / (HOLE - 1.0f);
        d = d < 0.0f ? 0.0f : d;
        p = (1.0f - d) * (NOTES - 2);           /* what was heard then */
        n = (int)p;
        p = hole_note[n] + (hole_note[n + 1] - hole_note[n]) * (p - n);
        lit[j] = light * (1.0f - d * d) * (0.72f + 0.55f * p);
        r = 1.0f - 0.34f * p;
        for (i = 0; i <= ROUND; i++) {
            a = 2.0f * (float)PI * (i % ROUND) / ROUND + (float)fmod(w * 0.16, 2.0 * PI);
            for (k = 0; k < 3; k++) ring[j][i][k] = at[k] + r * ((float)cos(a) * right[k] + (float)sin(a) * up[k]);
        }
    }
    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    d = 78.0f / (V(P_SIZE) < 0.6f ? 0.6f : V(P_SIZE));
    gluPerspective(d, (double)win_w / win_h, 0.05, 20.0);
    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    for (k = 0; k < 3; k++) at[k] = mid[4][k] + (mid[5][k] - mid[4][k]) * part;
    a = 0.55f * wide * bend_at(u + 0.8f);       /* into the bend */
    gluLookAt(0.0, 0.0, 0.0, at[0], at[1], at[2], sin(a), cos(a), 0.0);
    /* From the far end, so that what is near lies over it. */
    for (j = HOLE - 2; j >= 0; j--) {
        glBegin(GL_TRIANGLE_STRIP);
        for (i = 0; i <= ROUND; i++)
            for (k = 1; k >= 0; k--) {
                d = lit[j + k];
                glColor3f(d * V(P_RED), d * V(P_GREEN), d * V(P_BLUE));
                m = ((first + j + k) % 8 + 8) % 8;
                at_picture(there_and_back(2.0f * i / ROUND), m <= 4 ? m / 4.0f : 2.0f - m / 4.0f);
                glVertex3fv(ring[j + k][i]);
            }
        glEnd();
    }
}

static void draw_shape(int shape, float angle)
{
    static float face[6][4] = {
        { 0, 0, 1, 0 }, { 90, 0, 1, 0 }, { 180, 0, 1, 0 }, { 270, 0, 1, 0 }, { 90, 1, 0, 0 }, { -90, 1, 0, 0 }
    };
    float size = V(P_SIZE) * (1.0f + 0.12f * beat), light = V(P_BRIGHT) * cur_light, wide = (float)win_w / win_h;
    int i;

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
    case KALEIDOSCOPE:
        flat_view();
        glScalef(size, size, 1.0f);
        onto(1.0f);
        draw_kaleidoscope(angle);
        break;
    case MORPH:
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
    case AURORA:
        if (have_half && !rough) draw_half(cur_light);
        else draw_aurora(angle, light);
        break;
    case SLITS:
        if (past_count > 0) draw_slits(angle, light, wide);
        break;
    case BLOCK:
        if (past_count > 0) draw_block(angle, light);
        break;
    case PARTICLES:
        draw_particles(angle, light);
        break;
    case FAN:
        draw_blades(angle, light);
        break;
    case NET:
        draw_net(angle, light);
        break;
    case MESH:
        draw_mesh(angle, light);
        break;
    case CITY:
        draw_city(angle, light);
        break;
    case SHATTER:
        draw_glass(light, wide);
        break;
    case WORMHOLE:
        draw_hole(angle, light);
        break;
    case TITLES:
        draw_titles(angle, light);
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
    int is_metal = shape == MORPH, deep = is_metal || shape == SHATTER || shape == RUBBER || shape == BLOCK || shape == NET || shape == MESH || shape == CITY || shape == TITLES;
    int many = shape == SHATTER || shape == WORMHOLE || shape == TITLES || shape == MORPH || shape == RIBBONS || shape == AURORA || uses_past(shape) || uses_tiny(shape);     /* one field does */
    int k = hd && field[HD].have ? HD : newest;

    if (!field[k].have) return;
    if (deep) {                 /* what folds over itself */
        glEnable(GL_DEPTH_TEST);
        glDepthFunc(GL_LEQUAL);
        glClear(GL_DEPTH_BUFFER_BIT);
    }
    if (is_metal) shape_morph(angle);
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
    if (is_metal) draw_shine(light * V(P_BRIGHT));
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

static void take_glow(GLuint tex)
{
    glReadBuffer(target);
    glBindTexture(GL_TEXTURE_2D, tex);
    glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, GLOW_W, GLOW_H);
}

/* The small one made `by` larger about cx, cy. */
static void ray_quad(float cx, float cy, float by)
{
    float s = (float)GLOW_W / glow_w, t = (float)GLOW_H / glow_h, l = cx - (1.0f + cx) * by, r = cx + (1.0f - cx) * by,
          b = cy - (1.0f + cy) * by, u = cy + (1.0f - cy) * by;

    glBegin(GL_QUADS);
    glTexCoord2f(0.0f, 0.0f); glVertex2f(l, b);
    glTexCoord2f(s, 0.0f);    glVertex2f(r, b);
    glTexCoord2f(s, t);       glVertex2f(r, u);
    glTexCoord2f(0.0f, t);    glVertex2f(l, u);
    glEnd();
}

/* Light that streams from the brightest places, away from a point that
 * wanders: 64 copies, each larger than the last, in three goes of four. */
static void make_rays(void)
{
    float cx = 0.40f * (float)sin(4.0 * PI * hue), cy = 0.30f + 0.20f * (float)cos(6.0 * PI * hue), step = 0.014f * (1.0f + 0.7f * beat), c;
    int go, i;

    glDisable(GL_BLEND);
    glBindTexture(GL_TEXTURE_2D, tex_glow);
    glColor3f(1.0f, 1.0f, 1.0f);
    glow_quad(0.0f, 0.0f);
    glEnable(GL_BLEND);
    glBlendFunc(GL_DST_COLOR, GL_ZERO);         /* only what is very bright */
    glow_quad(0.0f, 0.0f);
    take_glow(tex_rays);
    glBlendFunc(GL_ONE, GL_ONE);
    for (go = 0; go < 3; go++, step *= 4.0f) {
        glClear(GL_COLOR_BUFFER_BIT);
        for (i = 0; i < 4; i++) {
            c = 0.48f - 0.06f * i;              /* weaker as they go */
            glColor3f(c, c, c);
            ray_quad(cx, cy, 1.0f + step * i);
        }
        take_glow(tex_rays);
    }
    glBindTexture(GL_TEXTURE_2D, tex_glow);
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
    take_glow(tex_glow);
    flat_view();
    glEnable(GL_BLEND);
    glBlendFunc(GL_DST_COLOR, GL_ZERO);         /* by itself: the dark goes darker */
    glColor3f(1.0f, 1.0f, 1.0f);
    glow_quad(0.0f, 0.0f);
    take_glow(tex_glow);
    if (V(P_RAYS) > 0.01f) make_rays();
    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ONE);
    glColor3f(0.25f, 0.25f, 0.25f);
    for (round = 0; round < 5 && V(P_GLOW) > 0.01f; round++) {
        far = 0.8f + round;
        glClear(GL_COLOR_BUFFER_BIT);
        for (i = 0; i < 4; i++) glow_quad(way[round & 1][i][0] * far * 2.0f / GLOW_W, way[round & 1][i][1] * far * 2.0f / GLOW_H);
        take_glow(tex_glow);
    }
    glDisable(GL_BLEND);
    glClear(GL_COLOR_BUFFER_BIT);
    glDisable(GL_SCISSOR_TEST);
    glViewport(0, 0, win_w, win_h);
}

/* The aurora is many layers, and soft: at half the size they cost a quarter,
 * and it looks the same. */
static void make_half(float angle)
{
    int w = win_w / 2, h = win_h / 2;

    glViewport(0, 0, w, h);
    glScissor(0, 0, w, h);
    glEnable(GL_SCISSOR_TEST);
    glClear(GL_COLOR_BUFFER_BIT);
    draw_one(AURORA, 1.0f, 0, angle);
    glReadBuffer(target);
    glBindTexture(GL_TEXTURE_2D, tex_half);
    glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, w, h);
    glDisable(GL_SCISSOR_TEST);
    glViewport(0, 0, win_w, win_h);
    have_half = 1;
}

static void draw(float angle)
{
    float c;

    glDrawBuffer(target);
    glViewport(0, 0, win_w, win_h);
    glDisable(GL_BLEND);
    glEnable(GL_TEXTURE_2D);
    glTexEnvi(GL_TEXTURE_ENV, GL_TEXTURE_ENV_MODE, GL_MODULATE);
    if (uses_past((int)V(P_SHAPE)) || (melted < 1.0f && uses_past(last_shape))) keep_past();
    else past_count = 0;        /* it would jump back to when it was last on */
    if ((V(P_GLOW) > 0.01f || V(P_RAYS) > 0.01f) && win_w >= GLOW_W && win_h >= GLOW_H) make_glow(angle);
    have_half = 0;
    if ((int)V(P_SHAPE) == AURORA || (melted < 1.0f && last_shape == AURORA)) make_half(angle);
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
    if (V(P_RAYS) > 0.01f && win_w >= GLOW_W && win_h >= GLOW_H) {
        c = V(P_RAYS) * (0.65f + 0.35f * beat);
        flat_view();
        glEnable(GL_BLEND);
        glBlendFunc(GL_ONE, GL_ONE);
        glBindTexture(GL_TEXTURE_2D, tex_rays);
        glColor3f(c, c, c);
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
    float over = SET(P_GLIDE), part, turn;
    int i, k;

    if (over < 1.5f && now() - auto_melt < 1.6) over = 1.5f;
    part = over < 0.05f ? 1.0f : 1.0f - (float)exp(-4.0f * dt / over);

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
        if ((int)V(P_SHAPE) == TITLES) title_time = now();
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
    autopilot(t, dt);
    glide((float)dt);
    if (hd && hd_late && field[HD].have && !none_shown()) upload(hd_pixels, HD_W, HD_H, &field[HD]);
    angle = fmod(angle + V(P_SPEED) * dt * (1.0 + 3.0 * beat), 36000000.0);
    beat *= (float)exp(-5.0 * dt);
    if (beat < 0.01f) beat = 0.0f;
    past_due += (float)(dt * 60.0);
    for (steps += dt * 60.0; steps >= 1.0; steps -= 1.0) {
        if ((int)V(P_SHAPE) == RUBBER || (melted < 1.0f && last_shape == RUBBER)) move_rubber();
        if ((int)V(P_SHAPE) == PARTICLES || (melted < 1.0f && last_shape == PARTICLES)) move_parts();
        if ((int)V(P_SHAPE) == MORPH || (melted < 1.0f && last_shape == MORPH)) move_morph();
        if ((int)V(P_SHAPE) == SHATTER || (melted < 1.0f && last_shape == SHATTER)) move_glass();
        if ((int)V(P_SHAPE) == WORMHOLE || (melted < 1.0f && last_shape == WORMHOLE)) move_hole();
    }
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
        ear_rest();
        t = now();
        if (t - since >= 1.0) {
            from[0] = 0;
            if (hd) sprintf(from, " (HD: %.0f new)", frames / (t - since));
            if (hd_wrong != NULL) strcpy(text, hd_wrong);
            else if (drawn == 0) strcpy(text, "No video is arriving");
            else if (osc_fd < 0) sprintf(text, "%.0f pictures a second%s.  No OSC: port %d is taken", drawn / (t - since), from, listen_port);
            else sprintf(text, "Version %d.  %.0f pictures a second%s.  OSC in %d, out %s:%d", VERSION, drawn / (t - since), from,
                         listen_port, inet_ntoa(osc_to.sin_addr), (int)ntohs(osc_to.sin_port));
            if (t >= input_until) set_status(text);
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
    tex_rays = make_texture(GLOW_W, GLOW_H, &glow_w, &glow_h);
    open_hidden();
    size_output();
    run();
    if (hidden) iris_call(HD_CALL, OUT_SHOW, 0, 0, 0, 0);
    tell_syphon(1);
    close_video();
    return 0;
}
