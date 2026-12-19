//! CRIME rendering-engine register offsets.

/// CRIME rendering-engine register offsets from `0x1500_0000`.
pub mod re_reg {
    pub const IB_CONTROL: u32 = 0x0400;
    pub const TLB_A: u32 = 0x1000;
    pub const TLB_LINEAR_A: u32 = 0x1700;
    pub const BUFMODE_SRC: u32 = 0x2000;
    pub const BUFMODE_DST: u32 = 0x2008;
    pub const DRAWMODE: u32 = 0x2018;
    /// Clip mode (bits 9:5 enable screen masks 0-4, bits 4:0 inside or
    /// outside) and the five screen-mask rectangles.
    pub const CLIP_MODE: u32 = 0x2010;
    pub const CLIP_RECT0: u32 = 0x2020;
    /// The scissor rectangle, 64 bits: x0, y0 high, x1, y1 low (`Clip`).
    pub const SCISSOR: u32 = 0x2048;
    pub const WINOFFSET_SRC: u32 = 0x2050;
    pub const WINOFFSET_DST: u32 = 0x2058;
    pub const PRIMITIVE: u32 = 0x2060;
    pub const VERTEX_0: u32 = 0x2070;
    pub const VERTEX_1: u32 = 0x2074;
    pub const XFER_SRC: u32 = 0x20a0;
    /// The linear end's address steps, in bytes: from one pixel to the
    /// next, and from a row's last pixel to the next row's first.
    pub const XFER_STEP_X: u32 = 0x20a8;
    pub const XFER_STEP_ROW: u32 = 0x20ac;
    /// Linear destination byte address.
    pub const XFER_DST: u32 = 0x20b0;
    pub const XFER_DST_STRIDE: u32 = 0x20b4;
    pub const STIPPLE_MODE: u32 = 0x20c0;
    pub const STIPPLE_PATTERN: u32 = 0x20c4;
    pub const FG: u32 = 0x20d0;
    /// Triangle vertices, 64 bits each: x float high, y float low.
    pub const TRI_V0: u32 = 0x2080;
    /// Shade colour R, G, B, A (8.12 fixed), then their gradients.
    pub const SHADE_R: u32 = 0x20e0;
    pub const SHADE_GRAD: u32 = 0x20f0;
    pub const TEX_MODE: u32 = 0x2110;
    /// Fog colour (R 31:24, G 23:16, B 15:8) and the fog factor stepper:
    /// start, x and y gradients, 9.12 (`CrimeRe::fog_rgb`).
    pub const FOG_COLOR: u32 = 0x2170;
    pub const FOG_FS: u32 = 0x2178;
    pub const FOG_DFDX: u32 = 0x2180;
    pub const FOG_DFDY: u32 = 0x2188;
    /// Texture.envColor: GL_TEXTURE_ENV_COLOR for the BLEND function,
    /// RGBA with R high.
    pub const TEX_ENV_COLOR: u32 = 0x2168;
    pub const TEX_FORMAT: u32 = 0x2118;
    pub const TEX_SQ0: u32 = 0x2120;
    pub const TEX_TQ0: u32 = 0x2128;
    pub const TEX_Q0: u32 = 0x2130;
    /// Bit 0: s was scaled down by 16 to fit; bit 1: t. IRIX sets them per
    /// triangle once a coordinate passes about 16 maps (a 64-map floor sets
    /// 2, a 1024-map triangle 3); ignored, far floors took too fine a mip
    /// level and repeated 16 times too few.
    pub const TEX_COORD_SCALE: u32 = 0x2134;
    pub const TEX_DSQDX: u32 = 0x2138;
    pub const TEX_DSQDY: u32 = 0x2140;
    pub const TEX_DTQDX: u32 = 0x2148;
    pub const TEX_DTQDY: u32 = 0x2150;
    pub const TEX_DQDX: u32 = 0x2158;
    pub const TEX_DQDY: u32 = 0x215c;
    pub const TLB_TEX: u32 = 0x1600;
    /// The clip-ID plane's TLB: 16 entries, one 64 KB tile each, entry n
    /// holding rows 128n to 128n + 127 (IRIX loads 8 for a 1024-line
    /// screen, valid bit 15 set like the other tile TLBs).
    pub const TLB_CID: u32 = 0x16e0;
    /// Antialias.line: the slope 31:16 and the ideal line's minor start
    /// 15:0, both 2.14.
    pub const AA_LINE: u32 = 0x2190;
    /// Antialias.cov: the first fragment's coverage 15:8 and the last's 7:0,
    /// in 1/64 of a pixel along the major axis (0x40 whole).
    pub const AA_COV: u32 = 0x2194;
    pub const DEPTH_FUNC: u32 = 0x21c0;
    /// Stencil test: reference 31:24, value mask 23:16, function 15:12
    /// (the depth functions' order), then the ops for a stencil failure,
    /// a depth failure and a pass in 11:8, 7:4 and 3:0. Read off IRIX's
    /// writes (the spec's table is empty): mirrors marks its floor with
    /// 0x01ff7333 (ALWAYS, ref 1, INCR) and draws the reflection with
    /// 0x01ff2000 (EQUAL 1, KEEP).
    pub const STENCIL_MODE: u32 = 0x21e0;
    /// The stencil write mask, low 8 bits.
    pub const STENCIL_MASK: u32 = 0x21e8;
    pub const DEPTH_Z0: u32 = 0x21c8;
    pub const DEPTH_DZDX: u32 = 0x21d0;
    pub const DEPTH_DZDY: u32 = 0x21d8;
    pub const BG: u32 = 0x20d8;
    /// Alpha test: function in 11:8 (NEVER, LESS, EQUAL, LEQUAL, GREATER,
    /// NOTEQUAL, GEQUAL, ALWAYS), reference in 7:0.
    pub const ALPHA_TEST: u32 = 0x2198;
    /// Blend constant colour, RGBA with R high.
    pub const BLEND_CONST: u32 = 0x21a0;
    /// Blend op in 11:8, source factor in 7:4, destination factor in 3:0
    /// (OpenGL's, in the spec's order; see `CrimeRe::blend`).
    pub const BLEND_FUNC: u32 = 0x21a8;
    pub const LOGIC_OP: u32 = 0x21b0;
    pub const COLOR_MASK: u32 = 0x21b8;
    pub const MTE_MODE: u32 = 0x3000;
    pub const MTE_BYTEMASK: u32 = 0x3008;
    pub const MTE_STIPPLE: u32 = 0x3010;
    pub const MTE_FG: u32 = 0x3018;
    pub const MTE_SRC0: u32 = 0x3020;
    pub const MTE_DST0: u32 = 0x3030;
    pub const MTE_DST1: u32 = 0x3038;
    pub const MTE_SRC_STEP: u32 = 0x3040;
    pub const MTE_DST_STEP: u32 = 0x3048;
    pub const STATUS: u32 = 0x4000;
}

