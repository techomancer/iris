//! The raster subsystem: the raster engine's register file, its indirect
//! device space, pixel transfers, and the framebuffer it draws into.
//!
//! Registers are numbered 0..0x3FF. A register write may carry an "execute"
//! flag, which runs the primitive held in the instruction register (IR) once
//! the write has landed.
//!
//! Coordinates: primitives give block corners in window coordinates. The
//! window origin (`xywin`: y in the high half, x in the low) is added, and
//! with Y-flip set in `config` y runs downward from it. The PROM draws with no
//! origin and no flip; the X server sets the origin to the top row and flips,
//! so it draws top-down. Framebuffer row 0 is at the bottom.
//!
//! Pixels live in page memory (`pixmem`): drawing goes to the buffer whose
//! page pointer is in `DRBpointers` bits 9:0, and the PP1 fill mode's
//! draw-buffer field says what kind it is (overlay or 36-bit). Both X
//! servers switch the pointer to the overlay's pages before overlay
//! drawing (6.5.0: 0x101C0 / 0x90240, 6.5.22: 0x38120 / 0xB81C0).
//!
//! A block runs one of several ways, chosen by the fill mode's block type:
//! fill it (fast fill uses the fill colour registers, others the red
//! iterator), stipple it with character data, or move pixels in or out of it
//! (by PIO through the character registers, or by DMA).

use super::fixed;
use super::pixmem::{Buffer, Kind, PixMem, WORD_MASK};
use super::plain::{RegMap, Slot};
use super::te1::{self, reg as te_reg, tex_env, Sampler, Te1, ITER_ONE, TEXMODE1_ENABLE};
use serde::{Deserialize, Serialize};

/// Framebuffer coordinates the model accepts (x and y, 0..2048); where a
/// pixel lands in memory depends on its buffer (see `pixmem`).
pub const WIDTH: usize = 2048;
pub const HEIGHT: usize = 2048;

/// Rss registers. Those OpenBSD's impact(4) driver also uses carry its
/// names; the rest are named for what they do here.
pub mod reg {
    /// The instruction register: the primitive a write with "execute" runs.
    pub const IR: u32 = 0x013;
    pub const LINE_START: u32 = 0x040;
    pub const LINE_END: u32 = 0x041;
    pub const IR_ALIAS: u32 = 0x045;
    pub const BLOCKXYSTARTI: u32 = 0x046;
    pub const BLOCKXYENDI: u32 = 0x047;
    /// Packed RGB colour for character and line drawing in RGB modes.
    pub const PACKEDCOLOR: u32 = 0x05B;
    pub const RED: u32 = 0x05C;
    pub const CHAR_H: u32 = 0x070;
    pub const CHAR_L: u32 = 0x071;
    pub const XFRCONTROL: u32 = 0x102;
    /// Fog colour: red 11:0, green 23:12; blue 11:0 (12 bits each).
    pub const FOG_RG: u32 = 0x144;
    pub const FOG_B: u32 = 0x145;
    /// Model-private (our GE HLE and this RSS agree on them; how the GE11
    /// loads the board's fog table is not visible on the bus): whether fog
    /// applies. RE4 fogs from the window depth through a table
    /// (`fog_factor`).
    pub const FOG_ON: u32 = 0x3F6;
    /// Model-private: the fog table, 257 16-bit factors (65536 = 1), two a
    /// word, point 2w in the low half of word w (`FOG_LUT_WORDS` words).
    pub const FOG_LUT: u32 = 0x300;
    /// Model-private: the fog table index's scale and offset, t = (d * K
    /// >> 24) + B in 8.16 table steps for a 24-bit depth d.
    pub const FOG_IDX_K: u32 = 0x3FA;
    pub const FOG_IDX_B: u32 = 0x3FB;
    /// Model-private: a TE read returns TRAM's bytes as they lie (the
    /// texture manager's save of pages), not texels.
    pub const TE_RAW: u32 = 0x3F7;
    /// Model-private: pixel transfers move stencil indices, the top byte
    /// of the ZST buffer (DRBpointers aimed at it); the depth stays.
    pub const ZST_STENCIL: u32 = 0x3F8;
    /// Model-private: the window depth pixel transfers take, z.8 (the
    /// current raster position's; our GE HLE loads it on
    /// LOAD_RASTER_POS_INFO, which libGLcore sends before each
    /// glDrawPixels / glCopyPixels draw: no depth crosses the bus).
    pub const XFER_Z: u32 = 0x3F9;
    pub const FILLMODE: u32 = 0x110;
    pub const CONFIG: u32 = 0x112;
    pub const XYWIN: u32 = 0x115;
    /// Background colour, where an opaque stipple draws its 0 bits: a colour
    /// index, or in RGB modes green (bits 23:12) and red (11:0), 12 bits
    /// each, with blue in bits 11:0 of the next register (bkgrd_rg/ba).
    pub const BG_COLOR: u32 = 0x140;
    pub const BG_COLOR_BLUE: u32 = 0x141;
    /// The clip rectangle: x and y ranges, each `min << 16 | max`, and its
    /// control (bit 0 enable, bit 4 keep the inside rather than the outside).
    pub const CLIP_X: u32 = 0x147;
    pub const CLIP_Y: u32 = 0x148;
    pub const CLIP_MODE: u32 = 0x14F;
    pub const XFRSIZE: u32 = 0x153;
    pub const XFRMODE: u32 = 0x159;
    pub const LINE_STIPPLE: u32 = 0x15A;
    /// The indirect device space: an address, then its data.
    pub const INDIRECT_ADDR: u32 = 0x15C;
    pub const INDIRECT_DATA: u32 = 0x15D;
    pub const STATUS: u32 = 0x15E;
    pub const PP1FILLMODE: u32 = 0x161;
    pub const PP1WINMODE: u32 = 0x17B;
    /// Plane write mask (low planes, buffer A).
    pub const COLORMASKLSBSA: u32 = 0x163;
    /// Plane write mask (low planes, buffer B).
    pub const COLORMASKLSBSB: u32 = 0x164;
    /// Page pointer of the buffer drawn into (bits 9:0).
    pub const DRBPOINTERS: u32 = 0x16D;
    /// Tiles per row: bits 5:2 for 36-bit buffers, 1:0 for the overlay.
    pub const DRBSIZE: u32 = 0x16E;
    pub const ZMODE: u32 = 0x168;
    pub const BLENDFACTOR: u32 = 0x165;
    pub const BLENDCOLOR_RG: u32 = 0x16B;
    pub const BLENDCOLOR_BA: u32 = 0x16C;
    pub const STENCILMODE: u32 = 0x166;
    pub const STENCILMASK: u32 = 0x167;
    pub const AFUNCMODE: u32 = 0x169;
    pub const COLORMASKMSBS: u32 = 0x162;
    pub const GLINECONFIG: u32 = 0x146;
    pub const LSCRL: u32 = 0x15B;
    /// Fast-fill colour: one 12-bit component each, or the index in R.
    pub const FILL_COLOR_R: u32 = 0x176;
    pub const FILL_COLOR_G: u32 = 0x177;
    pub const FILL_COLOR_B: u32 = 0x178;
}

/// Raster register names (MGRAS.h `rss_single`; TE registers 0x80-0xCB in
/// their non-warp meaning). Unnamed registers are empty.
pub const REG_NAMES: [&str; 0x200] = {
    let mut n = [""; 0x200];
    n[0x000] = "tri_x0";
    n[0x001] = "tri_x1";
    n[0x002] = "tri_x2";
    n[0x003] = "tri_ymax";
    n[0x004] = "tri_ymid";
    n[0x005] = "tri_ymin";
    n[0x006] = "tri_dxdy0";
    n[0x007] = "tri_dxdy0_low";
    n[0x008] = "tri_dxdy1_hi";
    n[0x009] = "tri_dxdy1_low";
    n[0x00A] = "tri_dxdy2_hi";
    n[0x00B] = "tri_dxdy2_low";
    n[0x00C] = "gline_xstartf";
    n[0x00D] = "gline_ystartf";
    n[0x00E] = "gline_xendf";
    n[0x00F] = "gline_yendf";
    n[0x010] = "gline_dx";
    n[0x011] = "gline_dy";
    n[0x012] = "gline_adjust";
    n[0x013] = "ir";
    n[0x040] = "xline_xystarti";
    n[0x041] = "xline_xyendi";
    n[0x042] = "xline_inc1";
    n[0x043] = "xline_inc2";
    n[0x044] = "xline_error_oct";
    n[0x045] = "ir_alias";
    n[0x046] = "block_xystarti";
    n[0x047] = "block_xyendi";
    n[0x048] = "block_xymove";
    n[0x049] = "block_xsaveoct";
    n[0x05B] = "packed_color";
    n[0x05C] = "red";
    n[0x05D] = "green";
    n[0x05E] = "blue";
    n[0x05F] = "alpha";
    n[0x060] = "dre";
    n[0x061] = "drx";
    n[0x062] = "dge";
    n[0x063] = "dgx";
    n[0x064] = "dbe";
    n[0x065] = "dbx";
    n[0x066] = "dae";
    n[0x067] = "dax";
    n[0x068] = "z_hi";
    n[0x069] = "z_low";
    n[0x06A] = "dzx_hi";
    n[0x06B] = "dzx_low";
    n[0x06C] = "dze_hi";
    n[0x06D] = "dze_low";
    n[0x070] = "char_h";
    n[0x071] = "char_l";
    n[0x080] = "sw_u";
    n[0x081] = "sw_l";
    n[0x082] = "tw_dtx_u";
    n[0x083] = "tw_dtx_l";
    n[0x084] = "wi_u";
    n[0x085] = "wi_l";
    n[0x086] = "dwie_u";
    n[0x087] = "dwie_l";
    n[0x088] = "dwix_u";
    n[0x089] = "dwix_l";
    n[0x08A] = "dwiy_u";
    n[0x08B] = "dwiy_l";
    n[0x08C] = "txscale";
    n[0x0C0] = "dswe_u";
    n[0x0C1] = "dswe_l";
    n[0x0C2] = "dtwe_u";
    n[0x0C3] = "dtwe_l";
    n[0x0C4] = "dswx_u";
    n[0x0C5] = "dswx_l";
    n[0x0C6] = "dtwx_u";
    n[0x0C7] = "dtwx_l";
    n[0x0C8] = "dswy_u";
    n[0x0C9] = "dswy_l";
    n[0x0CA] = "dtwy_u";
    n[0x0CB] = "dtwy_l";
    n[0x0CC] = "dsex_u";
    n[0x0CD] = "dsex_l";
    n[0x0CE] = "dtex_u";
    n[0x0CF] = "dtex_l";
    n[0x100] = "xfrabort";
    n[0x102] = "xfrcontrol";
    n[0x110] = "fillmode";
    n[0x111] = "texmode1";
    n[0x112] = "config";
    n[0x113] = "scissorx";
    n[0x114] = "scissory";
    n[0x115] = "xywin";
    n[0x140] = "bkgrd_rg";
    n[0x141] = "bkgrd_ba";
    n[0x142] = "txenv_rg";
    n[0x143] = "txenv_b";
    n[0x144] = "fog_rg";
    n[0x145] = "fog_b";
    n[0x146] = "glineconfig";
    n[0x147] = "scrmsk1x";
    n[0x148] = "scrmsk1y";
    n[0x149] = "scrmsk2x";
    n[0x14A] = "scrmsk2y";
    n[0x14B] = "scrmsk3x";
    n[0x14C] = "scrmsk3y";
    n[0x14D] = "scrmsk4x";
    n[0x14E] = "scrmsk4y";
    n[0x14F] = "winmode";
    n[0x153] = "xfrsize";
    n[0x154] = "xfrinitfactor";
    n[0x155] = "xfrfactor";
    n[0x156] = "xfrmasklow";
    n[0x157] = "xfrmaskhigh";
    n[0x158] = "xfrcounters";
    n[0x159] = "xfrmode";
    n[0x15A] = "lspat";
    n[0x15B] = "lscrl";
    n[0x15C] = "device_addr";
    n[0x15D] = "device_data";
    n[0x15E] = "status";
    n[0x15F] = "re_togglecntx";
    n[0x160] = "PixCmd";
    n[0x161] = "pp1fillmode";
    n[0x162] = "ColorMaskMSBs";
    n[0x163] = "ColorMaskLSBsA";
    n[0x164] = "ColorMaskLSBsB";
    n[0x165] = "BlendFactor";
    n[0x166] = "Stencilmode";
    n[0x167] = "Stencilmask";
    n[0x168] = "Zmode";
    n[0x169] = "Afuncmode";
    n[0x16A] = "Accmode";
    n[0x16B] = "BlendcolorRG";
    n[0x16C] = "BlendcolorBA";
    n[0x16D] = "DRBpointers";
    n[0x16E] = "DRBsize";
    n[0x16F] = "TAGmode";
    n[0x170] = "TAGdata_R";
    n[0x171] = "TAGdata_G";
    n[0x172] = "TAGdata_B";
    n[0x173] = "TAGdata_A";
    n[0x174] = "TAGdata_Z";
    n[0x175] = "PixCoordinate";
    n[0x176] = "PIXcolorR";
    n[0x177] = "PIXcolorG";
    n[0x178] = "PIXcolorB";
    n[0x179] = "PIXcolorA";
    n[0x17A] = "PIXcolorAcc";
    n[0x17B] = "pp1winmode";
    n[0x17E] = "MainBufSel";
    n[0x17F] = "OlayBufSel";
    n[0x180] = "texmode2";
    n[0x181] = "txsize";
    n[0x182] = "txtile";
    n[0x183] = "txlod";
    n[0x184] = "txbcolor_rg";
    n[0x185] = "txbcolor_ba";
    n[0x186] = "txbase";
    n[0x187] = "tram_cntrl";
    n[0x188] = "max_pixel_rg";
    n[0x189] = "max_pixel_ba";
    n[0x18A] = "mddma_cntrl";
    n[0x18B] = "texrbuffer";
    n[0x18C] = "txclampsize";
    n[0x190] = "txaddr";
    n[0x191] = "txmipmap";
    n[0x192] = "txdetail";
    n[0x193] = "txborder";
    n[0x194] = "detailscale";
    n[0x195] = "te_togglecntx";
    n[0x196] = "teversion";
    n[0x1A0] = "tl_wbuffer";
    n[0x1A1] = "tl_mode";
    n[0x1A2] = "tl_spec";
    n[0x1A3] = "tl_addr";
    n[0x1A4] = "tl_mipmap";
    n[0x1A5] = "tl_border";
    n[0x1A6] = "tl_vidcntrl";
    n[0x1A7] = "tl_base";
    n[0x1A8] = "tl_vidabort";
    n[0x1A9] = "tl_s_size";
    n[0x1AA] = "tl_t_size";
    n[0x1AB] = "tl_s_left";
    n[0x1AC] = "tl_t_bottom";
    n[0x1AF] = "reserved";
    n
};

/// IR opcodes: a line between two points, and a block (rectangle).
const OP_LINE: u32 = 0x5;
const OP_BLOCK: u32 = 0x8;
/// IR opcode: a point at xline_xystarti, drawn by each execute of it (X
/// PolyPoint).
const OP_POINT: u32 = 0x4;
/// IR opcodes: a triangle (area) whose spans run left to right (the major
/// edge on the left) or right to left. SGI's names are IR_OP_AREA_LTOR /
/// IR_OP_AREA_RTOL; their numbers are not known (only GE11 microcode writes
/// them), these are provisional and used by our GE11 HLE alone.
pub const OP_AREA_LTOR: u32 = 0x0;
pub const OP_AREA_RTOL: u32 = 0x1;
/// IR opcode: an OpenGL line (IR_OP_GL_LINE; number provisional, ours).
pub const OP_GL_LINE: u32 = 0x2;

/// The OpenGL per-fragment state our GE11 HLE programs into the PP1
/// registers. The real layouts are not known (only GE11 microcode writes
/// them); these follow the shapes SGI's diagnostics' reset values suggest
/// (Afuncmode 0x7, Stencilmode 0x7, Stencilmask 0xFFFF, Zmode 0x0FFFFFF1:
/// compare function in bits 2:0, masks) and are provisional:
///   Afuncmode (0x169)   bits 2:0 compare, bit 3 enable, bits 15:4 ref * 4096
///   Stencilmode (0x166) bits 2:0 compare, bit 3 enable, ops (KEEP ZERO
///                       REPLACE INCR DECR INVERT) fail 6:4, zfail 10:8,
///                       zpass 14:12, ref 23:16
///   Stencilmask (0x167) compare mask 7:0, write mask 15:8
///   BlendFactor (0x165) source 3:0, destination 7:4 (ZERO ONE SRC_COLOR
///                       ONE_MINUS_SRC_COLOR SRC_ALPHA ONE_MINUS_SRC_ALPHA
///                       DST_ALPHA ONE_MINUS_DST_ALPHA DST_COLOR
///                       ONE_MINUS_DST_COLOR SRC_ALPHA_SATURATE), bit 8 enable
///   ColorMaskLSBsA / MSBs  RGB / alpha plane write masks
///   fill mode bit 2     polygon stipple, rows at device address POLY_STIPPLE_RAM
/// Compare functions in OpenGL order: NEVER LESS EQUAL LEQUAL GREATER
/// NOTEQUAL GEQUAL ALWAYS, "incoming OP stored".
pub(super) const TEST_ENABLE: u32 = 1 << 3;
pub(super) const BLEND_ENABLE: u32 = 1 << 8;

/// Blending, everything OpenGL 1.1 and IMPACT's extensions name
/// (EXT_blend_color, EXT_blend_minmax, EXT_blend_subtract; GL_LOGIC_OP is
/// the GE's business: it becomes PP1's logic op). Only the GE HLE writes
/// these, so beyond the factors' 4-bit fields the encoding is ours (SGI's
/// diagnostics set BlendSfactor / BlendDfactor and nothing else):
///   BlendFactor (0x165) source 3:0, destination 7:4, enable 8, equation
///     11:9 (`BLEND_EQ_*`). Factor codes 0..=10 in OpenGL order (ZERO ONE
///     SRC_COLOR ONE_MINUS_SRC_COLOR SRC_ALPHA ONE_MINUS_SRC_ALPHA
///     DST_ALPHA ONE_MINUS_DST_ALPHA DST_COLOR ONE_MINUS_DST_COLOR
///     SRC_ALPHA_SATURATE), then 11 CONSTANT_COLOR, 12
///     ONE_MINUS_CONSTANT_COLOR, 13 CONSTANT_ALPHA, 14
///     ONE_MINUS_CONSTANT_ALPHA.
///   BlendcolorRG (0x16B) red 27:16, green 11:0; BlendcolorBA (0x16C) blue
///     27:16, alpha 11:0: the constant colour, 12 bits a component.
pub(super) const BLEND_EQ_SHIFT: u32 = 9;
pub(super) const BLEND_EQ_ADD: u32 = 0;
pub(super) const BLEND_EQ_SUBTRACT: u32 = 1;
pub(super) const BLEND_EQ_REVERSE_SUBTRACT: u32 = 2;
pub(super) const BLEND_EQ_MIN: u32 = 3;
pub(super) const BLEND_EQ_MAX: u32 = 4;

/// The constant blend colour, 12.16 (`BlendcolorRG` / `BA`).
pub(super) fn blend_const(rg: u32, ba: u32) -> [i32; 4] {
    let c = |v: u32| ((v & 0xFFF) as i32) << 16;
    [c(rg >> 16), c(rg), c(ba >> 16), c(ba)]
}

/// One blend factor for component `k` (12.16).
#[inline]
fn blend_factor(code: u32, k: usize, s: &[i32; 4], d: &[i32; 4], kc: &[i32; 4]) -> i32 {
    use fixed::ONE;
    match code {
        0 => 0,
        1 => ONE,
        2 => s[k],
        3 => ONE - s[k],
        4 => s[3],
        5 => ONE - s[3],
        6 => d[3],
        7 => ONE - d[3],
        8 => d[k],
        9 => ONE - d[k],
        10 => if k == 3 { ONE } else { s[3].min(ONE - d[3]) },
        11 => kc[k],
        12 => ONE - kc[k],
        13 => kc[3],
        14 => ONE - kc[3],
        _ => ONE,
    }
}

/// Source `s` blended onto destination `d` (12.16 components) as
/// BlendFactor `bf` says, the constant colour `kc`; clamped.
pub(super) fn blend_rgba(bf: u32, kc: &[i32; 4], s: &[i32; 4], d: &[i32; 4]) -> [i32; 4] {
    use fixed::mul;
    let (sf, df) = (bf & 0xF, (bf >> 4) & 0xF);
    let eq = (bf >> BLEND_EQ_SHIFT) & 7;
    [0, 1, 2, 3].map(|k| {
        let a = || mul(s[k], blend_factor(sf, k, s, d, kc));
        let b = || mul(d[k], blend_factor(df, k, s, d, kc));
        fixed::clamp(match eq {
            BLEND_EQ_SUBTRACT => a().wrapping_sub(b()),
            BLEND_EQ_REVERSE_SUBTRACT => b().wrapping_sub(a()),
            BLEND_EQ_MIN => s[k].min(d[k]),
            BLEND_EQ_MAX => s[k].max(d[k]),
            _ => a().wrapping_add(b()),
        })
    })
}
const FILL_POLY_STIPPLE: u32 = 1 << 2;
/// Polygon stipple RAM in the indirect device space (SGI's POLYSTIP_RAM).
pub const POLY_STIPPLE_RAM: u32 = 0xA000_0000;

/// `a` OP `b` for an OpenGL compare function (0 NEVER .. 7 ALWAYS).
fn compare(func: u32, a: f64, b: f64) -> bool {
    match func & 7 {
        0 => false,
        1 => a < b,
        2 => a == b,
        3 => a <= b,
        4 => a > b,
        5 => a != b,
        6 => a >= b,
        _ => true,
    }
}
/// Fill mode: a line leaves out its last pixel (X's CapNotLast).
pub(super) const FILL_LINE_SKIP_LAST: u32 = 1 << 10;
/// Fill mode: lines follow the 32-bit line stipple pattern.
pub(super) const FILL_LINE_STIPPLE: u32 = 1 << 5;
/// Fill mode: the line stipple is opaque, its 0 bits drawn in the background
/// colour instead of left alone. The desktop shades icons this way: a 50%
/// pattern of the foreground and background colours.
pub(super) const FILL_LINE_STIPPLE_OPAQUE: u32 = 1 << 6;
/// Status: command FIFO empty, engine and pixel processors idle, revision 1.
const STATUS_IDLE: u32 = 0x100 | (1 << 4);
/// Config: Y-flip.
pub(super) const CONFIG_YFLIP: u32 = 1 << 3;
/// Config: DestRE, bits 2:0. 0 or 1 sends raster work to that RE4 alone;
/// bit 2 (4) to all of them, which is what the PROM writes (0x4) and what
/// IRIX keeps set (0xCAC). Bits 11:10 are not the destination.
const CONFIG_DEST_RE_MASK: u32 = 7;
const CONFIG_DEST_RE_ALL: u32 = 4;
/// Fill mode: fast fill (solid, from the fill colour registers).
pub(super) const FILL_FAST: u32 = 1 << 20;
/// Fill mode: char data stipples the block (with block type 1), and the
/// stipple is opaque, its 0 bits drawn in the background colour.
const FILL_CHAR_STIPPLE: u32 = 1 << 3;
const FILL_CHAR_STIPPLE_OPAQUE: u32 = 1 << 4;
/// PP1 fill mode draw-buffer field (bits 20:14), as the drivers use it:
/// 0x01 the main colour buffer (A), 0x02 the second (B), 0x03 both (see
/// `Rss::target`), 0x4F the overlay planes (4Dwm menus, overlay
/// clears), 0x50 the clip-ID planes (see `Rss::cid`). The 6.5.22
/// TrueColor server keeps `DRBpointers` at 0xB81C0
/// (A 0x1C0, B 0x2E0) for all drawing and picks the buffer here.
pub(super) fn draw_buffer(pp1fillmode: u32) -> u32 {
    (pp1fillmode >> 14) & 0x7F
}
pub(super) const DRAW_B: u32 = 0x02;
pub(super) const DRAW_A_AND_B: u32 = 0x03;
/// Draw field 4: buffer B as DRBpointers' second page, 5: A and that page.
/// GL's 24-bit double-buffered visuals use them (DRAW_BUFFER [4, 1]), and
/// so does the X server for a double-buffered 24-bit window (System
/// Manager's panes, fill mode 0xC012204 / 0xC016A04; traced 2026-10-13).
pub(super) const DRAW_B_PAGE: u32 = 0x04;
pub(super) const DRAW_A_AND_B_PAGE: u32 = 0x05;

/// Colour-index pixel types (fill mode bits 10:8 = 4..=7: libGLcore's CI12
/// 0x400, CI8 0x500 / 0x600, the X server's CI8 windows 0xC004504). A
/// double-buffered colour-index window keeps both buffers in one word, A
/// in bits 11:0 and B in bits 23:12 (libGLcore's masks 0xFFF / 0xFFF000,
/// DRAW_BUFFER 2 for B as in the other 12-bit visuals), so the X server's
/// whole-word copies (window moves) carry both. Writes put the index in
/// both halves and the plane mask picks; draw field 2 / 3 stay on the page.
pub(super) fn ci_pixtype(pp1fillmode: u32) -> bool {
    !rgb_pixtype(pp1fillmode)
}

/// Whether draw field `f` writes buffer B only (2, or 4 as a second page).
pub(super) fn draws_b(f: u32) -> bool {
    f == DRAW_B || f == DRAW_B_PAGE
}

/// Whether draw field `f` writes both buffers (3, or 5).
pub(super) fn draws_a_and_b(f: u32) -> bool {
    f == DRAW_A_AND_B || f == DRAW_A_AND_B_PAGE
}
pub(super) const DRAW_CID: u32 = 0x50;

/// PP1 window mode (`pp1winmode`; SGI's fields WINxLSBs, WINyLSBs,
/// CIDmatch, CIDdata, CIDmask). Bits 3:0 are the window origin's low x and
/// y bits (not modelled). Bits 7:4 (CIDmatch) are one bit per clip ID:
/// bit 4 + n lets a pixel whose clip ID is n be drawn; all clear, no
/// check. The kernel (MgrasValidateClip) sets 1 << (4 + n) for a window
/// that X gave clip ID n, else 0. Bits 11:10 (CIDmask, our reading) write
/// enable the two clip-ID planes: the X server (mgrasDrawCID) sets 0xC00
/// to draw clip IDs and leaves it set.
pub(super) fn cid_match(pp1winmode: u32) -> u32 {
    (pp1winmode >> 4) & 0xF
}
pub(super) fn cid_write_mask(pp1winmode: u32) -> u8 {
    ((pp1winmode >> 10) & 3) as u8
}

/// PP1 fill mode read-buffer field (bits 25:21), whatever the draw field:
/// 0 the first buffer, DRBpointers bits 9:0; 1 the second buffer, DRBpointers bits 19:10
/// (the file manager scrolls its double-buffered 12-bit window, drawn with
/// draw field 2, by reading it with read field 1 and draw field 0 and
/// writing it back a line up); 4 the overlay, when the X server reads it
/// back (with draw field 0 and DRBpointers at the overlay's pages: it
/// copies popup menu pixels through host memory).
fn read_buffer(pp1fillmode: u32) -> u32 {
    (pp1fillmode >> 21) & 0x1F
}
const READ_B: u32 = 1;
const READ_OVERLAY: u32 = 4;

/// Block types (fill mode bits 24:22).
mod block {
    pub const NORMAL: u32 = 1;
    pub const PIO_READ: u32 = 2;
    pub const PIO_WRITE: u32 = 3;
    pub const DMA_READ: u32 = 4;
    pub const DMA_WRITE: u32 = 5;
}

/// Whether the pixel processors' pixel type (PP1 fill mode bits 10:8, SGI's
/// PixType) is an RGB one: 0 4:4:4 pairs, 1 5:5:5 pairs, 2 RGBA8888
/// (SGI's diagnostics: "32-bit rgba"), 3 RGB121212 (also the X server's
/// 24-bit windows, fill mode 0xC006304). 4-7 are colour index (`ci_pixtype`).
/// The pixel type alone says which; the plane masks do not.
pub(super) fn rgb_pixtype(pp1fillmode: u32) -> bool {
    (pp1fillmode >> 8) & 7 <= 3
}

/// 36-bit RGB pixels (pixel type 3 with bit 13): 12 bits a component,
/// the top 8 of each where 8-8-8 keeps them (red 7:0, green 15:8, blue
/// 23:16) and the low nibbles in planes 35:24 (red 27:24, green 31:28,
/// blue 35:32; their order is our guess). The X server draws its 24-bit
/// windows in this type (fill mode 0xC006304) through plane mask 0xFFFFFF,
/// the 8-bit parts; GL's RGBA 12,12,12 visual (INIT_FORMAT_VALUES 0x2300)
/// writes all 36 planes (libGLcore: LSB masks all ones, MSBs 0xF), and its
/// window's XMAP format is 0x19, not 24-bit's 0x15. Double buffered like
/// 24-bit: a second page (DRAW_BUFFER [4, 1]).
pub(super) fn rgb36(pp1fillmode: u32) -> bool {
    (pp1fillmode >> 8) & 7 == 3 && pp1fillmode & (1 << 13) != 0
}

/// Three 12-bit components (red first) as a 36-bit pixel.
pub(super) fn pack36(c: [u32; 3]) -> u64 {
    (0..3).fold(0u64, |w, k| w | ((c[k] >> 4 & 0xFF) as u64) << (8 * k) | ((c[k] & 0xF) as u64) << (24 + 4 * k))
}

/// A 36-bit pixel's three 12-bit components.
pub(super) fn unpack36(w: u64) -> [u32; 3] {
    [0, 1, 2].map(|k| ((w >> (8 * k) & 0xFF) as u32) << 4 | (w >> (24 + 4 * k) & 0xF) as u32)
}

/// An 8-8-8 colour as a 36-bit pixel, components widened (c << 4 | c >> 4).
pub(super) fn rgb36_from8(v: u32) -> u64 {
    pack36([0, 1, 2].map(|k| { let c = (v >> (8 * k)) & 0xFF; c << 4 | c >> 4 }))
}

/// 12-bit RGB pixels (pixel type 0 or 1, buffer size bit 13 clear) come in
/// pairs: one word holds buffer A in bits 11:0 and buffer B in bits 23:12,
/// on one page. The pixel processors put the colour in both halves and
/// the plane mask picks which are written. The X server draws A with
/// draw field 1 and mask 0xFFF, B with field 2 and 0xFFF000, both with
/// field 3 and 0xFFFFFF (traced, 6.5.22 TrueColor). GL's 12-bit
/// double-buffered visual (INIT_FORMAT_VALUES 0x100, DRAW_BUFFER [2, 1])
/// draws that way on a HighImpact at 1280x1024, where DRBpointers and
/// the XMAP DIB name the same page for A and B (0x90240), there being no
/// room for a second 24-bit buffer.
pub(super) fn rgb12_pair(pp1fillmode: u32) -> bool {
    matches!((pp1fillmode >> 8) & 7, 0 | 1) && pp1fillmode & (1 << 13) == 0
}

/// PP1 fill mode bit 3: dither 12-bit pixels down from 8 bits a component
/// with the 4x4 Bayer matrix REX3 and GR2's RE3 use. Our choice of bit:
/// glEnable(GL_DITHER) reaches the GE as a token (0x067) whose effect on
/// the pixel processors is microcode we have not seen, and no driver
/// sets this bit in any trace. The GL front-end sets it.
pub(super) const PP1_DITHER: u32 = 1 << 3;

/// The two pixel-pair layouts (libGLcore InitFormatValues' plane masks,
/// A | B): pixel type 0 holds 4:4:4 RGB in bits 11:0 / 23:12 and a 4-bit
/// alpha in 27:24 / 31:28 (0x0F000FFF | 0xF0FFF000, the RGBA 4,4,4,4
/// visual and the X server's 12-bit windows); pixel type 1 holds 5:5:5 RGB
/// in 14:0 / 29:15 and a 1-bit alpha in 30 / 31 (0x40007FFF | 0xBFFF8000,
/// the RGBA 5,5,5,1 visual). Red is lowest (as X's 12-bit host format;
/// unconfirmed for 5:5:5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Pair {
    P444,
    P555,
}

impl Pair {
    /// The layout a fill mode draws pairs in, if it does.
    pub(super) fn of(pp1fillmode: u32) -> Option<Pair> {
        rgb12_pair(pp1fillmode).then(|| if (pp1fillmode >> 8) & 7 == 1 { Pair::P555 } else { Pair::P444 })
    }

    /// Bits a colour component.
    pub(super) fn bits(self) -> u32 {
        match self {
            Pair::P444 => 4,
            Pair::P555 => 5,
        }
    }

    /// Where buffer B's colour starts (A's ends).
    pub(super) fn shift_b(self) -> u32 {
        3 * self.bits()
    }

    /// Buffer `b`'s alpha: its bit position and width.
    pub(super) fn alpha(self, b: bool) -> (u32, u32) {
        match self {
            Pair::P444 => (if b { 28 } else { 24 }, 4),
            Pair::P555 => (if b { 31 } else { 30 }, 1),
        }
    }

    /// The word with an 8-8-8-8 colour in both halves (the plane mask picks
    /// what is written), dithered when the fill mode says so.
    pub(super) fn pack(self, pp1fillmode: u32, v: u32, x: i32, y: i32) -> u32 {
        let t = (pp1fillmode & PP1_DITHER != 0).then(|| crate::rgb_pack::bayer_threshold(((y as u32 & 3) << 2) | (x as u32 & 3)));
        self.pack_with(v, t)
    }

    /// `pack` at Bayer threshold `t` (None: truncate).
    pub(super) fn pack_with(self, v: u32, t: Option<u32>) -> u32 {
        let n = self.bits();
        let c = (0..3).fold(0, |c, k| c | quantise((v >> (8 * k)) & 0xFF, n, t) << (n * k));
        let (a0, aw) = self.alpha(false);
        let (a1, _) = self.alpha(true);
        let a = (v >> 24) >> (8 - aw);
        c | c << self.shift_b() | a << a0 | a << a1
    }

    /// Buffer `b`'s half of a word as 8-8-8-8, components widened by
    /// repeating their bits.
    pub(super) fn unpack(self, w: u32, b: bool) -> u32 {
        let n = self.bits();
        let c = if b { w >> self.shift_b() } else { w };
        let rgb = (0..3).fold(0, |o, k| o | widen((c >> (n * k)) & ((1 << n) - 1), n) << (8 * k));
        let (a0, aw) = self.alpha(b);
        rgb | widen((w >> a0) & ((1 << aw) - 1), aw) << 24
    }
}

/// An 8-bit component to `n` bits: truncated, or dithered against the
/// 4-bit Bayer threshold `t` as REX3 does (scaled to the fraction's width).
pub(super) fn quantise(ch: u32, n: u32, t: Option<u32>) -> u32 {
    match t {
        None => ch >> (8 - n),
        Some(t) => {
            let s = ch - (ch >> n);
            let f = s & ((1 << (8 - n)) - 1);
            ((s >> (8 - n)) + (f > t >> (n - 4)) as u32).min((1 << n) - 1)
        }
    }
}

/// An `n`-bit component to 8 bits, its bits repeated.
pub(super) fn widen(v: u32, n: u32) -> u32 {
    match n {
        0 => 0,
        1 => v * 0xFF,
        _ => (v << (8 - n) | v >> (2 * n - 8)) & 0xFF,
    }
}

/// A 12-bit pixel to 8-8-8, each nibble repeated.
pub(super) fn from_rgb12(c: u32) -> u32 {
    let n = (c & 0xF) | (c & 0xF0) << 4 | (c & 0xF00) << 8;
    n | n << 4
}

/// Pixel processor logic op (fill mode bit 2 enables it; bits 29:26 hold
/// the X11 function number) applied to source `s` and destination `d`.
fn logic_op(op: u32, s: u32, d: u32) -> u32 {
    match op & 0xF {
        0x0 => 0,
        0x1 => s & d,
        0x2 => s & !d,
        0x3 => s,
        0x4 => !s & d,
        0x5 => d,
        0x6 => s ^ d,
        0x7 => s | d,
        0x8 => !(s | d),
        0x9 => !(s ^ d),
        0xA => !d,
        0xB => s | !d,
        0xC => !s,
        0xD => !s | d,
        0xE => !(s & d),
        _ => !0,
    }
}
pub(super) const PP1_LOGIC_OP_ENABLE: u32 = 1 << 2;

/// Framebuffer pixels: colour indices as they are, RGB as `0x00BBGGRR` with
/// eight bits per component.
fn pack_rgb(r: u32, g: u32, b: u32) -> u32 {
    (r & 0xFF) | (g & 0xFF) << 8 | (b & 0xFF) << 16
}

/// A host pixel of transfer format (PixelFormat, CompType) to a framebuffer
/// pixel, and back. Only the RGB formats convert.
/// Transfer format (PixelFormat, CompType) of depth pixels.
pub(super) const DEPTH_FORMAT: (u32, u32) = (2, 3);

pub(super) fn from_host(format: (u32, u32), v: u64) -> u32 {
    // RGB with 16-bit components (glCopyPixels' round trip through the
    // host, 6 bytes a pixel, red first): the top 8 bits of each.
    if format == (7, 1) {
        return pack_rgb((v >> 40) as u32, (v >> 24) as u32, (v >> 8) as u32);
    }
    // RGBA with 16-bit components (glCopyPixels draws back so), alpha too.
    if format == (8, 1) {
        return pack_rgb((v >> 56) as u32, (v >> 40) as u32, (v >> 24) as u32) | ((v >> 8) as u32 & 0xFF) << 24;
    }
    // RGB, a byte each, red first (glCopyTexImage reads the screen so).
    if format == (7, 0) {
        return pack_rgb((v >> 16) as u32, (v >> 8) as u32, v as u32);
    }
    // Depth (glReadPixels / glCopyPixels of GL_DEPTH_COMPONENT): 32 bits
    // full scale on the host (libGLcore's scale is 1 / 2^31), 24 here.
    if format == DEPTH_FORMAT {
        return (v as u32 >> 8) & 0xFF_FFFF;
    }
    let v = v as u32;
    let c4 = |s: u32| ((v >> s) & 0xF) * 0x11;
    let c5 = |s: u32| ((v >> s) & 0x1F) << 3 | ((v >> s) & 0x1F) >> 2;
    match format {
        (8, 8) => pack_rgb(c4(0), c4(4), c4(8)),
        (8, 10) => pack_rgb(c5(0), c5(5), c5(10)),
        (8, 0) => v,
        // Colour indices in any integer type (libGLcore: bytes, shorts,
        // 32-bit, signed or not): the index's bits, up to a 12-bit visual's.
        (0, 0 | 4) => v & 0xFF,
        (0, _) => v & 0xFFF,
        _ => v,
    }
}

fn to_host(format: (u32, u32), v: u32) -> u64 {
    let c = |s: u32| (v >> s) & 0xFF;
    if format == (7, 1) {
        let w = |s: u32| c(s) as u64 * 0x101;
        return w(0) << 32 | w(8) << 16 | w(16);
    }
    if format == (7, 0) {
        return (c(0) << 16 | c(8) << 8 | c(16)) as u64;
    }
    if format == (8, 1) {
        let w = |s: u32| c(s) as u64 * 0x101;
        return w(0) << 48 | w(8) << 32 | w(16) << 16 | w(24);
    }
    if format == DEPTH_FORMAT {
        let z = v & 0xFF_FFFF;
        return (z << 8 | z >> 16) as u64;
    }
    (match format {
        (8, 8) => c(0) >> 4 | (c(8) >> 4) << 4 | (c(16) >> 4) << 8,
        (8, 10) => c(0) >> 3 | (c(8) >> 3) << 5 | (c(16) >> 3) << 10,
        // A colour index in the element's low bits (a byte keeps the low 8).
        (0, 0 | 4) => v & 0xFF,
        (0, _) => v & 0xFFF,
        _ => v,
    }) as u64
}

/// XFRMODE's transfer format as `Xfer` keeps it: (PixelFormat,
/// CompType), and for RGBA (format 8) RGBorder (bit 22) as CompType bit 4.
/// Traced with libGLcore (`test/gltest/pixtest.c`): formats 3 red, 4 green,
/// 5 blue, 6 alpha, 7 RGB, 8 RGBA (2 depth, 1 stencil, 0 colour index);
/// types 0 / 4 unsigned / signed bytes, 1 / 5 shorts, 3 / 7 32-bit (8 and
/// 10 the X server's packed 4-4-4-4 and 5-5-5). RGBorder 1 sends red
/// first, 0 alpha first (SGI: "RGBorder = 0; /* ABGR */"); RGB formats
/// are red first either way.
pub(crate) fn xfer_format(mode: u32) -> (u32, u32) {
    let (f, t) = ((mode >> 4) & 0xF, mode & 0xF);
    if f == 8 && mode & 1 << 22 != 0 && matches!(t, 0 | 1 | 3 | 4 | 5 | 7) {
        return (8, t | 0x10);
    }
    (f, t)
}

/// A transfer format converted component by component (`host_pixel`,
/// `fb_pixel`), not one of the X server's and the kernel's own.
pub(crate) fn generic_format(f: (u32, u32)) -> bool {
    let t = f.1 & 0xF;
    match f.0 {
        8 => f.1 & 0x10 != 0 || matches!(t, 1 | 3 | 4 | 5 | 7),
        7 => matches!(t, 3 | 4 | 5 | 7),
        3..=6 => matches!(t, 0 | 1 | 3 | 4 | 5 | 7),
        _ => false,
    }
}

/// Whether the raster JIT knows this format (its `XFmt` set; its RGBA16 is
/// red first, RGBorder set).
pub(crate) fn jit_xfer_ok(f: (u32, u32)) -> bool {
    // Colour indices beyond the X server's bytes and shorts: interpreter.
    if f.0 == 0 && !matches!(f.1, 0 | 1) {
        return false;
    }
    !generic_format(f) || f == (8, 0x11)
}

/// Whether a transfer format gives its pixels an alpha (RGBA or alpha
/// alone; the packed 4:4:4:4 and 5:5:5:1 types arrive without it, see
/// `from_host`).
pub(super) fn transfer_alpha(f: (u32, u32)) -> bool {
    matches!(f.0, 6 | 8) && !matches!(f, (8, 8) | (8, 10))
}

/// Framebuffer components (0 red .. 3 alpha) of a generic format, in host
/// order.
fn format_comps(f: (u32, u32)) -> &'static [usize] {
    match f.0 {
        3 => &[0],
        4 => &[1],
        5 => &[2],
        6 => &[3],
        7 => &[0, 1, 2],
        _ if f.1 & 0x10 != 0 => &[0, 1, 2, 3],
        _ => &[3, 2, 1, 0],
    }
}

/// Bytes of one component of CompType `t`.
fn type_size(t: u32) -> usize {
    match t & 0xF {
        1 | 5 => 2,
        3 | 7 => 4,
        _ => 1,
    }
}

/// A framebuffer component, widened to 16 bits (an 8-bit one replicated,
/// a 12-bit one c << 4 | c >> 8), as a host component of type `t`
/// (big-endian): unsigned types replicate it, signed ones carry one bit
/// less of magnitude (GL's ((2^b - 1) c - 1) / 2 within a step).
fn host_comp(t: u32, v: u16, out: &mut [u8]) -> usize {
    let c = v as f64 / 65535.0;
    let mut put = |b: &[u8]| {
        out[..b.len()].copy_from_slice(b);
        b.len()
    };
    match t & 0xF {
        4 => put(&[((c * 127.0).round() as i8) as u8]),
        1 => put(&v.to_be_bytes()),
        5 => put(&((c * 32767.0).round() as i16).to_be_bytes()),
        3 => put(&(v as u32 * 0x1_0001).to_be_bytes()),
        7 => put(&((c * 2147483647.0).round() as i32).to_be_bytes()),
        _ => put(&[(v >> 8) as u8]),
    }
}

/// The most bytes one transfer pixel takes (RGBA of 32-bit components).
const PIXEL_MAX: usize = 16;

/// A host component of type `t` (big-endian bytes) as an 8-bit
/// framebuffer component: its top bits (the X server's 16-bit transfers
/// and the raster JIT take them so), negative values 0.
fn fb_comp(t: u32, b: &[u8]) -> u8 {
    let g = |k: usize| b.get(k).copied().unwrap_or(0);
    match t & 0xF {
        0 => g(0),
        4 => {
            let v = (g(0) as i8).max(0) as u8;
            v << 1 | v >> 6
        }
        1 | 3 => g(0),
        5 | 7 => {
            let v = if g(0) & 0x80 != 0 { 0 } else { (g(0) << 1) | (g(1) >> 7) };
            v
        }
        _ => g(0),
    }
}

/// A framebuffer pixel's components (red .. alpha) widened to 16 bits, as
/// host bytes of a generic format.
pub(crate) fn host_pixel(f: (u32, u32), comps: [u16; 4], out: &mut [u8; PIXEL_MAX]) -> usize {
    format_comps(f).iter().fold(0, |n, &k| n + host_comp(f.1, comps[k], &mut out[n..]))
}

/// An 0xAABBGGRR pixel's components widened to 16 bits.
fn comps16(px: u32) -> [u16; 4] {
    [0, 1, 2, 3].map(|k| ((px >> (8 * k)) & 0xFF) as u16 * 0x101)
}

/// Host bytes of a generic format as a framebuffer pixel; components the
/// format lacks are 0.
pub(crate) fn fb_pixel(f: (u32, u32), b: &[u8]) -> u32 {
    let n = type_size(f.1);
    format_comps(f).iter().enumerate().fold(0, |px, (i, &k)| px | (fb_comp(f.1, &b[(i * n).min(b.len())..]) as u32) << (8 * k))
}

/// A pipeline component for the raster engine: `v` in CompType `t`'s
/// range (the GE's clamp scaled it), as big-endian bytes.
pub(crate) fn pack_comp(t: u32, v: f64, out: &mut Vec<u8>) {
    let r = v.round();
    match t & 0xF {
        0 => out.push(r.clamp(0.0, 255.0) as u8),
        4 => out.push(r.clamp(-128.0, 127.0) as i8 as u8),
        1 => out.extend((r.clamp(0.0, 65535.0) as u16).to_be_bytes()),
        5 => out.extend((r.clamp(-32768.0, 32767.0) as i16).to_be_bytes()),
        3 => out.extend((r.clamp(0.0, 4294967295.0) as u32).to_be_bytes()),
        7 => out.extend((r.clamp(-2147483648.0, 2147483647.0) as i32).to_be_bytes()),
        _ => out.push(r.clamp(0.0, 255.0) as u8),
    }
}

/// Components a pixel of this XFRMODE has (for the GE pipeline's output).
pub(crate) fn xfer_comps(mode: u32) -> usize {
    match (mode >> 4) & 0xF {
        7 => 3,
        8 => 4,
        // Texture loads: one-component (L, I, A) and two-component texels.
        10 => 2,
        _ => 1,
    }
}

pub(super) fn signed16(v: u32) -> i32 {
    v as u16 as i16 as i32
}

/// A block, in window coordinates, with its colour.
#[repr(C)]
#[derive(Clone, Copy, Serialize, Deserialize)]
pub(super) struct Block {
    pub xs: i32,
    pub ys: i32,
    pub xe: i32,
    pub ye: i32,
    pub color: u32,
}

impl Block {
    pub(super) fn dx(&self) -> i32 {
        if self.xe < self.xs { -1 } else { 1 }
    }
    pub(super) fn dy(&self) -> i32 {
        if self.ye < self.ys { -1 } else { 1 }
    }
    pub(super) fn rows(&self) -> i32 {
        (self.ye - self.ys).abs() + 1
    }
    pub(super) fn cols(&self) -> i32 {
        (self.xe - self.xs).abs() + 1
    }
}

/// A character block being filled with stipple data, one row at a time.
#[repr(C)]
#[derive(Clone, Copy, Serialize, Deserialize)]
pub(super) struct Stipple {
    pub block: Block,
    pub col: i32,
    pub row: i32,
    pub opaque: bool,
}

/// An armed pixel transfer.
#[repr(C)]
#[derive(Clone, Copy, Serialize, Deserialize)]
pub(super) struct Xfer {
    pub block: Block,
    pub read: bool,
    /// Armed by a PIO read block: the host reads it through the char
    /// registers.
    pub pio_read: bool,
    /// Pixels per line, bytes per pixel, and (PixelFormat, CompType).
    pub width: u32,
    pub bpp: u32,
    pub format: (u32, u32),
    pub begin_skip: u32,
    pub stride_skip: u32,
    /// XFRMODE bit 18: a PIO read in the DMA order (the X server's).
    pub pio_dma_order: bool,
    /// PIO write stream: the line being assembled, its byte offset within
    /// its first doubleword, the bytes collected (in `Rss::line_buf`), and
    /// filler still to skip.
    pub line: u32,
    pub line_begin: u32,
    pub pending: u32,
    pub skip: u32,
    /// PIO read stream, produced as it is read: per line, filler up to its
    /// begin offset, the pixels, padding to the doubleword. The line, the
    /// byte within it, its begin offset, and the low half of the doubleword
    /// the last high read took.
    pub rd_line: u32,
    pub rd_pos: u32,
    pub rd_begin: u32,
    pub out_lo: u32,
}

impl Xfer {
    fn line_bytes(&self) -> u32 {
        self.width * self.bpp
    }

    /// Where the line after one starting at `b` starts within its first
    /// doubleword.
    fn next_begin(&self, b: u32) -> u32 {
        (b + self.line_bytes() + self.stride_skip) & 7
    }

    /// PIO read: bytes the current line takes in the stream (filler, pixels,
    /// padding to the doubleword).
    fn rd_line_len(&self) -> u32 {
        (self.rd_begin + self.line_bytes() + 7) & !7
    }

    /// PIO read: move past finished (or empty) lines.
    fn rd_settle(&mut self) {
        while self.rd_line < self.block.rows() as u32 && self.rd_pos >= self.rd_line_len() {
            self.rd_pos = 0;
            self.rd_line += 1;
            self.rd_begin = self.next_begin(self.rd_begin);
        }
    }
}

/// Bytes per pixel for an xfrmode (PixelFormat, PixelCompType) pair.
pub(crate) fn bytes_per_pixel(xfrmode: u32) -> u32 {
    let f = xfer_format(xfrmode);
    if generic_format(f) {
        return (format_comps(f).len() * type_size(f.1)) as u32;
    }
    match ((xfrmode >> 4) & 0xF, xfrmode & 0xF) {
        (0, 0) | (0, 4) => 1,
        (0, 1) | (0, 5) | (8, 8) | (8, 10) => 2,
        (0, 3) | (0, 7) => 4,
        (8, 0) | (2, 3) => 4,
        (7, 0) => 3,
        (8, 1) => 8,
        (7, 1) => 6,
        _ => 1,
    }
}

/// What the raster subsystem has done, for `mgras stats`.
#[repr(C)]
#[derive(Clone, Copy, Serialize, Deserialize)]
pub struct RssStats {
    /// Executed primitives by IR opcode (bits 3:0).
    pub prims: [u64; 16],
    /// Blocks by kind (fill mode bits 24:22), fast fills counted apart.
    pub blocks: [u64; 8],
    pub fast_fills: u64,
    pub stipple_chunks: u64,
    pub pio_write_dw: u64,
    pub pio_read_dw: u64,
    pub dma_lines_in: u64,
    /// DMA lines that came with no write transfer armed, dropped.
    pub dma_lines_dropped: u64,
    /// DMA lines that went to the texture engine (a TE load armed).
    pub dma_lines_te: u64,
    /// DMA lines drawn by the raster JIT.
    pub dma_lines_jit: u64,
    /// Pixels of interpreted DMA lines: stored, and outside the visible
    /// region (screen masks, clip IDs, the other engine's rows).
    pub dma_px_put: u64,
    pub dma_px_clipped: u64,
}

/// Registers a GL batch leaves as it set them when it ends (`gl_leave`
/// puts every other register back): the texture engine's, which the GE
/// keeps loaded across batches (it reloads them only when another context
/// may have used the TE), and the model-private ones from 0x3F0.
fn gl_keeps(r: usize) -> bool {
    r >= 0x3F0 || r == te_reg::TXADDR as usize || crate::te1::CONTEXT_REGS.contains(&(r as u32))
}

/// PP1 Zmode, as our GE11 HLE uses it (the real layout is not known; SGI's
/// diagnostics write it as value | 0x0FFFFFF0, which fits bits 27:4 being
/// a 24-bit Z write mask): bits 2:0 the compare function in OpenGL's order
/// (NEVER, LESS, EQUAL, LEQUAL, GREATER, NOTEQUAL, GEQUAL, ALWAYS), bit 3
/// test enable (provisional), bits 27:4 the Z write mask.
pub(super) const ZMODE_TEST: u32 = 1 << 3;
/// Page pointer of the depth (ZST: Z 23:0, stencil 31:24) buffer: the
/// buffer the PROM's 1280x1024 layout calls "aux" (page 0; unused by the
/// X server at 1024x768). Provisional: how the PP1 is told is not known.
pub const ZST_PAGE: u32 = 0;

/// Longest PIO line, in bytes (2048 pixels of 6 bytes, with room to spare).
const MAX_LINE_BYTES: usize = 16384;

/// Clip-ID planes: two bits a framebuffer pixel, index `y * WIDTH + x`.
pub type CidPlanes = [u8; WIDTH * HEIGHT];

/// What a board's raster engines draw into: pixel memory and the clip-ID
/// planes. One per board, shared by its engines, each of which writes only
/// the scanlines it owns (`Rss::owns_row`). Plain data, valid zeroed.
#[repr(C)]
pub struct Planes {
    pub mem: PixMem,
    pub cid: CidPlanes,
    /// The texture engine's tables and TRAM, likewise shared: the engines
    /// only sample it, and its writes (`Rss::te_write`) are synchronised.
    pub te: Te1,
    pub te_sync: TeSync,
}

/// The engines' handshake around a write to their shared `Te1`: each
/// engine but 0 says how many writes it has reached (`arrived`, one cache
/// line each), engine 0 how many it has made (`done`). Valid zeroed.
#[repr(C)]
pub struct TeSync {
    pub arrived: [crossbeam_utils::CachePadded<std::sync::atomic::AtomicU64>; 4],
    pub done: std::sync::atomic::AtomicU64,
}

/// A raster engine's handle on part of its board's `Planes`. The engines'
/// threads share it the way they share the framebuffer with the display
/// thread: plain data, disjoint rows, tearing tolerated.
#[repr(transparent)]
pub struct Plane<T>(*mut T);

impl<T> std::ops::Deref for Plane<T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        // SAFETY: set by `Rss::init` to the board's planes, which outlive it.
        unsafe { &*self.0 }
    }
}

impl<T> std::ops::DerefMut for Plane<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut T {
        // SAFETY: as above; each engine writes only its own rows.
        unsafe { &mut *self.0 }
    }
}

/// The raster subsystem's state: one raster engine (RE4, its PP1s and its
/// TE1/TRAM). Plain data, valid zeroed: build it in place on zeroed memory
/// and run `Rss::init`, or use `new_boxed`.
#[repr(C)]
pub struct Rss {
    regs: [u32; 0x400],
    device: RegMap<256>,
    /// The texture colour tables (`te1::TEX_LUT_DEV`): R, G, B, 256 each.
    pub tex_lut: [u8; te1::TEX_LUT_LEN],
    /// Pixel memory. In colour-index modes a pixel's low byte is the index.
    pub mem: Plane<PixMem>,
    /// The PIO write line being assembled.
    line_buf: [u8; MAX_LINE_BYTES],
    stipple: Slot<Stipple>,
    xfer: Slot<Xfer>,
    pub stats: RssStats,
    /// Pixels drawn since the GL line stipple was last restarted (lscrl).
    pub(super) gl_line_stipple_pos: u32,
    /// The raster registers as `gl_enter` found them.
    gl_stash: [u32; 0x400],
    /// Fill modes seen with a block, for bring-up logging.
    fillmodes: [u32; 32],
    fillmodes_n: usize,
    /// The texture engine and TRAM (`Planes::te`, shared by the engines).
    pub te: Plane<Te1>,
    te_sync: Plane<TeSync>,
    /// The engines sharing this `Te1` (0 when only one draws), and the
    /// writes made so far.
    pub te_shared: u32,
    te_writes: u64,
    /// Diagnostic: stale texture samples seen, and the last one's (want,
    /// have) (`Te1::stale`).
    pub stale_events: u32,
    pub stale_last: [u32; 2],
    /// A texture load transfer is armed (XFRCONTROL to the texture side):
    /// DMA lines go to the texture loader.
    te_load: u32,
    /// A texture read transfer is armed: armed, texels a line, lines.
    te_read: [u32; 3],
    /// The clip-ID planes (`CidPlanes`). The X server paints a window's visible region with an ID (1-3)
    /// when its clip is too complex for the four screen masks, and the
    /// kernel has that window's GL drawing match it (`pp1winmode`). Where
    /// the board keeps them in RDRAM is not known (X draws them with
    /// DRBpointers at the main buffer); nothing reads them back, so they
    /// are kept apart here. Separate from the VC3's display IDs.
    pub cid: Plane<CidPlanes>,
    /// Which scanlines this engine draws: those with `(y ^ engine) &
    /// own_mask == 0`. A board with one engine draws them all (mask 0);
    /// Maximum Impact's two alternate (mask 1), as their RE4s do.
    pub engine: u32,
    pub own_mask: u32,
    /// Planes this engine allocated itself (`new_boxed`), freed on drop.
    owned_planes: *mut Planes,
    /// The raster JIT's per-board state (mode, cached keys, counters), and
    /// the context its shaders draw from.
    #[cfg(feature = "gr4-jit")]
    pub jit: super::rss_jit::JitState,
    #[cfg(feature = "gr4-jit")]
    pub jit_ctx: super::rss_jit::RasterCtx,
    /// The GPU raster unit drawing for this engine (`super::wgpu`), when
    /// the board runs one: primitives become its records instead of
    /// stores. Null on the CPU path.
    #[cfg(feature = "wgpu")]
    pub gpu: super::wgpu::GpuLink,
    #[cfg(feature = "wgpu")]
    pub gpu_fault: *const crate::gpu_fault::GpuFault,
}

#[derive(Serialize, Deserialize)]
pub(super) struct RssSnapshot {
    version: u32,
    regs: Vec<u32>,
    device: Vec<(u32, u32)>,
    device_overflowed: bool,
    line_buf: Vec<u8>,
    stipple: Option<Stipple>,
    xfer: Option<Xfer>,
    stats: RssStats,
    gl_line_stipple_pos: u32,
    gl_stash: Vec<u32>,
    fillmodes: Vec<u32>,
    fillmodes_n: usize,
    stale_events: u32,
    stale_last: [u32; 2],
    te_load: u32,
    te_read: [u32; 3],
    /// The texture colour tables. Version 2 writes them after the record
    /// above (version 1 has none: they restore empty).
    #[serde(skip)]
    tex_lut: Vec<u8>,
}

impl Drop for Rss {
    fn drop(&mut self) {
        if !self.owned_planes.is_null() {
            // SAFETY: allocated by `new_boxed` with `Box::into_raw`.
            drop(unsafe { Box::from_raw(self.owned_planes) });
        }
    }
}

/// A triangle's setup (`Rss::tri_setup`): what both the interpreter and
/// the JIT (`rss_jit`) draw it from. Float planes are (value at (xs,
/// yref), d/dx, d/(-y)) at pixel centres.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct TriSetup {
    pub x0: f64,
    pub x1: f64,
    pub x2: f64,
    pub ymid: f64,
    pub yref: f64,
    pub yref2: f64,
    pub s0: f64,
    pub s1: f64,
    pub s2: f64,
    pub xs: f64,
    /// Colour planes, 12.16 (`fixed::plane`): pixel (i, j) is `p\[0\] + p\[1\]
    /// (i - xs_i) + p\[2\] (yref_i - j)`.
    pub cplanes: [[i32; 3]; 4],
    pub xs_i: i32,
    pub yref_i: i32,
    /// Depth, z.12 (`fixed::zplane`), at pixels like `cplanes`.
    pub zp: [i64; 3],
    /// S/W, T/W, 1/W at 2^32 (`fixed::iter_plane`), at pixels likewise.
    pub tp: [[i64; 3]; 3],
    pub j0: i32,
    pub j1: i32,
    /// The edges as integers (`edge_bound`): major, upper minor, lower
    /// minor, each (C, B) with the span bound at row j `-((B j + C) >>
    /// 25)`; the upper minor edge serves rows from `jmid` up.
    pub edges: [[i64; 2]; 3],
    pub jmid: i32,
    pub ltor: u32,
    pub tex: u32,
    pub fog: u32,
    pub stipple: u32,
}

/// A GL line's setup (`Rss::gl_line_setup`), shared like `TriSetup`.
/// Texture planes are (value, step along the major axis, 0).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub(super) struct GlLineSetup {
    /// Colours at the first pixel and their steps per pixel, 12.16: pixel
    /// k of the line is `base + step k`, wrapping.
    pub cbase: [i32; 4],
    pub cstep: [i32; 4],
    /// Depth at the first pixel and per pixel, z.12.
    pub zbase: i64,
    pub zstep: i64,
    /// S/W, T/W, 1/W at the first pixel and per pixel, at 2^32.
    pub tbase: [i64; 3],
    pub tstep: [i64; 3],
    pub a0: f64,
    pub b0: f64,
    pub slope: f64,
    pub width: i32,
    pub dir: i32,
    pub p0: i32,
    pub p1: i32,
    pub xmajor: u32,
    /// The first minor pixel at major pixel p, `(qk + qs p) >> 32`
    /// (`gl_line_q0`): the minor position as a DDA at 2^-32, its slope
    /// rounded to 2^-24.
    pub qk: i64,
    pub qs: i64,
    pub pattern: u32,
    pub repeat: u32,
    pub tex: u32,
    pub fog: u32,
    pub stipple: u32,
}

/// A position register (a float biased by 49151.5, whose mantissa is then
/// the position in s.8 fixed point) as s.8, rounded where it has finer
/// bits (positions below -16383.5).
pub(super) fn pos_fixed(v: f64) -> i64 {
    (v * 256.0).round() as i64
}

/// An edge `x + s (yref - y)` (x in s.8, s.24 in units of x per row going
/// down, from row `yref`) as the triangle walk takes it: (C, B) such that
/// pixel i of row j is right of the edge's crossing at the row's centre,
/// i + 0.5 >= x + s (yref - j - 0.5), exactly when i >= `edge_bound`.
/// In units of 2^-25: (2i + 1) 2^24 >= x 2^17 + s (2 (yref - j) - 1).
/// Wrapping: the model's edge arithmetic is 64-bit.
pub(super) fn edge_coeffs(x: i64, s: i64, yref: i64) -> [i64; 2] {
    let c = (1i64 << 24).wrapping_sub(x.wrapping_shl(17)).wrapping_sub(s.wrapping_mul(yref.wrapping_mul(2).wrapping_sub(1)));
    [c, s.wrapping_mul(2)]
}

/// The first pixel right of edge `e` on row j: `ceil(-(B j + C) / 2^25)`,
/// saturated to i32.
#[inline]
pub(super) fn edge_bound(e: [i64; 2], j: i32) -> i32 {
    let v = e[1].wrapping_mul(j as i64).wrapping_add(e[0]);
    (-(v >> 25)).clamp(i32::MIN as i64, i32::MAX as i64) as i32
}

/// `ceil(v / 256 - 0.5)` of an s.8 value: the first pixel whose centre is
/// at or past it.
pub(super) fn first_centre(v: i64) -> i32 {
    (-((128i64.wrapping_sub(v)) >> 8)).clamp(i32::MIN as i64, i32::MAX as i64) as i32
}

/// Words of the fog table (`reg::FOG_LUT`).
pub const FOG_LUT_WORDS: usize = 129;

/// The fog factor (12.16, ONE = no fog) at 24-bit window depth `d`: the
/// index t = (d K >> 24) + B (FOG_IDX_K, FOG_IDX_B) in 8.16 steps of the 257-point
/// table, linear between its points, floored to 8 bits (the board's
/// output: 256 levels, the top one 255), which scale to [0, ONE] (255 to
/// ONE exactly). `word(w)` is FOG_LUT word w. The JIT and the GPU unit
/// compute the same, step for step.
#[inline]
pub(super) fn fog_factor(d: u32, k: u32, b: u32, word: impl Fn(u32) -> u32) -> i32 {
    let pt = |n: u32| (word(n >> 1) >> ((n & 1) * 16)) & 0xFFFF;
    let t = (((d >> 8).wrapping_mul(k >> 8)) >> 8).wrapping_add(b);
    let i = t >> 16;
    let v = if i >= 256 {
        pt(256)
    } else {
        let f15 = (t & 0xFFFF) >> 1;
        (pt(i) * (32768 - f15) + pt(i + 1) * f15) >> 15
    };
    let f8 = (v >> 8).min(255);
    (f8 * 0x10_1010 + (((f8 + 1) >> 8) << 4)) as i32
}

/// The depth a fogged pixel takes its fog from: the board fogs pixels in
/// pairs, even window x and the odd one after it, each pair at the depth
/// of the pixel two on from its even one (x & !1) + 2 (fitted to glprim's
/// fog scenes and fogtest on the board). The result is how many pixels on
/// from `x` that is (along a line, `x` the major coordinate, towards +).
#[inline]
pub(super) fn fog_pair_offset(x: i32) -> i32 {
    2 - (x & 1)
}

/// A GL line's first minor pixel at major pixel `p`.
#[inline]
pub(super) fn gl_line_q0(qk: i64, qs: i64, p: i32) -> i32 {
    (qk.wrapping_add(qs.wrapping_mul(p as i64)) >> 32).clamp(i32::MIN as i64, i32::MAX as i64) as i32
}

/// XFRCONTROL (provisional layout, from the IDE's TRAM load writing 5):
/// start by DMA or PIO (bits 0, 1), device (bit 2: 0 PP1, 1 texture),
/// direction (bit 3: read).
const XFR_START: u32 = 3;
const XFR_DEVICE_TE: u32 = 1 << 2;
const XFR_READ: u32 = 1 << 3;

impl Rss {
    /// Make zeroed memory a valid, reset `Rss`.
    ///
    /// # Safety
    /// `p` points at a zeroed, exclusively owned `Rss`.
    pub unsafe fn init(p: *mut Rss, planes: *mut Planes) {
        std::ptr::addr_of_mut!((*p).mem).write(Plane(std::ptr::addr_of_mut!((*planes).mem)));
        std::ptr::addr_of_mut!((*p).cid).write(Plane(std::ptr::addr_of_mut!((*planes).cid)));
        std::ptr::addr_of_mut!((*p).te).write(Plane(std::ptr::addr_of_mut!((*planes).te)));
        std::ptr::addr_of_mut!((*p).te_sync).write(Plane(std::ptr::addr_of_mut!((*planes).te_sync)));
        (*p).regs[reg::CONFIG as usize] = CONFIG_DEST_RE_ALL;
        #[cfg(feature = "gr4-jit")]
        std::ptr::addr_of_mut!((*p).jit.mode).write(super::rss_jit::default_mode());
    }

    /// Whether CONFIG.DestRE routes the next raster operation to this RE4.
    pub fn accepts_destination(&self) -> bool {
        let dest = self.reg(reg::CONFIG) & CONFIG_DEST_RE_MASK;
        dest & CONFIG_DEST_RE_ALL != 0 || dest == self.engine
    }

    /// Registers kept common because this model has one TE1/TRAM shared by
    /// both RE4s instead of one texture subsystem per engine.
    pub fn uses_shared_texture_state(r: u32) -> bool {
        matches!(r, reg::XFRCONTROL | reg::XFRSIZE | reg::XFRMODE | te_reg::TXADDR)
            || super::te1::CONTEXT_REGS.contains(&r)
            || super::te1::TABLE_REGS.contains(&r)
    }

    /// Draw only the scanlines `y` with `(y ^ engine) & mask == 0`.
    pub fn set_engine(&mut self, engine: u32, mask: u32) {
        self.engine = engine;
        self.own_mask = mask;
        #[cfg(feature = "gr4-jit")]
        self.jit.invalidate();
    }

    pub(super) fn snapshot_bytes(&self) -> Result<Vec<u8>, String> {
        let snapshot = RssSnapshot {
            version: 2,
            regs: self.regs.to_vec(),
            device: self.device.iter().collect(),
            device_overflowed: self.device.overflowed,
            line_buf: self.line_buf.to_vec(),
            stipple: self.stipple.get(),
            xfer: self.xfer.get(),
            stats: self.stats,
            gl_line_stipple_pos: self.gl_line_stipple_pos,
            gl_stash: self.gl_stash.to_vec(),
            fillmodes: self.fillmodes.to_vec(),
            fillmodes_n: self.fillmodes_n,
            stale_events: self.stale_events,
            stale_last: self.stale_last,
            te_load: self.te_load,
            te_read: self.te_read,
            tex_lut: Vec::new(),
        };
        let mut bytes = postcard::to_allocvec(&snapshot).map_err(|e| format!("encode RSS snapshot: {e}"))?;
        let lut = postcard::to_allocvec(&self.tex_lut.to_vec()).map_err(|e| format!("encode RSS snapshot: {e}"))?;
        bytes.extend_from_slice(&lut);
        Ok(bytes)
    }

    pub(super) fn decode_snapshot(bytes: &[u8]) -> Result<RssSnapshot, String> {
        let (mut s, rest): (RssSnapshot, _) =
            postcard::take_from_bytes(bytes).map_err(|e| format!("decode RSS snapshot: {e}"))?;
        s.tex_lut = match s.version {
            1 => vec![0; te1::TEX_LUT_LEN],
            2 => postcard::from_bytes(rest).map_err(|e| format!("decode RSS snapshot: {e}"))?,
            v => return Err(format!("RSS snapshot version {v} is not supported")),
        };
        if s.tex_lut.len() != te1::TEX_LUT_LEN {
            return Err(format!("RSS texture colour tables: {} entries, expected {}", s.tex_lut.len(), te1::TEX_LUT_LEN));
        }
        for (name, got, want) in [
            ("registers", s.regs.len(), 0x400),
            ("line buffer", s.line_buf.len(), MAX_LINE_BYTES),
            ("GL register stash", s.gl_stash.len(), 0x400),
            ("fill-mode log", s.fillmodes.len(), 32),
        ] {
            if got != want {
                return Err(format!("RSS {name}: {got} entries, expected {want}"));
            }
        }
        if s.device.len() > 256 {
            return Err(format!("RSS indirect device map has {} entries", s.device.len()));
        }
        if s.fillmodes_n > s.fillmodes.len() {
            return Err(format!("RSS fill-mode count {} exceeds {}", s.fillmodes_n, s.fillmodes.len()));
        }
        Ok(s)
    }

    pub(super) fn apply_snapshot(&mut self, s: RssSnapshot) {
        self.regs.copy_from_slice(&s.regs);
        self.device.clear();
        for (key, value) in s.device {
            self.device.insert(key, value);
        }
        self.device.overflowed = s.device_overflowed;
        self.line_buf.copy_from_slice(&s.line_buf);
        self.stipple.set(s.stipple);
        self.xfer.set(s.xfer);
        self.stats = s.stats;
        self.gl_line_stipple_pos = s.gl_line_stipple_pos;
        self.gl_stash.copy_from_slice(&s.gl_stash);
        self.fillmodes.copy_from_slice(&s.fillmodes);
        self.fillmodes_n = s.fillmodes_n;
        self.stale_events = s.stale_events;
        self.stale_last = s.stale_last;
        self.te_load = s.te_load;
        self.te_read = s.te_read;
        self.tex_lut.copy_from_slice(&s.tex_lut);
        #[cfg(feature = "gr4-jit")]
        self.jit.invalidate();
    }

    /// Share `Te1` among `engines` engines (`te_write`), counting writes
    /// from zero. Call with the engines stopped, on each.
    pub fn share_te(&mut self, engines: u32) {
        self.te_shared = if engines > 1 { engines } else { 0 };
        self.te_writes = 0;
        for a in &self.te_sync.arrived {
            a.store(0, std::sync::atomic::Ordering::Release);
        }
        self.te_sync.done.store(0, std::sync::atomic::Ordering::Release);
    }

    /// Change the texture engine's state (a table write, a texel load).
    /// With several engines on one `Te1`, engine 0 makes the write once the
    /// others have reached it too (so they have finished drawing with what
    /// it replaces), and they go on once it is made; with `defer` (texel
    /// load lines, hundreds a texture) they go on at once and wait for the
    /// writes they have passed only before their next entry that is not a
    /// DMA line (`te_settle`). All meet the same writes in the same order:
    /// they read one stream.
    fn te_write(&mut self, defer: bool, f: impl FnOnce(&mut Te1, &[u32; 0x400])) {
        use std::sync::atomic::Ordering;
        #[cfg(feature = "wgpu")]
        if let Some(g) = self.gpu.get() {
            g.before_tram_write(&mut self.te);
        }
        if self.te_shared == 0 {
            f(&mut self.te, &self.regs);
            return;
        }
        self.te_writes += 1;
        let n = self.te_writes;
        let wait = crossbeam_utils::Backoff::new();
        if self.engine == 0 {
            for a in &self.te_sync.arrived[1..self.te_shared as usize] {
                while a.load(Ordering::Acquire) < n {
                    wait.snooze();
                }
            }

            f(&mut self.te, &self.regs);
            self.te_sync.done.store(n, Ordering::Release);
        } else {
            self.te_sync.arrived[self.engine as usize].store(n, Ordering::Release);
            if !defer {
                self.te_settle();
            }
        }
    }

    /// An engine but 0 on a shared `Te1`: wait until engine 0 has made every
    /// texture engine write this engine has passed. Run before anything
    /// that may read the texture engine.
    #[inline]
    pub fn te_settle(&self) {
        use std::sync::atomic::Ordering;
        if self.te_shared != 0 && self.engine != 0 && self.te_sync.done.load(Ordering::Acquire) < self.te_writes {
            let wait = crossbeam_utils::Backoff::new();
            while self.te_sync.done.load(Ordering::Acquire) < self.te_writes {
                wait.snooze();
            }
        }
    }

    /// Whether this engine draws framebuffer row `y`.
    #[inline]
    pub fn owns_row(&self, y: i32) -> bool {
        ((y as u32) ^ self.engine) & self.own_mask == 0
    }

    /// A GL batch begins (our GE11 HLE): save the raster registers and
    /// turn Y-flip off (GL draws y up). The X server keeps its origin,
    /// masks, flip, fill modes, colours and instruction in the same
    /// registers and sets them only when they change: after a GL batch it
    /// executes with what it left (a line with the IR as GL left it drew
    /// GL's last triangle in X's window, traced with gltest). The real RE4
    /// has a second register context for this (re_togglecntx), which is not
    /// modelled, so `gl_leave` puts the registers back.
    pub fn gl_enter(&mut self) {
        self.gl_stash = self.regs;
        self.regs[reg::CONFIG as usize] &= !CONFIG_YFLIP;
        #[cfg(feature = "gr4-jit")]
        self.jit.invalidate();
    }

    /// A GL batch ends: restore what `gl_enter` saved, but for what the GE
    /// keeps loaded (`gl_keeps`).
    pub fn gl_leave(&mut self) {
        for (r, s) in self.gl_stash.iter().enumerate() {
            if !gl_keeps(r) {
                self.regs[r] = *s;
            }
        }
        #[cfg(feature = "gr4-jit")]
        self.jit.invalidate();
    }

    /// A reset `Rss` on the heap (tests).
    #[cfg(test)]
    pub fn new_boxed() -> Box<Rss> {
        let mut b = Box::<Rss>::new_zeroed();
        let planes = Box::into_raw(super::plain::boxed_zeroed::<Planes>());
        // SAFETY: zeroed and exclusively owned; `init` writes the fields that
        // are not valid zeroed. The planes are this engine's to free.
        unsafe {
            Rss::init(b.as_mut_ptr(), planes);
            std::ptr::addr_of_mut!((*b.as_mut_ptr()).owned_planes).write(planes);
            b.assume_init()
        }
    }

    /// Polygon stipple row `j` (window y mod 32).
    pub(super) fn poly_stipple_row(&self, j: u32) -> u32 {
        self.device.get(POLY_STIPPLE_RAM + (j & 31))
    }

    /// The sampler for the texture registers as they stand.
    pub(super) fn sampler(&self) -> Sampler {
        self.te.sampler(&self.regs)
    }

    /// The character stipple's position, if one is active (tests).
    #[cfg(test)]
    pub(super) fn stipple_state(&self) -> Option<(i32, i32)> {
        self.stipple.get().map(|s| (s.col, s.row))
    }

    pub fn fillmodes_seen(&self) -> &[u32] {
        &self.fillmodes[..self.fillmodes_n]
    }
}

impl Rss {
    pub fn read(&self, r: u32) -> u32 {
        match r & 0x3FF {
            reg::STATUS => STATUS_IDLE,
            reg::INDIRECT_DATA => {
                self.device.get(self.regs[reg::INDIRECT_ADDR as usize])
            }
            r => self.regs[r as usize],
        }
    }

    pub fn reg(&self, r: u32) -> u32 {
        self.regs[r as usize]
    }

    /// Write register `r`; `exec` runs the primitive afterwards. Returns true
    /// when the framebuffer changed.
    pub fn write(&mut self, r: u32, val: u32, exec: bool) -> bool {
        let r = r & 0x3FF;
        self.regs[r as usize] = val;
        #[cfg(feature = "gr4-jit")]
        if !super::rss_jit::is_data_reg(r) {
            self.jit.invalidate();
        }
        match r {
            reg::INDIRECT_DATA => {
                // The texture colour tables take a run of entries after one
                // address: the address advances with each.
                let a = self.regs[reg::INDIRECT_ADDR as usize];
                let i = a.wrapping_sub(te1::TEX_LUT_DEV) as usize;
                if i < te1::TEX_LUT_LEN {
                    self.tex_lut[i] = val as u8;
                    self.regs[reg::INDIRECT_ADDR as usize] = a + 1;
                } else {
                    self.device.insert(a, val);
                    if self.device.overflowed {
                        self.device.overflowed = false;
                        eprintln!("mgras: raster device space full, write to {a:#x} dropped");
                    }
                }
            }
            reg::IR_ALIAS => self.regs[reg::IR as usize] = val,
            reg::LSCRL => self.gl_line_stipple_pos = 0,
            reg::XFRCONTROL if val == 0 => {
                self.xfer.set(None);
                self.te_load = 0;
                self.te_read[0] = 0;
            }
            reg::XFRCONTROL if val & XFR_DEVICE_TE != 0 && val & XFR_START != 0 => {
                self.xfer.set(None);
                let read = val & XFR_READ != 0;
                self.te_load = (!read) as u32;
                let size = self.regs[reg::XFRSIZE as usize];
                self.te_read = [read as u32, size & 0xFFFF, size >> 16];
            }
            te_reg::TXMIPMAP | te_reg::TXBORDER | te_reg::DETAILSCALE => {
                let i = self.regs[te_reg::TXADDR as usize];
                self.te_write(false, |te, _| te.table_write(r, i, val));
                self.regs[te_reg::TXADDR as usize] = i.wrapping_add(1);
            }
            _ => {}
        }
        if !exec {
            return false;
        }
        let pio_write = self.xfer.as_ref().is_some_and(|x| !x.read);
        match r {
            reg::CHAR_L if pio_write => {
                let dw = ((self.reg(reg::CHAR_H) as u64) << 32) | val as u64;
                self.pio_write(dw)
            }
            reg::CHAR_H if pio_write => self.pio_write((val as u64) << 32),
            reg::CHAR_H => self.stipple_bits((val as u64) << 32, 32),
            reg::CHAR_L => {
                let bits = ((self.reg(reg::CHAR_H) as u64) << 32) | val as u64;
                self.stipple_bits(bits, 64)
            }
            _ => self.execute(),
        }
    }

    /// Whether pixels are RGB rather than colour indices: an RGB pixel type,
    /// or a write mask of exactly the 24 RGB planes (24-bit windows draw
    /// with other pixel types; colour-index drawing masks 8 or 12 planes, or
    /// all 32 when the PROM and kernel draw).
    pub(super) fn rgb_mode(&self) -> bool {
        rgb_pixtype(self.reg(reg::PP1FILLMODE))
    }

    /// A 36-bit RGB write that reaches the low-nibble planes (35:24):
    /// 12:12:12 drawing, which keeps all twelve bits. Writes of the 8-bit
    /// planes alone (the X server's) store the value as it is.
    pub(super) fn deep36(&self) -> bool {
        let lsb = self.reg(reg::COLORMASKLSBSA) | self.reg(reg::COLORMASKLSBSB);
        rgb36(self.reg(reg::PP1FILLMODE)) && (lsb & 0xFF00_0000 != 0 || self.reg(reg::COLORMASKMSBS) & 0xF != 0)
    }

    /// Window coordinates to framebuffer coordinates.
    pub(super) fn to_fb(&self, x: i32, y: i32) -> (i32, i32) {
        let win = self.reg(reg::XYWIN);
        let (ox, oy) = (signed16(win), signed16(win >> 16));
        if self.reg(reg::CONFIG) & CONFIG_YFLIP != 0 {
            (ox.wrapping_add(x), oy.wrapping_sub(y))
        } else {
            (ox.wrapping_add(x), oy.wrapping_add(y))
        }
    }

    /// Whether a framebuffer pixel may be written: on screen, passing
    /// every enabled screen mask, and its clip ID matching (`cid_match`).
    /// Window mode bit `n - 1` enables mask `n` (1..4, `scrmsk{n}x` /
    /// `scrmsk{n}y`, each `min << 16 | max`), and bit `n + 3` keeps the
    /// pixels inside it rather than outside.
    fn visible(&self, x: i32, y: i32) -> bool {
        if !(0..WIDTH as i32).contains(&x) || !(0..HEIGHT as i32).contains(&y) || !self.owns_row(y) {
            return false;
        }
        let m = cid_match(self.reg(reg::PP1WINMODE));
        if m != 0 && (m >> self.cid[y as usize * WIDTH + x as usize]) & 1 == 0 {
            return false;
        }
        let mode = self.reg(reg::CLIP_MODE);
        for n in 0..4 {
            if mode & (1 << n) == 0 {
                continue;
            }
            let (mx, my) = (self.reg(reg::CLIP_X + 2 * n), self.reg(reg::CLIP_Y + 2 * n));
            let inside = (signed16(mx >> 16)..=signed16(mx)).contains(&x)
                && (signed16(my >> 16)..=signed16(my)).contains(&y);
            if inside != (mode & (0x10 << n) != 0) {
                return false;
            }
        }
        true
    }

    /// The box every enabled keep-inside screen mask leaves of the
    /// framebuffer: no primitive stores outside it (`visible`).
    fn clip_box(&self) -> crate::display::Rect {
        let mut r = crate::display::Rect::new(0, 0, WIDTH as i32 - 1, HEIGHT as i32 - 1);
        let mode = self.reg(reg::CLIP_MODE);
        for n in 0..4 {
            if mode & (1 << n) == 0 || mode & (0x10 << n) == 0 {
                continue;
            }
            let (mx, my) = (self.reg(reg::CLIP_X + 2 * n), self.reg(reg::CLIP_Y + 2 * n));
            r = r.intersect(&crate::display::Rect::new(signed16(mx >> 16), signed16(my >> 16), signed16(mx), signed16(my)));
        }
        r
    }

    /// The planes of a pixel of `b` a store under the present registers
    /// can change (`put_in`, `put_in36`): the plane mask where the pixel
    /// type stores through one, every plane otherwise.
    fn planes_drawn(&self, b: Buffer, back: bool) -> u64 {
        let pp1 = self.reg(reg::PP1FILLMODE);
        let lsb = self.reg(if back { reg::COLORMASKLSBSB } else { reg::COLORMASKLSBSA }) as u64;
        if b.kind != Kind::Wide {
            u64::MAX
        } else if self.deep36() {
            lsb | ((self.reg(reg::COLORMASKMSBS) & 0xF) as u64) << 32
        } else if Pair::of(pp1).is_some() || (pp1 >> 8) & 7 == 2 {
            lsb
        } else if ci_pixtype(pp1) {
            lsb & 0xFF_FFFF
        } else {
            u64::MAX
        }
    }

    /// Where the primitive the registers describe stores colour: each
    /// buffer it reaches, the planes of a pixel it can change there, and
    /// a box no store of it leaves. For the display, which composes a new
    /// frame only when what it shows was drawn in (`disp.rs`). Nothing for
    /// clip-ID drawing, which no frame shows.
    pub(super) fn drawn(&self, mut f: impl FnMut(Buffer, u64, crate::display::Rect)) {
        let field = draw_buffer(self.reg(reg::PP1FILLMODE));
        if field == DRAW_CID {
            return;
        }
        let rect = self.clip_box();
        let b = self.target();
        f(b, self.planes_drawn(b, draws_b(field)), rect);
        if draws_a_and_b(field) {
            if let Some(p) = self.second_buffer() {
                let b2 = Buffer::new(p, Kind::Wide, self.reg(reg::DRBSIZE));
                f(b2, self.planes_drawn(b2, true), rect);
            }
        }
    }

    /// The buffer drawing goes to: the page pointer in
    /// `DRBpointers`, its kind from the draw-buffer field.
    ///
    /// Main-buffer drawing names its buffer absolutely in the draw-buffer
    /// field: 1 the page in DRBpointers bits 9:0 (A), 2 the page in bits
    /// 19:10 (B), 3 both. The X server keeps DRBpointers at A | B << 10
    /// and tracks which one a double-buffered window shows itself (traced:
    /// the Icon Catalog draws with 2 before the kernel's swap shows B, 1
    /// before the swap back). 8/8/8/8 double buffering is two 36-bit
    /// buffers (Octane report 4.4.14).
    pub fn target(&self) -> Buffer {
        let kind = if self.draws_overlay() { Kind::Overlay } else { Kind::Wide };
        let drb = self.reg(reg::DRBPOINTERS);
        let pp1 = self.reg(reg::PP1FILLMODE);
        let ptr = match self.second_buffer() {
            Some(b) if kind == Kind::Wide && draws_b(draw_buffer(pp1)) && !rgb12_pair(pp1) && !ci_pixtype(pp1) => b,
            _ => drb,
        };
        Buffer::new(ptr, kind, self.reg(reg::DRBSIZE))
    }

    /// DRBpointers' second buffer page (bits 19:10), if any.
    pub(super) fn second_buffer(&self) -> Option<u32> {
        let b = (self.reg(reg::DRBPOINTERS) >> 10) & 0x3FF;
        (b != 0).then_some(b)
    }

    /// Store `v` at framebuffer `(x, y)` in the buffer (or both buffers)
    /// the pixel processors are drawing to, or its low two bits in the
    /// clip-ID planes.
    fn put(&mut self, x: i32, y: i32, v: u32) {
        let field = draw_buffer(self.reg(reg::PP1FILLMODE));
        if !self.visible(x, y) {
            return;
        }
        if field == DRAW_CID {
            let m = cid_write_mask(self.reg(reg::PP1WINMODE));
            let c = &mut self.cid[y as usize * WIDTH + x as usize];
            *c = (*c & !m) | (v as u8 & m);
            return;
        }
        let b = self.target();
        self.put_in(b, x, y, v, draws_b(field));
        if draws_a_and_b(field) && !(b.kind == Kind::Wide && (rgb12_pair(self.reg(reg::PP1FILLMODE)) || ci_pixtype(self.reg(reg::PP1FILLMODE)))) {
            if let Some(p) = self.second_buffer() {
                let b2 = Buffer::new(p, Kind::Wide, self.reg(reg::DRBSIZE));
                // The 12-bit X visuals can give A and B the same page.
                // Applying an XOR twice there would erase the drawing.
                if b2 != b {
                    self.put_in(b2, x, y, v, true);
                }
            }
        }
    }

    fn put_in(&mut self, b: Buffer, x: i32, y: i32, v: u32, back: bool) {
        let pp1 = self.reg(reg::PP1FILLMODE);
        if b.kind == Kind::Wide && self.deep36() {
            self.put_in36(b, x, y, rgb36_from8(v), back);
            return;
        }
        let lsb = self.reg(if back { reg::COLORMASKLSBSB } else { reg::COLORMASKLSBSA });
        let wide = rgb_pixtype(pp1);
        let old = self.mem.get(&b, x as u32, y as u32) as u32;
        if let (Kind::Wide, Some(pair)) = (b.kind, Pair::of(pp1)) {
            let v = pair.pack(pp1, v, x, y);
            let v = if pp1 & PP1_LOGIC_OP_ENABLE != 0 { logic_op(pp1 >> 26, v, old) } else { v };
            // ColorMaskLSBs are planes 31:0 (libGLcore's pair masks name
            // the alpha bits there: 0x0F000FFF, 0x40007FFF).
            let mask = lsb;
            self.mem.put(&b, x as u32, y as u32, ((old & !mask) | (v & mask)) as u64);
            return;
        }
        // Colour index: the index in both 12-bit halves (A 11:0, B 23:12;
        // the plane mask picks, see `ci_pixtype`).
        let ci = b.kind == Kind::Wide && ci_pixtype(pp1);
        let v = if ci { (v & 0xFFF) * 0x1001 } else { v };
        let v = if pp1 & PP1_LOGIC_OP_ENABLE != 0 {
            let width = if (pp1 >> 8) & 7 == 2 { u32::MAX } else if wide || ci { 0xFF_FFFF } else { 0xFFF };
            logic_op(pp1 >> 26, v, old) & width
        } else {
            v
        };
        // Native GL masks name overlay index bits. X uses packed PP1 plane
        // masks; its decoded CI8 indices include values above the low nibble.
        let v = if b.kind == Kind::Overlay {
            let msbs = self.reg(reg::COLORMASKMSBS);
            let mask = if draw_buffer(pp1) == 0x48 { msbs & 0xFF } else if msbs != 0 { 0xFF } else { 0 };
            (old & !mask) | (v & mask)
        } else if b.kind == Kind::Wide && (pp1 >> 8) & 7 == 2 {
            let mask = lsb;
            (old & !mask) | (v & mask)
        } else if ci {
            let mask = lsb & 0xFF_FFFF;
            (old & !mask) | (v & mask)
        } else {
            v
        };
        self.mem.put(&b, x as u32, y as u32, v as u64);
    }

    /// A 12:12:12 write (see `rgb36`) through the 36-bit plane mask:
    /// ColorMaskLSBs for planes 31:0, ColorMaskMSBs for 35:32 (libGLcore
    /// writes the visual's 0xF there and all ones to the LSB masks).
    fn put_in36(&mut self, b: Buffer, x: i32, y: i32, v: u64, back: bool) {
        let pp1 = self.reg(reg::PP1FILLMODE);
        let lsb = self.reg(if back { reg::COLORMASKLSBSB } else { reg::COLORMASKLSBSA }) as u64;
        let mask = lsb | ((self.reg(reg::COLORMASKMSBS) & 0xF) as u64) << 32;
        let old = self.mem.get(&b, x as u32, y as u32);
        let v = if pp1 & PP1_LOGIC_OP_ENABLE != 0 {
            let op = pp1 >> 26;
            logic_op(op, v as u32, old as u32) as u64 | (logic_op(op, (v >> 32) as u32, (old >> 32) as u32) as u64) << 32
        } else {
            v
        };
        self.mem.put(&b, x as u32, y as u32, (old & !mask) | (v & mask));
    }

    /// `put` of a 12:12:12 pixel: the target buffer, and B as well for
    /// draw field 3.
    fn put36(&mut self, x: i32, y: i32, v: u64) {
        let field = draw_buffer(self.reg(reg::PP1FILLMODE));
        if !self.visible(x, y) || field == DRAW_CID {
            return;
        }
        let b = self.target();
        self.put_in36(b, x, y, v, draws_b(field));
        if draws_a_and_b(field) {
            if let Some(p) = self.second_buffer() {
                let b2 = Buffer::new(p, Kind::Wide, self.reg(reg::DRBSIZE));
                if b2 != b {
                    self.put_in36(b2, x, y, v, true);
                }
            }
        }
    }

    /// Drawing goes to the overlay planes.
    pub(super) fn draws_overlay(&self) -> bool {
        draw_buffer(self.reg(reg::PP1FILLMODE)) & 0x70 == 0x40
    }

    /// Pixel reads select A, B, or the overlay independently of drawing.
    fn source(&self) -> Buffer {
        let drb = self.reg(reg::DRBPOINTERS);
        let pp1 = self.reg(reg::PP1FILLMODE);
        let (ptr, kind) = match read_buffer(pp1) {
            READ_OVERLAY => (drb, Kind::Overlay),
            // 12-bit pairs and colour index keep B in A's words.
            READ_B if !rgb12_pair(pp1) && !ci_pixtype(pp1) => (self.second_buffer().unwrap_or(drb), Kind::Wide),
            _ => (drb, Kind::Wide),
        };
        Buffer::new(ptr, kind, self.reg(reg::DRBSIZE))
    }

    /// The read source's word at (x, y), undecoded.
    fn get_word(&self, x: i32, y: i32) -> u32 {
        if !(0..WIDTH as i32).contains(&x) || !(0..HEIGHT as i32).contains(&y) {
            return 0;
        }
        self.mem.get(&self.source(), x as u32, y as u32) as u32
    }

    fn get(&self, x: i32, y: i32) -> u32 {
        if !(0..WIDTH as i32).contains(&x) || !(0..HEIGHT as i32).contains(&y) {
            return 0;
        }
        let w = self.get_word(x, y);
        if self.regs[reg::ZST_STENCIL as usize] != 0 {
            return w >> 24;
        }
        let pp1 = self.reg(reg::PP1FILLMODE);
        if rgb36(pp1) && read_buffer(pp1) != READ_OVERLAY {
            return w & 0xFF_FFFF;
        }
        // A colour-index window's B buffer: the word's high half.
        if ci_pixtype(pp1) && read_buffer(pp1) == READ_B {
            return (w >> 12) & 0xFFF;
        }
        match (read_buffer(pp1), Pair::of(pp1)) {
            (r @ (0 | READ_B), Some(pair)) => pair.unpack(w, r == READ_B),
            _ => w,
        }
    }

    /// Block pixel `(col, row)` in framebuffer coordinates.
    fn block_px(&self, b: &Block, col: i32, row: i32) -> (i32, i32) {
        self.to_fb(b.xs + col * b.dx(), b.ys + row * b.dy())
    }

    pub(super) fn current_block(&self) -> Block {
        let s = self.reg(reg::BLOCKXYSTARTI);
        let e = self.reg(reg::BLOCKXYENDI);
        // Colour index modes: the index, from the fill colour register for
        // fast fills and from the red iterator (12 fraction bits) otherwise.
        // RGB modes: three 12-bit components for fast fills, a packed
        // 8-8-8 colour otherwise.
        let rgb = self.rgb_mode();
        let fast = self.reg(reg::FILLMODE) & FILL_FAST != 0;
        let color = match (rgb, fast) {
            (false, true) => self.reg(reg::FILL_COLOR_R),
            (false, false) => (self.reg(reg::RED) >> 12) & 0xFFF,
            (true, true) => pack_rgb(
                self.reg(reg::FILL_COLOR_R) >> 4,
                self.reg(reg::FILL_COLOR_G) >> 4,
                self.reg(reg::FILL_COLOR_B) >> 4,
            ) | ((self.reg(reg::FILL_COLOR_B + 1) >> 4) & 0xFF) << 24,
            (true, false) => self.reg(reg::PACKEDCOLOR) & 0xFF_FFFF,
        };
        Block { xs: signed16(s >> 16), ys: signed16(s), xe: signed16(e >> 16), ye: signed16(e), color }
    }

    /// Run the primitive in the IR.
    fn execute(&mut self) -> bool {
        self.stats.prims[(self.reg(reg::IR) & 0xF) as usize] += 1;
        match self.reg(reg::IR) & 0xF {
            OP_BLOCK => {}
            OP_LINE => return self.line(),
            OP_POINT => return self.point(),
            OP_AREA_LTOR => return self.triangle(true),
            OP_AREA_RTOL => return self.triangle(false),
            OP_GL_LINE => return self.gl_line(),
            _ => return false,
        }
        let fm = self.reg(reg::FILLMODE);
        if !self.fillmodes_seen().contains(&fm) && self.fillmodes_n < 32 {
            self.fillmodes[self.fillmodes_n] = fm;
            self.fillmodes_n += 1;
        }
        let b = self.current_block();
        // A new block ends whatever the last one was doing; a write transfer
        // in particular is never disarmed explicitly.
        self.stipple.set(None);
        self.xfer.set(None);
        let kind = (fm >> 22) & 7;
        if fm & FILL_FAST != 0 {
            self.stats.fast_fills += 1;
            self.fill(&b);
            return true;
        }
        self.stats.blocks[kind as usize] += 1;
        match kind {
            block::NORMAL if fm & FILL_CHAR_STIPPLE != 0 => {
                // Character block: the char data that follows stipples it.
                let opaque = fm & FILL_CHAR_STIPPLE_OPAQUE != 0;
                self.stipple.set(Some(Stipple { block: b, col: 0, row: 0, opaque }));
                false
            }
            block::PIO_READ | block::PIO_WRITE | block::DMA_READ | block::DMA_WRITE => {
                let read = kind == block::PIO_READ || kind == block::DMA_READ;
                self.arm_transfer(b, read, kind == block::PIO_READ);
                false
            }
            _ => {
                // Block type 0 (and 1 without char stipple): a fill in the
                // iterated colour. The kernel's boot gradient draws a block
                // per line this way; char data never follows one.
                self.fill(&b);
                true
            }
        }
    }

    /// The primitive in the IR as the registers describe it, for the trace.
    pub fn describe_ir(&self) -> String {
        let ir = self.reg(reg::IR);
        let fm = self.reg(reg::FILLMODE);
        let pp1 = self.reg(reg::PP1FILLMODE);
        let xy = |v: u32| format!("({}, {})", signed16(v >> 16), signed16(v));
        let target = format!(
            "{}{} mask={:#x} pp1={pp1:#x}{} win=(x {}, y {}){}",
            if self.rgb_mode() { "RGB" } else { "CI" },
            if self.draws_overlay() { " overlay" } else { "" },
            self.reg(reg::COLORMASKLSBSA),
            if pp1 & PP1_LOGIC_OP_ENABLE != 0 { format!(" lop={:#x}", (pp1 >> 26) & 0xF) } else { String::new() },
            signed16(self.reg(reg::XYWIN)),
            signed16(self.reg(reg::XYWIN) >> 16),
            if self.reg(reg::CONFIG) & CONFIG_YFLIP != 0 { " yflip" } else { "" },
        );
        match ir & 0xF {
            OP_BLOCK => {
                let b = self.current_block();
                let kind = if fm & FILL_FAST != 0 {
                    "fast fill".to_string()
                } else {
                    match (fm >> 22) & 7 {
                        block::NORMAL if fm & FILL_CHAR_STIPPLE != 0 => "char block".into(),
                        block::PIO_READ => format!("PIO read {}", xfer_desc(self)),
                        block::PIO_WRITE => format!("PIO write {}", xfer_desc(self)),
                        block::DMA_READ => format!("DMA read {}", xfer_desc(self)),
                        block::DMA_WRITE => format!("DMA write {}", xfer_desc(self)),
                        k => format!("fill (block type {k})"),
                    }
                };
                format!("BLOCK ({}, {})-({}, {}) {kind} color={:#x} fm={fm:#x} {target}", b.xs, b.ys, b.xe, b.ye, b.color)
            }
            OP_LINE => format!(
                "LINE {}-{} color={:#x} fm={fm:#x}{}{} {target}",
                xy(self.reg(reg::LINE_START)),
                xy(self.reg(reg::LINE_END)),
                self.current_block().color,
                if fm & FILL_LINE_STIPPLE != 0 { format!(" stipple={:#010x}", self.reg(reg::LINE_STIPPLE)) } else { String::new() },
                if fm & FILL_LINE_SKIP_LAST != 0 { " skip-last" } else { "" },
            ),
            OP_POINT => format!("POINT {} color={:#x} {target}", xy(self.reg(reg::LINE_START)), self.current_block().color),
            op @ (OP_AREA_LTOR | OP_AREA_RTOL) => {
                let pos = |n: u32| f32::from_bits(self.reg(n)) - 49151.5;
                format!("TRIANGLE {} ymax {} ymid {} ymin {} x0 {} {target}",
                    if op == OP_AREA_LTOR { "left to right" } else { "right to left" },
                    pos(0x003), pos(0x004), pos(0x005), pos(0x000))
            }
            OP_GL_LINE => {
                let pos = |n: u32| f32::from_bits(self.reg(n)) - 49151.5;
                format!("GL LINE ({}, {})-({}, {}) config={:#x} {target}",
                    pos(0x00C), pos(0x00D), pos(0x00E), pos(0x00F), self.reg(reg::GLINECONFIG))
            }
            op => format!("IR {ir:#x} (opcode {op:#x} not modelled) fm={fm:#x} {target}"),
        }
    }

    /// A point at the line start register, in the current colour.
    fn point(&mut self) -> bool {
        #[cfg(feature = "wgpu")]
        if let Some(g) = self.gpu.get() {
            g.point(self);
            return true;
        }
        let s = self.reg(reg::LINE_START);
        let color = self.current_block().color;
        let (fx, fy) = self.to_fb(signed16(s >> 16), signed16(s));
        self.put(fx, fy, color);
        true
    }

    /// A line from the start to the end point, both included unless the fill
    /// mode skips the last, in the current colour; with line stipple on,
    /// pixel `k` is drawn only where bit `31 - k % 32` of the pattern is set.
    fn line(&mut self) -> bool {
        #[cfg(feature = "wgpu")]
        if let Some(g) = self.gpu.get() {
            g.line(self);
            return true;
        }
        #[cfg(feature = "gr4-jit")]
        if super::rss_jit::line(self) {
            return true;
        }
        let s = self.reg(reg::LINE_START);
        let e = self.reg(reg::LINE_END);
        let (mut x, mut y) = (signed16(s >> 16), signed16(s));
        let (x1, y1) = (signed16(e >> 16), signed16(e));
        let color = self.current_block().color;
        let fm = self.reg(reg::FILLMODE);
        let stipple = (fm & FILL_LINE_STIPPLE != 0).then(|| self.reg(reg::LINE_STIPPLE));
        let background = (stipple.is_some() && fm & FILL_LINE_STIPPLE_OPAQUE != 0).then(|| self.background());
        let (dx, dy) = ((x1 - x).abs(), -(y1 - y).abs());
        let (sx, sy) = (if x < x1 { 1 } else { -1 }, if y < y1 { 1 } else { -1 });
        let mut err = dx + dy;
        let mut k = 0u32;
        let skip_last = fm & FILL_LINE_SKIP_LAST != 0;
        loop {
            if skip_last && x == x1 && y == y1 {
                break;
            }
            let lit = stipple.map_or(true, |p| p & (1 << (31 - k % 32)) != 0);
            if let Some(c) = if lit { Some(color) } else { background } {
                let (fx, fy) = self.to_fb(x, y);
                self.put(fx, fy, c);
            }
            if x == x1 && y == y1 {
                break;
            }
            let e2 = 2 * err;
            if e2 >= dy {
                err += dy;
                x += sx;
            }
            if e2 <= dx {
                err += dx;
                y += sy;
            }
            k += 1;
        }
        true
    }

    /// The background colour, in the same form as the drawing colour: packed
    /// RGB in RGB modes (from three 12-bit components, like the fast-fill
    /// colour), a colour index otherwise.
    pub(super) fn background(&self) -> u32 {
        let bg = self.reg(reg::BG_COLOR);
        if self.rgb_mode() {
            let blue = self.reg(reg::BG_COLOR_BLUE) & 0xFFF;
            pack_rgb((bg & 0xFFF) >> 4, ((bg >> 12) & 0xFFF) >> 4, blue >> 4)
        } else {
            bg & 0xFFF
        }
    }

    /// A triangle from the area registers, as SGI's diagnostic triangle
    /// setup (_mg0_FillTriangle) loads them: vertices sorted top (max y),
    /// middle, bottom (min y); positions as floats biased by 49151.5
    /// (window coordinates, y up); edge slopes dx per unit of y going down,
    /// s.24 fixed point in hi/lo pairs:
    ///   tri_x0/x1   major / upper minor edge x at y = floor(ymax)
    ///   tri_x2      lower minor edge x at y = floor(ymid)
    ///   tri_ymax, tri_ymid, tri_ymin
    ///   tri_dxdy0/1/2  major, upper minor, lower minor slopes
    /// Colours: 12.12 fixed (1.0 = 0xFFF000), the value at the first pixel
    /// of the first span (x = ceil(x0) left to right, floor(x0) right to
    /// left; y = floor(ymax)), dx per pixel along the span (negated right to
    /// left) and de per scanline down the major edge, corrected for the
    /// edge's integer step (de = dc/dy + trunc(dxdy0) * dx, less dx when the
    /// span direction and the slope's sign disagree).
    ///
    /// Pixels are sampled at their centres with OpenGL's half-open rule
    /// (bottom and left edges in). The real RE4's edge and tie rules are
    /// not known; this is the GL rule.
    fn triangle(&mut self, ltor: bool) -> bool {
        let Some(t) = self.tri_setup(ltor) else { return true };
        #[cfg(feature = "wgpu")]
        if let Some(g) = self.gpu.get() {
            g.triangle(self, &t);
            return true;
        }
        #[cfg(feature = "gr4-jit")]
        if super::rss_jit::triangle(self, &t) {
            return true;
        }
        let smp = (t.tex != 0).then(|| self.te.sampler(&self.regs));
        let fogp = (t.fog != 0).then(|| self.fog_params());
        for j in t.j0..t.j1 {
            if self.own_mask != 0 && !self.owns_row(self.to_fb(0, j).1) {
                continue;
            }
            let dj = t.yref_i.wrapping_sub(j);
            let major = edge_bound(t.edges[0], j);
            let minor = edge_bound(t.edges[if j >= t.jmid { 1 } else { 2 }], j);
            let (i0, i1) = if t.ltor != 0 { (major, minor) } else { (minor, major) };
            // Polygon stipple: 32 rows in the device space, window y mod 32,
            // the most significant bit at window x mod 32 = 0.
            let stip_row = (t.stipple != 0).then(|| self.device.get(POLY_STIPPLE_RAM + (j & 31) as u32));
            // Plane values stepped across the row instead of multiplied
            // per pixel: wrapping adds, so the values are fixed::at's.
            let di0 = i0.wrapping_sub(t.xs_i);
            let mut acc_c = t.cplanes.map(|p| fixed::at(p, di0, dj));
            let mut acc_t = t.tp.map(|p| fixed::at64(p, di0, dj));
            let mut acc_z = fixed::zat(t.zp, di0, dj);
            for i in i0..i1 {
                let stippled = stip_row.is_some_and(|row| (row >> (31 - (i & 31))) & 1 == 0);
                if !stippled {
                    let mut rgba = acc_c;
                    if let Some(smp) = &smp {
                        rgba = self.textured(acc_t, t.tp.map(|p| [p[1], p[2]]), smp, rgba);
                    }
                    if let Some(fp) = fogp {
                        rgba = self.fogged(rgba, acc_z.wrapping_add(t.zp[1].wrapping_mul(fog_pair_offset(i) as i64)), fp);
                    }
                    self.gl_fragment(i, j, rgba, acc_z);
                }
                acc_c = std::array::from_fn(|k| acc_c[k].wrapping_add(t.cplanes[k][1]));
                acc_t = std::array::from_fn(|k| acc_t[k].wrapping_add(t.tp[k][1]));
                acc_z = acc_z.wrapping_add(t.zp[1]);
            }
        }
        true
    }

    /// A triangle's per-primitive setup (see `triangle`): its edges, the
    /// planes of everything it interpolates, and the rows it covers. None
    /// when it draws nothing.
    pub(super) fn tri_setup(&mut self, ltor: bool) -> Option<TriSetup> {
        let pos = |r: &Self, n: u32| f32::from_bits(r.reg(n)) as f64 - 49151.5;
        let slope = |r: &Self, n: u32| ((r.reg(n) as u64) << 32 | r.reg(n + 1) as u64) as i64 as f64 / (1u64 << 24) as f64;
        let (x0, x1, x2) = (pos(self, 0x000), pos(self, 0x001), pos(self, 0x002));
        let (ymax, ymid, ymin) = (pos(self, 0x003), pos(self, 0x004), pos(self, 0x005));
        let (s0, s1, s2) = (slope(self, 0x006), slope(self, 0x008), slope(self, 0x00A));
        if !(ymax > ymin) || ![x0, x1, x2, ymax, ymid, ymin, s0, s1, s2].iter().all(|v| v.is_finite()) {
            return None;
        }
        let (yref, yref2) = (ymax.floor(), ymid.floor());
        // Colour planes c(x, y) = c0 + dx * (x - xs) + dy * (yref - y).
        let xs = if ltor { x0.ceil() } else { x0.floor() };
        let n1 = s0.trunc();
        let fix = |v: u32| v as i32 as f64 / 0xFF_F000 as f64;
        let plane = |r: &Self, c: u32, de: u32, dx: u32| -> [f64; 3] {
            let dx_reg = fix(r.reg(dx));
            let dx = if ltor { dx_reg } else { -dx_reg };
            let mut de = fix(r.reg(de));
            if ltor ^ (s0 >= 0.0) {
                de += dx_reg;
            }
            [fix(r.reg(c)), dx, de - n1 * dx]
        };
        let planes = [
            plane(self, 0x05C, 0x060, 0x061),
            plane(self, 0x05D, 0x062, 0x063),
            plane(self, 0x05E, 0x064, 0x065),
            plane(self, 0x05F, 0x066, 0x067),
        ];
        // Z: 64-bit hi/lo registers, value * 0x1000, the same rule.
        let fix64 = |r: &Self, n: u32| ((r.reg(n) as u64) << 32 | r.reg(n + 1) as u64) as i64 as f64 / 4096.0;
        let zplane = {
            let dzx_reg = fix64(self, 0x06A);
            let dzx = if ltor { dzx_reg } else { -dzx_reg };
            let mut dze = fix64(self, 0x06C);
            if ltor ^ (s0 >= 0.0) {
                dze += dzx_reg;
            }
            [fix64(self, 0x068), dzx, dze - n1 * dzx]
        };
        // Texture: S/W, T/W and 1/W, the same plane rule at 2^32 (te1.rs).
        let texture = self.reg(te_reg::TEXMODE1) & TEXMODE1_ENABLE != 0;
        let fixt = |r: &Self, n: u32| ((r.reg(n) as u64) << 32 | r.reg(n + 1) as u64) as i64 as f64 / ITER_ONE;
        let tplane = |r: &Self, c: u32, de: u32, dx: u32| -> [f64; 3] {
            let dx_reg = fixt(r, dx);
            let dx = if ltor { dx_reg } else { -dx_reg };
            let mut de = fixt(r, de);
            if ltor ^ (s0 >= 0.0) {
                de += dx_reg;
            }
            [fixt(r, c), dx, de - n1 * dx]
        };
        let tplanes = [
            tplane(self, te_reg::SW, te_reg::DSWE, te_reg::DSWX),
            tplane(self, te_reg::TW, te_reg::DTWE, te_reg::DTWX),
            tplane(self, te_reg::WI, te_reg::DWIE, te_reg::DWIX),
        ];
        if texture {
            if let Some((want, have)) = self.te.stale(&self.regs) {
                self.stale_events += 1;
                self.stale_last = [want, have];
            }
        }
        let fog = self.reg(reg::FOG_ON) != 0;
        // The edges in integers: positions s.8, the slopes as their
        // registers hold them (s.24).
        let sreg = |r: &Self, n: u32| ((r.reg(n) as u64) << 32 | r.reg(n + 1) as u64) as i64;
        let (yref_i, yref2_i) = (pos_fixed(ymax) >> 8, pos_fixed(ymid) >> 8);
        let edges = [
            edge_coeffs(pos_fixed(x0), sreg(self, 0x006), yref_i),
            edge_coeffs(pos_fixed(x1), sreg(self, 0x008), yref_i),
            edge_coeffs(pos_fixed(x2), sreg(self, 0x00A), yref2_i),
        ];
        Some(TriSetup {
            x0,
            x1,
            x2,
            ymid,
            yref,
            yref2,
            s0,
            s1,
            s2,
            xs,
            cplanes: planes.map(|p| fixed::plane(p, fixed::colour)),
            xs_i: xs as i32,
            yref_i: yref as i32,
            zp: fixed::zplane(zplane),
            tp: tplanes.map(fixed::iter_plane),
            j0: first_centre(pos_fixed(ymin)),
            j1: first_centre(pos_fixed(ymax)),
            edges,
            jmid: first_centre(pos_fixed(ymid)),
            ltor: ltor as u32,
            tex: texture as u32,
            fog: fog as u32,
            stipple: (self.reg(reg::FILLMODE) & FILL_POLY_STIPPLE != 0) as u32,
        })
    }

    /// A fragment's colour textured, in integers: S/W, T/W, 1/W (`v`, at
    /// 2^32) and their steps across x and down y (`d`: d/dx and d/(-y));
    /// the reciprocal unit divides out W (`fixed::recip`), the level of
    /// detail comes from the footprint in level-0 texels
    /// (`fixed::lod_q8`), the texel through the texture environment. No
    /// texturing where 1/W is not positive.
    fn textured(&self, v: [i64; 3], d: [[i64; 2]; 3], smp: &Sampler, rgba: [i32; 4]) -> [i32; 4] {
        let [sw, tw, wi] = v;
        if wi <= 0 {
            return rgba;
        }
        let (y, n) = fixed::recip(wi);
        let (s, t) = (fixed::persp(sw, y, n), fixed::persp(tw, y, n));
        // d(a/w) = (da' - a dw') / w for a' = a/w, w' = 1/w; y runs down
        // the planes' second step.
        let dx = |q: [i64; 2], c: i64| q[0].wrapping_sub(fixed::scale31(c, d[2][0]));
        let dy = |q: [i64; 2], c: i64| fixed::scale31(c, d[2][1]).wrapping_sub(q[1]);
        let lambda = fixed::lod_q8(
            fixed::deriv(dx(d[0], s), y, n, smp.ls),
            fixed::deriv(dx(d[1], t), y, n, smp.lt),
            fixed::deriv(dy(d[0], s), y, n, smp.ls),
            fixed::deriv(dy(d[1], t), y, n, smp.lt),
        );
        let mode1 = smp.mode1;
        let mut texel = smp.sample(&self.te, s, t, lambda);
        if mode1 & te1::TEXMODE1_LUT != 0 {
            texel = te1::tex_lut(mode1, &self.tex_lut, texel);
        }
        tex_env(mode1, smp.env_rg, smp.env_b, rgba, texel)
    }

    /// The fog registers a primitive's fragments share, read once:
    /// (FOG_IDX_K, FOG_IDX_B, the fog colour's components).
    fn fog_params(&self) -> (u32, u32, [i32; 3]) {
        let (rg, b) = (self.reg(reg::FOG_RG), self.reg(reg::FOG_B));
        (
            self.reg(reg::FOG_IDX_K),
            self.reg(reg::FOG_IDX_B),
            [fixed::field12(rg), fixed::field12(rg >> 12), fixed::field12(b)],
        )
    }

    /// Fog applied to a fragment whose fog depth (`fog_pair_offset`) is
    /// the z.12 `z`: the factor from the table (`fog_factor`) toward the fog
    /// colour (FOG_RG / FOG_B), alpha kept. `params` is `fog_params()`.
    fn fogged(&self, rgba: [i32; 4], z: i64, params: (u32, u32, [i32; 3])) -> [i32; 4] {
        use fixed::{mul, ONE};
        let (k, b, fc) = params;
        let d = fixed::zbuf(z) as u32;
        let f = fog_factor(d, k, b, |w| self.reg(reg::FOG_LUT + w));
        [0, 1, 2, 3].map(|k| if k < 3 { mul(f, rgba[k]).wrapping_add(mul(ONE - f, fc[k])) } else { rgba[3] })
    }

    /// A GL line (our GE11 HLE, IR `OP_GL_LINE`): from gline_xstartf/ystartf
    /// to gline_xendf/yendf (biased floats, as the triangle positions);
    /// colours (red..alpha) and Z (z_hi/low) at the start, their steps per
    /// pixel along the major axis in dre/dge/dbe/dae and dze. Pixels whose
    /// far edge along the major axis lies in (start, end] in the direction
    /// of travel (`gl_line_setup`; OpenGL's diamond exit near the pixel
    /// centres, as a real High IMPACT draws), `glineconfig` + 1
    /// pixels wide across the major axis. With line stipple (fill mode bit
    /// 5), lspat holds the 16-bit pattern, first bit in bit 15, and lscrl
    /// the repeat count less one; the position carries on until lscrl is
    /// written again.
    fn gl_line(&mut self) -> bool {
        let Some(l) = self.gl_line_setup() else { return true };
        #[cfg(feature = "wgpu")]
        if let Some(g) = self.gpu.get() {
            let pos = self.gl_line_stipple_pos;
            g.gl_line(self, &l, pos);
            // The stipple counts every step of a stippled line.
            if l.stipple != 0 {
                self.gl_line_stipple_pos = pos.wrapping_add(l.p1.wrapping_sub(l.p0).wrapping_mul(l.dir) as u32);
            }
            return true;
        }
        #[cfg(feature = "gr4-jit")]
        if super::rss_jit::gl_line(self, &l) {
            return true;
        }
        let smp = (l.tex != 0).then(|| self.te.sampler(&self.regs));
        let fogp = (l.fog != 0).then(|| self.fog_params());
        let mut p = l.p0;
        // Pixels along the line since the first (colour and fog steps).
        let mut k = 0i32;
        while p != l.p1 {
            let draw = l.stipple == 0 || {
                let bit = (self.gl_line_stipple_pos / l.repeat) % 16;
                self.gl_line_stipple_pos = self.gl_line_stipple_pos.wrapping_add(1);
                (l.pattern >> (15 - bit)) & 1 != 0
            };
            if draw {
                let q0 = gl_line_q0(l.qk, l.qs, p);
                let mut rgba = [0, 1, 2, 3].map(|c| l.cbase[c].wrapping_add(l.cstep[c].wrapping_mul(k)));
                if let Some(smp) = &smp {
                    // Steps along the line, none across it.
                    let v = [0, 1, 2].map(|c| l.tbase[c].wrapping_add(l.tstep[c].wrapping_mul(k as i64)));
                    rgba = self.textured(v, l.tstep.map(|d| [d, 0]), smp, rgba);
                }
                if let Some(fp) = fogp {
                    let kf = k.wrapping_add(fog_pair_offset(p).wrapping_mul(l.dir)) as i64;
                    rgba = self.fogged(rgba, l.zbase.wrapping_add(l.zstep.wrapping_mul(kf)), fp);
                }
                for q in q0..q0.wrapping_add(l.width) {
                    let (wx, wy) = if l.xmajor != 0 { (p, q) } else { (q, p) };
                    self.gl_fragment(wx, wy, rgba, l.zbase.wrapping_add(l.zstep.wrapping_mul(k as i64)));
                }
            }
            p = p.wrapping_add(l.dir);
            k = k.wrapping_add(1);
        }
        true
    }

    /// A GL line's per-primitive setup (see `gl_line`). None when it draws
    /// nothing.
    pub(super) fn gl_line_setup(&self) -> Option<GlLineSetup> {
        let pos = |r: &Self, n: u32| f32::from_bits(r.reg(n)) as f64 - 49151.5;
        let (x0, y0, x1, y1) = (pos(self, 0x00C), pos(self, 0x00D), pos(self, 0x00E), pos(self, 0x00F));
        if ![x0, y0, x1, y1].iter().all(|v| v.is_finite()) {
            return None;
        }
        let fix = |r: &Self, n: u32| r.reg(n) as i32 as f64 / 0xFF_F000 as f64;
        let fix64 = |r: &Self, n: u32| ((r.reg(n) as u64) << 32 | r.reg(n + 1) as u64) as i64 as f64 / 4096.0;
        // Texture along the line: S/W, T/W, Q/W at the start, steps per
        // pixel in the edge step registers.
        let fix64t = |r: &Self, n: u32| ((r.reg(n) as u64) << 32 | r.reg(n + 1) as u64) as i64 as f64 / ITER_ONE;
        let q = |c: u32, d: u32| [fix64t(self, c), fix64t(self, d)];
        let tq = [q(te_reg::SW, te_reg::DSWE), q(te_reg::TW, te_reg::DTWE), q(te_reg::WI, te_reg::DWIE)];
        let xmajor = (x1 - x0).abs() >= (y1 - y0).abs();
        let (a0, a1, b0, b1) = if xmajor { (x0, x1, y0, y1) } else { (y0, y1, x0, x1) };
        if a0 == a1 {
            return None;
        }
        let dir = if a1 > a0 { 1 } else { -1 };
        let width = (self.reg(reg::GLINECONFIG) & 0xFF) as i64 + 1;
        // First and one-past-last pixel along the major axis, by OpenGL's
        // diamond exit, as a real High IMPACT draws: a pixel is drawn when
        // the line leaves its diamond within (a0, a1]. The diamond's far
        // corner along the line, at the line's distance d from the pixel's
        // centre across it, is d short of the pixel's far edge (x + 1
        // going right, x going left). A wide line is judged by its spine:
        // even widths sit half a pixel off the centres. d is taken at each
        // end.
        let off = |b: f64| {
            let b = if width % 2 == 0 { b + 0.5 } else { b };
            ((b - b.floor()) - 0.5).abs()
        };
        let (d0, d1) = (off(b0), off(b1));
        let (p0, p1) = if dir > 0 {
            let s = a0.floor();
            let e = a1.floor();
            (if a0 < s + 1.0 - d0 { s } else { s + 1.0 }, if e + 1.0 - d1 <= a1 { e + 1.0 } else { e })
        } else {
            let s = a0.ceil() - 1.0;
            let e = a1.floor();
            (if a0 > s + d0 { s } else { s - 1.0 }, if e + d1 >= a1 { e - 1.0 } else { e })
        };
        let (p0, p1) = (p0 as i32, p1 as i32);
        if (p1 - p0) * dir <= 0 {
            return None;
        }
        // Colours and depth at the first pixel's centre, t0 along the line
        // (before the start when that centre is: the board extrapolates,
        // and the colour clamps); each pixel after it is one further.
        let t0 = ((p0 as f64 + 0.5) - a0) * dir as f64;
        let zfix = |v: f64| (v * (1u64 << fixed::Z_FRAC) as f64).round() as i64;
        let c0 = [fix(self, 0x05C), fix(self, 0x05D), fix(self, 0x05E), fix(self, 0x05F)];
        let dc = [fix(self, 0x060), fix(self, 0x062), fix(self, 0x064), fix(self, 0x066)];
        // The minor position as a DDA at 2^-32 from the s.8 positions, the
        // slope rounded to 2^-24: at major pixel p it is b0 + slope (p +
        // 0.5 - a0), and the first minor pixel the floor of that less half
        // the width plus a half.
        let slope = (b1 - b0) / (a1 - a0);
        let sl = (slope * (1u64 << 24) as f64).round() as i64;
        let (a0f, b0f) = (pos_fixed(a0), pos_fixed(b0));
        let qk = b0f.wrapping_shl(24).wrapping_add(sl.wrapping_mul(128i64.wrapping_sub(a0f))).wrapping_sub((width - 1).wrapping_shl(31));
        Some(GlLineSetup {
            qk,
            qs: sl.wrapping_mul(256),
            cbase: [0, 1, 2, 3].map(|k| fixed::colour(c0[k] + dc[k] * t0)),
            cstep: dc.map(fixed::colour),
            zbase: zfix(fix64(self, 0x068) + fix64(self, 0x06C) * t0),
            zstep: zfix(fix64(self, 0x06C)),
            tbase: tq.map(|q| fixed::iter(q[0] + q[1] * t0)),
            tstep: tq.map(|q| fixed::iter(q[1])),
            a0,
            b0,
            slope: (b1 - b0) / (a1 - a0),
            width: (self.reg(reg::GLINECONFIG) & 0xFF) as i32 + 1,
            dir,
            p0,
            p1,
            xmajor: xmajor as u32,
            pattern: self.reg(reg::LINE_STIPPLE) & 0xFFFF,
            repeat: (self.reg(reg::LSCRL) & 0xFF) + 1,
            tex: (self.reg(te_reg::TEXMODE1) & TEXMODE1_ENABLE != 0) as u32,
            fog: (self.reg(reg::FOG_ON) != 0) as u32,
            stipple: (self.reg(reg::FILLMODE) & FILL_LINE_STIPPLE != 0) as u32,
        })
    }

    /// One GL fragment at window (wx, wy): the per-fragment pipeline our
    /// GE11 HLE programs (layouts provisional, see GL_RASTER_STATE): screen
    /// masks, alpha test, stencil test, depth test, stencil update, then
    /// blending or the logic op, and the colour write masks. `rgba` is
    /// 12.16 (red alone is the index in colour-index windows), `z` window
    /// depth in z.12 (`fixed::zbuf` rounds it to the buffer's 24 bits).
    fn gl_fragment(&mut self, wx: i32, wy: i32, rgba: [i32; 4], z: i64) {
        let (fx, fy) = self.to_fb(wx, wy);
        if draw_buffer(self.reg(reg::PP1FILLMODE)) == DRAW_CID || !self.visible(fx, fy) {
            return;
        }
        let rgba = rgba.map(fixed::clamp);
        let af = self.reg(reg::AFUNCMODE);
        if af & TEST_ENABLE != 0 && !compare(af & 7, rgba[3] as f64, (((af >> 4) & 0xFFF) << 16) as f64) {
            return;
        }
        let (ux, uy) = (fx as u32, fy as u32);
        if !self.depth_stencil(ux, uy, z) {
            return;
        }
        let pp1 = self.reg(reg::PP1FILLMODE);
        let b = self.target();
        self.fragment_color(b, ux, uy, rgba, pp1, draws_b(draw_buffer(pp1)));
        if draws_a_and_b(draw_buffer(pp1)) && !rgb12_pair(pp1) && !ci_pixtype(pp1) {
            if let Some(p) = self.second_buffer() {
                let b2 = Buffer::new(p, Kind::Wide, self.reg(reg::DRBSIZE));
                if b2 != b {
                    self.fragment_color(b2, ux, uy, rgba, pp1, true);
                }
            }
        }
    }

    /// The stencil and depth tests at framebuffer `(ux, uy)` for a
    /// fragment at window depth `z` (z.12), updating the ZST buffer as
    /// the stencil ops and the depth write mask say: whether the fragment
    /// passes. True with both tests off.
    fn depth_stencil(&mut self, ux: u32, uy: u32, z: i64) -> bool {
        let st = self.reg(reg::STENCILMODE);
        let zm = self.reg(reg::ZMODE);
        let (sten, ztest) = (st & TEST_ENABLE != 0, zm & ZMODE_TEST != 0);
        let zbuf = Buffer::new(ZST_PAGE, Kind::Wide, self.reg(reg::DRBSIZE));
        if sten || ztest {
            let zst = self.mem.get(&zbuf, ux, uy);
            let s_old = ((zst >> 24) & 0xFF) as u32;
            let masks = self.reg(reg::STENCILMASK);
            let (cmask, wmask) = (masks & 0xFF, (masks >> 8) & 0xFF);
            let sref = (st >> 16) & 0xFF;
            let z = fixed::zbuf(z);
            let zold = zst & 0xFF_FFFF;
            let spass = !sten || compare(st & 7, (sref & cmask) as f64, (s_old & cmask) as f64);
            let zpass = spass && (!ztest || compare(zm & 7, z as f64, zold as f64));
            let mut new = zst;
            if sten {
                let op = if !spass { (st >> 4) & 7 } else if !zpass { (st >> 8) & 7 } else { (st >> 12) & 7 };
                let s_new = match op {
                    1 => 0,
                    2 => sref,
                    3 => (s_old + 1).min(0xFF),
                    4 => s_old.saturating_sub(1),
                    5 => !s_old & 0xFF,
                    _ => s_old,
                };
                let s = (s_old & !wmask) | (s_new & wmask);
                new = (new & !(0xFF << 24)) | (s as u64) << 24;
            }
            if zpass && ztest {
                let m = ((zm >> 4) & 0xFF_FFFF) as u64;
                new = (new & !m) | (z & m);
            }
            if new != zst {
                self.mem.put(&zbuf, ux, uy, new);
            }
            return zpass;
        }
        true
    }

    /// A fragment's colour (12.16, clamped) blended or not, shifted down
    /// to the pixel, and written.
    fn fragment_color(&mut self, b: Buffer, ux: u32, uy: u32, rgba: [i32; 4], pp1: u32, back: bool) {
        use fixed::{mul, ONE};
        let dst = self.mem.get(&b, ux, uy) as u32;
        if b.kind == Kind::Wide && self.deep36() {
            self.fragment_color36(b, ux, uy, rgba, pp1, back);
            return;
        }
        // Pixel pairs: blend with this buffer's half and alpha.
        let dst = match (b.kind, Pair::of(pp1)) {
            (Kind::Wide, Some(pair)) => pair.unpack(dst, back),
            _ => dst,
        };
        // A logic op other than copy replaces blending (OpenGL).
        let logic = pp1 & PP1_LOGIC_OP_ENABLE != 0 && (pp1 >> 26) & 0xF != 3;
        let rgb = self.rgb_mode();
        let src = if rgb {
            let blend = self.reg(reg::BLENDFACTOR);
            let c = if blend & BLEND_ENABLE != 0 && !logic {
                let d = [0, 8, 16, 24].map(|s| (fixed::widen((dst >> s) & 0xFF, 2) << 16) as i32);
                blend_rgba(blend, &self.blend_constant(), &rgba, &d)
            } else {
                rgba
            };
            fixed::to_byte(c[0]) | fixed::to_byte(c[1]) << 8 | fixed::to_byte(c[2]) << 16 | fixed::to_byte(c[3]) << 24
        } else {
            fixed::to_index(rgba[0]) & 0xFFF
        };
        self.put_in(b, ux as i32, uy as i32, src, back);
    }

    /// The constant blend colour (`blend_const`).
    pub(super) fn blend_constant(&self) -> [i32; 4] {
        blend_const(self.reg(reg::BLENDCOLOR_RG), self.reg(reg::BLENDCOLOR_BA))
    }

    /// `fragment_color` into a 12:12:12 buffer: blending reads and the
    /// result keeps all twelve bits a component (no alpha planes: the
    /// destination alpha is 1).
    fn fragment_color36(&mut self, b: Buffer, ux: u32, uy: u32, rgba: [i32; 4], pp1: u32, back: bool) {
        use fixed::{mul, ONE};
        let dst = self.mem.get(&b, ux, uy);
        let logic = pp1 & PP1_LOGIC_OP_ENABLE != 0 && (pp1 >> 26) & 0xF != 3;
        let blend = self.reg(reg::BLENDFACTOR);
        let c = if blend & BLEND_ENABLE != 0 && !logic {
            let d = unpack36(dst).map(|c| (c << 16) as i32);
            let d = [d[0], d[1], d[2], ONE];
            blend_rgba(blend, &self.blend_constant(), &rgba, &d)
        } else {
            rgba
        };
        let v = pack36([0, 1, 2].map(|k| (fixed::clamp(c[k]) >> 16) as u32));
        self.put_in36(b, ux as i32, uy as i32, v, back);
    }

    /// `fill` by row runs when every pixel would store the same plain
    /// value through `put`: no logic op, full plane masks, Wide buffers
    /// (and put's second buffer), the whole block on screen with no clip
    /// or cid test. Anything else returns false and the per-pixel loop
    /// runs. The value and masks are put_in's, read once.
    fn fill_span(&mut self, b: &Block, pp1: u32) -> bool {
        let field = draw_buffer(pp1);
        // A logic op other than copy reads the destination; copy (and no
        // op) store the value under the width mask put_in applies.
        let logic = pp1 & PP1_LOGIC_OP_ENABLE != 0;
        if field == DRAW_CID || (logic && (pp1 >> 26) & 0xF != 3) {
            return false;
        }
        if cid_match(self.reg(reg::PP1WINMODE)) != 0 || self.reg(reg::CLIP_MODE) != 0 {
            return false;
        }
        let buf = self.target();
        if buf.kind != Kind::Wide || Pair::of(pp1).is_some() {
            return false;
        }
        // The stored value and plane masks, per buffer (back selects
        // LSBSA/LSBSB): put_in's for ordinary modes, put_in36's 36-bit
        // ones for deep36. `deep` picks the u64 merge in the span stores.
        let deep = self.deep36();
        let (v, mask_a, mask_b): (u64, u64, u64) = if deep {
            let v = if self.reg(reg::FILLMODE) & FILL_FAST != 0 {
                pack36([0, 1, 2].map(|k| self.reg(reg::FILL_COLOR_R + k) & 0xFFF))
            } else {
                rgb36_from8(b.color)
            };
            let m36 = |back: bool| {
                (self.reg(if back { reg::COLORMASKLSBSB } else { reg::COLORMASKLSBSA }) as u64)
                    | (((self.reg(reg::COLORMASKMSBS) & 0xF) as u64) << 32)
            };
            (v, m36(draws_b(field)), m36(true))
        } else {
            let ci = ci_pixtype(pp1);
            let v0 = if ci { (b.color & 0xFFF) * 0x1001 } else { b.color };
            // put_in's width mask under an enabled copy op (its MAX for
            // pixel type 2, 24 bits otherwise; pair types never reach here).
            let v = if logic && (pp1 >> 8) & 7 != 2 { v0 & 0xFF_FFFF } else { v0 } as u64;
            let mask_of = |lsb: u32| -> u64 {
                if (pp1 >> 8) & 7 == 2 {
                    lsb as u64
                } else if ci {
                    (lsb & 0xFF_FFFF) as u64
                } else {
                    u64::MAX
                }
            };
            (
                v,
                mask_of(if draws_b(field) { self.reg(reg::COLORMASKLSBSB) } else { self.reg(reg::COLORMASKLSBSA) }),
                mask_of(self.reg(reg::COLORMASKLSBSB)),
            )
        };
        // The second buffer put() would also write (back=true there).
        let buf2 = if draws_a_and_b(field) && !(rgb12_pair(pp1) || ci_pixtype(pp1)) {
            match self.second_buffer() {
                Some(p) => {
                    let b2 = Buffer::new(p, Kind::Wide, self.reg(reg::DRBSIZE));
                    (b2 != buf).then_some(b2)
                }
                None => None,
            }
        } else {
            None
        };
        // The whole block on screen: to_fb is monotonic per axis, so the
        // corners bound it.
        let (fx0, fy0) = self.block_px(b, 0, 0);
        let (fx1, fy1) = self.block_px(b, b.cols() - 1, b.rows() - 1);
        if fx0.min(fx1) < 0 || fx0.max(fx1) >= WIDTH as i32 || fy0.min(fy1) < 0 || fy0.max(fy1) >= HEIGHT as i32 {
            return false;
        }
        let tile_w = super::pixmem::TILE_W as i32;
        for row in 0..b.rows() {
            let (x_start, y) = self.block_px(b, 0, row);
            if self.own_mask != 0 && !self.owns_row(y) {
                continue;
            }
            let x_end = self.block_px(b, b.cols() - 1, row).0;
            let mut x = x_start.min(x_end);
            let mut rem = b.cols() as u32;
            while rem > 0 {
                let seg = rem.min((tile_w - x % tile_w) as u32);
                if deep {
                    if mask_a >= WORD_MASK {
                        self.mem.put_span_wide(&buf, x as u32, y as u32, seg, v);
                    } else {
                        self.mem.put_span_wide_merged(&buf, x as u32, y as u32, seg, v, mask_a);
                    }
                } else if mask_a >= 0xFFFF_FFFF {
                    self.mem.put_span_wide(&buf, x as u32, y as u32, seg, v);
                } else {
                    self.mem.put_span_wide_masked(&buf, x as u32, y as u32, seg, v, mask_a);
                }
                if let Some(b2) = &buf2 {
                    if deep {
                        if mask_b >= WORD_MASK {
                            self.mem.put_span_wide(b2, x as u32, y as u32, seg, v);
                        } else {
                            self.mem.put_span_wide_merged(b2, x as u32, y as u32, seg, v, mask_b);
                        }
                    } else if mask_b >= 0xFFFF_FFFF {
                        self.mem.put_span_wide(b2, x as u32, y as u32, seg, v);
                    } else {
                        self.mem.put_span_wide_masked(b2, x as u32, y as u32, seg, v, mask_b);
                    }
                }
                x += seg as i32;
                rem -= seg;
            }
        }
        true
    }

    fn fill(&mut self, b: &Block) {
        #[cfg(feature = "wgpu")]
        if let Some(g) = self.gpu.get() {
            g.fill(self, b);
            return;
        }
        let pp1 = self.reg(reg::PP1FILLMODE);
        // Row runs first: for the plain and masked cases fill_span covers
        // (deep36 included) a memset beats the JIT's per-pixel loop.
        if self.fill_span(b, pp1) {
            return;
        }
        // 12:12:12 fast fills keep the fill colour's twelve bits (b.color
        // has eight).
        if self.deep36() && !self.draws_overlay() && self.reg(reg::FILLMODE) & FILL_FAST != 0 {
            let v = pack36([0, 1, 2].map(|k| self.reg(reg::FILL_COLOR_R + k) & 0xFFF));
            for row in 0..b.rows() {
                for col in 0..b.cols() {
                    let (x, y) = self.block_px(b, col, row);
                    self.put36(x, y, v);
                }
            }
            return;
        }
        #[cfg(feature = "gr4-jit")]
        if super::rss_jit::fill(self, b) {
            return;
        }
        for row in 0..b.rows() {
            if self.own_mask != 0 && !self.owns_row(self.block_px(b, 0, row).1) {
                continue;
            }
            for col in 0..b.cols() {
                let (x, y) = self.block_px(b, col, row);
                self.put(x, y, b.color);
            }
        }
    }

    /// Consume `n` stipple bits (most significant first) into the current
    /// character block: 1 bits take the colour, 0 bits leave the pixel (or
    /// take the background colour when the stipple is opaque). A row ends at
    /// the block's edge, discarding the rest of the chunk.
    fn stipple_bits(&mut self, bits: u64, n: u32) -> bool {
        self.stats.stipple_chunks += 1;
        let Some(mut s) = self.stipple.get() else { return false };
        if s.row >= s.block.rows() {
            return false;
        }
        #[cfg(feature = "wgpu")]
        if let Some(g) = self.gpu.get() {
            g.stipple(self, &mut s, bits, n);
            self.stipple.set(Some(s));
            return true;
        }
        #[cfg(feature = "gr4-jit")]
        if super::rss_jit::stipple(self, &mut s, bits, n) {
            self.stipple.set(Some(s));
            return true;
        }
        let background = s.opaque.then(|| self.background());
        for i in 0..n {
            let c = if bits & (1u64 << (63 - i)) != 0 { Some(s.block.color) } else { background };
            if let Some(c) = c {
                let (x, y) = self.block_px(&s.block, s.col, s.row);
                self.put(x, y, c);
            }
            s.col += 1;
            if s.col >= s.block.cols() {
                s.col = 0;
                s.row += 1;
                break;
            }
        }
        self.stipple.set(Some(s));
        true
    }

    // ---- pixel transfers ----

    fn arm_transfer(&mut self, block: Block, read: bool, pio_read: bool) {
        let mode = self.reg(reg::XFRMODE);
        let begin = (mode >> 8) & 7;
        let mut x = Xfer {
            block,
            read,
            pio_read,
            width: self.reg(reg::XFRSIZE) & 0xFFFF,
            bpp: bytes_per_pixel(mode),
            format: xfer_format(mode),
            begin_skip: begin,
            // Bits 17:14 (traced up to 6, the row padding to a
            // doubleword); 18 keeps a PIO read in the DMA order, 19 and 20
            // enable zoom and decimation, 22 is RGBorder.
            stride_skip: (mode >> 14) & 0xF,
            pio_dma_order: mode & 1 << 18 != 0,
            line: 0,
            line_begin: begin,
            pending: 0,
            skip: begin,
            rd_line: 0,
            rd_pos: 0,
            rd_begin: begin,
            out_lo: 0,
        };
        x.rd_settle();
        self.xfer.set(Some(x));
    }

    /// `Some(read)` while a transfer is armed.
    pub fn transfer_armed(&self) -> Option<bool> {
        if self.te_read[0] != 0 {
            return Some(true);
        }
        self.xfer.as_ref().map(|x| x.read)
    }

    /// Lines and bytes per line of the armed transfer.
    pub fn transfer_shape(&self) -> Option<(u32, u32)> {
        if self.te_read[0] != 0 {
            return Some((self.te_read[2], self.te_read[1] * Te1::read_texel_bytes(self.regs[reg::XFRMODE as usize])));
        }
        self.xfer.as_ref().map(|x| (x.block.rows() as u32, x.line_bytes()))
    }

    fn put_line(&mut self, x: &Xfer, line: u32, bytes: &[u8]) {
        #[cfg(feature = "wgpu")]
        if let Some(g) = self.gpu.get() {
            g.transfer_line(self, x, line, bytes);
            return;
        }
        if self.regs[reg::ZST_STENCIL as usize] != 0 {
            self.put_stencil_line(x, line, bytes);
            return;
        }
        let frag = self.transfer_fragments();
        #[cfg(feature = "gr4-jit")]
        if !frag && super::rss_jit::xfer_line(self, x, line, bytes) {
            self.stats.dma_lines_jit += 1;
            return;
        }
        let bpp = x.bpp as usize;
        for k in 0..(bytes.len() / bpp.max(1)).min(x.width as usize) {
            let (fx, fy) = self.block_px(&x.block, k as i32, line as i32);
            if self.visible(fx, fy) {
                self.stats.dma_px_put += 1;
            } else if self.owns_row(fy) {
                self.stats.dma_px_clipped += 1;
            }
        }
        let alpha = transfer_alpha(x.format);
        if generic_format(x.format) {
            for (k, px) in bytes.chunks(bpp).enumerate().take(x.width as usize) {
                let (fx, fy) = self.block_px(&x.block, k as i32, line as i32);
                let v = fb_pixel(x.format, px);
                if frag {
                    self.put_fragment(fx, fy, v, alpha);
                } else {
                    self.put(fx, fy, v);
                }
            }
            return;
        }
        for (k, px) in bytes.chunks(bpp).enumerate().take(x.width as usize) {
            // Big-endian bytes.
            let v = px.iter().fold(0u64, |a, &b| (a << 8) | b as u64);
            let (fx, fy) = self.block_px(&x.block, k as i32, line as i32);
            if x.format == DEPTH_FORMAT {
                // Depth into the depth buffer, its stencil kept.
                if self.visible(fx, fy) {
                    let zbuf = Buffer::new(ZST_PAGE, Kind::Wide, self.reg(reg::DRBSIZE));
                    let old = self.mem.get(&zbuf, fx as u32, fy as u32);
                    self.mem.put(&zbuf, fx as u32, fy as u32, (old & !0xFF_FFFF) | from_host(x.format, v) as u64);
                }
                continue;
            }
            if frag {
                self.put_fragment(fx, fy, from_host(x.format, v), alpha);
            } else {
                self.put(fx, fy, from_host(x.format, v));
            }
        }
    }

    /// Whether transferred pixels go through the per-fragment stage, as
    /// glDrawPixels' fragments do: with the depth or stencil test on, or
    /// (RGB drawing) the alpha test or blending. Harbingers of Destiny
    /// draws its dialogue layer as a window-sized RGBA image, transparent
    /// outside the box, under glAlphaFunc(GL_GEQUAL, 0.9); written
    /// straight, the transparent pixels covered the 3D scene in black. The
    /// fragments' depth is the raster position's (`reg::XFER_Z`).
    pub(super) fn transfer_fragments(&self) -> bool {
        let pp1 = self.reg(reg::PP1FILLMODE);
        if draw_buffer(pp1) == DRAW_CID || draw_buffer(pp1) & 0x70 == 0x40 {
            return false;
        }
        let zst = self.reg(reg::ZMODE) & ZMODE_TEST != 0 || self.reg(reg::STENCILMODE) & TEST_ENABLE != 0;
        let rgb = self.rgb_mode()
            && (self.reg(reg::AFUNCMODE) & TEST_ENABLE != 0 || self.reg(reg::BLENDFACTOR) & BLEND_ENABLE != 0);
        zst || rgb
    }

    /// Transferred pixel `v` (a framebuffer value) at framebuffer `(fx,
    /// fy)` through the alpha test, the stencil and depth tests at the
    /// raster position's depth, and blending (`fragment_color`), into the
    /// buffer or buffers drawing goes to. Without `alpha` the format has
    /// none and the fragment's alpha is 1, as OpenGL gives it. In colour
    /// index `v` is the index (no alpha test, no blending).
    fn put_fragment(&mut self, fx: i32, fy: i32, v: u32, alpha: bool) {
        if !self.visible(fx, fy) {
            return;
        }
        let rgb = self.rgb_mode();
        let rgba = if rgb {
            let v = if alpha { v } else { v | 0xFF << 24 };
            [0, 8, 16, 24].map(|s| (fixed::widen((v >> s) & 0xFF, 2) << 16) as i32)
        } else {
            [((v & 0xFFF) << 16) as i32, 0, 0, 0]
        };
        let af = self.reg(reg::AFUNCMODE);
        if rgb && af & TEST_ENABLE != 0 && !compare(af & 7, rgba[3] as f64, (((af >> 4) & 0xFFF) << 16) as f64) {
            return;
        }
        let (ux, uy) = (fx as u32, fy as u32);
        if !self.depth_stencil(ux, uy, (self.reg(reg::XFER_Z) as i64) << 4) {
            return;
        }
        let pp1 = self.reg(reg::PP1FILLMODE);
        let b = self.target();
        self.fragment_color(b, ux, uy, rgba, pp1, draws_b(draw_buffer(pp1)));
        if draws_a_and_b(draw_buffer(pp1)) && !rgb12_pair(pp1) && !ci_pixtype(pp1) {
            if let Some(p) = self.second_buffer() {
                let b2 = Buffer::new(p, Kind::Wide, self.reg(reg::DRBSIZE));
                if b2 != b {
                    self.fragment_color(b2, ux, uy, rgba, pp1, true);
                }
            }
        }
    }

    /// Stencil indices (the transfer's low byte a pixel) into the ZST
    /// buffer's top byte, through the stencil write mask.
    fn put_stencil_line(&mut self, x: &Xfer, line: u32, bytes: &[u8]) {
        let zbuf = Buffer::new(ZST_PAGE, Kind::Wide, self.reg(reg::DRBSIZE));
        let wmask = ((self.reg(reg::STENCILMASK) >> 8) & 0xFF) as u64;
        for (k, px) in bytes.chunks(x.bpp as usize).enumerate().take(x.width as usize) {
            let (fx, fy) = self.block_px(&x.block, k as i32, line as i32);
            if self.visible(fx, fy) {
                let s = *px.last().unwrap_or(&0) as u64;
                let old = self.mem.get(&zbuf, fx as u32, fy as u32);
                let new = (old & !(wmask << 24)) | (s & wmask) << 24;
                self.mem.put(&zbuf, fx as u32, fy as u32, new);
            }
        }
    }

    /// The read pixel's components at (fx, fy) widened to 16 bits: a
    /// 12:12:12 visual's twelve bits, else the 8-bit framebuffer value.
    /// A 12:12:12 pixel has no alpha planes (planes 31:24 hold red's and
    /// green's low nibbles), so its alpha reads as full scale, GL's value
    /// for a visual without alpha.
    fn comps16(&self, fx: i32, fy: i32) -> [u16; 4] {
        if rgb36(self.reg(reg::PP1FILLMODE)) && (0..WIDTH as i32).contains(&fx) && (0..HEIGHT as i32).contains(&fy) {
            let u = unpack36(self.mem.get(&self.source(), fx as u32, fy as u32));
            let w = |c: u32| (c << 4 | c >> 8) as u16;
            return [w(u[0]), w(u[1]), w(u[2]), 0xFFFF];
        }
        let px = self.get(fx, fy);
        comps16(px)
    }

    /// Transfer pixel `k` of `line` as the host sees it (big-endian): its
    /// `x.bpp` bytes, written into `out`.
    #[inline(always)]
    fn pixel_bytes(&self, x: &Xfer, line: u32, k: u32, out: &mut [u8; PIXEL_MAX]) {
        let (fx, fy) = self.block_px(&x.block, k as i32, line as i32);
        // PIO reads of RGB(A) come in the reverse of the DMA order: RGBA
        // (RGBorder set) alpha first, ABGR (clear) red first. libGLcore's
        // packed-type reads (__glMgr_PackPixels, one row at a time) unpack
        // them so: its 4-4-4-4 and 8-8-8-8 come out right in both orders.
        // The X server's reads (XGetImage, xfrmode 0x40080) set bit 18 and
        // take the pixel word in the DMA order (traced: colours right).
        if x.pio_read && !x.pio_dma_order && matches!(x.format.0, 7 | 8) {
            let c = self.comps16(fx, fy);
            let order: &[usize] = match x.format.0 {
                8 if x.format.1 & 0x10 == 0 => &[0, 1, 2, 3],
                8 => &[3, 2, 1, 0],
                _ => &[2, 1, 0],
            };
            order.iter().fold(0, |n, &k| n + host_comp(x.format.1, c[k], &mut out[n..]));
            return;
        }
        if generic_format(x.format) {
            host_pixel(x.format, self.comps16(fx, fy), out);
            return;
        }
        // Depth: the ZST word as it is, never a 12-bit pair's half.
        let pp1 = self.reg(reg::PP1FILLMODE);
        let px = if x.format == DEPTH_FORMAT {
            self.get_word(fx, fy)
        } else if rgb36(pp1) && (3..=8).contains(&x.format.0) {
            // No alpha planes: alpha reads full scale (see `comps16`).
            self.get(fx, fy) | 0xFF00_0000
        } else {
            self.get(fx, fy)
        };
        let v = match x.format {
            // 16-bit components from a 12:12:12 pixel: all twelve bits.
            (7, 1) | (8, 1) if rgb36(pp1) && (0..WIDTH as i32).contains(&fx) && (0..HEIGHT as i32).contains(&fy) => {
                let u = unpack36(self.mem.get(&self.source(), fx as u32, fy as u32));
                let c = |k: usize| (u[k] << 4 | u[k] >> 8) as u64;
                if x.format == (7, 1) { c(0) << 32 | c(1) << 16 | c(2) } else { c(0) << 48 | c(1) << 32 | c(2) << 16 | 0xFFFF }
            }
            _ => to_host(x.format, px),
        };
        let n = x.bpp as usize;
        for (i, b) in out[..n].iter_mut().enumerate() {
            *b = (v >> (8 * (n - 1 - i))) as u8;
        }
    }

    fn get_line(&self, x: &Xfer, line: u32) -> Vec<u8> {
        let mut out = Vec::with_capacity((x.width * x.bpp) as usize);
        let mut b = [0u8; PIXEL_MAX];
        for k in 0..x.width {
            let n = if generic_format(x.format) {
                let (fx, fy) = self.block_px(&x.block, k as i32, line as i32);
                host_pixel(x.format, self.comps16(fx, fy), &mut b)
            } else {
                self.pixel_bytes(x, line, k, &mut b);
                x.bpp as usize
            };
            out.extend_from_slice(&b[..n]);
        }
        out
    }

    /// A PIO write doubleword. Each line starts in a fresh doubleword, after
    /// its begin offset; the rest of a line's last doubleword is dropped.
    fn pio_write(&mut self, dw: u64) -> bool {
        let Some(mut x) = self.xfer.take() else { return false };
        self.stats.pio_write_dw += 1;
        let mut changed = false;
        for i in 0..8 {
            if x.line >= x.block.rows() as u32 {
                break;
            }
            if x.skip > 0 {
                x.skip -= 1;
                continue;
            }
            if let Some(b) = self.line_buf.get_mut(x.pending as usize) {
                *b = (dw >> (56 - 8 * i)) as u8;
            }
            x.pending += 1;
            if x.pending == x.line_bytes() {
                let n = (x.pending as usize).min(MAX_LINE_BYTES);
                let bytes = self.line_buf[..n].to_vec();
                self.put_line(&x, x.line, &bytes);
                changed = true;
                x.pending = 0;
                x.line += 1;
                x.line_begin = x.next_begin(x.line_begin);
                x.skip = x.line_begin;
                break;
            }
        }
        self.xfer.set(Some(x));
        changed
    }

    /// The PIO read doubleword at the stream's current position (0 past the
    /// end, or when the transfer is not a PIO read).
    fn pio_doubleword(&self) -> u64 {
        let Some(x) = self.xfer.as_ref() else { return 0 };
        if !x.pio_read || x.rd_line >= x.block.rows() as u32 {
            return 0;
        }
        let (mut cur, mut bytes) = (u32::MAX, [0u8; PIXEL_MAX]);
        (0..8).fold(0u64, |a, j| {
            let b = match (x.rd_pos + j).checked_sub(x.rd_begin) {
                Some(p) if p < x.line_bytes() => {
                    let (k, i) = (p / x.bpp, (p % x.bpp) as usize);
                    if cur != k {
                        self.pixel_bytes(x, x.rd_line, k, &mut bytes);
                        cur = k;
                    }
                    bytes[i]
                }
                _ => 0,
            };
            (a << 8) | b as u64
        })
    }

    /// PIO read, high half, without taking it (`pio_read_hi` takes it).
    pub fn pio_peek_hi(&self) -> u32 {
        (self.pio_doubleword() >> 32) as u32
    }

    /// PIO read, high half: takes the next doubleword.
    pub fn pio_read_hi(&mut self) -> u32 {
        let _ = self.gpu_sync_transfer(
            None,
            #[cfg(feature = "wgpu")]
            super::wgpu::Observation::PioRead,
        );
        let dw = self.pio_doubleword();
        self.stats.pio_read_dw += 1;
        let Some(x) = self.xfer.as_mut() else { return 0 };
        x.out_lo = dw as u32;
        if x.pio_read && x.rd_line < x.block.rows() as u32 {
            x.rd_pos += 8;
            x.rd_settle();
        }
        (dw >> 32) as u32
    }

    /// Bring the pixel memory and clip IDs current from the GPU unit, if
    /// one draws (its readers: PIO and DMA reads, hashes, the display).
    pub fn gpu_sync(
        &mut self,
        #[cfg(feature = "wgpu")] reason: super::wgpu::Observation,
    ) -> Result<u64, String> {
        #[cfg(feature = "wgpu")]
        if let Some(g) = self.gpu.get() {
            let result = g.sync(&mut self.mem, &mut self.cid, reason);
            return self.gpu_result("mirror readback", result);
        }
        Ok(0)
    }

    /// With the GPU unit: bring the mirror current where the armed read
    /// transfer reads line `line` (None: the PIO stream's current line), in
    /// the buffer reads come from: the guest's pixel reads cost a readback
    /// of what they read, not of everything drawn since the last.
    ///
    /// A line is `XFRSIZE` pixels from the block's start column, which may
    /// run past its end column, and a DMA read takes as many lines as the
    /// guest asks, which may run past its end row (`get_line` follows the
    /// block's direction either way). So the box is the block's rows
    /// through `line`'s, and the transfer's columns: the block's corners
    /// alone missed pixels a read returned, which then came from a stale
    /// mirror.
    pub fn gpu_sync_transfer(
        &mut self,
        #[allow(unused_variables)] line: Option<u32>,
        #[cfg(feature = "wgpu")] reason: super::wgpu::Observation,
    ) -> Result<u64, String> {
        #[cfg(feature = "wgpu")]
        if let Some(g) = self.gpu.get() {
            let Some(x) = self.xfer.get().filter(|x| x.read) else { return Ok(0) };
            if x.width == 0 {
                return Ok(0);
            }
            let b = x.block;
            let last_row = (b.rows() - 1).max(line.unwrap_or(x.rd_line).min(i32::MAX as u32) as i32);
            let (ax, ay) = self.block_px(&b, 0, 0);
            let (bx, by) = self.block_px(&b, (x.width - 1).min(i32::MAX as u32) as i32, last_row);
            let src = self.source();
            let result = g.sync_box(
                &mut self.mem,
                &[src],
                (ax.min(bx), ay.min(by), ax.max(bx), ay.max(by)),
                reason,
            );
            return self.gpu_result("transfer readback", result);
        }
        Ok(0)
    }

    /// With the GPU unit: bring the mirror current in framebuffer box `b`
    /// of buffers `bufs` (only the pages drawing marked there).
    #[cfg(feature = "wgpu")]
    pub fn gpu_sync_box(&mut self, bufs: &[Buffer], b: (i32, i32, i32, i32), reason: super::wgpu::Observation) -> Result<u64, String> {
        let Some(g) = self.gpu.get() else { return Ok(0) };
        let result = g.sync_box(&mut self.mem, bufs, b, reason);
        self.gpu_result("mirror readback", result)
    }

    #[cfg(feature = "wgpu")]
    fn gpu_result(&self, operation: &str, result: Result<u64, String>) -> Result<u64, String> {
        match result {
            Ok(bytes) => Ok(bytes),
            Err(error) => {
                // SAFETY: the board owns the fault and outlives its engines.
                match unsafe { self.gpu_fault.as_ref() } {
                    Some(fault) => Err(fault.fail(crate::gpu_fault::GpuFaultKind::Device, operation, error)),
                    None => Err(format!("{operation}: {error}")),
                }
            }
        }
    }

    /// Submit what the GPU unit has recorded, if one draws; nothing waits
    /// and nothing comes back (the display reads the unit's memory).
    pub fn gpu_flush(&mut self) {
        #[cfg(feature = "wgpu")]
        if let Some(g) = self.gpu.get() {
            g.flush();
        }
    }

    /// PIO read, low half of the doubleword the last high read took.
    pub fn pio_read_lo(&self) -> u32 {
        self.xfer.as_ref().map(|x| x.out_lo).unwrap_or(0)
    }

    /// DMA into the armed block: line `line`'s pixel bytes.
    pub fn dma_write_line(&mut self, line: u32, bytes: &[u8]) {
        self.stats.dma_lines_in += 1;
        if self.te_load != 0 {
            self.stats.dma_lines_te += 1;
            self.te_write(true, |te, regs| te.load_line(regs, line, bytes));
            return;
        }
        match self.xfer.take() {
            Some(x) if !x.read => {
                self.put_line(&x, line, bytes);
                self.xfer.set(Some(x));
            }
            x => {
                self.xfer.set(x);
                self.stats.dma_lines_dropped += 1;
            }
        }
    }

    /// DMA out of the armed block: line `line`'s pixel bytes.
    pub fn dma_read_line(&self, line: u32) -> Vec<u8> {
        if self.te_read[0] != 0 {
            if self.regs[reg::TE_RAW as usize] != 0 {
                return self.te.read_raw(&self.regs, line, self.te_read[1]);
            }
            return self.te.read_line(&self.regs, line, self.te_read[1]);
        }
        self.xfer.as_ref().map(|x| self.get_line(x, line)).unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The X server's screen height in these tests (window origin row 1023).
    const SCREEN_H: usize = 1024;

    /// The PROM's 1280x1024 main buffer.
    fn main_buffer() -> Buffer {
        Buffer::new(0x240, Kind::Wide, 0x31E)
    }

    fn px(r: &Rss, x: usize, y_top: usize) -> u32 {
        r.mem.get(&main_buffer(), x as u32, (SCREEN_H - 1 - y_top) as u32) as u32
    }

    /// A 12-bit pixel pair's buffer A (low half) as 8-8-8.
    fn px12(r: &Rss, x: usize, y_top: usize) -> u32 {
        from_rgb12(px(r, x, y_top) & 0xFFF)
    }

    /// The X server's setup: window origin at the top row, Y-flip on, so
    /// block coordinates are X's top-down ones.
    fn x_server() -> Box<Rss> {
        let mut r = Rss::new_boxed();
        r.write(reg::CONFIG, 0xCAC, false);
        r.write(reg::XYWIN, 1023 << 16, false);
        r.write(reg::DRBSIZE, 0x31E, false);
        r.write(reg::DRBPOINTERS, 0x240, false);
        // A colour-index window's buffer A, planes 11:0 (the X server's CI8
        // windows write through 0xFF; colour index takes no other planes,
        // see `ci_pixtype`).
        r.write(reg::COLORMASKLSBSA, 0xFFF, false);
        r.write(reg::COLORMASKLSBSB, 0xFFF, false);
        r.write(reg::PP1FILLMODE, 0x0C00_4504, false);
        r
    }

    #[test]
    fn snapshots_keep_the_texture_colour_tables_and_read_version_1() {
        let mut r = Rss::new_boxed();
        r.write(reg::INDIRECT_ADDR, te1::TEX_LUT_DEV, false);
        for i in 0..te1::TEX_LUT_LEN as u32 {
            r.write(reg::INDIRECT_DATA, i * 7 + 1, false);
        }
        let bytes = r.snapshot_bytes().unwrap();
        let mut back = Rss::new_boxed();
        back.apply_snapshot(Rss::decode_snapshot(&bytes).unwrap());
        assert_eq!(back.tex_lut, r.tex_lut);
        assert_eq!(back.tex_lut[3], 22);

        // A version 1 snapshot is the record without the tables after it.
        let mut v1 = postcard::to_allocvec(&Rss::decode_snapshot(&bytes).unwrap()).unwrap();
        v1[0] = 1;
        back.apply_snapshot(Rss::decode_snapshot(&v1).unwrap());
        assert!(back.tex_lut.iter().all(|&e| e == 0));
    }

    fn block(r: &mut Rss, x0: u32, y0: u32, x1: u32, y1: u32) {
        r.write(reg::IR_ALIAS, 0x18, false);
        r.write(reg::BLOCKXYSTARTI, x0 << 16 | y0, false);
        r.write(reg::BLOCKXYENDI, x1 << 16 | y1, true);
    }

    /// Fill-rate of the interpreter block fill: full-screen fills through
    /// the register path, the way the X server's rects arrive.
    /// `cargo test --release -p iris-mgras --lib bench_block_fill -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn bench_block_fill() {
        for (label, mode, mask) in [("ci12", 0x0C00_4504, 0xFFF), ("rgba8", 3 << 26 | 0x2204, u32::MAX)] {
            let mut r = x_server();
            r.write(reg::PP1FILLMODE, mode, false);
            r.write(reg::COLORMASKLSBSA, mask, false);
            r.write(reg::COLORMASKLSBSB, mask, false);
            r.write(reg::FILL_COLOR_R, 0x123, false);
            // Warm up, then time fills of the visible 1280x1024 window
            // (the X setup's origin maps window rows 0..1024 to screen
            // rows 1023..0).
            block(&mut r, 0, 0, 1279, 1023);
            let reps = 80;
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                block(&mut r, 0, 0, 1279, 1023);
            }
            let dt = t0.elapsed().as_secs_f64();
            eprintln!(
                "bench_block_fill {label}: {:.2} Mpix/s ({} fills of 1280x1024 in {:.2}s)",
                reps as f64 * 1280.0 * 1024.0 / dt / 1e6,
                reps,
                dt
            );
        }
    }

    /// The integer edge walk (`edge_bound`) gives the span bounds the f64
    /// walk gave, `ceil(x + s (yref - j - 0.5) - 0.5)`, for positions on
    /// the s.8 grid (every position the bias leaves within +-16383 pixels)
    /// and slopes as the registers hold them, steep ones included.
    #[test]
    fn integer_edges_agree_with_the_f64_walk() {
        let mut seed = 0x1234_5678_9ABC_DEF1u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..200_000 {
            let x = (next() % (1 << 22)) as i64 - (1 << 21);
            let s = match next() % 4 {
                0 => (next() % (1 << 30)) as i64 - (1 << 29),
                1 => (next() % (1 << 40)) as i64 - (1 << 39),
                2 => (next() % 64) as i64 - 32,
                _ => ((next() % 33) as i64 - 16) << 24,
            };
            let yref = (next() % 4096) as i64 - 1024;
            let e = edge_coeffs(x, s, yref);
            for _ in 0..4 {
                let j = (yref - (next() % 600) as i64) as i32;
                let yc = j as f64 + 0.5;
                let want = (x as f64 / 256.0 + s as f64 / (1u64 << 24) as f64 * (yref as f64 - yc) - 0.5).ceil() as i32;
                assert_eq!(edge_bound(e, j), want, "x {x} s {s} yref {yref} row {j}");
            }
        }
    }

    /// A GL line's DDA (`gl_line_q0`) gives the f64 walk's first minor
    /// pixel wherever the exact minor position is not within 2^-12 of a
    /// pixel boundary; on one, the slope's rounding to 2^-24 may pick the
    /// other side.
    #[test]
    fn gl_line_dda_agrees_with_the_f64_walk_off_boundaries() {
        let mut seed = 0x0DDA_0DDA_0DDA_0DDAu64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut checked = 0;
        for _ in 0..20_000 {
            let f = |v: u64| ((v % (1 << 19)) as i64 - (1 << 18)) as f64 / 256.0;
            let (a0, b0) = (f(next()), f(next()));
            let len = (next() % (1 << 18)) as f64 / 256.0 + 1.0;
            let a1 = if next() & 1 == 0 { a0 + len } else { a0 - len };
            let b1 = b0 + ((next() % (2 << 16)) as f64 / 256.0 - 256.0) * len / 256.0;
            let b1 = (b1 * 256.0).round() / 256.0;
            if (b1 - b0).abs() > (a1 - a0).abs() {
                continue;
            }
            let width = (next() % 4) as i64 + 1;
            let slope = (b1 - b0) / (a1 - a0);
            let sl = (slope * (1u64 << 24) as f64).round() as i64;
            let (a0f, b0f) = (pos_fixed(a0), pos_fixed(b0));
            let qk = b0f.wrapping_shl(24).wrapping_add(sl.wrapping_mul(128 - a0f)).wrapping_sub((width - 1) << 31);
            let qs = sl * 256;
            let dir = if a1 > a0 { 1 } else { -1 };
            let p0 = if dir > 0 { (a0 - 0.5).ceil() as i32 } else { (a0 - 0.5).floor() as i32 };
            for k in 0..64 {
                let p = p0 + dir * k;
                let exact = b0 + slope * ((p as f64 + 0.5) - a0) - 0.5 * width as f64 + 0.5;
                if (exact - exact.round()).abs() < 1.0 / 4096.0 {
                    continue;
                }
                checked += 1;
                assert_eq!(gl_line_q0(qk, qs, p), exact.floor() as i32, "line ({a0}, {b0})-({a1}, {b1}) width {width} at {p}");
            }
        }
        assert!(checked > 100_000, "{checked}");
    }

    #[test]
    fn marquee_ci12_fill_and_stipple_preserve_indices_and_masks() {
        let mut r = x_server();
        r.write(reg::PP1FILLMODE, 0x0C00_4404, false);
        r.write(reg::COLORMASKLSBSA, 0xFFF, false);
        r.write(reg::FILLMODE, FILL_FAST, false);
        r.write(reg::FILL_COLOR_R, 3, false);
        block(&mut r, 15, 671, 16, 671);
        assert_eq!(px(&r, 15, 671), 3);
        r.write(reg::FILLMODE, 1 << 22 | FILL_CHAR_STIPPLE, false);
        r.write(reg::RED, 0xABC << 12, false);
        block(&mut r, 15, 671, 16, 671);
        r.write(reg::CHAR_H, 0x8000_0000, true);
        assert_eq!(px(&r, 15, 671), 0xABC);
        assert_eq!(px(&r, 16, 671), 3);
        r.write(reg::COLORMASKLSBSA, 0xF, false);
        r.write(reg::FILLMODE, FILL_FAST, false);
        r.write(reg::FILL_COLOR_R, 5, false);
        block(&mut r, 15, 671, 15, 671);
        assert_eq!(px(&r, 15, 671), 0xAB5);
    }

    #[test]
    fn maya_popup_hover_preserves_upper_overlay_color_bits() {
        let mut r = x_server();
        r.write(reg::PP1FILLMODE, 0x0C13_F504, false);
        r.write(reg::DRBPOINTERS, 0x101C0, false);
        r.write(reg::COLORMASKLSBSA, 0, false);
        r.write(reg::COLORMASKMSBS, 0x70, false);
        let b = r.target();
        let y = (SCREEN_H - 1 - 139) as u32;
        r.mem.put(&b, 18, y, 4);
        r.write(reg::FILLMODE, FILL_FAST, false);
        r.write(reg::FILL_COLOR_R, 0x10, false);
        block(&mut r, 18, 139, 18, 139);
        assert_eq!(r.mem.get(&b, 18, y), 0x10);
        r.write(reg::FILL_COLOR_R, 0, false);
        block(&mut r, 18, 139, 18, 139);
        assert_eq!(r.mem.get(&b, 18, y), 0);
    }

    #[test]
    fn fast_fill_lands_top_down_with_yflip() {
        let mut r = x_server();
        r.write(reg::FILLMODE, FILL_FAST, false);
        r.write(reg::FILL_COLOR_R, 0x13, false);
        block(&mut r, 10, 20, 12, 21);
        assert_eq!(px(&r, 10, 20), 0x13);
        assert_eq!(px(&r, 12, 21), 0x13);
        assert_eq!(px(&r, 13, 21), 0);
        assert_eq!(px(&r, 10, 22), 0);
    }

    /// The draw-buffer field picks DRBpointers' first page (1), its second
    /// (2) or both (3): an X double-buffered window draws its back buffer
    /// with 2 while the screen shows A.
    /// PowerAnimator's back-to-front copy: fill B (field 2), read B by
    /// DMA (read field B, 16-bit index), write the bytes into A (field 1).
    #[test]
    fn ci_back_to_front_copy_through_the_host() {
        let mut r = x_server();
        #[cfg(feature = "gr4-jit")]
        {
            r.jit.mode = super::super::rss_jit::MODE_SYNC;
        }
        r.write(reg::PP1FILLMODE, 0x0C00_8404, false);
        r.write(reg::COLORMASKLSBSA, 0xFFF000, false);
        r.write(reg::COLORMASKLSBSB, 0xFFF000, false);
        r.write(reg::FILLMODE, FILL_FAST, false);
        r.write(reg::FILL_COLOR_R, 0x800, false);
        block(&mut r, 10, 5, 11, 5);
        assert_eq!(px(&r, 10, 5) & 0xFF_FFFF, 0x800_000);
        r.write(reg::XFRSIZE, 1 << 16 | 2, false);
        r.write(reg::XFRMODE, 0xC1_8001, false);
        r.write(reg::PP1FILLMODE, 0x0C20_4404, false);
        r.write(reg::COLORMASKLSBSA, 0xFFF, false);
        r.write(reg::COLORMASKLSBSB, 0xFFF, false);
        r.write(reg::FILLMODE, 0x100_0000, false);
        block(&mut r, 10, 5, 11, 5);
        let bytes = r.dma_read_line(0);
        assert_eq!(bytes, [0x08, 0x00, 0x08, 0x00], "B's index, 16 bits");
        r.write(reg::PP1FILLMODE, 0x0C00_4404, false);
        r.write(reg::FILLMODE, 0x1140_0000, false);
        block(&mut r, 10, 5, 11, 5);
        r.dma_write_line(0, &bytes);
        assert_eq!(px(&r, 10, 5) & 0xFF_FFFF, 0x800_800, "A now holds the copy");
        // And back into B with PowerAnimator's whole context (traced).
        for (k, v) in [
            (reg::PP1WINMODE, 1),
            (reg::ZMODE, 0),
            (reg::AFUNCMODE, 7),
            (reg::STENCILMODE, 7),
            (reg::STENCILMASK, 0xFFFF),
            (crate::te1::reg::TEXMODE1, 0x40440),
            (reg::PP1FILLMODE, 0x0C00_8404),
            (reg::COLORMASKLSBSA, 0xFFF000),
            (reg::COLORMASKLSBSB, 0xFFF000),
            (reg::FILLMODE, 0x1140_0000),
            (reg::XFRMODE, 0xC0_8001),
        ] {
            r.write(k, v, false);
        }
        block(&mut r, 10, 5, 11, 5);
        r.dma_write_line(0, &[0x08, 0x06, 0x08, 0x02]);
        assert_eq!(px(&r, 10, 5) & 0xFF_FFFF, 0x806_800, "B by DMA in PowerAnimator's context");
    }

    /// A double-buffered colour-index window keeps both buffers in one
    /// word (A 11:0, B 23:12), not on a second page: the X server moves
    /// windows with whole-word copies, which must carry both (PowerAnimator
    /// lost its menus to a window move when B lived on the second page).
    #[test]
    fn ci_double_buffer_is_two_halves_of_one_word() {
        let mut r = x_server();
        let a = r.reg(reg::DRBPOINTERS) & 0x3FF;
        let b_page = a + 0x100;
        r.write(reg::DRBPOINTERS, (r.reg(reg::DRBPOINTERS) & !0xF_FFFF) | b_page << 10 | a, false);
        let ci = (r.reg(reg::PP1FILLMODE) & !((0x7F << 14) | 0x700)) | 0x600;
        let word = |r: &Rss, page: u32| {
            let buf = Buffer::new(page, Kind::Wide, r.reg(reg::DRBSIZE));
            r.mem.get(&buf, 10, (SCREEN_H - 1 - 5) as u32) as u32
        };
        r.write(reg::FILLMODE, FILL_FAST, false);
        for (field, mask, c) in [(1u32, 0xFFFu32, 0x123u32), (2, 0xFFF000, 0x456)] {
            r.write(reg::PP1FILLMODE, ci | field << 14, false);
            r.write(reg::COLORMASKLSBSA, mask, false);
            r.write(reg::COLORMASKLSBSB, mask, false);
            r.write(reg::FILL_COLOR_R, c, false);
            block(&mut r, 10, 5, 10, 5);
        }
        assert_eq!(word(&r, a) & 0xFF_FFFF, 0x456_123, "A in 11:0, B in 23:12 of A's page");
        assert_eq!(word(&r, b_page), 0, "the second page untouched");
        // Field 3 writes both halves of the same word.
        r.write(reg::PP1FILLMODE, ci | 3 << 14, false);
        r.write(reg::COLORMASKLSBSA, 0xFF_FFFF, false);
        r.write(reg::COLORMASKLSBSB, 0xFF_FFFF, false);
        r.write(reg::FILL_COLOR_R, 0x789, false);
        block(&mut r, 10, 5, 10, 5);
        assert_eq!(word(&r, a) & 0xFF_FFFF, 0x789_789);
        assert_eq!(word(&r, b_page), 0);
        // Reading B (read field 1) takes the high half.
        r.write(reg::PP1FILLMODE, ci | 1 << 21, false);
        assert_eq!(r.get(10, (SCREEN_H - 1 - 5) as i32), 0x789);
    }

    #[test]
    fn draw_buffer_field_picks_a_b_or_both() {
        let mut r = x_server();
        let a = r.reg(reg::DRBPOINTERS) & 0x3FF;
        let b_page = a + 0x100;
        r.write(reg::DRBPOINTERS, (r.reg(reg::DRBPOINTERS) & !0xF_FFFF) | b_page << 10 | a, false);
        // An RGB window (RGBA8888): fields 2 and 3 name the second page here
        // (colour index keeps B in the word's high half instead).
        let fm = (r.reg(reg::PP1FILLMODE) & !((0x7F << 14) | 0x700)) | 0x200;
        r.write(reg::COLORMASKLSBSA, u32::MAX, false);
        r.write(reg::COLORMASKLSBSB, u32::MAX, false);
        let read = |r: &Rss, page: u32, x: u32, y: u32| {
            let buf = Buffer::new(page, Kind::Wide, r.reg(reg::DRBSIZE));
            r.mem.get(&buf, x, (SCREEN_H - 1 - y as usize) as u32) as u32 & 0xFF
        };
        r.write(reg::FILLMODE, FILL_FAST, false);
        for (field, x, c) in [(1u32, 10, 0x11), (2, 20, 0x22), (3, 30, 0x33), (4, 40, 0x44), (5, 50, 0x55)] {
            r.write(reg::PP1FILLMODE, fm | field << 14, false);
            r.write(reg::FILL_COLOR_R, c << 4, false);
            block(&mut r, x, 5, x, 5);
        }
        assert_eq!([read(&r, a, 10, 5), read(&r, b_page, 10, 5)], [0x11, 0], "field 1: A");
        assert_eq!([read(&r, a, 20, 5), read(&r, b_page, 20, 5)], [0, 0x22], "field 2: B");
        assert_eq!([read(&r, a, 30, 5), read(&r, b_page, 30, 5)], [0x33, 0x33], "field 3: both");
        // A double-buffered 24-bit X window (System Manager's panes) and
        // GL's 24-bit visuals: 4 the second page, 5 both.
        assert_eq!([read(&r, a, 40, 5), read(&r, b_page, 40, 5)], [0, 0x44], "field 4: B's page");
        assert_eq!([read(&r, a, 50, 5), read(&r, b_page, 50, 5)], [0x55, 0x55], "field 5: both");
    }

    #[test]
    fn pixel_reads_select_a_or_b_independently_of_drawing() {
        let mut r = x_server();
        let a = 0x240;
        let b = 0x140;
        r.write(reg::DRBPOINTERS, a | b << 10, false);
        let ba = Buffer::new(a, Kind::Wide, r.reg(reg::DRBSIZE));
        let bb = Buffer::new(b, Kind::Wide, r.reg(reg::DRBSIZE));
        r.mem.put(&ba, 10, 1018, 0x123456);
        r.mem.put(&bb, 10, 1018, 0x654321);
        r.write(reg::FILLMODE, 2 << 22, false);
        r.write(reg::XFRMODE, 0x40080, false);
        r.write(reg::XFRSIZE, 1 << 16 | 1, false);
        for (read, draw, expected) in [(0, 2, 0x123456), (1, 1, 0x654321), (0, 3, 0x123456), (1, 3, 0x654321)] {
            r.write(reg::PP1FILLMODE, 0x0C00_0204 | read << 21 | draw << 14, false);
            block(&mut r, 10, 5, 10, 5);
            assert_eq!(r.pio_read_hi(), expected, "read {read}, draw {draw}");
        }
    }

    /// PIO reads of RGBA come in the reverse of the DMA order (libGLcore's
    /// packed-type reads: RGBA alpha first, ABGR red first) unless XFRMODE
    /// bit 18 asks for the DMA order (the X server's XGetImage).
    #[test]
    fn pio_read_order_follows_rgborder_and_bit_18() {
        let mut r = x_server();
        let a = 0x240;
        r.write(reg::DRBPOINTERS, a | a << 10, false);
        let ba = Buffer::new(a, Kind::Wide, r.reg(reg::DRBSIZE));
        r.mem.put(&ba, 10, 1018, 0x4433_2211);
        r.write(reg::FILLMODE, 2 << 22, false);
        r.write(reg::XFRSIZE, 1 << 16 | 1, false);
        r.write(reg::PP1FILLMODE, 0x0C00_0204 | 2 << 14, false);
        for (mode, expected) in [(0x40_0080, 0x4433_2211), (0x80, 0x1122_3344), (0x4_0080, 0x4433_2211)] {
            r.write(reg::XFRMODE, mode, false);
            block(&mut r, 10, 5, 10, 5);
            assert_eq!(r.pio_read_hi(), expected, "xfrmode {mode:#x}");
        }
    }

    /// Every readback format, order and pixel layout hashes (FNV-1a over the
    /// PIO doublewords and the DMA lines) to pinned values. Types 2, 6, 9 and
    /// up and formats 9 and up take the default paths and are not enumerated.
    #[test]
    fn readback_bytes_are_stable_for_every_format() {
        let mut r = x_server();
        r.write(reg::DRBPOINTERS, 0x240 | 0x240 << 10, false);
        let buf = Buffer::new(0x240, Kind::Wide, r.reg(reg::DRBSIZE));
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        for y in 0..3u32 {
            for x in 0..5u32 {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                r.mem.put(&buf, 10 + x, (SCREEN_H - 1 - 5) as u32 + y, seed >> 24 & 0xF_FFFF_FFFF);
            }
        }
        r.write(reg::FILLMODE, 2 << 22, false);
        r.write(reg::XFRSIZE, 5 << 16 | 3, false);
        let mut got = Vec::new();
        for pp1 in [0x0C00_0204u32, 0x0C00_6304] {
            r.write(reg::PP1FILLMODE, pp1, false);
            for f in [0u32, 1, 2, 3, 4, 5, 6, 7, 8] {
                for t in [0u32, 1, 3, 4, 5, 7, 8, 10] {
                    for extra in [0u32, 1 << 22, 1 << 18, 1 << 22 | 1 << 18, 2 << 8 | 3 << 14] {
                        let mode = f << 4 | t | extra;
                        r.write(reg::XFRMODE, mode, false);
                        block(&mut r, 10, 5, 14, 7);
                        let mut h = 0xCBF2_9CE4_8422_2325u64;
                        let mut eat = |b: u8| h = (h ^ b as u64).wrapping_mul(0x100_0000_01B3);
                        for _ in 0..24 {
                            let hi = r.pio_read_hi();
                            hi.to_be_bytes().into_iter().chain(r.pio_read_lo().to_be_bytes()).for_each(&mut eat);
                        }
                        (0..3).flat_map(|l| r.dma_read_line(l)).for_each(&mut eat);
                        got.push(h);
                    }
                }
            }
        }
        let fold = got.iter().fold(0u64, |a, h| (a ^ h).wrapping_mul(0x100_0000_01B3));
        assert_eq!(got.len(), 720);
        assert_eq!(fold, 0x7fa0_6f6f_b792_d59a, "{got:#x?}");
    }

    /// PIO readback cost per doubleword and for a full 1280x1024 frame:
    /// `cargo test --release --lib bench_pio_readback -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn bench_pio_readback() {
        let mut r = x_server();
        r.write(reg::FILLMODE, 2 << 22, false);
        r.write(reg::XFRSIZE, 1024 << 16 | 1280, false);
        for (name, mode) in [("RGBA GL order", 0x40_0080u32), ("RGBA X order", 0x4_0080), ("CI8", 0)] {
            r.write(reg::XFRMODE, mode, false);
            let best = (0..5)
                .map(|_| {
                    block(&mut r, 0, 0, 1279, 1023);
                    let t = std::time::Instant::now();
                    let mut dws = 0u32;
                    while r.xfer.as_ref().is_some_and(|x| x.rd_line < x.block.rows() as u32) {
                        std::hint::black_box(r.pio_read_hi());
                        dws += 1;
                    }
                    (t.elapsed(), dws)
                })
                .min()
                .unwrap();
            eprintln!("{name}: {} dw, {:?} per frame, {:.1} ns/dw", best.1, best.0, best.0.as_nanos() as f64 / best.1 as f64);
        }
    }

    /// File Manager scrolls its depth-12 TrueColor child by reading
    /// RGBA4444 with pp1fillmode 0, then uploading with 0x0c004004.
    /// Newly exposed rows are filled with 0x0c00c804. All three paths
    /// must agree for every background, icon, and text colour.
    #[test]
    fn rgb12_scroll_preserves_every_colour() {
        let mut r = x_server();
        r.write(reg::DRBPOINTERS, 0x240 | 0x240 << 10, false);
        r.write(reg::XFRMODE, 0x88, false);
        r.write(reg::XFRSIZE, 1 << 16 | 1, false);
        for colour in 0..0x1000 {
            r.write(reg::PP1FILLMODE, 0x0C00_C804, false);
            r.write(reg::COLORMASKLSBSA, 0xFF_FFFF, false);
            r.write(reg::COLORMASKLSBSB, 0xFF_FFFF, false);
            r.write(reg::FILLMODE, FILL_FAST, false);
            r.write(reg::FILL_COLOR_R, (colour & 0xF) << 8, false);
            r.write(reg::FILL_COLOR_G, (colour & 0xF0) << 4, false);
            r.write(reg::FILL_COLOR_B, colour & 0xF00, false);
            block(&mut r, 10, 5, 10, 5);
            let expected = from_host((8, 8), colour as u64);
            assert_eq!(px12(&r, 10, 5), expected, "fresh fill {colour:#x}");
            assert_eq!(px(&r, 10, 5) >> 12, px(&r, 10, 5) & 0xFFF, "field 3: both halves");
            for _ in 0..3 {
                r.write(reg::PP1FILLMODE, 0, false);
                r.write(reg::COLORMASKLSBSA, 0xFFF, false);
                r.write(reg::FILLMODE, 4 << 22, false);
                block(&mut r, 10, 5, 10, 5);
                let bytes = r.dma_read_line(0);
                assert_eq!(bytes, (colour as u16).to_be_bytes());
                r.write(reg::PP1FILLMODE, 0x0C00_4004, false);
                r.write(reg::FILLMODE, 5 << 22, false);
                block(&mut r, 10, 5, 10, 5);
                r.dma_write_line(0, &bytes);
                assert_eq!(px12(&r, 10, 5), expected, "scroll {colour:#x}");
            }
        }
    }

    /// 12-bit pixel pairs: A in a word's low half, B in its high half, on
    /// A's page whatever DRBpointers' second field says; reads pick the
    /// half with the read field.
    #[test]
    fn rgb12_pairs_share_a_word() {
        let mut r = x_server();
        r.write(reg::DRBPOINTERS, 0x240 | 0x140 << 10, false);
        r.write(reg::FILLMODE, FILL_FAST, false);
        let fill = |r: &mut Rss, field: u32, mask: u32, rgb: [u32; 3]| {
            r.write(reg::PP1FILLMODE, 0x0C00_0004 | field << 14, false);
            r.write(reg::COLORMASKLSBSA, mask, false);
            r.write(reg::COLORMASKLSBSB, mask, false);
            for (k, c) in rgb.iter().enumerate() {
                r.write(reg::FILL_COLOR_R + k as u32, *c, false);
            }
            block(r, 10, 5, 10, 5);
        };
        fill(&mut r, 1, 0xFFF, [0xF00, 0, 0]);
        fill(&mut r, 2, 0xFFF000, [0, 0, 0xF00]);
        assert_eq!(px(&r, 10, 5), 0xF00_00F, "B blue high, A red low");
        let page_b = Buffer::new(0x140, Kind::Wide, r.reg(reg::DRBSIZE));
        assert_eq!(r.mem.get(&page_b, 10, (SCREEN_H - 1 - 5) as u32), 0, "the second page is not B");
        let y = (SCREEN_H - 1 - 5) as i32;
        assert_eq!(r.get(10, y), 0xFF, "read field 0: A");
        r.write(reg::PP1FILLMODE, 0x0C00_0004 | 1 << 21, false);
        assert_eq!(r.get(10, y), 0xFF_0000, "read field 1: B");
    }

    /// Pixel type 1 pairs are 5:5:5 with a 1-bit alpha (libGLcore's plane
    /// masks 0x40007FFF / 0xBFFF8000): A in 14:0 and bit 30, B in 29:15
    /// and bit 31, all under the 32-bit ColorMaskLSBs.
    #[test]
    fn rgb555_pairs_with_alpha_planes() {
        let mut r = x_server();
        r.write(reg::DRBPOINTERS, 0x240, false);
        r.write(reg::FILLMODE, FILL_FAST, false);
        let fill = |r: &mut Rss, field: u32, mask: u32, rgba: [u32; 4]| {
            r.write(reg::PP1FILLMODE, 0x0C00_0104 | field << 14, false);
            r.write(reg::COLORMASKLSBSA, mask, false);
            r.write(reg::COLORMASKLSBSB, mask, false);
            r.write(reg::COLORMASKMSBS, 0, false);
            for (k, c) in rgba.iter().enumerate() {
                r.write(reg::FILL_COLOR_R + k as u32, *c, false);
            }
            block(r, 10, 5, 10, 5);
        };
        // A: red 0x84 (5 bits: 0x10), alpha 1. B: blue, alpha 0.
        fill(&mut r, 1, 0x4000_7FFF, [0x840, 0, 0, 0xFF0]);
        fill(&mut r, 2, 0xBFFF_8000, [0, 0, 0xFF0, 0]);
        assert_eq!(px(&r, 10, 5), 0x1F << 25 | 1 << 30 | 0x10, "B blue in 29:25, A alpha, A red 0x10");
        let y = (SCREEN_H - 1 - 5) as i32;
        assert_eq!(r.get(10, y), 0xFF00_0084, "A: red widened (0x10 -> 0x84), alpha 0xFF");
        r.write(reg::PP1FILLMODE, 0x0C00_0104 | 1 << 21, false);
        assert_eq!(r.get(10, y), 0x00FF_0000, "B: blue, alpha 0");
    }

    /// 36-bit RGB (pixel type 3, bit 13): X's 24-bit fills write the 8-bit
    /// planes; a 12:12:12 write through all 36 planes (LSBs all ones, MSBs
    /// 0xF) keeps the low nibbles in 35:24, and the 8-bit parts stay where
    /// 24-bit readers look.
    #[test]
    fn rgb36_keeps_twelve_bits() {
        let mut r = x_server();
        r.write(reg::PP1FILLMODE, 0x0C00_6304, false);
        r.write(reg::FILLMODE, FILL_FAST, false);
        for (k, c) in [0x123u32, 0x456, 0x789].iter().enumerate() {
            r.write(reg::FILL_COLOR_R + k as u32, *c, false);
        }
        r.write(reg::COLORMASKLSBSA, u32::MAX, false);
        r.write(reg::COLORMASKMSBS, 0xF, false);
        block(&mut r, 3, 3, 3, 3);
        let w = r.mem.get(&main_buffer(), 3, (SCREEN_H - 1 - 3) as u32);
        assert_eq!(w, 0x9_6378_4512, "8-bit parts 0x784512, nibbles 9 6 3 in 35:24");
        assert_eq!(unpack36(w), [0x123, 0x456, 0x789]);
        let y = (SCREEN_H - 1 - 3) as i32;
        assert_eq!(r.get(3, y), 0x78_4512, "reads see 8-8-8");
        // X's 24-plane fill over it: the 8-bit parts (we store X's value
        // as it is, nibbles cleared; the board presumably keeps them).
        r.write(reg::COLORMASKLSBSA, 0xFF_FFFF, false);
        r.write(reg::COLORMASKMSBS, 0, false);
        r.write(reg::FILL_COLOR_R, 0xFF0, false);
        block(&mut r, 3, 3, 3, 3);
        assert_eq!(r.mem.get(&main_buffer(), 3, y as u32) & 0xFF_FFFF, 0x78_45FF);
    }

    /// A 12:12:12 fast fill keeps all twelve bits of its colour whether or
    /// not the window is clipped, by a screen mask, the clipping ids or the
    /// edge of the screen.
    #[test]
    fn rgb36_fast_fill_keeps_twelve_bits_when_clipped() {
        let deep = |r: &mut Rss| {
            #[cfg(feature = "gr4-jit")]
            {
                r.jit.mode = super::super::rss_jit::MODE_SYNC;
            }
            r.write(reg::PP1FILLMODE, 0x0C00_6304, false);
            r.write(reg::FILLMODE, FILL_FAST, false);
            for (k, c) in [0x123u32, 0x456, 0x789].iter().enumerate() {
                r.write(reg::FILL_COLOR_R + k as u32, *c, false);
            }
            r.write(reg::COLORMASKLSBSA, u32::MAX, false);
            r.write(reg::COLORMASKMSBS, 0xF, false);
        };
        let at = |r: &Rss, x: u32| unpack36(r.mem.get(&main_buffer(), x, (SCREEN_H - 1 - 3) as u32));
        let mut r = x_server();
        deep(&mut r);
        r.write(reg::CLIP_X, 4 << 16 | 6, false);
        r.write(reg::CLIP_Y, (SCREEN_H - 1) as u32, false);
        r.write(reg::CLIP_MODE, 0x11, false);
        block(&mut r, 0, 3, 9, 3);
        assert_eq!([3, 4, 6, 7].map(|x| at(&r, x)), [[0; 3], [0x123, 0x456, 0x789], [0x123, 0x456, 0x789], [0; 3]], "screen mask");
        let mut r = x_server();
        deep(&mut r);
        block(&mut r, WIDTH as u32 - 2, 3, WIDTH as u32 + 5, 3);
        assert_eq!(at(&r, WIDTH as u32 - 1), [0x123, 0x456, 0x789], "edge of the screen");
    }

    /// Dithered 12-bit pairs: a grey of 0x7F (7.5 in 4 bits) splits evenly
    /// between 7 and 8 over each 4x4 Bayer tile; undithered it truncates.
    #[test]
    fn rgb12_dither_spreads_over_the_bayer_tile() {
        let mut r = x_server();
        r.write(reg::DRBPOINTERS, 0x240 | 0x240 << 10, false);
        r.write(reg::FILLMODE, FILL_FAST, false);
        r.write(reg::COLORMASKLSBSA, 0xFFF, false);
        for k in 0..3 {
            r.write(reg::FILL_COLOR_R + k, 0x7F0, false);
        }
        let tile = |r: &Rss| {
            let mut n = [0u32; 16];
            for y in 0..4 {
                for x in 0..4 {
                    let c = px(r, 20 + x, 8 + y) & 0xFFF;
                    assert!(c & 0xF == c >> 4 & 0xF && c & 0xF == c >> 8, "grey stays grey: {c:#05x}");
                    n[(c & 0xF) as usize] += 1;
                }
            }
            n
        };
        r.write(reg::PP1FILLMODE, 0x0C00_4004, false);
        block(&mut r, 20, 8, 23, 11);
        assert_eq!(tile(&r)[7], 16, "undithered: truncated");
        r.write(reg::PP1FILLMODE, 0x0C00_4004 | PP1_DITHER, false);
        block(&mut r, 20, 8, 23, 11);
        let n = tile(&r);
        assert_eq!((n[7], n[8]), (8, 8), "dithered: half each");
    }

    #[test]
    fn drawing_both_aliased_buffers_applies_xor_once() {
        let mut r = x_server();
        r.write(reg::DRBPOINTERS, 0x240 | 0x240 << 10, false);
        r.write(reg::PP1FILLMODE, 6 << 26 | PP1_LOGIC_OP_ENABLE | 3 << 14 | 0x500, false);
        r.write(reg::FILLMODE, FILL_FAST, false);
        r.write(reg::FILL_COLOR_R, 0xA5, false);
        block(&mut r, 10, 5, 10, 5);
        assert_eq!(px(&r, 10, 5), 0xA5);
        block(&mut r, 10, 5, 10, 5);
        assert_eq!(px(&r, 10, 5), 0);
    }

    #[test]
    fn fragments_replicate_to_both_buffers_with_their_own_masks() {
        let mut r = x_server();
        r.write(reg::DRBPOINTERS, 0x240 | 0x140 << 10, false);
        r.write(reg::PP1FILLMODE, 0x0C00_C204, false);
        r.write(reg::COLORMASKLSBSA, 0xFF, false);
        r.write(reg::COLORMASKLSBSB, 0xFF_0000, false);
        let a = Buffer::new(0x240, Kind::Wide, r.reg(reg::DRBSIZE));
        let b = Buffer::new(0x140, Kind::Wide, r.reg(reg::DRBSIZE));
        r.mem.put(&a, 10, 1018, 0x123456);
        r.mem.put(&b, 10, 1018, 0x654321);
        r.gl_fragment(10, 5, [fixed::colour(1.0); 4], 0);
        assert_eq!(r.mem.get(&a, 10, 1018), 0x1234FF);
        assert_eq!(r.mem.get(&b, 10, 1018), 0xFF4321);
    }

    #[test]
    fn rgb_fast_fill_packs_components() {
        let mut r = x_server();
        r.write(reg::PP1FILLMODE, 3 << 26 | 0x2204, false); // RGBA8888, copy
        r.write(reg::COLORMASKLSBSA, u32::MAX, false);
        r.write(reg::FILLMODE, FILL_FAST, false);
        r.write(reg::FILL_COLOR_R, 0xF00, false);
        r.write(reg::FILL_COLOR_G, 0x800, false);
        r.write(reg::FILL_COLOR_B, 0x100, false);
        block(&mut r, 0, 0, 0, 0);
        assert_eq!(px(&r, 0, 0) & 0xFF_FFFF, 0x10_80F0);
    }

    #[test]
    fn pio_write_frames_each_line_in_a_fresh_doubleword() {
        let mut r = x_server();
        // Three 1-byte pixels per line, two lines, begin skip 2: line 0 is
        // bytes 2..5 of its doubleword; line 1 starts at (2 + 3) & 7 = 5.
        r.write(reg::FILLMODE, 3 << 22, false);
        r.write(reg::XFRMODE, 2 << 8, false);
        r.write(reg::XFRSIZE, 2 << 16 | 3, false);
        block(&mut r, 100, 50, 102, 51);
        assert_eq!(r.transfer_armed(), Some(false));
        r.write(reg::CHAR_H, 0x0000_0102, false);
        r.write(reg::CHAR_L, 0x03FF_FFFF, true);
        r.write(reg::CHAR_H, 0x0000_0000, false);
        r.write(reg::CHAR_L, 0x0004_0506, true);
        assert_eq!([px(&r, 100, 50), px(&r, 101, 50), px(&r, 102, 50)], [1, 2, 3]);
        assert_eq!([px(&r, 100, 51), px(&r, 101, 51), px(&r, 102, 51)], [4, 5, 6]);
    }

    #[test]
    fn pio_read_frames_each_line_in_a_fresh_doubleword() {
        let mut r = x_server();
        for (k, v) in [1u32, 2, 3, 4, 5, 6].into_iter().enumerate() {
            let (x, y) = (100 + k % 3, 50 + k / 3);
            r.mem.put(&main_buffer(), x as u32, (SCREEN_H - 1 - y) as u32, v as u64);
        }
        // Three 1-byte pixels per line, two lines, begin skip 2: line 0 is
        // bytes 2..5 of its doubleword; line 1 starts at (2 + 3) & 7 = 5.
        r.write(reg::FILLMODE, 2 << 22, false);
        r.write(reg::XFRMODE, 2 << 8, false);
        r.write(reg::XFRSIZE, 2 << 16 | 3, false);
        block(&mut r, 100, 50, 102, 51);
        assert_eq!(r.transfer_armed(), Some(true));
        let mut dw = || {
            let hi = r.pio_peek_hi();
            assert_eq!(r.pio_read_hi(), hi, "peek and take agree");
            (hi as u64) << 32 | r.pio_read_lo() as u64
        };
        assert_eq!(dw(), 0x0000_0102_0300_0000);
        assert_eq!(dw(), 0x0000_0000_0004_0506);
        assert_eq!(dw(), 0, "past the end");
    }

    #[test]
    fn a_new_block_disarms_a_finished_write_transfer() {
        let mut r = x_server();
        r.write(reg::FILLMODE, 5 << 22, false);
        r.write(reg::XFRSIZE, 1 << 16 | 1, false);
        block(&mut r, 0, 0, 0, 0);
        assert!(r.transfer_armed().is_some());
        // A glyph block (block type 1 + char stipple, as X sends it): its
        // char data must stipple, not feed the transfer.
        r.write(reg::FILLMODE, 1 << 22 | FILL_CHAR_STIPPLE, false);
        r.write(reg::RED, 0x7 << 12, false);
        block(&mut r, 200, 10, 203, 10);
        assert_eq!(r.transfer_armed(), None);
        r.write(reg::CHAR_H, 0xA000_0000, true);
        assert_eq!([px(&r, 200, 10), px(&r, 201, 10), px(&r, 202, 10)], [7, 0, 7]);
    }

    #[test]
    fn rgb_host_formats_round_trip() {
        for (fmt, v) in [((8, 8), 0x0ABCu64), ((8, 10), 0x7FFF), ((8, 0), 0x00C0_FFEE), ((0, 1), 0xFFF), ((7, 1), 0x1212_3434_5656), ((7, 0), 0x12_3456), ((2, 3), 0x1234_5612), ((8, 1), 0x1212_3434_5656_FFFF)] {
            assert_eq!(to_host(fmt, from_host(fmt, v)), v, "{fmt:?}");
        }
        assert_eq!(from_host((8, 8), 0x0F0), pack_rgb(0, 0xFF, 0));
        // A 12-bit visual's pixel reads back as its top nibbles.
        assert_eq!(to_host((8, 8), 0x50_2020), 0x522);
        assert_eq!(from_host((8, 8), 0x522), 0x55_2222);
        // 8-8-8 host pixels are X pixel values of the visuals, red in 7:0.
        assert_eq!(from_host((8, 0), 0x00_00FF), pack_rgb(0xFF, 0, 0));
    }

    #[test]
    fn a_24_plane_mask_means_rgb_fills() {
        let mut r = x_server();
        r.write(reg::PP1FILLMODE, 0x0C00_6304, false);
        r.write(reg::COLORMASKLSBSA, 0xFF_FFFF, false);
        r.write(reg::FILLMODE, FILL_FAST, false);
        r.write(reg::FILL_COLOR_R, 0x380, false);
        r.write(reg::FILL_COLOR_G, 0x8E0, false);
        r.write(reg::FILL_COLOR_B, 0x8E0, false);
        block(&mut r, 1, 1, 1, 1);
        assert_eq!(px(&r, 1, 1), 0x8E_8E38);
    }

    #[test]
    fn an_all_planes_copy_keeps_24_bit_pixels() {
        let mut r = x_server();
        // A window move's write-back: pixel type 2, every plane enabled,
        // 4-byte host pixels.
        r.write(reg::PP1FILLMODE, 0x0C00_6204, false);
        r.write(reg::COLORMASKLSBSA, 0xFFFF_FFFF, false);
        r.write(reg::FILLMODE, 5 << 22, false);
        r.write(reg::XFRMODE, 0x80, false);
        r.write(reg::XFRSIZE, 1 << 16 | 1, false);
        block(&mut r, 7, 7, 7, 7);
        r.dma_write_line(0, &[0x00, 0x50, 0x50, 0x50]);
        assert_eq!(px(&r, 7, 7), 0x50_5050);
    }

    /// glDrawPixels under the alpha test: a transparent pixel leaves the
    /// framebuffer alone, an opaque one is written (Harbingers of
    /// Destiny's dialogue layer over its 3D scene). Blending applies too.
    #[test]
    fn transfers_pass_the_alpha_test_and_blend() {
        let mut r = x_server();
        r.write(reg::PP1FILLMODE, 0x0C00_6204, false);
        r.write(reg::COLORMASKLSBSA, 0xFFFF_FFFF, false);
        r.write(reg::FILLMODE, 5 << 22, false);
        r.write(reg::XFRMODE, 0x80, false);
        r.write(reg::XFRSIZE, 1 << 16 | 2, false);
        block(&mut r, 7, 7, 8, 7);
        r.dma_write_line(0, &[0xFF, 0x50, 0x50, 0x50, 0xFF, 0x50, 0x50, 0x50]);
        assert_eq!(px(&r, 7, 7) & 0xFF_FFFF, 0x50_5050);
        // glAlphaFunc(GL_GEQUAL, 0.9): ref 0.9 of 4095.
        r.write(reg::AFUNCMODE, 0xE66 << 4 | TEST_ENABLE | 6, false);
        block(&mut r, 7, 7, 8, 7);
        r.dma_write_line(0, &[0x00, 0x11, 0x11, 0x11, 0xFF, 0x22, 0x22, 0x22]);
        assert_eq!(px(&r, 7, 7) & 0xFF_FFFF, 0x50_5050, "transparent pixel written");
        assert_eq!(px(&r, 8, 7) & 0xFF_FFFF, 0x22_2222, "opaque pixel dropped");
        // Alpha test off, blending on (GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA):
        // half alpha mixes 0xD0 into 0x50.
        r.write(reg::AFUNCMODE, 7, false);
        r.write(reg::BLENDFACTOR, BLEND_ENABLE | 5 << 4 | 4, false);
        r.write(reg::XFRSIZE, 1 << 16 | 1, false);
        block(&mut r, 7, 7, 7, 7);
        r.dma_write_line(0, &[0x80, 0xD0, 0xD0, 0xD0]);
        let c = px(&r, 7, 7) & 0xFF;
        assert!((0x8C..=0x94).contains(&c), "blend gave {c:#x}, want about 0x90");
    }

    /// glDrawPixels with the depth test: each pixel takes the raster
    /// position's depth (XFER_Z), passes GL_LESS only over a farther
    /// stored depth, and writes its depth through the depth write mask.
    /// Colour index tests the same way.
    #[test]
    fn transfers_take_the_raster_depth() {
        let mut r = x_server();
        let zbuf = Buffer::new(ZST_PAGE, Kind::Wide, r.reg(reg::DRBSIZE));
        let fy = (SCREEN_H - 1 - 7) as u32;
        let zat = |r: &Rss, x: u32| r.mem.get(&zbuf, x, fy) & 0xFF_FFFF;
        for (pp1, mask, near, far, a, b) in [
            (0x0C00_6204u32, 0xFFFF_FFFFu32, 0x50_5050u32, 0x22_2222u32, [0xFF, 0x50, 0x50, 0x50], [0xFF, 0x22, 0x22, 0x22]),
            (0x0C00_4404, 0xFFF, 0x123, 0x456, [0x01, 0x23, 0, 0], [0x04, 0x56, 0, 0]),
        ] {
            r.write(reg::PP1FILLMODE, pp1, false);
            r.write(reg::COLORMASKLSBSA, mask, false);
            r.write(reg::ZMODE, 0, false);
            r.write(reg::FILLMODE, 5 << 22, false);
            r.write(reg::XFRMODE, if pp1 & 0x700 == 0x200 { 0x80 } else { 0x01 }, false);
            r.write(reg::XFRSIZE, 1 << 16 | 2, false);
            block(&mut r, 7, 7, 8, 7);
            let line: Vec<u8> = if pp1 & 0x700 == 0x200 { [a, a].concat() } else { vec![a[0], a[1], a[0], a[1]] };
            r.dma_write_line(0, &line);
            assert_eq!(px(&r, 7, 7) & mask & 0xFF_FFFF, near, "{pp1:#x}: drawn with the test off");
            // Stored depth 0.25 at x 7, 0.75 at x 8; raster depth 0.5, GL_LESS.
            r.mem.put(&zbuf, 7, fy, 0x40_0000);
            r.mem.put(&zbuf, 8, fy, 0xC0_0000);
            r.write(reg::XFER_Z, 0x80_0000 << 8, false);
            r.write(reg::ZMODE, 0xFF_FFFF << 4 | ZMODE_TEST | 1, false);
            block(&mut r, 7, 7, 8, 7);
            let line: Vec<u8> = if pp1 & 0x700 == 0x200 { [b, b].concat() } else { vec![b[0], b[1], b[0], b[1]] };
            r.dma_write_line(0, &line);
            assert_eq!(px(&r, 7, 7) & mask & 0xFF_FFFF, near, "{pp1:#x}: nearer stored depth kept");
            assert_eq!(px(&r, 8, 7) & mask & 0xFF_FFFF, far, "{pp1:#x}: farther stored depth drawn over");
            assert_eq!((zat(&r, 7), zat(&r, 8)), (0x40_0000, 0x80_0000), "{pp1:#x}: depth written where drawn");
        }
    }

    #[test]
    fn xor_fill_toggles_and_restores() {
        let mut r = x_server();
        r.write(reg::FILLMODE, FILL_FAST, false);
        r.write(reg::FILL_COLOR_R, 0x13, false);
        block(&mut r, 5, 5, 5, 5);
        r.write(reg::PP1FILLMODE, 0x0C00_4504 & !(0xF << 26) | 6 << 26, false);
        r.write(reg::FILL_COLOR_R, 0x0F, false);
        block(&mut r, 5, 5, 5, 5);
        assert_eq!(px(&r, 5, 5), 0x13 ^ 0x0F);
        block(&mut r, 5, 5, 5, 5);
        assert_eq!(px(&r, 5, 5), 0x13);
    }

    #[test]
    fn stippled_line_skips_zero_bits() {
        let mut r = x_server();
        r.write(reg::FILLMODE, FILL_LINE_STIPPLE, false);
        r.write(reg::RED, 0x9 << 12, false);
        r.write(reg::LINE_STIPPLE, 0xAAAA_AAAA, false);
        r.write(reg::IR_ALIAS, 0x15, false);
        r.write(reg::LINE_START, 300 << 16 | 40, false);
        r.write(reg::LINE_END, 303 << 16 | 40, true);
        assert_eq!((300..304).map(|x| px(&r, x, 40)).collect::<Vec<_>>(), [9, 0, 9, 0]);
    }

    /// What the IRIX desktop sends to shade an icon: fill mode 0x60 (line
    /// stipple, opaque), the foreground in RED, the background in BG_COLOR.
    /// Both colours land; nothing underneath shows through.
    #[test]
    fn opaque_stippled_line_draws_zero_bits_in_the_background_colour() {
        let mut r = x_server();
        r.write(reg::FILLMODE, FILL_LINE_STIPPLE | FILL_LINE_STIPPLE_OPAQUE, false);
        r.write(reg::RED, 0xF << 12, false);
        r.write(reg::BG_COLOR, 0x7, false);
        r.write(reg::LINE_STIPPLE, 0xAAAA_AAAA, false);
        r.write(reg::IR_ALIAS, 0x15, false);
        r.write(reg::LINE_START, 300 << 16 | 40, false);
        r.write(reg::LINE_END, 303 << 16 | 40, true);
        assert_eq!((300..304).map(|x| px(&r, x, 40)).collect::<Vec<_>>(), [0xF, 7, 0xF, 7]);
    }

    /// In RGB modes the background is three 12-bit components across two
    /// registers, red lowest like the packed colour. The values are the
    /// syserrpanel stop sign from a trace of the desktop repainting its
    /// Icon Catalog: red 0xf0 dithered with a light red (0xc0, 0x70, 0x70),
    /// which hardware shows as a red sign.
    #[test]
    fn opaque_stipple_background_in_rgb_modes() {
        let mut r = x_server();
        r.write(reg::PP1FILLMODE, 0x0C00_4004, false); // RGB pixel type
        r.write(reg::COLORMASKLSBSA, 0xFFF, false);
        r.write(reg::FILLMODE, FILL_LINE_STIPPLE | FILL_LINE_STIPPLE_OPAQUE, false);
        r.write(reg::PACKEDCOLOR, 0xF0, false);
        r.write(reg::BG_COLOR, 0x700_C00, false);
        r.write(reg::BG_COLOR_BLUE, 0x700, false);
        r.write(reg::LINE_STIPPLE, 0xAAAA_AAAA, false);
        r.write(reg::IR_ALIAS, 0x15, false);
        r.write(reg::LINE_START, 300 << 16 | 40, false);
        r.write(reg::LINE_END, 301 << 16 | 40, true);
        assert_eq!(px12(&r, 300, 40), 0xFF);
        assert_eq!(px12(&r, 301, 40), pack_rgb(0xCC, 0x77, 0x77), "expanded RGB444 background");
    }

    /// The syserrpanel stop sign as traced from 4Dwm (testdata): every
    /// pixel of the dithered sign is red or light red, half each, never the
    /// green the old background decode gave.
    #[test]
    fn syserrpanel_stop_sign_trace_dithers_red() {
        let mut r = x_server();
        for line in include_str!("testdata/syserrpanel_stop_sign.txt").lines() {
            let mut f = line.split_whitespace();
            let Some(name) = f.next().filter(|n| !n.starts_with('#')) else { continue };
            let reg = REG_NAMES.iter().position(|&n| n == name).unwrap_or_else(|| panic!("register {name}"));
            let val = u32::from_str_radix(f.next().unwrap().trim_start_matches("0x"), 16).unwrap();
            r.write(reg as u32, val, f.next() == Some("x"));
        }
        let buf = r.target();
        let (red, light) = (pack_rgb(0xFF, 0, 0), pack_rgb(0xCC, 0x77, 0x77));
        let (mut n_red, mut n_light) = (0u32, 0u32);
        for y in 266..=294 {
            for x in 740..800 {
                // Draw field 2, mask 0xFFF000: buffer B, the high half.
                match r.mem.get(&buf, x, 767 - y) as u32 {
                    0 => {}
                    p if p & 0xFFF != 0 => panic!("({x}, {y}) wrote buffer A: {p:#08x}"),
                    p if from_rgb12(p >> 12) == red => n_red += 1,
                    p if from_rgb12(p >> 12) == light => n_light += 1,
                    p => panic!("({x}, {y}) is {p:#08x}, not red or light red"),
                }
            }
        }
        assert!(n_red > 200 && n_red.abs_diff(n_light) < 10, "red {n_red}, light red {n_light}");
    }

    /// Block type 0 is a fill in the iterated colour, drawn at once (the
    /// kernel's boot gradient: one block per line, no char data).
    #[test]
    fn block_type_0_fills_at_once() {
        let mut r = x_server();
        r.write(reg::FILLMODE, 0x18000, false);
        r.write(reg::RED, 0xDE << 12, false);
        block(&mut r, 10, 30, 12, 30);
        assert_eq!((10..14).map(|x| px(&r, x, 30)).collect::<Vec<_>>(), [0xDE, 0xDE, 0xDE, 0]);
    }

    /// An opaque char stipple draws its 0 bits in the background colour.
    #[test]
    fn opaque_char_stipple_draws_the_background() {
        let mut r = x_server();
        r.write(reg::FILLMODE, 1 << 22 | FILL_CHAR_STIPPLE | FILL_CHAR_STIPPLE_OPAQUE, false);
        r.write(reg::RED, 0x7 << 12, false);
        r.write(reg::BG_COLOR, 0x3, false);
        block(&mut r, 200, 10, 203, 10);
        r.write(reg::CHAR_H, 0xA000_0000, true);
        assert_eq!((200..205).map(|x| px(&r, x, 10)).collect::<Vec<_>>(), [7, 3, 7, 3, 0]);
    }

    /// X PolyPoint: IR opcode 4, then each execute of xline_xystarti draws
    /// one pixel there.
    #[test]
    fn points_draw_at_the_line_start_register() {
        let mut r = x_server();
        r.write(reg::RED, 0x5 << 12, false);
        r.write(reg::IR_ALIAS, 0x4, false);
        r.write(reg::LINE_START, 1205 << 16 | 174, true);
        r.write(reg::LINE_START, 1204 << 16 | 176, true);
        assert_eq!((px(&r, 1205, 174), px(&r, 1204, 176), px(&r, 1204, 174)), (5, 5, 0));
    }

    /// Fill mode bit 10 (X's CapNotLast) leaves the end point out.
    #[test]
    fn skip_last_leaves_the_end_point_out() {
        let mut r = x_server();
        r.write(reg::FILLMODE, FILL_LINE_SKIP_LAST, false);
        r.write(reg::RED, 0x9 << 12, false);
        r.write(reg::IR_ALIAS, 0x15, false);
        r.write(reg::LINE_START, 300 << 16 | 40, false);
        r.write(reg::LINE_END, 303 << 16 | 40, true);
        assert_eq!((300..305).map(|x| px(&r, x, 40)).collect::<Vec<_>>(), [9, 9, 9, 0, 0]);
    }

    /// Screen masks 1-4: each enabled one must pass (inside or outside, per
    /// its window mode bit).
    #[test]
    fn screen_masks_combine() {
        let mut r = x_server();
        r.write(reg::FILLMODE, FILL_FAST, false);
        r.write(reg::FILL_COLOR_R, 0x7, false);
        // Mask 1: keep inside x 10..20; mask 3: keep outside x 14..15.
        r.write(reg::CLIP_X, 10 << 16 | 20, false);
        r.write(reg::CLIP_Y, 1023, false);
        r.write(reg::CLIP_X + 4, 14 << 16 | 15, false);
        r.write(reg::CLIP_Y + 4, 1023, false);
        r.write(reg::CLIP_MODE, 0x1 | 0x10 | 0x4, false);
        block(&mut r, 0, 5, 30, 5);
        let drawn: Vec<usize> = (0..31).filter(|&x| px(&r, x, 5) == 7).collect();
        assert_eq!(drawn, [10, 11, 12, 13, 16, 17, 18, 19, 20]);
    }

    /// Clip-ID drawing (draw field 0x50) writes the fill colour's low two
    /// bits under pp1winmode bits 11:10, not the colour planes; CIDmatch
    /// (bits 7:4, one bit per ID) limits other drawing to the IDs it names,
    /// and with no bit set nothing is checked.
    #[test]
    fn clipping_id_writes_masks_and_match() {
        let mut r = x_server();
        r.write(reg::FILLMODE, FILL_FAST, false);
        r.write(reg::PP1FILLMODE, 0x142600, false);
        r.write(reg::PP1WINMODE, 0xC00, false);
        r.write(reg::FILL_COLOR_R, 7, false);
        block(&mut r, 10, 5, 12, 5);
        assert_eq!(px(&r, 10, 5), 0, "CID drawing keeps colour planes");
        assert_eq!(r.cid[1018 * WIDTH + 10], 3, "two clip-ID planes");
        r.write(reg::PP1WINMODE, 0x400, false);
        r.write(reg::FILL_COLOR_R, 0, false);
        block(&mut r, 10, 5, 10, 5);
        assert_eq!(r.cid[1018 * WIDTH + 10], 2, "plane 0 alone written");
        r.write(reg::PP1WINMODE, 0xC00, false);
        block(&mut r, 11, 5, 11, 5);

        r.write(reg::PP1FILLMODE, 0x0C00_4504, false);
        r.write(reg::COLORMASKLSBSA, 0xFF, false);
        // IDs now 2, 0, 3 at x 10, 11, 12.
        r.write(reg::PP1WINMODE, 1 << (4 + 2) | 1 << (4 + 3), false);
        r.write(reg::FILL_COLOR_R, 0x55, false);
        block(&mut r, 10, 5, 12, 5);
        assert_eq!((px(&r, 10, 5), px(&r, 11, 5), px(&r, 12, 5)), (0x55, 0, 0x55));
        r.write(reg::PP1WINMODE, 0xC00, false);
        block(&mut r, 11, 5, 11, 5);
        assert_eq!(px(&r, 11, 5), 0x55, "no CIDmatch bit: no check");
    }

    /// Without the opaque bit, BG_COLOR plays no part.
    #[test]
    fn transparent_stipple_ignores_the_background_colour() {
        let mut r = x_server();
        r.write(reg::FILLMODE, FILL_LINE_STIPPLE, false);
        r.write(reg::RED, 0xF << 12, false);
        r.write(reg::BG_COLOR, 0x7, false);
        r.write(reg::LINE_STIPPLE, 0x5555_5555, false);
        r.write(reg::IR_ALIAS, 0x15, false);
        r.write(reg::LINE_START, 300 << 16 | 40, false);
        r.write(reg::LINE_END, 303 << 16 | 40, true);
        assert_eq!((300..304).map(|x| px(&r, x, 40)).collect::<Vec<_>>(), [0, 0xF, 0, 0xF]);
    }
}

/// The armed transfer's shape, for the trace.
fn xfer_desc(r: &Rss) -> String {
    let mode = r.reg(reg::XFRMODE);
    format!("{}x? bpp={} fmt=({}, {}) begin={} stride_skip={}",
        r.reg(reg::XFRSIZE) & 0xFFFF, bytes_per_pixel(mode), (mode >> 4) & 0xF, mode & 0xF, (mode >> 8) & 7, (mode >> 14) & 0x1FF)
}
