//! Texture look-up: the texel layouts (subtiled or plain rows), where mip
//! levels sit in the texture TLB, and sampling with filtering.

use super::re_reg::*;
use super::tiles::{entry_index, RegFile};
use crate::mem::RamWindow;

/// A texture as the rendering engine samples it: its base level's size, how
/// it wraps, and where its texels are. Worked out from perfly, whose hubcap
/// tile matches hubcap.rgb texel for texel this way (the spec leaves texel
/// look-up "TBD"):
///
/// - s and t are 1.14 fixed point once divided by q (16384 is the whole
///   map: perfly's hubcap centre is s 24399, t 24900, 0.49 and 0.52 once
///   repeated); u = s * width / 16384, width = 1 << the format's u wrap shift.
/// - Texels sit in 64 KB tiles laid out like frame-buffer tiles, 128 lines
///   of 512 bytes, in 32-byte blocks of four rows: see `subtile_offset`.
///   16-bit texels are A1R5G5B5, 32-bit ones RGBA8 with R high (o2gltest's
///   self-describing 64 x 64 map, 2026-10-19). Bits past those for maps over
///   128 rows are a guess.
/// - The base level is at the first valid entry of the texture TLB (88 for
///   perfly's 128 x 128 and 128 x 64 maps; levels 1 and up follow at 92 and
///   93, unused here: no mipmapping yet).
pub(super) struct Texture {
    pub(super) w: u32,
    pub(super) h: u32,
    pub(super) repeat_s: bool,
    pub(super) repeat_t: bool,
    pub(super) linear: bool,
    pub(super) base: usize,
    /// Bytes a texel: 2 (see `texel16`) or 4 (RGBA8, R high).
    pub(super) bpt: u32,
    /// Texture.mode 23:20: 1 RGB, 2 RGBA, 4 RGBA4, 5 ALPHA, 6 INTENSITY,
    /// 7 LUMINANCE, 8 LUMINANCE_ALPHA.
    pub(super) typ: u32,
    /// The base level counted from 1024 x 1024 (Texture.mode 17:14; 4 for
    /// 64 x 64), the last level below it (13:10), and the minification
    /// filter (9:7: NEAREST, LINEAR, then the four MIPMAP ones).
    pub(super) map_level: u32,
    pub(super) max_level: u32,
    pub(super) min_filter: u32,
    /// Texture.mode bit 24: texels in the subtiled layout (`subtile_offset`)
    /// that glTexImage loads use. Clear, a tile holds plain 512-byte rows,
    /// as a frame buffer's do: a DM pbuffer textured in place, or any map
    /// loaded with GLCRMTEXUSEONCE set (the real O2 draws both alike).
    pub(super) subtiled: bool,
    /// Bilinear weight bits and the filtered-texel cut (`TEX_WEIGHT_BITS` /
    /// `TEX_TRUNC`), taken when the texture is decoded: the monitor's
    /// `re texbits` between primitives, not mid-primitive.
    pub(super) wbits: u32,
    pub(super) trunc: u32,
}

/// Where absolute mip level `a` (0 = 1024 x 1024) starts, as a byte address
/// in texture-TLB space (entry << 16 | offset). Levels are not packed after
/// their texture: each size has its own place, the same for every texture.
/// 128 is at entry 88 (perfly); 64 at entry 92 and the smaller ones in 92
/// and 93 at fixed offsets, read off o2gltest's map with a solid colour a
/// level (2026-10-19). 1024, 512 and 256 (entries 0, 64, 80) are where a
/// 32-bit level of that size would fit before 88: unconfirmed.
pub(super) fn mip_level_addr(a: u32) -> u64 {
    let at = |entry: u64, off: u64| entry << 16 | off;
    match a {
        0 => at(0, 0),
        1 => at(64, 0),
        2 => at(80, 0),
        3 => at(88, 0),
        4 => at(92, 0),
        5 => at(93, 0x8000),
        6 => at(92, 0xc000),
        7 => at(93, 0xe000),
        8 => at(93, 0xf000),
        9 => at(93, 0xf800),
        _ => at(93, 0xfc00),
    }
}

/// Byte offset within its 64 KB tile of the texel at byte column `bx`
/// (x times the texel size) and row `y` of a subtiled texture map. One
/// layout for 16- and 32-bit texels: byte column bits 2:0, then y 1:0,
/// byte column 6:3, y 5:4, y 3:2, byte column 8:7, y 6. A tile is 512 bytes
/// by 128 rows; past that, `subtile_step` says which tile. Solved from
/// IRIX's textures (the spec leaves texel look-up "TBD"): every texel of a
/// 64x64 RGBA8 map that encodes its own coordinates, and the 16-bit maps
/// before.
pub(super) fn subtile_offset(bx: u32, y: u32) -> u32 {
    (bx & 7) | (y & 3) << 3 | ((bx >> 3) & 15) << 5 | ((y >> 4) & 3) << 9 | ((y >> 2) & 3) << 11
        | ((bx >> 7) & 3) << 13 | ((y >> 6) & 1) << 15
}

/// The tile, counted in texture-TLB entries from a level's first, holding
/// byte column `bx` and row `y`: a level's tiles form a grid, the next
/// 512-byte column one entry on and the next 128 rows `stride` on. Quake 2's
/// maps show it: 256 x 128 RGBA8 in entries 80 and 81, 256 x 256 RGBA8 in
/// 80, 81, 84 and 85, 256 x 256 16-bit in 80 and 84.
pub(super) fn subtile_step(bx: u32, y: u32, stride: u32) -> u32 {
    (bx >> 9) + (y >> 7) * stride
}

/// A 16-bit texel of type `typ` (Texture.mode 23:20) as R, G, B, A, 0-255
/// (spec figure 7-7): RGBA4 has R in the top nibble, LUMINANCE_ALPHA L in
/// the high byte and A in the low, and RGB and RGBA are A1R5G5B5. The
/// spec draws no 16-bit luminance, intensity or alpha texel; they are taken
/// to sit where LA8's L and A do (a guess: L and I high, A low). A channel
/// the type lacks reads as 255; `Texture::has_rgb` and `has_alpha` say
/// which the texture function uses.
pub(super) fn texel16(typ: u32, p: u32) -> [u32; 4] {
    let (hi, lo) = (p >> 8, p & 0xff);
    match typ {
        4 => [12, 8, 4, 0].map(|sh| ((p >> sh) & 15) * 17),
        5 => [255, 255, 255, lo],
        6 => [hi, hi, hi, hi],
        7 => [hi, hi, hi, 255],
        8 => [hi, hi, hi, lo],
        _ => {
            let c = |v: u32| (v << 3) | (v >> 2);
            [c((p >> 10) & 31), c((p >> 5) & 31), c(p & 31), if p & 0x8000 != 0 { 255 } else { 0 }]
        }
    }
}

impl Texture {
    pub(super) fn from_regs<R: RegFile + ?Sized>(r: &R) -> Option<Texture> {
        let g = |off: u32| r[(off / 4) as usize];
        let mode = g(TEX_MODE);
        let (typ, depth) = ((mode >> 20) & 15, (mode >> 18) & 3);
        // RGBA4 and LA8 come only 16 bits wide (spec figure 7-7); so do
        // alpha, intensity and luminance alone, as IRIX uses them (bzflag's
        // and Macau's maps), laid out as LA8 (see `texel16`).
        if !matches!((typ, depth), (1 | 2, 1 | 2) | (4..=8, 1)) {
            return None;
        }
        let fmt_hi = g(TEX_FORMAT);
        let (uw, vw) = ((fmt_hi >> 4) & 15, fmt_hi & 15);
        let base = (0..112).find(|&i| r.tlb_entry(entry_index(TLB_TEX, i as u32)) & 0x8000 != 0)?;
        Some(Texture {
            w: 1 << uw,
            h: 1 << vw,
            repeat_s: (mode >> 4) & 3 == 1,
            repeat_t: (mode >> 2) & 3 == 1,
            linear: mode & (1 << 6) != 0,
            base,
            bpt: if depth == 2 { 4 } else { 2 },
            typ,
            map_level: (mode >> 14) & 15,
            max_level: (mode >> 10) & 15,
            min_filter: (mode >> 7) & 7,
            subtiled: mode & (1 << 24) != 0,
            wbits: TEX_WEIGHT_BITS.load(std::sync::atomic::Ordering::Relaxed).clamp(1, 16),
            trunc: TEX_TRUNC.load(std::sync::atomic::Ordering::Relaxed),
        })
    }

    /// Whether the minification filter uses mip levels.
    pub(super) fn mipmapped(&self) -> bool {
        self.min_filter >= 2
    }

    /// The texel at integer (u, v) of mip level `level` (0 = the base),
    /// wrapped or clamped, as R, G, B, A.
    pub(super) fn texel<R: RegFile + ?Sized>(&self, r: &R, mem: &RamWindow, level: u32, u: i64, v: i64) -> [u32; 4] {
        let (w, h) = ((self.w >> level).max(1), (self.h >> level).max(1));
        // A repeating axis wraps by its power-of-two mask, not a division.
        let wrap = |c: i64, n: u32, rep: bool| if rep { (c & (n as i64 - 1)) as u32 } else { c.clamp(0, n as i64 - 1) as u32 };
        let (u, v) = (wrap(u, w, self.repeat_s), wrap(v, h, self.repeat_t));
        // A map of 64 x 64 or less sits where its size's level of a full
        // pyramid would, entry and offset (a 32 x 32 map at 0x8000 of entry
        // 93, as IRIX loads it), whichever of the two entries are valid.
        // Larger maps start at their first valid entry.
        let start = if level == 0 && self.map_level < 4 {
            (self.base as u64) << 16
        } else {
            mip_level_addr(self.map_level + level)
        };
        // Grid rows are 4 entries for 256 and 512 (Quake 2's 256 maps);
        // 1024 would need 8 (64 entries for 8 rows of tiles): unconfirmed.
        let stride = if self.map_level + level == 0 { 8 } else { 4 };
        let bx = u * self.bpt;
        let in_tile = if self.subtiled { subtile_offset(bx & 511, v & 127) } else { (v & 127) * 512 + (bx & 511) };
        let addr = start + ((subtile_step(bx, v, stride) as u64) << 16) + in_tile as u64;
        let (entry, byte) = ((addr >> 16) as usize, (addr & 0xffff) as usize);
        // Past the texture TLB and the clip-ID TLB after it: nothing.
        if entry >= 128 {
            return [0; 4];
        }
        let n = self.bpt as usize;
        let Some(o) = r.tile_base(mem, entry_index(TLB_TEX, entry as u32)).map(|b| b + byte) else {
            return [0; 4];
        };
        // One aligned load: a texel's bytes are aligned to its size in
        // the tile (byte columns are texel multiples, tiles 64 KB).
        let p = mem.get_be(o, n as u32);
        if n == 4 {
            return [(p >> 24) & 0xff, (p >> 16) & 0xff, (p >> 8) & 0xff, p & 0xff];
        }
        texel16(self.typ, p)
    }

    /// Whether the map's texels carry alpha (RGBA, RGBA4, ALPHA,
    /// INTENSITY, LUMINANCE_ALPHA): without, the fragment's alpha stays, as
    /// in OpenGL.
    pub(super) fn has_alpha(&self) -> bool {
        matches!(self.typ, 2 | 4 | 5 | 6 | 8)
    }

    /// Whether the map's texels carry colour: an ALPHA map leaves the
    /// fragment's colour alone.
    pub(super) fn has_rgb(&self) -> bool {
        self.typ != 5
    }

    /// Level `level` at (s, t), bilinear or nearest, as R, G, B, A in 8.8.
    /// s and t are in 2^-30 of the map (1.14 with 16 more fraction bits,
    /// `tex_coord`). IRIX's GL hands the engine coordinates 1.0 (16384)
    /// past the map's own: the map runs from 1.0 to 2.0. Repeating maps
    /// never showed it; a clamped one read every texel off its far edge
    /// (distort's whole picture one tan, Quake 3's lightmaps black), and
    /// perfly's hubcap centre is s 1.49, not 0.49.
    ///
    /// Nearest takes the texel the coordinate falls in. Bilinear weighs the
    /// four around the sample point (half a texel back) by its fraction kept
    /// to `TEX_WEIGHT_BITS` bits.
    pub(super) fn sample_level<R: RegFile + ?Sized>(&self, r: &R, mem: &RamWindow, level: u32, linear: bool, s: i64, t: i64) -> [u32; 4] {
        let (w, h) = ((self.w >> level).max(1) as i64, (self.h >> level).max(1) as i64);
        // In texels with 16 fraction bits.
        let (u, v) = (((s - (16384 << 16)) * w) >> 14, ((t - (16384 << 16)) * h) >> 14);
        if !linear {
            return self.texel(r, mem, level, u >> 16, v >> 16).map(|c| c << 8);
        }
        let (u, v) = (u - (1 << 15), v - (1 << 15));
        let bits = self.wbits;
        let one = 1u32 << bits;
        let (fu, fv) = (((u & 0xffff) >> (16 - bits)) as u32, ((v & 0xffff) >> (16 - bits)) as u32);
        let (u0, v0) = (u >> 16, v >> 16);
        let tx = |du: i64, dv: i64| self.texel(r, mem, level, u0 + du, v0 + dv);
        let (a, b, c, d) = (tx(0, 0), tx(1, 0), tx(0, 1), tx(1, 1));
        std::array::from_fn(|k| {
            let top = (a[k] * (one - fu) + b[k] * fu) as u64;
            let bot = (c[k] * (one - fu) + d[k] * fu) as u64;
            (((top * (one - fv) as u64 + bot * fv as u64) << 8) >> (2 * bits)) as u32
        })
    }

    /// The map at (s, t) (`sample_level`'s units) with level of detail
    /// `lod` in sixteenths (`CrimeRe::tex_lod`): the magnification filter at
    /// or below 0, the minification filter above, choosing or blending mip
    /// levels. R, G, B, A in 8.8.
    ///
    /// As the real O2 does (test/gltest/lodtest.c): NEAREST levels switch
    /// at half a level, (lod + 8) / 16; MIPMAP_LINEAR blends the two levels
    /// either side in the lod's sixteenths (255, 247, 239, ... from a 255
    /// level towards a 127 one).
    pub(super) fn sample<R: RegFile + ?Sized>(&self, r: &R, mem: &RamWindow, s: i64, t: i64, lod: i64) -> [u32; 4] {
        let c = self.sample_filtered(r, mem, s, t, lod);
        if self.trunc != 0 { c.map(|v| v & !0xff) } else { c }
    }

    fn sample_filtered<R: RegFile + ?Sized>(&self, r: &R, mem: &RamWindow, s: i64, t: i64, lod: i64) -> [u32; 4] {
        if lod <= 0 || !self.mipmapped() {
            let linear = if lod <= 0 { self.linear } else { self.min_filter == 1 };
            return self.sample_level(r, mem, 0, linear, s, t);
        }
        let last = self.max_level as i64;
        // 2, 4: NEAREST within a level; 3, 5: LINEAR. 2, 3: the nearest
        // level; 4, 5: the two either side, blended.
        let linear = matches!(self.min_filter, 3 | 5);
        if self.min_filter <= 3 {
            let level = ((lod + 8) >> 4).clamp(0, last) as u32;
            return self.sample_level(r, mem, level, linear, s, t);
        }
        let l0 = (lod >> 4).clamp(0, last);
        let l1 = (l0 + 1).min(last);
        let f = (lod - 16 * l0).clamp(0, 16) as u32;
        let (mut a, mut b) = (self.sample_level(r, mem, l0 as u32, linear, s, t), self.sample_level(r, mem, l1 as u32, linear, s, t));
        if self.trunc == 2 {
            (a, b) = (a.map(|v| v & !0xff), b.map(|v| v & !0xff));
        }
        std::array::from_fn(|k| (a[k] * (16 - f) + b[k] * f) >> 4)
    }
}

/// Where a filtered texel loses its fraction (8.8 to 8 bits): 0 nowhere,
/// 1 after the mip blend, 2 at each level and after the blend;
/// `re texbits N frac|trunc|level`.
/// The real O2 cuts after the blend (`clanker/devices/o2-mip-lod-and-filtering.md`).
pub(super) static TEX_TRUNC: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1);
/// How the texture env divides: 0 to nearest, 1 truncated; `re texenv`.
pub(super) static TEX_ENV_TRUNC: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Bits of a bilinear weight (`Texture::sample_level`); `re texbits`. The
/// real O2's are 4: every texwrap case matches with 4, half with 5 to 8.
pub(super) static TEX_WEIGHT_BITS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(4);

/// A texture coordinate from its steppers' values: s/q (or t/q) after the
/// divider drops their low 12 bits (`CrimeRe::persp_q`), times the scale
/// flag's 16 or 1, in 2^-30 of the map.
pub(super) fn tex_coord(num: i64, q: i64, scale: i64) -> i64 {
    let n = (num * scale) << 16;
    // The floor quotient from a double reciprocal estimate, corrected
    // in integers — the JIT's `tex_coord`, so both agree exactly. The
    // estimate is within a couple of the true quotient, and past 2^50
    // (where it may not be) the exact division runs.
    let ad = q.unsigned_abs();
    let nn = if q < 0 { n.wrapping_neg() } else { n };
    let qf = nn as f64 * (1.0 / ad as f64);
    if !(qf.abs() < (1u64 << 50) as f64) || q == i64::MIN {
        let d = n / q;
        return if (n % q != 0) && ((n < 0) != (q < 0)) { d - 1 } else { d };
    }
    let ad = ad as i64;
    let mut qq = qf as i64;
    for _ in 0..2 {
        let r = nn.wrapping_sub(qq.wrapping_mul(ad));
        qq -= (r < 0) as i64;
        qq += (r >= ad) as i64;
    }
    qq
}

/// `tex_coord`'s division, `n` already scaled, for the JIT's tests.
#[cfg(any(test, feature = "test-support"))]
pub(super) fn tex_coord_wrapping(n: i64, q: i64) -> i64 {
    let d = n / q;
    if (n % q != 0) && ((n < 0) != (q < 0)) { d - 1 } else { d }
}

impl Texture {
    /// The render state's context fields for this texture.
    pub(super) fn fill_sctx<R: RegFile + ?Sized>(&self, r: &R, tiles: &super::tiles::Tiles, s: &mut super::jit::SCtx) {
        let g = |off: u32| r[(off / 4) as usize];
        s.tex_tiles = tiles.tex_bases();
        s.uw = self.w.trailing_zeros() as i64;
        s.vw = self.h.trailing_zeros() as i64;
        s.max_level = self.max_level as i64;
        let env = g(TEX_ENV_COLOR);
        s.envc = [env >> 24, (env >> 16) & 0xff, (env >> 8) & 0xff, env & 0xff];
        for level in 0..16u32 {
            // As `texel` places a level.
            s.lvl_start[level as usize] = (if level == 0 && self.map_level < 4 { (self.base as u64) << 16 } else { mip_level_addr(self.map_level + level) }) as u32;
            s.lvl_stride[level as usize] = if self.map_level + level == 0 { 8 } else { 4 };
        }
    }

    /// The fragment JIT's key for this texture: whether the sample depends
    /// on the level of detail, among the rest.
    pub(super) fn jit_key<R: RegFile + ?Sized>(&self, r: &R) -> super::jit::TexKey {
        use std::sync::atomic::Ordering::Relaxed;
        let g = |off: u32| r[(off / 4) as usize];
        super::jit::TexKey {
            typ: self.typ as u8,
            bpt: self.bpt as u8,
            repeat_s: self.repeat_s,
            repeat_t: self.repeat_t,
            mag_linear: self.linear,
            min_filter: self.min_filter as u8,
            subtiled: self.subtiled,
            env: (g(TEX_MODE) & 3) as u8,
            trunc: match TEX_TRUNC.load(Relaxed) {
                0 => 0,
                2 => 2,
                _ => 1,
            },
            env_trunc: TEX_ENV_TRUNC.load(Relaxed),
            wbits: TEX_WEIGHT_BITS.load(Relaxed).clamp(1, 16) as u8,
            lod: self.mipmapped() || self.linear != (self.min_filter == 1),
        }
    }
}
