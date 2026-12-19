//! The kernels in Rust, for rustc to compile ahead of time: the same block
//! kernels as the Cranelift emitter (`kernels.rs`, `tex.rs`, the stages in
//! `compiler.rs`), operation for operation, as functions of the key.
//!
//! Every function here is `#[inline(always)]` and takes the key by value.
//! A wrapper that calls one with a `const` key (`shapes.rs`, generated)
//! gets the whole pipeline inlined with the key's fields as constants, so
//! LLVM folds away every stage the key leaves out, as the Cranelift
//! emitter does at compile time, and then optimises what is left as it
//! does any Rust. The same functions called with a key read at run time
//! (`tri_dyn`) are the slow but complete instance the tests sweep against
//! the interpreter.
//!
//! The arithmetic is the emitter's, to the bit: 64-bit values that wrap,
//! unsigned compares, shifts and divisions where it uses them, and shift
//! amounts taken modulo 64 as Cranelift's are.

use super::{Ctx, DITHER_NIBBLES, CtxPlane, LineKey, Nar, OutKey, PaintKey, SCtx, TexKey, TriKey};

// ── arithmetic as Cranelift does it ─────────────────────────────────────────

#[inline(always)]
fn ushr(v: i64, n: i64) -> i64 {
    (v as u64).wrapping_shr(n as u32) as i64
}

#[inline(always)]
fn shl(v: i64, n: i64) -> i64 {
    v.wrapping_shl(n as u32)
}

#[inline(always)]
fn umin(a: i64, b: i64) -> i64 {
    (a as u64).min(b as u64) as i64
}

#[inline(always)]
fn umax(a: i64, b: i64) -> i64 {
    (a as u64).max(b as u64) as i64
}

#[inline(always)]
fn udiv(a: i64, b: i64) -> i64 {
    ((a as u64) / (b as u64)) as i64
}

#[inline(always)]
fn clamp(v: i64, lo: i64, hi: i64) -> i64 {
    v.max(lo).min(hi)
}

#[inline(always)]
fn mul(a: i64, b: i64) -> i64 {
    a.wrapping_mul(b)
}

#[inline(always)]
fn add(a: i64, b: i64) -> i64 {
    a.wrapping_add(b)
}

#[inline(always)]
fn sub(a: i64, b: i64) -> i64 {
    a.wrapping_sub(b)
}

/// `E::cmp`: `a` against `b` by test function `f`, unsigned.
#[inline(always)]
fn cmp(f: u8, a: i64, b: i64) -> bool {
    let (a, b) = (a as u64, b as u64);
    match f {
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

// ── memory ──────────────────────────────────────────────────────────────────

/// The memory window's base and the two contexts.
#[derive(Clone, Copy)]
struct M<'a> {
    base: *mut u8,
    s: &'a SCtx,
    c: &'a Ctx,
}

impl M<'_> {
    /// `E::addr`: host address of the `n`-byte item at guest offset `p`.
    #[inline(always)]
    fn addr(&self, p: i64, n: u32) -> *mut u8 {
        let p = match n {
            1 => p ^ 3,
            2 => p ^ 2,
            _ => p,
        };
        self.base.wrapping_offset(p as isize)
    }

    /// `E::load_host`.
    #[inline(always)]
    unsafe fn load_host(a: *const u8, n: u32) -> i64 {
        // SAFETY: the caller's address is in mapped memory.
        unsafe {
            match n {
                1 => *a as i64,
                2 => (a as *const u16).read_unaligned() as i64,
                _ => (a as *const u32).read_unaligned() as i64,
            }
        }
    }

    #[inline(always)]
    unsafe fn load_px(&self, p: i64, n: u32) -> i64 {
        // SAFETY: as `load_host`.
        unsafe { Self::load_host(self.addr(p, n), n) }
    }

    #[inline(always)]
    unsafe fn store_px(&self, p: i64, n: u32, v: i64) {
        let a = self.addr(p, n);
        // SAFETY: the caller's address is in the block's mapped tile.
        unsafe {
            match n {
                1 => *a = v as u8,
                2 => (a as *mut u16).write_unaligned(v as u16),
                _ => (a as *mut u32).write_unaligned(v as u32),
            }
        }
    }
}

/// A context's four u32 channels as values.
#[inline(always)]
fn wide4(v: [u32; 4]) -> [i64; 4] {
    [v[0] as i64, v[1] as i64, v[2] as i64, v[3] as i64]
}

// The stages below avoid closures, `array::from_fn` and `array::map` on
// the pixel path: LLVM does not always inline a closure, and one that is
// not inlined runs with the key no longer a constant, every stage present.

// ── the shared stages (`compiler.rs`) ───────────────────────────────────────

#[inline(always)]
fn channel(v: i64) -> i64 {
    clamp(v >> 12, 0, 255)
}

#[inline(always)]
fn fog_rgb(f: i64, fogc: [i64; 4], c: [i64; 4]) -> [i64; 4] {
    let f8 = clamp(f >> 12, 0, 255);
    [fog_ch(f8, fogc[0], c[0]), fog_ch(f8, fogc[1], c[1]), fog_ch(f8, fogc[2], c[2]), c[3]]
}

#[inline(always)]
fn fog_ch(f8: i64, fc: i64, c: i64) -> i64 {
    let q = mul(f8, sub(c, fc)).wrapping_div(255);
    clamp(add(fc, q), 0, 255)
}

#[inline(always)]
fn blend(func: u16, k: [i64; 4], s: [i64; 4], d: [i64; 4]) -> [i64; 4] {
    [blend_ch(func, 0, k, s, d), blend_ch(func, 1, k, s, d), blend_ch(func, 2, k, s, d), blend_ch(func, 3, k, s, d)]
}

/// Blend factor `code` for channel `i`, `other` the opposite colour.
#[inline(always)]
fn blend_factor(code: u32, other: &[i64; 4], i: usize, k: &[i64; 4], s: &[i64; 4], d: &[i64; 4]) -> i64 {
    match code {
        0 => 0,
        1 => 255,
        2 => other[i],
        3 => sub(255, other[i]),
        4 => s[3],
        5 => sub(255, s[3]),
        6 => d[3],
        7 => sub(255, d[3]),
        8 => k[i],
        9 => sub(255, k[i]),
        10 => k[3],
        11 => sub(255, k[3]),
        12 if i < 3 => umin(s[3], sub(255, d[3])),
        _ => 255,
    }
}

#[inline(always)]
fn blend_ch(func: u16, i: usize, k: [i64; 4], s: [i64; 4], d: [i64; 4]) -> i64 {
    let func = func as u32;
    let (op, sf, df) = ((func >> 8) & 0xf, (func >> 4) & 0xf, func & 0xf);
    match op {
        1 => umin(s[i], d[i]),
        2 => umax(s[i], d[i]),
        _ => {
            let a = mul(s[i], blend_factor(sf, &d, i, &k, &s, &d));
            let b = mul(d[i], blend_factor(df, &s, i, &k, &s, &d));
            let v = match op {
                3 => sub(a, b),
                4 => sub(b, a),
                _ => add(a, b),
            };
            let v = add(v.max(0), 127);
            umin(udiv(v, 255), 255)
        }
    }
}

#[inline(always)]
fn bswap32(v: i64) -> i64 {
    (v as u32).swap_bytes() as i64
}

#[inline(always)]
fn unpack(out: OutKey, v: i64) -> [i64; 4] {
    match out.nar {
        Nar::Byte332(_) => [e3(v, 5), e3(v, 2), mul(v & 3, 0x55), 255],
        Nar::Half(_) => [e5(v, 10), e5(v, 5), e5(v, 0), if v & 0x8000 != 0 { 255 } else { 0 }],
        Nar::Word => {
            let w = match out.ptype {
                1 => ((v << 8) | 0xff) & 0xffff_ffff,
                3 => bswap32(v),
                _ => v,
            };
            [ushr(w, 24), ushr(w, 16) & 0xff, ushr(w, 8) & 0xff, w & 0xff]
        }
    }
}

/// A 3-bit field of `v` at `sh` widened to 8 bits.
#[inline(always)]
fn e3(v: i64, sh: i64) -> i64 {
    let c = ushr(v, sh) & 7;
    (c << 5) | (c << 2) | ushr(c, 1)
}

/// A 5-bit field of `v` at `sh` widened to 8 bits.
#[inline(always)]
fn e5(v: i64, sh: i64) -> i64 {
    let c = ushr(v, sh) & 0x1f;
    (c << 3) | ushr(c, 2)
}

#[inline(always)]
fn pack_word(out: OutKey, [r, g, b, a]: [i64; 4]) -> i64 {
    if out.ptype == 0 {
        return r;
    }
    let rgba = (shl(r, 24) | shl(g, 16)) | (shl(b, 8) | a);
    match out.ptype {
        1 => ushr(rgba, 8),
        3 => bswap32(rgba),
        _ => rgba,
    }
}

#[inline(always)]
fn pack332(r: i64, g: i64, b: i64) -> i64 {
    (shl(ushr(r, 5), 5) | shl(ushr(g, 5), 2)) | ushr(b, 6)
}

#[inline(always)]
fn pack1555(abit: i64, r5: i64, g5: i64, b5: i64) -> i64 {
    (shl(abit, 15) | shl(r5, 10)) | (shl(g5, 5) | b5)
}

#[inline(always)]
fn abit(a: i64) -> i64 {
    ((a as u64) >= 0x80) as i64
}

#[inline(always)]
fn pack(out: OutKey, [r, g, b, a]: [i64; 4]) -> i64 {
    match out.nar {
        Nar::Byte332(_) => pack332(r, g, b),
        Nar::Half(_) => pack1555(abit(a), ushr(r, 3), ushr(g, 3), ushr(b, 3)),
        Nar::Word => pack_word(out, [r, g, b, a]),
    }
}

#[inline(always)]
fn dither_m(x: i64, y: i64) -> i64 {
    let idx = (x & 3) | ((y & 3) << 2);
    ushr(DITHER_NIBBLES as i64, idx << 2) & 15
}

#[inline(always)]
fn dither_to(c: i64, f: i64, bits: u32, m: i64) -> i64 {
    let max = (1i64 << bits) - 1;
    let c16 = add(shl(c, 4), f);
    let s = add(mul(c16, max), mul(m, 255));
    umin(udiv(s, 255 * 16), max)
}

#[inline(always)]
fn pack_at(out: OutKey, x: i64, y: i64, [r, g, b, a]: [i64; 4], f: [i64; 3]) -> i64 {
    let m = dither_m(x, y);
    match out.nar {
        Nar::Byte332(_) => {
            let r = dither_to(r, f[0], 3, m);
            let g = dither_to(g, f[1], 3, m);
            let b = dither_to(b, f[2], 2, m);
            (shl(r, 5) | shl(g, 2)) | b
        }
        _ => {
            let r = dither_to(r, f[0], 5, m);
            let g = dither_to(g, f[1], 5, m);
            let b = dither_to(b, f[2], 5, m);
            pack1555(abit(a), r, g, b)
        }
    }
}

/// `E::pixel_at_rc`: the colour word of the pixel at row offset `row512`
/// and column `col` of the block at `co`, and the pixel's width there.
#[inline(always)]
fn pixel_at_rc(out: OutKey, co: i64, row512: i64, col: i64) -> (i64, u32) {
    let o = add(add(co, row512), mul(col, out.bd as i64));
    match out.nar {
        Nar::Byte332(off) => (add(o, off as i64), 1),
        Nar::Half(off) => (add(o, off as i64), 2),
        Nar::Word => (o, out.bd as u32),
    }
}

/// `E::put`: the logic op, the plane mask and the byte lanes.
#[inline(always)]
unsafe fn put(m: M, out: OutKey, at: i64, n: u32, src: i64) {
    let reads = out.logic.is_some() || out.plane_mask;
    // SAFETY (all loads and stores): `at` is a pixel of the block.
    let old = if reads { unsafe { m.load_px(at, n) } } else { 0 };
    let mut v = src;
    if let Some(op) = out.logic {
        let (s, d) = (src, old);
        v = match op & 0xf {
            0 => 0,
            1 => s & d,
            2 => s & !d,
            3 => s,
            4 => d & !s,
            5 => d,
            6 => s ^ d,
            7 => s | d,
            8 => !(s | d),
            9 => !(s ^ d),
            10 => !d,
            11 => s | !d,
            12 => !s,
            13 => d | !s,
            14 => !(s & d),
            _ => 0xffff_ffff,
        };
    }
    if out.plane_mask {
        let cm = m.s.cmask as i64;
        let mk = if n >= 4 { cm } else { cm & ((1i64 << (8 * n)) - 1) };
        v = (v & mk) | (old & !mk);
    }
    if !out.lanes {
        unsafe { m.store_px(at, n, v) };
        return;
    }
    let lm = m.s.lanes[(at & 3) as usize] as i64;
    if lm != 0 {
        let cur = if reads { old } else { unsafe { m.load_px(at, n) } };
        unsafe { m.store_px(at, n, (cur & !lm) | (v & lm)) };
    }
}

// ── texturing (`tex.rs`) ────────────────────────────────────────────────────

/// `E::tex_coord`.
#[inline(always)]
fn tex_coord(num: i64, sh: i64, neg: bool, ad: i64, rf: f64) -> i64 {
    let n = shl(num >> 12, sh + 16);
    let n = if neg { n.wrapping_neg() } else { n };
    let qf = n as f64 * rf;
    if qf.abs() >= (1u64 << 50) as f64 {
        let q = n.wrapping_div(ad);
        let r = sub(n, mul(q, ad));
        sub(q, (r < 0) as i64)
    } else {
        let mut q = qf as i64;
        for _ in 0..2 {
            let r = sub(n, mul(q, ad));
            q = add(sub(q, (r < 0) as i64), (r >= ad) as i64);
        }
        q
    }
}

/// `E::tex_st`: (s, t) from the s/q, t/q and q steppers' values.
#[inline(always)]
fn tex_st(c: &Ctx, sv: i64, tv: i64, qv: i64) -> [i64; 2] {
    let d = qv >> 12;
    if d == 0 {
        return [0, 0];
    }
    let neg = d < 0;
    let ad = d.wrapping_abs();
    let rf = 1.0 / ad as f64;
    [tex_coord(sv, c.ks, neg, ad, rf), tex_coord(tv, c.kt, neg, ad, rf)]
}

/// `E::tex_lod`.
#[inline(always)]
fn tex_lod(s: &SCtx, steps: &[[i64; 2]]) -> i64 {
    let mut rho = 0;
    for (i, &[ds, dt]) in steps.iter().enumerate() {
        let m = umax(shl(ds.wrapping_abs(), s.uw), shl(dt.wrapping_abs(), s.vw));
        rho = if i == 0 { m } else { umax(rho, m) };
    }
    let rho9 = ushr(rho, 21);
    if (rho9 as u64) <= 512 {
        return 0;
    }
    let r = umax(rho9, 513);
    let e = 63 - 9 - (r as u64).leading_zeros() as i64;
    let f = ushr(add(r, 31), e + 5);
    add(shl(e, 4), f) - 16
}

#[inline(always)]
fn wrap(c: i64, l: i64, rep: bool) -> i64 {
    let n1 = sub(shl(1, l), 1);
    if rep { c & n1 } else { c.max(0).min(n1) }
}

#[inline(always)]
fn tex_col(k: TexKey, u: i64) -> i64 {
    let bx = shl(u, if k.bpt == 4 { 2 } else { 1 });
    let bxt = bx & 511;
    let in_tile = if k.subtiled { (bxt & 7) | ((ushr(bxt, 3) & 15) << 5) | ((ushr(bxt, 7) & 3) << 13) } else { bxt };
    add(shl(ushr(bx, 9), 16), in_tile)
}

#[inline(always)]
fn tex_row(k: TexKey, v: i64, stride: i64) -> i64 {
    let vt = v & 127;
    let in_tile = if k.subtiled {
        shl(vt & 3, 3) | shl(ushr(vt, 4) & 3, 9) | shl(ushr(vt, 2) & 3, 11) | shl(ushr(vt, 6) & 1, 15)
    } else {
        shl(vt, 9)
    };
    add(shl(mul(ushr(v, 7), stride), 16), in_tile)
}

#[inline(always)]
fn texel16(typ: u8, p: i64) -> [i64; 4] {
    let hi = ushr(p, 8);
    let lo = p & 0xff;
    match typ {
        4 => [mul(ushr(p, 12) & 15, 17), mul(ushr(p, 8) & 15, 17), mul(ushr(p, 4) & 15, 17), mul(p & 15, 17)],
        5 => [255, 255, 255, lo],
        6 => [hi; 4],
        7 => [hi, hi, hi, 255],
        8 => [hi, hi, hi, lo],
        _ => [e5(p, 10), e5(p, 5), e5(p, 0), if p & 0x8000 != 0 { 255 } else { 0 }],
    }
}

/// `E::texel`: the texel at texture-TLB address `start + col + row`, zero
/// through an invalid or unmapped entry.
#[inline(always)]
unsafe fn texel(m: M, k: TexKey, start: i64, col: i64, row: i64) -> [i64; 4] {
    let addr = add(add(start, col), row);
    let entry = ushr(addr, 16);
    if (entry as u64) >= 128 {
        return [0; 4];
    }
    // SAFETY: `tex_tiles` has 128 entries.
    let tb = unsafe { *m.s.tex_tiles.add(entry as usize) } as i64;
    if tb == -1 {
        return [0; 4];
    }
    let n = k.bpt as u32;
    // SAFETY: a mapped texture tile's byte.
    let p = unsafe { M::load_host(m.addr(add(tb, addr & 0xffff), n), n) };
    if n == 4 { [ushr(p, 24), ushr(p, 16) & 0xff, ushr(p, 8) & 0xff, p & 0xff] } else { texel16(k.typ, p) }
}

/// `E::sample_level`: level `level` at (s, t), R, G, B, A in 8.8.
#[inline(always)]
unsafe fn sample_level(m: M, k: TexKey, level: i64, linear: bool, s: i64, t: i64) -> [i64; 4] {
    let wl = sub(m.s.uw, level).max(0);
    let hl = sub(m.s.vw, level).max(0);
    let u = shl(sub(s, 16384 << 16), wl) >> 14;
    let v = shl(sub(t, 16384 << 16), hl) >> 14;
    // The level is clamped to the last, at most 15.
    let start = m.s.lvl_start[level as usize] as i64;
    let stride = m.s.lvl_stride[level as usize] as i64;
    // SAFETY (texels): as `texel`.
    if !linear {
        let u = wrap(u >> 16, wl, k.repeat_s);
        let v = wrap(v >> 16, hl, k.repeat_t);
        let c = unsafe { texel(m, k, start, tex_col(k, u), tex_row(k, v, stride)) };
        return [shl(c[0], 8), shl(c[1], 8), shl(c[2], 8), shl(c[3], 8)];
    }
    let bits = k.wbits as i64;
    let one = 1i64 << bits;
    let u = sub(u, 1 << 15);
    let v = sub(v, 1 << 15);
    let fu = ushr(u & 0xffff, 16 - bits);
    let fv = ushr(v & 0xffff, 16 - bits);
    let (u0, v0) = (u >> 16, v >> 16);
    let cols = [tex_col(k, wrap(u0, wl, k.repeat_s)), tex_col(k, wrap(add(u0, 1), wl, k.repeat_s))];
    let rows = [tex_row(k, wrap(v0, hl, k.repeat_t), stride), tex_row(k, wrap(add(v0, 1), hl, k.repeat_t), stride)];
    let a = unsafe { texel(m, k, start, cols[0], rows[0]) };
    let b = unsafe { texel(m, k, start, cols[1], rows[0]) };
    let c = unsafe { texel(m, k, start, cols[0], rows[1]) };
    let d = unsafe { texel(m, k, start, cols[1], rows[1]) };
    let w = [sub(one, fu), fu, sub(one, fv), fv];
    [bilerp(a[0], b[0], c[0], d[0], w, bits), bilerp(a[1], b[1], c[1], d[1], w, bits), bilerp(a[2], b[2], c[2], d[2], w, bits), bilerp(a[3], b[3], c[3], d[3], w, bits)]
}

/// One channel of a bilinear sample: texels `a b / c d`, weights
/// `[1 - fu, fu, 1 - fv, fv]` in `bits` bits.
#[inline(always)]
fn bilerp(a: i64, b: i64, c: i64, d: i64, w: [i64; 4], bits: i64) -> i64 {
    let top = add(mul(a, w[0]), mul(b, w[1]));
    let bot = add(mul(c, w[0]), mul(d, w[1]));
    ushr(shl(add(mul(top, w[2]), mul(bot, w[3])), 8), 2 * bits)
}

/// `E::tex_sample`.
#[inline(always)]
unsafe fn tex_sample(m: M, k: TexKey, s: i64, t: i64, lod: i64) -> [i64; 4] {
    let pos = lod > 0;
    // SAFETY (samples): as `texel`.
    let c = if k.min_filter < 2 {
        let min_linear = k.min_filter == 1;
        let linear = if !k.lod || min_linear == k.mag_linear || !pos { k.mag_linear } else { min_linear };
        unsafe { sample_level(m, k, 0, linear, s, t) }
    } else if pos {
        let linear = matches!(k.min_filter, 3 | 5);
        let last = m.s.max_level;
        if k.min_filter <= 3 {
            unsafe { sample_level(m, k, (add(lod, 8) >> 4).max(0).min(last), linear, s, t) }
        } else {
            let l0 = (lod >> 4).max(0).min(last);
            let l1 = add(l0, 1).min(last);
            let f = clamp(sub(lod, shl(l0, 4)), 0, 16);
            let mut a = unsafe { sample_level(m, k, l0, linear, s, t) };
            let mut b = unsafe { sample_level(m, k, l1, linear, s, t) };
            if k.trunc == 2 {
                a = trunc8(a);
                b = trunc8(b);
            }
            let g = sub(16, f);
            [
                ushr(add(mul(a[0], g), mul(b[0], f)), 4),
                ushr(add(mul(a[1], g), mul(b[1], f)), 4),
                ushr(add(mul(a[2], g), mul(b[2], f)), 4),
                ushr(add(mul(a[3], g), mul(b[3], f)), 4),
            ]
        }
    } else {
        unsafe { sample_level(m, k, 0, k.mag_linear, s, t) }
    };
    if k.trunc != 0 { trunc8(c) } else { c }
}

/// 8.8 channels with their fractions cut off.
#[inline(always)]
fn trunc8(c: [i64; 4]) -> [i64; 4] {
    [c[0] & !0xff, c[1] & !0xff, c[2] & !0xff, c[3] & !0xff]
}

/// `tex_env`'s blend of fragment channel `f` toward environment channel
/// `e` by texel channel `t`.
#[inline(always)]
fn env_blend(f: i64, t: i64, e: i64, trunc: bool) -> i64 {
    const D: i64 = 255 * 256;
    rd(add(mul(f, sub(D, t)), mul(e, t)), D, trunc)
}

/// `tex_env`'s division of `n` by `d`, rounded unless `trunc`, at most 255.
#[inline(always)]
fn rd(n: i64, d: i64, trunc: bool) -> i64 {
    let n = if trunc { n } else { add(n, d / 2) };
    let q = if d == 256 { ushr(n, 8) } else { udiv(n, d) };
    umin(q, 255)
}

/// `E::tex_env`: the texture function on fragment colour `f` (8 bits) and
/// texel `tx` (8.8).
#[inline(always)]
fn tex_env(k: TexKey, envc: [i64; 4], tx: [i64; 4], f: [i64; 4]) -> [i64; 4] {
    let rgba_map = matches!(k.typ, 2 | 4 | 5 | 6 | 8);
    let has_rgb = k.typ != 5;
    let tr = k.env_trunc;
    const D: i64 = 255 * 256;
    match k.env {
        3 => {
            let a = if rgba_map { rd(tx[3], 256, tr) } else { f[3] };
            if has_rgb { [rd(tx[0], 256, tr), rd(tx[1], 256, tr), rd(tx[2], 256, tr), a] } else { [f[0], f[1], f[2], a] }
        }
        1 => {
            let ta = if rgba_map { tx[3] } else { D };
            let inv = sub(D, ta);
            let mix = |fc: i64, t: i64| rd(add(mul(shl(fc, 8), inv), mul(t, ta)), D * 256, tr);
            [mix(f[0], tx[0]), mix(f[1], tx[1]), mix(f[2], tx[2]), f[3]]
        }
        2 => {
            let mix = |i: usize| env_blend(f[i], tx[i], envc[i], tr);
            let a = if k.typ == 6 {
                mix(3)
            } else if rgba_map {
                rd(mul(f[3], tx[3]), D, tr)
            } else {
                f[3]
            };
            if has_rgb { [mix(0), mix(1), mix(2), a] } else { [f[0], f[1], f[2], a] }
        }
        _ => {
            let a = if rgba_map { rd(mul(f[3], tx[3]), D, tr) } else { f[3] };
            [rd(mul(f[0], tx[0]), D, tr), rd(mul(f[1], tx[1]), D, tr), rd(mul(f[2], tx[2]), D, tr), a]
        }
    }
}

// ── triangles (`kernels.rs`) ────────────────────────────────────────────────

/// The planes a triangle kernel steps, at one place.
#[derive(Clone, Copy, Default)]
struct Planes {
    shade: [i64; 4],
    z: i64,
    fog: i64,
    /// s/q, t/q, q.
    st: [i64; 3],
}

/// How `Planes::step` moves a plane: to (dx0, dy0) from its origin, or by
/// `n` pixels along x, or a row down.
#[derive(Clone, Copy)]
enum Step {
    At(i64, i64),
    X(i64),
    Y,
}

#[inline(always)]
fn step1(v: i64, p: &CtxPlane, st: Step) -> i64 {
    match st {
        Step::At(dx0, dy0) => add(add(p.v0, mul(p.dx, dx0)), mul(p.dy, dy0)),
        Step::X(n) => add(v, mul(p.dx, n)),
        Step::Y => add(v, p.dy),
    }
}

impl Planes {
    /// Move each plane key `k` reads.
    #[inline(always)]
    fn step(&mut self, k: TriKey, c: &Ctx, st: Step) {
        if k.shaded {
            self.shade[0] = step1(self.shade[0], &c.shade[0], st);
            self.shade[1] = step1(self.shade[1], &c.shade[1], st);
            self.shade[2] = step1(self.shade[2], &c.shade[2], st);
            self.shade[3] = step1(self.shade[3], &c.shade[3], st);
        }
        if k.depth.is_some() || k.stencil.is_some() {
            self.z = step1(self.z, &c.zp, st);
        }
        if k.fog {
            self.fog = step1(self.fog, &c.fogp, st);
        }
        if k.tex.is_some() {
            self.st[0] = step1(self.st[0], &c.sqp, st);
            self.st[1] = step1(self.st[1], &c.tqp, st);
            self.st[2] = step1(self.st[2], &c.qp, st);
        }
    }
}

/// The coordinates a textured pixel carries to its right-hand neighbour.
#[derive(Clone, Copy, Default)]
struct Carry {
    ok: bool,
    s: i64,
    t: i64,
}

/// `E::tri`: triangle block (bx, by)'s `mask`, colour at `co`, depth at `zo`.
#[inline(always)]
pub(super) unsafe fn tri(k: TriKey, s: &SCtx, c: &Ctx, base: *mut u8, co: i64, zo: i64, bx: i64, by: i64, mask: u64) {
    let m = M { base, s, c };
    let (dx0, dy0) = (sub(bx, c.rx), sub(by, c.ry));
    let mut row_v = Planes::default();
    row_v.step(k, c, Step::At(dx0, dy0));
    let lod_carry = k.tex.is_some_and(|t| t.lod);
    let mut carry = Carry::default();
    let mut rest = mask;
    let mut row = 0i64;
    while rest != 0 {
        let byte = rest & 0xff;
        if byte != 0 {
            let lo = byte.trailing_zeros() as i64;
            let mut bits = byte >> lo;
            let mut col = lo;
            let mut px = row_v;
            px.step(k, c, Step::X(lo));
            carry.ok = false;
            loop {
                if bits & 1 != 0 {
                    // SAFETY: the pixel is in the block.
                    unsafe { tri_pixel(k, m, &px, &mut carry, add(bx, col), add(by, row), shl(row, 9), col, co, zo) };
                } else if lod_carry {
                    carry.ok = false;
                }
                bits >>= 1;
                col += 1;
                px.step(k, c, Step::X(1));
                if bits == 0 {
                    break;
                }
            }
        }
        rest >>= 8;
        row += 1;
        row_v.step(k, c, Step::Y);
    }
}

/// `E::tri_rgba_tex`: the fragment colour as RGBA, before fog.
#[inline(always)]
unsafe fn tri_rgba_tex(k: TriKey, m: M, px: &Planes, carry: &mut Carry, cin: Carry, chans: [i64; 4]) -> [i64; 4] {
    let Some(t) = k.tex else { return chans };
    let c = m.c;
    let [sv, tv, qv] = px.st;
    if qv == 0 {
        return wide4(c.cref);
    }
    let [s0, t0] = if t.lod && cin.ok { [cin.s, cin.t] } else { tex_st(c, sv, tv, qv) };
    let lod = if t.lod {
        let [s1, t1] = tex_st(c, add(sv, c.sqp.dx), add(tv, c.tqp.dx), add(qv, c.qp.dx));
        let [s2, t2] = tex_st(c, add(sv, c.sqp.dy), add(tv, c.tqp.dy), add(qv, c.qp.dy));
        *carry = Carry { ok: true, s: s1, t: t1 };
        tex_lod(m.s, &[[sub(s1, s0), sub(t1, t0)], [sub(s2, s0), sub(t2, t0)]])
    } else {
        0
    };
    // SAFETY: as `texel`.
    let tx = unsafe { tex_sample(m, t, s0, t0, lod) };
    tex_env(t, wide4(m.s.envc), tx, chans)
}

/// `E::tri_pixel`: one pixel at (x, y), row offset `row512`, column `col`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
unsafe fn tri_pixel(k: TriKey, m: M, px: &Planes, carry: &mut Carry, x: i64, y: i64, row512: i64, col: i64, co: i64, zo: i64) {
    let (s, c) = (m.s, m.c);
    // What the left-hand pixel carried; this pixel carries nothing on
    // unless it says so.
    let cin = *carry;
    carry.ok = false;
    // SAFETY (texturing, depth and colour): pixels of the block, texels of
    // mapped tiles.
    let src = if k.needs_rgba() { Some(unsafe { tri_rgba(k, m, px, carry, cin) }) } else { None };
    if let Some(f) = k.atest {
        if !cmp(f, src.unwrap()[3], s.aref as i64) {
            return;
        }
    }
    if k.depth.is_some() || k.stencil.is_some() {
        if !unsafe { depth_stencil(k, m, px.z, row512, col, zo) } {
            return;
        }
    }
    let (at, n) = pixel_at_rc(k.out, co, row512, col);
    let colour = match src {
        Some(cl) if k.blend.is_some() => {
            let d = unpack(k.out, unsafe { m.load_px(at, n) });
            let cl = blend(k.blend.unwrap(), wide4(s.bconst), cl, d);
            if k.dither {
                let f = if k.smooth { 0 } else { 8 };
                pack_at(k.out, x, y, cl, [f; 3])
            } else {
                pack(k.out, cl)
            }
        }
        Some(cl) if k.dither => pack_at(k.out, x, y, cl, frac(k, px)),
        Some(cl) => pack(k.out, cl),
        None if !k.shaded && k.tex.is_none() => c.flat as i64,
        None => pack(k.out, unsafe { tri_rgba(k, m, px, carry, cin) }),
    };
    unsafe { put(m, k.out, at, n, colour) };
}

/// A pixel's colour as RGBA, after texturing and fog.
#[inline(always)]
unsafe fn tri_rgba(k: TriKey, m: M, px: &Planes, carry: &mut Carry, cin: Carry) -> [i64; 4] {
    let ch = if k.shaded { [channel(px.shade[0]), channel(px.shade[1]), channel(px.shade[2]), channel(px.shade[3])] } else { wide4(m.c.cref) };
    // SAFETY: as `texel`.
    let col = unsafe { tri_rgba_tex(k, m, px, carry, cin, ch) };
    if k.fog { fog_rgb(px.fog, wide4(m.s.fogc), col) } else { col }
}

/// `E::frac`.
#[inline(always)]
fn frac(k: TriKey, px: &Planes) -> [i64; 3] {
    if !k.smooth {
        return [8; 3];
    }
    if k.shaded && !k.fog && k.tex.is_none() {
        [frac1(px.shade[0]), frac1(px.shade[1]), frac1(px.shade[2])]
    } else {
        [0; 3]
    }
}

/// A stepped colour's sixteenths below its 8 bits.
#[inline(always)]
fn frac1(v: i64) -> i64 {
    ushr(clamp(v, 0, 255 << 12), 8) & 15
}

/// `TriFrag::sop`: stencil op `op` on stored value `sv`, through the
/// write mask.
#[inline(always)]
fn sop(op: u8, sv: i64, sref: i64, swmask: i64) -> i64 {
    let v = match op {
        1 => 0,
        2 => sref & 0xff,
        3 => umin(add(sv, 1), 255),
        4 => sub(sv, 1).max(0),
        5 => !sv & 0xff,
        _ => sv,
    };
    (sv & !swmask) | (v & swmask)
}

/// `E::depth_stencil`: the stencil and depth tests and writes; whether the
/// fragment goes on.
#[inline(always)]
unsafe fn depth_stencil(k: TriKey, m: M, zv: i64, row512: i64, col: i64, zo: i64) -> bool {
    let s = m.s;
    let zs = clamp(zv >> 12, 0, 0xff_ffff);
    let zg = add(add(zo, row512), shl(col, 2));
    // SAFETY (loads and stores): the block's depth word.
    let old = unsafe { m.load_px(zg, 4) };
    let sd = ushr(old, 24);
    let zd = old & 0xff_ffff;
    let sref = s.sref as i64;
    let swmask = s.swmask as i64;
    if let Some([sfunc, fail, _, _]) = k.stencil {
        let svmask = s.svmask as i64;
        if !cmp(sfunc, sref & svmask, sd & svmask) {
            let sn = sop(fail, sd, sref, swmask);
            if sn != sd {
                unsafe { m.store_px(zg, 4, shl(sn, 24) | zd) };
            }
            return false;
        }
    }
    let zpass = match k.depth {
        Some((f, _)) => cmp(f, zs, zd),
        None => true,
    };
    let sn = match k.stencil {
        Some([_, _, zfail, pass]) => {
            if zpass {
                sop(pass, sd, sref, swmask)
            } else {
                sop(zfail, sd, sref, swmask)
            }
        }
        None => sd,
    };
    let z = match k.depth {
        Some((_, true)) if zpass => zs,
        _ => zd,
    };
    if sn != sd || z != zd {
        unsafe { m.store_px(zg, 4, shl(sn, 24) | z) };
    }
    zpass
}

// ── GL lines and register colours (`kernels.rs`) ───────────────────────────

/// A line plane's value `d` pixels along the major axis.
#[inline(always)]
fn plane_at(p: &CtxPlane, d: i64) -> i64 {
    add(p.v0, mul(p.dx, d))
}

/// `E::line`: line block (bx, by)'s `mask`, coverage bytes at `cov`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) unsafe fn line(k: LineKey, s: &SCtx, c: &Ctx, base: *mut u8, co: i64, zo: i64, bx: i64, by: i64, mask: u64, cov: *const u8) {
    let m = M { base, s, c };
    let at = plane_at;
    let mut bits = mask;
    while bits != 0 {
        let i = bits.trailing_zeros() as i64;
        bits &= bits - 1;
        let (col, row) = (i & 7, i >> 3);
        let (x, y) = (add(bx, col), add(by, row));
        let mm = if k.steep { y } else { x };
        let d = sub(mm, c.rx);
        let (mut cl, mut fr) = if k.smooth {
            let v = [at(&c.shade[0], d), at(&c.shade[1], d), at(&c.shade[2], d), at(&c.shade[3], d)];
            ([channel(v[0]), channel(v[1]), channel(v[2]), channel(v[3])], [frac1(v[0]), frac1(v[1]), frac1(v[2])])
        } else {
            (wide4(c.cref), [8; 3])
        };
        if let Some(t) = k.tex {
            // `LineFrag::texel`: nothing where q's divider value is 0.
            let qv = at(&c.qp, d);
            if qv >> 12 != 0 {
                let [s0, t0] = tex_st(c, at(&c.sqp, d), at(&c.tqp, d), qv);
                let lod = if t.lod {
                    let d1 = add(d, 1);
                    let q1 = at(&c.qp, d1);
                    let [s1, t1] = tex_st(c, at(&c.sqp, d1), at(&c.tqp, d1), q1);
                    let l = tex_lod(s, &[[sub(s1, s0), sub(t1, t0)]]);
                    if q1 >> 12 != 0 { l } else { 0 }
                } else {
                    0
                };
                // SAFETY: as `texel`.
                let tx = unsafe { tex_sample(m, t, s0, t0, lod) };
                cl = tex_env(t, wide4(s.envc), tx, cl);
                fr = [0; 3];
            }
        }
        if k.aa {
            // The coverage, scaled by the end coverage at either end.
            // SAFETY: the coverage array has a byte for each of the 64 pixels.
            let cv = unsafe { *cov.add(i as usize) } as i64;
            let ends = c.ends as i64;
            let mut endc = if mm == c.rx { ushr(ends, 8) & 0xff } else { 64 };
            if mm == c.s1 {
                endc = ushr(mul(endc, ends & 0xff), 6);
            }
            cl[3] = ushr(mul(udiv(mul(cl[3], cv), 255), endc), 6);
        }
        // `LineFrag::plot`.
        if let Some((zf, zw)) = k.depth {
            let zs = clamp(at(&c.zp, d) >> 12, 0, 0xff_ffff);
            let zg = add(add(zo, shl(row, 9)), shl(col, 2));
            // SAFETY (loads and stores): the block's depth word.
            let old = unsafe { m.load_px(zg, 4) };
            let zd = old & 0xff_ffff;
            if !cmp(zf, zs, zd) {
                continue;
            }
            if zw && zs != zd {
                unsafe { m.store_px(zg, 4, (old & 0xff00_0000) | zs) };
            }
        }
        let (pa, n) = pixel_at_rc(k.out, co, shl(row, 9), col);
        let fr = if k.blend.is_some() && k.smooth { [0; 3] } else { fr };
        let bconst = || wide4(s.bconst);
        // SAFETY (pixel loads): the block's pixel.
        let v = match k.out.nar {
            Nar::Byte332(_) => {
                let cl = match k.blend {
                    Some(f) => blend(f, bconst(), cl, unpack(k.out, unsafe { m.load_px(pa, 1) })),
                    None => cl,
                };
                if k.dither { pack_at(k.out, x, y, cl, fr) } else { pack332(cl[0], cl[1], cl[2]) }
            }
            Nar::Half(_) => {
                let dw = unsafe { m.load_px(pa, 2) };
                let cl = match k.blend {
                    Some(f) => blend(f, bconst(), cl, unpack(k.out, dw)),
                    None => cl,
                };
                let five: [i64; 3] = if k.dither {
                    let dm = dither_m(x, y);
                    [dither_to(cl[0], fr[0], 5, dm), dither_to(cl[1], fr[1], 5, dm), dither_to(cl[2], fr[2], 5, dm)]
                } else {
                    [ushr(cl[0], 3), ushr(cl[1], 3), ushr(cl[2], 3)]
                };
                (dw & 0x8000) | pack1555(0, five[0], five[1], five[2])
            }
            Nar::Word => {
                let rgb = match k.blend {
                    Some(f) => {
                        let mut dc = unpack(k.out, unsafe { m.load_px(pa, 4) });
                        dc[3] = 255;
                        blend(f, bconst(), cl, dc)
                    }
                    None => cl,
                };
                pack_word(k.out, [rgb[0], rgb[1], rgb[2], cl[3]])
            }
        };
        // SAFETY: the block's pixel.
        unsafe { put(m, k.out, pa, n, v) };
    }
}

/// `E::paint`: register-colour block (bx, by)'s `mask`, FG where `fg` is set.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) unsafe fn paint(k: PaintKey, s: &SCtx, c: &Ctx, base: *mut u8, co: i64, bx: i64, by: i64, mask: u64, fg: u64) {
    let m = M { base, s, c };
    let mut bits = mask;
    while bits != 0 {
        let i = bits.trailing_zeros() as i64;
        bits &= bits - 1;
        let on = (fg >> i) & 1 != 0;
        let (col, row) = (i & 7, i >> 3);
        let (pa, n) = pixel_at_rc(k.out, co, shl(row, 9), col);
        let v = if k.dither {
            let cl = wide4(if on { c.fgc } else { c.bgc });
            pack_at(k.out, add(bx, col), add(by, row), cl, [8; 3])
        } else if on {
            c.fgv as i64
        } else {
            c.bgv as i64
        };
        // SAFETY: the block's pixel.
        unsafe { put(m, k.out, pa, n, v) };
    }
}

/// Any kernel with its key read at run time: the generic instance, for the
/// tests (the table's entries are the same code with the key a constant).
#[cfg(any(test, feature = "test-support"))]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn any_dyn(k: super::Key, s: &SCtx, c: &Ctx, base: *mut u8, co: u64, zo: u64, bx: u64, by: u64, mask: u64, extra: u64) {
    let (co, zo, bx, by) = (co as i64, zo as i64, bx as i64, by as i64);
    // SAFETY: as the kernel ABI (`Compiled::run`).
    unsafe {
        match k {
            super::Key::Tri(k) => tri(k, s, c, base, co, zo, bx, by, mask),
            super::Key::Line(k) => line(k, s, c, base, co, zo, bx, by, mask, extra as *const u8),
            super::Key::Paint(k) => paint(k, s, c, base, co, bx, by, mask, extra),
            super::Key::StProbe => {}
        }
    }
}

/// `$name`, the kernel for triangle key `$key` (a constant), with the
/// `KernelFn` ABI.
macro_rules! crm_native_tri {
    ($name:ident, $key:expr) => {
        unsafe extern "C" fn $name(s: *const super::SCtx, c: *const super::Ctx, base: *mut u8, co: u64, zo: u64, bx: u64, by: u64, mask: u64, _extra: u64) {
            const K: super::TriKey = $key;
            // SAFETY: the kernel ABI (`Compiled::run`).
            unsafe { super::native::tri(K, &*s, &*c, base, co as i64, zo as i64, bx as i64, by as i64, mask) }
        }
    };
}

/// The same for line key `$key`.
#[allow(unused_macros)]
macro_rules! crm_native_line {
    ($name:ident, $key:expr) => {
        unsafe extern "C" fn $name(s: *const super::SCtx, c: *const super::Ctx, base: *mut u8, co: u64, zo: u64, bx: u64, by: u64, mask: u64, extra: u64) {
            const K: super::LineKey = $key;
            // SAFETY: the kernel ABI (`Compiled::run`).
            unsafe { super::native::line(K, &*s, &*c, base, co as i64, zo as i64, bx as i64, by as i64, mask, extra as *const u8) }
        }
    };
}

/// The same for register-colour key `$key`.
#[allow(unused_macros)]
macro_rules! crm_native_paint {
    ($name:ident, $key:expr) => {
        unsafe extern "C" fn $name(s: *const super::SCtx, c: *const super::Ctx, base: *mut u8, co: u64, _zo: u64, bx: u64, by: u64, mask: u64, extra: u64) {
            const K: super::PaintKey = $key;
            // SAFETY: the kernel ABI (`Compiled::run`).
            unsafe { super::native::paint(K, &*s, &*c, base, co as i64, bx as i64, by as i64, mask, extra) }
        }
    };
}
