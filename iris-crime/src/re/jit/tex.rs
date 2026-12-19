//! Texturing in a kernel: `Texture::texel`, `sample_level` and `sample`,
//! `CrimeRe::tex_lod`, `tex_coord` and `tex_env`, step for step. The key
//! fixes the map's format, wrap, filters and texture function; its size,
//! its levels' places and the texture TLB come from the context.

use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::types::{F64, I64};
use cranelift_codegen::ir::{InstBuilder, MemFlagsData, Value};

use super::compiler::E;
use super::TexKey;

/// The context's texture fields, loaded in the entry block.
pub(super) struct TexInv {
    pub k: TexKey,
    tiles: Value,
    uw: Value,
    vw: Value,
    ks: Value,
    kt: Value,
    last: Value,
    envc: [Value; 4],
}

impl E<'_> {
    pub fn tex_inv(&mut self, k: TexKey) -> TexInv {
        let tiles = self.sld64(crm_soff!(tex_tiles));
        let uw = self.sld64(crm_soff!(uw));
        let vw = self.sld64(crm_soff!(vw));
        let ks = self.ld64(crm_off!(ks));
        let kt = self.ld64(crm_off!(kt));
        let last = self.sld64(crm_soff!(max_level));
        let envc = if k.env == 2 { self.sld32x4(crm_soff!(envc)) } else { [uw; 4] };
        TexInv { k, tiles, uw, vw, ks, kt, last, envc }
    }

    /// `tex_coord`: `num` (a stepper's value, before `persp_q`) scaled by
    /// 2^`sh`, over the divisor `ad` > 0 with `neg` its sign taken off,
    /// rounded down: floor(n / d) as Rust's i64 division and the floor step
    /// give it. `rf` is 1 / `ad` as a double: the quotient is estimated
    /// from it and then corrected in integers until 0 <= n - q d < d, which
    /// only the floor satisfies. The estimate is within one or two of it
    /// for any divisor and numerator the steppers can hold (it is off by
    /// relative 2^-51 at worst, and quotients past 2^50 are divided
    /// exactly), and one hardware division for both
    /// coordinates beats two 64-bit integer divisions by far.
    fn tex_coord(&mut self, num: Value, sh: Value, neg: Value, ad: Value, rf: Value) -> Value {
        let num = self.b.ins().sshr_imm_s(num, 12);
        let sh = self.b.ins().iadd_imm_s(sh, 16);
        let n = self.b.ins().ishl(num, sh);
        // floor(n / d) = floor(-n / -d).
        let nn = self.b.ins().ineg(n);
        let n = self.b.ins().select(neg, nn, n);
        let nf = self.b.ins().fcvt_from_sint(F64, n);
        let qf = self.b.ins().fmul(nf, rf);
        // Past 2^50 the estimate could be further out: divide exactly.
        let mag = self.b.ins().fabs(qf);
        let lim = self.b.ins().f64const((1u64 << 50) as f64);
        let big = self.b.ins().fcmp(FloatCC::GreaterThanOrEqual, mag, lim);
        let [q] = self.branch(
            big,
            |e| {
                let q = e.b.ins().sdiv(n, ad);
                let qd = e.b.ins().imul(q, ad);
                let r = e.b.ins().isub(n, qd);
                let low = e.b.ins().icmp_imm_s(IntCC::SignedLessThan, r, 0);
                let low = e.b.ins().uextend(I64, low);
                [e.b.ins().isub(q, low)]
            },
            |e| {
                let mut q = e.b.ins().fcvt_to_sint_sat(I64, qf);
                for _ in 0..2 {
                    let qd = e.b.ins().imul(q, ad);
                    let r = e.b.ins().isub(n, qd);
                    let low = e.b.ins().icmp_imm_s(IntCC::SignedLessThan, r, 0);
                    let high = e.b.ins().icmp(IntCC::SignedGreaterThanOrEqual, r, ad);
                    let low = e.b.ins().uextend(I64, low);
                    let high = e.b.ins().uextend(I64, high);
                    let q1 = e.b.ins().isub(q, low);
                    q = e.b.ins().iadd(q1, high);
                }
                [q]
            },
        );
        q
    }

    /// The texture coordinates (s, t) at a pixel from its s/q, t/q and q
    /// steppers' values: (0, 0) where q's divider value is 0
    /// (`TriFrag::rgba_tex`'s `st`).
    pub fn tex_st(&mut self, t: &TexInv, sv: Value, tv: Value, qv: Value) -> [Value; 2] {
        let d = self.b.ins().sshr_imm_s(qv, 12);
        let z = self.b.ins().icmp_imm_s(IntCC::Equal, d, 0);
        let one = self.c(1);
        let d1 = self.b.ins().select(z, one, d);
        let neg = self.b.ins().icmp_imm_s(IntCC::SignedLessThan, d1, 0);
        let ad = self.b.ins().iabs(d1);
        let adf = self.b.ins().fcvt_from_sint(F64, ad);
        let onef = self.b.ins().f64const(1.0);
        let rf = self.b.ins().fdiv(onef, adf);
        let s = self.tex_coord(sv, t.ks, neg, ad, rf);
        let tt = self.tex_coord(tv, t.kt, neg, ad, rf);
        let zero = self.c(0);
        [self.b.ins().select(z, zero, s), self.b.ins().select(z, zero, tt)]
    }

    /// `CrimeRe::tex_lod` from steps (ds, dt) to the neighbouring pixels.
    pub fn tex_lod(&mut self, t: &TexInv, steps: &[[Value; 2]]) -> Value {
        let mut rho = None;
        for &[ds, dt] in steps {
            let a = self.b.ins().iabs(ds);
            let a = self.b.ins().ishl(a, t.uw);
            let b = self.b.ins().iabs(dt);
            let b = self.b.ins().ishl(b, t.vw);
            let m = self.b.ins().umax(a, b);
            rho = Some(match rho {
                None => m,
                Some(r) => self.b.ins().umax(r, m),
            });
        }
        let rho9 = self.b.ins().ushr_imm_s(rho.unwrap(), 21);
        let small = self.b.ins().icmp_imm_s(IntCC::UnsignedLessThanOrEqual, rho9, 512);
        // e from the top bit, of at least 513 so the shift stays in range.
        let c513 = self.c(513);
        let r = self.b.ins().umax(rho9, c513);
        let lz = self.b.ins().clz(r);
        let c54 = self.c(63 - 9);
        let e = self.b.ins().isub(c54, lz);
        let sh = self.b.ins().iadd_imm_s(e, 5);
        let n = self.b.ins().iadd_imm_s(r, 31);
        let f = self.b.ins().ushr(n, sh);
        let e16 = self.b.ins().ishl_imm_s(e, 4);
        let l = self.b.ins().iadd(e16, f);
        let l = self.b.ins().iadd_imm_s(l, -16);
        let zero = self.c(0);
        self.b.ins().select(small, zero, l)
    }

    /// A coordinate wrapped or clamped to a level `l` (log2) wide.
    fn wrap(&mut self, c: Value, l: Value, rep: bool) -> Value {
        let one = self.c(1);
        let n = self.b.ins().ishl(one, l);
        let n1 = self.b.ins().iadd_imm_s(n, -1);
        if rep {
            self.b.ins().band(c, n1)
        } else {
            let z = self.c(0);
            let c = self.b.ins().smax(c, z);
            self.b.ins().smin(c, n1)
        }
    }

    /// The part of a texel's address (`Texture::texel`) that comes from its
    /// wrapped column `u`: the tile column and the in-tile bits of the byte
    /// column. `subtile_offset`'s bits from x and from y are disjoint, so
    /// the address is this plus `tex_row`'s part.
    fn tex_col(&mut self, k: TexKey, u: Value) -> Value {
        let bx = self.b.ins().ishl_imm_s(u, if k.bpt == 4 { 2 } else { 1 });
        let bxt = self.b.ins().band_imm_s(bx, 511);
        let in_tile = if k.subtiled {
            let lo = self.b.ins().band_imm_s(bxt, 7);
            let mid = self.b.ins().ushr_imm_s(bxt, 3);
            let mid = self.b.ins().band_imm_s(mid, 15);
            let mid = self.b.ins().ishl_imm_s(mid, 5);
            let hi = self.b.ins().ushr_imm_s(bxt, 7);
            let hi = self.b.ins().band_imm_s(hi, 3);
            let hi = self.b.ins().ishl_imm_s(hi, 13);
            let a = self.b.ins().bor(lo, mid);
            self.b.ins().bor(a, hi)
        } else {
            bxt
        };
        let cx = self.b.ins().ushr_imm_s(bx, 9);
        let cx = self.b.ins().ishl_imm_s(cx, 16);
        self.b.ins().iadd(cx, in_tile)
    }

    /// The part of a texel's address from its wrapped row `v`, with the
    /// level's tile-grid stride.
    fn tex_row(&mut self, k: TexKey, v: Value, stride: Value) -> Value {
        let vt = self.b.ins().band_imm_s(v, 127);
        let in_tile = if k.subtiled {
            let f = |e: &mut Self, sh: i64, m: i64, to: i64| {
                let s = e.b.ins().ushr_imm_s(vt, sh);
                let s = e.b.ins().band_imm_s(s, m);
                e.b.ins().ishl_imm_s(s, to)
            };
            let parts = [f(self, 0, 3, 3), f(self, 4, 3, 9), f(self, 2, 3, 11), f(self, 6, 1, 15)];
            parts.into_iter().reduce(|a, b| self.b.ins().bor(a, b)).unwrap()
        } else {
            self.b.ins().ishl_imm_s(vt, 9)
        };
        let ry = self.b.ins().ushr_imm_s(v, 7);
        let ry = self.b.ins().imul(ry, stride);
        let ry = self.b.ins().ishl_imm_s(ry, 16);
        self.b.ins().iadd(ry, in_tile)
    }

    /// `Texture::texel` at texture-TLB address `start + col + row`, as R,
    /// G, B, A: zero through an invalid or unmapped entry.
    fn texel(&mut self, t: &TexInv, start: Value, col: Value, row: Value) -> [Value; 4] {
        let k = t.k;
        let addr = self.b.ins().iadd(start, col);
        let addr = self.b.ins().iadd(addr, row);
        let entry = self.b.ins().ushr_imm_s(addr, 16);
        let byte = self.b.ins().band_imm_s(addr, 0xffff);
        // The entry's tile, if it is a texture TLB entry and mapped.
        let inr = self.b.ins().icmp_imm_s(IntCC::UnsignedLessThan, entry, 128);
        let zero = self.c(0);
        let idx = self.b.ins().select(inr, entry, zero);
        let i8_ = self.b.ins().ishl_imm_s(idx, 3);
        let pt = self.b.ins().iadd(t.tiles, i8_);
        let mr = MemFlagsData::trusted();
        let tb = self.b.ins().load(I64, mr, pt, 0);
        let mapped = self.b.ins().icmp_imm_s(IntCC::NotEqual, tb, -1);
        let valid = self.b.ins().band(inr, mapped);
        let o = self.b.ins().iadd(tb, byte);
        let n = k.bpt as u32;
        let host = self.addr(o, n);
        let zaddr = self.b.ins().iadd_imm_s(self.sctx, crm_soff!(zero) as i64);
        let a = self.b.ins().select(valid, host, zaddr);
        let p = self.load_host(a, n);
        let c = if n == 4 {
            let r = self.b.ins().ushr_imm_s(p, 24);
            let g = self.b.ins().ushr_imm_s(p, 16);
            let g = self.b.ins().band_imm_s(g, 0xff);
            let b = self.b.ins().ushr_imm_s(p, 8);
            let b = self.b.ins().band_imm_s(b, 0xff);
            let a = self.b.ins().band_imm_s(p, 0xff);
            [r, g, b, a]
        } else {
            self.texel16(k.typ, p)
        };
        c.map(|v| self.b.ins().select(valid, v, zero))
    }

    /// Level `level`'s start (texture-TLB address) and tile-grid stride.
    fn level_at(&mut self, level: Value) -> (Value, Value) {
        let l4 = self.b.ins().ishl_imm_s(level, 2);
        let pl = self.b.ins().iadd(self.sctx, l4);
        let mr = MemFlagsData::trusted();
        let start = self.b.ins().uload32(mr, pl, crm_soff!(lvl_start));
        let stride = self.b.ins().uload32(mr, pl, crm_soff!(lvl_stride));
        (start, stride)
    }

    /// `texel16`.
    fn texel16(&mut self, typ: u8, p: Value) -> [Value; 4] {
        let hi = self.b.ins().ushr_imm_s(p, 8);
        let lo = self.b.ins().band_imm_s(p, 0xff);
        let c255 = self.c(255);
        match typ {
            4 => [12, 8, 4, 0].map(|sh| {
                let v = self.b.ins().ushr_imm_s(p, sh);
                let v = self.b.ins().band_imm_s(v, 15);
                self.b.ins().imul_imm_s(v, 17)
            }),
            5 => [c255, c255, c255, lo],
            6 => [hi; 4],
            7 => [hi, hi, hi, c255],
            8 => [hi, hi, hi, lo],
            _ => {
                let c = |e: &mut Self, sh: i64| {
                    let v = e.b.ins().ushr_imm_s(p, sh);
                    let v = e.b.ins().band_imm_s(v, 31);
                    let a = e.b.ins().ishl_imm_s(v, 3);
                    let b = e.b.ins().ushr_imm_s(v, 2);
                    e.b.ins().bor(a, b)
                };
                let r = c(self, 10);
                let g = c(self, 5);
                let b = c(self, 0);
                let a = self.b.ins().band_imm_s(p, 0x8000);
                let on = self.b.ins().icmp_imm_s(IntCC::NotEqual, a, 0);
                let z = self.c(0);
                [r, g, b, self.b.ins().select(on, c255, z)]
            }
        }
    }

    /// `Texture::sample_level`: level `level` at (s, t), R, G, B, A in 8.8.
    fn sample_level(&mut self, t: &TexInv, level: Value, linear: bool, s: Value, tt: Value) -> [Value; 4] {
        let z = self.c(0);
        let wl = self.b.ins().isub(t.uw, level);
        let wl = self.b.ins().smax(wl, z);
        let hl = self.b.ins().isub(t.vw, level);
        let hl = self.b.ins().smax(hl, z);
        let at = |e: &mut Self, c: Value, l: Value| {
            let c = e.b.ins().iadd_imm_s(c, -(16384 << 16));
            let c = e.b.ins().ishl(c, l);
            e.b.ins().sshr_imm_s(c, 14)
        };
        let u = at(self, s, wl);
        let v = at(self, tt, hl);
        let k = t.k;
        let (start, stride) = self.level_at(level);
        if !linear {
            let u = self.b.ins().sshr_imm_s(u, 16);
            let v = self.b.ins().sshr_imm_s(v, 16);
            let u = self.wrap(u, wl, k.repeat_s);
            let v = self.wrap(v, hl, k.repeat_t);
            let col = self.tex_col(k, u);
            let row = self.tex_row(k, v, stride);
            let c = self.texel(t, start, col, row);
            return c.map(|x| self.b.ins().ishl_imm_s(x, 8));
        }
        let bits = k.wbits as i64;
        let one = 1i64 << bits;
        let u = self.b.ins().iadd_imm_s(u, -(1 << 15));
        let v = self.b.ins().iadd_imm_s(v, -(1 << 15));
        let frac = |e: &mut Self, c: Value| {
            let f = e.b.ins().band_imm_s(c, 0xffff);
            e.b.ins().ushr_imm_s(f, 16 - bits)
        };
        let fu = frac(self, u);
        let fv = frac(self, v);
        let u0 = self.b.ins().sshr_imm_s(u, 16);
        let v0 = self.b.ins().sshr_imm_s(v, 16);
        let u1 = self.b.ins().iadd_imm_s(u0, 1);
        let v1 = self.b.ins().iadd_imm_s(v0, 1);
        // Each of the four texels' columns and rows addressed once.
        let cols = [u0, u1].map(|u| {
            let u = self.wrap(u, wl, k.repeat_s);
            self.tex_col(k, u)
        });
        let rows = [v0, v1].map(|v| {
            let v = self.wrap(v, hl, k.repeat_t);
            self.tex_row(k, v, stride)
        });
        let a = self.texel(t, start, cols[0], rows[0]);
        let b = self.texel(t, start, cols[1], rows[0]);
        let c = self.texel(t, start, cols[0], rows[1]);
        let d = self.texel(t, start, cols[1], rows[1]);
        let cone = self.c(one);
        let gu = self.b.ins().isub(cone, fu);
        let gv = self.b.ins().isub(cone, fv);
        std::array::from_fn(|k| {
            let lerp = |e: &mut Self, x: Value, y: Value| {
                let p = e.b.ins().imul(x, gu);
                let q = e.b.ins().imul(y, fu);
                e.b.ins().iadd(p, q)
            };
            let top = lerp(self, a[k], b[k]);
            let bot = lerp(self, c[k], d[k]);
            let p = self.b.ins().imul(top, gv);
            let q = self.b.ins().imul(bot, fv);
            let s = self.b.ins().iadd(p, q);
            let s = self.b.ins().ishl_imm_s(s, 8);
            self.b.ins().ushr_imm_s(s, 2 * bits)
        })
    }

    /// `Texture::sample` (with `sample_filtered`): the map at (s, t) with
    /// level of detail `lod`, R, G, B, A in 8.8.
    pub fn tex_sample(&mut self, t: &TexInv, s: Value, tt: Value, lod: Value) -> [Value; 4] {
        let k = t.k;
        let zero = self.c(0);
        let mipmapped = k.min_filter >= 2;
        let pos = self.b.ins().icmp_imm_s(IntCC::SignedGreaterThan, lod, 0);
        let c = if !mipmapped {
            let min_linear = k.min_filter == 1;
            if !k.lod || min_linear == k.mag_linear {
                self.sample_level(t, zero, k.mag_linear, s, tt)
            } else {
                self.branch(pos, |e| e.sample_level(t, zero, min_linear, s, tt), |e| e.sample_level(t, zero, k.mag_linear, s, tt))
            }
        } else {
            let linear = matches!(k.min_filter, 3 | 5);
            self.branch(
                pos,
                |e| {
                    let last = t.last;
                    let z = e.c(0);
                    let clamp_l = |e: &mut Self, v: Value| {
                        let v = e.b.ins().smax(v, z);
                        e.b.ins().smin(v, last)
                    };
                    if k.min_filter <= 3 {
                        let l = e.b.ins().iadd_imm_s(lod, 8);
                        let l = e.b.ins().sshr_imm_s(l, 4);
                        let l = clamp_l(e, l);
                        return e.sample_level(t, l, linear, s, tt);
                    }
                    let l0 = e.b.ins().sshr_imm_s(lod, 4);
                    let l0 = clamp_l(e, l0);
                    let l1 = e.b.ins().iadd_imm_s(l0, 1);
                    let l1 = e.b.ins().smin(l1, last);
                    let l16 = e.b.ins().ishl_imm_s(l0, 4);
                    let f = e.b.ins().isub(lod, l16);
                    let f = e.clamp(f, 0, 16);
                    let mut a = e.sample_level(t, l0, linear, s, tt);
                    let mut b = e.sample_level(t, l1, linear, s, tt);
                    if k.trunc == 2 {
                        a = a.map(|v| e.b.ins().band_imm_s(v, !0xff));
                        b = b.map(|v| e.b.ins().band_imm_s(v, !0xff));
                    }
                    let c16 = e.c(16);
                    let g = e.b.ins().isub(c16, f);
                    std::array::from_fn(|i| {
                        let p = e.b.ins().imul(a[i], g);
                        let q = e.b.ins().imul(b[i], f);
                        let s = e.b.ins().iadd(p, q);
                        e.b.ins().ushr_imm_s(s, 4)
                    })
                },
                |e| e.sample_level(t, zero, k.mag_linear, s, tt),
            )
        };
        if k.trunc != 0 { c.map(|v| self.b.ins().band_imm_s(v, !0xff)) } else { c }
    }

    /// `CrimeRe::tex_env`: the texture function on fragment colour `f`
    /// (8 bits) and texel `tx` (8.8).
    pub fn tex_env(&mut self, t: &TexInv, tx: [Value; 4], f: [Value; 4]) -> [Value; 4] {
        let k = t.k;
        let rgba_map = matches!(k.typ, 2 | 4 | 5 | 6 | 8);
        let has_rgb = k.typ != 5;
        let rd = |e: &mut Self, n: Value, d: i64| {
            let n = if k.env_trunc { n } else { e.b.ins().iadd_imm_s(n, d / 2) };
            let q = if d == 256 {
                e.b.ins().ushr_imm_s(n, 8)
            } else {
                let dv = e.c(d);
                e.b.ins().udiv(n, dv)
            };
            let c = e.c(255);
            e.b.ins().umin(q, c)
        };
        const D: i64 = 255 * 256;
        match k.env {
            3 => {
                let c = |e: &mut Self, i: usize| if has_rgb { rd(e, tx[i], 256) } else { f[i] };
                let a = if rgba_map { rd(self, tx[3], 256) } else { f[3] };
                [c(self, 0), c(self, 1), c(self, 2), a]
            }
            1 => {
                let ta = if rgba_map { tx[3] } else { self.c(D) };
                let cd = self.c(D);
                let inv = self.b.ins().isub(cd, ta);
                let mix = |e: &mut Self, i: usize| {
                    let a = e.b.ins().ishl_imm_s(f[i], 8);
                    let a = e.b.ins().imul(a, inv);
                    let b = e.b.ins().imul(tx[i], ta);
                    let s = e.b.ins().iadd(a, b);
                    rd(e, s, D * 256)
                };
                [mix(self, 0), mix(self, 1), mix(self, 2), f[3]]
            }
            2 => {
                let mix = |e: &mut Self, i: usize| {
                    let cd = e.c(D);
                    let inv = e.b.ins().isub(cd, tx[i]);
                    let a = e.b.ins().imul(f[i], inv);
                    let b = e.b.ins().imul(t.envc[i], tx[i]);
                    let s = e.b.ins().iadd(a, b);
                    rd(e, s, D)
                };
                let a = if k.typ == 6 {
                    mix(self, 3)
                } else if rgba_map {
                    let p = self.b.ins().imul(f[3], tx[3]);
                    rd(self, p, D)
                } else {
                    f[3]
                };
                if has_rgb { [mix(self, 0), mix(self, 1), mix(self, 2), a] } else { [f[0], f[1], f[2], a] }
            }
            _ => {
                let m = |e: &mut Self, i: usize| {
                    let p = e.b.ins().imul(f[i], tx[i]);
                    rd(e, p, D)
                };
                let a = if rgba_map { m(self, 3) } else { f[3] };
                [m(self, 0), m(self, 1), m(self, 2), a]
            }
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl E<'_> {
    /// `tex_st` on the planes' starts, stored as two i64 at `a.co`.
    pub fn st_probe(&mut self, a: &super::compiler::Args) {
        let t = self.tex_inv(TexKey::default());
        let sv = self.ld64(crm_off!(sqp));
        let tv = self.ld64(crm_off!(tqp));
        let qv = self.ld64(crm_off!(qp));
        let [s, tt] = self.tex_st(&t, sv, tv, qv);
        let p = self.b.ins().iadd(self.base, a.co);
        self.b.ins().store(self.m, s, p, 0);
        self.b.ins().store(self.m, tt, p, 8);
    }
}
