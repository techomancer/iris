//! The kernels: triangles (`TriFrag::fragment`), GL lines and shaded points
//! (`LineFrag::block`) and register colours (`PaintFrag::block`).
//!
//! A triangle kernel walks its block a row at a time and steps every plane
//! it reads (colour, depth, fog, s/q, t/q, q) by its x slope from one pixel
//! to the next and by its y slope from one row to the next: the closed form
//! `v0 + dx (x - rx) + dy (y - ry)` the interpreter evaluates, to the bit,
//! since both wrap alike. A textured one with a level of detail carries the
//! coordinates it worked out for its right-hand neighbour into the next
//! pixel.

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types::{I64, I8};
use cranelift_codegen::ir::{Block, InstBuilder, Value};
use cranelift_frontend::Variable;

use super::compiler::{Args, E, P};
use super::tex::TexInv;
use super::{CtxPlane, LineKey, Nar, PaintKey, TriKey};

/// A plane the triangle kernel steps, and its row and pixel values.
struct Stepped {
    off: i32,
    row: Variable,
    px: Variable,
}

/// A triangle's per-primitive values, loaded in the entry block.
struct TriInv {
    shade: Option<[usize; 4]>,
    z: Option<usize>,
    fog: Option<usize>,
    /// s/q, t/q, q.
    st: Option<[usize; 3]>,
    cref: [Value; 4],
    flat: Value,
    aref: Value,
    bconst: [Value; 4],
    fogc: [Value; 4],
    sref_m: Value,
    sref: Value,
    svmask: Value,
    swmask: Value,
    tex: Option<TexInv>,
}

/// One pixel of a triangle: its coordinates, its row and column in the
/// block, and the stepped planes' values there.
struct Px {
    x: Value,
    y: Value,
    row512: Value,
    col: Value,
    v: Vec<Value>,
}

/// The neighbour's coordinates a textured pixel carries to the next
/// (valid, s, t).
struct Carry {
    ok: Variable,
    s: Variable,
    t: Variable,
}

fn plane_off(base: i32, i: usize) -> i32 {
    base + (i * std::mem::size_of::<CtxPlane>()) as i32
}

impl E<'_> {
    // ── triangles ────────────────────────────────────────────────────────

    /// A triangle's per-primitive values, loaded where a pixel needs them.
    fn tri_inv(&mut self, k: TriKey, offs: &[i32]) -> TriInv {
        let z = self.c(0);
        let mut n = 0;
        let mut next = || {
            n += 1;
            n - 1
        };
        let shade = if k.shaded { Some(std::array::from_fn(|_| next())) } else { None };
        let zi = if k.depth.is_some() || k.stencil.is_some() { Some(next()) } else { None };
        let fogi = if k.fog { Some(next()) } else { None };
        let st = if k.tex.is_some() { Some([next(), next(), next()]) } else { None };
        debug_assert_eq!(n, offs.len());
        let cref = if !k.shaded || k.tex.is_some() { self.ld32x4(crm_off!(cref)) } else { [z; 4] };
        let flat = if !k.shaded && !k.needs_rgba() && k.tex.is_none() { self.ld32(crm_off!(flat)) } else { z };
        let aref = if k.atest.is_some() { self.sld32(crm_soff!(aref)) } else { z };
        let bconst = if k.blend.is_some() { self.sld32x4(crm_soff!(bconst)) } else { [z; 4] };
        let fogc = if k.fog { self.sld32x4(crm_soff!(fogc)) } else { [z; 4] };
        let (sref, svmask, swmask, sref_m) = if k.stencil.is_some() {
            let (s, v, w) = (self.sld32(crm_soff!(sref)), self.sld32(crm_soff!(svmask)), self.sld32(crm_soff!(swmask)));
            let sm = self.b.ins().band(s, v);
            (s, v, w, sm)
        } else {
            (z, z, z, z)
        };
        let tex = k.tex.map(|t| self.tex_inv(t));
        TriInv { shade, z: zi, fog: fogi, st, cref, flat, aref, bconst, fogc, sref_m, sref, svmask, swmask, tex }
    }

    /// Field `f` (0 v0, 1 dx, 2 dy) of the plane at context offset `off`.
    fn plane_f(&mut self, off: i32, f: usize) -> Value {
        self.ld64(off + 8 * f as i32)
    }

    pub fn tri(&mut self, k: TriKey, a: &Args) {
        let z = self.c(0);
        let rx = self.ld64(crm_off!(rx));
        let ry = self.ld64(crm_off!(ry));
        // The planes stepped, in `tri_inv`'s order.
        let mut offs: Vec<i32> = Vec::new();
        if k.shaded {
            offs.extend((0..4).map(|i| plane_off(crm_off!(shade), i)));
        }
        if k.depth.is_some() || k.stencil.is_some() {
            offs.push(crm_off!(zp));
        }
        if k.fog {
            offs.push(crm_off!(fogp));
        }
        if k.tex.is_some() {
            offs.extend([crm_off!(sqp), crm_off!(tqp), crm_off!(qp)]);
        }
        // Every plane at the block's top-left pixel.
        let dx0 = self.b.ins().isub(a.bx, rx);
        let dy0 = self.b.ins().isub(a.by, ry);
        let stepped: Vec<Stepped> = offs
            .iter()
            .map(|&off| {
                let p = self.plane_ld(off);
                let ax = self.b.ins().imul(p.0[1], dx0);
                let ay = self.b.ins().imul(p.0[2], dy0);
                let v = self.b.ins().iadd(p.0[0], ax);
                let v = self.b.ins().iadd(v, ay);
                let row = self.b.declare_var(I64);
                self.b.def_var(row, v);
                Stepped { off, row, px: self.b.declare_var(I64) }
            })
            .collect();
        let carry = Carry { ok: self.b.declare_var(I8), s: self.b.declare_var(I64), t: self.b.declare_var(I64) };
        let lod_carry = k.tex.is_some_and(|t| t.lod);
        if lod_carry {
            let f = self.b.ins().iconst(I8, 0);
            self.b.def_var(carry.ok, f);
            self.b.def_var(carry.s, z);
            self.b.def_var(carry.t, z);
        }

        // Rows: the mask's bytes, lowest first; `rest` the rows left.
        let rest = self.b.declare_var(I64);
        self.b.def_var(rest, a.mask);
        let row = self.b.declare_var(I64);
        self.b.def_var(row, z);
        let bits = self.b.declare_var(I64);
        let col = self.b.declare_var(I64);
        let (head, rowb, rowgo, pixhead, pixbody, skip, pixadv, rowadv, exit) = (
            self.b.create_block(),
            self.b.create_block(),
            self.b.create_block(),
            self.b.create_block(),
            self.b.create_block(),
            self.b.create_block(),
            self.b.create_block(),
            self.b.create_block(),
            self.b.create_block(),
        );
        self.b.ins().jump(head, &[]);
        self.b.switch_to_block(head);
        let r = self.b.use_var(rest);
        self.b.ins().brif(r, rowb, &[], exit, &[]);

        self.b.switch_to_block(rowb);
        let r = self.b.use_var(rest);
        let byte = self.b.ins().band_imm_s(r, 0xff);
        self.b.ins().brif(byte, rowgo, &[], rowadv, &[]);

        // A row with pixels: from its first, every plane at that column.
        self.b.switch_to_block(rowgo);
        let lo = self.b.ins().ctz(byte);
        let bv = self.b.ins().ushr(byte, lo);
        self.b.def_var(bits, bv);
        self.b.def_var(col, lo);
        for s in &stepped {
            let rv = self.b.use_var(s.row);
            let dx = self.plane_f(s.off, 1);
            let a = self.b.ins().imul(dx, lo);
            let v = self.b.ins().iadd(rv, a);
            self.b.def_var(s.px, v);
        }
        if lod_carry {
            let f = self.b.ins().iconst(I8, 0);
            self.b.def_var(carry.ok, f);
        }
        self.b.ins().jump(pixhead, &[]);

        self.b.switch_to_block(pixhead);
        let bv = self.b.use_var(bits);
        let low = self.b.ins().band_imm_s(bv, 1);
        self.b.ins().brif(low, pixbody, &[], skip, &[]);

        // A gap in the row: nothing to carry across it.
        self.b.switch_to_block(skip);
        if lod_carry {
            let f = self.b.ins().iconst(I8, 0);
            self.b.def_var(carry.ok, f);
        }
        self.b.ins().jump(pixadv, &[]);

        self.b.switch_to_block(pixbody);
        let c = self.b.use_var(col);
        let rw = self.b.use_var(row);
        let px = Px {
            x: self.b.ins().iadd(a.bx, c),
            y: self.b.ins().iadd(a.by, rw),
            row512: self.b.ins().ishl_imm_s(rw, 9),
            col: c,
            v: stepped.iter().map(|s| self.b.use_var(s.px)).collect(),
        };
        let inv = self.tri_inv(k, &offs);
        self.tri_pixel(k, &inv, &offs, &px, &carry, a, pixadv);
        self.b.ins().jump(pixadv, &[]);

        // The next column.
        self.b.switch_to_block(pixadv);
        let bv = self.b.use_var(bits);
        let bv = self.b.ins().ushr_imm_s(bv, 1);
        self.b.def_var(bits, bv);
        let c = self.b.use_var(col);
        let c = self.b.ins().iadd_imm_s(c, 1);
        self.b.def_var(col, c);
        for s in &stepped {
            let v = self.b.use_var(s.px);
            let dx = self.plane_f(s.off, 1);
            let v = self.b.ins().iadd(v, dx);
            self.b.def_var(s.px, v);
        }
        self.b.ins().brif(bv, pixhead, &[], rowadv, &[]);

        // The next row.
        self.b.switch_to_block(rowadv);
        let r = self.b.use_var(rest);
        let r = self.b.ins().ushr_imm_s(r, 8);
        self.b.def_var(rest, r);
        let rw = self.b.use_var(row);
        let rw = self.b.ins().iadd_imm_s(rw, 1);
        self.b.def_var(row, rw);
        for s in &stepped {
            let v = self.b.use_var(s.row);
            let dy = self.plane_f(s.off, 2);
            let v = self.b.ins().iadd(v, dy);
            self.b.def_var(s.row, v);
        }
        self.b.ins().jump(head, &[]);

        self.b.switch_to_block(exit);
    }

    /// The fragment colour as RGBA, before fog (`TriFrag::rgba_tex`).
    fn tri_rgba_tex(&mut self, inv: &TriInv, sp: &[i32], px: &Px, carry: &Carry, cin: [Value; 3], chans: [Value; 4]) -> [Value; 4] {
        let Some(t) = &inv.tex else { return chans };
        let [si, ti, qi] = inv.st.unwrap();
        let (sv, tv, qv) = (px.v[si], px.v[ti], px.v[qi]);
        let q0 = self.b.ins().icmp_imm_s(IntCC::Equal, qv, 0);
        let cref = inv.cref;
        self.branch(
            q0,
            |_| cref,
            |e| {
                let lod_on = t.k.lod;
                // The centre's coordinates: carried from the left-hand
                // pixel when it worked them out.
                let [s0, t0] = if lod_on {
                    let [ok, cs, ct] = cin;
                    e.branch(ok, |_| [cs, ct], |e| e.tex_st(t, sv, tv, qv))
                } else {
                    e.tex_st(t, sv, tv, qv)
                };
                let lod = if lod_on {
                    let nx = |e: &mut Self, i: usize, d: usize| {
                        let s = e.plane_f(sp[i], d);
                        e.b.ins().iadd(px.v[i], s)
                    };
                    let (sx, tx_, qx) = (nx(e, si, 1), nx(e, ti, 1), nx(e, qi, 1));
                    let [s1, t1] = e.tex_st(t, sx, tx_, qx);
                    let (sy, ty, qy) = (nx(e, si, 2), nx(e, ti, 2), nx(e, qi, 2));
                    let [s2, t2] = e.tex_st(t, sy, ty, qy);
                    let on = e.b.ins().iconst(I8, 1);
                    e.b.def_var(carry.ok, on);
                    e.b.def_var(carry.s, s1);
                    e.b.def_var(carry.t, t1);
                    let d = |e: &mut Self, a: Value, b: Value| e.b.ins().isub(a, b);
                    let steps = [[d(e, s1, s0), d(e, t1, t0)], [d(e, s2, s0), d(e, t2, t0)]];
                    e.tex_lod(t, &steps)
                } else {
                    e.c(0)
                };
                let tx = e.tex_sample(t, s0, t0, lod);
                e.tex_env(t, tx, chans)
            },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn tri_pixel(&mut self, k: TriKey, inv: &TriInv, sp: &[i32], px: &Px, carry: &Carry, a: &Args, next: Block) {
        // What the left-hand pixel carried; whatever this pixel does, it
        // carries nothing on unless it says so.
        let cin = if k.tex.is_some_and(|t| t.lod) {
            let cin = [self.b.use_var(carry.ok), self.b.use_var(carry.s), self.b.use_var(carry.t)];
            let f = self.b.ins().iconst(I8, 0);
            self.b.def_var(carry.ok, f);
            cin
        } else {
            [px.x; 3]
        };
        let shade_v: Option<[Value; 4]> = inv.shade.map(|s| s.map(|i| px.v[i]));
        let channels = |e: &mut Self| -> [Value; 4] {
            match shade_v {
                Some(p) => p.map(|v| e.channel(v)),
                None => inv.cref,
            }
        };
        let rgba = |e: &mut Self| {
            let ch = channels(e);
            let mut c = e.tri_rgba_tex(inv, sp, px, carry, cin, ch);
            if let Some(fi) = inv.fog {
                c = e.fog_rgb(px.v[fi], inv.fogc, c);
            }
            c
        };
        let src = if k.needs_rgba() { Some(rgba(self)) } else { None };
        if let Some(f) = k.atest {
            let ok = self.cmp(f, src.unwrap()[3], inv.aref);
            self.need(ok, next);
        }
        if let Some(zi) = inv.z {
            self.depth_stencil(k, inv, px.v[zi], px, a.zo, next);
        }
        let (at, n) = self.pixel_at_rc(a.co, px.row512, px.col);
        let colour = match src {
            Some(c) if k.blend.is_some() => {
                let d = self.load_px(at, n);
                let d = self.unpack(d);
                let c = self.blend(k.blend.unwrap(), inv.bconst, c, d);
                if k.dither {
                    let f = if k.smooth { 0 } else { 8 };
                    let f = [self.c(f); 3];
                    self.pack_at(px.x, px.y, c, f)
                } else {
                    self.pack(c)
                }
            }
            Some(c) if k.dither => {
                let f = self.frac(k, shade_v);
                self.pack_at(px.x, px.y, c, f)
            }
            Some(c) => self.pack(c),
            None if !k.shaded && k.tex.is_none() => inv.flat,
            None => {
                let c = rgba(self);
                self.pack(c)
            }
        };
        self.put(at, n, colour);
    }

    /// `TriFrag::frac_at`: what each channel carries below its 8 bits.
    fn frac(&mut self, k: TriKey, planes: Option<[Value; 4]>) -> [Value; 3] {
        if !k.smooth {
            return [self.c(8); 3];
        }
        match planes {
            Some(p) if !k.fog && k.tex.is_none() => std::array::from_fn(|i| {
                let v = self.clamp(p[i], 0, 255 << 12);
                let v = self.b.ins().ushr_imm_s(v, 8);
                self.b.ins().band_imm_s(v, 15)
            }),
            _ => [self.c(0); 3],
        }
    }

    /// The stencil and depth tests and writes, `zv` the depth stepper's
    /// value; to `next` when the fragment goes no further.
    fn depth_stencil(&mut self, k: TriKey, inv: &TriInv, zv: Value, px: &Px, zo: Value, next: Block) {
        let zs = self.b.ins().sshr_imm_s(zv, 12);
        let zs = self.clamp(zs, 0, 0xff_ffff);
        let c4 = self.b.ins().ishl_imm_s(px.col, 2);
        let zg = self.b.ins().iadd(zo, px.row512);
        let zg = self.b.ins().iadd(zg, c4);
        let old = self.load_px(zg, 4);
        let sd = self.b.ins().ushr_imm_s(old, 24);
        let zd = self.b.ins().band_imm_s(old, 0xff_ffff);
        if let Some([sfunc, fail, _, _]) = k.stencil {
            let sdm = self.b.ins().band(sd, inv.svmask);
            let ok = self.cmp(sfunc, inv.sref_m, sdm);
            let failb = self.b.create_block();
            let cont = self.b.create_block();
            self.b.ins().brif(ok, cont, &[], failb, &[]);
            self.b.switch_to_block(failb);
            self.b.seal_block(failb);
            let s = self.sop(inv, fail, sd);
            let changed = self.b.ins().icmp(IntCC::NotEqual, s, sd);
            self.when(changed, |e| {
                let hi = e.b.ins().ishl_imm_s(s, 24);
                let w = e.b.ins().bor(hi, zd);
                e.store_px(zg, 4, w);
            });
            self.b.ins().jump(next, &[]);
            self.b.switch_to_block(cont);
            self.b.seal_block(cont);
        }
        let zpass = match k.depth {
            Some((f, _)) => self.cmp(f, zs, zd),
            None => self.b.ins().iconst(I8, 1),
        };
        let s = match k.stencil {
            Some([_, _, zfail, pass]) => {
                let a = self.sop(inv, pass, sd);
                let b = self.sop(inv, zfail, sd);
                self.b.ins().select(zpass, a, b)
            }
            None => sd,
        };
        let z = match k.depth {
            Some((_, true)) => self.b.ins().select(zpass, zs, zd),
            _ => zd,
        };
        let ds = self.b.ins().icmp(IntCC::NotEqual, s, sd);
        let dz = self.b.ins().icmp(IntCC::NotEqual, z, zd);
        let changed = self.b.ins().bor(ds, dz);
        self.when(changed, |e| {
            let hi = e.b.ins().ishl_imm_s(s, 24);
            let w = e.b.ins().bor(hi, z);
            e.store_px(zg, 4, w);
        });
        self.need(zpass, next);
    }

    /// `TriFrag::sop`: stencil op `op` on stored value `s`, through the
    /// write mask.
    fn sop(&mut self, inv: &TriInv, op: u8, s: Value) -> Value {
        let v = match op {
            1 => self.c(0),
            2 => self.b.ins().band_imm_s(inv.sref, 0xff),
            3 => {
                let p = self.b.ins().iadd_imm_s(s, 1);
                let c = self.c(255);
                self.b.ins().umin(p, c)
            }
            4 => {
                let p = self.b.ins().iadd_imm_s(s, -1);
                let z = self.c(0);
                self.b.ins().smax(p, z)
            }
            5 => {
                let n = self.b.ins().bnot(s);
                self.b.ins().band_imm_s(n, 0xff)
            }
            _ => s,
        };
        let keep = self.b.ins().band_not(s, inv.swmask);
        let put = self.b.ins().band(v, inv.swmask);
        self.b.ins().bor(keep, put)
    }

    // ── GL lines ─────────────────────────────────────────────────────────

    pub fn line(&mut self, k: LineKey, a: &Args) {
        self.mask_loop(a.mask, |e, i, next| {
            let z = e.c(0);
            let s0 = e.ld64(crm_off!(rx));
            let s1 = if k.aa { e.ld64(crm_off!(s1)) } else { z };
            let ends = if k.aa { e.ld32(crm_off!(ends)) } else { z };
            // Colour starts and slopes along the major axis.
            let shade: [P; 4] = if k.smooth { std::array::from_fn(|i| e.plane_ld(plane_off(crm_off!(shade), i))) } else { [P([z; 3]); 4] };
            let flat = if !k.smooth { e.ld32x4(crm_off!(cref)) } else { [z; 4] };
            let zp = if k.depth.is_some() { e.plane_ld(crm_off!(zp)) } else { P([z; 3]) };
            let tp = if k.tex.is_some() { [e.plane_ld(crm_off!(sqp)), e.plane_ld(crm_off!(tqp)), e.plane_ld(crm_off!(qp))] } else { [P([z; 3]); 3] };
            let bconst = if k.blend.is_some() { e.sld32x4(crm_soff!(bconst)) } else { [z; 4] };
            let tex = k.tex.map(|t| e.tex_inv(t));
            let col = e.b.ins().band_imm_s(i, 7);
            let row = e.b.ins().ushr_imm_s(i, 3);
            let x = e.b.ins().iadd(a.bx, col);
            let y = e.b.ins().iadd(a.by, row);
            let m = if k.steep { y } else { x };
            let d = e.b.ins().isub(m, s0);
            let at = |e: &mut Self, p: P, d: Value| {
                let v = e.b.ins().imul(p.0[1], d);
                e.b.ins().iadd(p.0[0], v)
            };
            let (mut c, mut fr) = if k.smooth {
                let v: [Value; 4] = std::array::from_fn(|i| at(e, shade[i], d));
                let c = v.map(|v| e.channel(v));
                let fr: [Value; 3] = std::array::from_fn(|i| {
                    let x = e.clamp(v[i], 0, 255 << 12);
                    let x = e.b.ins().ushr_imm_s(x, 8);
                    e.b.ins().band_imm_s(x, 15)
                });
                (c, fr)
            } else {
                (flat, [e.c(8); 3])
            };
            if let Some(t) = &tex {
                // `LineFrag::texel`: nothing where q's divider value is 0.
                let qv = at(e, tp[2], d);
                let qd = e.b.ins().sshr_imm_s(qv, 12);
                let qnz = e.b.ins().icmp_imm_s(IntCC::NotEqual, qd, 0);
                let (cc, ff) = (c, fr);
                let out: [Value; 7] = e.branch(
                    qnz,
                    |e| {
                        let sv = at(e, tp[0], d);
                        let tv = at(e, tp[1], d);
                        let [s0_, t0_] = e.tex_st(t, sv, tv, qv);
                        let lod = if t.k.lod {
                            let d1 = e.b.ins().iadd_imm_s(d, 1);
                            let q1 = at(e, tp[2], d1);
                            let q1d = e.b.ins().sshr_imm_s(q1, 12);
                            let s1v = at(e, tp[0], d1);
                            let t1v = at(e, tp[1], d1);
                            let [s1_, t1_] = e.tex_st(t, s1v, t1v, q1);
                            let ds = e.b.ins().isub(s1_, s0_);
                            let dt = e.b.ins().isub(t1_, t0_);
                            let l = e.tex_lod(t, &[[ds, dt]]);
                            let ok = e.b.ins().icmp_imm_s(IntCC::NotEqual, q1d, 0);
                            let z = e.c(0);
                            e.b.ins().select(ok, l, z)
                        } else {
                            e.c(0)
                        };
                        let tx = e.tex_sample(t, s0_, t0_, lod);
                        let c = e.tex_env(t, tx, cc);
                        let z = e.c(0);
                        [c[0], c[1], c[2], c[3], z, z, z]
                    },
                    |_| [cc[0], cc[1], cc[2], cc[3], ff[0], ff[1], ff[2]],
                );
                c = [out[0], out[1], out[2], out[3]];
                fr = [out[4], out[5], out[6]];
            }
            if k.aa {
                // The coverage, scaled by the end coverage at either end.
                let cp = e.b.ins().iadd(a.extra, i);
                let cov = e.b.ins().uload8(I64, e.m, cp, 0);
                let c64 = e.c(64);
                let first = e.b.ins().icmp(IntCC::Equal, m, s0);
                let e0 = e.b.ins().ushr_imm_s(ends, 8);
                let e0 = e.b.ins().band_imm_s(e0, 0xff);
                let endc = e.b.ins().select(first, e0, c64);
                let last = e.b.ins().icmp(IntCC::Equal, m, s1);
                let e1 = e.b.ins().band_imm_s(ends, 0xff);
                let x = e.b.ins().imul(endc, e1);
                let x = e.b.ins().ushr_imm_s(x, 6);
                let endc = e.b.ins().select(last, x, endc);
                let a3 = e.b.ins().imul(c[3], cov);
                let c255 = e.c(255);
                let a3 = e.b.ins().udiv(a3, c255);
                let a3 = e.b.ins().imul(a3, endc);
                c[3] = e.b.ins().ushr_imm_s(a3, 6);
            }
            // `LineFrag::plot`.
            if let Some((zf, zw)) = k.depth {
                let zv = at(e, zp, d);
                let zs = e.b.ins().sshr_imm_s(zv, 12);
                let zs = e.clamp(zs, 0, 0xff_ffff);
                let c4 = e.b.ins().ishl_imm_s(col, 2);
                let r512 = e.b.ins().ishl_imm_s(row, 9);
                let zg = e.b.ins().iadd(a.zo, r512);
                let zg = e.b.ins().iadd(zg, c4);
                let old = e.load_px(zg, 4);
                let zd = e.b.ins().band_imm_s(old, 0xff_ffff);
                let ok = e.cmp(zf, zs, zd);
                e.need(ok, next);
                if zw {
                    let ch = e.b.ins().icmp(IntCC::NotEqual, zs, zd);
                    e.when(ch, |e| {
                        let hi = e.b.ins().band_imm_s(old, 0xff00_0000);
                        let w = e.b.ins().bor(hi, zs);
                        e.store_px(zg, 4, w);
                    });
                }
            }
            let (at_, n) = e.pixel_at(a.co, i);
            let fr = if k.blend.is_some() && k.smooth { [e.c(0); 3] } else { fr };
            let v = match e.out.nar {
                Nar::Byte332(_) => {
                    let c = match k.blend {
                        Some(f) => {
                            let d = e.load_px(at_, 1);
                            let d = e.unpack(d);
                            e.blend(f, bconst, c, d)
                        }
                        None => c,
                    };
                    if k.dither { e.pack_at(x, y, c, fr) } else { e.pack332(c[0], c[1], c[2]) }
                }
                Nar::Half(_) => {
                    let dw = e.load_px(at_, 2);
                    let c = match k.blend {
                        Some(f) => {
                            let dc = e.unpack(dw);
                            e.blend(f, bconst, c, dc)
                        }
                        None => c,
                    };
                    let five: [Value; 3] = if k.dither {
                        let m = e.dither_m(x, y);
                        std::array::from_fn(|i| e.dither_to(c[i], fr[i], 5, m))
                    } else {
                        std::array::from_fn(|i| e.b.ins().ushr_imm_s(c[i], 3))
                    };
                    let keep = e.b.ins().band_imm_s(dw, 0x8000);
                    let z = e.c(0);
                    let v = e.pack1555(z, five[0], five[1], five[2]);
                    e.b.ins().bor(keep, v)
                }
                Nar::Word => {
                    let rgb = match k.blend {
                        Some(f) => {
                            let dw = e.load_px(at_, 4);
                            let mut dc = e.unpack(dw);
                            dc[3] = e.c(255);
                            e.blend(f, bconst, c, dc)
                        }
                        None => c,
                    };
                    e.pack_word([rgb[0], rgb[1], rgb[2], c[3]])
                }
            };
            e.put(at_, n, v);
        });
    }

    // ── register colours ─────────────────────────────────────────────────

    pub fn paint(&mut self, k: PaintKey, a: &Args) {
        self.mask_loop(a.mask, |e, i, _next| {
            let (fgv, bgv) = (e.ld32(crm_off!(fgv)), e.ld32(crm_off!(bgv)));
            let (fgc, bgc) = if k.dither { (e.ld32x4(crm_off!(fgc)), e.ld32x4(crm_off!(bgc))) } else { ([fgv; 4], [fgv; 4]) };
            let fg = e.bit(a.extra, i);
            let (at, n) = e.pixel_at(a.co, i);
            let v = if k.dither {
                let c: [Value; 4] = std::array::from_fn(|j| e.b.ins().select(fg, fgc[j], bgc[j]));
                let col = e.b.ins().band_imm_s(i, 7);
                let row = e.b.ins().ushr_imm_s(i, 3);
                let x = e.b.ins().iadd(a.bx, col);
                let y = e.b.ins().iadd(a.by, row);
                let f = [e.c(8); 3];
                e.pack_at(x, y, c, f)
            } else {
                e.b.ins().select(fg, fgv, bgv)
            };
            e.put(at, n, v);
        });
    }
}
