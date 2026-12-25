//! Triangles: setup and the walk, per pixel. See `triangle`.

use super::*;

/// A value the engine steps across a primitive, in its register units:
/// `v0` at the reference pixel and integer slopes per pixel in x and y.
/// Stepping adds integers, so the value at any pixel is the closed form,
/// exactly (8.12 colour, 25.12 depth, 9.12 fog, s/q t/q q).
#[derive(Clone, Copy, Default)]
pub(super) struct Plane {
    pub(super) v0: i64,
    pub(super) dx: i64,
    pub(super) dy: i64,
}

impl Plane {
    #[inline(always)]
    pub(super) fn at(&self, dx: i64, dy: i64) -> i64 {
        self.v0 + self.dx * dx + self.dy * dy
    }
}

/// A GL vertex coordinate in 1/64 pixel (13.6, `gl_coord`).
#[inline(always)]
pub(super) fn gl_fixed(w: u32) -> i64 {
    (w & 0x7f_ffff) as i64
}

/// a / b rounded down, for any signs.
#[inline(always)]
pub(super) fn div_floor(a: i64, b: i64) -> i64 {
    let q = a / b;
    if (a % b != 0) && ((a < 0) != (b < 0)) { q - 1 } else { q }
}


/// The comparison functions of the depth and stencil tests (and of the
/// alpha test): NEVER, LESS, EQUAL, LEQUAL, GREATER, NOTEQUAL, GEQUAL,
/// ALWAYS.
#[inline(always)]
pub(super) fn cmp_fn(f: u32, a: u32, b: u32) -> bool {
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

/// A triangle's fragment state, decoded from the registers once: what the
/// block kernel (`TriFrag::block`) needs at every pixel.
pub(super) struct TriFrag {
    dst: Buf,
    dmode: u32,
    /// The reference pixel every plane is measured from.
    rx: i64,
    ry: i64,
    shade: [Plane; 4],
    smooth: bool,
    shaded: bool,
    /// The colour at the reference pixel.
    cref: [u32; 4],
    /// The packed colour of an untextured, unshaded, unfogged triangle.
    flat: u32,
    half: bool,
    b332: bool,
    b332_off: usize,
    half_off: usize,
    dither: bool,
    tex: Option<Texture>,
    sq: Plane,
    tq: Plane,
    qp: Plane,
    ks: i64,
    kt: i64,
    fog: bool,
    fogp: Plane,
    fog_colour: u32,
    plain: bool,
    atest: bool,
    blend: bool,
    afunc: u32,
    aref: u32,
    bfunc: u32,
    bconst: u32,
    depth: bool,
    zmask: bool,
    zp: Plane,
    zfunc: u32,
    stencil: bool,
    smode: u32,
    sref: u32,
    svmask: u32,
    sfunc: u32,
    swmask: u32,
    /// Whether any pixel needs the RGBA colour (rather than `colour_at`).
    needs_rgba: bool,
    /// The compiled kernel for this pipeline, when there is one.
    jit: Option<super::jit::Compiled>,
}

/// The depth/stencil buffer: 32-bit words through TLB C.
pub(super) const ZBUF: Buf = Buf { tlb: TLB_A + 0x400, bd: 4 };

impl TriFrag {
    /// Channel `k` at pixel (x, y): its stepped value's integer part, clamped.
    #[inline(always)]
    fn channel(&self, k: usize, x: i64, y: i64) -> u32 {
        (self.shade[k].at(x - self.rx, y - self.ry) >> 12).clamp(0, 255) as u32
    }

    fn pack(&self, [cr, cg, cb, ca]: [u32; 4]) -> u32 {
        if self.b332 {
            CrimeRe::pack332([cr, cg, cb, ca], None, [0; 3])
        } else if self.half {
            let c5 = |c: u32| c >> 3;
            (u32::from(ca >= 0x80) << 15) | (c5(cr) << 10) | (c5(cg) << 5) | c5(cb)
        } else {
            let rgba = (cr << 24) | (cg << 16) | (cb << 8) | ca;
            match (self.dmode >> 4) & 0xf {
                0 => cr,
                1 => rgba >> 8,
                3 => rgba.swap_bytes(),
                _ => rgba,
            }
        }
    }

    /// `frac` is each channel's fraction in sixteenths (`dither_to`).
    fn pack_at(&self, x: i32, y: i32, [cr, cg, cb, ca]: [u32; 4], frac: [u32; 3]) -> u32 {
        if self.b332 {
            return CrimeRe::pack332([cr, cg, cb, ca], Some((x, y)), frac);
        }
        let d = |c: u32, f: u32| CrimeRe::dither_to(c * 16 + f, 5, x, y);
        (u32::from(ca >= 0x80) << 15) | (d(cr, frac[0]) << 10) | (d(cg, frac[1]) << 5) | d(cb, frac[2])
    }

    fn unpack(&self, v: u32) -> [u32; 4] {
        if self.b332 {
            CrimeRe::unpack332(v)
        } else if self.half {
            CrimeRe::unpack1555(v)
        } else {
            let v = match (self.dmode >> 4) & 0xf {
                1 => (v << 8) | 0xff,
                3 => v.swap_bytes(),
                _ => v,
            };
            [v >> 24, (v >> 16) & 0xff, (v >> 8) & 0xff, v & 0xff]
        }
    }

    /// Every channel at pixel (x, y).
    #[inline(always)]
    fn channels(&self, x: i64, y: i64) -> [u32; 4] {
        [self.channel(0, x, y), self.channel(1, x, y), self.channel(2, x, y), self.channel(3, x, y)]
    }

    /// The source colour at a pixel as RGBA, before fog and packing.
    #[inline(always)]
    fn rgba_tex<R: RegFile + ?Sized>(&self, r: &R, mem: &RamWindow, px: i64, py: i64) -> [u32; 4] {
        match &self.tex {
            Some(t) => self.rgba_textured(r, mem, t, px, py),
            None if self.shaded => self.channels(px, py),
            None => self.cref,
        }
    }

    /// `rgba_tex` with a texture. Not inlined: untextured fragments then
    /// return their colour in place, where the shared exit copied it from
    /// words just written and stalled for as long as the rest of the pixel.
    #[inline(never)]
    fn rgba_textured<R: RegFile + ?Sized>(&self, r: &R, mem: &RamWindow, t: &Texture, px: i64, py: i64) -> [u32; 4] {
        let (dx, dy) = (px - self.rx, py - self.ry);
        if self.qp.at(dx, dy) == 0 {
            return self.cref;
        }
        let st = |dx: i64, dy: i64| {
            let d = CrimeRe::persp_q(self.qp.at(dx, dy));
            if d == 0 {
                return (0, 0);
            }
            (tex_coord(CrimeRe::persp_q(self.sq.at(dx, dy)), d, self.ks), tex_coord(CrimeRe::persp_q(self.tq.at(dx, dy)), d, self.kt))
        };
        let (s0, t0) = st(dx, dy);
        // Level of detail from the texel steps to the next pixel in x and
        // y, at the base level (spec 7.3.7.5).
        let lod = {
            let ((sx, tx_), (sy, ty)) = (st(dx + 1, dy), st(dx, dy + 1));
            CrimeRe::tex_lod(t, [(sx - s0, tx_ - t0), (sy - s0, ty - t0)])
        };
        let tx = t.sample(r, mem, s0, t0, lod);
        CrimeRe::tex_env(r, t, tx, self.channels(px, py))
    }

    #[inline(always)]
    fn rgba_at<R: RegFile + ?Sized>(&self, r: &R, mem: &RamWindow, px: i64, py: i64) -> [u32; 4] {
        let c = self.rgba_tex(r, mem, px, py);
        if !self.fog {
            return c;
        }
        CrimeRe::fog_rgb(self.fog_colour, self.fogp.at(px - self.rx, py - self.ry), c)
    }

    /// What a colour carries below its 8 bits into dithering: a flat FG
    /// colour half a step, a shaded one the fraction of its stepped value
    /// (the real O2's 3,3,2 and 5,5,5 ramps).
    fn frac_at(&self, px: i64, py: i64) -> [u32; 3] {
        if !self.smooth {
            [8; 3]
        } else if self.shaded && self.plain {
            [0, 1, 2].map(|k| (self.shade[k].at(px - self.rx, py - self.ry).clamp(0, 255 << 12) >> 8) as u32 & 15)
        } else {
            [0; 3]
        }
    }

    /// The ops in libGLcore's order (__glCrmPassStencilMode): KEEP, ZERO,
    /// REPLACE, INCR, DECR, INVERT; INCR and DECR saturate as in GL 1.1.
    /// Through the write mask. mirrors' floor mark, ALWAYS and INCR
    /// (0x01ff7333) into a cleared buffer, had been read as REPLACE, which
    /// then dropped real REPLACEs (2).
    fn sop(&self, op: u32, s: u32) -> u32 {
        let v = match op {
            1 => 0,
            2 => self.sref & 0xff,
            3 => (s + 1).min(255),
            4 => s.saturating_sub(1),
            5 => !s & 0xff,
            _ => s,
        };
        (s & !self.swmask) | (v & self.swmask)
    }

    /// The interpreter's block kernel: every fragment of `b`.
    pub(super) fn block<R: RegFile + ?Sized>(&self, r: &R, mem: &mut RamWindow, b: &Block8) {
        let cbase = block_base(r, mem, self.dst, b);
        let zbase = if self.depth || self.stencil { block_base(r, mem, ZBUF, b) } else { None };
        // The compiled kernel draws blocks whose buffers are all mapped.
        if let (Some(j), Some(co)) = (&self.jit, cbase) {
            if let Some(zo) = if j.zbuf() { zbase } else { Some(0) } {
                j.run(mem, co, zo, b.x, b.y, b.mask, 0);
                return;
            }
        }
        for (i, x, y) in pixels(b, b.mask) {
            self.fragment(r, mem, x as i32, y as i32, cbase.map(|o| o + pix_off(i, self.dst.bd)), zbase.map(|o| o + pix_off(i, 4)));
        }
    }

    /// One fragment at (x, y): its colour word at `co` and its depth and
    /// stencil word at `zo`, where those are mapped.
    #[inline(always)]
    fn fragment<R: RegFile + ?Sized>(&self, r: &R, mem: &mut RamWindow, x: i32, y: i32, co: Option<usize>, zo: Option<usize>) {
        let (px, py) = (x as i64, y as i64);
        // GL order: the alpha test before the depth test, so a rejected
        // fragment leaves depth alone.
        let src = if self.needs_rgba { Some(self.rgba_at(r, mem, px, py)) } else { None };
        if self.atest && !CrimeRe::alpha_pass(self.afunc, self.aref, src.unwrap()[3]) {
            return;
        }
        // GL order: the stencil test, then depth; the stencil op is chosen
        // by which of them failed.
        if self.depth || self.stencil {
            let zs = (self.zp.at(px - self.rx, py - self.ry) >> 12).clamp(0, 0xff_ffff) as u32;
            if let Some(zo) = zo {
                let old = CrimeRe::get_px(mem, zo, 4);
                let (sd, zd) = (old >> 24, old & 0xff_ffff);
                let smode = self.smode;
                // GL: the reference, masked, against the stored value.
                if self.stencil && !cmp_fn(self.sfunc, self.sref & self.svmask, sd & self.svmask) {
                    let s = self.sop((smode >> 8) & 15, sd);
                    if s != sd {
                        mem.put_be(zo, 4, s << 24 | zd);
                    }
                    return;
                }
                let zpass = !self.depth || cmp_fn(self.zfunc, zs, zd);
                let s = if self.stencil { self.sop(if zpass { smode & 15 } else { (smode >> 4) & 15 }, sd) } else { sd };
                let z = if zpass && self.depth && self.zmask { zs } else { zd };
                if s != sd || z != zd {
                    mem.put_be(zo, 4, s << 24 | z);
                }
                if !zpass {
                    return;
                }
            }
        }
        let Some(o) = co else { return };
        let colour = match src {
            Some(c) if self.blend => {
                let (at, n) = if self.b332 { (o + self.b332_off, 1) } else if self.half { (o + self.half_off, 2) } else { (o, 4) };
                let c = CrimeRe::blend(self.bfunc, self.bconst, c, self.unpack(CrimeRe::get_px(mem, at, n)));
                if self.dither { self.pack_at(x, y, c, if self.smooth { [0; 3] } else { [8; 3] }) } else { self.pack(c) }
            }
            Some(c) if self.dither => self.pack_at(x, y, c, self.frac_at(px, py)),
            Some(c) => self.pack(c),
            None => {
                if self.tex.is_none() && !self.shaded && !self.fog {
                    self.flat
                } else {
                    self.pack(self.rgba_at(r, mem, px, py))
                }
            }
        };
        if self.b332 {
            CrimeRe::put(r, mem, o + self.b332_off, 1, colour);
        } else if self.half {
            CrimeRe::put(r, mem, o + self.half_off, 2, colour);
        } else {
            CrimeRe::put(r, mem, o, self.dst.bd, colour);
        }
    }
}

/// A triangle's edges as integer functions of the pixel: e(x, y) =
/// a x + b y + c, the pixel covered where all three are >= 0 (the top-left
/// rule folded into c).
pub(super) struct Edges {
    e: [(i64, i64, i64); 3],
    /// The bounding box, inclusive, clamped to 0..4095.
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
}

impl Edges {
    /// None for a triangle of no area. Vertices in 1/64 pixel, pixel
    /// centres on integers.
    fn new(v: [(i64, i64); 3]) -> Option<Edges> {
        // Signed area, so the edge functions agree in sign inside.
        let area = (v[1].0 - v[0].0) * (v[2].1 - v[0].1) - (v[1].1 - v[0].1) * (v[2].0 - v[0].0);
        if area == 0 {
            return None;
        }
        let s = area.signum();
        // e(X, Y) = s ((b.x - a.x)(Y - a.y) - (b.y - a.y)(X - a.x)) in
        // 1/4096 pixel, X = 64 x, Y = 64 y. Top-left rule: a pixel centre
        // exactly on an edge belongs to the triangle only for a top or left
        // edge, so the others need e >= 1.
        let edge = |a: (i64, i64), b: (i64, i64)| {
            let (dx, dy) = (s * (b.0 - a.0), s * (b.1 - a.1));
            let top_left = (dy == 0 && dx < 0) || dy > 0;
            (-dy * 64, dx * 64, -dx * a.1 + dy * a.0 - i64::from(!top_left))
        };
        let ceil64 = |v: i64| -div_floor(-v, 64);
        Some(Edges {
            e: [edge(v[0], v[1]), edge(v[1], v[2]), edge(v[2], v[0])],
            x0: div_floor(v.iter().map(|p| p.0).min().unwrap(), 64).max(0) as i32,
            x1: ceil64(v.iter().map(|p| p.0).max().unwrap()).min(4095) as i32,
            y0: div_floor(v.iter().map(|p| p.1).min().unwrap(), 64).max(0) as i32,
            y1: ceil64(v.iter().map(|p| p.1).max().unwrap()).min(4095) as i32,
        })
    }

    /// Hand every covered 8x8 block, its mask cut by `clip`, to `run`.
    #[inline(always)]
    pub(super) fn walk(&self, mem: &mut RamWindow, clip: &Clip, mut run: impl FnMut(&mut RamWindow, &Block8)) {
        if self.x0 > self.x1 || self.y0 > self.y1 {
            return;
        }
        let open = clip.open();
        let mut by = self.y0 & !7;
        while by <= self.y1 {
            let mut bx = self.x0 & !7;
            // The bounding box cuts only the outer blocks.
            let edge_y = by < self.y0 || by + 7 > self.y1;
            while bx <= self.x1 {
                if let Some(mut mask) = self.block_mask(bx as i64, by as i64) {
                    if edge_y || bx < self.x0 || bx + 7 > self.x1 {
                        mask &= rect_mask(self.x0, self.y0, self.x1 + 1, self.y1 + 1, bx, by);
                    }
                    if !open && mask != 0 {
                        mask &= clip.block_mask(mem, bx as u32, by as u32);
                    }
                    if mask != 0 {
                        run(mem, &Block8 { x: bx as u32, y: by as u32, mask, fg: mask });
                    }
                }
                bx += 8;
            }
            by += 8;
        }
    }

    /// The pixels of block (bx, by) inside every edge; None if none can be.
    #[inline]
    fn block_mask(&self, bx: i64, by: i64) -> Option<u64> {
        let mut full = true;
        let mut at = [0i64; 3];
        for (k, &(a, b, c)) in self.e.iter().enumerate() {
            let e0 = a * bx + b * by + c;
            let hi = e0 + 7 * a.max(0) + 7 * b.max(0);
            if hi < 0 {
                return None;
            }
            let lo = e0 + 7 * a.min(0) + 7 * b.min(0);
            full &= lo >= 0;
            at[k] = e0;
        }
        if full {
            return Some(!0);
        }
        // Along a row each edge admits one run of columns: e0 + a i >= 0
        // is i >= ceil(-e0 / a) for a > 0 and i <= floor(e0 / -a) for a < 0.
        let mut m = 0u64;
        for j in 0..8 {
            let (mut lo, mut hi) = (0i64, 7i64);
            for k in 0..3 {
                let (a, row) = (self.e[k].0, at[k] + self.e[k].1 * j);
                if a > 0 {
                    lo = lo.max(-div_floor(row, a));
                } else if a < 0 {
                    hi = hi.min(div_floor(row, -a));
                } else if row < 0 {
                    hi = -1;
                }
            }
            if lo <= hi {
                m |= ((0xffu64 >> (7 - hi)) & (0xffu64 << lo)) << (8 * j);
            }
        }
        (m != 0).then_some(m)
    }
}

impl CrimeRe {
    /// A triangle: three vertices at 0x2080/0x2088/0x2090 (x in the high
    /// word, y in the low), floats biased by 2^17 so the mantissa holds
    /// 13.6 fixed point, plus the signed window offset. Colour from the
    /// shade registers, 8.12 RGBA. IRIX's desktop fills its icon
    /// backgrounds and vector icons this way, flat-shaded and opaque.
    ///
    /// Integer throughout: vertices in 1/64 pixel, edge functions in
    /// 1/4096, every stepped value a `Plane` in register units. Walked in
    /// 8x8 blocks (`Edges::walk`), each run by `TriFrag::block`. None for a
    /// triangle of no area.
    pub(super) fn triangle(&self, r: &PipeRegs, dst: Buf, ox: i32, oy: i32) -> Option<(TriFrag, Edges)> {
        let g = |off: u32| r[(off / 4) as usize];
        let fv = |off: u32| -> (i64, i64) { (gl_fixed(g(off)) + 64 * ox as i64, gl_fixed(g(off + 4)) + 64 * oy as i64) };
        let v = [fv(TRI_V0), fv(TRI_V0 + 8), fv(TRI_V0 + 16)];
        let edges = Edges::new(v)?;
        Some((self.tri_frag(r, dst, v), edges))
    }

    /// A triangle's fragment state from its registers and its vertices
    /// (1/64 pixel, window offset applied).
    pub(super) fn tri_frag(&self, r: &PipeRegs, dst: Buf, v: [(i64, i64); 3]) -> TriFrag {
        let g = |off: u32| r[(off / 4) as usize];
        let (dm, prim) = (g(DRAWMODE), g(PRIMITIVE));
        // Gouraud: each channel is its 8.12 start value plus its x and
        // y gradients times the distance from the reference point.
        // Register order: R0 G0 B0 A0, then dR/dx dG/dx dR/dy dG/dy
        // dB/dx dA/dx dB/dy dA/dy.
        let (frac, refv) = gouraud_model();
        // In 8.12 whatever the replay's IRIS_CRIME_GOURAUD says the registers hold.
        let grad = |i: u32| {
            let v = g(SHADE_GRAD + 4 * i) as i32 as i64;
            if frac >= 12 { v >> (frac - 12) } else { v << (12 - frac) }
        };
        let (ddx, ddy) = ([grad(0), grad(1), grad(4), grad(5)], [grad(2), grad(3), grad(6), grad(7)]);
        // Shading off (draw mode bit 16 clear): flat FG, as points and
        // rectangles always are; the shade registers then hold
        // whatever the last shaded primitive left (perfly's textured
        // hubcaps: FG white, R0 negative).
        let smooth = dm & draw::SHADE != 0;
        let shaded = smooth && (0..8).any(|i| g(SHADE_GRAD + 4 * i) != 0);
        // The start point the driver gives every attribute (colour,
        // depth, texture) for: the vertex the traversal begins at,
        // the bottom one for bottom-to-top edge types (0, 1) and the
        // top one otherwise, the left or right one of two by the
        // horizontal direction, at its pixel's corner. Fitted on GL
        // triangles with known vertex colours and texture
        // coordinates: every vertex comes out exact there (an
        // earlier fit to perfly put it at (1/16, 19/64) into the
        // pixel, before the texture scale flags below were known,
        // and was 2-7% out at a far vertex).
        let (rx, ry) = if refv < 3 {
            (v[refv].0 >> 6, v[refv].1 >> 6)
        } else {
            let et = (prim >> 16) & 3;
            let rightward = et & 1 == 0;
            let start = v.iter().copied().fold(None::<(i64, i64)>, |best, p| match best {
                None => Some(p),
                Some(b) => {
                    let better_y = if et < 2 { p.1 > b.1 } else { p.1 < b.1 };
                    let tie_x = p.1 == b.1 && if rightward { p.0 < b.0 } else { p.0 > b.0 };
                    Some(if better_y || tie_x { p } else { b })
                }
            }).unwrap();
            (start.0 >> 6, start.1 >> 6)
        };
        let fgc = g(FG);
        // Each channel's plane in 8.12; flat ones have no slope.
        let shade: [Plane; 4] = std::array::from_fn(|k| {
            let v0 = if smooth { g(SHADE_R + 4 * k as u32) as i32 as i64 } else { (((fgc >> (24 - 8 * k)) & 0xff) as i64) << 12 };
            if shaded { Plane { v0, dx: ddx[k], dy: ddy[k] } } else { Plane { v0, ..Plane::default() } }
        });
        let dmode = g(BUFMODE_DST);
        // Double-pix (BufMode bit 1) with 16-bit pixels (3:2 = 1): a
        // double-buffered GL window keeps front and back in the two
        // halves of each 32-bit word, bit 0 choosing the half (0 the
        // low one, which IRIX's WID for it, 0x11, shows). The 16-bit
        // pixel is A1R5G5B5, as GBE decodes it. A single-buffered
        // 5,5,5 window is the same without bit 1, and a 3,3,2 one
        // RG3B2 in the low byte (`narrow`).
        let nar = Self::narrow(dmode, dst.bd);
        let half = matches!(nar, Narrow::Half(_));
        let b332 = matches!(nar, Narrow::Byte332(_));
        // Dithering into the 5-bit channels of a double-pix window
        // (Quake 2's): without it a lightmapped wall falls into a few
        // flat steps of 8 levels each.
        let dither = Self::dithers(dm) && nar != Narrow::Word;
        // Texture (draw mode bit 15): s/q and t/q from the same start
        // point as the colours, modulating them (perfly's texture
        // function; the others are not modelled yet).
        let tex = if dm & draw::TEXTURE != 0 {
            let t = Texture::from_regs(r);
            if t.is_none() {
                self.note(format_args!("texture mode {:#x} (drawn untextured)", g(TEX_MODE)));
            }
            t
        } else {
            None
        };
        let s64r = |off: u32| (((g(off) as u64) << 32) | g(off + 4) as u64) as i64;
        let s32r = |off: u32| g(off) as i32 as i64;
        // A coordinate the driver scaled down to fit the engine's
        // range (s, t past about 16 maps) is flagged here, bit 0 for
        // s and bit 1 for t, and read 16 times its register value.
        let flags = g(TEX_COORD_SCALE);
        // Fog (draw mode bit 14), after texturing, from the same start
        // point: see `fog_rgb`. IRIX leaves it to the hardware for
        // textured triangles; untextured ones arrive with the fog
        // already in their vertex colours.
        let fog = dm & draw::FOG != 0;
        // Alpha test and blending need the colour as RGBA; neither
        // applies to colour index (pixel type 0).
        let rgb_dst = (dmode >> 4) & 0xf != 0 || half || b332;
        let atest = dm & draw::ALPHA_TEST != 0 && rgb_dst;
        let blend = dm & draw::BLEND != 0 && rgb_dst && (dst.bd == 4 || nar != Narrow::Word);
        // Depth: Z0 and its gradients are 64-bit 25.12 (high word
        // first), from the same start point as the colours, truncated
        // and clamped to 24 bits. The stencil/depth buffer is 32-bit
        // (stencil 31:24, Z 23:0) at the same x, y through TLB C: GL
        // contexts load C with their depth buffer, the MTE clears it
        // to 0xffffff, and the X server uses C for the overlay.
        // The stencil buffer is the depth buffer's top byte.
        let stencil = dm & draw::STENCIL_TEST != 0;
        let smode = g(STENCIL_MODE);
        if stencil {
            for op in [(smode >> 8) & 15, (smode >> 4) & 15, smode & 15] {
                if op > 5 {
                    self.note(format_args!("stencil op {op} (taken as KEEP)"));
                }
            }
        }
        let mut f = TriFrag {
            dst,
            dmode,
            rx,
            ry,
            shade,
            smooth,
            shaded,
            cref: [0; 4],
            flat: 0,
            half,
            b332,
            b332_off: if let Narrow::Byte332(o) = nar { o } else { 0 },
            half_off: if let Narrow::Half(o) = nar { o } else { 0 },
            dither,
            plain: tex.is_none() && !fog,
            tex,
            sq: Plane { v0: s64r(TEX_SQ0), dx: s64r(TEX_DSQDX), dy: s64r(TEX_DSQDY) },
            tq: Plane { v0: s64r(TEX_TQ0), dx: s64r(TEX_DTQDX), dy: s64r(TEX_DTQDY) },
            qp: Plane { v0: s32r(TEX_Q0), dx: s32r(TEX_DQDX), dy: s32r(TEX_DQDY) },
            ks: if flags & 1 != 0 { 16 } else { 1 },
            kt: if flags & 2 != 0 { 16 } else { 1 },
            fog,
            fogp: Plane { v0: g(FOG_FS) as i32 as i64, dx: g(FOG_DFDX) as i32 as i64, dy: g(FOG_DFDY) as i32 as i64 },
            fog_colour: g(FOG_COLOR),
            atest,
            blend,
            afunc: (g(ALPHA_TEST) >> 8) & 7,
            aref: g(ALPHA_TEST) & 0xff,
            bfunc: g(BLEND_FUNC),
            bconst: g(BLEND_CONST),
            depth: dm & draw::DEPTH_TEST != 0,
            zmask: dm & draw::DEPTH_MASK != 0,
            zp: Plane { v0: s64r(DEPTH_Z0), dx: s64r(DEPTH_DZDX), dy: s64r(DEPTH_DZDY) },
            zfunc: (g(DEPTH_FUNC) >> 25) & 7,
            stencil,
            smode,
            sref: smode >> 24,
            svmask: (smode >> 16) & 0xff,
            sfunc: (smode >> 12) & 7,
            swmask: g(STENCIL_MASK) & 0xff,
            needs_rgba: atest || blend || dither || fog,
            jit: None,
        };
        f.cref = f.channels(rx, ry);
        // A flat colour-index triangle (pixel type 0) takes its index
        // from FG as it stands, the low byte, as points, lines and
        // rectangles do: read as RGBA it is the red channel, FG >> 24,
        // which drew gr_osview's index-2 bars as index 0.
        f.flat = if (dmode >> 4) & 0xf == 0 && !smooth { fgc } else { f.pack(f.cref) };
        if super::jit::mode() != super::jit::MODE_OFF {
            f.jit = super::jit::compile_for(self, r, self.next_sctx(), self.next_ctx(), |c| f.jit_parts(r, c));
        }
        f
    }
}

impl TriFrag {
    /// The compiled kernel's key and context for this triangle.
    pub(super) fn jit_parts(&self, r: &PipeRegs, ctx: &mut super::jit::Ctx) -> Option<super::jit::Key> {
        use super::jit::{Ctx, CtxPlane, Key, TriKey};
        let g = |off: u32| r[(off / 4) as usize];
        let dm = g(DRAWMODE);
        let smode = self.smode;
        *ctx = Ctx::default();
        let tex = self.tex.as_ref().map(|t| t.jit_key(r));
        let nar = if self.b332 { Narrow::Byte332(self.b332_off) } else if self.half { Narrow::Half(self.half_off) } else { Narrow::Word };
        let out = super::jit::out_key(dm, g(LOGIC_OP), self.dst.bd, self.dmode, nar);
        let key = TriKey {
            out,
            smooth: self.smooth,
            shaded: self.shaded,
            dither: self.dither,
            fog: self.fog,
            atest: self.atest.then_some(self.afunc as u8),
            blend: self.blend.then_some((self.bfunc & 0xfff) as u16),
            depth: self.depth.then_some((self.zfunc as u8, self.zmask)),
            stencil: self.stencil.then_some([self.sfunc as u8, ((smode >> 8) & 15) as u8, ((smode >> 4) & 15) as u8, (smode & 15) as u8]),
            tex,
        };
        let pl = |p: &Plane| CtxPlane { v0: p.v0, dx: p.dx, dy: p.dy };
        ctx.rx = self.rx;
        ctx.ry = self.ry;
        ctx.shade = self.shade.each_ref().map(pl);
        ctx.zp = pl(&self.zp);
        ctx.fogp = pl(&self.fogp);
        ctx.sqp = pl(&self.sq);
        ctx.tqp = pl(&self.tq);
        ctx.qp = pl(&self.qp);
        // The texture coordinate scale (16 or 1) as a shift.
        ctx.ks = if self.ks == 16 { 4 } else { 0 };
        ctx.kt = if self.kt == 16 { 4 } else { 0 };
        ctx.cref = self.cref;
        ctx.flat = self.flat;
        Some(Key::Tri(key))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The per-pixel test the walker replaced: the edge functions at each
    /// pixel centre with the top-left rule.
    fn covered(v: [(i64, i64); 3], x: i64, y: i64) -> bool {
        let area = (v[1].0 - v[0].0) * (v[2].1 - v[0].1) - (v[1].1 - v[0].1) * (v[2].0 - v[0].0);
        let s = area.signum();
        let (px, py) = (64 * x, 64 * y);
        [(v[0], v[1]), (v[1], v[2]), (v[2], v[0])].iter().all(|&(a, b)| {
            let e = s * ((b.0 - a.0) * (py - a.1) - (b.1 - a.1) * (px - a.0));
            let (dx, dy) = (s * (b.0 - a.0), s * (b.1 - a.1));
            e > 0 || (e == 0 && ((dy == 0 && dx < 0) || dy > 0))
        })
    }

    #[test]
    fn block_masks_match_the_per_pixel_edge_test() {
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut rnd = |n: i64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % n as u64) as i64
        };
        for case in 0..3000 {
            // Small triangles on 1/64 and on whole and half pixels, and
            // some degenerate and off-screen ones.
            let scale = [1, 32, 64][case % 3];
            let mut v = [(0i64, 0i64); 3];
            for p in &mut v {
                *p = (rnd(60 * 64 / scale) * scale - 4 * 64, rnd(60 * 64 / scale) * scale - 4 * 64);
            }
            let Some(e) = Edges::new(v) else { continue };
            for by in (0..64).step_by(8) {
                for bx in (0..64).step_by(8) {
                    let got = e.block_mask(bx, by).unwrap_or(0) & rect_mask(e.x0, e.y0, e.x1 + 1, e.y1 + 1, bx as i32, by as i32);
                    let mut want = 0u64;
                    for j in 0..8 {
                        for i in 0..8 {
                            let (x, y) = (bx + i, by + j);
                            if x >= e.x0 as i64 && x <= e.x1 as i64 && y >= e.y0 as i64 && y <= e.y1 as i64 && covered(v, x, y) {
                                want |= 1 << (8 * j + i);
                            }
                        }
                    }
                    assert_eq!(got, want, "triangle {v:?} block {bx},{by}");
                }
            }
        }
    }
}
