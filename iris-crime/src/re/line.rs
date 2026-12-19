//! GL lines and points, and the register-colour primitives (X points,
//! lines and rectangle fills): their walkers, which build 8x8 blocks
//! (`BlockAcc`), and their block kernels.

use super::*;

/// A GL line's fragment state. Every value it steps is linear in the
/// distance d along the major axis from the first pixel (`s0`), so the
/// kernel finds it from the pixel's own coordinate.
pub(super) struct LineFrag {
    dst: Buf,
    dm: u32,
    steep: bool,
    s0: i32,
    s1: i32,
    smooth: bool,
    /// The colour starts (9.12) and their slopes along the major axis.
    c0: [i64; 4],
    dc: [i64; 4],
    flat: [u32; 4],
    fmt: u32,
    nar: Narrow,
    half_off: usize,
    blend: bool,
    func: u32,
    konst: u32,
    depth: bool,
    zmask: bool,
    z0: i64,
    dz: i64,
    zfunc: u32,
    pub(super) aa: bool,
    /// Antialias.cov: the coverage of the first (15:8) and last (7:0)
    /// pixels, in 1/64.
    ends: u32,
    tex: Option<Texture>,
    sq0: i64,
    tq0: i64,
    q0: i64,
    ds: i64,
    dt: i64,
    dq: i64,
    ks: i64,
    kt: i64,
    /// The compiled kernel for this line, when there is one.
    pub(super) jit: Option<super::jit::Compiled>,
}

impl LineFrag {
    fn colour_after(&self, k: i64) -> [u32; 4] {
        if !self.smooth {
            return self.flat;
        }
        [0, 1, 2, 3].map(|i| ((self.c0[i] + self.dc[i] * k) >> 12).clamp(0, 255) as u32)
    }

    /// The fraction, in sixteenths, dithering adds (`dither_to`).
    fn frac_after(&self, k: i64) -> [u32; 3] {
        if !self.smooth {
            return [8; 3];
        }
        [0, 1, 2].map(|i| ((self.c0[i] + self.dc[i] * k).clamp(0, 255 << 12) >> 8) as u32 & 15)
    }

    /// Pack the destination's pixel type (as for triangles).
    fn pack(&self, r8: u32, g8: u32, b8: u32, a8: u32) -> u32 {
        let rgba = (r8 << 24) | (g8 << 16) | (b8 << 8) | a8;
        match self.fmt {
            0 => r8,
            1 => rgba >> 8,
            3 => rgba.swap_bytes(),
            _ => rgba,
        }
    }

    fn unpack(&self, v: u32) -> (u32, u32, u32) {
        let v = match self.fmt {
            1 => v << 8,
            3 => v.swap_bytes(),
            _ => v,
        };
        (v >> 24, (v >> 16) & 0xff, (v >> 8) & 0xff)
    }

    /// Texture, as for triangles, with the slopes along the major axis (the
    /// driver zeroes the minor ones): s/q, t/q and the level of detail from
    /// one step to the next.
    fn texel<R: RegFile + ?Sized>(&self, r: &R, mem: &RamWindow, t: &Texture, k: i64, c: [u32; 4]) -> Option<[u32; 4]> {
        let st = |k: i64| {
            let q = CrimeRe::persp_q(self.q0 + self.dq * k);
            (q != 0).then(|| (tex_coord(CrimeRe::persp_q(self.sq0 + self.ds * k), q, self.ks), tex_coord(CrimeRe::persp_q(self.tq0 + self.dt * k), q, self.kt)))
        };
        let (s0, t0) = st(k)?;
        let lod = match st(k + 1) {
            Some((s1, t1)) => CrimeRe::tex_lod(t, [(s1 - s0, t1 - t0)]),
            None => 0,
        };
        let tx = t.sample(r, mem, s0, t0, lod);
        Some(CrimeRe::tex_env(r, t, tx, c))
    }

    /// The interpreter's block kernel; `cov` holds an antialiased line's
    /// coverage (`AA_COVERAGE`) per pixel.
    pub(super) fn block<R: RegFile + ?Sized>(&self, r: &R, mem: &mut RamWindow, b: &Block8, cov: &[u8; 64]) {
        let cbase = block_base(r, mem, self.dst, b);
        let zbase = if self.depth { block_base(r, mem, ZBUF, b) } else { None };
        // The compiled kernel draws blocks whose buffers are all mapped.
        if let (Some(j), Some(co)) = (&self.jit, cbase) {
            if let Some(zo) = if j.zbuf() { zbase } else { Some(0) } {
                j.run(mem, co, zo, b.x, b.y, b.mask, cov.as_ptr() as u64);
                return;
            }
        }
        for (i, x, y) in pixels(b, b.mask) {
            let m = if self.steep { y as i32 } else { x as i32 };
            let d = (m - self.s0) as i64;
            let mut c = self.colour_after(d);
            let mut fr = self.frac_after(d);
            if let Some(t) = &self.tex {
                if let Some(tc) = self.texel(r, mem, t, d, c) {
                    c = tc;
                    fr = [0; 3];
                }
            }
            if self.aa {
                // The coverage scales by the end coverage at either end.
                let mut endc = 64;
                if m == self.s0 {
                    endc = endc * ((self.ends >> 8) & 0xff) / 64;
                }
                if m == self.s1 {
                    endc = endc * (self.ends & 0xff) / 64;
                }
                c[3] = (c[3] * cov[i] as u32 / 255 * endc) >> 6;
            }
            self.plot(r, mem, x, y, c, fr, d, cbase.map(|o| o + pix_off(i, self.dst.bd)), zbase.map(|o| o + pix_off(i, 4)));
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn plot<R: RegFile + ?Sized>(&self, r: &R, mem: &mut RamWindow, x: u32, y: u32, [cr, cg, cb, ca]: [u32; 4], frac: [u32; 3], dmaj: i64, co: Option<usize>, zo: Option<usize>) {
        if self.depth {
            let zs = ((self.z0 + dmaj * self.dz) >> 12).clamp(0, 0xff_ffff) as u32;
            if let Some(zo) = zo {
                let old = CrimeRe::get_px(mem, zo, 4);
                let zd = old & 0xff_ffff;
                if !cmp_fn(self.zfunc, zs, zd) {
                    return;
                }
                if self.zmask && zs != zd {
                    mem.put_be(zo, 4, (old & 0xff00_0000) | zs);
                }
            }
        }
        let Some(o) = co else { return };
        let (x, y) = (x as i32, y as i32);
        // The fragment's alpha as it stands: an antialiased one's carries
        // its coverage (`AA_COVERAGE`).
        let sa = ca;
        let (func, konst, dm) = (self.func, self.konst, self.dm);
        if let Narrow::Byte332(off) = self.nar {
            let o = o + off;
            let c = [cr, cg, cb, sa];
            let c = if self.blend { CrimeRe::blend(func, konst, c, CrimeRe::unpack332(CrimeRe::get_px(mem, o, 1))) } else { c };
            CrimeRe::put(r, mem, o, 1, CrimeRe::pack332(c, CrimeRe::dithers(dm).then_some((x, y)), if self.blend && self.smooth { [0; 3] } else { frac }));
        } else if let Narrow::Half(_) = self.nar {
            let o = o + self.half_off;
            let d = CrimeRe::get_px(mem, o, 2);
            let e = |v: u32| (v << 3) | (v >> 2);
            let dc = [e((d >> 10) & 0x1f), e((d >> 5) & 0x1f), e(d & 0x1f), if d & 0x8000 != 0 { 255 } else { 0 }];
            let [r8, g8, b8, _] = if self.blend { CrimeRe::blend(func, konst, [cr, cg, cb, sa], dc) } else { [cr, cg, cb, ca] };
            let f = if self.blend && self.smooth { [0; 3] } else { frac };
            let c5 = |c: u32, f: u32| if CrimeRe::dithers(dm) { CrimeRe::dither_to(c * 16 + f, 5, x, y) } else { c >> 3 };
            let v = (d & 0x8000) | (c5(r8, f[0]) << 10) | (c5(g8, f[1]) << 5) | c5(b8, f[2]);
            CrimeRe::put(r, mem, o, 2, v);
        } else {
            // The destination is read only to blend, which needs 32-bit
            // pixels: an 8-bit one read as a word is off its alignment
            // (flight's shaded points into its colour-index window
            // stopped the emulator).
            let [r8, g8, b8, _] = if self.blend {
                let (dr, dg, db) = self.unpack(CrimeRe::get_px(mem, o, 4));
                CrimeRe::blend(func, konst, [cr, cg, cb, sa], [dr, dg, db, 255])
            } else {
                [cr, cg, cb, ca]
            };
            CrimeRe::put(r, mem, o, self.dst.bd, self.pack(r8, g8, b8, ca));
        }
    }
}

/// A register-colour primitive's fragment state: FG or BG as the block's
/// `fg` mask says, packed for the destination.
pub(super) struct PaintFrag {
    dst: Buf,
    dmode: u32,
    nar: Narrow,
    dither: bool,
    fg: u32,
    bg: u32,
    /// The compiled kernel, when there is one.
    pub(super) jit: Option<super::jit::Compiled>,
}

impl PaintFrag {
    pub(super) fn new<R: RegFile + ?Sized>(r: &R, dst: Buf) -> Self {
        let g = |off: u32| r[(off / 4) as usize];
        let dmode = g(BUFMODE_DST);
        let nar = CrimeRe::narrow(dmode, dst.bd);
        // Dithered like any other fragment: IRIX's GL falls back to a
        // dithered rectangle when a clear colour is off the dither grid.
        let dither = nar != Narrow::Word && CrimeRe::dithers(g(DRAWMODE));
        PaintFrag {
            dst,
            dmode,
            nar,
            dither,
            fg: g(FG),
            bg: g(BG),
            jit: None,
        }
    }

    pub(super) fn block<R: RegFile + ?Sized>(&self, r: &R, mem: &mut RamWindow, b: &Block8) {
        let Some(base) = block_base(r, mem, self.dst, b) else { return };
        if let Some(j) = &self.jit {
            j.run(mem, base, 0, b.x, b.y, b.mask, b.fg);
            return;
        }
        for (i, x, y) in pixels(b, b.mask) {
            let c = if b.fg & (1 << i) != 0 { self.fg } else { self.bg };
            self.paint(r, mem, base + pix_off(i, self.dst.bd), x as i32, y as i32, c);
        }
    }

    /// Write a register colour: its low bytes for a narrow pixel, or, in a
    /// double-pix window (as for triangles), the colour (RGBA, R high) as
    /// A1R5G5B5 into the half the buffer mode picks. perfly's panel text
    /// is FG 0x190c19ff into such a window. A 32-bit pixel takes the
    /// colour in the destination's pixel type, as triangles do: X fills
    /// its ABGR windows with FG 0x00d4d4d4, and storing that unchanged
    /// showed the grey as 0x00d4d4 (the cyan Motif bevels).
    #[inline]
    fn paint<R: RegFile + ?Sized>(&self, r: &R, mem: &mut RamWindow, o: usize, x: i32, y: i32, c: u32) {
        match self.nar {
            Narrow::Byte332(off) => {
                let rgba = [c >> 24, (c >> 16) & 0xff, (c >> 8) & 0xff, c & 0xff];
                CrimeRe::put(r, mem, o + off, 1, CrimeRe::pack332(rgba, self.dither.then_some((x, y)), [8; 3]));
            }
            Narrow::Half(off) => {
                let ch = |sh: u32| {
                    let v = (c >> sh) & 0xff;
                    if self.dither { CrimeRe::dither_to(v * 16 + 8, 5, x, y) } else { v >> 3 }
                };
                let v = (((c & 0xff) >= 0x80) as u32) << 15 | ch(24) << 10 | ch(16) << 5 | ch(8);
                CrimeRe::put(r, mem, o + off, 2, v);
            }
            Narrow::Word => {
                let bd = self.dst.bd;
                CrimeRe::put(r, mem, o, bd, CrimeRe::lane(CrimeRe::convert(c, 0x20, self.dmode, bd), o, bd));
            }
        }
    }
}

impl CrimeRe {
    /// A GL line: float ends at 0x2080/0x2088 (as the triangle's, biased by
    /// 2^17), coloured by the shade registers. With antialiasing on (draw
    /// mode bit 12) each step along the major axis covers the two pixels
    /// straddling the line in proportion, blended by coverage times alpha.
    /// 4Dwm and the desktop outline their vector icons this way, black at
    /// full alpha into the 32-bit window. A point (`point`) is a line from
    /// the vertex to itself.
    ///
    /// The walk builds the blocks (with the stipple and the antialiasing
    /// coverage), returned with the kernel that colours them
    /// (`LineFrag::block`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gl_line<R: RegFile + ?Sized>(r: &R, dst: Buf, ox: i32, oy: i32, skip_last: bool, point: bool, stipple_out: &std::cell::Cell<Option<u32>>, mut acc: BlockAcc) -> (LineFrag, BlockAcc) {
        let g = |off: u32| r[(off / 4) as usize];
        let dm = g(DRAWMODE);
        // Ends in 1/64 pixel (13.6), the window offset applied.
        let fv = |off: u32| -> (i64, i64) { (gl_fixed(g(off)) + 64 * ox as i64, gl_fixed(g(off + 4)) + 64 * oy as i64) };
        let (a, b) = (fv(TRI_V0), if point { fv(TRI_V0) } else { fv(TRI_V0 + 8) });
        let aa = dm & draw::ANTIALIAS_LINE != 0 && !point;
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        let steep = dy.abs() > dx.abs();
        // Walk the major axis from a's end to b's, one pixel centre a step.
        let (ma, mb, na, nb) = if steep { (a.1, b.1, a.0, b.0) } else { (a.0, b.0, a.1, b.1) };
        // A point covers the pixel its coordinates fall in (4191.984 is row
        // 4191 on the real O2); a line's ends round to the nearest centre.
        // An antialiased line's ends round half down (an end at 4120.5
        // starts on 4120, with its end coverage).
        // Coordinates in 1/64 pixel: v / 64 taken down, half down, or to
        // the nearest with halves away from zero.
        let end = |v: i64| -> i32 {
            (if point {
                div_floor(v, 64)
            } else if aa {
                -div_floor(-(v - 32), 64)
            } else if v >= 0 {
                div_floor(v + 32, 64)
            } else {
                -div_floor(-v + 32, 64)
            }) as i32
        };
        let (s0, s1) = (end(ma), end(mb));
        let f = Self::line_frag(r, dst, steep, s0, s1, point, aa);
        let step = if s1 >= s0 { 1 } else { -1 };
        // The minor coordinate at major pixel m, exactly: nnum(m) / nden
        // pixels, nden > 0 (a zero-length line keeps its minor start).
        let (span, rise) = if mb >= ma { (mb - ma, nb - na) } else { (ma - mb, na - nb) };
        let nden = 64 * span.max(1);
        let nnum = |m: i64| if span == 0 { na } else { na * span + rise * (64 * m - ma) };
        let width = if point { 1 } else { (((g(PRIMITIVE) & 0xffff) as i32 + 16) / 32).clamp(1, 64) };
        let blend = f.blend;
        // Line stipple, as for X lines (`LineStipple`): one step per pixel
        // along the major axis. perfly draws its panel text a glyph row at a
        // time this way.
        let stippled = dm & draw::LINE_STIPPLE != 0;
        let mut ls = LineStipple::new(g(STIPPLE_MODE), g(STIPPLE_PATTERN));
        if stippled {
            stipple_out.set(Some(ls.mode()));
        }
        let mut put = |mm: i32, nn: i32, cov: u8| if steep { acc.add(nn, mm, cov, true) } else { acc.add(mm, nn, cov, true) };
        let mut m = s0;
        loop {
            // An antialiased line draws both ends, each at its coverage.
            if m == s1 && skip_last && s1 != s0 && !aa {
                break;
            }
            let on = !stippled || {
                let on = ls.next();
                stipple_out.set(Some(ls.mode()));
                on
            };
            if on {
                let nm = nnum(m as i64);
                if aa {
                    // Antialiasing, as measured on the real O2: a fragment's
                    // coverage comes from its signed distance e to the ideal
                    // line along the minor axis (pixel centres on integers)
                    // in sixteenths, from a table per eighth of |slope|,
                    // then scales by the end coverage (Antialias.cov) at
                    // either end (`LineFrag::block`).
                    let sl = ((g(AA_LINE) >> 16) as u16 as i16).unsigned_abs() as usize;
                    let bucket = (sl >> 11).min(7);
                    let ends = g(AA_COV);
                    let mut endc = 64;
                    if m == s0 {
                        endc = endc * ((ends >> 8) & 0xff) / 64;
                    }
                    if m == s1 {
                        endc = endc * (ends & 0xff) / 64;
                    }
                    let base = div_floor(nm, nden) as i32;
                    for p in base - 1..=base + 2 {
                        // ceil(16 (p - n)), n = nm / nden.
                        let q = -div_floor(-16 * (p as i64 * nden - nm), nden) as i32;
                        if !(-15..=16).contains(&q) {
                            continue;
                        }
                        let t = AA_COVERAGE[bucket][q.unsigned_abs().min(15) as usize];
                        // Unblended, a fragment at least half covered is
                        // drawn whole, whatever its colour's alpha (IRIS
                        // GL's RGB colours carry alpha 0: amesh's lines).
                        let tc = t * endc;
                        if tc > 0 && (blend || 2 * tc >= 255 * 64) {
                            put(m, p, t as u8);
                        }
                    }
                } else {
                    // A wide line (Primitive 15:0, half the width in 1/64
                    // pixel: 0x20 for 1, 0x60 for glLineWidth(3)) covers
                    // that many pixels across the minor axis, centred, per
                    // GL's aliased wide lines.
                    let c = if point {
                        div_floor(nm, nden)
                    } else if nm >= 0 {
                        div_floor(2 * nm + nden, 2 * nden)
                    } else {
                        -div_floor(-2 * nm + nden, 2 * nden)
                    } as i32;
                    for j in 0..width {
                        put(m, c - (width - 1) / 2 + j, 0);
                    }
                }
            }
            if m == s1 || (m - s0).abs() > 8192 {
                break;
            }
            m += step;
        }
        (f, acc)
    }

    fn line_frag<R: RegFile + ?Sized>(r: &R, dst: Buf, steep: bool, s0: i32, s1: i32, point: bool, aa: bool) -> LineFrag {
        let g = |off: u32| r[(off / 4) as usize];
        let dm = g(DRAWMODE);
        // Smooth lines (__glCrmSmoothRGBLine): each start is a float of
        // value 2048 + c whose low 21 bits are c in 9.12, and the slopes
        // run along the major axis (x: dR/dx dG/dx at 0x20f0, dB/dx dA/dx
        // at 0x2100; y: 0x20f8, 0x2108), the minor ones zero. The colour
        // at a step is the start plus the steps taken, truncated and
        // clamped as the triangle's (spec 7.3.7.4). Flat lines take FG.
        // A GL point takes FG even with SHADE set: the driver writes its
        // colour there and leaves the shade starts at zero, and the real O2
        // draws the FG colour.
        let smooth = dm & draw::SHADE != 0 && !point;
        let start = |off: u32| ((g(off) << 11) as i32 >> 11) as i64;
        let slope = |x: u32, y: u32| g(if steep { y } else { x }) as i32 as i64;
        let fgw = g(FG);
        let fmt = (g(BUFMODE_DST) >> 4) & 0xf;
        // Double-pix, as for triangles: a double-buffered GL window's 16-bit
        // A1R5G5B5 pixel in one half of each word (the icon catalog's).
        let nar = Self::narrow(g(BUFMODE_DST), dst.bd);
        let half = matches!(nar, Narrow::Half(_));
        let r64 = |off: u32| (((g(off) as u64) << 32) | g(off + 4) as u64) as i64;
        let s32r = |off: u32| g(off) as i32 as i64;
        let flags = g(TEX_COORD_SCALE);
        LineFrag {
            dst,
            dm,
            steep,
            s0,
            s1,
            smooth,
            c0: [0u32, 4, 8, 12].map(|o| start(SHADE_R + o)),
            dc: [
                slope(SHADE_GRAD, SHADE_GRAD + 8),
                slope(SHADE_GRAD + 4, SHADE_GRAD + 12),
                slope(SHADE_GRAD + 16, SHADE_GRAD + 24),
                slope(SHADE_GRAD + 20, SHADE_GRAD + 28),
            ],
            flat: [fgw >> 24, (fgw >> 16) & 0xff, (fgw >> 8) & 0xff, fgw & 0xff],
            fmt,
            nar,
            half_off: if let Narrow::Half(o) = nar { o } else { 0 },
            blend: dm & draw::BLEND != 0 && (dst.bd == 4 || nar != Narrow::Word) && (fmt != 0 || half),
            func: g(BLEND_FUNC),
            konst: g(BLEND_CONST),
            // Depth (draw mode bit 2, write bit 1), as for triangles: the
            // stencil/depth word through TLB C, Z 25.12 from the first pixel
            // with the slope along the major axis (the driver zeroes the
            // other).
            depth: dm & draw::DEPTH_TEST != 0,
            zmask: dm & draw::DEPTH_MASK != 0,
            z0: r64(DEPTH_Z0),
            dz: if steep { r64(DEPTH_DZDY) } else { r64(DEPTH_DZDX) },
            zfunc: (g(DEPTH_FUNC) >> 25) & 7,
            aa,
            ends: g(AA_COV),
            tex: if dm & draw::TEXTURE != 0 { Texture::from_regs(r) } else { None },
            sq0: r64(TEX_SQ0),
            tq0: r64(TEX_TQ0),
            q0: s32r(TEX_Q0),
            ds: if steep { r64(TEX_DSQDY) } else { r64(TEX_DSQDX) },
            dt: if steep { r64(TEX_DTQDY) } else { r64(TEX_DTQDX) },
            dq: if steep { s32r(TEX_DQDY) } else { s32r(TEX_DQDX) },
            ks: if flags & 1 != 0 { 16 } else { 1 },
            kt: if flags & 2 != 0 { 16 } else { 1 },
            jit: None,
        }
    }

    /// An X line, Bresenham, the end pixel unless told to skip it: blocks
    /// for `PaintFrag`, FG where the stipple is on, BG elsewhere if it is
    /// opaque.
    pub(super) fn x_line(dm: u32, prim: u32, (x0, y0): (i32, i32), (x1, y1): (i32, i32), smode: u32, pattern: u32, mut acc: BlockAcc) -> BlockAcc {
        let stippled = dm & draw::LINE_STIPPLE != 0;
        let opaque = dm & draw::OPAQUE_STIPPLE != 0;
        let skip_last = prim & (1 << 18) != 0;
        let (dx, dy) = ((x1 - x0).abs(), -(y1 - y0).abs());
        let (sx, sy) = (if x0 < x1 { 1 } else { -1 }, if y0 < y1 { 1 } else { -1 });
        let (mut x, mut y, mut err, mut k) = (x0, y0, dx + dy, 0u32);
        let mut ls = LineStipple::new(smode, pattern);
        loop {
            let last = x == x1 && y == y1;
            if !(last && skip_last) {
                let on = !stippled || ls.next();
                if on || opaque {
                    acc.add(x, y, 0, on);
                }
            }
            if last || k > 8192 {
                break;
            }
            k += 1;
            let e2 = 2 * err;
            if e2 >= dy {
                err += dy;
                x += sx;
            }
            if e2 <= dx {
                err += dx;
                y += sy;
            }
        }
        acc
    }

    /// A filled rectangle, both corners inclusive (clamped at 0), in
    /// blocks for `PaintFrag`. With poly stipple on, the pattern runs
    /// along each row from the left edge: FG where it is set, BG elsewhere
    /// if the stipple is opaque.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub(super) fn rect_blocks(mem: &mut RamWindow, clip: &Clip, (xa, ya, xb, yb): (u32, u32, u32, u32), stipple: Option<(u32, u32, u32)>, opaque: bool, mut run: impl FnMut(&mut RamWindow, &Block8)) {
        let open = clip.open();
        let (xa, ya, xb, yb) = (xa as i32, ya as i32, xb as i32, yb as i32);
        let mut by = ya & !7;
        while by <= yb {
            let mut bx = xa & !7;
            while bx <= xb {
                let mut mask = rect_mask(xa, ya, xb + 1, yb + 1, bx, by);
                let mut fg = mask;
                if let Some((start, max, pattern)) = stipple {
                    // The pattern bit at column k of the rectangle.
                    let (mut on, mut drawn) = (0u64, 0u64);
                    for i in 0..8 {
                        let x = bx + i;
                        if x < xa || x > xb {
                            continue;
                        }
                        let idx = (start + (x - xa) as u32) % (max + 1);
                        if (pattern >> (31 - idx)) & 1 != 0 {
                            on |= 1 << i;
                            drawn |= 1 << i;
                        } else if opaque {
                            drawn |= 1 << i;
                        }
                    }
                    mask &= drawn * 0x0101_0101_0101_0101;
                    fg = mask & on * 0x0101_0101_0101_0101;
                }
                if !open && mask != 0 {
                    mask &= clip.block_mask(mem, bx as u32, by as u32);
                }
                if mask != 0 {
                    run(mem, &Block8 { x: bx as u32, y: by as u32, mask, fg: fg & mask });
                }
                bx += 8;
            }
            by += 8;
        }
    }
}

impl LineFrag {
    /// The compiled kernel's key and context for this line.
    pub(super) fn jit_parts(&self, r: &PipeRegs, ctx: &mut super::jit::Ctx) -> Option<super::jit::Key> {
        use super::jit::{Ctx, CtxPlane, Key, LineKey};
        let g = |off: u32| r[(off / 4) as usize];
        let dm = self.dm;
        *ctx = Ctx::default();
        let tex = self.tex.as_ref().map(|t| t.jit_key(r));
        let out = super::jit::out_key(dm, g(LOGIC_OP), self.dst.bd, g(BUFMODE_DST), self.nar);
        let key = LineKey {
            out,
            smooth: self.smooth,
            steep: self.steep,
            dither: CrimeRe::dithers(dm) && self.nar != Narrow::Word,
            blend: self.blend.then_some((self.func & 0xfff) as u16),
            depth: self.depth.then_some((self.zfunc as u8, self.zmask)),
            aa: self.aa,
            tex,
        };
        let pl = |v0: i64, dx: i64| CtxPlane { v0, dx, dy: 0 };
        ctx.rx = self.s0 as i64;
        ctx.s1 = self.s1 as i64;
        ctx.ends = self.ends;
        ctx.shade = std::array::from_fn(|k| pl(self.c0[k], self.dc[k]));
        ctx.cref = self.flat;
        ctx.zp = pl(self.z0, self.dz);
        ctx.sqp = pl(self.sq0, self.ds);
        ctx.tqp = pl(self.tq0, self.dt);
        ctx.qp = pl(self.q0, self.dq);
        ctx.ks = if self.ks == 16 { 4 } else { 0 };
        ctx.kt = if self.kt == 16 { 4 } else { 0 };
        Some(Key::Line(key))
    }
}

impl PaintFrag {
    /// The compiled kernel's key and context: FG and BG as this
    /// destination's pixels (`paint`), or as RGBA where they are dithered.
    pub(super) fn jit_parts(&self, r: &PipeRegs, ctx: &mut super::jit::Ctx) -> Option<super::jit::Key> {
        use super::jit::{Ctx, Key, PaintKey};
        let g = |off: u32| r[(off / 4) as usize];
        *ctx = Ctx::default();
        *ctx = Ctx::default();
        let out = super::jit::out_key(g(DRAWMODE), g(LOGIC_OP), self.dst.bd, self.dmode, self.nar);
        let rgba = |c: u32| [c >> 24, (c >> 16) & 0xff, (c >> 8) & 0xff, c & 0xff];
        let px = |c: u32| match self.nar {
            Narrow::Byte332(_) => CrimeRe::pack332(rgba(c), None, [8; 3]),
            Narrow::Half(_) => (((c & 0xff) >= 0x80) as u32) << 15 | ((c >> 24) & 0xff) >> 3 << 10 | ((c >> 16) & 0xff) >> 3 << 5 | ((c >> 8) & 0xff) >> 3,
            Narrow::Word => CrimeRe::lane(CrimeRe::convert(c, 0x20, self.dmode, self.dst.bd), 0, self.dst.bd),
        };
        ctx.fgv = px(self.fg);
        ctx.bgv = px(self.bg);
        ctx.fgc = rgba(self.fg);
        ctx.bgc = rgba(self.bg);
        Some(Key::Paint(PaintKey { out, dither: self.dither }))
    }
}
