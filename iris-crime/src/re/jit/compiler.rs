//! The kernel emitter: one Cranelift function per `Key`. This file holds the
//! module and the stages every kernel shares; `kernels.rs` the kernels and
//! `tex.rs` texturing.
//!
//! Each step mirrors the interpreter (`tri.rs` `TriFrag::fragment` and the
//! helpers in `pipe.rs` it calls) and is named after it. Everything is
//! integer arithmetic on i64 values holding the interpreter's u32 and i64
//! quantities, so the results are the same bits: Rust's `/` on i64
//! truncates as `sdiv` does, its wrapping release arithmetic is Cranelift's,
//! and stores keep the low bytes as `put_be` does.
//!
//! Guest memory is the window at `base`: an aligned word of guest offset
//! `p` is the host u32 at `base + p`, a halfword the host u16 at `p ^ 2`
//! and a byte at `p ^ 3` (`RamWindow::get_be`).

use std::mem::offset_of;

use cranelift_codegen::ir::condcodes::IntCC;
use cranelift_codegen::ir::types::{I32, I64, I8};
use cranelift_codegen::ir::{AbiParam, Block, InstBuilder, MemFlagsData, Value};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_codegen::Context;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{Linkage, Module};

use super::{CtxPlane, Key, KernelFn, Nar, OutKey, DITHER_NIBBLES};

/// A field's offset in the primitive's context (`Ctx`) ...
macro_rules! crm_off {
    ($($f:tt)+) => {
        std::mem::offset_of!(crate::re::jit::Ctx, $($f)+) as i32
    };
}

/// ... and in the render state's (`SCtx`).
macro_rules! crm_soff {
    ($($f:tt)+) => {
        std::mem::offset_of!(crate::re::jit::SCtx, $($f)+) as i32
    };
}


pub struct Compiler {
    module: JITModule,
    ctx: Context,
    fctx: FunctionBuilderContext,
    n: u32,
}

impl Compiler {
    pub fn new() -> Self {
        let mut flags = settings::builder();
        flags.set("opt_level", "speed").unwrap();
        flags.set("is_pic", "false").unwrap();
        let isa = crate::host_simd::jit_isa(flags);
        let module = JITModule::new(JITBuilder::with_isa(isa, cranelift_module::default_libcall_names()));
        Compiler { ctx: module.make_context(), module, fctx: FunctionBuilderContext::new(), n: 0 }
    }

    /// Compile the kernel for a key: its entry and code size.
    pub fn compile(&mut self, key: &Key) -> Option<(KernelFn, u32)> {
        let ptr = self.module.target_config().pointer_type();
        let name = format!("crm_tri_{}", self.n);
        self.n += 1;
        let sig = &mut self.ctx.func.signature;
        sig.params.clear();
        sig.returns.clear();
        sig.params.push(AbiParam::new(ptr));
        sig.params.push(AbiParam::new(ptr));
        sig.params.push(AbiParam::new(ptr));
        for _ in 0..6 {
            sig.params.push(AbiParam::new(I64));
        }
        let id = match self.module.declare_function(&name, Linkage::Local, &self.ctx.func.signature) {
            Ok(id) => id,
            Err(e) => {
                eprintln!("CRIME JIT: declare_function: {e}");
                return None;
            }
        };
        {
            let b = FunctionBuilder::new(&mut self.ctx.func, &mut self.fctx);
            let fc = self.module.target_config();
            E::emit(b, *key, fc);
        }
        let disasm = std::env::var_os("CRM_JIT_DISASM").is_some();
        self.ctx.set_disasm(disasm);
        if let Err(err) = self.module.define_function(id, &mut self.ctx) {
            eprintln!("CRIME JIT: define_function failed for {key:?}: {err}");
            eprintln!("--- Cranelift IR ---\n{}", self.ctx.func.display());
            self.module.clear_context(&mut self.ctx);
            return None;
        }
        let bytes = self.ctx.compiled_code().map(|c| c.code_buffer().len() as u32).unwrap_or(0);
        if std::env::var_os("CRM_JIT_KEYS").is_some() {
            eprintln!("CRIME JIT: {name} {bytes} bytes {key:?}");
        }
        if disasm {
            if let Some(v) = self.ctx.compiled_code().and_then(|c| c.vcode.as_ref()) {
                eprintln!("CRIME JIT: {key:?} ({bytes} bytes)\n{v}");
            }
        }
        self.module.clear_context(&mut self.ctx);
        if let Err(err) = self.module.finalize_definitions() {
            eprintln!("CRIME JIT: finalize_definitions: {err}");
            return None;
        }
        let code = self.module.get_finalized_function(id);
        // SAFETY: the function was built with the KernelFn signature.
        Some((unsafe { std::mem::transmute::<*const u8, KernelFn>(code) }, bytes))
    }
}

/// A plane's three values, loaded in the entry block.
#[derive(Clone, Copy)]
pub(super) struct P(pub [Value; 3]);

/// One kernel under construction, and the stages every kernel shares.
pub(super) struct E<'a> {
    pub b: FunctionBuilder<'a>,
    pub out: OutKey,
    /// Pixel memory.
    pub m: MemFlagsData,
    pub base: Value,
    /// The primitive's context and the render state's.
    pub ctx: Value,
    pub sctx: Value,
}

/// The kernel's parameters.
pub(super) struct Args {
    pub co: Value,
    pub zo: Value,
    pub bx: Value,
    pub by: Value,
    pub mask: Value,
    pub extra: Value,
}

impl<'a> E<'a> {
    fn emit(mut b: FunctionBuilder<'a>, key: Key, fc: cranelift_codegen::isa::TargetFrontendConfig) {
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        b.seal_block(entry);
        let p = b.block_params(entry).to_vec();
        let a = Args { co: p[3], zo: p[4], bx: p[5], by: p[6], mask: p[7], extra: p[8] };
        let out = match key {
            Key::Tri(k) => k.out,
            Key::Line(k) => k.out,
            Key::Paint(k) => k.out,
            #[cfg(any(test, feature = "test-support"))]
            Key::StProbe => OutKey::default(),
        };
        // Context fields are loaded where they are used, with loads the
        // optimiser leaves in place: hoisted into the entry block, a
        // kernel's invariants outnumber the registers and spill.
        let mut e = E { b, out, m: MemFlagsData::trusted(), base: p[2], ctx: p[1], sctx: p[0] };
        match key {
            Key::Tri(k) => e.tri(k, &a),
            Key::Line(k) => e.line(k, &a),
            Key::Paint(k) => e.paint(k, &a),
            #[cfg(any(test, feature = "test-support"))]
            Key::StProbe => e.st_probe(&a),
        }
        e.b.ins().return_(&[]);
        e.b.seal_all_blocks();
        e.b.finalize(fc);
    }

    // ── helpers ──────────────────────────────────────────────────────────

    pub fn c(&mut self, v: i64) -> Value {
        self.b.ins().iconst(I64, v)
    }

    pub fn ld32(&mut self, off: i32) -> Value {
        let mr = MemFlagsData::trusted();
        self.b.ins().uload32(mr, self.ctx, off)
    }

    pub fn ld64(&mut self, off: i32) -> Value {
        let mr = MemFlagsData::trusted();
        self.b.ins().load(I64, mr, self.ctx, off)
    }

    /// The render state's context, as `ld32` and `ld64`.
    pub fn sld32(&mut self, off: i32) -> Value {
        let mr = MemFlagsData::trusted();
        self.b.ins().uload32(mr, self.sctx, off)
    }

    pub fn sld64(&mut self, off: i32) -> Value {
        let mr = MemFlagsData::trusted();
        self.b.ins().load(I64, mr, self.sctx, off)
    }

    pub fn sld32x4(&mut self, off: i32) -> [Value; 4] {
        std::array::from_fn(|i| self.sld32(off + 4 * i as i32))
    }

    /// Four consecutive u32 fields.
    pub fn ld32x4(&mut self, off: i32) -> [Value; 4] {
        std::array::from_fn(|i| self.ld32(off + 4 * i as i32))
    }

    pub fn plane_ld(&mut self, off: i32) -> P {
        P([
            self.ld64(off + offset_of!(CtxPlane, v0) as i32),
            self.ld64(off + offset_of!(CtxPlane, dx) as i32),
            self.ld64(off + offset_of!(CtxPlane, dy) as i32),
        ])
    }

    pub fn clamp(&mut self, v: Value, lo: i64, hi: i64) -> Value {
        let lo = self.c(lo);
        let hi = self.c(hi);
        let v = self.b.ins().smax(v, lo);
        self.b.ins().smin(v, hi)
    }

    /// `TriFrag::channel`: a stepped value's integer part, clamped.
    pub fn channel(&mut self, v: Value) -> Value {
        let s = self.b.ins().sshr_imm_s(v, 12);
        self.clamp(s, 0, 255)
    }

    /// `cmp_fn` / `CrimeRe::alpha_pass`: `a` against `b` by function `f`.
    pub fn cmp(&mut self, f: u8, a: Value, b: Value) -> Value {
        let cc = match f {
            0 => return self.b.ins().iconst(I8, 0),
            1 => IntCC::UnsignedLessThan,
            2 => IntCC::Equal,
            3 => IntCC::UnsignedLessThanOrEqual,
            4 => IntCC::UnsignedGreaterThan,
            5 => IntCC::NotEqual,
            6 => IntCC::UnsignedGreaterThanOrEqual,
            _ => return self.b.ins().iconst(I8, 1),
        };
        self.b.ins().icmp(cc, a, b)
    }

    /// Host address of the `n`-byte item at guest offset `p`.
    pub fn addr(&mut self, p: Value, n: u32) -> Value {
        let p = match n {
            1 => self.b.ins().bxor_imm_s(p, 3),
            2 => self.b.ins().bxor_imm_s(p, 2),
            _ => p,
        };
        self.b.ins().iadd(self.base, p)
    }

    /// The `n`-byte item at host address `a`.
    pub fn load_host(&mut self, a: Value, n: u32) -> Value {
        match n {
            1 => self.b.ins().uload8(I64, self.m, a, 0),
            2 => self.b.ins().uload16(I64, self.m, a, 0),
            _ => self.b.ins().uload32(self.m, a, 0),
        }
    }

    /// `RamWindow::get_be`.
    pub fn load_px(&mut self, p: Value, n: u32) -> Value {
        let a = self.addr(p, n);
        self.load_host(a, n)
    }

    /// `RamWindow::put_be`: the low `n` bytes of `v`.
    pub fn store_px(&mut self, p: Value, n: u32, v: Value) {
        let a = self.addr(p, n);
        match n {
            1 => self.b.ins().istore8(self.m, v, a, 0),
            2 => self.b.ins().istore16(self.m, v, a, 0),
            _ => self.b.ins().istore32(self.m, v, a, 0),
        };
    }

    /// Continue in a fresh block when `cond` holds, else go to `other`.
    pub fn need(&mut self, cond: Value, other: Block) {
        let next = self.b.create_block();
        self.b.ins().brif(cond, next, &[], other, &[]);
        self.b.switch_to_block(next);
        self.b.seal_block(next);
    }

    /// Run `f` only when `cond` holds; it must leave its block open.
    pub fn when(&mut self, cond: Value, f: impl FnOnce(&mut Self)) {
        let then = self.b.create_block();
        let join = self.b.create_block();
        self.b.ins().brif(cond, then, &[], join, &[]);
        self.b.switch_to_block(then);
        self.b.seal_block(then);
        f(self);
        self.b.ins().jump(join, &[]);
        self.b.switch_to_block(join);
        self.b.seal_block(join);
    }

    /// `N` i64 values from `yes` when `cond` holds, else from `no`.
    pub fn branch<const N: usize>(&mut self, cond: Value, yes: impl FnOnce(&mut Self) -> [Value; N], no: impl FnOnce(&mut Self) -> [Value; N]) -> [Value; N] {
        let (a, bb, join) = (self.b.create_block(), self.b.create_block(), self.b.create_block());
        for _ in 0..N {
            self.b.append_block_param(join, I64);
        }
        self.b.ins().brif(cond, a, &[], bb, &[]);
        self.b.switch_to_block(a);
        self.b.seal_block(a);
        let v = yes(self);
        let args: Vec<_> = v.iter().map(|&x| x.into()).collect();
        self.b.ins().jump(join, &args);
        self.b.switch_to_block(bb);
        self.b.seal_block(bb);
        let v = no(self);
        let args: Vec<_> = v.iter().map(|&x| x.into()).collect();
        self.b.ins().jump(join, &args);
        self.b.switch_to_block(join);
        self.b.seal_block(join);
        std::array::from_fn(|i| self.b.block_params(join)[i])
    }

    /// Loop over the set bits of `mask` lowest first: `body` gets the bit's
    /// index and a block to jump to for the next one, and must end its
    /// block open (it then falls through to the next bit).
    pub fn mask_loop(&mut self, mask: Value, body: impl FnOnce(&mut Self, Value, Block)) {
        let mv = self.b.declare_var(I64);
        self.b.def_var(mv, mask);
        let head = self.b.create_block();
        let bodyb = self.b.create_block();
        let next = self.b.create_block();
        let exit = self.b.create_block();
        self.b.ins().jump(head, &[]);
        self.b.switch_to_block(head);
        let m = self.b.use_var(mv);
        self.b.ins().brif(m, bodyb, &[], exit, &[]);
        self.b.switch_to_block(bodyb);
        self.b.seal_block(bodyb);
        let i = self.b.ins().ctz(m);
        let m1 = self.b.ins().iadd_imm_s(m, -1);
        let rest = self.b.ins().band(m, m1);
        self.b.def_var(mv, rest);
        body(self, i, next);
        self.b.ins().jump(next, &[]);
        self.b.switch_to_block(next);
        self.b.seal_block(next);
        self.b.ins().jump(head, &[]);
        self.b.seal_block(head);
        self.b.switch_to_block(exit);
        self.b.seal_block(exit);
    }

    pub fn bswap32(&mut self, v: Value) -> Value {
        let n = self.b.ins().ireduce(I32, v);
        let s = self.b.ins().bswap(n);
        self.b.ins().uextend(I64, s)
    }

    /// Bit `i` of `m` as a condition.
    pub fn bit(&mut self, m: Value, i: Value) -> Value {
        let s = self.b.ins().ushr(m, i);
        let s = self.b.ins().band_imm_s(s, 1);
        self.b.ins().icmp_imm_s(IntCC::NotEqual, s, 0)
    }

    // ── shared stages ────────────────────────────────────────────────────

    /// `CrimeRe::fog_rgb`, `f` the stepper's value.
    pub fn fog_rgb(&mut self, f: Value, fogc: [Value; 4], c: [Value; 4]) -> [Value; 4] {
        let f = self.b.ins().sshr_imm_s(f, 12);
        let f8 = self.clamp(f, 0, 255);
        let c255 = self.c(255);
        let mix = |e: &mut Self, k: usize| {
            let d = e.b.ins().isub(c[k], fogc[k]);
            let p = e.b.ins().imul(f8, d);
            let q = e.b.ins().sdiv(p, c255);
            let v = e.b.ins().iadd(fogc[k], q);
            e.clamp(v, 0, 255)
        };
        [mix(self, 0), mix(self, 1), mix(self, 2), c[3]]
    }

    /// `CrimeRe::blend` of source `s` over destination `d` by Blend
    /// register `func`, constant channels `k`.
    pub fn blend(&mut self, func: u16, k: [Value; 4], s: [Value; 4], d: [Value; 4]) -> [Value; 4] {
        let func = func as u32;
        let (op, sf, df) = ((func >> 8) & 0xf, (func >> 4) & 0xf, func & 0xf);
        let factor = |e: &mut Self, code: u32, other: &[Value; 4], i: usize| -> Value {
            let inv255 = |e: &mut Self, v: Value| {
                let c = e.c(255);
                e.b.ins().isub(c, v)
            };
            match code {
                0 => e.c(0),
                1 => e.c(255),
                2 => other[i],
                3 => inv255(e, other[i]),
                4 => s[3],
                5 => inv255(e, s[3]),
                6 => d[3],
                7 => inv255(e, d[3]),
                8 => k[i],
                9 => inv255(e, k[i]),
                10 => k[3],
                11 => inv255(e, k[3]),
                12 if i < 3 => {
                    let one_d = inv255(e, d[3]);
                    e.b.ins().umin(s[3], one_d)
                }
                _ => e.c(255),
            }
        };
        std::array::from_fn(|i| match op {
            1 => self.b.ins().umin(s[i], d[i]),
            2 => self.b.ins().umax(s[i], d[i]),
            _ => {
                let fs = factor(self, sf, &d, i);
                let fd = factor(self, df, &s, i);
                let a = self.b.ins().imul(s[i], fs);
                let b = self.b.ins().imul(d[i], fd);
                let v = match op {
                    3 => self.b.ins().isub(a, b),
                    4 => self.b.ins().isub(b, a),
                    _ => self.b.ins().iadd(a, b),
                };
                let z = self.c(0);
                let v = self.b.ins().smax(v, z);
                let v = self.b.ins().iadd_imm_s(v, 127);
                let c = self.c(255);
                let q = self.b.ins().udiv(v, c);
                self.b.ins().umin(q, c)
            }
        })
    }

    /// `TriFrag::unpack`: a stored pixel as RGBA.
    pub fn unpack(&mut self, v: Value) -> [Value; 4] {
        match self.out.nar {
            Nar::Byte332(_) => {
                let e3 = |e: &mut Self, sh: i64| {
                    let c = e.b.ins().ushr_imm_s(v, sh);
                    let c = e.b.ins().band_imm_s(c, 7);
                    let a = e.b.ins().ishl_imm_s(c, 5);
                    let b = e.b.ins().ishl_imm_s(c, 2);
                    let d = e.b.ins().ushr_imm_s(c, 1);
                    let ab = e.b.ins().bor(a, b);
                    e.b.ins().bor(ab, d)
                };
                let r = e3(self, 5);
                let g = e3(self, 2);
                let bb = self.b.ins().band_imm_s(v, 3);
                let bb = self.b.ins().imul_imm_s(bb, 0x55);
                [r, g, bb, self.c(255)]
            }
            Nar::Half(_) => {
                let e5 = |e: &mut Self, sh: i64| {
                    let c = e.b.ins().ushr_imm_s(v, sh);
                    let c = e.b.ins().band_imm_s(c, 0x1f);
                    let a = e.b.ins().ishl_imm_s(c, 3);
                    let b = e.b.ins().ushr_imm_s(c, 2);
                    e.b.ins().bor(a, b)
                };
                let r = e5(self, 10);
                let g = e5(self, 5);
                let bb = e5(self, 0);
                let a = self.b.ins().band_imm_s(v, 0x8000);
                let on = self.b.ins().icmp_imm_s(IntCC::NotEqual, a, 0);
                let c255 = self.c(255);
                let z = self.c(0);
                let a = self.b.ins().select(on, c255, z);
                [r, g, bb, a]
            }
            Nar::Word => {
                let w = match self.out.ptype {
                    1 => {
                        let s = self.b.ins().ishl_imm_s(v, 8);
                        let s = self.b.ins().bor_imm_s(s, 0xff);
                        self.b.ins().band_imm_s(s, 0xffff_ffff)
                    }
                    3 => self.bswap32(v),
                    _ => v,
                };
                let r = self.b.ins().ushr_imm_s(w, 24);
                let g = self.b.ins().ushr_imm_s(w, 16);
                let g = self.b.ins().band_imm_s(g, 0xff);
                let bb = self.b.ins().ushr_imm_s(w, 8);
                let bb = self.b.ins().band_imm_s(bb, 0xff);
                let a = self.b.ins().band_imm_s(w, 0xff);
                [r, g, bb, a]
            }
        }
    }

    /// RGBA as a 32-bit pixel of type `ptype` (`TriFrag::pack`'s word case).
    pub fn pack_word(&mut self, [r, g, b, a]: [Value; 4]) -> Value {
        if self.out.ptype == 0 {
            return r;
        }
        let r = self.b.ins().ishl_imm_s(r, 24);
        let g = self.b.ins().ishl_imm_s(g, 16);
        let b = self.b.ins().ishl_imm_s(b, 8);
        let rg = self.b.ins().bor(r, g);
        let ba = self.b.ins().bor(b, a);
        let rgba = self.b.ins().bor(rg, ba);
        match self.out.ptype {
            1 => self.b.ins().ushr_imm_s(rgba, 8),
            3 => self.bswap32(rgba),
            _ => rgba,
        }
    }

    /// RG3B2 from 8-bit channels, truncated.
    pub fn pack332(&mut self, r: Value, g: Value, b: Value) -> Value {
        let r = self.b.ins().ushr_imm_s(r, 5);
        let r = self.b.ins().ishl_imm_s(r, 5);
        let g = self.b.ins().ushr_imm_s(g, 5);
        let g = self.b.ins().ishl_imm_s(g, 2);
        let b = self.b.ins().ushr_imm_s(b, 6);
        let rg = self.b.ins().bor(r, g);
        self.b.ins().bor(rg, b)
    }

    /// A1R5G5B5 from 5-bit channels and the alpha bit (0 or 1 shifted in).
    pub fn pack1555(&mut self, abit: Value, r5: Value, g5: Value, b5: Value) -> Value {
        let a = self.b.ins().ishl_imm_s(abit, 15);
        let r = self.b.ins().ishl_imm_s(r5, 10);
        let g = self.b.ins().ishl_imm_s(g5, 5);
        let ar = self.b.ins().bor(a, r);
        let gb = self.b.ins().bor(g, b5);
        self.b.ins().bor(ar, gb)
    }

    /// Alpha >= 0x80, as 0 or 1.
    pub fn abit(&mut self, a: Value) -> Value {
        let a = self.b.ins().icmp_imm_s(IntCC::UnsignedGreaterThanOrEqual, a, 0x80);
        self.b.ins().uextend(I64, a)
    }

    /// `TriFrag::pack`: RGBA as the destination's pixel.
    pub fn pack(&mut self, [r, g, b, a]: [Value; 4]) -> Value {
        match self.out.nar {
            Nar::Byte332(_) => self.pack332(r, g, b),
            Nar::Half(_) => {
                let ab = self.abit(a);
                let r = self.b.ins().ushr_imm_s(r, 3);
                let g = self.b.ins().ushr_imm_s(g, 3);
                let b = self.b.ins().ushr_imm_s(b, 3);
                self.pack1555(ab, r, g, b)
            }
            Nar::Word => self.pack_word([r, g, b, a]),
        }
    }

    /// The dither matrix entry at pixel (x, y).
    pub fn dither_m(&mut self, x: Value, y: Value) -> Value {
        let xm = self.b.ins().band_imm_s(x, 3);
        let ym = self.b.ins().band_imm_s(y, 3);
        let ym = self.b.ins().ishl_imm_s(ym, 2);
        let idx = self.b.ins().bor(xm, ym);
        let sh = self.b.ins().ishl_imm_s(idx, 2);
        let tbl = self.c(DITHER_NIBBLES as i64);
        let m = self.b.ins().ushr(tbl, sh);
        self.b.ins().band_imm_s(m, 15)
    }

    /// `CrimeRe::dither_to`: channel `c` (8 bits) plus `f` sixteenths,
    /// reduced to `bits`, `m` the pixel's matrix entry.
    pub fn dither_to(&mut self, c: Value, f: Value, bits: u32, m: Value) -> Value {
        let max = (1i64 << bits) - 1;
        let c16 = self.b.ins().ishl_imm_s(c, 4);
        let c16 = self.b.ins().iadd(c16, f);
        let a = self.b.ins().imul_imm_s(c16, max);
        let t = self.b.ins().imul_imm_s(m, 255);
        let s = self.b.ins().iadd(a, t);
        let d = self.c(255 * 16);
        let q = self.b.ins().udiv(s, d);
        let mx = self.c(max);
        self.b.ins().umin(q, mx)
    }

    /// `TriFrag::pack_at`: a dithered narrow pixel; `f` each channel's
    /// sixteenths.
    pub fn pack_at(&mut self, x: Value, y: Value, [r, g, b, a]: [Value; 4], f: [Value; 3]) -> Value {
        let m = self.dither_m(x, y);
        match self.out.nar {
            Nar::Byte332(_) => {
                let r = self.dither_to(r, f[0], 3, m);
                let g = self.dither_to(g, f[1], 3, m);
                let b = self.dither_to(b, f[2], 2, m);
                let r = self.b.ins().ishl_imm_s(r, 5);
                let g = self.b.ins().ishl_imm_s(g, 2);
                let rg = self.b.ins().bor(r, g);
                self.b.ins().bor(rg, b)
            }
            _ => {
                let r = self.dither_to(r, f[0], 5, m);
                let g = self.dither_to(g, f[1], 5, m);
                let b = self.dither_to(b, f[2], 5, m);
                let ab = self.abit(a);
                self.pack1555(ab, r, g, b)
            }
        }
    }

    /// The colour word of pixel `i` (block index) at block base `co`, and
    /// where and how wide the pixel is in it.
    pub fn pixel_at(&mut self, co: Value, i: Value) -> (Value, u32) {
        let col = self.b.ins().band_imm_s(i, 7);
        let row = self.b.ins().ushr_imm_s(i, 3);
        let row512 = self.b.ins().ishl_imm_s(row, 9);
        self.pixel_at_rc(co, row512, col)
    }

    pub fn pixel_at_rc(&mut self, co: Value, row512: Value, col: Value) -> (Value, u32) {
        let bd = self.out.bd as u32;
        let colw = self.b.ins().imul_imm_s(col, bd as i64);
        let o = self.b.ins().iadd(co, row512);
        let o = self.b.ins().iadd(o, colw);
        match self.out.nar {
            Nar::Byte332(off) => (self.b.ins().iadd_imm_s(o, off as i64), 1),
            Nar::Half(off) => (self.b.ins().iadd_imm_s(o, off as i64), 2),
            Nar::Word => (o, bd),
        }
    }

    /// `CrimeRe::put`: the logic op, the plane mask and the byte lanes.
    pub fn put(&mut self, at: Value, n: u32, src: Value) {
        let k = self.out;
        let reads = k.logic.is_some() || k.plane_mask;
        let old = if reads { Some(self.load_px(at, n)) } else { None };
        let mut v = src;
        if let Some(op) = k.logic {
            let (s, d) = (src, old.unwrap());
            v = match op & 0xf {
                0 => self.c(0),
                1 => self.b.ins().band(s, d),
                2 => self.b.ins().band_not(s, d),
                3 => s,
                4 => self.b.ins().band_not(d, s),
                5 => d,
                6 => self.b.ins().bxor(s, d),
                7 => self.b.ins().bor(s, d),
                8 => {
                    let o = self.b.ins().bor(s, d);
                    self.b.ins().bnot(o)
                }
                9 => {
                    let o = self.b.ins().bxor(s, d);
                    self.b.ins().bnot(o)
                }
                10 => self.b.ins().bnot(d),
                11 => self.b.ins().bor_not(s, d),
                12 => self.b.ins().bnot(s),
                13 => self.b.ins().bor_not(d, s),
                14 => {
                    let o = self.b.ins().band(s, d);
                    self.b.ins().bnot(o)
                }
                _ => self.c(0xffff_ffff),
            };
        }
        if k.plane_mask {
            // `CrimeRe::lane`: the mask's low bytes for a narrow pixel.
            let cm = self.sld32(crm_soff!(cmask));
            let m = if n >= 4 { cm } else { self.b.ins().band_imm_s(cm, (1i64 << (8 * n)) - 1) };
            let keep = self.b.ins().band(v, m);
            let rest = self.b.ins().band_not(old.unwrap(), m);
            v = self.b.ins().bor(keep, rest);
        }
        if !k.lanes {
            self.store_px(at, n, v);
            return;
        }
        // Partial byte lanes: the pixel's mask by its address & 3.
        let a3 = self.b.ins().band_imm_s(at, 3);
        let a4 = self.b.ins().ishl_imm_s(a3, 2);
        let pa = self.b.ins().iadd(self.sctx, a4);
        let mr = MemFlagsData::trusted();
        let lm = self.b.ins().uload32(mr, pa, crm_soff!(lanes));
        let any = self.b.ins().icmp_imm_s(IntCC::NotEqual, lm, 0);
        self.when(any, |e| {
            let cur = match old {
                Some(o) => o,
                None => e.load_px(at, n),
            };
            let keep = e.b.ins().band_not(cur, lm);
            let put = e.b.ins().band(v, lm);
            let w = e.b.ins().bor(keep, put);
            e.store_px(at, n, w);
        });
    }
}

