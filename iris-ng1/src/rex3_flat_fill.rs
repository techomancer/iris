//! Flat fills for Newport's GPU raster.
//!
//! Matching happens after the GO's setup, without changing the context. Keep
//! the prepared command across a batch-full retry and finish it only after
//! accepting it; setup must not be repeated.

use super::rex3::{
    Rex3Context, CLIPMODE_CIDMATCH_MASK, CLIPMODE_CIDMATCH_SHIFT, CLIPMODE_ENSMASK_MASK,
    DRAWMODE0_ADRMODE_BLOCK, DRAWMODE0_ADRMODE_SPAN, DRAWMODE0_OPCODE_DRAW,
    DRAWMODE1_COMPARE_DISABLE, DRAWMODE1_DRAWDEPTH_24, DRAWMODE1_LOGICOP_SRC, DRAWMODE1_PLANES_CID,
    DRAWMODE1_PLANES_OLAY, DRAWMODE1_PLANES_PUP, DRAWMODE1_PLANES_RGB, DRAWMODE1_PLANES_RGBA,
    OCTANT_XDEC, OCTANT_YDEC, REX3_COORD_BIAS, REX3_SCREEN_HEIGHT, REX3_SCREEN_WIDTH,
};
use super::rex3_generic::{framebuffer_write_mask, fastclear_color, ls_pattern_state_after, Mode};
use super::rex3_shape;
#[cfg(feature = "wgpu")]
use super::wgpu::{
    fill_walk::{prepare_fill_walk, FillCompletion, FillOperation, FillWalkKind},
    shade::ShadeDda,
};

#[cfg(feature = "wgpu")]
const RESIDENT_PAYLOAD_WORDS: u64 = 1024 * 1024 / size_of::<u32>() as u64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FillPlane {
    Rgb,
    Aux,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FillKind {
    Block,
    Span,
    Clear,
}

/// A nonempty, screen-clipped fill, independent of framebuffer layout.
///
/// The rectangle is `min_x..min_x + width`, `min_y..min_y + height`.
/// Although the planes have 2048 columns, CPU/JIT writes stop at column
/// 1344. Ordinary commands retain the raw source in `color`; clears retain
/// their replicated `COLORVRAM` word. Walker endpoints remain unwindowed so
/// clipped lanes can recover pattern phase. `write_mask` uses framebuffer storage
/// order; RGB24 physical planes are decoded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FlatFill {
    pub(crate) kind: FillKind,
    pub(crate) plane: FillPlane,
    pub(crate) min_x: u32,
    pub(crate) min_y: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) walker_x0: i32,
    pub(crate) walker_y0: i32,
    pub(crate) walker_xsave: i32,
    pub(crate) walker_x1: i32,
    pub(crate) walker_y1: i32,
    pub(crate) walker_block: bool,
    pub(crate) first_row_visits: u32,
    pub(crate) full_row_visits: u32,
    pub(crate) rows: u32,
    pub(crate) first_row_complete: bool,
    pub(crate) color: u32,
    pub(crate) write_mask: u32,
}

#[derive(Debug)]
enum ContextAdvance {
    Block { xsave: i32, y_after: i32 },
    Span { xend: i32 },
    #[cfg(feature = "wgpu")]
    Resident(FillCompletion),
}

/// A matched GO and its context completion, prepared once after setup.
///
/// `fill()` is `None` for a supported draw with no pixel writes. Such a GO
/// still completes architecturally. This type is intentionally not `Copy`:
/// finishing consumes it so the same prepared GO cannot advance twice.
#[must_use]
#[derive(Debug)]
pub(crate) struct PreparedFlatFill {
    fill: Option<FlatFill>,
    advance: ContextAdvance,
    final_lsrcount: Option<u32>,
    #[cfg(feature = "wgpu")]
    shade_payload: Option<ShadePayload>,
    #[cfg(feature = "wgpu")]
    final_shade: Option<ShadeDda>,
}

/// A fill's shade checkpoints (four words every 32 pixels). Nearly every
/// span the guest draws fits inline; only a longer one allocates. One was
/// allocated per shaded GO before, a few percent of the raster thread.
#[cfg(feature = "wgpu")]
#[derive(Debug)]
pub(crate) enum ShadePayload {
    Inline { len: usize, words: [u32; SHADE_INLINE_WORDS] },
    Heap(Vec<u32>),
}

#[cfg(feature = "wgpu")]
const SHADE_INLINE_WORDS: usize = 32;

#[cfg(feature = "wgpu")]
impl ShadePayload {
    fn with_capacity(words: usize) -> Self {
        if words <= SHADE_INLINE_WORDS {
            Self::Inline { len: 0, words: [0; SHADE_INLINE_WORDS] }
        } else {
            Self::Heap(Vec::with_capacity(words))
        }
    }

    fn push4(&mut self, checkpoint: [u32; 4]) {
        match self {
            Self::Inline { len, words } if *len + 4 <= SHADE_INLINE_WORDS => {
                words[*len..*len + 4].copy_from_slice(&checkpoint);
                *len += 4;
            }
            Self::Inline { len, words } => {
                let mut heap = words[..*len].to_vec();
                heap.extend_from_slice(&checkpoint);
                *self = Self::Heap(heap);
            }
            Self::Heap(heap) => heap.extend_from_slice(&checkpoint),
        }
    }

    fn as_slice(&self) -> &[u32] {
        match self {
            Self::Inline { len, words } => &words[..*len],
            Self::Heap(heap) => heap,
        }
    }
}

impl PreparedFlatFill {
    pub(crate) fn fill(&self) -> Option<FlatFill> {
        self.fill
    }

    /// The GO shades: the DDA advances, and the GPU shades each pixel from
    /// checkpoints (`shade_payload`) or, without them, in closed form.
    #[cfg(feature = "wgpu")]
    pub(crate) fn shaded(&self) -> bool {
        self.final_shade.is_some()
    }

    #[cfg(feature = "wgpu")]
    pub(crate) fn shade_payload(&self) -> Option<&[u32]> {
        self.shade_payload.as_ref().map(ShadePayload::as_slice)
    }

    /// Complete an accepted GO, including a supported no-op.
    ///
    /// A refused/full batch must leave both this command and the post-setup
    /// context untouched so they can be retried after submission.
    pub(crate) fn finish(self, context: &mut Rex3Context) {
        #[cfg(feature = "wgpu")]
        if let Some(shade) = self.final_shade {
            shade.write_back(context);
        }
        match self.advance {
            ContextAdvance::Block { xsave, y_after } => {
                context.xstart = xsave;
                context.ystart = y_after;
            }
            ContextAdvance::Span { xend } => {
                context.xstart = xend + (1 << 11);
            }
            #[cfg(feature = "wgpu")]
            ContextAdvance::Resident(completion) => {
                completion.apply(context);
                return;
            }
        }
        context.pat_bit = 31;
        context.zpat_bit = 31;
        if let Some(count) = self.final_lsrcount {
            context.lsmode.set_lsrcount(count);
        }
        context.mid_primitive = false;
        context.host_len = 1;
        context.host_cursor = 0;
    }
}

/// A stricter matcher than the resident one, for tests to compare it with:
/// RGB flat fills only, with no clipping, offsets or pixel operations.
/// Matches and normalizes one already-set-up GO without mutating its context.
#[cfg(test)]
pub(crate) fn prepare_flat_fill(context: &Rex3Context) -> Result<PreparedFlatFill, &'static str> {
    prepare(context)
}

/// The resident path also handles simple auxiliary-plane fills and
/// `prepare_flat_fill` accepts RGB only.
#[cfg(feature = "wgpu")]
pub(crate) fn prepare_resident_flat_fill(
    context: &Rex3Context,
) -> Result<PreparedFlatFill, &'static str> {
    let walk = prepare_fill_walk(context, FillOperation::Draw)?;
    let mode = rex3_shape::unpack(
        context.drawmode0.0,
        context.drawmode1.0,
        context.clipmode,
    );
    let fast_clear = mode.fastclear() != 0;
    let completion = walk.completion(
        context,
        mode.enzpattern() != 0,
        mode.enlspattern() != 0,
    );
    let fill = if walk.writes_possible(context) {
        let color = if fast_clear {
            fastclear_color(context, &mode)
        } else {
            (context.get_colori() & 0x00ff_ffff)
                | (Rex3Context::clamp_color_component(context.coloralpha) << 24)
        };
        Some(FlatFill {
            kind: if fast_clear {
                FillKind::Clear
            } else if walk.kind == FillWalkKind::Block {
                FillKind::Block
            } else {
                FillKind::Span
            },
            plane: walk.plane.expect("writeable fill has a plane"),
            min_x: walk.min_x as u32,
            min_y: walk.min_y as u32,
            width: (walk.max_x - walk.min_x + 1) as u32,
            height: (walk.max_y - walk.min_y + 1) as u32,
            walker_x0: walk.walker_x0,
            walker_y0: walk.walker_y0,
            walker_xsave: walk.walker_xsave,
            walker_x1: walk.walker_x1,
            walker_y1: walk.walker_y1,
            walker_block: walk.kind == FillWalkKind::Block,
            first_row_visits: walk.first_row_visits,
            full_row_visits: walk.full_row_visits,
            rows: walk.rows,
            first_row_complete: walk.first_row_complete,
            color,
            write_mask: framebuffer_write_mask(context, &mode),
        })
    } else {
        None
    };
    // Clipping, masks and patterns do not touch the DDA: it steps once for
    // every pixel the walk visits.
    let (shade_payload, final_shade) = if mode.shade() != 0 {
        let mut shade = ShadeDda::from_context(context);
        if fill.is_none() || shade.is_linear() {
            // The GPU shades each pixel from the slot's start values.
            shade.advance_by(walk.visits);
            (None, Some(shade))
        } else {
            // No closed form: the GPU steps from a checkpoint every 32 pixels.
            let payload_words = walk
                .visits
                .checked_add(31)
                .and_then(|pixels| pixels.checked_div(32))
                .and_then(|checkpoints| checkpoints.checked_mul(4))
                .ok_or("shade payload length")?;
            if payload_words > RESIDENT_PAYLOAD_WORDS {
                return Err("shade payload length");
            }
            let mut payload = ShadePayload::with_capacity(payload_words as usize);
            for index in 0..walk.visits {
                if index & 31 == 0 {
                    payload.push4(shade.components());
                }
                shade.advance();
            }
            (Some(payload), Some(shade))
        }
    } else {
        (None, None)
    };
    Ok(PreparedFlatFill {
        fill,
        advance: ContextAdvance::Resident(completion),
        final_lsrcount: None,
        shade_payload,
        final_shade,
    })
}

#[cfg(test)]
fn prepare(context: &Rex3Context) -> Result<PreparedFlatFill, &'static str> {
    let dm0 = context.drawmode0;
    let dm1 = context.drawmode1;
    let adrmode = dm0.adrmode();
    let block = adrmode == DRAWMODE0_ADRMODE_BLOCK;
    let full_primitive = match adrmode {
        DRAWMODE0_ADRMODE_SPAN => dm0.stoponx(),
        DRAWMODE0_ADRMODE_BLOCK => dm0.stoponx() && dm0.stopony(),
        _ => false,
    };
    if dm0.opcode() != DRAWMODE0_OPCODE_DRAW {
        return Err("opcode");
    }
    if !full_primitive {
        return Err("primitive shape");
    }
    if context.mid_primitive {
        return Err("continuation state");
    }
    if block && context.xsave != context.xstart {
        return Err("block start state");
    }
    // A multiword host token makes the CPU resume the GO even when this
    // draw reads no host data, so it cannot be treated as one fill.
    if context.host_len > 1 {
        return Err("host transfer");
    }
    let mode = rex3_shape::unpack(dm0.0, dm1.0, context.clipmode);
    if dm0.colorhost()
        || dm0.alphahost()
        || dm0.skipfirst()
        || dm0.skiplast()
        || dm0.length32()
        || dm0.lronly()
        || dm0.xyoffset()
        || dm0.endptfilter()
        || dm0.ystride()
    {
        return Err("draw mode 0");
    }
    if dm0.shade() || dm0.ciclamp() {
        return Err("draw mode 0");
    }
    let plane = match dm1.planes() {
        DRAWMODE1_PLANES_RGB if dm1.drawdepth() == DRAWMODE1_DRAWDEPTH_24 && dm1.rgbmode() => {
            FillPlane::Rgb
        }
        _ => return Err("pixel format"),
    };
    if dm1.yflip() {
        return Err("pixel operation");
    }
    if dm1.dblsrc()
        || dm1.compare() != DRAWMODE1_COMPARE_DISABLE
        || dm1.dither()
        || dm1.fastclear()
        || dm1.blend()
        || dm1.logicop() != DRAWMODE1_LOGICOP_SRC
    {
        return Err("pixel operation");
    }
    if context.clipmode & CLIPMODE_ENSMASK_MASK != 0
        || context.clipmode & CLIPMODE_CIDMATCH_MASK != 0xF << CLIPMODE_CIDMATCH_SHIFT
    {
        return Err("clip mode");
    }
    if (context.xstart | context.xend | context.ystart | context.yend) & 0x7FF != 0 {
        return Err("fractional coordinates");
    }
    let octant = context.bresoctinc1.octant();
    let x_dec = block && octant & OCTANT_XDEC != 0;
    let y_dec = block && octant & OCTANT_YDEC != 0;
    let x_direction_matches = if x_dec {
        context.xend <= context.xstart
    } else {
        context.xend >= context.xstart
    };
    let y_direction_matches = !block
        || if y_dec {
            context.yend <= context.ystart
        } else {
            context.yend >= context.ystart
        };
    if !x_direction_matches
        || !y_direction_matches
        || octant & (OCTANT_XDEC | OCTANT_YDEC) != 0
    {
        return Err("negative direction");
    }

    let x_window = (context.xywin >> 16) as i16 as i32;
    let y_window = context.xywin as i16 as i32;
    let x_move = if dm0.xyoffset() {
        (context.xymove >> 16) as i16 as i32
    } else {
        0
    };
    let y_move = if dm0.xyoffset() {
        context.xymove as i16 as i32
    } else {
        0
    };
    let walker_x0 = context.xstart >> 11;
    let walker_y0 = context.ystart >> 11;
    let walker_x1 = context.xend >> 11;
    let walker_y1 = if block {
        context.yend >> 11
    } else {
        walker_y0
    };
    let x0 = walker_x0 + x_move + x_window - REX3_COORD_BIAS;
    let x1 = walker_x1 + x_move + x_window - REX3_COORD_BIAS;
    let physical_y = |raw: i32| {
        (raw >> 11) + y_move + y_window - REX3_COORD_BIAS
    };
    let y0 = physical_y(context.ystart);
    let y1 = if adrmode == DRAWMODE0_ADRMODE_BLOCK {
        physical_y(context.yend)
    } else {
        y0
    };

    let min_x = x0.min(x1).max(0);
    let max_x = x0.max(x1).min(REX3_SCREEN_WIDTH - 1);
    let min_y = y0.min(y1).max(0);
    let max_y = y0.max(y1).min(REX3_SCREEN_HEIGHT - 1);
    let pixel_width = i64::from(walker_x1).abs_diff(i64::from(walker_x0)) + 1;
    let pixel_height = i64::from(walker_y1).abs_diff(i64::from(walker_y0)) + 1;
    // RGB24 WRMASK names physical VRAM planes, while this fill writes the
    // packed BGR framebuffer, just like the CPU and JIT write stages.
    let write_mask = framebuffer_write_mask(context, &mode);
    let fill = if min_x > max_x || min_y > max_y || write_mask == 0 {
        None
    } else {
        let color = (context.get_colori() & 0x00FF_FFFF)
            | (Rex3Context::clamp_color_component(context.coloralpha) << 24);
        Some(FlatFill {
            kind: if block {
                FillKind::Block
            } else {
                FillKind::Span
            },
            plane,
            min_x: min_x as u32,
            min_y: min_y as u32,
            width: (max_x - min_x + 1) as u32,
            height: (max_y - min_y + 1) as u32,
            walker_x0,
            walker_y0,
            walker_xsave: context.xsave >> 11,
            walker_x1,
            walker_y1,
            walker_block: block,
            first_row_visits: pixel_width as u32,
            full_row_visits: pixel_width as u32,
            rows: pixel_height as u32,
            first_row_complete: true,
            color,
            write_mask,
        })
    };
    let advance = if block {
        ContextAdvance::Block {
            xsave: context.xsave,
            y_after: context.yend + if y_dec { -(1 << 11) } else { 1 << 11 },
        }
    } else {
        ContextAdvance::Span { xend: context.xend }
    };
    let pattern_advances = pixel_width
        .checked_mul(pixel_height)
        .ok_or("pattern length")?;
    let final_lsrcount = (mode.enlspattern() != 0).then(|| {
        ls_pattern_state_after(
            context.lsmode.lsrcount(),
            context.lsmode.lsrepeat(),
            context.lsmode.lslength(),
            context.pat_bit,
            pattern_advances,
        ).0
    });
    #[cfg(feature = "wgpu")]
    let (shade_payload, final_shade) = (None, None);
    Ok(PreparedFlatFill {
        fill,
        advance,
        final_lsrcount,
        #[cfg(feature = "wgpu")]
        shade_payload,
        #[cfg(feature = "wgpu")]
        final_shade,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rex3::{
        DrawMode0, DrawMode1, DRAWMODE0_ADRMODE_BLOCK_SH, DRAWMODE0_ADRMODE_SPAN_SH,
        DRAWMODE1_COMPARE_DISABLE_SH, DRAWMODE1_LOGICOP_SRC_SH,
    };
    use crate::rex3_generic::{draw_with_fb, Framebuffers};
    use crate::rex3_shape;

    const STRIDE: usize = 2048;
    const PIXELS: usize = STRIDE * REX3_SCREEN_HEIGHT as usize;

    fn on_large_stack(f: impl FnOnce() + Send + 'static) {
        std::thread::Builder::new()
            .name("rex3-flat-fill-test".into())
            .stack_size(16 * 1024 * 1024)
            .spawn(f)
            .expect("spawn flat-fill test")
            .join()
            .unwrap_or_else(|panic| std::panic::resume_unwind(panic));
    }

    fn context(adrmode: u32, start: (i32, i32), end: (i32, i32)) -> Rex3Context {
        let mut ctx = Rex3Context::power_on_default();
        let stop = if adrmode == DRAWMODE0_ADRMODE_BLOCK_SH {
            (1 << 8) | (1 << 9)
        } else {
            1 << 8
        };
        ctx.drawmode0 = DrawMode0(DRAWMODE0_OPCODE_DRAW | adrmode | stop);
        ctx.drawmode1 = DrawMode1(
            DRAWMODE1_PLANES_RGB
                | (DRAWMODE1_DRAWDEPTH_24 << 3)
                | DRAWMODE1_COMPARE_DISABLE_SH
                | (1 << 15)
                // RWPACKED, as NetBSD's Xorg draws: WRMASK and fast-clear
                // COLORVRAM are physical RGB24 planes.
                | (1 << 7)
                | DRAWMODE1_LOGICOP_SRC_SH,
        );
        ctx.clipmode = 0xF << CLIPMODE_CIDMATCH_SHIFT;
        ctx.wrmask = 0xAA00_00FF;
        ctx.colorred = 0x11 << 11;
        ctx.colorgrn = 0x22 << 11;
        ctx.colorblue = 0x33 << 11;
        ctx.coloralpha = 0x7A << 11;
        ctx.xstart = (start.0 + REX3_COORD_BIAS) << 11;
        ctx.ystart = (start.1 + REX3_COORD_BIAS) << 11;
        ctx.xsave = ctx.xstart;
        ctx.xend = (end.0 + REX3_COORD_BIAS) << 11;
        ctx.yend = (end.1 + REX3_COORD_BIAS) << 11;
        ctx.pat_bit = 7;
        ctx.zpat_bit = 9;
        ctx.host_len = 0;
        ctx.host_cursor = 1;
        ctx
    }

    fn context_state(ctx: &Rex3Context) -> (i32, i32, u8, u8, bool, u32, u32) {
        (
            ctx.xstart,
            ctx.ystart,
            ctx.pat_bit,
            ctx.zpat_bit,
            ctx.mid_primitive,
            ctx.host_len,
            ctx.host_cursor,
        )
    }

    fn apply(fill: FlatFill, rgb: &mut [u32]) {
        for y in fill.min_y..fill.min_y + fill.height {
            for x in fill.min_x..fill.min_x + fill.width {
                let p = &mut rgb[y as usize * STRIDE + x as usize];
                *p = (*p & !fill.write_mask) | (fill.color & fill.write_mask);
            }
        }
    }

    fn assert_plane_eq(actual: &[u32], expected: &[u32], what: &str) {
        assert_eq!(actual.len(), expected.len());
        if let Some(i) = actual.iter().zip(expected).position(|(a, b)| a != b) {
            panic!(
                "{what} at ({}, {}): got {:#010x}, expected {:#010x}",
                i % STRIDE,
                i / STRIDE,
                actual[i],
                expected[i]
            );
        }
    }

    fn compare_with_cpu(
        adrmode: u32,
        start: (i32, i32),
        end: (i32, i32),
        window: (i16, i16),
        mask: u32,
    ) {
        let mut normalized = context(adrmode, start, end);
        normalized.xywin = ((window.0 as u16 as u32) << 16) | window.1 as u16 as u32;
        normalized.wrmask = mask;
        let mut cpu = normalized;
        #[cfg(feature = "rex-jit")]
        let mut jit = normalized;
        let before = context_state(&normalized);
        let command = prepare_flat_fill(&normalized).expect("supported fill");
        assert_eq!(
            context_state(&normalized),
            before,
            "matching must not advance"
        );
        let fill = command.fill();

        let seed: Vec<u32> = (0..PIXELS as u32)
            .map(|i| i.wrapping_mul(0x9e37_79b9) ^ 0x5a5a_0000)
            .collect();
        let mut actual = seed.clone();
        let mut expected = seed.clone();
        let mut aux = vec![0u32; PIXELS];
        let fb = Framebuffers {
            rgb: expected.as_mut_ptr(),
            aux: aux.as_mut_ptr(),
        };
        let mode = rex3_shape::unpack(cpu.drawmode0.0, cpu.drawmode1.0, cpu.clipmode);
        draw_with_fb(&mut cpu, &fb, &mode);
        cpu.hostrw_arm_single();

        if let Some(fill) = fill {
            apply(fill, &mut actual);
        }
        command.finish(&mut normalized);
        assert_plane_eq(
            &actual,
            &expected,
            "normalized fill differed from the CPU walker",
        );
        assert_eq!(context_state(&normalized), context_state(&cpu));

        #[cfg(feature = "rex-jit")]
        {
            let mut jit_rgb = seed.clone();
            let mut compiler = crate::rex3_jit::compiler::ShaderCompiler::new();
            let (entry, _) = compiler
                .compile_shader(jit.drawmode0.0, jit.drawmode1.0, jit.clipmode)
                .expect("compile flat-fill JIT shader");
            unsafe { entry(&mut jit, jit_rgb.as_mut_ptr(), aux.as_mut_ptr()) };
            jit.hostrw_arm_single();
            assert_plane_eq(&actual, &jit_rgb, "normalized fill differed from the JIT");
            assert_eq!(context_state(&normalized), context_state(&jit));
        }

        // Full storage does not expand the CPU/JIT write boundary.
        for y in 0..REX3_SCREEN_HEIGHT as usize {
            for x in REX3_SCREEN_WIDTH as usize..STRIDE {
                let i = y * STRIDE + x;
                assert_eq!(actual[i], seed[i], "offscreen storage at ({x}, {y})");
            }
        }
    }

    #[test]
    fn normalized_fills_match_cpu_writes_and_context() {
        on_large_stack(|| {
            compare_with_cpu(
                DRAWMODE0_ADRMODE_BLOCK_SH,
                (1338, 1021),
                (1353, 1026),
                (0, 0),
                0xAA00_00FF,
            );
            compare_with_cpu(
                DRAWMODE0_ADRMODE_BLOCK_SH,
                (-4, -2),
                (3, 3),
                (-1, 1),
                0xFF00_0000,
            );
            compare_with_cpu(
                DRAWMODE0_ADRMODE_SPAN_SH,
                (-5, 7),
                (5, 200),
                (2, -3),
                0x00FF_FFFF,
            );
            compare_with_cpu(
                DRAWMODE0_ADRMODE_BLOCK_SH,
                (1344, 2),
                (1351, 4),
                (0, 0),
                u32::MAX,
            );
            compare_with_cpu(DRAWMODE0_ADRMODE_BLOCK_SH, (1, 2), (3, 4), (0, 0), 0);
        });
    }

    #[test]
    fn bounds_masks_and_empty_go_are_distinct() {
        on_large_stack(|| {
            let mut ctx = context(DRAWMODE0_ADRMODE_BLOCK_SH, (1342, 1023), (1350, 1028));
            let command = prepare_flat_fill(&ctx).unwrap();
            assert_eq!(
                command.fill(),
                Some(FlatFill {
                    kind: FillKind::Block,
                    plane: FillPlane::Rgb,
                    min_x: 1342,
                    min_y: 1023,
                    width: 2,
                    height: 1,
                    walker_x0: 1342 + REX3_COORD_BIAS,
                    walker_y0: 1023 + REX3_COORD_BIAS,
                    walker_xsave: 1342 + REX3_COORD_BIAS,
                    walker_x1: 1350 + REX3_COORD_BIAS,
                    walker_y1: 1028 + REX3_COORD_BIAS,
                    walker_block: true,
                    first_row_visits: 9,
                    full_row_visits: 9,
                    rows: 6,
                    first_row_complete: true,
                    color: 0x7A33_2211,
                    write_mask: 0x00C0_E0E0,
                })
            );
            assert_eq!(
                (ctx.xstart, ctx.ystart),
                (
                    (1342 + REX3_COORD_BIAS) << 11,
                    (1023 + REX3_COORD_BIAS) << 11
                )
            );
            command.finish(&mut ctx);
            assert_eq!(ctx.ystart, (1029 + REX3_COORD_BIAS) << 11);

            let mut empty = context(DRAWMODE0_ADRMODE_SPAN_SH, (1344, 0), (1350, 8));
            let command = prepare_flat_fill(&empty).unwrap();
            assert_eq!(command.fill(), None);
            command.finish(&mut empty);
            assert_eq!(empty.xstart, (1351 + REX3_COORD_BIAS) << 11);
            assert_eq!((empty.host_len, empty.host_cursor), (1, 0));
            assert_eq!((empty.pat_bit, empty.zpat_bit), (31, 31));

            let mut offset = context(DRAWMODE0_ADRMODE_BLOCK_SH, (10, 20), (12, 23));
            offset.drawmode0.0 |= 1 << 20;
            offset.xymove = ((-3i16 as u16 as u32) << 16) | 4;
            offset.xywin = ((5i16 as u16 as u32) << 16) | (-2i16 as u16 as u32);
            offset.clipmode = 1 | (0b0101 << CLIPMODE_CIDMATCH_SHIFT);
            assert_eq!(prepare_flat_fill(&offset).unwrap_err(), "draw mode 0");
            let fill = prepare_resident_flat_fill(&offset).unwrap().fill().unwrap();
            assert_eq!(
                (fill.min_x, fill.min_y, fill.width, fill.height),
                (12, 22, 3, 4),
            );
        });
    }

    #[test]
    fn reverse_blocks_and_fast_clears_match_cpu() {
        on_large_stack(|| {
            for fast_clear in [false, true] {
                let mut normalized = context(DRAWMODE0_ADRMODE_BLOCK_SH, (9, 8), (3, 2));
                normalized.bresoctinc1.set_octant(OCTANT_XDEC | OCTANT_YDEC);
                if fast_clear {
                    normalized.drawmode1.0 |= (1 << 16) | (1 << 17) | (1 << 18);
                    normalized.colorvram = 0x00ab_cdef;
                }
                let strict_error = prepare_flat_fill(&normalized).unwrap_err();
                assert_eq!(
                    strict_error,
                    if fast_clear {
                        "pixel operation"
                    } else {
                        "negative direction"
                    }
                );

                let mut cpu = normalized;
                let before = context_state(&normalized);
                let command = prepare_resident_flat_fill(&normalized).expect("resident fill");
                assert_eq!(context_state(&normalized), before);
                let fill = command.fill().expect("visible resident fill");
                assert_eq!(
                    fill.kind,
                    if fast_clear {
                        FillKind::Clear
                    } else {
                        FillKind::Block
                    }
                );
                assert_eq!(
                    (fill.min_x, fill.min_y, fill.width, fill.height),
                    (3, 2, 7, 7)
                );
                if fast_clear {
                    // Physical COLORVRAM planes 0xabcdef decode to packed BGR.
                    assert_eq!(fill.color, 0x00fd_e5b6);
                }

                let seed: Vec<u32> = (0..PIXELS as u32)
                    .map(|i| i.wrapping_mul(0x9e37_79b9) ^ 0x5a5a_0000)
                    .collect();
                let mut actual = seed.clone();
                let mut expected = seed.clone();
                let mut aux = vec![0u32; PIXELS];
                apply(fill, &mut actual);
                let fb = Framebuffers {
                    rgb: expected.as_mut_ptr(),
                    aux: aux.as_mut_ptr(),
                };
                let mode = rex3_shape::unpack(cpu.drawmode0.0, cpu.drawmode1.0, cpu.clipmode);
                draw_with_fb(&mut cpu, &fb, &mode);
                cpu.hostrw_arm_single();
                command.finish(&mut normalized);
                assert_plane_eq(&actual, &expected, "resident reverse fill");
                assert_eq!(context_state(&normalized), context_state(&cpu));
                assert_eq!(normalized.xstart, (9 + REX3_COORD_BIAS) << 11);
                assert_eq!(normalized.ystart, (1 + REX3_COORD_BIAS) << 11);
            }
        });
    }

    #[test]
    fn unsupported_draw_does_not_change_context() {
        on_large_stack(|| {
            let mut ctx = context(DRAWMODE0_ADRMODE_BLOCK_SH, (1, 2), (3, 4));
            ctx.host_len = 2;
            let before = context_state(&ctx);
            assert_eq!(prepare_flat_fill(&ctx).unwrap_err(), "host transfer");
            assert_eq!(context_state(&ctx), before);
            ctx.host_len = 0;
            ctx.xstart |= 1;
            ctx.xsave = ctx.xstart;
            let before = context_state(&ctx);
            assert_eq!(
                prepare_flat_fill(&ctx).unwrap_err(),
                "fractional coordinates"
            );
            assert_eq!(context_state(&ctx), before);
        });
    }

    /// A prepared fill leaves the context alone until it is finished, so a
    /// batch that is full and retries the primitive later neither prepares
    /// it twice nor advances the context twice.
    #[test]
    fn a_retried_fill_is_prepared_once_and_advances_the_context_once() {
        on_large_stack(|| {
            let mut ctx = Rex3Context::power_on_default();
            ctx.drawmode0 = DrawMode0(DRAWMODE0_OPCODE_DRAW | DRAWMODE0_ADRMODE_BLOCK_SH | (1 << 8) | (1 << 9));
            ctx.drawmode1 = DrawMode1(DRAWMODE1_PLANES_RGB | (DRAWMODE1_DRAWDEPTH_24 << 3)
                | DRAWMODE1_COMPARE_DISABLE_SH | (1 << 15) | DRAWMODE1_LOGICOP_SRC_SH);
            ctx.clipmode = 0xF << CLIPMODE_CIDMATCH_SHIFT;
            ctx.wrmask = u32::MAX;
            ctx.xstart = (10 + REX3_COORD_BIAS) << 11;
            ctx.xsave = ctx.xstart;
            ctx.xend = (12 + REX3_COORD_BIAS) << 11;
            ctx.ystart = (20 + REX3_COORD_BIAS) << 11;
            ctx.yend = (21 + REX3_COORD_BIAS) << 11;
            ctx.host_len = 0;
            ctx.host_cursor = 1;
            ctx.pat_bit = 4;
            ctx.zpat_bit = 5;

            let old = (ctx.xstart, ctx.ystart, ctx.pat_bit, ctx.zpat_bit, ctx.host_len, ctx.host_cursor);
            let command = prepare_flat_fill(&ctx).unwrap();
            let fill = command.fill().unwrap();
            assert_eq!((fill.min_x, fill.min_y, fill.width, fill.height), (10, 20, 3, 2));
            // The batch was full: nothing recorded, the context untouched.
            assert_eq!((ctx.xstart, ctx.ystart, ctx.pat_bit, ctx.zpat_bit, ctx.host_len, ctx.host_cursor), old);

            // Recorded on the retry with the same prepared command.
            command.finish(&mut ctx);
            assert_eq!(ctx.xstart, (10 + REX3_COORD_BIAS) << 11);
            assert_eq!(ctx.ystart, (22 + REX3_COORD_BIAS) << 11);
            assert_eq!((ctx.pat_bit, ctx.zpat_bit, ctx.host_len, ctx.host_cursor), (31, 31, 1, 0));
        });
    }
}
