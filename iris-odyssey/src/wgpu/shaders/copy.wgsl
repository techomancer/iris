// The copy, block 0x2031, on the GPU unit (copy.rs `Board::copy_block`):
// two passes over the copy's w x h pixels, one lane a pixel. `gather`
// reads the source into the scratch buffer, a field's raw bytes or its
// word; `scatter` stores the scratch into the destination, mirrored where
// the copy mirrors, through the window's tests, the scale-and-bias filter
// and the destination's codec. The whole source is read before anything
// is written, so an overlapping copy gives what an ordered walk gives, as
// the CPU model does. The operands arrive packed (wgpu/mod.rs
// `CopyUniform`).

#include "views.wgsl"

const COPY_MIRROR_X: u32 = 1u;
const COPY_MIRROR_Y: u32 = 2u;
// Bytes move as they are (both sides hold a word the same way).
const COPY_RAW: u32 = 4u;
const COPY_FILTER: u32 = 8u;
// The filter reads the source bytes as signed.
const COPY_SIGNED: u32 = 16u;
// The destination is a window: its pixels pass the clip list and id test.
const COPY_WINDOW: u32 = 32u;
// The source view is chosen per pixel from the window-id plane: the
// buffer the pixel's window shows (COPY_SELECT_FRONT) or the other.
const COPY_SELECT_PIXEL: u32 = 64u;
// Otherwise: source B when set, A when clear.
const COPY_SELECT_B: u32 = 128u;
// A raw store under byte masks (the X server's window-id copies).
const COPY_BYTE_MASKS: u32 = 256u;
const COPY_SELECT_FRONT: u32 = 512u;
// Mode 1 (256-entry 0x3e00/0x3e10) and Mode 2 (4096-entry 0x042 VRAM) LUTs.
const COPY_LUT1_RGB: u32 = 1024u;
const COPY_LUT1_ALPHA: u32 = 2048u;
const COPY_LUT2: u32 = 4096u;
const COPY_LUT2_SRC_INDEX: u32 = 8192u;
const COPY_LUT2_DST_INDEX: u32 = 16384u;
// Index-plane write enable (block 0x052 bits 11:0) on an index window.
const COPY_INDEX_MASK: u32 = 32768u;

const ID_COMPARE_ENABLE: u32 = 1u << 16u;
const ID_COMPARE_MASK_SHIFT: u32 = 8u;

struct CopyOp {
    src_a: vec4<u32>,
    src_b: vec4<u32>,
    dst: vec4<u32>,
    did: vec4<u32>,
    // width, height, source x, source y (plane pixels)
    geo: vec4<i32>,
    // destination x, y, the flags, the display's shown-buffer bits
    geo2: vec4<i32>,
    // clip rectangles kept, the id compare word, the byte mask low and high
    misc: vec4<u32>,
    // destination plane width, index mask, Mode 2 LUT VRAM byte base, pad
    misc2: vec4<u32>,
    clip: array<vec4<i32>, 4>,
    // scale and bias for R, G, B, A, signed 3.12: (sR, bR, sG, bG), (sB, bB, sA, bA)
    sb: array<vec4<i32>, 2>,
    // Mode 1 256-entry colour table: 0..64 plane 0 (R[23:12]|G[11:0]), 64..128 plane 1 (B[23:12]|A[11:0])
    colour_table: array<vec4<u32>, 128>,
}

@group(0) @binding(0) var<uniform> op: CopyOp;
// One entry a pixel: a raw value (low half first) or a word in .x.
@group(0) @binding(1) var<storage, read_write> scratch: array<vec2<u32>>;

fn view_of(v: vec4<u32>) -> View {
    return View(v.x, v.y, v.z, v.w);
}

// Bytes a raw copy moves of a field (view.rs View::len): the lanes field
// is eight, its lanes in the first six.
fn view_raw_len(v: View) -> u32 {
    if (v.kind & 0xffu) == KIND_LANES {
        return 8u;
    }
    return view_len(v);
}

fn flags() -> u32 {
    return u32(op.geo2.z);
}

// The source view that holds plane pixel (x, y): A or B
// (Board::read_buffer for a window's front and back).
fn source(x: i32, y: i32) -> View {
    let f = flags();
    if (f & COPY_SELECT_PIXEL) != 0u {
        let did = view_load(view_of(op.did), x, y);
        var id = 0u;
        if did.ok {
            id = (did.v >> DID_MAIN_SHIFT) & (DISPMODE_COUNT - 1u);
        }
        let shown = (u32(op.geo2.w) >> id) & 1u;
        var b = shown;
        if (f & COPY_SELECT_FRONT) == 0u {
            b = shown ^ 1u;
        }
        if b != 0u {
            return view_of(op.src_b);
        }
        return view_of(op.src_a);
    }
    if (f & COPY_SELECT_B) != 0u {
        return view_of(op.src_b);
    }
    return view_of(op.src_a);
}

// Board::pixel_allowed for the destination window: the plane bound, the
// id test, then inside a kept clip rectangle.
fn allowed(x: i32, y: i32) -> bool {
    if x < 0 || y < 0 || u32(x) >= op.misc2.x || u32(y) >= MAX_DIM {
        return false;
    }
    let idc = op.misc.y;
    if (idc & ID_COMPARE_ENABLE) != 0u {
        let id = view_load(view_of(op.did), x, y);
        if !id.ok {
            return false;
        }
        let mask = (idc >> ID_COMPARE_MASK_SHIFT) & 0xffu;
        if ((id.v ^ (idc & 0xffu)) & mask) != 0u {
            return false;
        }
    }
    let n = min(op.misc.x, 4u);
    for (var i = 0u; i < n; i++) {
        let r = op.clip[i];
        if x >= r.x && x <= r.z && y >= r.y && y <= r.w {
            return true;
        }
    }
    return false;
}

// Board::copy_post_filter: byte b of lane c becomes b * scale + bias in
// 3.12 fixed point (255 times the bias, so the sum is the result times
// 255 and 4096), clamped and rounded to a byte, ties up; an alpha bias of
// one or more is an opaque overwrite.
fn filter_word(word: u32) -> u32 {
    let signed = (flags() & COPY_SIGNED) != 0u;
    var out = word;
    for (var c = 0u; c < 4u; c++) {
        let s = op.sb[c / 2u][(c % 2u) * 2u];
        let b = op.sb[c / 2u][(c % 2u) * 2u + 1u];
        let shift = 24u - 8u * c;
        let byte = (word >> shift) & 0xffu;
        var x = i32(byte);
        if signed && byte >= 128u {
            x = x - 256;
        }
        var v: i32;
        if c == 3u && b >= 4096 {
            v = 255;
        } else {
            let n = clamp(x * s + 255 * b, 0, 255 * 4096);
            v = (n + 2048) >> 12u;
        }
        out = (out & ~(0xffu << shift)) | (u32(v) << shift);
    }
    return out;
}

// Mode 1 pixel-map LUT (256-entry colour table 0x3e00/0x3e10).
fn lut1_entry(plane: u32, idx: u32) -> u32 {
    let flat = plane * 256u + (idx & 0xffu);
    return op.colour_table[flat >> 2u][flat & 3u];
}

fn lut1_word(w: u32, f: u32) -> u32 {
    let rgb = (f & COPY_LUT1_RGB) != 0u;
    let alpha = (f & COPY_LUT1_ALPHA) != 0u;
    let r = select((w >> 24u) & 0xffu, ((lut1_entry(0u, w >> 24u) >> 12u) & 0xfffu) >> 4u, rgb);
    let g = select((w >> 16u) & 0xffu, (lut1_entry(0u, w >> 16u) & 0xfffu) >> 4u, rgb);
    let b = select((w >> 8u) & 0xffu, ((lut1_entry(1u, w >> 8u) >> 12u) & 0xfffu) >> 4u, rgb);
    let a = select(w & 0xffu, (lut1_entry(1u, w) & 0xfffu) >> 4u, alpha);
    return (r << 24u) | (g << 16u) | (b << 8u) | a;
}

// Mode 2 pixel-map LUT (4096-entry 256x16x8B VRAM table, block 0x042).
fn lut2_lookup(entry: u32, lane: u32) -> u32 {
    let idx = entry & 0xfffu;
    let tx = (((idx >> 7u) & 0xfu) << 4u) | (((idx >> 2u) & 7u) << 1u) | (lane & 1u);
    let tr = (((idx >> 5u) & 3u) << 2u) | (((idx >> 11u) & 1u) << 1u) | ((lane >> 1u) & 1u);
    let tc = idx & 3u;
    let tile = (tr >> 4u) * 16u + (tx >> 4u);
    let addr = op.misc2.z + (((tile << 8u) | ((tr & 15u) << 4u) | (tx & 15u)) << 3u) + 2u * tc;
    let half = vram_load(addr, 2u);
    return (half >> 4u) & 0xfffu;
}

fn lut2_word(w: u32, f: u32) -> u32 {
    if (f & COPY_LUT2_SRC_INDEX) != 0u {
        let idx = w & 0xfffu;
        if (f & COPY_LUT2_DST_INDEX) != 0u {
            return lut2_lookup(idx, 0u);
        }
        let r = lut2_lookup(idx, 0u) >> 4u;
        let g = lut2_lookup(idx, 1u) >> 4u;
        let b = lut2_lookup(idx, 2u) >> 4u;
        let a = lut2_lookup(idx, 3u) >> 4u;
        return (r << 24u) | (g << 16u) | (b << 8u) | a;
    }
    var out = 0u;
    for (var lane = 0u; lane < 4u; lane++) {
        let ch = (w >> (24u - 8u * lane)) & 0xffu;
        let idx = (ch << 4u) | (ch >> 4u);
        let v8 = lut2_lookup(idx, lane) >> 4u;
        out |= v8 << (24u - 8u * lane);
    }
    return out;
}

@compute @workgroup_size(64)
fn gather(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u32(op.geo.x);
    let h = u32(op.geo.y);
    let i = gid.x;
    if i >= w * h {
        return;
    }
    let x = op.geo.z + i32(i % w);
    let y = op.geo.w + i32(i / w);
    let v = source(x, y);
    var r = vec2<u32>(0u, 0u);
    if (flags() & COPY_RAW) != 0u {
        if view_has(v, x, y) {
            r = vram_load64(view_addr(v, x, y), view_raw_len(v));
        }
    } else {
        let l = view_load(v, x, y);
        if l.ok {
            r.x = l.v;
        }
    }
    scratch[i] = r;
}

@compute @workgroup_size(64)
fn scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let w = u32(op.geo.x);
    let h = u32(op.geo.y);
    let i = gid.x;
    if i >= w * h {
        return;
    }
    let f = flags();
    var cx = i32(i % w);
    var cy = i32(i / w);
    if (f & COPY_MIRROR_X) != 0u {
        cx = i32(w) - 1 - cx;
    }
    if (f & COPY_MIRROR_Y) != 0u {
        cy = i32(h) - 1 - cy;
    }
    let x = op.geo2.x + cx;
    let y = op.geo2.y + cy;
    if (f & COPY_WINDOW) != 0u && !allowed(x, y) {
        return;
    }
    let d = view_of(op.dst);
    let r = scratch[i];
    if (f & COPY_RAW) != 0u {
        if !view_has(d, x, y) {
            return;
        }
        let a = view_addr(d, x, y);
        let n = view_raw_len(d);
        if (f & COPY_BYTE_MASKS) != 0u {
            let m = vec2<u32>(op.misc.z, op.misc.w);
            let old = vram_load64(a, n);
            vram_store64(a, n, (old & ~m) | (r & m));
        } else if (f & COPY_INDEX_MASK) != 0u {
            let m = vec2<u32>(op.misc2.y, 0u);
            let old = vram_load64(a, n);
            vram_store64(a, n, (old & ~m) | (r & m));
        } else {
            vram_store64(a, n, r);
        }
        return;
    }
    var word = r.x;
    if (f & COPY_FILTER) != 0u {
        word = filter_word(word);
    }
    if (f & COPY_LUT2) != 0u {
        word = lut2_word(word, f);
    } else if (f & (COPY_LUT1_RGB | COPY_LUT1_ALPHA)) != 0u {
        word = lut1_word(word, f);
    }
    if (f & COPY_INDEX_MASK) != 0u {
        let old = view_load(d, x, y);
        if !old.ok {
            return;
        }
        let im = op.misc2.y;
        view_store(d, x, y, (old.v & ~im) | (word & im));
        return;
    }
    view_store(d, x, y, word);
}
