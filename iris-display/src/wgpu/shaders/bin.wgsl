// The bin pass, in two dispatches of one compute pass.
//
// `mark`: one lane per primitive. It sets the primitive's bit in the mask
// of every coarse tile (COARSE x COARSE tiles, 64x64 pixels) its box
// touches. The work is the pairs of primitive and coarse tile there are,
// not their product: the coarse tiles used to test every primitive's box
// themselves.
//
// `bin`: one workgroup per coarse tile of the rectangle the batch's boxes
// cover, one lane per tile of it. It takes its mask, leaving zeroes behind;
// each lane finds the primitives that touch its tile and writes them as one
// run of indices, in primitive order, in the shared list, with the tile's
// busy entry (tile, first, count).
//
// The coarse masks are one buffer a batch recorder, a mask per coarse tile
// of the grid. Every bit `mark` sets is in a coarse tile the cover holds, so
// `bin` clears it: the buffer is all zeroes between batches and is never
// cleared by a pass of its own. Batches run one after another on the
// device, each one's `mark` then `bin`. The list and busy entries are one
// allocation a coarse tile.
//
// `bin_accept(p, tx0, ty0, tx1, ty1)` is the board's hook: true when
// primitive p may cover a pixel of tiles tx0..=tx1, ty0..=ty1, whose
// rectangle its box overlaps. The default accepts the whole box; a board
// can test its edge functions at the rectangle's corners. The coarse pass
// asks it of the coarse tile, the fine pass of each tile.

#include "common.wgsl"

// The raster pass's indirect dispatch arguments, bound only here: a
// buffer cannot be read-write storage and the indirect source in one
// dispatch. x and y are folded so the busy count fits under MAX_GROUPS.
struct DispatchArgs {
    x: atomic<u32>,
    y: atomic<u32>,
    z: u32,
    pad: u32,
}
@group(0) @binding(5) var<storage, read_write> args: DispatchArgs;
@group(0) @binding(1) var<storage, read_write> tile_prims: array<u32>;
// Per coarse tile of the grid, in rows of coarse tiles: MASK_WORDS words,
// bit p set when primitive p touches it. Written by `mark`, taken by `bin`.
@group(0) @binding(6) var<storage, read_write> coarse_masks: array<atomic<u32>>;

// The first mask word of the coarse tile at (cx, cy), counted from the
// grid's corner.
fn coarse_mask(cx: u32, cy: u32) -> u32 {
    let cols = (batch.tile_cols + COARSE - 1u) / COARSE;
    return (cy * cols + cx) * MASK_WORDS;
}

// A coarse tile is 64 tiles, and `bin` runs one lane for each.
const FINE: u32 = COARSE * COARSE;

// The coarse tile's mask, taken from `coarse_masks`: word w by lane w % 64.
var<workgroup> wg_coarse: array<u32, MASK_WORDS>;
// Per tile (lane), the primitives touching it.
var<workgroup> wg_count: array<u32, 64>;
// The coarse tile's first list entry and first busy entry.
var<workgroup> wg_first: u32;
var<workgroup> wg_slot: u32;

fn overlaps(b: vec4<u32>, x0: u32, y0: u32, x1: u32, y1: u32) -> bool {
    return b.x <= x1 && b.z >= x0 && b.y <= y1 && b.w >= y0;
}

// Primitive g.x marks the coarse tiles its box touches, as far as the grid
// goes. `bin_accept` is asked of the part of the coarse tile the box
// covers, as the coarse tiles asked it when they tested the boxes.
@compute @workgroup_size(64)
fn mark(@builtin(global_invocation_id) g: vec3<u32>) {
    let p = g.x;
    if p >= batch.prim_count {
        return;
    }
    let b = prim_boxes[p];
    if b.x >= batch.tile_cols || b.y >= batch.tile_rows || b.x > b.z || b.y > b.w {
        return;
    }
    let bx1 = min(b.z, batch.tile_cols - 1u);
    let by1 = min(b.w, batch.tile_rows - 1u);
    let word = p / 32u;
    let bit = 1u << (p % 32u);
    for (var cy = b.y / COARSE; cy <= by1 / COARSE; cy++) {
        let y0 = cy * COARSE;
        let cy1 = min(y0 + COARSE, batch.tile_rows) - 1u;
        for (var cx = b.x / COARSE; cx <= bx1 / COARSE; cx++) {
            let x0 = cx * COARSE;
            let cx1 = min(x0 + COARSE, batch.tile_cols) - 1u;
            if bin_accept(p, max(x0, b.x), max(y0, b.y), min(cx1, b.z), min(cy1, b.w)) {
                atomicOr(&coarse_masks[coarse_mask(cx, cy) + word], bit);
            }
        }
    }
}

// One workgroup a coarse tile, one lane a tile of it. A workgroup costs
// about a microsecond on an Apple M1 whatever it does, so the fewer the
// better: at 4 x 4 tiles a workgroup a full screen was 1,280 of them and a
// batch of one primitive spent 1.6 ms here. A lane finds its tile's
// primitives twice, to count them and then to write them, and keeps no
// mask of its own: the coarse mask and the counts are all the workgroup
// memory there is.
@compute @workgroup_size(64)
fn bin(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let x0 = (batch.coarse_x0 + wg.x) * COARSE;
    let y0 = (batch.coarse_y0 + wg.y) * COARSE;
    let n = batch.prim_count;
    let words = (n + 31u) / 32u;

    // The coarse mask `mark` left for this coarse tile: taken, so the next
    // batch finds zeroes. A coarse tile past the grid's edge has none.
    let in_grid = x0 < batch.tile_cols && y0 < batch.tile_rows;
    let base = coarse_mask(x0 / COARSE, y0 / COARSE);
    for (var w = lane; w < words; w += 64u) {
        var bits = 0u;
        if in_grid {
            bits = atomicExchange(&coarse_masks[base + w], 0u);
        }
        wg_coarse[w] = bits;
    }
    workgroupBarrier();

    // This lane's tile, and how many of the coarse tile's primitives
    // touch it.
    let tx = x0 + lane % COARSE;
    let ty = y0 + lane / COARSE;
    let inside = tx < batch.tile_cols && ty < batch.tile_rows;
    var count = 0u;
    if inside {
        for (var w = 0u; w < words; w++) {
            var bits = wg_coarse[w];
            while bits != 0u {
                let b = firstTrailingBit(bits);
                bits &= bits - 1u;
                let p = w * 32u + b;
                if overlaps(prim_boxes[p], tx, ty, tx, ty) && bin_accept(p, tx, ty, tx, ty) {
                    count += 1u;
                }
            }
        }
    }
    wg_count[lane] = count;
    workgroupBarrier();

    // One allocation of list entries and busy entries for the coarse tile.
    if lane == 0u {
        var pairs = 0u;
        var tiles = 0u;
        for (var g = 0u; g < FINE; g++) {
            let t = wg_count[g];
            pairs += t;
            tiles += select(0u, 1u, t != 0u);
        }
        var first = 0u;
        var slot = 0u;
        if pairs != 0u {
            first = atomicAdd(&busy.pairs, pairs);
            slot = atomicAdd(&busy.count, tiles);
            let end = slot + tiles;
            atomicMax(&args.x, min(end, MAX_GROUPS));
            atomicMax(&args.y, (end - 1u) / MAX_GROUPS + 1u);
        }
        wg_first = first;
        wg_slot = slot;
    }
    workgroupBarrier();

    // The tile's run starts after the runs of the tiles before it, and its
    // busy entry after theirs.
    if count == 0u {
        return;
    }
    var first = wg_first;
    var slot = wg_slot;
    for (var g = 0u; g < lane; g++) {
        let t = wg_count[g];
        first += t;
        slot += select(0u, 1u, t != 0u);
    }
    var at = first;
    for (var w = 0u; w < words; w++) {
        var bits = wg_coarse[w];
        while bits != 0u {
            let b = firstTrailingBit(bits);
            bits &= bits - 1u;
            let p = w * 32u + b;
            if overlaps(prim_boxes[p], tx, ty, tx, ty) && bin_accept(p, tx, ty, tx, ty) {
                if at < LIST_CAP {
                    tile_prims[at] = p;
                }
                at += 1u;
            }
        }
    }
    busy.tiles[slot] = vec4<u32>(tile_index(tx, ty), first, count, 0u);
}
