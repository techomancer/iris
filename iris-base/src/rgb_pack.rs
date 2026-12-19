//! Newport's colour packings: 24-bit BGR to and from 4-, 8- and 12-bit plane
//! depths, and its 4x4 Bayer dither. GR2 and the board JITs share them.

pub fn rgb4_to_rgb24(val: u32) -> u32 {
    let r = if (val & 1) != 0 { 0xFF } else { 0 };
    let g_raw = (val >> 1) & 3;
    let g = (g_raw << 6) | (g_raw << 4) | (g_raw << 2) | g_raw;
    let b = if (val & 8) != 0 { 0xFF } else { 0 };
    (b << 16) | (g << 8) | r
}

pub fn rgb24_to_rgb4(val: u32) -> u32 {
    let r = (val >> 7) & 1;
    let g = (val >> 14) & 3;
    let b = (val >> 23) & 1;
    (b << 3) | (g << 1) | r
}

pub fn rgb8_to_rgb24(val: u32) -> u32 {
    let r_raw = val & 7;
    let r = (r_raw << 5) | (r_raw << 2) | (r_raw >> 1);
    let g_raw = (val >> 3) & 7;
    let g = (g_raw << 5) | (g_raw << 2) | (g_raw >> 1);
    let b_raw = (val >> 6) & 3;
    let b = (b_raw << 6) | (b_raw << 4) | (b_raw << 2) | b_raw;
    (b << 16) | (g << 8) | r
}

pub fn rgb24_to_rgb8(val: u32) -> u32 {
    let r = (val >> 5) & 7;
    let g = (val >> 13) & 7;
    let b = (val >> 22) & 3;
    (b << 6) | (g << 3) | r
}

pub fn rgb12_to_rgb24(val: u32) -> u32 {
    let r_raw = val & 0xF;
    let r = (r_raw << 4) | r_raw;
    let g_raw = (val >> 4) & 0xF;
    let g = (g_raw << 4) | g_raw;
    let b_raw = (val >> 8) & 0xF;
    let b = (b_raw << 4) | b_raw;
    (b << 16) | (g << 8) | r
}

pub fn rgb24_to_rgb12(val: u32) -> u32 {
    let r = (val >> 4) & 0xF;
    let g = (val >> 12) & 0xF;
    let b = (val >> 20) & 0xF;
    (b << 8) | (g << 4) | r
}

// Bayer 4x4 dither matrix packed as 16 nibbles in a u64.
// Indexed by (y&3)<<2|(x&3): threshold = (BAYER_PACKED >> (idx*4)) & 0xF.
// Table: [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5]
pub const BAYER_PACKED: u64 = 0x5D7F91B36E4CA280;

/// Pack bayer index into bits 27:24 of color value (top byte unused by 24-bit BGR).
/// Encoding: bits\[3:2\] = y&3, bits\[1:0\] = x&3 → index = (y&3)<<2|(x&3).
/// Non-dither compress variants ignore these bits.
#[inline(always)]
pub fn bayer_pack(color: u32, x: i32, y: i32) -> u32 {
    (color & 0x00FFFFFF) | (((y as u32 & 3) << 2 | (x as u32 & 3)) << 24)
}

#[inline(always)]
pub fn bayer_threshold(idx: u32) -> u32 {
    ((BAYER_PACKED >> (idx * 4)) & 0xF) as u32
}

pub fn rgb24_to_rgb4_dither(val: u32) -> u32 {
    let bayer = bayer_threshold(val >> 24);
    let r = (val & 0xFF) as u8;
    let g = ((val >> 8) & 0xFF) as u8;
    let b = ((val >> 16) & 0xFF) as u8;
    // 4bpp: 1-2-1 BGR. Each channel dithered down from 8-bit.
    let sr = (r >> 3).wrapping_sub(r >> 4);
    let sg = (g >> 2).wrapping_sub(g >> 4);
    let sb = (b >> 3).wrapping_sub(b >> 4);
    let mut dr = (sr >> 4) & 1;
    let mut dg = (sg >> 4) & 3;
    let mut db = (sb >> 4) & 1;
    if (sr & 0xf) as u32 > bayer { dr = (dr + 1).min(1); }
    if (sg & 0xf) as u32 > bayer { dg = (dg + 1).min(3); }
    if (sb & 0xf) as u32 > bayer { db = (db + 1).min(1); }
    ((db << 3) | (dg << 1) | dr) as u32
}

pub fn rgb24_to_rgb8_dither(val: u32) -> u32 {
    let bayer = bayer_threshold(val >> 24);
    let r = (val & 0xFF) as u8;
    let g = ((val >> 8) & 0xFF) as u8;
    let b = ((val >> 16) & 0xFF) as u8;
    // 8bpp: 3-3-2 BGR.
    let sr = (r >> 1).wrapping_sub(r >> 4);
    let sg = (g >> 1).wrapping_sub(g >> 4);
    let sb = (b >> 2).wrapping_sub(b >> 4);
    let mut dr = (sr >> 4) & 7;
    let mut dg = (sg >> 4) & 7;
    let mut db = (sb >> 4) & 3;
    if (sr & 0xf) as u32 > bayer { dr = (dr + 1).min(7); }
    if (sg & 0xf) as u32 > bayer { dg = (dg + 1).min(7); }
    if (sb & 0xf) as u32 > bayer { db = (db + 1).min(3); }
    ((db << 6) | (dg << 3) | dr) as u32
}

pub fn rgb24_to_rgb12_dither(val: u32) -> u32 {
    let bayer = bayer_threshold(val >> 24);
    let r = (val & 0xFF) as u32;
    let g = ((val >> 8) & 0xFF) as u32;
    let b = ((val >> 16) & 0xFF) as u32;
    // 12bpp: 4-4-4 BGR.
    let sr = r - (r >> 4);
    let sg = g - (g >> 4);
    let sb = b - (b >> 4);
    let mut dr = (sr >> 4) & 15;
    let mut dg = (sg >> 4) & 15;
    let mut db = (sb >> 4) & 15;
    if (sr & 0xf) > bayer { dr = (dr + 1).min(15); }
    if (sg & 0xf) > bayer { dg = (dg + 1).min(15); }
    if (sb & 0xf) > bayer { db = (db + 1).min(15); }
    (db << 8) | (dg << 4) | dr
}
