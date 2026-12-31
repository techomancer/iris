//! Newport's display: the colour, overlay, popup and cursor planes through
//! the XMAP mode table, the CMAP and the Bt445's gamma table, as the
//! hardware scans them out. The refresh thread composes each frame with
//! [`compose`] into the screen it hands the display (`Rex3Head::compose`).

use crate::rex3::Rex3;

/// All source data needed to composite one display frame.
/// Borrowed from `Ng1Screen`'s cached copies — no allocations per frame.
pub struct CompositorSource<'a> {
    /// REX3 colour framebuffer, 2048×1024, stride 2048 (host u32, no byte-swap)
    pub fb_rgb:           &'a [u32],
    /// REX3 auxiliary planes (overlay/popup/CID), same dimensions
    pub fb_aux:           &'a [u32],
    /// Decoded DID buffer in *display* coordinates, 2048×1024, stride 2048.
    pub did:              &'a [u8],
    /// XMAP9 mode table (32 entries × 24-bit word)
    pub xmap_mode:        &'a [u32; 32],
    pub xmap_config:      u8,
    pub xmap_cursor_cmap: u8,
    pub xmap_popup_cmap:  u8,
    /// CMAP palette (8192 entries, 0x00RRGGBB)
    pub cmap:             &'a [u32; 8192],
    /// Bt445 RAMDAC gamma LUT (256 entries, 0x00RRGGBB)
    pub ramdac:           &'a [u32; 256],
    /// VC2 RAM (cursor bitmap, DID table, video timings)
    pub vc2_ram:          &'a [u16],
    /// VC2 register file (32 × u16)
    pub vc2_regs:         &'a [u16; 32],
    /// Framebuffer row that maps to display row 0 (before the +1 the compositor applies)
    pub topscan:          usize,
    /// Cursor X hot-spot correction derived from VT timing
    pub cursor_x_adjust:  i32,
    /// Visible display dimensions decoded from VC2 video timings
    pub width:            usize,
    pub height:           usize,
}

/// Compose one frame into `out` (rows of `stride`, at least 2048 since the
/// screen never shrinks below it, `0xFFBBGGRR`: R in the low byte). The `r_*`/`b_*` names follow Newport's CMAP layout, whose bits
/// 23:16 are blue.
///
/// Each display row is walked in runs of one window ID, so the XMAP mode is
/// decoded once a run and the run's colour path is chosen once; the colour
/// map goes through the RAMDAC's gamma once a frame; the cursor, which wins
/// over every plane, is drawn over the result afterwards. The pixels are
/// those of the per-pixel model (`compose_reference`, kept in the tests).
pub fn compose(src: &CompositorSource<'_>, out: &mut [u32], stride: usize) {
    use crate::rex3::ModeEntry;

    let (width, height) = (src.width.min(2048).min(stride), src.height);
    if width == 0 || height == 0 {
        return;
    }
    let ramdac = src.ramdac;
    let mut gr = [0u32; 256];
    let mut gg = [0u32; 256];
    let mut gb = [0u32; 256];
    for i in 0..256 {
        gr[i] = ramdac[i] & 0xFF_0000;
        gg[i] = ramdac[i] & 0x00_FF00;
        gb[i] = ramdac[i] & 0x00_00FF;
    }
    let gamma = |c: u32| 0xFF00_0000 | gr[(c >> 16 & 0xFF) as usize] | gg[(c >> 8 & 0xFF) as usize] | gb[(c & 0xFF) as usize];
    // The colour map through the gamma table; an index past it is black.
    let mut gcmap = [0u32; 8192];
    for (g, &c) in gcmap.iter_mut().zip(src.cmap.iter()) {
        *g = gamma(c);
    }
    let black = gamma(0);
    let popup_base = (src.xmap_popup_cmap as usize) << 5;
    let popup = [black, gcmap[popup_base | 1], gcmap[popup_base | 2], gcmap[popup_base | 3]];

    let topscan = src.topscan + 1;
    for y in 0..height {
        let fb_row = ((topscan + y) & 0x3FF) * 2048;
        let rgb = &src.fb_rgb[fb_row..fb_row + width];
        let aux = &src.fb_aux[fb_row..fb_row + width];
        let did = &src.did[y * 2048..y * 2048 + width];
        let out = &mut out[y * stride..y * stride + width];
        let mut x = 0;
        while x < width {
            let id = did[x];
            let end = x + did[x..].iter().position(|&d| d != id).unwrap_or(width - x);
            let mode = ModeEntry(src.xmap_mode[id as usize]);
            let run = Run {
                rgb: &rgb[x..end],
                aux: &aux[x..end],
                out: &mut out[x..end],
                popup: &popup,
                overlay: matches!(mode.aux_pix_mode(), 2 | 6 | 7).then(|| {
                    (if mode.ovl_buf_sel() { 16 } else { 8 }, &gcmap[(mode.aux_msb_cmap() as usize) << 8..][..256])
                }),
            };
            let sel = mode.buf_sel();
            let msb = mode.msb_cmap() as usize;
            match (mode.pix_mode() == 0, mode.pix_size()) {
                (true, 0) => { let t = &gcmap[msb << 8..][..256]; let s = if sel { 4 } else { 0 }; run.paint(|p| t[(p >> s & 0xF) as usize]) }
                (true, 1) => { let t = &gcmap[msb << 8..][..256]; let s = if sel { 8 } else { 0 }; run.paint(|p| t[(p >> s & 0xFF) as usize]) }
                (true, 2) => { let t = &gcmap[(msb & 0x10) << 8..][..4096]; let s = if sel { 12 } else { 0 }; run.paint(|p| t[(p >> s & 0xFFF) as usize]) }
                (true, _) => run.paint(|p| *gcmap.get((p & 0xFF_FFFF) as usize).unwrap_or(&black)),
                (false, 0) => { let s = if sel { 4 } else { 0 }; run.paint(|p| gamma(Rex3::expand_4_rgb(p >> s & 0xF))) }
                (false, 1) => { let s = if sel { 8 } else { 0 }; run.paint(|p| gamma(Rex3::expand_8_rgb(p >> s & 0xFF))) }
                (false, 2) => { let s = if sel { 12 } else { 0 }; run.paint(|p| gamma(Rex3::expand_12_rgb(p >> s & 0xFFF))) }
                (false, _) => run.paint(gamma),
            }
            x = end;
        }
    }
    draw_cursor(src, &gcmap, black, width, height, out, stride);
}

/// One run of a row in one window ID.
struct Run<'a> {
    rgb: &'a [u32],
    aux: &'a [u32],
    out: &'a mut [u32],
    /// The popup planes' colours, 0 never shown.
    popup: &'a [u32; 4],
    /// The overlay planes, when the mode shows them: the byte's shift in the
    /// aux word, and its colour map block through the gamma.
    overlay: Option<(u32, &'a [u32])>,
}

impl Run<'_> {
    /// Paint the run: popup over overlay over the main planes, whose word
    /// `main` turns into the output.
    #[inline(always)]
    fn paint(self, main: impl Fn(u32) -> u32) {
        match self.overlay {
            Some((shift, ovl)) => {
                for ((o, &p), &a) in self.out.iter_mut().zip(self.rgb).zip(self.aux) {
                    let pup = (a >> 2 & 3) as usize;
                    let ov = (a >> shift & 0xFF) as usize;
                    *o = if pup != 0 { self.popup[pup] } else if ov != 0 { ovl[ov] } else { main(p) };
                }
            }
            None => {
                for ((o, &p), &a) in self.out.iter_mut().zip(self.rgb).zip(self.aux) {
                    let pup = (a >> 2 & 3) as usize;
                    *o = if pup != 0 { self.popup[pup] } else { main(p) };
                }
            }
        }
    }
}

/// The VC2 cursor over the composed frame: it wins over every plane.
fn draw_cursor(src: &CompositorSource<'_>, gcmap: &[u32; 8192], black: u32, width: usize, height: usize, out: &mut [u32], stride: usize) {
    use crate::vc2::{
        VC2_REG_CURRENT_CURSOR_X, VC2_REG_WORKING_CURSOR_Y, VC2_REG_CURSOR_ENTRY_PTR,
        VC2_REG_DISPLAY_CONTROL, VC2_CTRL_CURSOR_EN, VC2_CTRL_CURSOR_SIZE,
    };
    let ctrl = src.vc2_regs[VC2_REG_DISPLAY_CONTROL as usize];
    if ctrl & VC2_CTRL_CURSOR_EN == 0 {
        return;
    }
    let big = ctrl & VC2_CTRL_CURSOR_SIZE != 0;
    let x0 = src.vc2_regs[VC2_REG_CURRENT_CURSOR_X as usize] as i32 - 31 + src.cursor_x_adjust;
    let y0 = src.vc2_regs[VC2_REG_WORKING_CURSOR_Y as usize] as i32 - 31;
    let entry = src.vc2_regs[VC2_REG_CURSOR_ENTRY_PTR as usize] as usize;
    let ram = src.vc2_ram;
    let base = (src.xmap_cursor_cmap as usize) << 5;
    let size = if big { 64 } else { 32 };
    for cy in 0..size {
        let y = y0 + cy as i32;
        if y < 0 || y as usize >= height {
            continue;
        }
        for cx in 0..size {
            let x = x0 + cx as i32;
            if x < 0 || x as usize >= width {
                continue;
            }
            let shift = 15 - (cx % 16);
            let pixel = if big {
                let addr = entry + cy * 4 + cx / 16;
                if addr < ram.len() { (ram[addr] >> shift & 1) as usize } else { 0 }
            } else {
                let addr = entry + cy * 2 + cx / 16;
                if addr + 64 < ram.len() { ((ram[addr] >> shift & 1) | (ram[addr + 64] >> shift & 1) << 1) as usize } else { 0 }
            };
            if pixel != 0 {
                out[y as usize * stride + x as usize] = *gcmap.get(base | pixel).unwrap_or(&black);
            }
        }
    }
}

/// The per-pixel original of [`compose`], which must match it word for word.
#[cfg(test)]
pub(crate) fn compose_reference(src: &CompositorSource<'_>, out: &mut [u32]) {
    use crate::vc2::{
        VC2_REG_CURRENT_CURSOR_X, VC2_REG_WORKING_CURSOR_Y, VC2_REG_CURSOR_ENTRY_PTR,
        VC2_REG_DISPLAY_CONTROL, VC2_CTRL_CURSOR_EN, VC2_CTRL_CURSOR_SIZE,
    };
    use crate::rex3::ModeEntry;

    let width  = src.width;
    let height = src.height;

    let cursor_x_reg   = src.vc2_regs[VC2_REG_CURRENT_CURSOR_X   as usize];
    let cursor_y_reg   = src.vc2_regs[VC2_REG_WORKING_CURSOR_Y   as usize];
    let cursor_entry   = src.vc2_regs[VC2_REG_CURSOR_ENTRY_PTR   as usize];
    let display_ctrl   = src.vc2_regs[VC2_REG_DISPLAY_CONTROL    as usize];

    let cursor_en      = (display_ctrl & VC2_CTRL_CURSOR_EN)  != 0;
    let cursor_size_64 = (display_ctrl & VC2_CTRL_CURSOR_SIZE) != 0;

    let cursor_x_hot  = (cursor_x_reg as i32) - 31 + src.cursor_x_adjust;
    let cursor_y_hot  = (cursor_y_reg as i32) - 31;

    let cursor_cmap_msb = src.xmap_cursor_cmap;
    let popup_cmap_msb  = src.xmap_popup_cmap;

    let xmap_mode    = src.xmap_mode;
    let cmap         = src.cmap;
    let ramdac       = src.ramdac;
    let fb_rgb       = src.fb_rgb;
    let fb_aux       = src.fb_aux;
    let did_buf      = src.did;
    let vc2_ram      = src.vc2_ram;
    let buf          = out;

    let topscan       = src.topscan + 1;

    for y in 0..height {
        let fb_y = (topscan + y) & 0x3FF;
        for x in 0..width {
            let fb_x    = x;
            let idx     = fb_y * 2048 + fb_x;
            let out_idx = y    * 2048 + x;
            let did5    = did_buf[y * 2048 + fb_x];
            let mode_entry = ModeEntry(xmap_mode[did5 as usize]);

            let pix_mode     = mode_entry.pix_mode();
            let pix_size     = mode_entry.pix_size();
            let aux_pix_mode = mode_entry.aux_pix_mode();
            let aux_msb_cmap = mode_entry.aux_msb_cmap();
            let msb_cmap     = mode_entry.msb_cmap();
            let buf_sel      = mode_entry.buf_sel();
            let ovl_buf_sel  = mode_entry.ovl_buf_sel();

            let raw_rgb = fb_rgb[idx];
            let raw_aux = fb_aux[idx];

            let pup     = (raw_aux >> 2) & 3;
            let overlay = if ovl_buf_sel { (raw_aux >> 16) & 0xFF } else { (raw_aux >> 8) & 0xFF };

            let pixel = match pix_size {
                0 => (raw_rgb >> (if buf_sel { 4  } else { 0 })) & 0xF,
                1 => (raw_rgb >> (if buf_sel { 8  } else { 0 })) & 0xFF,
                2 => (raw_rgb >> (if buf_sel { 12 } else { 0 })) & 0xFFF,
                3 => raw_rgb & 0xFFFFFF,
                _ => 0,
            };

            // Cursor hit-test
            let mut cursor_pixel = 0u32;
            if cursor_en {
                let cx = (x as i32) - cursor_x_hot;
                let cy = (y as i32) - cursor_y_hot;
                if cx >= 0 && cy >= 0 {
                    let cx = cx as usize;
                    let cy = cy as usize;
                    let shift = 15 - (cx % 16);
                    if cursor_size_64 {
                        if cx < 64 && cy < 64 {
                            let addr = cursor_entry as usize + cy * 4 + cx / 16;
                            if addr < vc2_ram.len() {
                                cursor_pixel = ((vc2_ram[addr] >> shift) & 1) as u32;
                            }
                        }
                    } else if cx < 32 && cy < 32 {
                        let addr = cursor_entry as usize + cy * 2 + cx / 16;
                        if addr + 64 < vc2_ram.len() {
                            let bit0 = (vc2_ram[addr]      >> shift) & 1;
                            let bit1 = (vc2_ram[addr + 64] >> shift) & 1;
                            cursor_pixel = (bit0 | (bit1 << 1)) as u32;
                        }
                    }
                }
            }

            // Priority: cursor → popup → overlay → main pixel
            let mut final_color = 0xFF000000u32;
            if cursor_pixel != 0 {
                let addr = ((cursor_cmap_msb as usize) << 5) | (cursor_pixel as usize);
                if addr < cmap.len() { final_color = cmap[addr] | 0xFF000000; }
            } else if pup != 0 {
                let addr = ((popup_cmap_msb as usize) << 5) | (pup as usize);
                if addr < cmap.len() { final_color = cmap[addr] | 0xFF000000; }
            } else if (aux_pix_mode == 2 || aux_pix_mode == 6 || aux_pix_mode == 7) && overlay != 0 {
                let addr = ((aux_msb_cmap as usize) << 8) | (overlay as usize);
                if addr < cmap.len() { final_color = cmap[addr] | 0xFF000000; }
            } else if pix_mode == 0 {
                let addr = match pix_size {
                    0 | 1 => ((msb_cmap as usize) << 8)        | (pixel as usize),
                    2     => ((msb_cmap as usize & 0x10) << 8) | (pixel as usize),
                    _     =>                                       pixel as usize,
                };
                if addr < cmap.len() { final_color = cmap[addr] | 0xFF000000; }
            } else {
                final_color = match pix_size {
                    0 => Rex3::expand_4_rgb(pixel)  | 0xFF000000,
                    1 => Rex3::expand_8_rgb(pixel)  | 0xFF000000,
                    2 => Rex3::expand_12_rgb(pixel) | 0xFF000000,
                    _ => pixel | 0xFF000000,
                };
            }

            // Bt445 RAMDAC gamma correction (per-channel 8-bit LUT)
            let r_in  = ((final_color >> 16) & 0xFF) as usize;
            let g_in  = ((final_color >>  8) & 0xFF) as usize;
            let b_in  = ( final_color         & 0xFF) as usize;
            let r_out = (ramdac[r_in] >> 16) & 0xFF;
            let g_out = (ramdac[g_in] >>  8) & 0xFF;
            let b_out =  ramdac[b_in]         & 0xFF;
            buf[out_idx] = 0xFF000000 | (r_out << 16) | (g_out << 8) | b_out;
        }
    }
}

/// A frame buffer of its own around [`compose`], for tests and tools that
/// compare against the software compositor.
pub struct SwCompositor {
    buf: Vec<u32>,
}

impl SwCompositor {
    pub fn new() -> Self {
        Self { buf: vec![0u32; crate::disp::FB_STRIDE * crate::disp::FB_MAX_H] }
    }

    /// Compose `src` into this compositor's buffer.
    pub fn compose_pixels(&mut self, src: &CompositorSource<'_>) {
        compose(src, &mut self.buf, crate::disp::FB_STRIDE);
    }

    /// The composed frame (stride 2048, 0xFFBBGGRR: R in the low byte).
    pub fn pixels(&self) -> &[u32] { &self.buf }
}

impl Default for SwCompositor {
    fn default() -> Self { Self::new() }
}

#[cfg(test)]
mod equivalence {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }
        fn below(&mut self, n: u32) -> u32 { self.next() % n }
    }

    /// Random planes, window-id runs, XMAP modes, maps, cursor and scroll:
    /// the run compositor gives the per-pixel model's every word.
    #[test]
    fn run_compositor_matches_the_per_pixel_model() {
        use crate::vc2::*;
        let mut rng = Lcg(0x5eed_1234);
        for case in 0..40 {
            let width = [1280, 1024, 640, 2048, 17][case % 5];
            let height = [1024, 768, 480, 1024, 9][case % 5];
            let plane = |rng: &mut Lcg| (0..2048 * 1024).map(|_| match rng.below(4) { 0 => 0, _ => rng.next() }).collect::<Vec<u32>>();
            let fb_rgb = plane(&mut rng);
            let mut fb_aux = plane(&mut rng);
            if case % 3 == 0 {
                fb_aux.iter_mut().for_each(|a| *a &= !0xC);
            }
            let mut did = vec![0u8; 2048 * 1024];
            for row in did.chunks_mut(2048) {
                let mut x = 0;
                while x < 2048 {
                    let n = 1 + rng.below(300) as usize;
                    let id = rng.below(32) as u8;
                    row[x..(x + n).min(2048)].fill(id);
                    x += n;
                }
            }
            let mut xmap = [0u32; 32];
            xmap.iter_mut().for_each(|m| *m = rng.next() & 0xFF_FFFF);
            let mut cmap = [0u32; 8192];
            cmap.iter_mut().for_each(|c| *c = rng.next() & 0xFF_FFFF);
            let mut ramdac = [0u32; 256];
            ramdac.iter_mut().for_each(|c| *c = rng.next() & 0xFF_FFFF);
            let vc2_ram: Vec<u16> = (0..32768).map(|_| rng.next() as u16).collect();
            let mut vc2_regs = [0u16; 32];
            vc2_regs[VC2_REG_CURRENT_CURSOR_X as usize] = rng.below(width as u32 + 90) as u16;
            vc2_regs[VC2_REG_WORKING_CURSOR_Y as usize] = rng.below(height as u32 + 90) as u16;
            vc2_regs[VC2_REG_CURSOR_ENTRY_PTR as usize] = rng.below(32768) as u16;
            vc2_regs[VC2_REG_DISPLAY_CONTROL as usize] =
                if rng.below(4) != 0 { VC2_CTRL_CURSOR_EN } else { 0 } | if rng.below(2) == 0 { VC2_CTRL_CURSOR_SIZE } else { 0 };
            let src = CompositorSource {
                fb_rgb: &fb_rgb, fb_aux: &fb_aux, did: &did, xmap_mode: &xmap, xmap_config: 0,
                xmap_cursor_cmap: rng.below(256) as u8, xmap_popup_cmap: rng.below(256) as u8,
                cmap: &cmap, ramdac: &ramdac, vc2_ram: &vc2_ram, vc2_regs: &vc2_regs,
                topscan: rng.below(1024) as usize, cursor_x_adjust: rng.below(9) as i32 - 4,
                width, height,
            };
            let mut want = vec![0u32; 2048 * 1024];
            let mut got = vec![0u32; 2048 * 1024];
            compose_reference(&src, &mut want);
            compose(&src, &mut got, 2048);
            for y in 0..height {
                let r = y * 2048..y * 2048 + width;
                if let Some(x) = want[r.clone()].iter().zip(&got[r]).position(|(a, b)| a != b) {
                    panic!("case {case}: ({x},{y}) is {:#010x}, the model gives {:#010x} (did {}, mode {:#08x})",
                        got[y * 2048 + x], want[y * 2048 + x], did[y * 2048 + x], xmap[did[y * 2048 + x] as usize]);
                }
            }
        }
    }
}

#[cfg(test)]
mod cost {
    fn time(label: &str, src: &super::CompositorSource<'_>, f: fn(&super::CompositorSource<'_>, &mut [u32])) {
        let mut out = vec![0u32; crate::disp::FB_STRIDE * crate::disp::FB_MAX_H];
        for _ in 0..10 {
            f(src, &mut out);
        }
        let n = 100;
        let t = std::time::Instant::now();
        for _ in 0..n {
            f(src, &mut out);
        }
        let per = t.elapsed() / n;
        eprintln!("{label}: {per:?} a frame ({:.0} fps on one core)", 1.0 / per.as_secs_f64());
        std::hint::black_box(&out);
    }

    /// Host time of one 1280x1024 frame, the run compositor against the
    /// per-pixel model: a plain desktop (one window ID, empty aux planes)
    /// and a busy one (a window ID every ~100 pixels in mixed modes, overlay
    /// and popup bits, the cursor on). Run with --release --ignored
    /// --nocapture. Not a check: numbers for comparisons.
    #[test]
    #[ignore = "timing, run by hand"]
    fn compose_1280x1024_cost() {
        let mut screen = crate::screen::Ng1Screen::new();
        screen.width = 1280;
        screen.height = 1024;
        for (i, p) in screen.fb_rgb.iter_mut().enumerate() {
            *p = (i as u32).wrapping_mul(2654435761);
        }
        time("plain, runs", &screen.compositor_source(), |s, o| super::compose(s, o, 2048));
        time("plain, per pixel", &screen.compositor_source(), super::compose_reference);
        for (i, p) in screen.fb_aux.iter_mut().enumerate() {
            *p = (i as u32).wrapping_mul(40503) & 0x00FF_FF0C & if i % 7 == 0 { !0 } else { 0x00FF_FF00 };
        }
        for (i, d) in screen.did.iter_mut().enumerate() {
            *d = ((i / 97) % 8) as u8;
        }
        for (k, m) in screen.xmap_mode.iter_mut().enumerate().take(8) {
            // CI8, RGB8, RGB12, RGB24, CI12, with the overlay planes on some.
            *m = [0x0400, 0x0500, 0x0900, 0x0D00, 0x0800, 0x0400 | 2 << 16, 0x0D00 | 6 << 16, 0x0500 | 7 << 16][k];
        }
        screen.vc2_regs[crate::vc2::VC2_REG_DISPLAY_CONTROL as usize] = crate::vc2::VC2_CTRL_CURSOR_EN;
        time("busy, runs", &screen.compositor_source(), |s, o| super::compose(s, o, 2048));
        time("busy, per pixel", &screen.compositor_source(), super::compose_reference);
    }
}
