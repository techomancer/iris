//! The screen a graphics board hands the display thread: a finished frame
//! and the copy of it screenshots, VNC and frame requests read.

/// Row stride of every display buffer, in pixels.
pub const FB_STRIDE: usize = 2048;
/// Rows of the display buffers and output textures: the tallest frame a
/// board can hand over (Newport and GR2 use the first 1024; IMPACT's
/// 1600x1200 modes need more).
pub const FB_MAX_H: usize = 2048;

/// A board's composed frame. Every board composes its own picture into
/// `fb_rgb` (rows of `FB_STRIDE` words, `0xAABBGGRR` with R in the low
/// byte); the display thread shows it through the installed renderer and
/// copies it to `rgba` for the readers that ask.
pub struct Screen {
    /// Visible size of the frame in `fb_rgb`.
    pub width:  usize,
    pub height: usize,
    /// The finished frame.
    pub fb_rgb: Vec<u32>,
    /// The last frame a reader asked for (screenshots, VNC, CI pixel reads),
    /// in the same layout.
    pub rgba: Vec<u32>,
    /// The picture did not change since the last present: only the status
    /// bar may be new, and a renderer that still holds the picture need not
    /// upload it again.
    pub status_bar_only: bool,
    /// Bumped each time `rgba` is rewritten with a composed frame, so frame
    /// consumers (VNC) can skip unchanged ones without comparing pixels.
    pub frame_seq: u64,
    /// The head's overlay (introspection drawn over the picture), stride
    /// `FB_STRIDE`, 0xAABBGGRR with alpha: transparent where nothing is
    /// shown. A window blends it over the frame; screenshots and VNC never
    /// see it. Empty until a head first draws one.
    pub overlay: Vec<u32>,
    /// The head drew an overlay for this frame (`Head::overlay`).
    pub overlay_on: bool,
}

impl Screen {
    pub fn new() -> Self {
        Self {
            width: 0,
            height: 0,
            fb_rgb: vec![0u32; FB_STRIDE * FB_MAX_H],
            rgba: vec![0u32; FB_STRIDE * FB_MAX_H],
            status_bar_only: false,
            frame_seq: 0,
            overlay: Vec::new(),
            overlay_on: false,
        }
    }

    /// The overlay to blend over this frame, when the head drew one.
    pub fn overlay(&self) -> Option<&[u32]> {
        (self.overlay_on && !self.overlay.is_empty()).then_some(&self.overlay[..])
    }

    /// The overlay buffer for a head to draw into, made on first use.
    pub fn overlay_buffer(&mut self) -> &mut Vec<u32> {
        if self.overlay.is_empty() {
            self.overlay = vec![0u32; FB_STRIDE * FB_MAX_H];
        }
        &mut self.overlay
    }
}

/// Blend `overlay` (0xAABBGGRR, source alpha) over `frame` into `out`,
/// `width` x `height` of rows of `FB_STRIDE`, as the windows blend the
/// overlay texture. For front ends that compose on the CPU.
pub fn blend_overlay(frame: &[u32], overlay: &[u32], width: usize, height: usize, out: &mut [u32]) {
    for y in 0..height {
        let row = y * FB_STRIDE..y * FB_STRIDE + width;
        for ((o, f), d) in overlay[row.clone()].iter().zip(&frame[row.clone()]).zip(&mut out[row]) {
            let a = o >> 24;
            *d = match a {
                0 => *f,
                0xFF => *o,
                _ => {
                    let mix = |shift: u32| {
                        let (s, d) = ((o >> shift) & 0xFF, (f >> shift) & 0xFF);
                        ((s * a + d * (255 - a) + 127) / 255) << shift
                    };
                    0xFF00_0000 | mix(16) | mix(8) | mix(0)
                }
            };
        }
    }
}

impl Default for Screen {
    fn default() -> Self { Self::new() }
}

/// Write `data`, tightly packed 8-bit `color` rows of `w` x `h`, as a PNG. It is
/// written to a temporary name and renamed, so a reader never sees half a file.
pub fn write_png(path: &std::path::Path, w: u32, h: u32, color: png::ColorType, data: &[u8]) -> std::io::Result<()> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    {
        let mut enc = png::Encoder::new(std::io::BufWriter::new(std::fs::File::create(&tmp)?), w, h);
        enc.set_color(color);
        enc.set_depth(png::BitDepth::Eight);
        enc.write_header()?.write_image_data(data)?;
    }
    std::fs::rename(&tmp, path)
}

/// Save the composited rgba buffer as a PNG file.
/// `rgba` uses 0xFFBBGGRR (GL-native); swap R↔B when writing PNG.
pub fn save_screenshot(path: &str, rgba: &[u32], width: usize, height: usize) -> Result<(), String> {
    let mut rows: Vec<u8> = Vec::with_capacity(height * width * 3);
    for y in 0..height {
        for x in 0..width {
            let px = rgba[y * 2048 + x];
            rows.push(( px        & 0xFF) as u8);
            rows.push(((px >>  8) & 0xFF) as u8);
            rows.push(((px >> 16) & 0xFF) as u8);
        }
    }
    write_png(std::path::Path::new(path), width as u32, height as u32, png::ColorType::Rgb, &rows).map_err(|e| e.to_string())
}

/// Save tight `0xAABBGGRR` pixels (row length `w`) as an RGB PNG, cropped to
/// `crop` (x, y, w, h) when given.
pub fn save_png(path: &str, px: &[u32], w: usize, h: usize, crop: Option<(usize, usize, usize, usize)>) -> Result<(usize, usize), String> {
    let (cx, cy, cw, ch) = crop.unwrap_or((0, 0, w, h));
    if cw == 0 || ch == 0 || cx + cw > w || cy + ch > h {
        return Err(format!("crop {cx},{cy} {cw}x{ch} is outside the {w}x{h} screen"));
    }
    let mut rgb = Vec::with_capacity(cw * ch * 3);
    for y in cy..cy + ch {
        for &p in &px[y * w + cx..y * w + cx + cw] {
            rgb.extend_from_slice(&[p as u8, (p >> 8) as u8, (p >> 16) as u8]);
        }
    }
    write_png(std::path::Path::new(path), cw as u32, ch as u32, png::ColorType::Rgb, &rgb)
        .map_err(|e| format!("{path}: {e}"))?;
    Ok((cw, ch))
}
