//! The screen a graphics board hands the display thread: a finished frame
//! and the copy of it screenshots, VNC and frame requests read.

/// Row stride of a new screen's buffers, in pixels, and the least a screen
/// ever has: every board's modes up to 2048 wide fit without a resize.
pub const FB_STRIDE: usize = 2048;
/// Rows of a new screen's buffers, and the least a screen ever has
/// (Newport and GR2 use the first 1024; IMPACT's 1600x1200 modes need more).
pub const FB_MAX_H: usize = 2048;
/// The widest and tallest frame a board may hand over. A board asking for
/// more is shown cut to this; it is also within every wgpu device's
/// guaranteed texture size.
pub const SCREEN_MAX: usize = 8192;

/// A board's composed frame. Every board composes its own picture into
/// `fb_rgb` (rows of [`stride`](Self::stride) words, `0xAABBGGRR` with R in
/// the low byte); the display thread shows it through the installed
/// renderer and copies it to `rgba` for the readers that ask.
///
/// The buffers start at `FB_STRIDE` x `FB_MAX_H` and follow the board: a
/// board reports the mode it composes with [`fit`](Self::fit), which grows
/// them when the mode does not fit. They never shrink, so a board switching
/// between modes does not reallocate each time.
pub struct Screen {
    /// Visible size of the frame in `fb_rgb`.
    pub width:  usize,
    pub height: usize,
    /// Row length of `fb_rgb`, `rgba` and `overlay`, in pixels.
    stride: usize,
    /// Rows the buffers hold.
    rows: usize,
    /// Bumped each time the buffers are reallocated, so a renderer or
    /// reader holding textures or copies of the old layout remakes them.
    layout: u64,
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
    /// The head's overlay (introspection drawn over the picture), rows of
    /// `stride`, 0xAABBGGRR with alpha: transparent where nothing is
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
            stride: FB_STRIDE,
            rows: FB_MAX_H,
            layout: 0,
            fb_rgb: vec![0u32; FB_STRIDE * FB_MAX_H],
            rgba: vec![0u32; FB_STRIDE * FB_MAX_H],
            status_bar_only: false,
            frame_seq: 0,
            overlay: Vec::new(),
            overlay_on: false,
        }
    }

    /// Row length of the buffers, in pixels.
    pub fn stride(&self) -> usize { self.stride }

    /// Rows the buffers hold.
    pub fn rows(&self) -> usize { self.rows }

    /// Changes each time the buffers are reallocated.
    pub fn layout(&self) -> u64 { self.layout }

    /// The board is about to compose a `width` x `height` frame: make the
    /// buffers hold it, and return the size that fits (at most `SCREEN_MAX`
    /// per axis). Growing reallocates every buffer, leaving them black, and
    /// returns true in `.2`; a frame that fits costs nothing.
    pub fn fit(&mut self, width: usize, height: usize) -> (usize, usize, bool) {
        let (w, h) = (width.min(SCREEN_MAX), height.min(SCREEN_MAX));
        if w <= self.stride && h <= self.rows {
            return (w, h, false);
        }
        // Whole cache lines per row, and never narrower than before, so a
        // board going back and forth between two modes settles at once.
        self.stride = self.stride.max(w.next_multiple_of(16));
        self.rows = self.rows.max(h);
        let len = self.stride * self.rows;
        self.fb_rgb = vec![0u32; len];
        self.rgba = vec![0u32; len];
        if !self.overlay.is_empty() {
            self.overlay = vec![0u32; len];
        }
        self.layout += 1;
        (w, h, true)
    }

    /// [`fit`](Self::fit) and take the size as the visible frame.
    pub fn set_size(&mut self, width: usize, height: usize) -> bool {
        let (w, h, grew) = self.fit(width, height);
        self.width = w;
        self.height = h;
        grew
    }

    /// The overlay to blend over this frame, when the head drew one.
    pub fn overlay(&self) -> Option<&[u32]> {
        (self.overlay_on && !self.overlay.is_empty()).then_some(&self.overlay[..])
    }

    /// The overlay buffer for a head to draw into, made on first use.
    pub fn overlay_buffer(&mut self) -> &mut Vec<u32> {
        if self.overlay.is_empty() {
            self.overlay = vec![0u32; self.stride * self.rows];
        }
        &mut self.overlay
    }
}

/// Blend `overlay` (0xAABBGGRR, source alpha) over `frame` into `out`,
/// `width` x `height` of rows of `stride`, as the windows blend the
/// overlay texture. For front ends that compose on the CPU.
pub fn blend_overlay(frame: &[u32], overlay: &[u32], stride: usize, width: usize, height: usize, out: &mut [u32]) {
    for y in 0..height {
        let row = y * stride..y * stride + width;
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

/// Save the composited rgba buffer (rows of `stride`) as a PNG file.
/// `rgba` uses 0xFFBBGGRR (GL-native); swap R↔B when writing PNG.
pub fn save_screenshot(path: &str, rgba: &[u32], stride: usize, width: usize, height: usize) -> Result<(), String> {
    let mut rows: Vec<u8> = Vec::with_capacity(height * width * 3);
    for y in 0..height {
        for x in 0..width {
            let px = rgba[y * stride + x];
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A mode that fits costs nothing; a larger one grows the buffers, which
    /// then stay: a board going back to a smaller mode does not reallocate.
    #[test]
    fn a_screen_grows_to_its_board_and_stays() {
        let mut s = Screen::new();
        assert_eq!((s.stride(), s.rows(), s.layout()), (FB_STRIDE, FB_MAX_H, 0));
        assert!(!s.set_size(1280, 1024));
        assert_eq!((s.width, s.height, s.layout()), (1280, 1024, 0));

        assert!(s.set_size(2560, 1440));
        assert_eq!((s.width, s.height), (2560, 1440));
        assert!(s.stride() >= 2560 && s.rows() == FB_MAX_H);
        assert_eq!(s.fb_rgb.len(), s.stride() * s.rows());
        assert_eq!(s.rgba.len(), s.fb_rgb.len());
        assert_eq!(s.layout(), 1);

        let stride = s.stride();
        assert!(!s.set_size(1920, 1200), "a smaller mode keeps the buffers");
        assert_eq!((s.stride(), s.layout()), (stride, 1));

        // Taller as well: the rows grow, the stride stays.
        assert!(s.set_size(1600, 2400));
        assert_eq!((s.stride(), s.rows(), s.layout()), (stride, 2400, 2));
    }

    /// An overlay already drawn into grows with the frame; one never used
    /// stays empty.
    #[test]
    fn the_overlay_follows_the_screen_once_made() {
        let mut s = Screen::new();
        s.set_size(4000, 100);
        assert!(s.overlay.is_empty());
        assert_eq!(s.overlay_buffer().len(), s.stride() * s.rows());
        s.set_size(5000, 100);
        assert_eq!(s.overlay.len(), s.stride() * s.rows());
    }

    /// A board asking for more than any screen holds is shown cut.
    #[test]
    fn a_screen_stops_at_the_largest_frame() {
        let mut s = Screen::new();
        s.set_size(SCREEN_MAX + 100, 50);
        assert_eq!((s.width, s.height), (SCREEN_MAX, 50));
        assert_eq!(s.stride(), SCREEN_MAX);
    }

    /// The overlay blend and the screenshot read rows of the stride given.
    #[test]
    fn helpers_read_rows_of_the_stride_given() {
        let (stride, w, h) = (8, 3, 2);
        let frame: Vec<u32> = (0..stride * h).map(|i| 0xFF00_0000 | i as u32).collect();
        let mut overlay = vec![0u32; stride * h];
        overlay[stride + 2] = 0xFF12_3456;
        let mut out = vec![0u32; stride * h];
        blend_overlay(&frame, &overlay, stride, w, h, &mut out);
        assert_eq!(out[1], frame[1]);
        assert_eq!(out[stride + 1], frame[stride + 1]);
        assert_eq!(out[stride + 2], 0xFF12_3456);
        assert_eq!(out[3], 0, "past the width is not written");
    }
}
