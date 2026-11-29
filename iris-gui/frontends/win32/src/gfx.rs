//! Drawing: the Direct2D and DirectWrite factories, the colours that follow
//! the system's light or dark setting and its accent, the type ramp, and a
//! [`Canvas`] over one window's render target.
//!
//! Everything is laid out in device-independent pixels (96 to the inch); the
//! render target carries the window's DPI, so Direct2D does the scaling and
//! text stays sharp at any display scale.

use std::cell::RefCell;
use std::collections::HashMap;

use iris_gui_core::controller::icons::Icon;
use iris_gui_core::controller::profile::MachineIcon;
use windows::core::{w, Result, HSTRING, PCWSTR};
use windows::Win32::Foundation::{HWND, RECT};
use windows::Win32::Graphics::Direct2D::Common::{
    D2D1_ALPHA_MODE_IGNORE, D2D1_ALPHA_MODE_PREMULTIPLIED, D2D1_COLOR_F, D2D1_PIXEL_FORMAT, D2D_RECT_F, D2D_SIZE_U,
};
use windows::Win32::Graphics::Direct2D::{
    D2D1CreateFactory, ID2D1Bitmap, ID2D1Factory, ID2D1HwndRenderTarget, ID2D1SolidColorBrush, D2D1_ANTIALIAS_MODE_ALIASED,
    D2D1_ANTIALIAS_MODE_PER_PRIMITIVE, D2D1_BITMAP_INTERPOLATION_MODE_LINEAR, D2D1_BITMAP_INTERPOLATION_MODE_NEAREST_NEIGHBOR,
    D2D1_BITMAP_PROPERTIES, D2D1_DRAW_TEXT_OPTIONS_CLIP, D2D1_ELLIPSE, D2D1_FACTORY_TYPE_SINGLE_THREADED,
    D2D1_HWND_RENDER_TARGET_PROPERTIES, D2D1_OPACITY_MASK_CONTENT_GRAPHICS, D2D1_PRESENT_OPTIONS, D2D1_PRESENT_OPTIONS_IMMEDIATELY,
    D2D1_PRESENT_OPTIONS_NONE, D2D1_RENDER_TARGET_PROPERTIES, D2D1_RENDER_TARGET_TYPE, D2D1_RENDER_TARGET_TYPE_DEFAULT,
    D2D1_RENDER_TARGET_TYPE_HARDWARE, D2D1_RENDER_TARGET_TYPE_SOFTWARE, D2D1_ROUNDED_RECT,
};
use windows::Win32::Graphics::DirectWrite::{
    DWriteCreateFactory, IDWriteFactory, IDWriteTextFormat, IDWriteTextLayout, DWRITE_FACTORY_TYPE_SHARED,
    DWRITE_FONT_STRETCH_NORMAL, DWRITE_FONT_STYLE_NORMAL, DWRITE_FONT_WEIGHT, DWRITE_FONT_WEIGHT_NORMAL,
    DWRITE_FONT_WEIGHT_SEMI_BOLD, DWRITE_TEXT_ALIGNMENT_CENTER, DWRITE_TEXT_ALIGNMENT_LEADING, DWRITE_TEXT_ALIGNMENT_TRAILING,
    DWRITE_TEXT_METRICS, DWRITE_TRIMMING, DWRITE_TRIMMING_GRANULARITY_CHARACTER, DWRITE_WORD_WRAPPING_NO_WRAP,
    DWRITE_WORD_WRAPPING_WRAP,
};
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_B8G8R8A8_UNORM;
use windows::Win32::System::Registry::{RegGetValueW, HKEY_CURRENT_USER, RRF_RT_REG_DWORD};
use windows::Win32::UI::WindowsAndMessaging::GetClientRect;
use windows_numerics::Vector2;

/// A colour, straight alpha.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rgba(pub f32, pub f32, pub f32, pub f32);

impl Rgba {
    pub const fn hex(rgb: u32) -> Self {
        Rgba(((rgb >> 16) & 0xff) as f32 / 255.0, ((rgb >> 8) & 0xff) as f32 / 255.0, (rgb & 0xff) as f32 / 255.0, 1.0)
    }

    pub const fn a(self, alpha: f32) -> Self {
        Rgba(self.0, self.1, self.2, alpha)
    }

    /// As a GDI `COLORREF` (the native controls take those).
    pub fn colorref(self) -> u32 {
        let c = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u32;
        c(self.0) | (c(self.1) << 8) | (c(self.2) << 16)
    }

    /// This colour laid over `under`, as one opaque colour.
    pub fn over(self, under: Rgba) -> Rgba {
        let m = |a: f32, b: f32| a * self.3 + b * (1.0 - self.3);
        Rgba(m(self.0, under.0), m(self.1, under.1), m(self.2, under.2), 1.0)
    }

    fn d2d(self) -> D2D1_COLOR_F {
        D2D1_COLOR_F { r: self.0, g: self.1, b: self.2, a: self.3 }
    }
}

/// The colours of the current appearance. The names follow what each is for,
/// as the Windows 11 design language has them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Theme {
    pub dark: bool,
    /// The window behind everything.
    pub window: Rgba,
    /// The content area and cards laid on the window.
    pub layer: Rgba,
    pub card: Rgba,
    pub stroke: Rgba,
    pub text: Rgba,
    pub text2: Rgba,
    pub text_disabled: Rgba,
    /// Buttons and fields at rest, hovered and pressed.
    pub control: Rgba,
    pub control_hover: Rgba,
    pub control_press: Rgba,
    pub control_stroke: Rgba,
    /// A hovered or selected row, with nothing drawn at rest.
    pub subtle_hover: Rgba,
    pub subtle_press: Rgba,
    pub accent: Rgba,
    pub accent_hover: Rgba,
    pub on_accent: Rgba,
    pub good: Rgba,
    pub warn: Rgba,
    pub error: Rgba,
    /// A text field's own background.
    pub field: Rgba,
}

impl Theme {
    pub fn current() -> Theme {
        let dark = match forced_dark() {
            Some(d) => d,
            None => reg_dword(w!("Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize"), w!("AppsUseLightTheme")) == Some(0),
        };
        // The accent as the system stores it: 0xAABBGGRR.
        let accent = reg_dword(w!("Software\\Microsoft\\Windows\\DWM"), w!("AccentColor"))
            .map(|c| Rgba((c & 0xff) as f32 / 255.0, ((c >> 8) & 0xff) as f32 / 255.0, ((c >> 16) & 0xff) as f32 / 255.0, 1.0))
            .unwrap_or(Rgba::hex(0x0067c0));
        if dark {
            // On a dark ground the accent is drawn lighter, as the system's
            // own controls draw it.
            let light = Rgba(accent.0 + (1.0 - accent.0) * 0.45, accent.1 + (1.0 - accent.1) * 0.45, accent.2 + (1.0 - accent.2) * 0.45, 1.0);
            let white = Rgba::hex(0xffffff);
            Theme {
                dark,
                window: Rgba::hex(0x202020),
                layer: Rgba::hex(0x272727),
                card: Rgba::hex(0x2d2d2d),
                stroke: Rgba::hex(0x1d1d1d),
                text: white,
                text2: white.a(0.72),
                text_disabled: white.a(0.36),
                control: white.a(0.06),
                control_hover: white.a(0.09),
                control_press: white.a(0.04),
                control_stroke: white.a(0.10),
                subtle_hover: white.a(0.06),
                subtle_press: white.a(0.04),
                accent: light,
                accent_hover: light.a(0.9),
                on_accent: Rgba::hex(0x000000),
                good: Rgba::hex(0x6ccb5f),
                warn: Rgba::hex(0xfce100),
                error: Rgba::hex(0xff99a4),
                field: Rgba::hex(0x1e1e1e),
            }
        } else {
            let black = Rgba::hex(0x000000);
            Theme {
                dark,
                window: Rgba::hex(0xf3f3f3),
                layer: Rgba::hex(0xf9f9f9),
                card: Rgba::hex(0xffffff),
                stroke: Rgba::hex(0xe5e5e5),
                text: black.a(0.90),
                text2: black.a(0.62),
                text_disabled: black.a(0.36),
                control: Rgba::hex(0xffffff).a(0.70),
                control_hover: Rgba::hex(0xf9f9f9).a(0.50),
                control_press: Rgba::hex(0xf9f9f9).a(0.30),
                control_stroke: black.a(0.14),
                subtle_hover: black.a(0.04),
                subtle_press: black.a(0.03),
                accent,
                accent_hover: accent.a(0.9),
                on_accent: Rgba::hex(0xffffff),
                good: Rgba::hex(0x0f7b0f),
                warn: Rgba::hex(0x9d5d00),
                error: Rgba::hex(0xc42b1c),
                field: Rgba::hex(0xffffff),
            }
        }
    }
}

/// `IRIS_WIN32_THEME=light` or `dark` sets the appearance whatever Windows
/// says, so the other one can be looked at without changing the system's.
pub fn forced_dark() -> Option<bool> {
    match std::env::var("IRIS_WIN32_THEME").ok()?.as_str() {
        "light" => Some(false),
        "dark" => Some(true),
        _ => None,
    }
}

/// `IRIS_WIN32_RENDER=software` draws without the GPU, as a virtual machine
/// without 3D acceleration does: for measuring that case on a machine that
/// has one. Anything else lets Direct2D choose.
fn render_type() -> D2D1_RENDER_TARGET_TYPE {
    match std::env::var("IRIS_WIN32_RENDER").as_deref() {
        Ok("software") => D2D1_RENDER_TARGET_TYPE_SOFTWARE,
        _ => D2D1_RENDER_TARGET_TYPE_DEFAULT,
    }
}

/// How a frame is presented. Every window here is composed by the desktop
/// window manager, so presenting at once cannot tear; waiting for the
/// display's refresh instead holds the one UI thread for up to a refresh per
/// window drawn, and a virtual machine's refresh can be much slower than a
/// real one's. `IRIS_WIN32_PRESENT=vsync` waits, for comparison.
fn present_options() -> D2D1_PRESENT_OPTIONS {
    match std::env::var("IRIS_WIN32_PRESENT").as_deref() {
        Ok("vsync") => D2D1_PRESENT_OPTIONS_NONE,
        _ => D2D1_PRESENT_OPTIONS_IMMEDIATELY,
    }
}

fn reg_dword(key: PCWSTR, value: PCWSTR) -> Option<u32> {
    let mut data = 0u32;
    let mut size = std::mem::size_of::<u32>() as u32;
    let r = unsafe {
        RegGetValueW(HKEY_CURRENT_USER, key, value, RRF_RT_REG_DWORD, None, Some(&mut data as *mut u32 as *mut _), Some(&mut size))
    };
    r.is_ok().then_some(data)
}

/// The type ramp.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Font {
    Caption,
    Body,
    Strong,
    Subtitle,
    Title,
    Mono,
}

impl Font {
    pub fn size(self) -> f32 {
        match self {
            Font::Caption => 12.0,
            Font::Body | Font::Strong => 14.0,
            Font::Subtitle => 20.0,
            Font::Title => 28.0,
            Font::Mono => 13.0,
        }
    }

    fn weight(self) -> DWRITE_FONT_WEIGHT {
        match self {
            Font::Strong | Font::Subtitle | Font::Title => DWRITE_FONT_WEIGHT_SEMI_BOLD,
            _ => DWRITE_FONT_WEIGHT_NORMAL,
        }
    }

    fn family(self) -> PCWSTR {
        match self {
            Font::Mono => w!("Cascadia Mono"),
            Font::Subtitle | Font::Title => w!("Segoe UI Variable Display"),
            _ => w!("Segoe UI Variable Text"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Align {
    Start,
    Center,
    End,
}

/// An icon by its meaning, or a machine's picture: both are the shared SVG
/// line art, drawn in whatever colour the place wants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Art {
    Ui(Icon),
    Machine(MachineIcon),
}

impl Art {
    fn svg(self) -> &'static str {
        match self {
            Art::Ui(i) => i.svg(),
            Art::Machine(m) => m.svg(),
        }
    }
}

pub struct Gfx {
    pub d2d: ID2D1Factory,
    pub dw: IDWriteFactory,
    formats: RefCell<HashMap<(Font, bool), IDWriteTextFormat>>,
    /// Coverage masks of the art, by art and pixel size.
    masks: RefCell<HashMap<(Art, u32), std::rc::Rc<Vec<u8>>>>,
}

thread_local! {
    static GFX: Gfx = Gfx::new().expect("Direct2D and DirectWrite are part of Windows");
}

/// The UI thread's factories.
pub fn with<R>(f: impl FnOnce(&Gfx) -> R) -> R {
    GFX.with(f)
}

impl Gfx {
    fn new() -> Result<Gfx> {
        unsafe {
            Ok(Gfx {
                d2d: D2D1CreateFactory::<ID2D1Factory>(D2D1_FACTORY_TYPE_SINGLE_THREADED, None)?,
                dw: DWriteCreateFactory::<IDWriteFactory>(DWRITE_FACTORY_TYPE_SHARED)?,
                formats: RefCell::default(),
                masks: RefCell::default(),
            })
        }
    }

    fn format(&self, font: Font, wrap: bool) -> IDWriteTextFormat {
        if let Some(f) = self.formats.borrow().get(&(font, wrap)) {
            return f.clone();
        }
        let make = |family: PCWSTR| unsafe {
            self.dw.CreateTextFormat(family, None, font.weight(), DWRITE_FONT_STYLE_NORMAL, DWRITE_FONT_STRETCH_NORMAL, font.size(), w!(""))
        };
        // Windows 10 has no Segoe UI Variable or Cascadia; DirectWrite falls
        // back by itself for a family it does not know, but name the older
        // faces if creating the format fails outright.
        let f = make(font.family())
            .or_else(|_| make(if font == Font::Mono { w!("Consolas") } else { w!("Segoe UI") }))
            .expect("a text format");
        unsafe {
            let _ = f.SetWordWrapping(if wrap { DWRITE_WORD_WRAPPING_WRAP } else { DWRITE_WORD_WRAPPING_NO_WRAP });
            if !wrap {
                // One line that does not fit ends in an ellipsis.
                if let Ok(sign) = self.dw.CreateEllipsisTrimmingSign(&f) {
                    let trim = DWRITE_TRIMMING { granularity: DWRITE_TRIMMING_GRANULARITY_CHARACTER, delimiter: 0, delimiterCount: 0 };
                    let _ = f.SetTrimming(&trim, &sign);
                }
            }
        }
        self.formats.borrow_mut().insert((font, wrap), f.clone());
        f
    }

    /// A laid-out run of text no wider than `max_w`.
    pub fn layout(&self, text: &str, font: Font, wrap: bool, max_w: f32) -> Option<IDWriteTextLayout> {
        let wide: Vec<u16> = text.encode_utf16().collect();
        let format = self.format(font, wrap);
        unsafe { self.dw.CreateTextLayout(&wide, &format, max_w.max(1.0), 100_000.0).ok() }
    }

    /// The size `text` takes, wrapped to `max_w` when `wrap`.
    pub fn measure(&self, text: &str, font: Font, wrap: bool, max_w: f32) -> (f32, f32) {
        let Some(layout) = self.layout(text, font, wrap, if wrap { max_w } else { 100_000.0 }) else {
            return (0.0, font.size() * 1.4);
        };
        let mut m = DWRITE_TEXT_METRICS::default();
        unsafe {
            let _ = layout.GetMetrics(&mut m);
        }
        (m.widthIncludingTrailingWhitespace.ceil(), m.height.ceil())
    }

    /// The art's coverage at `px` pixels square: one byte a pixel.
    pub fn mask(&self, art: Art, px: u32) -> std::rc::Rc<Vec<u8>> {
        if let Some(m) = self.masks.borrow().get(&(art, px)) {
            return m.clone();
        }
        let mut out = vec![0u8; (px * px) as usize];
        if let (Ok(tree), Some(mut pixmap)) =
            (resvg::usvg::Tree::from_str(art.svg(), &resvg::usvg::Options::default()), resvg::tiny_skia::Pixmap::new(px, px))
        {
            let size = tree.size();
            let scale = px as f32 / size.width().max(size.height()).max(1.0);
            resvg::render(&tree, resvg::tiny_skia::Transform::from_scale(scale, scale), &mut pixmap.as_mut());
            for (o, p) in out.iter_mut().zip(pixmap.pixels()) {
                *o = p.alpha();
            }
        }
        let m = std::rc::Rc::new(out);
        self.masks.borrow_mut().insert((art, px), m.clone());
        m
    }
}

/// A rectangle in device-independent pixels.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Rect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl Rect {
    pub const fn new(x: f32, y: f32, w: f32, h: f32) -> Rect {
        Rect { x, y, w, h }
    }

    pub fn contains(&self, x: f32, y: f32) -> bool {
        x >= self.x && y >= self.y && x < self.x + self.w && y < self.y + self.h
    }

    pub fn inset(&self, d: f32) -> Rect {
        Rect { x: self.x + d, y: self.y + d, w: (self.w - 2.0 * d).max(0.0), h: (self.h - 2.0 * d).max(0.0) }
    }

    pub fn right(&self) -> f32 {
        self.x + self.w
    }

    pub fn bottom(&self) -> f32 {
        self.y + self.h
    }

    fn d2d(&self) -> D2D_RECT_F {
        D2D_RECT_F { left: self.x, top: self.y, right: self.x + self.w, bottom: self.y + self.h }
    }
}

/// One window's render target, with the bitmaps made for it.
pub struct Target {
    hwnd: HWND,
    rt: Option<ID2D1HwndRenderTarget>,
    brush: Option<ID2D1SolidColorBrush>,
    art: HashMap<(Art, u32), ID2D1Bitmap>,
    pub dpi: f32,
    /// Goes up each time the device's resources are thrown away, so whoever
    /// keeps a bitmap of this target's knows to make it again.
    pub generation: u32,
}

impl Target {
    pub fn new(hwnd: HWND, dpi: u32) -> Target {
        Target { hwnd, rt: None, brush: None, art: HashMap::new(), dpi: dpi as f32, generation: 0 }
    }

    /// Pixels to a device-independent pixel.
    pub fn scale(&self) -> f32 {
        self.dpi / 96.0
    }

    pub fn set_dpi(&mut self, dpi: u32) {
        if self.dpi != dpi as f32 {
            self.dpi = dpi as f32;
            self.discard();
        }
    }

    /// Forget the device's resources; the next draw makes them again.
    pub fn discard(&mut self) {
        self.rt = None;
        self.brush = None;
        self.art.clear();
        self.generation += 1;
    }

    fn props(&self) -> D2D1_RENDER_TARGET_PROPERTIES {
        D2D1_RENDER_TARGET_PROPERTIES {
            r#type: render_type(),
            pixelFormat: D2D1_PIXEL_FORMAT { format: DXGI_FORMAT_B8G8R8A8_UNORM, alphaMode: D2D1_ALPHA_MODE_IGNORE },
            dpiX: self.dpi,
            dpiY: self.dpi,
            ..Default::default()
        }
    }

    /// Whether the GPU draws for this target (`None` before it has a device).
    pub fn hardware(&self) -> Option<bool> {
        let rt = self.rt.as_ref()?;
        let props = D2D1_RENDER_TARGET_PROPERTIES { r#type: D2D1_RENDER_TARGET_TYPE_HARDWARE, ..self.props() };
        Some(unsafe { rt.IsSupported(&props) }.as_bool())
    }

    /// The device, made if there is none: for bitmaps kept between frames.
    pub fn device(&mut self) -> Option<ID2D1HwndRenderTarget> {
        self.ensure()
    }

    /// The client area in device-independent pixels.
    pub fn size(&self) -> (f32, f32) {
        let mut rc = RECT::default();
        unsafe {
            let _ = GetClientRect(self.hwnd, &mut rc);
        }
        (rc.right as f32 / self.scale(), rc.bottom as f32 / self.scale())
    }

    pub fn resized(&mut self) {
        let mut rc = RECT::default();
        unsafe {
            let _ = GetClientRect(self.hwnd, &mut rc);
            if let Some(rt) = &self.rt {
                let size = D2D_SIZE_U { width: rc.right.max(1) as u32, height: rc.bottom.max(1) as u32 };
                if rt.Resize(&size).is_err() {
                    self.discard();
                }
            }
        }
    }

    fn ensure(&mut self) -> Option<ID2D1HwndRenderTarget> {
        if self.rt.is_none() {
            let mut rc = RECT::default();
            unsafe {
                let _ = GetClientRect(self.hwnd, &mut rc);
            }
            let props = self.props();
            let hprops = D2D1_HWND_RENDER_TARGET_PROPERTIES {
                hwnd: self.hwnd,
                pixelSize: D2D_SIZE_U { width: rc.right.max(1) as u32, height: rc.bottom.max(1) as u32 },
                presentOptions: present_options(),
            };
            let rt = with(|g| unsafe { g.d2d.CreateHwndRenderTarget(&props, &hprops) }).ok()?;
            self.brush = unsafe { rt.CreateSolidColorBrush(&Rgba::hex(0).d2d(), None) }.ok();
            self.rt = Some(rt);
        }
        self.rt.clone()
    }

    /// Draw one frame. A lost device is made again on the next call.
    pub fn draw(&mut self, clear: Rgba, f: impl FnOnce(&mut Canvas)) {
        let Some(rt) = self.ensure() else { return };
        let Some(brush) = self.brush.clone() else { return };
        unsafe {
            rt.BeginDraw();
            rt.Clear(Some(&clear.d2d()));
        }
        let scale = self.scale();
        let mut canvas = Canvas { rt: rt.clone(), brush, art: &mut self.art, scale };
        f(&mut canvas);
        if unsafe { rt.EndDraw(None, None) }.is_err() {
            self.discard();
        }
    }
}

/// What a draw call paints with.
pub struct Canvas<'a> {
    rt: ID2D1HwndRenderTarget,
    brush: ID2D1SolidColorBrush,
    art: &'a mut HashMap<(Art, u32), ID2D1Bitmap>,
    scale: f32,
}

impl Canvas<'_> {
    fn color(&self, c: Rgba) -> &ID2D1SolidColorBrush {
        unsafe { self.brush.SetColor(&c.d2d()) };
        &self.brush
    }

    pub fn fill(&self, r: Rect, c: Rgba) {
        unsafe { self.rt.FillRectangle(&r.d2d(), self.color(c)) };
    }

    pub fn fill_round(&self, r: Rect, radius: f32, c: Rgba) {
        let rr = D2D1_ROUNDED_RECT { rect: r.d2d(), radiusX: radius, radiusY: radius };
        unsafe { self.rt.FillRoundedRectangle(&rr, self.color(c)) };
    }

    /// A one-pixel-wide outline just inside `r`.
    pub fn stroke_round(&self, r: Rect, radius: f32, c: Rgba, width: f32) {
        let rr = D2D1_ROUNDED_RECT { rect: r.inset(width / 2.0).d2d(), radiusX: radius, radiusY: radius };
        unsafe { self.rt.DrawRoundedRectangle(&rr, self.color(c), width, None) };
    }

    pub fn line(&self, a: (f32, f32), b: (f32, f32), c: Rgba, width: f32) {
        unsafe { self.rt.DrawLine(Vector2 { X: a.0, Y: a.1 }, Vector2 { X: b.0, Y: b.1 }, self.color(c), width, None) };
    }

    pub fn circle(&self, cx: f32, cy: f32, radius: f32, c: Rgba) {
        let e = D2D1_ELLIPSE { point: Vector2 { X: cx, Y: cy }, radiusX: radius, radiusY: radius };
        unsafe { self.rt.FillEllipse(&e, self.color(c)) };
    }

    pub fn ring(&self, cx: f32, cy: f32, radius: f32, c: Rgba, width: f32) {
        let e = D2D1_ELLIPSE { point: Vector2 { X: cx, Y: cy }, radiusX: radius, radiusY: radius };
        unsafe { self.rt.DrawEllipse(&e, self.color(c), width, None) };
    }

    /// Text inside `r`, centred vertically.
    pub fn text(&self, text: &str, r: Rect, font: Font, c: Rgba, align: Align, wrap: bool) {
        if text.is_empty() || r.w <= 0.0 {
            return;
        }
        let Some(layout) = with(|g| g.layout(text, font, wrap, r.w)) else { return };
        unsafe {
            let _ = layout.SetTextAlignment(match align {
                Align::Start => DWRITE_TEXT_ALIGNMENT_LEADING,
                Align::Center => DWRITE_TEXT_ALIGNMENT_CENTER,
                Align::End => DWRITE_TEXT_ALIGNMENT_TRAILING,
            });
            let mut m = DWRITE_TEXT_METRICS::default();
            let _ = layout.GetMetrics(&mut m);
            let y = if wrap { r.y } else { r.y + ((r.h - m.height) / 2.0).max(0.0) };
            self.rt.DrawTextLayout(Vector2 { X: r.x, Y: y.round() }, &layout, self.color(c), D2D1_DRAW_TEXT_OPTIONS_CLIP);
        }
    }

    /// The art, fitted in `r` and painted in `c`.
    pub fn art(&mut self, art: Art, r: Rect, c: Rgba) {
        let side = r.w.min(r.h);
        let px = (side * self.scale).round().max(1.0) as u32;
        if !self.art.contains_key(&(art, px)) {
            let mask = with(|g| g.mask(art, px));
            // Premultiplied white carrying the coverage: only its alpha is
            // used, as a mask for the brush.
            let mut bgra = Vec::with_capacity(mask.len() * 4);
            for a in mask.iter() {
                bgra.extend_from_slice(&[*a, *a, *a, *a]);
            }
            let props = D2D1_BITMAP_PROPERTIES {
                pixelFormat: D2D1_PIXEL_FORMAT { format: DXGI_FORMAT_B8G8R8A8_UNORM, alphaMode: D2D1_ALPHA_MODE_PREMULTIPLIED },
                dpiX: 96.0 * self.scale,
                dpiY: 96.0 * self.scale,
            };
            let size = D2D_SIZE_U { width: px, height: px };
            let Ok(bmp) = (unsafe { self.rt.CreateBitmap(size, Some(bgra.as_ptr() as *const _), px * 4, &props) }) else { return };
            self.art.insert((art, px), bmp);
        }
        let Some(bmp) = self.art.get(&(art, px)) else { return };
        let dest = Rect::new((r.x + (r.w - side) / 2.0).round(), (r.y + (r.h - side) / 2.0).round(), side, side);
        unsafe {
            self.brush.SetColor(&c.d2d());
            // An opacity mask is only defined without antialiasing.
            self.rt.SetAntialiasMode(D2D1_ANTIALIAS_MODE_ALIASED);
            self.rt.FillOpacityMask(bmp, &self.brush, D2D1_OPACITY_MASK_CONTENT_GRAPHICS, Some(&dest.d2d()), None);
            self.rt.SetAntialiasMode(D2D1_ANTIALIAS_MODE_PER_PRIMITIVE);
        }
    }

    /// A bitmap of this target's, stretched over `r`.
    pub fn bitmap(&self, bmp: &ID2D1Bitmap, r: Rect, nearest: bool, opacity: f32) {
        let mode = if nearest { D2D1_BITMAP_INTERPOLATION_MODE_NEAREST_NEIGHBOR } else { D2D1_BITMAP_INTERPOLATION_MODE_LINEAR };
        unsafe { self.rt.DrawBitmap(bmp, Some(&r.d2d()), opacity, mode, None) };
    }

    /// A bitmap for this target from BGRA pixels with no alpha.
    pub fn make_bitmap(&self, w: u32, h: u32, bgra: &[u8]) -> Option<ID2D1Bitmap> {
        make_bitmap(&self.rt, w, h, bgra)
    }

    pub fn clip(&self, r: Rect) {
        unsafe { self.rt.PushAxisAlignedClip(&r.d2d(), D2D1_ANTIALIAS_MODE_ALIASED) };
    }

    pub fn unclip(&self) {
        unsafe { self.rt.PopAxisAlignedClip() };
    }
}

pub fn make_bitmap(rt: &ID2D1HwndRenderTarget, w: u32, h: u32, bgra: &[u8]) -> Option<ID2D1Bitmap> {
    if w == 0 || h == 0 || bgra.len() < (w * h * 4) as usize {
        return None;
    }
    let props = D2D1_BITMAP_PROPERTIES {
        pixelFormat: D2D1_PIXEL_FORMAT { format: DXGI_FORMAT_B8G8R8A8_UNORM, alphaMode: D2D1_ALPHA_MODE_IGNORE },
        dpiX: 96.0,
        dpiY: 96.0,
    };
    unsafe { rt.CreateBitmap(D2D_SIZE_U { width: w, height: h }, Some(bgra.as_ptr() as *const _), w * 4, &props).ok() }
}

/// A wide, NUL-terminated copy of `s` for the Win32 calls that take one.
pub fn wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

pub fn hstring(s: &str) -> HSTRING {
    HSTRING::from(s)
}
