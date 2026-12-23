//! The shell's widgets: a small tree of [`Node`]s that a [`Surface`] (one
//! child window) lays out, draws with Direct2D and turns the mouse and
//! keyboard into [`Val`]s for.
//!
//! A view never changes a widget: on every refresh it builds the whole tree
//! again from what the controllers say, and the surface redraws only when the
//! tree differs from the last one. What must survive a rebuild (the text
//! being typed, the scroll position, the keyboard focus) is kept by the
//! surface, by the node's id. Those ids are the controllers' widget ids.
//!
//! Text entry is a real Windows edit control placed over the drawn field, so
//! the caret, selection, the input method and the clipboard are the system's.

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::PathBuf;
use std::rc::Rc;

use windows::core::{w, PCWSTR};
use windows::Win32::Foundation::{COLORREF, HWND, LPARAM, LRESULT, POINT, RECT, WPARAM};
use windows::Win32::Graphics::Direct2D::ID2D1Bitmap;
use windows::Win32::Graphics::Gdi::{
    BeginPaint, ClientToScreen, CreateFontW, CreateSolidBrush, DeleteObject, EndPaint, InvalidateRect, SetBkColor, SetTextColor,
    CLEARTYPE_QUALITY, DEFAULT_CHARSET, FF_DONTCARE, HBRUSH, HDC, HFONT, OUT_DEFAULT_PRECIS, PAINTSTRUCT,
};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::Controls::{
    SetWindowTheme, NMHDR, NMTTDISPINFOW, TOOLTIPS_CLASSW, TTF_IDISHWND, TTF_SUBCLASS, TTM_ADDTOOLW, TTM_POP, TTM_SETMAXTIPWIDTH,
    TTN_GETDISPINFOW, TTS_ALWAYSTIP, TTS_NOPREFIX, TTTOOLINFOW, WM_MOUSELEAVE,
};
use windows::Win32::UI::HiDpi::GetDpiForWindow;
use windows::Win32::UI::Input::KeyboardAndMouse::{
    GetFocus, GetKeyState, ReleaseCapture, SetCapture, SetFocus, TrackMouseEvent, TME_LEAVE, TRACKMOUSEEVENT, VK_DOWN, VK_END,
    VK_ESCAPE, VK_HOME, VK_LEFT, VK_NEXT, VK_PRIOR, VK_RETURN, VK_RIGHT, VK_SHIFT, VK_SPACE, VK_TAB, VK_UP,
};
use windows::Win32::UI::Shell::{DefSubclassProc, SetWindowSubclass};
use windows::Win32::UI::WindowsAndMessaging::*;

use crate::gfx::{self, Align, Art, Canvas, Font, Rect, Rgba, Target, Theme};

/// What a widget reports.
#[derive(Debug, Clone, PartialEq)]
pub enum Val {
    Click,
    Double,
    /// The secondary button, for a context menu.
    Context,
    Bool(bool),
    Index(usize),
    /// A text field's committed text (Enter, Tab or a click elsewhere).
    Text(String),
    /// A `live` text field's text as it is typed.
    Typing(String),
    /// Enter in a one-line field, after its `Text`.
    Submit,
    /// Esc in a field.
    Cancel,
    Number(f64),
}

/// Where a surface sends what its widgets report: the node's id and the value.
pub type Handler = Rc<dyn Fn(&str, Val)>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tone {
    Text,
    Dim,
    Accent,
    Good,
    Warn,
    Error,
    OnAccent,
    /// White whatever the theme (over the guest's screen).
    White,
}

impl Tone {
    pub fn color(self, t: &Theme) -> Rgba {
        match self {
            Tone::Text => t.text,
            Tone::Dim => t.text2,
            Tone::Accent => t.accent,
            Tone::Good => t.good,
            Tone::Warn => t.warn,
            Tone::Error => t.error,
            Tone::OnAccent => t.on_accent,
            Tone::White => Rgba::hex(0xffffff),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Look {
    Standard,
    /// The one suggested action.
    Accent,
    /// Nothing drawn until the pointer is over it (toolbars, rows).
    Subtle,
    Danger,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fill {
    None,
    Window,
    Layer,
    Card,
    /// The guest's screen: dark in both appearances.
    Screen,
    /// A row that shows the pointer and the selection.
    Row,
}

#[derive(Debug, Clone)]
pub enum Picture {
    /// A PNG on disk, read again when its modification time changes.
    File(PathBuf, u64),
    /// Straight RGBA pixels; `seq` says when they change.
    Rgba { seq: u64, w: u32, h: u32, data: Rc<Vec<u8>> },
}

impl PartialEq for Picture {
    fn eq(&self, o: &Self) -> bool {
        match (self, o) {
            (Picture::File(a, m), Picture::File(b, n)) => a == b && m == n,
            (Picture::Rgba { seq: a, w, h, .. }, Picture::Rgba { seq: b, w: w2, h: h2, .. }) => a == b && w == w2 && h == h2,
            _ => false,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Kind {
    Col,
    Row,
    /// Children on top of each other, each centred unless it grows.
    Overlay,
    /// A column with a background; reports clicks when it has an id.
    Pane { fill: Fill, radius: f32, border: bool, selected: bool },
    Label { text: String, font: Font, tone: Tone, wrap: bool, align: Align },
    Button { text: String, art: Option<Art>, look: Look, drop: bool, ink: Tone },
    Toggle(bool),
    Check { on: bool, text: String },
    /// A drop-down: the items (`true` for a group heading, which cannot be
    /// chosen) and the chosen one, counting the items that can be.
    Choice { items: Vec<(String, bool)>, selected: usize },
    /// A slider over `stops` positions; reports the position when released.
    Slider { at: usize, stops: usize },
    Edit { text: String, hint: String, lines: u32, mono: bool, password: bool, readonly: bool, live: bool },
    Sep,
    Space,
    Art { art: Art, size: f32, tone: Tone },
    Image { src: Picture, radius: f32 },
    Progress(Option<f32>),
    Dot(Tone),
    /// A child window of the surface's, placed by the layout.
    Native(isize),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Node {
    pub id: String,
    pub kind: Kind,
    pub kids: Vec<Node>,
    pub grow: f32,
    pub w: Option<f32>,
    pub h: Option<f32>,
    pub max_w: Option<f32>,
    /// Left, top, right, bottom.
    pub pad: [f32; 4],
    pub gap: f32,
    /// How children sit across the container's direction.
    pub align: Align,
    pub tip: String,
    /// Why it cannot be used, when it cannot.
    pub off: Option<String>,
    /// What pressing and holding it reports a click on, in its own click's place.
    pub held: Option<&'static str>,
    /// In a row: as tall as the row.
    pub stretch: bool,
}

impl Node {
    pub fn new(kind: Kind) -> Node {
        let align = if matches!(kind, Kind::Row) { Align::Center } else { Align::Start };
        Node { id: String::new(), kind, kids: Vec::new(), grow: 0.0, w: None, h: None, max_w: None, pad: [0.0; 4], gap: 0.0, align, tip: String::new(), off: None, held: None, stretch: false }
    }

    pub fn id(mut self, id: impl Into<String>) -> Node {
        self.id = id.into();
        self
    }
    pub fn kids(mut self, kids: Vec<Node>) -> Node {
        self.kids = kids;
        self
    }
    pub fn held(mut self, id: Option<&'static str>) -> Node {
        self.held = id;
        self
    }
    pub fn grow(mut self) -> Node {
        self.grow = 1.0;
        self
    }
    pub fn w(mut self, w: f32) -> Node {
        self.w = Some(w);
        self
    }
    pub fn h(mut self, h: f32) -> Node {
        self.h = Some(h);
        self
    }
    pub fn max_w(mut self, w: f32) -> Node {
        self.max_w = Some(w);
        self
    }
    pub fn pad(mut self, all: f32) -> Node {
        self.pad = [all; 4];
        self
    }
    pub fn pad4(mut self, l: f32, t: f32, r: f32, b: f32) -> Node {
        self.pad = [l, t, r, b];
        self
    }
    pub fn gap(mut self, gap: f32) -> Node {
        self.gap = gap;
        self
    }
    pub fn align(mut self, a: Align) -> Node {
        self.align = a;
        self
    }
    pub fn tip(mut self, tip: impl Into<String>) -> Node {
        self.tip = tip.into();
        self
    }
    pub fn stretch(mut self) -> Node {
        self.stretch = true;
        self
    }
    /// Disabled, with the reason as its tooltip, when `reason` is one.
    pub fn off(mut self, reason: Option<&str>) -> Node {
        self.off = reason.map(str::to_string);
        self
    }
    pub fn enabled(self, e: &iris_gui_core::controller::Enabled) -> Node {
        self.off(e.reason())
    }
}

pub fn col(kids: Vec<Node>) -> Node {
    Node::new(Kind::Col).kids(kids)
}
pub fn row(kids: Vec<Node>) -> Node {
    Node::new(Kind::Row).kids(kids)
}
pub fn overlay(kids: Vec<Node>) -> Node {
    Node::new(Kind::Overlay).kids(kids)
}
pub fn pane(fill: Fill, kids: Vec<Node>) -> Node {
    Node::new(Kind::Pane { fill, radius: 0.0, border: false, selected: false }).kids(kids)
}
/// A rounded, bordered card.
pub fn card(kids: Vec<Node>) -> Node {
    Node::new(Kind::Pane { fill: Fill::Card, radius: 6.0, border: true, selected: false }).kids(kids).pad(12.0)
}
/// A row of a list: shows the pointer and whether it is the selected one.
pub fn list_row(id: impl Into<String>, selected: bool, kids: Vec<Node>) -> Node {
    Node::new(Kind::Pane { fill: Fill::Row, radius: 4.0, border: false, selected }).kids(kids).id(id)
}
pub fn text(font: Font, tone: Tone, s: impl Into<String>) -> Node {
    Node::new(Kind::Label { text: s.into(), font, tone, wrap: false, align: Align::Start })
}
pub fn label(s: impl Into<String>) -> Node {
    text(Font::Body, Tone::Text, s)
}
pub fn dim(s: impl Into<String>) -> Node {
    text(Font::Caption, Tone::Dim, s)
}
/// Text that wraps to the width it is given.
pub fn para(font: Font, tone: Tone, s: impl Into<String>) -> Node {
    Node::new(Kind::Label { text: s.into(), font, tone, wrap: true, align: Align::Start })
}
pub fn button(id: impl Into<String>, s: impl Into<String>) -> Node {
    Node::new(Kind::Button { text: s.into(), art: None, look: Look::Standard, drop: false, ink: Tone::Text }).id(id)
}
pub fn accent_button(id: impl Into<String>, s: impl Into<String>) -> Node {
    Node::new(Kind::Button { text: s.into(), art: None, look: Look::Accent, drop: false, ink: Tone::Text }).id(id)
}
/// An icon alone; its tooltip says what it is.
pub fn icon_button(id: impl Into<String>, art: Art, tip: impl Into<String>) -> Node {
    Node::new(Kind::Button { text: String::new(), art: Some(art), look: Look::Subtle, drop: false, ink: Tone::Text }).id(id).tip(tip)
}
pub fn art_button(id: impl Into<String>, art: Art, s: impl Into<String>) -> Node {
    Node::new(Kind::Button { text: s.into(), art: Some(art), look: Look::Standard, drop: false, ink: Tone::Text }).id(id)
}
pub fn toggle(id: impl Into<String>, on: bool) -> Node {
    Node::new(Kind::Toggle(on)).id(id)
}
pub fn check(id: impl Into<String>, on: bool, s: impl Into<String>) -> Node {
    Node::new(Kind::Check { on, text: s.into() }).id(id)
}
pub fn choice(id: impl Into<String>, options: &[String], selected: usize) -> Node {
    Node::new(Kind::Choice { items: options.iter().map(|o| (o.clone(), false)).collect(), selected }).id(id)
}
pub fn edit(id: impl Into<String>, s: impl Into<String>) -> Node {
    Node::new(Kind::Edit { text: s.into(), hint: String::new(), lines: 1, mono: false, password: false, readonly: false, live: false }).id(id)
}
/// A box of text with its own scroll bar.
pub fn text_box(id: impl Into<String>, s: impl Into<String>, readonly: bool) -> Node {
    Node::new(Kind::Edit { text: s.into(), hint: String::new(), lines: 8, mono: true, password: false, readonly, live: false }).id(id)
}
pub fn sep() -> Node {
    Node::new(Kind::Sep)
}
pub fn space(w: f32, h: f32) -> Node {
    Node::new(Kind::Space).w(w).h(h)
}
/// The flexible space that pushes what follows to the far end.
pub fn spring() -> Node {
    Node::new(Kind::Space).grow()
}
pub fn art(a: Art, size: f32, tone: Tone) -> Node {
    Node::new(Kind::Art { art: a, size, tone })
}
pub fn image(src: Picture, w: f32, h: f32) -> Node {
    Node::new(Kind::Image { src, radius: 4.0 }).w(w).h(h)
}
pub fn progress(fraction: Option<f32>) -> Node {
    Node::new(Kind::Progress(fraction))
}

impl Node {
    /// A button's icon and text in this tone (a status light's colour).
    pub fn ink(mut self, tone: Tone) -> Node {
        if let Kind::Button { ink, .. } = &mut self.kind {
            *ink = tone;
        }
        self
    }
    /// A button drawn in this look.
    pub fn look(mut self, l: Look) -> Node {
        if let Kind::Button { look, .. } = &mut self.kind {
            *look = l;
        }
        self
    }
    /// A button with the mark that says it opens a menu.
    pub fn drop(mut self) -> Node {
        if let Kind::Button { drop, .. } = &mut self.kind {
            *drop = true;
        }
        self
    }
    pub fn hint(mut self, h: impl Into<String>) -> Node {
        if let Kind::Edit { hint, .. } = &mut self.kind {
            *hint = h.into();
        }
        self
    }
    /// A field that reports its text as it is typed.
    pub fn live(mut self) -> Node {
        if let Kind::Edit { live, .. } = &mut self.kind {
            *live = true;
        }
        self
    }
    pub fn lines(mut self, n: u32) -> Node {
        if let Kind::Edit { lines, .. } = &mut self.kind {
            *lines = n;
        }
        self
    }
    pub fn centered(mut self) -> Node {
        if let Kind::Label { align, .. } = &mut self.kind {
            *align = Align::Center;
        }
        self
    }
    pub fn selected(mut self, on: bool) -> Node {
        if let Kind::Pane { selected, .. } = &mut self.kind {
            *selected = on;
        }
        self
    }

    fn container(&self) -> bool {
        matches!(self.kind, Kind::Col | Kind::Row | Kind::Overlay | Kind::Pane { .. })
    }

    /// Takes the whole width of a column.
    fn fills(&self) -> bool {
        self.w.is_none()
            && (self.container()
                || self.grow > 0.0
                || matches!(self.kind, Kind::Sep | Kind::Progress(_) | Kind::Native(_))
                || matches!(self.kind, Kind::Label { wrap: true, .. })
                || matches!(self.kind, Kind::Edit { lines, .. } if lines > 1))
    }

    fn interactive(&self) -> bool {
        match self.kind {
            Kind::Button { .. } | Kind::Toggle(_) | Kind::Check { .. } | Kind::Choice { .. } | Kind::Slider { .. } => true,
            Kind::Pane { .. } => !self.id.is_empty(),
            _ => false,
        }
    }

    fn hover_tip(&self) -> &str {
        match &self.off {
            Some(r) if !r.is_empty() => r,
            _ => &self.tip,
        }
    }
}

const BUTTON_H: f32 = 32.0;

fn measure(n: &Node, avail: f32) -> (f32, f32) {
    let pad_w = n.pad[0] + n.pad[2];
    let pad_h = n.pad[1] + n.pad[3];
    let inner = (n.w.unwrap_or(avail).min(n.max_w.unwrap_or(f32::MAX)) - pad_w).max(0.0);
    let (cw, ch) = match &n.kind {
        Kind::Col | Kind::Pane { .. } => {
            let mut w = 0f32;
            let mut h = 0f32;
            for (i, k) in n.kids.iter().enumerate() {
                let (kw, kh) = measure(k, inner);
                w = w.max(kw);
                h += kh + if i > 0 { n.gap } else { 0.0 };
            }
            (w, h)
        }
        Kind::Row => {
            let (sizes, _) = row_sizes(n, inner);
            let w: f32 = sizes.iter().map(|s| s.0).sum::<f32>() + n.gap * n.kids.len().saturating_sub(1) as f32;
            (w, sizes.iter().map(|s| s.1).fold(0.0, f32::max))
        }
        Kind::Overlay => n.kids.iter().map(|k| measure(k, inner)).fold((0.0f32, 0.0f32), |a, b| (a.0.max(b.0), a.1.max(b.1))),
        Kind::Label { text, font, wrap, .. } => gfx::with(|g| g.measure(text, *font, *wrap, inner)),
        Kind::Button { text, art, drop, .. } => {
            let mut w = if text.is_empty() { 0.0 } else { gfx::with(|g| g.measure(text, Font::Body, false, 0.0)).0 + 24.0 };
            if art.is_some() {
                w += if text.is_empty() { 36.0 } else { 22.0 };
            }
            if *drop {
                w += 16.0;
            }
            (w.max(36.0), BUTTON_H)
        }
        Kind::Toggle(_) => (40.0, 20.0),
        Kind::Check { text, .. } => (28.0 + gfx::with(|g| g.measure(text, Font::Body, false, 0.0)).0, 24.0),
        Kind::Choice { items, .. } => {
            let widest = items.iter().map(|(s, _)| gfx::with(|g| g.measure(s, Font::Body, false, 0.0)).0).fold(0.0, f32::max);
            ((widest + 46.0).clamp(120.0, 360.0), BUTTON_H)
        }
        Kind::Slider { .. } => (220.0, BUTTON_H),
        Kind::Edit { lines, .. } => (260.0, if *lines > 1 { *lines as f32 * 18.0 + 14.0 } else { BUTTON_H }),
        Kind::Sep => (1.0, 1.0),
        Kind::Space => (0.0, 0.0),
        Kind::Art { size, .. } => (*size, *size),
        Kind::Image { .. } => (0.0, 0.0),
        Kind::Progress(_) => (160.0, 4.0),
        Kind::Dot(_) => (8.0, 8.0),
        Kind::Native(_) => (0.0, 0.0),
    };
    let mut w = n.w.unwrap_or(cw + pad_w);
    if let Some(m) = n.max_w {
        w = w.min(m);
    }
    (w, n.h.unwrap_or(ch + pad_h))
}

/// A row's children's sizes within `inner`, and the width left over for the
/// ones that grow (already shared out among them).
fn row_sizes(n: &Node, inner: f32) -> (Vec<(f32, f32)>, f32) {
    let gaps = n.gap * n.kids.len().saturating_sub(1) as f32;
    let mut sizes = vec![(0.0, 0.0); n.kids.len()];
    let mut fixed = 0f32;
    let mut grow = 0f32;
    for (i, k) in n.kids.iter().enumerate() {
        if k.grow > 0.0 {
            grow += k.grow;
        } else {
            sizes[i] = measure(k, (inner - fixed).max(0.0));
            fixed += sizes[i].0;
        }
    }
    let left = (inner - fixed - gaps).max(0.0);
    for (i, k) in n.kids.iter().enumerate() {
        if k.grow > 0.0 {
            let w = left * k.grow / grow;
            let (_, h) = measure(k, w);
            sizes[i] = (w, h);
        }
    }
    (sizes, left)
}

/// Lay `n` out in `r`, appending every node's rectangle in tree order.
fn arrange(n: &Node, r: Rect, out: &mut Vec<Rect>) {
    out.push(r);
    let inner = Rect::new(r.x + n.pad[0], r.y + n.pad[1], (r.w - n.pad[0] - n.pad[2]).max(0.0), (r.h - n.pad[1] - n.pad[3]).max(0.0));
    match &n.kind {
        Kind::Col | Kind::Pane { .. } => {
            let sizes: Vec<(f32, f32)> = n.kids.iter().map(|k| measure(k, inner.w)).collect();
            let used: f32 = sizes.iter().map(|s| s.1).sum::<f32>() + n.gap * n.kids.len().saturating_sub(1) as f32;
            let grow: f32 = n.kids.iter().map(|k| k.grow).sum();
            let left = (inner.h - used).max(0.0);
            let mut y = inner.y;
            for (k, (kw, kh)) in n.kids.iter().zip(sizes) {
                let h = kh + if k.grow > 0.0 && !k.kind_is_row_grower() { left * k.grow / grow } else { 0.0 };
                let w = if k.fills() { inner.w.min(k.max_w.unwrap_or(f32::MAX)) } else { kw.min(inner.w) };
                let x = match n.align {
                    Align::Start => inner.x,
                    Align::Center => inner.x + (inner.w - w) / 2.0,
                    Align::End => inner.x + inner.w - w,
                };
                arrange(k, Rect::new(x.round(), y.round(), w, h), out);
                y += h + n.gap;
            }
        }
        Kind::Row => {
            let (sizes, _) = row_sizes(n, inner.w);
            let mut x = inner.x;
            for (k, (kw, kh)) in n.kids.iter().zip(sizes) {
                let h = if k.stretch || matches!(k.kind, Kind::Sep) { inner.h } else { kh.min(inner.h.max(kh)) };
                let y = match n.align {
                    _ if k.stretch => inner.y,
                    Align::Start => inner.y,
                    Align::Center => inner.y + (inner.h - h) / 2.0,
                    Align::End => inner.y + inner.h - h,
                };
                arrange(k, Rect::new(x.round(), y.round(), kw, h), out);
                x += kw + n.gap;
            }
        }
        Kind::Overlay => {
            for k in &n.kids {
                if k.grow > 0.0 {
                    arrange(k, inner, out);
                } else {
                    let (kw, kh) = measure(k, inner.w);
                    let (kw, kh) = (kw.min(inner.w), kh.min(inner.h));
                    arrange(k, Rect::new((inner.x + (inner.w - kw) / 2.0).round(), (inner.y + (inner.h - kh) / 2.0).round(), kw, kh), out);
                }
            }
        }
        _ => {}
    }
}

impl Node {
    /// A flexible space in a column grows; so does everything else that asks.
    fn kind_is_row_grower(&self) -> bool {
        false
    }
}

struct EditBox {
    hwnd: HWND,
    /// The text the tree last asked for.
    model: String,
    live: bool,
    lines: u32,
    seen: bool,
}

struct State {
    hwnd: HWND,
    target: Target,
    bg: Fill,
    handler: Handler,
    root: Option<Node>,
    rects: Vec<Rect>,
    content_h: f32,
    scroll: f32,
    hover: Option<usize>,
    press: Option<usize>,
    focus: String,
    focus_ring: bool,
    /// A slider being dragged: its id and where the knob is.
    drag: Option<(String, usize)>,
    /// Dragging the scroll bar's thumb: the offset inside it.
    thumb_drag: Option<f32>,
    tracking: bool,
    edits: HashMap<String, EditBox>,
    /// While the surface writes an edit's text itself.
    writing: bool,
    font: HFONT,
    mono: HFONT,
    field_brush: HBRUSH,
    theme: Theme,
    tooltip: HWND,
    tip_text: Vec<u16>,
    pictures: HashMap<String, (Picture, Option<ID2D1Bitmap>)>,
    /// No scrolling of its own: the content is cut off at the bottom.
    fixed: bool,
}

/// A widget with a `held` action is pressed.
const TIMER_HOLD: usize = 1;

/// What a message leaves to do once the state is no longer borrowed.
enum After {
    Emit(String, Val),
    Choose { id: String, items: Vec<(String, bool)>, selected: usize, at: Rect },
}

/// One child window that shows a tree of widgets.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Surface {
    pub hwnd: HWND,
}

const CLASS: PCWSTR = w!("IrisSurface");

thread_local! {
    static THEME: std::cell::Cell<Option<Theme>> = const { std::cell::Cell::new(None) };
    static SURFACES: RefCell<Vec<HWND>> = const { RefCell::new(Vec::new()) };
}

/// The colours in use.
pub fn theme() -> Theme {
    THEME.with(|t| match t.get() {
        Some(th) => th,
        None => {
            let th = Theme::current();
            t.set(Some(th));
            th
        }
    })
}

/// The system's appearance changed: read it again and redraw everything.
/// `true` when the colours did change.
pub fn theme_changed() -> bool {
    let new = Theme::current();
    if THEME.with(|t| t.replace(Some(new))) == Some(new) {
        return false;
    }
    let all = SURFACES.with(|s| s.borrow().clone());
    for hwnd in all {
        if let Some(cell) = state_of(hwnd) {
            if let Ok(mut s) = cell.try_borrow_mut() {
                s.set_theme(new);
            }
        }
        unsafe {
            let _ = InvalidateRect(Some(hwnd), None, false);
        }
    }
    true
}

pub fn register() {
    unsafe {
        let wc = WNDCLASSEXW {
            cbSize: std::mem::size_of::<WNDCLASSEXW>() as u32,
            style: CS_DBLCLKS,
            lpfnWndProc: Some(wndproc),
            hInstance: GetModuleHandleW(None).unwrap_or_default().into(),
            hCursor: LoadCursorW(None, IDC_ARROW).unwrap_or_default(),
            lpszClassName: CLASS,
            ..Default::default()
        };
        RegisterClassExW(&wc);
    }
}

fn state_of(hwnd: HWND) -> Option<&'static RefCell<State>> {
    let p = unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) } as *const RefCell<State>;
    // The box lives until WM_NCDESTROY, on this thread only.
    unsafe { p.as_ref() }
}

impl Surface {
    pub fn new(parent: HWND, bg: Fill, handler: Handler) -> Surface {
        let hwnd = unsafe {
            CreateWindowExW(
                WS_EX_CONTROLPARENT,
                CLASS,
                w!(""),
                WS_CHILD | WS_VISIBLE | WS_CLIPCHILDREN | WS_CLIPSIBLINGS,
                0,
                0,
                10,
                10,
                Some(parent),
                None,
                None,
                None,
            )
        }
        .unwrap_or_default();
        let dpi = unsafe { GetDpiForWindow(hwnd) }.max(96);
        let th = theme();
        let mut st = State {
            hwnd,
            target: Target::new(hwnd, dpi),
            bg,
            handler,
            root: None,
            rects: Vec::new(),
            content_h: 0.0,
            scroll: 0.0,
            hover: None,
            press: None,
            focus: String::new(),
            focus_ring: false,
            drag: None,
            thumb_drag: None,
            tracking: false,
            edits: HashMap::new(),
            writing: false,
            font: HFONT::default(),
            mono: HFONT::default(),
            field_brush: HBRUSH::default(),
            theme: th,
            tooltip: HWND::default(),
            tip_text: vec![0],
            pictures: HashMap::new(),
            fixed: false,
        };
        st.make_fonts();
        st.set_theme(th);
        st.make_tooltip();
        let cell = Box::new(RefCell::new(st));
        unsafe { SetWindowLongPtrW(hwnd, GWLP_USERDATA, Box::into_raw(cell) as isize) };
        SURFACES.with(|s| s.borrow_mut().push(hwnd));
        Surface { hwnd }
    }

    fn with<R>(&self, f: impl FnOnce(&mut State) -> R) -> Option<R> {
        state_of(self.hwnd).and_then(|c| c.try_borrow_mut().ok().map(|mut s| f(&mut s)))
    }

    /// A surface that never scrolls (a bar).
    pub fn fixed(self) -> Surface {
        self.with(|s| s.fixed = true);
        self
    }

    /// Show this tree. Nothing happens when it is the one already shown.
    pub fn set(&self, root: Node) {
        self.with(|s| {
            if s.root.as_ref() == Some(&root) {
                return;
            }
            s.root = Some(root);
            s.layout();
            unsafe {
                let _ = InvalidateRect(Some(s.hwnd), None, false);
            }
        });
    }

    /// Move the window, in pixels of its parent.
    pub fn place(&self, x: i32, y: i32, w: i32, h: i32) {
        unsafe {
            let _ = SetWindowPos(self.hwnd, None, x, y, w.max(0), h.max(0), SWP_NOZORDER | SWP_NOACTIVATE);
        }
    }

    pub fn show(&self, on: bool) {
        unsafe {
            let _ = ShowWindow(self.hwnd, if on { SW_SHOWNA } else { SW_HIDE });
        }
    }

    /// Where the node with `id` is on the screen, in pixels.
    pub fn screen_rect(&self, id: &str) -> Option<RECT> {
        self.with(|s| {
            let i = s.index_of(id)?;
            Some(s.to_screen(s.rects[i]))
        })
        .flatten()
    }

    /// The text now in the field `id`, committed or not.
    pub fn edit_text(&self, id: &str) -> Option<String> {
        self.with(|s| s.edits.get(id).map(|e| window_text(e.hwnd))).flatten()
    }

    /// Replace what the field `id` holds, as if it had been typed.
    pub fn set_edit_text(&self, id: &str, text: &str) {
        self.with(|s| {
            if let Some(e) = s.edits.get(id) {
                unsafe {
                    let _ = SetWindowTextW(e.hwnd, PCWSTR(gfx::wide(&text.replace('\n', "\r\n")).as_ptr()));
                }
            }
        });
    }

    /// Put the keyboard in the field `id`.
    pub fn focus_edit(&self, id: &str) {
        let hwnd = self.with(|s| s.edits.get(id).map(|e| e.hwnd)).flatten();
        if let Some(h) = hwnd {
            unsafe {
                let _ = SetFocus(Some(h));
                SendMessageW(h, 0x00B1 /* EM_SETSEL */, Some(WPARAM(0)), Some(LPARAM(-1)));
            }
        }
    }

    /// The height the tree would take at this window's width, in pixels.
    pub fn wanted_height(&self) -> i32 {
        self.with(|s| (s.content_h * s.target.scale()).ceil() as i32).unwrap_or(0)
    }

    /// The size the tree takes when given `width` device-independent pixels.
    pub fn measure(&self, root: &Node, width: f32) -> (f32, f32) {
        measure(root, width)
    }

    pub fn scale(&self) -> f32 {
        self.with(|s| s.target.scale()).unwrap_or(1.0)
    }
}

fn window_text(hwnd: HWND) -> String {
    unsafe {
        let len = GetWindowTextLengthW(hwnd).max(0) as usize;
        let mut buf = vec![0u16; len + 1];
        let n = GetWindowTextW(hwnd, &mut buf).max(0) as usize;
        String::from_utf16_lossy(&buf[..n]).replace("\r\n", "\n")
    }
}

impl State {
    fn make_fonts(&mut self) {
        unsafe {
            for f in [self.font, self.mono] {
                if !f.is_invalid() {
                    let _ = DeleteObject(f.into());
                }
            }
            let px = |pt: f32| -((pt * self.target.scale()).round() as i32);
            let make = |h: i32, face: PCWSTR| {
                CreateFontW(h, 0, 0, 0, 400, 0, 0, 0, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, Default::default(), CLEARTYPE_QUALITY, FF_DONTCARE.0 as u32, face)
            };
            self.font = make(px(14.0), w!("Segoe UI"));
            self.mono = make(px(13.0), w!("Consolas"));
        }
    }

    fn set_theme(&mut self, th: Theme) {
        self.theme = th;
        unsafe {
            if !self.field_brush.is_invalid() {
                let _ = DeleteObject(self.field_brush.into());
            }
            self.field_brush = CreateSolidBrush(COLORREF(th.field.colorref()));
            for e in self.edits.values() {
                let _ = SetWindowTheme(e.hwnd, if th.dark { w!("DarkMode_Explorer") } else { w!("Explorer") }, None);
                let _ = InvalidateRect(Some(e.hwnd), None, true);
            }
        }
    }

    fn make_tooltip(&mut self) {
        unsafe {
            let tip = CreateWindowExW(
                WS_EX_TOPMOST,
                TOOLTIPS_CLASSW,
                w!(""),
                WINDOW_STYLE(WS_POPUP.0 | TTS_ALWAYSTIP | TTS_NOPREFIX),
                CW_USEDEFAULT,
                CW_USEDEFAULT,
                CW_USEDEFAULT,
                CW_USEDEFAULT,
                Some(self.hwnd),
                None,
                None,
                None,
            )
            .unwrap_or_default();
            let mut ti = TTTOOLINFOW {
                cbSize: std::mem::size_of::<TTTOOLINFOW>() as u32,
                uFlags: TTF_IDISHWND | TTF_SUBCLASS,
                hwnd: self.hwnd,
                uId: self.hwnd.0 as usize,
                // LPSTR_TEXTCALLBACK: the surface is asked what to say.
                lpszText: windows::core::PWSTR(-1isize as *mut u16),
                ..Default::default()
            };
            SendMessageW(tip, TTM_ADDTOOLW, Some(WPARAM(0)), Some(LPARAM(&mut ti as *mut _ as isize)));
            SendMessageW(tip, TTM_SETMAXTIPWIDTH, Some(WPARAM(0)), Some(LPARAM(420)));
            self.tooltip = tip;
        }
    }

    fn fill(&self, f: Fill) -> Option<Rgba> {
        Some(match f {
            Fill::None | Fill::Row => return None,
            Fill::Window => self.theme.window,
            Fill::Layer => self.theme.layer,
            Fill::Card => self.theme.card,
            Fill::Screen => Rgba::hex(0x0c0c0c),
        })
    }

    fn view(&self) -> (f32, f32) {
        self.target.size()
    }

    fn to_screen(&self, r: Rect) -> RECT {
        let s = self.target.scale();
        let mut a = POINT { x: (r.x * s) as i32, y: ((r.y - self.scroll) * s) as i32 };
        let mut b = POINT { x: (r.right() * s) as i32, y: ((r.bottom() - self.scroll) * s) as i32 };
        unsafe {
            let _ = ClientToScreen(self.hwnd, &mut a);
            let _ = ClientToScreen(self.hwnd, &mut b);
        }
        RECT { left: a.x, top: a.y, right: b.x, bottom: b.y }
    }

    fn layout(&mut self) {
        let (vw, vh) = self.view();
        let Some(root) = self.root.as_ref() else { return };
        let (_, h) = measure(root, vw);
        self.content_h = h;
        let mut rects = Vec::new();
        arrange(root, Rect::new(0.0, 0.0, vw, if self.fixed { vh } else { h.max(vh) }), &mut rects);
        self.rects = rects;
        self.scroll = if self.fixed { 0.0 } else { self.scroll.clamp(0.0, (h - vh).max(0.0)) };
        if self.hover.is_some_and(|i| i >= self.rects.len()) {
            self.hover = None;
        }
        self.press = None;
        self.sync_children();
    }

    /// Visit every node with its index in tree order.
    fn walk<'a>(n: &'a Node, i: &mut usize, off: bool, f: &mut impl FnMut(usize, &'a Node, bool)) {
        let me = *i;
        *i += 1;
        let off = off || n.off.is_some();
        f(me, n, off);
        for k in &n.kids {
            Self::walk(k, i, off, f);
        }
    }

    fn each<'a>(&'a self, mut f: impl FnMut(usize, &'a Node, bool)) {
        if let Some(root) = self.root.as_ref() {
            let mut i = 0;
            Self::walk(root, &mut i, false, &mut f);
        }
    }

    fn index_of(&self, id: &str) -> Option<usize> {
        let mut found = None;
        self.each(|i, n, _| {
            if found.is_none() && n.id == id {
                found = Some(i);
            }
        });
        found
    }

    fn node(&self, index: usize) -> Option<(&Node, bool)> {
        let mut found = None;
        self.each(|i, n, off| {
            if i == index {
                found = Some((n, off));
            }
        });
        found
    }

    /// The deepest widget under the point that takes the mouse or has
    /// something to say, in content coordinates.
    fn hit(&self, x: f32, y: f32) -> Option<usize> {
        let mut found = None;
        self.each(|i, n, _| {
            if self.rects.get(i).is_some_and(|r| r.contains(x, y)) && (n.interactive() || !n.hover_tip().is_empty()) {
                found = Some(i);
            }
        });
        found
    }

    /// Create, move and fill the edit controls and place the hosted windows.
    fn sync_children(&mut self) {
        let s = self.target.scale();
        let scroll = self.scroll;
        let mut wanted: Vec<(String, Rect, Kind, bool)> = Vec::new();
        let mut natives: Vec<(isize, Rect)> = Vec::new();
        self.each(|i, n, off| match &n.kind {
            Kind::Edit { .. } if !n.id.is_empty() => wanted.push((n.id.clone(), self.rects[i], n.kind.clone(), off)),
            Kind::Native(h) => natives.push((*h, self.rects[i])),
            _ => {}
        });
        for e in self.edits.values_mut() {
            e.seen = false;
        }
        self.writing = true;
        for (id, r, kind, off) in wanted {
            let Kind::Edit { text, hint, lines, mono, password, readonly, live } = kind else { continue };
            let multi = lines > 1;
            if !self.edits.contains_key(&id) {
                let mut style = WS_CHILD.0 | WS_VISIBLE.0 | WS_TABSTOP.0 | 0x0080 /* ES_AUTOHSCROLL */;
                if multi {
                    style = WS_CHILD.0 | WS_VISIBLE.0 | WS_TABSTOP.0 | WS_VSCROLL.0 | 0x0004 /* ES_MULTILINE */ | 0x0040 /* ES_AUTOVSCROLL */ | 0x1000 /* ES_WANTRETURN */ | 0x0100 /* ES_NOHIDESEL */;
                }
                if password {
                    style |= 0x0020; // ES_PASSWORD
                }
                if readonly {
                    style |= 0x0800; // ES_READONLY
                }
                let hwnd = unsafe { CreateWindowExW(WINDOW_EX_STYLE(0), w!("EDIT"), w!(""), WINDOW_STYLE(style), 0, 0, 10, 10, Some(self.hwnd), None, None, None) }.unwrap_or_default();
                unsafe {
                    SendMessageW(hwnd, WM_SETFONT, Some(WPARAM(if mono { self.mono.0 } else { self.font.0 } as usize)), Some(LPARAM(1)));
                    SendMessageW(hwnd, 0x00C5 /* EM_SETLIMITTEXT */, Some(WPARAM(0)), Some(LPARAM(0)));
                    if !hint.is_empty() {
                        let wide = gfx::wide(&hint);
                        SendMessageW(hwnd, 0x1501 /* EM_SETCUEBANNER */, Some(WPARAM(1)), Some(LPARAM(wide.as_ptr() as isize)));
                    }
                    let _ = SetWindowTheme(hwnd, if self.theme.dark { w!("DarkMode_Explorer") } else { w!("Explorer") }, None);
                    let _ = SetWindowSubclass(hwnd, Some(edit_proc), 1, self.hwnd.0 as usize);
                    let _ = SetWindowTextW(hwnd, PCWSTR(gfx::wide(&text.replace('\n', "\r\n")).as_ptr()));
                    if multi && readonly {
                        scroll_to_end(hwnd);
                    }
                }
                self.edits.insert(id.clone(), EditBox { hwnd, model: text.clone(), live, lines, seen: true });
            }
            let Some(e) = self.edits.get_mut(&id) else { continue };
            e.seen = true;
            e.live = live;
            e.lines = lines;
            if e.model != text {
                unsafe {
                    // A log that only grew is appended to, so the selection
                    // and the scroll position stay where the reader has them.
                    if multi && readonly && text.starts_with(e.model.as_str()) && !e.model.is_empty() {
                        let more = gfx::wide(&text[e.model.len()..].replace('\n', "\r\n"));
                        let end = GetWindowTextLengthW(e.hwnd);
                        SendMessageW(e.hwnd, 0x00B1 /* EM_SETSEL */, Some(WPARAM(end as usize)), Some(LPARAM(end as isize)));
                        SendMessageW(e.hwnd, 0x00C2 /* EM_REPLACESEL */, Some(WPARAM(0)), Some(LPARAM(more.as_ptr() as isize)));
                    } else {
                        let _ = SetWindowTextW(e.hwnd, PCWSTR(gfx::wide(&text.replace('\n', "\r\n")).as_ptr()));
                        if multi && readonly {
                            scroll_to_end(e.hwnd);
                        }
                    }
                }
                e.model = text;
            }
            let inset = if multi { Rect::new(r.x + 2.0, r.y + 2.0, r.w - 4.0, r.h - 4.0) } else { Rect::new(r.x + 9.0, r.y + 6.0, r.w - 18.0, r.h - 12.0) };
            unsafe {
                let _ = SetWindowPos(
                    e.hwnd,
                    None,
                    (inset.x * s).round() as i32,
                    ((inset.y - scroll) * s).round() as i32,
                    (inset.w * s).round().max(1.0) as i32,
                    (inset.h * s).round().max(1.0) as i32,
                    SWP_NOZORDER | SWP_NOACTIVATE,
                );
                let enabled = windows::Win32::UI::Input::KeyboardAndMouse::IsWindowEnabled(e.hwnd).as_bool();
                if enabled == off {
                    let _ = windows::Win32::UI::Input::KeyboardAndMouse::EnableWindow(e.hwnd, !off);
                }
            }
        }
        self.writing = false;
        let gone: Vec<String> = self.edits.iter().filter(|(_, e)| !e.seen).map(|(k, _)| k.clone()).collect();
        for id in gone {
            if let Some(e) = self.edits.remove(&id) {
                unsafe {
                    let _ = DestroyWindow(e.hwnd);
                }
            }
        }
        for (h, r) in natives {
            unsafe {
                let _ = SetWindowPos(
                    HWND(h as *mut _),
                    None,
                    (r.x * s).round() as i32,
                    ((r.y - scroll) * s).round() as i32,
                    (r.w * s).round() as i32,
                    (r.h * s).round() as i32,
                    SWP_NOZORDER | SWP_NOACTIVATE,
                );
            }
        }
    }

    fn picture(&mut self, canvas: &Canvas, key: &str, src: &Picture) -> Option<ID2D1Bitmap> {
        if let Some((old, bmp)) = self.pictures.get(key) {
            if old == src {
                return bmp.clone();
            }
        }
        let bmp = match src {
            Picture::File(path, _) => crate::icons::load_png(path).and_then(|(w, h, bgra)| canvas.make_bitmap(w, h, &bgra)),
            Picture::Rgba { w, h, data, .. } => {
                let mut bgra = data.as_ref().clone();
                for p in bgra.chunks_exact_mut(4) {
                    p.swap(0, 2);
                }
                canvas.make_bitmap(*w, *h, &bgra)
            }
        };
        self.pictures.insert(key.to_string(), (src.clone(), bmp.clone()));
        bmp
    }

    fn paint(&mut self) {
        let th = self.theme;
        let bg = self.fill(self.bg).unwrap_or(th.window);
        let (vw, vh) = self.view();
        let scroll = self.scroll;
        let Some(root) = self.root.take() else {
            self.target.draw(bg, |_| {});
            return;
        };
        // Pictures are made for the device before the frame is drawn.
        let mut images: Vec<(String, Picture)> = Vec::new();
        {
            let mut i = 0;
            State::walk(&root, &mut i, false, &mut |i, n, _| {
                if let Kind::Image { src, .. } = &n.kind {
                    images.push((format!("{i}:{}", n.id), src.clone()));
                }
            });
        }
        let mut bitmaps: HashMap<String, ID2D1Bitmap> = HashMap::new();
        let rects = std::mem::take(&mut self.rects);
        let (hover, press, focus, ring, drag) = (self.hover, self.press, self.focus.clone(), self.focus_ring, self.drag.clone());
        let mut target = std::mem::replace(&mut self.target, Target::new(self.hwnd, 96));
        target.draw(bg, |c| {
            for (key, src) in &images {
                if let Some(b) = self.picture(c, key, src) {
                    bitmaps.insert(key.clone(), b);
                }
            }
            let mut i = 0;
            let mut clips: Vec<usize> = Vec::new();
            State::walk(&root, &mut i, false, &mut |i, n, off| {
                let Some(r) = rects.get(i).copied() else { return };
                let r = Rect::new(r.x, r.y - scroll, r.w, r.h);
                if r.bottom() < 0.0 || r.y > vh {
                    return;
                }
                let st = Draw { th: &th, hover: hover == Some(i), press: press == Some(i), off, focus: ring && !n.id.is_empty() && n.id == focus };
                draw_node(c, n, r, &st, drag.as_ref(), bitmaps.get(&format!("{i}:{}", n.id)));
                let _ = &mut clips;
            });
            // The scroll bar, when there is more than fits.
            if let Some(t) = thumb(vw, vh, self.content_h, scroll, self.fixed) {
                c.fill_round(t, 2.0, th.text2.a(0.45));
            }
        });
        self.target = target;
        self.rects = rects;
        self.root = Some(root);
    }

    fn set_scroll(&mut self, y: f32) {
        let (_, vh) = self.view();
        let y = y.clamp(0.0, (self.content_h - vh).max(0.0));
        if self.fixed || y == self.scroll {
            return;
        }
        self.scroll = y;
        self.sync_children();
        unsafe {
            let _ = InvalidateRect(Some(self.hwnd), None, false);
        }
    }

    /// The widgets the Tab key stops at, in order.
    fn stops(&self) -> Vec<(String, Option<HWND>)> {
        let mut v = Vec::new();
        self.each(|_, n, off| {
            if off || n.id.is_empty() {
                return;
            }
            if let Kind::Edit { readonly, .. } = n.kind {
                if !readonly {
                    v.push((n.id.clone(), self.edits.get(&n.id).map(|e| e.hwnd)));
                }
            } else if n.interactive() && !matches!(n.kind, Kind::Pane { .. }) {
                v.push((n.id.clone(), None));
            }
        });
        v
    }

    fn move_focus(&mut self, from: &str, back: bool) {
        let stops = self.stops();
        if stops.is_empty() {
            return;
        }
        let at = stops.iter().position(|(id, _)| id == from);
        let next = match (at, back) {
            (Some(i), false) => (i + 1) % stops.len(),
            (Some(i), true) => (i + stops.len() - 1) % stops.len(),
            (None, false) => 0,
            (None, true) => stops.len() - 1,
        };
        let (id, hwnd) = stops[next].clone();
        self.focus = id.clone();
        self.focus_ring = true;
        unsafe {
            let _ = SetFocus(Some(hwnd.unwrap_or(self.hwnd)));
            if let Some(h) = hwnd {
                SendMessageW(h, 0x00B1 /* EM_SETSEL */, Some(WPARAM(0)), Some(LPARAM(-1)));
            }
            let _ = InvalidateRect(Some(self.hwnd), None, false);
        }
        // Keep it in view.
        if let Some(i) = self.index_of(&id) {
            let r = self.rects[i];
            let (_, vh) = self.view();
            if r.y < self.scroll {
                self.set_scroll(r.y - 8.0);
            } else if r.bottom() > self.scroll + vh {
                self.set_scroll(r.bottom() - vh + 8.0);
            }
        }
    }

    /// What using the widget at `index` means.
    fn activate(&self, index: usize, double: bool) -> Option<After> {
        let (n, off) = self.node(index)?;
        if off || n.id.is_empty() {
            return None;
        }
        Some(match &n.kind {
            Kind::Button { .. } => After::Emit(n.id.clone(), Val::Click),
            Kind::Pane { .. } => After::Emit(n.id.clone(), if double { Val::Double } else { Val::Click }),
            Kind::Toggle(on) => After::Emit(n.id.clone(), Val::Bool(!on)),
            Kind::Check { on, .. } => After::Emit(n.id.clone(), Val::Bool(!on)),
            Kind::Choice { items, selected } => After::Choose { id: n.id.clone(), items: items.clone(), selected: *selected, at: self.rects[index] },
            _ => return None,
        })
    }

    fn slider_at(&self, index: usize, x: f32) -> Option<(String, usize)> {
        let (n, off) = self.node(index)?;
        let Kind::Slider { stops, .. } = n.kind else { return None };
        if off || stops < 2 {
            return None;
        }
        let r = self.rects[index];
        let t = ((x - r.x - 10.0) / (r.w - 20.0).max(1.0)).clamp(0.0, 1.0);
        Some((n.id.clone(), (t * (stops - 1) as f32).round() as usize))
    }
}

fn scroll_to_end(hwnd: HWND) {
    unsafe {
        let end = GetWindowTextLengthW(hwnd);
        SendMessageW(hwnd, 0x00B1 /* EM_SETSEL */, Some(WPARAM(end as usize)), Some(LPARAM(end as isize)));
        SendMessageW(hwnd, 0x00B7 /* EM_SCROLLCARET */, Some(WPARAM(0)), Some(LPARAM(0)));
    }
}

/// The scroll bar's thumb, in view coordinates.
fn thumb(vw: f32, vh: f32, content: f32, scroll: f32, fixed: bool) -> Option<Rect> {
    if fixed || content <= vh + 0.5 {
        return None;
    }
    let h = (vh * vh / content).max(24.0);
    let y = (vh - h) * scroll / (content - vh);
    Some(Rect::new(vw - 7.0, y + 2.0, 4.0, h - 4.0))
}

struct Draw<'a> {
    th: &'a Theme,
    hover: bool,
    press: bool,
    off: bool,
    focus: bool,
}

fn draw_node(c: &mut Canvas, n: &Node, r: Rect, s: &Draw, drag: Option<&(String, usize)>, bitmap: Option<&ID2D1Bitmap>) {
    let th = s.th;
    let ink = |tone: Tone| if s.off { th.text_disabled } else { tone.color(th) };
    match &n.kind {
        Kind::Col | Kind::Row | Kind::Overlay | Kind::Space | Kind::Native(_) => {}
        Kind::Pane { fill, radius, border, selected } => {
            let color = match fill {
                Fill::None => None,
                Fill::Window => Some(th.window),
                Fill::Layer => Some(th.layer),
                Fill::Card => Some(th.card),
                Fill::Screen => Some(Rgba::hex(0x0c0c0c)),
                Fill::Row => {
                    if *selected {
                        Some(if s.hover { th.subtle_hover.a(th.subtle_hover.3 + 0.03) } else { th.subtle_hover })
                    } else if s.press {
                        Some(th.subtle_press)
                    } else if s.hover && !s.off {
                        Some(th.subtle_hover)
                    } else {
                        None
                    }
                }
            };
            if let Some(color) = color {
                if *radius > 0.0 {
                    c.fill_round(r, *radius, color);
                } else {
                    c.fill(r, color);
                }
            }
            if *border {
                c.stroke_round(r, *radius, th.stroke, 1.0);
            }
            if *selected && *fill == Fill::Row {
                // The accent pill at the leading edge, as the system's
                // navigation lists mark the current item.
                let h = (r.h * 0.45).min(16.0);
                c.fill_round(Rect::new(r.x, r.y + (r.h - h) / 2.0, 3.0, h), 1.5, th.accent);
            }
        }
        Kind::Label { text, font, tone, wrap, align } => c.text(text, r, *font, ink(*tone), *align, *wrap),
        Kind::Button { text, art, look, drop, ink: tone } => {
            let (fill, fg) = match look {
                Look::Accent if s.off => (Some(th.control), th.text_disabled),
                Look::Accent => (Some(if s.hover { th.accent_hover } else { th.accent }.a(if s.press { 0.8 } else { 1.0 })), th.on_accent),
                Look::Subtle => (
                    if s.press {
                        Some(th.subtle_press)
                    } else if s.hover && !s.off {
                        Some(th.subtle_hover)
                    } else {
                        None
                    },
                    ink(*tone),
                ),
                Look::Standard | Look::Danger => (
                    Some(if s.press {
                        th.control_press
                    } else if s.hover && !s.off {
                        th.control_hover
                    } else {
                        th.control
                    }),
                    if *look == Look::Danger { ink(Tone::Error) } else { ink(*tone) },
                ),
            };
            if let Some(f) = fill {
                c.fill_round(r, 4.0, f);
            }
            if matches!(look, Look::Standard | Look::Danger) {
                c.stroke_round(r, 4.0, th.control_stroke, 1.0);
            }
            let mut inner = r;
            if *drop {
                chevron(c, Rect::new(r.right() - 20.0, r.y, 12.0, r.h), fg);
                inner.w -= 14.0;
            }
            match (art, text.is_empty()) {
                (Some(a), true) => c.art(*a, Rect::new(inner.x + (inner.w - 18.0) / 2.0, inner.y + (inner.h - 18.0) / 2.0, 18.0, 18.0), fg),
                (Some(a), false) => {
                    c.art(*a, Rect::new(inner.x + 10.0, inner.y + (inner.h - 16.0) / 2.0, 16.0, 16.0), fg);
                    c.text(text, Rect::new(inner.x + 32.0, inner.y, inner.w - 40.0, inner.h), Font::Body, fg, Align::Start, false);
                }
                (None, _) => c.text(text, Rect::new(inner.x + 8.0, inner.y, inner.w - 16.0, inner.h), Font::Body, fg, Align::Center, false),
            }
        }
        Kind::Toggle(on) => {
            if *on {
                c.fill_round(r, r.h / 2.0, if s.off { th.text_disabled } else if s.hover { th.accent_hover } else { th.accent });
                c.circle(r.right() - r.h / 2.0, r.y + r.h / 2.0, if s.hover { 7.0 } else { 6.0 }, th.on_accent);
            } else {
                c.fill_round(r, r.h / 2.0, if s.hover { th.control_hover } else { th.control });
                c.stroke_round(r, r.h / 2.0, ink(Tone::Dim), 1.0);
                c.circle(r.x + r.h / 2.0, r.y + r.h / 2.0, if s.hover { 7.0 } else { 6.0 }, ink(Tone::Dim));
            }
        }
        Kind::Check { on, text } => {
            let b = Rect::new(r.x, r.y + (r.h - 20.0) / 2.0, 20.0, 20.0);
            if *on {
                c.fill_round(b, 4.0, if s.off { th.text_disabled } else { th.accent });
                c.line((b.x + 5.0, b.y + 10.5), (b.x + 8.5, b.y + 14.0), th.on_accent, 1.6);
                c.line((b.x + 8.5, b.y + 14.0), (b.x + 15.0, b.y + 6.5), th.on_accent, 1.6);
            } else {
                c.fill_round(b, 4.0, if s.hover { th.control_hover } else { th.control });
                c.stroke_round(b, 4.0, ink(Tone::Dim), 1.0);
            }
            c.text(text, Rect::new(r.x + 28.0, r.y, r.w - 28.0, r.h), Font::Body, ink(Tone::Text), Align::Start, false);
        }
        Kind::Choice { items, selected } => {
            c.fill_round(r, 4.0, if s.press { th.control_press } else if s.hover && !s.off { th.control_hover } else { th.control });
            c.stroke_round(r, 4.0, th.control_stroke, 1.0);
            let shown = items.iter().filter(|(_, head)| !head).nth(*selected).map(|(s, _)| s.as_str()).unwrap_or("");
            c.text(shown, Rect::new(r.x + 11.0, r.y, r.w - 38.0, r.h), Font::Body, ink(Tone::Text), Align::Start, false);
            chevron(c, Rect::new(r.right() - 24.0, r.y, 12.0, r.h), ink(Tone::Dim));
        }
        Kind::Slider { at, stops } => {
            let at = drag.filter(|(id, _)| *id == n.id).map(|(_, a)| *a).unwrap_or(*at);
            let t = if *stops > 1 { at as f32 / (*stops - 1) as f32 } else { 0.0 };
            let (x0, x1, y) = (r.x + 10.0, r.right() - 10.0, r.y + r.h / 2.0);
            let x = x0 + (x1 - x0) * t;
            c.fill_round(Rect::new(x0, y - 2.0, x1 - x0, 4.0), 2.0, ink(Tone::Dim).a(0.45));
            c.fill_round(Rect::new(x0, y - 2.0, x - x0, 4.0), 2.0, if s.off { th.text_disabled } else { th.accent });
            if *stops <= 33 {
                for i in 0..*stops {
                    let tx = x0 + (x1 - x0) * i as f32 / (*stops - 1).max(1) as f32;
                    c.line((tx, y + 7.0), (tx, y + 10.0), ink(Tone::Dim).a(0.5), 1.0);
                }
            }
            c.circle(x, y, 10.0, th.card.over(th.window));
            c.ring(x, y, 9.5, th.control_stroke, 1.0);
            c.circle(x, y, if s.hover || s.press { 6.5 } else { 5.0 }, if s.off { th.text_disabled } else { th.accent });
        }
        Kind::Edit { .. } => {
            c.fill_round(r, 4.0, th.field);
            c.stroke_round(r, 4.0, th.control_stroke, 1.0);
            if s.focus {
                c.fill(Rect::new(r.x + 2.0, r.bottom() - 2.0, r.w - 4.0, 2.0), th.accent);
            }
        }
        Kind::Sep => c.fill(r, th.stroke.over(th.window).a(if th.dark { 1.0 } else { 0.9 })),
        Kind::Art { art, tone, .. } => c.art(*art, r, ink(*tone)),
        Kind::Image { .. } => {
            if let Some(b) = bitmap {
                // Whole and undistorted, in the middle of its box.
                let size = unsafe { b.GetSize() };
                let k = (r.w / size.width.max(1.0)).min(r.h / size.height.max(1.0));
                let (w, h) = (size.width * k, size.height * k);
                let fit = Rect::new((r.x + (r.w - w) / 2.0).round(), (r.y + (r.h - h) / 2.0).round(), w.round(), h.round());
                c.bitmap(b, fit, false, if s.off { 0.5 } else { 1.0 });
            } else {
                c.fill_round(r, 4.0, th.control);
            }
        }
        Kind::Progress(fraction) => {
            c.fill_round(r, r.h / 2.0, ink(Tone::Dim).a(0.3));
            let w = match fraction {
                Some(f) => r.w * f.clamp(0.0, 1.0),
                // No fraction known: a third of the bar, to say it is busy.
                None => r.w / 3.0,
            };
            c.fill_round(Rect::new(r.x, r.y, w, r.h), r.h / 2.0, th.accent);
        }
        Kind::Dot(tone) => c.circle(r.x + r.w / 2.0, r.y + r.h / 2.0, r.w.min(r.h) / 2.0, tone.color(th)),
    }
    if s.focus && n.interactive() {
        c.stroke_round(Rect::new(r.x - 2.0, r.y - 2.0, r.w + 4.0, r.h + 4.0), 6.0, th.text, 2.0);
    }
}

fn chevron(c: &Canvas, r: Rect, color: Rgba) {
    let (cx, cy) = (r.x + r.w / 2.0, r.y + r.h / 2.0);
    c.line((cx - 4.0, cy - 2.0), (cx, cy + 2.0), color, 1.2);
    c.line((cx, cy + 2.0), (cx + 4.0, cy - 2.0), color, 1.2);
}

fn point(l: LPARAM) -> (i32, i32) {
    ((l.0 & 0xffff) as i16 as i32, ((l.0 >> 16) & 0xffff) as i16 as i32)
}

/// Carry out what a message left, with nothing borrowed.
fn finish(hwnd: HWND, after: Vec<After>) {
    if after.is_empty() {
        return;
    }
    let Some(cell) = state_of(hwnd) else { return };
    let handler = match cell.try_borrow() {
        Ok(s) => s.handler.clone(),
        Err(_) => return,
    };
    for a in after {
        match a {
            After::Emit(id, v) => handler(&id, v),
            After::Choose { id, items, selected, at } => {
                let rc = cell.try_borrow().ok().map(|s| s.to_screen(at));
                let Some(rc) = rc else { continue };
                let mut entries = Vec::new();
                let mut n = 0;
                for (label, head) in &items {
                    if *head {
                        entries.push(crate::menu::Item::heading(label));
                    } else {
                        entries.push(crate::menu::Item::new(n.to_string(), label.clone()).checked(n == selected));
                        n += 1;
                    }
                }
                if let Some(picked) = crate::menu::popup(hwnd, &entries, rc.left, rc.bottom + 2) {
                    if let Ok(i) = picked.parse::<usize>() {
                        if i != selected {
                            handler(&id, Val::Index(i));
                        }
                    }
                }
            }
        }
    }
}

unsafe extern "system" fn wndproc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM) -> LRESULT {
    let Some(cell) = state_of(hwnd) else { return DefWindowProcW(hwnd, msg, wp, lp) };
    if msg == WM_NCDESTROY {
        SURFACES.with(|s| s.borrow_mut().retain(|h| *h != hwnd));
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
        let st = Box::from_raw(cell as *const RefCell<State> as *mut RefCell<State>);
        if let Ok(s) = st.try_borrow() {
            for o in [s.font.into(), s.mono.into(), s.field_brush.into()] {
                let _ = DeleteObject(o);
            }
        }
        drop(st);
        return DefWindowProcW(hwnd, msg, wp, lp);
    }
    let mut after: Vec<After> = Vec::new();
    let mut result: Option<LRESULT> = None;
    // A message that arrives while the surface is at work (a child control
    // answering a call made from here) takes the default.
    if let Ok(mut s) = cell.try_borrow_mut() {
        let s = &mut *s;
        let scale = s.target.scale();
        match msg {
            WM_PAINT => {
                let mut ps = PAINTSTRUCT::default();
                BeginPaint(hwnd, &mut ps);
                s.paint();
                let _ = EndPaint(hwnd, &ps);
                result = Some(LRESULT(0));
            }
            WM_ERASEBKGND => result = Some(LRESULT(1)),
            WM_SIZE => {
                s.target.resized();
                s.layout();
                let _ = InvalidateRect(Some(hwnd), None, false);
                result = Some(LRESULT(0));
            }
            0x02E3 /* WM_DPICHANGED_AFTERPARENT */ => {
                s.target.set_dpi(GetDpiForWindow(hwnd).max(96));
                s.make_fonts();
                for e in s.edits.values() {
                    SendMessageW(e.hwnd, WM_SETFONT, Some(WPARAM(s.font.0 as usize)), Some(LPARAM(1)));
                }
                s.layout();
            }
            WM_MOUSEMOVE => {
                let (px, py) = point(lp);
                let (x, y) = (px as f32 / scale, py as f32 / scale + s.scroll);
                if !s.tracking {
                    let mut t = TRACKMOUSEEVENT { cbSize: std::mem::size_of::<TRACKMOUSEEVENT>() as u32, dwFlags: TME_LEAVE, hwndTrack: hwnd, dwHoverTime: 0 };
                    let _ = TrackMouseEvent(&mut t);
                    s.tracking = true;
                }
                if let Some(grab) = s.thumb_drag {
                    let (_, vh) = s.view();
                    let h = (vh * vh / s.content_h).max(24.0);
                    let t = ((py as f32 / scale - grab) / (vh - h).max(1.0)).clamp(0.0, 1.0);
                    s.set_scroll(t * (s.content_h - vh));
                } else if let Some((id, _)) = s.drag.clone() {
                    if let Some(i) = s.index_of(&id) {
                        if let Some(d) = s.slider_at(i, x) {
                            if s.drag.as_ref() != Some(&d) {
                                s.drag = Some(d);
                                let _ = InvalidateRect(Some(hwnd), None, false);
                            }
                        }
                    }
                } else {
                    let hit = s.hit(x, y);
                    if hit != s.hover {
                        s.hover = hit;
                        SendMessageW(s.tooltip, TTM_POP, Some(WPARAM(0)), Some(LPARAM(0)));
                        let _ = InvalidateRect(Some(hwnd), None, false);
                    }
                }
            }
            WM_MOUSELEAVE => {
                s.tracking = false;
                if s.hover.take().is_some() {
                    let _ = InvalidateRect(Some(hwnd), None, false);
                }
            }
            WM_LBUTTONDOWN | WM_LBUTTONDBLCLK => {
                let (px, py) = point(lp);
                let (x, y) = (px as f32 / scale, py as f32 / scale + s.scroll);
                let _ = SetFocus(Some(hwnd));
                s.focus_ring = false;
                let (vw, vh) = s.view();
                if let Some(t) = thumb(vw, vh, s.content_h, s.scroll, s.fixed).filter(|_| px as f32 / scale >= vw - 12.0) {
                    s.thumb_drag = Some(py as f32 / scale - t.y);
                    SetCapture(hwnd);
                } else {
                    let hit = s.hit(x, y).filter(|i| s.node(*i).is_some_and(|(n, off)| n.interactive() && !off));
                    s.press = hit;
                    if let Some(i) = hit {
                        s.focus = s.node(i).map(|(n, _)| n.id.clone()).unwrap_or_default();
                        if let Some(d) = s.slider_at(i, x) {
                            s.drag = Some(d);
                        }
                        if msg == WM_LBUTTONDBLCLK {
                            if let Some(a) = s.activate(i, true) {
                                after.push(a);
                            }
                            s.press = None;
                        }
                        if s.press.and_then(|i| s.node(i)).is_some_and(|(n, _)| n.held.is_some()) {
                            SetTimer(Some(hwnd), TIMER_HOLD, 600, None);
                        }
                        SetCapture(hwnd);
                    } else {
                        s.focus.clear();
                    }
                    let _ = InvalidateRect(Some(hwnd), None, false);
                }
                result = Some(LRESULT(0));
            }
            WM_LBUTTONUP => {
                let (px, py) = point(lp);
                let (x, y) = (px as f32 / scale, py as f32 / scale + s.scroll);
                let _ = ReleaseCapture();
                let _ = KillTimer(Some(hwnd), TIMER_HOLD);
                if s.thumb_drag.take().is_none() {
                    if let Some((id, at)) = s.drag.take() {
                        after.push(After::Emit(id, Val::Number(at as f64)));
                    } else if let Some(i) = s.press {
                        if s.rects.get(i).is_some_and(|r| r.contains(x, y)) {
                            if let Some(a) = s.activate(i, false) {
                                after.push(a);
                            }
                        }
                    }
                    s.press = None;
                    let _ = InvalidateRect(Some(hwnd), None, false);
                }
                result = Some(LRESULT(0));
            }
            WM_TIMER if wp.0 == TIMER_HOLD => {
                let _ = KillTimer(Some(hwnd), TIMER_HOLD);
                // Still pressed, with the pointer still over it.
                if let Some(i) = s.press.take() {
                    if s.hover == Some(i) {
                        if let Some(held) = s.node(i).and_then(|(n, _)| n.held) {
                            after.push(After::Emit(held.into(), Val::Click));
                        }
                    }
                    let _ = ReleaseCapture();
                    let _ = InvalidateRect(Some(hwnd), None, false);
                }
                result = Some(LRESULT(0));
            }
            WM_RBUTTONUP => {
                let (px, py) = point(lp);
                let (x, y) = (px as f32 / scale, py as f32 / scale + s.scroll);
                // The innermost row under the pointer takes the menu.
                let mut found = None;
                s.each(|i, n, _| {
                    if matches!(n.kind, Kind::Pane { .. }) && !n.id.is_empty() && s.rects[i].contains(x, y) {
                        found = Some(n.id.clone());
                    }
                });
                if let Some(id) = found {
                    after.push(After::Emit(id, Val::Context));
                }
                result = Some(LRESULT(0));
            }
            WM_MOUSEWHEEL => {
                let delta = ((wp.0 >> 16) & 0xffff) as i16 as f32 / 120.0;
                let (_, vh) = s.view();
                if !s.fixed && s.content_h > vh {
                    let y = s.scroll - delta * 48.0;
                    s.set_scroll(y);
                    result = Some(LRESULT(0));
                }
            }
            WM_KEYDOWN => {
                let key = wp.0 as u16;
                let shift = GetKeyState(VK_SHIFT.0 as i32) < 0;
                let (_, vh) = s.view();
                result = Some(LRESULT(0));
                if key == VK_TAB.0 {
                    let from = s.focus.clone();
                    s.move_focus(&from, shift);
                } else if key == VK_SPACE.0 || key == VK_RETURN.0 {
                    if let Some(i) = s.index_of(&s.focus.clone()).filter(|_| !s.focus.is_empty()) {
                        if let Some(a) = s.activate(i, false) {
                            after.push(a);
                        }
                    }
                } else if key == VK_LEFT.0 || key == VK_RIGHT.0 {
                    if let Some((n, off)) = s.index_of(&s.focus.clone()).and_then(|i| s.node(i)) {
                        if let (Kind::Slider { at, stops }, false) = (&n.kind, off) {
                            let to = if key == VK_LEFT.0 { at.saturating_sub(1) } else { (*at + 1).min(stops.saturating_sub(1)) };
                            if to != *at {
                                after.push(After::Emit(n.id.clone(), Val::Number(to as f64)));
                            }
                        }
                    }
                } else if key == VK_UP.0 || key == VK_DOWN.0 {
                    // Through the rows of a list, choosing as it goes.
                    let mut rows: Vec<String> = Vec::new();
                    let mut current = None;
                    s.each(|_, n, off| {
                        if let Kind::Pane { fill: Fill::Row, selected, .. } = n.kind {
                            if !off && !n.id.is_empty() {
                                if selected {
                                    current = Some(rows.len());
                                }
                                rows.push(n.id.clone());
                            }
                        }
                    });
                    if rows.is_empty() {
                        s.set_scroll(s.scroll + if key == VK_UP.0 { -48.0 } else { 48.0 });
                    } else {
                        let to = match (current, key == VK_UP.0) {
                            (Some(i), true) => i.saturating_sub(1),
                            (Some(i), false) => (i + 1).min(rows.len() - 1),
                            (None, _) => 0,
                        };
                        if current != Some(to) {
                            after.push(After::Emit(rows[to].clone(), Val::Click));
                        }
                    }
                } else if key == VK_PRIOR.0 {
                    s.set_scroll(s.scroll - vh * 0.9);
                } else if key == VK_NEXT.0 {
                    s.set_scroll(s.scroll + vh * 0.9);
                } else if key == VK_HOME.0 {
                    s.set_scroll(0.0);
                } else if key == VK_END.0 {
                    s.set_scroll(f32::MAX);
                } else {
                    result = None;
                }
            }
            WM_SETFOCUS | WM_KILLFOCUS => {
                if msg == WM_KILLFOCUS {
                    s.focus_ring = false;
                }
                let _ = InvalidateRect(Some(hwnd), None, false);
            }
            WM_CTLCOLOREDIT | WM_CTLCOLORSTATIC => {
                let hdc = HDC(wp.0 as *mut _);
                SetTextColor(hdc, COLORREF(s.theme.text.over(s.theme.field).colorref()));
                SetBkColor(hdc, COLORREF(s.theme.field.colorref()));
                result = Some(LRESULT(s.field_brush.0 as isize));
            }
            WM_COMMAND => {
                let code = ((wp.0 >> 16) & 0xffff) as u32;
                let from = HWND(lp.0 as *mut _);
                let which = s.edits.iter().find(|(_, e)| e.hwnd == from).map(|(k, _)| k.clone());
                if let Some(id) = which {
                    match code {
                        0x0100 /* EN_SETFOCUS */ => {
                            s.focus = id;
                            s.focus_ring = true;
                            let _ = InvalidateRect(Some(hwnd), None, false);
                        }
                        0x0200 /* EN_KILLFOCUS */ => {
                            let text = window_text(from);
                            if let Some(e) = s.edits.get_mut(&id) {
                                if e.model != text {
                                    e.model = text.clone();
                                    after.push(After::Emit(id, Val::Text(text)));
                                }
                            }
                            s.focus_ring = false;
                            let _ = InvalidateRect(Some(hwnd), None, false);
                        }
                        0x0300 /* EN_CHANGE */ if !s.writing => {
                            if s.edits.get(&id).is_some_and(|e| e.live) {
                                after.push(After::Emit(id, Val::Typing(window_text(from))));
                            }
                        }
                        _ => {}
                    }
                }
            }
            WM_APP_EDIT_KEY => {
                // A key the edit control handed up: Enter, Esc or Tab.
                let from = HWND(lp.0 as *mut _);
                let which = s.edits.iter().find(|(_, e)| e.hwnd == from).map(|(k, e)| (k.clone(), e.lines));
                if let Some((id, lines)) = which {
                    let key = wp.0 as u16;
                    if key == VK_TAB.0 {
                        s.move_focus(&id, GetKeyState(VK_SHIFT.0 as i32) < 0);
                    } else if key == VK_RETURN.0 && lines <= 1 {
                        let text = window_text(from);
                        if let Some(e) = s.edits.get_mut(&id) {
                            if e.model != text {
                                e.model = text.clone();
                                after.push(After::Emit(id.clone(), Val::Text(text)));
                            }
                        }
                        after.push(After::Emit(id, Val::Submit));
                    } else if key == VK_ESCAPE.0 {
                        after.push(After::Emit(id, Val::Cancel));
                    }
                }
                result = Some(LRESULT(0));
            }
            WM_NOTIFY => {
                let hdr = &*(lp.0 as *const NMHDR);
                if hdr.code == TTN_GETDISPINFOW {
                    let info = &mut *(lp.0 as *mut NMTTDISPINFOW);
                    let tip = s.hover.and_then(|i| s.node(i)).map(|(n, _)| n.hover_tip().to_string()).unwrap_or_default();
                    s.tip_text = gfx::wide(&tip);
                    info.lpszText = windows::core::PWSTR(s.tip_text.as_mut_ptr());
                    result = Some(LRESULT(0));
                }
            }
            _ => {}
        }
    }
    finish(hwnd, after);
    result.unwrap_or_else(|| DefWindowProcW(hwnd, msg, wp, lp))
}

/// An edit control passes Enter, Esc and Tab to its surface with this.
const WM_APP_EDIT_KEY: u32 = WM_APP + 40;

unsafe extern "system" fn edit_proc(hwnd: HWND, msg: u32, wp: WPARAM, lp: LPARAM, _id: usize, surface: usize) -> LRESULT {
    let parent = HWND(surface as *mut _);
    let multi = (GetWindowLongPtrW(hwnd, GWL_STYLE) & 0x0004) != 0;
    match msg {
        WM_KEYDOWN => {
            let key = wp.0 as u16;
            let ctrl = GetKeyState(windows::Win32::UI::Input::KeyboardAndMouse::VK_CONTROL.0 as i32) < 0;
            if key == VK_TAB.0 && !(multi && ctrl) || key == VK_ESCAPE.0 || (key == VK_RETURN.0 && !multi) {
                let _ = PostMessageW(Some(parent), WM_APP_EDIT_KEY, wp, LPARAM(hwnd.0 as isize));
                return LRESULT(0);
            }
            // Ctrl+A selects everything, which the control does not do itself
            // when it holds several lines.
            if ctrl && key == b'A' as u16 {
                SendMessageW(hwnd, 0x00B1 /* EM_SETSEL */, Some(WPARAM(0)), Some(LPARAM(-1)));
                return LRESULT(0);
            }
        }
        // The beep a one-line field gives for Enter, Esc and Tab.
        WM_CHAR if matches!(wp.0, 9 | 13 | 27) && !(multi && wp.0 == 13) => return LRESULT(0),
        WM_CHAR if wp.0 == 1 => return LRESULT(0),
        WM_MOUSEWHEEL if !multi => return SendMessageW(parent, msg, Some(wp), Some(lp)),
        _ => {}
    }
    DefSubclassProc(hwnd, msg, wp, lp)
}

/// The window that has the keyboard is one of a surface's text fields.
pub fn typing() -> bool {
    unsafe {
        let f = GetFocus();
        if f.is_invalid() {
            return false;
        }
        let mut name = [0u16; 16];
        let n = GetClassNameW(f, &mut name) as usize;
        String::from_utf16_lossy(&name[..n]).eq_ignore_ascii_case("edit")
    }
}
