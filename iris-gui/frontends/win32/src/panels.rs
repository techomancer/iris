//! The smaller windows: the serial console, Check Networking, the camera
//! test, the benchmark and the help pages. Each is a panel with one surface,
//! drawn again from its controller on every refresh.

use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::Arc;

use iris_gui_core::controller::app::AppController;
use iris_gui_core::controller::bench::{BenchAction, BenchController, ResultRow};
use iris_gui_core::controller::help::{HelpDoc, HelpPage, Line};
use iris_gui_core::controller::network::{CheckLine, NetCheck, NetworkAction};
use iris_gui_core::controller::serial::SerialAction;
use iris_gui_core::controller::Notify;
use windows::Win32::Foundation::HWND;

use crate::gfx::Font;
use crate::ui::{self, Fill, Handler, Kind, Node, Picture, Surface, Tone, Val};

/// A panel filled by one surface.
fn single(title: &str, w: i32, h: i32, resizable: bool, handler: Handler, on_close: impl Fn() + 'static) -> (HWND, Surface) {
    let part: Rc<Cell<Option<Surface>>> = Rc::new(Cell::new(None));
    let hwnd = {
        let part = part.clone();
        crate::win::panel(
            Some(crate::app::main_window()),
            title,
            w,
            h,
            resizable,
            move |_, w, h| {
                if let Some(s) = part.get() {
                    s.place(0, 0, w, h);
                }
            },
            on_close,
        )
    };
    let surface = Surface::new(hwnd, Fill::Layer, handler);
    part.set(Some(surface));
    crate::win::relayout(hwnd);
    (hwnd, surface)
}

// --- serial console -------------------------------------------------------------

const SERIAL_INPUT: &str = "serial.input";
const SERIAL_TEXT: &str = "serial.text";

pub struct SerialWindow {
    pub hwnd: HWND,
    surface: Surface,
}

impl SerialWindow {
    pub fn new() -> Rc<Self> {
        let me: Rc<Cell<Option<Surface>>> = Rc::new(Cell::new(None));
        let handler: Handler = {
            let me = me.clone();
            Rc::new(move |id: &str, v: Val| match (id, v) {
                (SERIAL_INPUT, Val::Submit) => {
                    if let Some(s) = me.get() {
                        let line = s.edit_text(SERIAL_INPUT).unwrap_or_default();
                        s.set_edit_text(SERIAL_INPUT, "");
                        crate::app::dispatch_serial(SerialAction::SendLine(line));
                    }
                }
                ("serial.ctrl-c", Val::Click) => crate::app::dispatch_serial(SerialAction::SendBytes(vec![3])),
                ("serial.clear", Val::Click) => crate::app::dispatch_serial(SerialAction::Clear),
                _ => {}
            })
        };
        let (hwnd, surface) = single(&t!("tb-serial-console"), 780, 540, true, handler, || crate::app::dispatch_serial(SerialAction::Close));
        crate::win::remember(hwnd, "serial");
        me.set(Some(surface));
        Rc::new(Self { hwnd, surface })
    }

    pub fn focus_input(&self) {
        self.surface.focus_edit(SERIAL_INPUT);
    }

    pub fn refresh(&self, app: &AppController) {
        let Some(view) = app.serial().view() else { return };
        let off = (!view.connected).then_some("");
        self.surface.set(
            ui::col(vec![
                ui::text_box(SERIAL_TEXT, view.text.clone(), true).grow(),
                ui::text(Font::Caption, if view.error { Tone::Error } else { Tone::Dim }, view.status.clone()),
                ui::row(vec![
                    ui::edit(SERIAL_INPUT, "").hint(t!("window-serial-send")).grow().off(off),
                    ui::button("serial.ctrl-c", "Ctrl+C").off(off),
                    ui::button("serial.clear", t!("window-serial-clear")),
                ])
                .gap(8.0),
            ])
            .gap(8.0)
            .pad(12.0),
        );
    }
}

// --- check networking -----------------------------------------------------------

pub struct NetWindow {
    pub hwnd: HWND,
    surface: Surface,
    adopt: Rc<RefCell<Option<String>>>,
}

impl NetWindow {
    pub fn new() -> Rc<Self> {
        let adopt: Rc<RefCell<Option<String>>> = Rc::default();
        let handler: Handler = {
            let adopt = adopt.clone();
            Rc::new(move |id: &str, v: Val| {
                if id == "net.adopt" && v == Val::Click {
                    if let Some(cidr) = adopt.borrow().clone() {
                        crate::app::dispatch_network(NetworkAction::AdoptSubnet(cidr));
                    }
                }
            })
        };
        let (hwnd, surface) = single(&t!("mb-check-network"), 660, 560, true, handler, || crate::app::dispatch_network(NetworkAction::CloseCheck));
        Rc::new(Self { hwnd, surface, adopt })
    }

    pub fn refresh(&self, check: NetCheck) {
        let mut kids: Vec<Node> = check
            .lines
            .iter()
            .map(|line| match line {
                CheckLine::Good(t) => ui::para(Font::Strong, Tone::Good, t.clone()),
                CheckLine::Bad(t) => ui::para(Font::Strong, Tone::Error, t.clone()),
                CheckLine::Text(t) => ui::para(Font::Body, Tone::Text, t.clone()),
                CheckLine::Weak(t) => ui::para(Font::Body, Tone::Dim, t.clone()),
                CheckLine::Code(t) => ui::para(Font::Mono, Tone::Text, t.clone()),
                CheckLine::Strong(t) => ui::para(Font::Strong, Tone::Text, t.clone()),
            })
            .collect();
        if let Some(cidr) = &check.adopt {
            kids.push(ui::row(vec![ui::accent_button("net.adopt", t!("window-net-use-guest-subnet", network = cidr.as_str()))]));
        }
        *self.adopt.borrow_mut() = check.adopt;
        self.surface.set(ui::col(kids).gap(8.0).pad(20.0));
    }
}

// --- camera test ----------------------------------------------------------------

pub struct CameraWindow {
    pub hwnd: HWND,
    surface: Surface,
    seq: Cell<u64>,
    frame: RefCell<Option<Picture>>,
}

impl CameraWindow {
    pub fn new() -> Rc<Self> {
        let (hwnd, surface) = single(&t!("mb-camera-test"), 700, 580, true, Rc::new(|_: &str, _: Val| {}), crate::app::dispatch_camera);
        Rc::new(Self { hwnd, surface, seq: Cell::new(0), frame: RefCell::new(None) })
    }

    pub fn refresh(&self, app: &AppController) {
        let mut seq = self.seq.get();
        if let Some((w, h, rgba)) = app.camera().take_new_frame(&mut seq) {
            *self.frame.borrow_mut() = Some(Picture::Rgba { seq, w, h, data: Rc::new(rgba) });
        }
        self.seq.set(seq);
        let picture = match self.frame.borrow().clone() {
            Some(src) => Node::new(Kind::Image { src, radius: 0.0 }).grow(),
            None => ui::space(0.0, 0.0).grow(),
        };
        let (status, bad) = app.camera().status().unwrap_or_default();
        self.surface.set(
            ui::col(vec![
                Node::new(Kind::Pane { fill: Fill::Screen, radius: 6.0, border: false, selected: false }).kids(vec![ui::overlay(vec![picture]).h(440.0)]),
                ui::para(Font::Body, if bad { Tone::Error } else { Tone::Dim }, status),
            ])
            .gap(10.0)
            .pad(16.0),
        );
    }
}

// --- help -------------------------------------------------------------------------

const LINK: &str = "link:";

pub struct HelpWindow {
    pub hwnd: HWND,
    pub page: HelpPage,
}

impl HelpWindow {
    pub fn new(page: HelpPage, doc: &HelpDoc) -> Rc<Self> {
        let handler: Handler = Rc::new(|id: &str, v: Val| {
            if let (Some(url), Val::Click) = (id.strip_prefix(LINK), v) {
                let url = url.to_string();
                crate::app::later(move || crate::app::run_effects(vec![iris_gui_core::controller::Effect::OpenUrl(url)]));
            }
        });
        let (hwnd, surface) = single(&doc.title, 680, 620, true, handler, move || crate::app::close_help(page));
        let kids: Vec<Node> = doc
            .lines
            .iter()
            .map(|line| match line {
                Line::Heading(t) => ui::para(Font::Subtitle, Tone::Text, t.clone()),
                Line::Strong(t) => ui::para(Font::Strong, Tone::Text, t.clone()),
                Line::Text(t) => ui::para(Font::Body, Tone::Text, t.clone()),
                Line::Weak(t) => ui::para(Font::Body, Tone::Dim, t.clone()),
                Line::Warn(t) => ui::para(Font::Body, Tone::Warn, t.clone()),
                Line::Error(t) => ui::para(Font::Body, Tone::Error, t.clone()),
                Line::Code(t) => ui::card(vec![ui::para(Font::Mono, Tone::Text, t.clone())]),
                Line::Link { label, url } => ui::row(vec![ui::button(format!("{LINK}{url}"), label.clone()).look(ui::Look::Subtle).ink(Tone::Accent).tip(url.clone())]),
                Line::Rule => ui::sep(),
            })
            .collect();
        surface.set(ui::col(kids).gap(10.0).pad(24.0));
        Rc::new(Self { hwnd, page })
    }
}

// --- benchmark ----------------------------------------------------------------------

pub struct BenchWindow {
    pub hwnd: HWND,
    surface: Surface,
    pub ctl: RefCell<BenchController>,
}

impl BenchWindow {
    pub fn new(notify: Arc<dyn Notify>) -> Rc<Self> {
        let handler: Handler = Rc::new(|id: &str, v: Val| match (id, v) {
            ("bench.cpu", Val::Index(i)) => crate::app::bench(BenchAction::SetCpu(i)),
            ("bench.quick", Val::Bool(b)) => crate::app::bench(BenchAction::SetQuick(b)),
            ("bench.start", Val::Click) => crate::app::bench(BenchAction::Start),
            ("bench.stop", Val::Click) => crate::app::bench(BenchAction::Stop),
            ("bench.save", Val::Click) => crate::app::bench(BenchAction::SaveReport),
            _ => {}
        });
        let (hwnd, surface) = single(&t!("bench-heading"), 760, 720, true, handler, crate::app::close_bench);
        crate::win::remember(hwnd, "bench");
        Rc::new(Self { hwnd, surface, ctl: RefCell::new(BenchController::new(notify)) })
    }

    pub fn refresh(&self, machine_running: bool) {
        let mut ctl = self.ctl.borrow_mut();
        ctl.tick();
        let results = ctl.results();
        let running = ctl.is_running();
        let (cpus, selected) = ctl.cpus();
        let can = ctl.can_start(machine_running);
        let start = if running {
            ui::button("bench.stop", t!("bench-stop"))
        } else {
            ui::accent_button("bench.start", t!("bench-run-pc")).enabled(&can).tip(can.reason().unwrap_or_default())
        };
        let mut kids = vec![ui::row(vec![
            ui::choice("bench.cpu", &cpus, selected).tip(t!("bench-cpu-tip")).off(running.then_some("")),
            ui::check("bench.quick", ctl.quick(), t!("bench-quick")).tip(t!("bench-quick-tip")).off(running.then_some("")),
            ui::spring(),
            start,
            ui::button("bench.save", t!("bench-save-report")).off((running || !matches!(ctl.last(), Some(Ok(_)))).then_some("")),
        ])
        .gap(10.0)];
        match ctl.progress() {
            Some(p) => {
                kids.push(ui::progress(Some(p.fraction)));
                kids.push(ui::row(vec![ui::dim(p.line.clone()).grow(), ui::dim(p.time.clone())]).gap(8.0));
            }
            None => {
                if let Some(Err(e)) = ctl.last() {
                    kids.push(ui::para(Font::Body, Tone::Error, e.clone()));
                }
            }
        }
        if let Some(r) = &results {
            kids.push(rows(None, &r.headline, true));
            if !r.categories.is_empty() {
                kids.push(rows(Some(t!("bench-results")), &r.categories, false));
            }
            for line in &r.caveats {
                kids.push(ui::para(Font::Caption, Tone::Warn, line.clone()));
            }
            if !r.machine.is_empty() {
                kids.push(rows(Some(t!("bench-machine")), &r.machine, false));
            }
        }
        kids.push(ui::text_box("bench.log", ctl.lines().join("\n"), true).lines(12));
        self.surface.set(ui::col(kids).gap(12.0).pad(20.0));
    }
}

/// A card of result rows; the headline figures are drawn large.
fn rows(title: Option<String>, list: &[ResultRow], headline: bool) -> Node {
    let mut kids = Vec::new();
    if let Some(t) = title {
        kids.push(ui::text(Font::Strong, Tone::Text, t));
    }
    for r in list {
        let mut left = vec![ui::label(r.label.clone())];
        if !r.note.is_empty() {
            left.push(ui::dim(r.note.clone()));
        }
        kids.push(
            ui::row(vec![ui::col(left).grow(), ui::text(if headline { Font::Subtitle } else { Font::Strong }, Tone::Text, r.value.clone())])
                .gap(12.0)
                .tip(r.tip.clone().unwrap_or_default()),
        );
    }
    ui::card(kids).gap(8.0)
}
