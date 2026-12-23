//! The calls between Kotlin's `Native` object and the shell.
//!
//! Every call comes on Android's main thread, where the shell lives in a
//! thread-local cell; only the wake goes the other way, from any thread.

use std::cell::RefCell;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use iris_gui_core::controller::app::AppController;
use iris_gui_core::controller::display::DisplayAction;
use iris_gui_core::controller::Notify;
use jni::objects::{JClass, JIntArray, JObject, JString};
use jni::sys::{jboolean, jfloat, jint, jintArray, jlong, jstring};
use jni::{jni_sig, jni_str, Env, EnvUnowned, JavaVM};
use ndk::native_window::NativeWindow;

use crate::screen::Screens;
use crate::shell::{value, Shell};

struct App {
    shell: Shell,
    screens: Screens,
    wake: Arc<Wake>,
}

thread_local! {
    static APP: RefCell<Option<App>> = const { RefCell::new(None) };
}

/// Run `f` on the app; `None` before it has started.
fn with<R>(f: impl FnOnce(&mut App) -> R) -> Option<R> {
    APP.with(|a| a.try_borrow_mut().ok().and_then(|mut a| a.as_mut().map(f)))
}

/// The controllers' way to ask for a tick: Kotlin's `Native.wake`, which
/// posts one to the main thread. One at a time.
struct Wake {
    vm: JavaVM,
    class: jni::refs::Global<JClass<'static>>,
    pending: AtomicBool,
}

impl Notify for Wake {
    fn wake(&self) {
        if self.pending.swap(true, Ordering::AcqRel) {
            return;
        }
        let r = self.vm.attach_current_thread(|env| -> jni::errors::Result<()> {
            env.call_static_method(&self.class, jni_str!("wake"), jni_sig!("()V"), &[])?;
            Ok(())
        });
        if let Err(e) = r {
            self.pending.store(false, Ordering::Release);
            crate::log::write(5, &format!("waking the app: {e}"));
        }
    }
}

/// Run a call's body, throwing what goes wrong at Kotlin.
fn call<'l, T: Default>(env: &mut EnvUnowned<'l>, f: impl FnOnce(&mut Env<'l>) -> jni::errors::Result<T>) -> T {
    env.with_env(f).resolve::<jni::errors::ThrowRuntimeExAndDefault>()
}

fn text(env: &Env<'_>, s: &JString<'_>) -> jni::errors::Result<String> {
    s.try_to_string(env)
}

fn give(env: &mut Env<'_>, s: &str) -> jni::errors::Result<Text> {
    Ok(Text(env.new_string(s)?.into_raw()))
}

/// A string on its way to Kotlin; none is null.
struct Text(jstring);

impl Default for Text {
    fn default() -> Self {
        Self(std::ptr::null_mut())
    }
}

/// An array on its way to Kotlin, or null.
struct Ints(jintArray);

impl Default for Ints {
    fn default() -> Self {
        Self(std::ptr::null_mut())
    }
}

/// Start the app over the library in `data`. Again after the screen was made
/// anew in a process that lived on: everything is sent to it afresh.
#[no_mangle]
pub extern "system" fn Java_io_github_danifunker_iris_Native_start<'l>(
    mut env: EnvUnowned<'l>,
    class: JClass<'l>,
    data: JString<'l>,
    cache: JString<'l>,
    density: jfloat,
) {
    call(&mut env, |env| {
        if with(|a| {
            a.screens.set_density(density);
            a.shell.forget_sent();
        })
        .is_some()
        {
            return Ok(());
        }
        let (data, cache) = (PathBuf::from(text(env, &data)?), PathBuf::from(text(env, &cache)?));
        // Android sets neither for an app, and the defaults are not its own.
        // SAFETY: the first thing done here, before any thread of ours.
        unsafe {
            std::env::set_var("HOME", &data);
            std::env::set_var("TMPDIR", &cache);
        }
        crate::log::start(&cache.join("iris.log"));
        let wake = Arc::new(Wake { vm: env.get_java_vm()?, class: env.new_global_ref(class)?, pending: AtomicBool::new(false) });
        let shell = Shell::new(&data, wake.clone(), (env!("APP_VERSION"), env!("APP_COMMIT")));
        let screens = Screens::new(&shell.app, wake.clone(), density);
        APP.with(|a| *a.borrow_mut() = Some(App { shell, screens, wake }));
        Ok(())
    })
}

#[no_mangle]
pub extern "system" fn Java_io_github_danifunker_iris_Native_tick<'l>(mut env: EnvUnowned<'l>, _: JClass<'l>) -> jstring {
    call(&mut env, |env| {
        let out = with(|a| {
            a.wake.pending.store(false, Ordering::Release);
            let out = a.shell.tick();
            a.screens.refresh(&a.shell.app);
            out
        });
        give(env, out.as_deref().unwrap_or("{}"))
    })
    .0
}

#[no_mangle]
pub extern "system" fn Java_io_github_danifunker_iris_Native_menu<'l>(mut env: EnvUnowned<'l>, _: JClass<'l>, which: JString<'l>) -> jstring {
    call(&mut env, |env| {
        let which = text(env, &which)?;
        let out = with(|a| a.shell.menu(&which));
        give(env, out.as_deref().unwrap_or("[]"))
    })
    .0
}

#[no_mangle]
pub extern "system" fn Java_io_github_danifunker_iris_Native_command<'l>(mut env: EnvUnowned<'l>, _: JClass<'l>, id: JString<'l>) {
    call(&mut env, |env| {
        let id = text(env, &id)?;
        with(|a| a.shell.command(&id));
        Ok(())
    })
}

#[no_mangle]
pub extern "system" fn Java_io_github_danifunker_iris_Native_act<'l>(mut env: EnvUnowned<'l>, _: JClass<'l>, what: JString<'l>, arg: JString<'l>) {
    call(&mut env, |env| {
        let (what, arg) = (text(env, &what)?, text(env, &arg)?);
        with(|a| match what.as_str() {
            "whole-screen" => a.screens.reset_zoom(),
            "describe" => log::info!("drawn: {}", a.screens.describe()),
            _ => a.shell.act(&what, &arg),
        });
        Ok(())
    })
}

#[no_mangle]
pub extern "system" fn Java_io_github_danifunker_iris_Native_set<'l>(
    mut env: EnvUnowned<'l>,
    _: JClass<'l>,
    id: JString<'l>,
    kind: JString<'l>,
    given: JString<'l>,
) {
    call(&mut env, |env| {
        let (id, kind, given) = (text(env, &id)?, text(env, &kind)?, text(env, &given)?);
        if let Some(v) = value(&kind, &given) {
            with(|a| a.shell.set(&id, v));
        }
        Ok(())
    })
}

/// The answer to question `n`; null when it was dismissed.
#[no_mangle]
pub extern "system" fn Java_io_github_danifunker_iris_Native_answer<'l>(mut env: EnvUnowned<'l>, _: JClass<'l>, n: jlong, given: JString<'l>) {
    call(&mut env, |env| {
        let given = if given.is_null() { None } else { Some(text(env, &given)?) };
        with(|a| a.shell.answer(n as u64, given.as_deref()));
        Ok(())
    })
}

/// The host's DNS server, or null while there is no network.
#[no_mangle]
pub extern "system" fn Java_io_github_danifunker_iris_Native_dns<'l>(mut env: EnvUnowned<'l>, _: JClass<'l>, server: JString<'l>) {
    call(&mut env, |env| {
        let server = if server.is_null() { None } else { text(env, &server)?.parse().ok() };
        AppController::set_host_dns(server);
        Ok(())
    })
}

/// A head's surface, or null when Android takes it back.
#[no_mangle]
pub extern "system" fn Java_io_github_danifunker_iris_Native_surface<'l>(
    mut env: EnvUnowned<'l>,
    _: JClass<'l>,
    head: jint,
    surface: JObject<'l>,
    width: jint,
    height: jint,
) {
    call(&mut env, |env| {
        let window = if surface.is_null() {
            None
        } else {
            // SAFETY: this call's own environment, and the Surface Kotlin passed.
            unsafe { NativeWindow::from_surface(env.get_raw().cast(), surface.as_raw().cast()) }
        };
        with(|a| a.screens.set_surface(head.max(0) as usize, window, (width.max(1) as u32, height.max(1) as u32)));
        Ok(())
    })
}

#[no_mangle]
pub extern "system" fn Java_io_github_danifunker_iris_Native_resize<'l>(mut env: EnvUnowned<'l>, _: JClass<'l>, head: jint, width: jint, height: jint) {
    call(&mut env, |_| {
        with(|a| a.screens.resize(head.max(0) as usize, (width.max(1) as u32, height.max(1) as u32)));
        Ok(())
    })
}

/// A touch or the mouse at a view pixel, with the guest buttons it holds.
#[no_mangle]
pub extern "system" fn Java_io_github_danifunker_iris_Native_pointer<'l>(
    mut env: EnvUnowned<'l>,
    _: JClass<'l>,
    x: jfloat,
    y: jfloat,
    buttons: jint,
    wheel: jfloat,
) {
    call(&mut env, |_| {
        with(|a| {
            if let Some(p) = a.screens.pointer((x, y), buttons as u8, wheel, 0.0) {
                a.shell.display(p);
            }
        });
        Ok(())
    })
}

/// The captured mouse's own motion.
#[no_mangle]
pub extern "system" fn Java_io_github_danifunker_iris_Native_motion<'l>(
    mut env: EnvUnowned<'l>,
    _: JClass<'l>,
    dx: jfloat,
    dy: jfloat,
    buttons: jint,
    wheel: jfloat,
) {
    call(&mut env, |_| {
        with(|a| a.shell.display(DisplayAction::Pointer { dx, dy, buttons: buttons as u8, wheel_lines: wheel, wheel_points: 0.0 }));
        Ok(())
    })
}

#[no_mangle]
pub extern "system" fn Java_io_github_danifunker_iris_Native_drag<'l>(mut env: EnvUnowned<'l>, _: JClass<'l>, head: jint, dx: jfloat, dy: jfloat) {
    call(&mut env, |_| {
        with(|a| {
            if let Some(p) = a.screens.drag(head.max(0) as usize, (dx, dy)) {
                a.shell.display(p);
            }
        });
        Ok(())
    })
}

/// A pinch; whether the picture is larger than it was asked to be now.
#[no_mangle]
pub extern "system" fn Java_io_github_danifunker_iris_Native_zoom<'l>(
    mut env: EnvUnowned<'l>,
    _: JClass<'l>,
    head: jint,
    x: jfloat,
    y: jfloat,
    factor: jfloat,
) -> jboolean {
    call(&mut env, |_| {
        Ok(with(|a| {
            a.screens.zoom(head.max(0) as usize, (x, y), factor);
            a.screens.zoomed()
        })
        .unwrap_or(false))
    }) as jboolean
}

/// A key event; whether it was a key the guest has.
#[no_mangle]
pub extern "system" fn Java_io_github_danifunker_iris_Native_key<'l>(
    mut env: EnvUnowned<'l>,
    _: JClass<'l>,
    scan: jint,
    code: jint,
    down: jboolean,
    repeat: jboolean,
) -> jboolean {
    call(&mut env, |_| {
        let Some(k) = crate::keys::guest_key(scan, code) else { return Ok(false) };
        with(|a| a.shell.key(k, down as u8 != 0, repeat as u8 != 0));
        Ok(true)
    }) as jboolean
}

/// The camera test's next picture: its width, its height, then its pixels as
/// Android's colours; null when there is no new one.
#[no_mangle]
pub extern "system" fn Java_io_github_danifunker_iris_Native_camera<'l>(mut env: EnvUnowned<'l>, _: JClass<'l>) -> jintArray {
    call(&mut env, |env| {
        let Some(Some(pixels)) = with(|a| a.shell.camera_picture()) else { return Ok(Ints::default()) };
        let out = env.new_int_array(pixels.len())?;
        out.set_region(env, 0, &pixels)?;
        Ok(Ints(out.into_raw()))
    })
    .0
}

/// Draw the icon `name` into `pixels`, `size` a side, black on nothing: only
/// its opacity is used. Whether there is such an icon.
#[no_mangle]
pub extern "system" fn Java_io_github_danifunker_iris_Native_icon<'l>(
    mut env: EnvUnowned<'l>,
    _: JClass<'l>,
    name: JString<'l>,
    size: jint,
    pixels: JIntArray<'l>,
) -> jboolean {
    call(&mut env, |env| {
        let name = text(env, &name)?;
        let Some(drawn) = draw(&name, size.clamp(1, 1024) as u32) else { return Ok(false) };
        pixels.set_region(env, 0, &drawn)?;
        Ok(true)
    }) as jboolean
}

fn draw(name: &str, size: u32) -> Option<Vec<jint>> {
    use resvg::{tiny_skia, usvg};
    let tree = usvg::Tree::from_str(crate::json::svg(name)?, &usvg::Options::default()).ok()?;
    let mut map = tiny_skia::Pixmap::new(size, size)?;
    let (w, h) = (tree.size().width(), tree.size().height());
    let s = size as f32 / w.max(h);
    let at = tiny_skia::Transform::from_row(s, 0.0, 0.0, s, (size as f32 - w * s) / 2.0, (size as f32 - h * s) / 2.0);
    resvg::render(&tree, at, &mut map.as_mut());
    Some(map.pixels().iter().map(|p| ((p.alpha() as u32) << 24) as jint).collect())
}
