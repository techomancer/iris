package io.github.danifunker.iris

import android.view.Surface
import androidx.annotation.Keep

/**
 * The native half (iris-gui/frontends/android/src/jni.rs). Everything here is
 * called on the main thread; only [wake] comes from any.
 */
@Keep
object Native {
    init {
        System.loadLibrary("iris_android")
    }

    /** Start over the library in [data], or join one already running. */
    @JvmStatic external fun start(data: String, cache: String, density: Float)

    /** What changed on screen since the last call, as JSON. */
    @JvmStatic external fun tick(): String

    /** The entries of a menu now, as JSON. */
    @JvmStatic external fun menu(which: String): String

    @JvmStatic external fun command(id: String)
    @JvmStatic external fun act(what: String, arg: String)

    /** A control's new value: its kind ("i", "b", "n", "t") and its text. */
    @JvmStatic external fun set(id: String, kind: String, value: String)
    @JvmStatic external fun answer(question: Long, given: String?)
    @JvmStatic external fun dns(server: String?)

    @JvmStatic external fun surface(head: Int, surface: Surface?, width: Int, height: Int)
    @JvmStatic external fun resize(head: Int, width: Int, height: Int)
    @JvmStatic external fun pointer(x: Float, y: Float, buttons: Int, wheel: Float)
    @JvmStatic external fun motion(dx: Float, dy: Float, buttons: Int, wheel: Float)
    @JvmStatic external fun drag(head: Int, dx: Float, dy: Float)
    @JvmStatic external fun zoom(head: Int, x: Float, y: Float, factor: Float): Boolean
    @JvmStatic external fun key(scan: Int, code: Int, down: Boolean, repeat: Boolean): Boolean
    /** The camera test's next picture: its width, its height, then its pixels as colours. Null when there is no new one. */
    @JvmStatic external fun camera(): IntArray?
    @JvmStatic external fun icon(name: String, size: Int, pixels: IntArray): Boolean

    /** The controllers want a tick. Called from native code, on any thread. */
    @Keep
    @JvmStatic
    fun wake() = Iris.wake()
}
