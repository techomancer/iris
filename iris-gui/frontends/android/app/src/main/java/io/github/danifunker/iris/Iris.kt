package io.github.danifunker.iris

import android.content.Context
import android.net.ConnectivityManager
import android.net.LinkProperties
import android.net.Network
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import java.io.File
import java.net.Inet4Address
import org.json.JSONArray
import org.json.JSONObject

/** The entries of a JSON array of objects. */
fun JSONArray?.objects(): List<JSONObject> = if (this == null) emptyList() else List(length()) { getJSONObject(it) }

fun JSONArray?.strings(): List<String> = if (this == null) emptyList() else List(length()) { getString(it) }

/** A string that may be missing or null. */
fun JSONObject.str(name: String): String? = if (isNull(name)) null else getString(name)

/**
 * What the native half says, for Compose, and the loop that asks it.
 *
 * Each section of the screen is a JSON value, replaced when it changed; a
 * composable that reads one is drawn again only then. The app outlives its
 * activity, so all of this does too.
 */
object Iris {
    private val sections = mutableStateMapOf<String, Any>()
    private val main = Handler(Looper.getMainLooper())
    private var started = false
    private var last = 0L

    /** The guest's picture is enlarged by a pinch. */
    var zoomed by mutableStateOf(false)

    /** A file is being copied into the app: its name and how far, 0 to 1. */
    var copying by mutableStateOf<Copying?>(null)

    /** One-shot events (toasts, links) go to the activity on screen. */
    var onEvent: ((JSONObject) -> Unit)? = null
    private val waiting = ArrayDeque<JSONObject>()

    /** A system screen of ours is up (the file picker): not gone, only covered. */
    var picking = false

    /** Android is asking the user for the camera. */
    var askingCamera = false

    /** What was typed and not reported yet, by the control's id. */
    private val edits = LinkedHashMap<String, () -> Unit>()

    /** The folder the Files app shows. */
    fun folder(context: Context) = File(context.filesDir, "iris")

    fun start(context: Context) {
        val app = context.applicationContext
        val density = context.resources.displayMetrics.density
        if (!started) {
            for (name in listOf("images", "exports", "shared")) File(folder(app), name).mkdirs()
            // Copies made for an import that has long ended.
            File(app.cacheDir, "imports").deleteRecursively()
        }
        Native.start(folder(app).path, app.cacheDir.path, density)
        if (started) return
        started = true
        app.getSystemService(ConnectivityManager::class.java).registerDefaultNetworkCallback(
            object : ConnectivityManager.NetworkCallback() {
                override fun onLinkPropertiesChanged(network: Network, link: LinkProperties) =
                    Native.dns(link.dnsServers.firstOrNull { it is Inet4Address }?.hostAddress)

                override fun onLost(network: Network) = Native.dns(null)
            },
        )
        pump()
    }

    fun section(name: String): JSONObject? = sections[name] as? JSONObject

    fun list(name: String): List<JSONObject> = (sections[name] as? JSONArray).objects()

    val running: Boolean get() = section("main")?.optBoolean("running") == true

    /** One of the app's own words (iris-gui/locales). */
    fun word(id: String): String = section("strings")?.optString(id).orEmpty()

    // ---- Reports -----------------------------------------------------------

    /** Remember an edit until [flush], or until it is committed itself. */
    fun edit(id: String, commit: () -> Unit) {
        edits[id] = commit
    }

    fun commit(id: String) {
        edits.remove(id)?.invoke()
    }

    /** Report what is still being typed: a button's work may depend on it. */
    fun flush() {
        while (edits.isNotEmpty()) commit(edits.keys.first())
    }

    fun command(id: String) {
        flush()
        Native.command(id)
    }

    fun act(what: String, arg: String = "") {
        flush()
        Native.act(what, arg)
    }

    fun press(id: String) {
        flush()
        Native.set(id, "b", "true")
    }

    fun menu(which: String): List<JSONObject> = JSONArray(Native.menu(which)).objects()

    // ---- The loop ------------------------------------------------------------

    private val pump = Runnable { pump() }
    private val due = Runnable { pump() }

    /** Tick soon, at most some thirty times a second. */
    fun wake() {
        val wait = last + 30 - SystemClock.uptimeMillis()
        main.postDelayed(pump, wait.coerceIn(0, 30))
    }

    private fun pump() {
        last = SystemClock.uptimeMillis()
        main.removeCallbacks(due)
        val news = JSONObject(Native.tick())
        for (name in news.keys()) {
            when (name) {
                "due" -> main.postDelayed(due, news.getLong(name))
                "events" -> waiting += news.getJSONArray(name).objects()
                else -> if (news.isNull(name)) sections.remove(name) else sections[name] = news.get(name)
            }
        }
        if (!running) zoomed = false
        while (waiting.isNotEmpty()) (onEvent ?: break)(waiting.removeFirst())
    }

    /**
     * The window that was asking for the camera is gone for good, and the
     * answer with it: ask again in the new one.
     */
    fun newWindow() {
        if (!askingCamera) return
        askingCamera = false
        waiting += JSONObject().put("do", "camera").put("text", "")
        wake()
    }

    fun later(delay: Long, work: Runnable) {
        main.postDelayed(work, delay)
    }

    fun cancel(work: Runnable) = main.removeCallbacks(work)
}
