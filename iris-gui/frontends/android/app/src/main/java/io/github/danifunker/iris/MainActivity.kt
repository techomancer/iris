package io.github.danifunker.iris

import android.content.ActivityNotFoundException
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.hardware.input.InputManager
import android.net.Uri
import android.os.Bundle
import android.provider.DocumentsContract
import android.view.InputDevice
import android.view.WindowManager
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.runtime.LaunchedEffect
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import java.io.File
import org.json.JSONObject

/**
 * The one window. It can be closed and made anew while the app and its
 * machine live on in [Iris].
 */
class MainActivity : ComponentActivity(), InputManager.InputDeviceListener {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        Iris.start(this)
        setContent {
            IrisTheme {
                val main = Iris.section("main")
                val full = main?.optBoolean("fullScreen") == true
                val running = main?.optBoolean("running") == true
                LaunchedEffect(full) { showBars(!full) }
                LaunchedEffect(running) { keepOn(running) }
                IrisApp()
            }
        }
        getSystemService(InputManager::class.java).registerInputDeviceListener(this, null)
        lookForMouse()
        if (savedInstanceState == null) Incoming.take(this, intent)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        Incoming.take(this, intent)
    }

    override fun onDestroy() {
        getSystemService(InputManager::class.java).unregisterInputDeviceListener(this)
        super.onDestroy()
    }

    override fun onStart() {
        super.onStart()
        Iris.cancel(leave)
        Iris.onEvent = ::event
        Iris.act("foreground")
    }

    /**
     * Off the screen, not merely beside another window: Android may end the
     * app from now on. The file picker covers IRIS too, but comes back.
     */
    override fun onStop() {
        super.onStop()
        Iris.onEvent = null
        if (isChangingConfigurations) return
        if (Iris.picking) Iris.later(PICKER_PATIENCE, leave) else leave.run()
    }

    private val leave = Runnable {
        if (Iris.running) SuspendService.start(applicationContext)
        Iris.act("background")
    }

    override fun onWindowFocusChanged(hasFocus: Boolean) {
        super.onWindowFocusChanged(hasFocus)
        Native.act("focus", hasFocus.toString())
    }

    private fun showBars(show: Boolean) {
        val bars = WindowCompat.getInsetsController(window, window.decorView)
        bars.systemBarsBehavior = WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
        if (show) bars.show(WindowInsetsCompat.Type.systemBars()) else bars.hide(WindowInsetsCompat.Type.systemBars())
    }

    private fun keepOn(on: Boolean) {
        val flag = WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON
        if (on) window.addFlags(flag) else window.clearFlags(flag)
    }

    // ---- Things the controllers ask of Android -------------------------------

    private fun event(e: JSONObject) {
        val text = e.getString("text")
        when (e.getString("do")) {
            "toast" -> Toast.makeText(this, text, Toast.LENGTH_LONG).show()
            "copy" -> getSystemService(ClipboardManager::class.java).setPrimaryClip(ClipData.newPlainText("IRIS", text))
            "url" -> view(Uri.parse(text), null)
            "open" -> view(IrisDocuments.uri(this, File(text)), "text/plain")
            "reveal" -> {
                val f = File(text)
                view(IrisDocuments.uri(this, if (f.isDirectory) f else f.parentFile ?: f), DocumentsContract.Document.MIME_TYPE_DIR)
            }
        }
    }

    private fun view(uri: Uri, type: String?) {
        val i = Intent(Intent.ACTION_VIEW).setDataAndType(uri, type)
        if (type != null) i.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_GRANT_WRITE_URI_PERMISSION)
        try {
            startActivity(i)
        } catch (_: ActivityNotFoundException) {
            Toast.makeText(this, Iris.word("android-no-app"), Toast.LENGTH_LONG).show()
        }
    }

    // ---- A mouse or trackpad coming and going ----------------------------------

    private fun lookForMouse() {
        val mouse = InputDevice.getDeviceIds().any { id ->
            val d = InputDevice.getDevice(id)
            d != null && !d.isVirtual && (d.supportsSource(InputDevice.SOURCE_MOUSE) || d.supportsSource(InputDevice.SOURCE_TOUCHPAD))
        }
        Native.act("mouse", mouse.toString())
    }

    override fun onInputDeviceAdded(id: Int) = lookForMouse()
    override fun onInputDeviceRemoved(id: Int) = lookForMouse()
    override fun onInputDeviceChanged(id: Int) = lookForMouse()

    private companion object {
        /** How long the file picker may cover a running machine. */
        const val PICKER_PATIENCE = 120_000L
    }
}
