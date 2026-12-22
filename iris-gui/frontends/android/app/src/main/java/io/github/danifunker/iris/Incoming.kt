package io.github.danifunker.iris

import android.content.ContentResolver
import android.content.Context
import android.content.Intent
import android.net.Uri
import androidx.core.content.IntentCompat
import org.json.JSONObject

/** A disk image another app sends: Share, or Open with. */
object Incoming {
    /** What the emulator reads; anything else is refused before it is copied. */
    private val images = setOf("img", "raw", "chd", "hda", "dsk", "hdd", "iso", "bin", "toast", "cdr")

    fun take(context: Context, intent: Intent) {
        val uri = when (intent.action) {
            Intent.ACTION_SEND -> IntentCompat.getParcelableExtra(intent, Intent.EXTRA_STREAM, Uri::class.java)
            Intent.ACTION_VIEW -> intent.data
            else -> return
        }
        // Opened again from the recent apps: the image was dealt with then.
        if (intent.flags and Intent.FLAG_ACTIVITY_LAUNCHED_FROM_HISTORY != 0) return
        val app = context.applicationContext
        // Only what the other app may read itself: a file: address could name one of ours.
        if (uri == null || uri.scheme != ContentResolver.SCHEME_CONTENT) return refuse(null)
        startCopy {
            val name = Picking.name(app, uri)
            if (name.substringAfterLast('.', "").lowercase() !in images) return@startCopy refuse(name)
            val had = Picking.kept(app)
            val file = Picking.files(app, listOf(uri), true).first()
            val fresh = file.parentFile == Picking.images(app) && file.name !in had
            Iris.act("offer-image", JSONObject().put("path", file.path).put("fresh", fresh).toString())
        }
    }

    private fun refuse(name: String?) = Iris.act("not-an-image", name.orEmpty())
}
