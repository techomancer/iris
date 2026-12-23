package io.github.danifunker.iris

import android.content.Context
import android.net.Uri
import android.provider.DocumentsContract
import android.provider.DocumentsContract.Document
import java.io.File
import java.io.IOException
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext

/** A copy under way; [size] is 0 when it is not known. */
data class Copying(val name: String, val done: Long, val size: Long)

/**
 * Files picked elsewhere, brought into the app: the emulator needs a path,
 * and Android gives one only for the app's own files. A file that is there
 * already (put in IRIS's folder with the Files app) is used where it is.
 */
object Picking {
    /** Disc images, which nothing writes to: one copy serves every machine. */
    private val discs = setOf("iso", "toast", "cdr")

    private class Item(val uri: Uri, val name: String, val size: Long)

    /** [keep]: a disk or disc a machine will use, not a file passing through. */
    suspend fun files(context: Context, uris: List<Uri>, keep: Boolean): List<File> = withContext(Dispatchers.IO) {
        val into = folder(context, keep)
        uris.map { uri ->
            IrisDocuments.fileOf(context, uri) ?: run {
                val item = item(context, uri)
                val there = File(into, item.name)
                if (keep && there.extension.lowercase() in discs && there.length() == item.size) there
                else copy(context, item, IrisDocuments.free(into, item.name))
            }
        }
    }

    /** A whole folder, for a guest's disk. */
    suspend fun tree(context: Context, tree: Uri): File = withContext(Dispatchers.IO) {
        val top = DocumentsContract.buildDocumentUriUsingTree(tree, DocumentsContract.getTreeDocumentId(tree))
        IrisDocuments.fileOf(context, top) ?: IrisDocuments.free(folder(context, false), item(context, top).name).also {
            folder(context, tree, DocumentsContract.getTreeDocumentId(tree), it)
        }
    }

    private suspend fun folder(context: Context, tree: Uri, id: String, into: File) {
        if (!into.mkdirs()) throw IOException(into.name)
        val children = DocumentsContract.buildChildDocumentsUriUsingTree(tree, id)
        val columns = arrayOf(Document.COLUMN_DOCUMENT_ID, Document.COLUMN_DISPLAY_NAME, Document.COLUMN_MIME_TYPE, Document.COLUMN_SIZE)
        val found = ArrayList<Pair<String, Item?>>()
        val names = ArrayList<String>()
        context.contentResolver.query(children, columns, null, null, null)?.use { c ->
            while (c.moveToNext()) {
                val uri = DocumentsContract.buildDocumentUriUsingTree(tree, c.getString(0))
                val dir = c.getString(2) == Document.MIME_TYPE_DIR
                names += c.getString(1)
                found += c.getString(0) to if (dir) null else Item(uri, c.getString(1), if (c.isNull(3)) 0 else c.getLong(3))
            }
        }
        for ((i, f) in found.withIndex()) {
            val to = IrisDocuments.free(into, names[i])
            val (child, item) = f
            if (item == null) folder(context, tree, child, to) else copy(context, item, to)
        }
    }

    /** Where a machine's disks and discs are kept. */
    fun images(context: Context) = File(Iris.folder(context), "images")

    suspend fun kept(context: Context): Set<String> = withContext(Dispatchers.IO) {
        images(context).list().orEmpty().toSet()
    }

    suspend fun name(context: Context, uri: Uri): String = withContext(Dispatchers.IO) { item(context, uri).name }

    private fun folder(context: Context, keep: Boolean): File {
        val dir =
            if (keep) images(context) else File(context.cacheDir, "imports/${System.nanoTime()}")
        dir.mkdirs()
        return dir
    }

    private fun item(context: Context, uri: Uri): Item {
        val columns = arrayOf(Document.COLUMN_DISPLAY_NAME, Document.COLUMN_SIZE)
        context.contentResolver.query(uri, columns, null, null, null)?.use { c ->
            // Another app's word: a name, never a path.
            if (c.moveToFirst()) return Item(uri, (c.getString(0) ?: "file").substringAfterLast('/'), if (c.isNull(1)) 0 else c.getLong(1))
        }
        return Item(uri, uri.lastPathSegment?.substringAfterLast('/') ?: "file", 0)
    }

    private suspend fun copy(context: Context, item: Item, to: File): File {
        try {
            val from = context.contentResolver.openInputStream(item.uri) ?: throw IOException(item.name)
            from.use { input ->
                to.outputStream().use { output ->
                    val buffer = ByteArray(1 shl 20)
                    var done = 0L
                    while (true) {
                        currentCoroutineContextActive()
                        show(item, done)
                        val n = input.read(buffer)
                        if (n < 0) break
                        output.write(buffer, 0, n)
                        done += n
                    }
                }
            }
            return to
        } catch (e: IOException) {
            to.delete()
            throw e
        } catch (e: CancellationException) {
            to.delete()
            throw e
        }
    }

    private suspend fun currentCoroutineContextActive() = kotlinx.coroutines.currentCoroutineContext().ensureActive()

    private suspend fun show(item: Item, done: Long) = withContext(Dispatchers.Main) {
        Iris.copying = Copying(item.name, done, item.size)
    }
}
