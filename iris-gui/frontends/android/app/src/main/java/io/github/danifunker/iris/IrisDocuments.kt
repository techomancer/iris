package io.github.danifunker.iris

import android.content.Context
import android.database.Cursor
import android.database.MatrixCursor
import android.net.Uri
import android.os.CancellationSignal
import android.os.ParcelFileDescriptor
import android.provider.DocumentsContract
import android.provider.DocumentsContract.Document
import android.provider.DocumentsContract.Root
import android.provider.DocumentsProvider
import android.webkit.MimeTypeMap
import java.io.File
import java.io.FileNotFoundException

/**
 * IRIS's folder in the Files app and every app's file picker: the machines,
 * their disk images, what was exported and what is shared with a guest. The
 * way files get in and out on a system where apps have no paths in common.
 *
 * A document's id is its path in that folder, the folder's own being "/".
 */
class IrisDocuments : DocumentsProvider() {
    private val base: File get() = Iris.folder(requireNotNull(context))

    override fun onCreate() = true

    override fun queryRoots(projection: Array<out String>?): Cursor {
        base.mkdirs()
        val c = MatrixCursor(projection ?: ROOT)
        c.newRow()
            .add(Root.COLUMN_ROOT_ID, "iris")
            .add(Root.COLUMN_DOCUMENT_ID, "/")
            .add(Root.COLUMN_TITLE, context?.getString(R.string.app_name))
            .add(Root.COLUMN_SUMMARY, context?.getString(R.string.documents_summary))
            .add(Root.COLUMN_ICON, R.mipmap.ic_launcher)
            .add(Root.COLUMN_FLAGS, Root.FLAG_SUPPORTS_CREATE or Root.FLAG_SUPPORTS_IS_CHILD or Root.FLAG_LOCAL_ONLY)
            .add(Root.COLUMN_AVAILABLE_BYTES, base.usableSpace)
        return c
    }

    override fun queryDocument(id: String, projection: Array<out String>?): Cursor =
        MatrixCursor(projection ?: DOCUMENT).also { it.row(file(id)) }

    override fun queryChildDocuments(parent: String, projection: Array<out String>?, sort: String?): Cursor {
        val c = MatrixCursor(projection ?: DOCUMENT)
        file(parent).listFiles()?.filter { !it.isHidden }?.sortedBy { it.name.lowercase() }?.forEach { c.row(it) }
        c.setNotificationUri(requireNotNull(context).contentResolver, children(parent))
        return c
    }

    override fun openDocument(id: String, mode: String, signal: CancellationSignal?): ParcelFileDescriptor =
        ParcelFileDescriptor.open(file(id), ParcelFileDescriptor.parseMode(mode))

    override fun createDocument(parent: String, type: String, name: String): String {
        val f = free(file(parent), name)
        val made = if (type == Document.MIME_TYPE_DIR) f.mkdir() else f.createNewFile()
        if (!made) throw FileNotFoundException(name)
        changed(parent)
        return id(f)
    }

    override fun deleteDocument(id: String) {
        if (!file(id).deleteRecursively()) throw FileNotFoundException(id)
        revokeDocumentPermission(id)
        changed(id(requireNotNull(file(id).parentFile)))
    }

    override fun renameDocument(id: String, name: String): String {
        val old = file(id)
        val dir = requireNotNull(old.parentFile)
        val new = free(dir, name)
        if (!old.renameTo(new)) throw FileNotFoundException(name)
        changed(id(dir))
        return id(new)
    }

    override fun isChildDocument(parent: String, id: String): Boolean = file(id).startsWith(file(parent))

    /** The file of an id, which other apps give: nothing outside the folder. */
    private fun file(id: String): File {
        val root = base.canonicalFile
        val f = File(root, id).canonicalFile
        if (!f.startsWith(root) || !(f == root || f.exists() || f.parentFile?.exists() == true)) throw FileNotFoundException(id)
        return f
    }

    private fun id(f: File): String = id(requireNotNull(context), f)

    private fun children(parent: String): Uri = DocumentsContract.buildChildDocumentsUri(authority(requireNotNull(context)), parent)

    private fun changed(parent: String) {
        context?.contentResolver?.notifyChange(children(parent), null)
    }

    private fun MatrixCursor.row(f: File) {
        val top = f.canonicalFile == base.canonicalFile
        val dir = f.isDirectory
        var flags = if (dir) Document.FLAG_DIR_SUPPORTS_CREATE else Document.FLAG_SUPPORTS_WRITE
        if (!top) flags = flags or Document.FLAG_SUPPORTS_DELETE or Document.FLAG_SUPPORTS_RENAME
        newRow()
            .add(Document.COLUMN_DOCUMENT_ID, id(f))
            .add(Document.COLUMN_DISPLAY_NAME, if (top) context?.getString(R.string.app_name) else f.name)
            .add(Document.COLUMN_MIME_TYPE, if (dir) Document.MIME_TYPE_DIR else type(f))
            .add(Document.COLUMN_SIZE, if (dir) null else f.length())
            .add(Document.COLUMN_LAST_MODIFIED, f.lastModified())
            .add(Document.COLUMN_FLAGS, flags)
    }

    private fun type(f: File): String =
        if (f.extension == "toml") "text/plain"
        else MimeTypeMap.getSingleton().getMimeTypeFromExtension(f.extension.lowercase()) ?: "application/octet-stream"

    companion object {
        private val ROOT = arrayOf(
            Root.COLUMN_ROOT_ID, Root.COLUMN_DOCUMENT_ID, Root.COLUMN_TITLE, Root.COLUMN_SUMMARY, Root.COLUMN_ICON,
            Root.COLUMN_FLAGS, Root.COLUMN_AVAILABLE_BYTES,
        )
        private val DOCUMENT = arrayOf(
            Document.COLUMN_DOCUMENT_ID, Document.COLUMN_DISPLAY_NAME, Document.COLUMN_MIME_TYPE, Document.COLUMN_SIZE,
            Document.COLUMN_LAST_MODIFIED, Document.COLUMN_FLAGS,
        )

        private fun authority(context: Context) = context.packageName + ".documents"

        private fun id(context: Context, f: File): String =
            "/" + f.canonicalFile.relativeTo(Iris.folder(context).canonicalFile).path

        fun uri(context: Context, f: File): Uri = DocumentsContract.buildDocumentUri(authority(context), id(context, f))

        /** The file behind a picked document that is one of ours already. */
        fun fileOf(context: Context, uri: Uri): File? {
            if (uri.authority != authority(context)) return null
            val f = File(Iris.folder(context), DocumentsContract.getDocumentId(uri))
            return f.takeIf { it.exists() }
        }

        /** [name] in [dir], numbered when there is one already. */
        fun free(dir: File, name: String): File {
            val clean = name.replace('/', '_').trim().ifEmpty { "file" }.let { if (it.startsWith(".")) "_$it" else it }
            val (stem, end) = clean.lastIndexOf('.').let { if (it > 0) clean.take(it) to clean.drop(it) else clean to "" }
            return generateSequence(1) { it + 1 }
                .map { File(dir, if (it == 1) clean else "$stem $it$end") }
                .first { !it.exists() }
        }
    }
}
