package io.github.danifunker.iris

import android.content.ActivityNotFoundException
import android.net.Uri
import android.provider.DocumentsContract
import android.text.format.Formatter
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.focus.focusRequester
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.TextRange
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.TextFieldValue
import androidx.compose.ui.unit.dp
import java.io.IOException
import kotlinx.coroutines.Job
import kotlinx.coroutines.MainScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.job
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import org.json.JSONArray
import org.json.JSONObject

/** Copies outlive the window they were started from. */
private val copies = MainScope()
private val oneAtATime = Mutex()
private var copy: Job? = null

/** Copy, after the copy under way if there is one; what fails is told. */
fun startCopy(work: suspend () -> Unit): Job = copies.launch {
    oneAtATime.withLock {
        copy = currentCoroutineContext().job
        try {
            work()
        } catch (e: IOException) {
            Iris.act("copy-failed", e.message ?: e.javaClass.simpleName)
        } catch (e: SecurityException) {
            Iris.act("copy-failed", e.message ?: e.javaClass.simpleName)
        } finally {
            Iris.copying = null
        }
    }
}

/** The question the controllers wait on, if any, and a copy under way. */
@Composable
fun Questions() {
    val copying = Iris.copying
    if (copying != null) {
        AlertDialog(
            onDismissRequest = {},
            title = { Text(Iris.word("android-copying")) },
            text = {
                Column(verticalArrangement = Arrangement.spacedBy(12.dp)) {
                    FileName(copying.name)
                    val far = Modifier.fillMaxWidth()
                    if (copying.size > 0) LinearProgressIndicator({ (copying.done.toFloat() / copying.size).coerceAtMost(1f) }, far)
                    else LinearProgressIndicator(far)
                    val context = LocalContext.current
                    val amounts = listOf(copying.done, copying.size).filter { it > 0 }.map { Formatter.formatFileSize(context, it) }
                    Text(amounts.joinToString(" / "), style = MaterialTheme.typography.bodySmall)
                }
            },
            confirmButton = { TextButton({ copy?.cancel() }) { Text(Iris.word("common-cancel")) } },
        )
    }
    val q = Iris.section("question")
    Picker(q?.takeIf { it.getString("kind") in setOf("files", "folder") })
    when (q?.getString("kind")) {
        "choose" -> Choose(q)
        "text" -> Ask(q)
    }
}

@Composable
private fun Choose(q: JSONObject) {
    val n = q.getLong("n")
    val dangers = q.getJSONArray("destructive").let { a -> List(a.length()) { a.getInt(it) } }
    AlertDialog(
        onDismissRequest = { Native.answer(n, null) },
        title = { Text(q.getString("title")) },
        text = { Column(Modifier.verticalScroll(rememberScrollState())) { Text(q.getString("message")) } },
        confirmButton = {
            FlowRow(Modifier.heightIn(max = 280.dp).verticalScroll(rememberScrollState())) {
                for ((i, c) in q.getJSONArray("choices").strings().withIndex()) {
                    CommandButton(JSONObject().put("label", c), danger = i in dangers) { Native.answer(n, "$i") }
                }
            }
        },
    )
}

@Composable
private fun Ask(q: JSONObject) {
    val n = q.getLong("n")
    val initial = q.str("initial").orEmpty()
    var text by remember(n) { mutableStateOf(TextFieldValue(initial, TextRange(0, initial.length))) }
    val focus = remember { FocusRequester() }
    LaunchedEffect(n) { focus.requestFocus() }
    fun ok() = Native.answer(n, text.text)
    AlertDialog(
        onDismissRequest = { Native.answer(n, null) },
        title = { Text(q.getString("title")) },
        text = {
            Column {
                val message = q.str("message").orEmpty()
                if (message.isNotEmpty()) Text(message, Modifier.padding(bottom = 12.dp))
                val error = q.str("error")
                OutlinedTextField(
                    text,
                    { text = it },
                    Modifier.fillMaxWidth().focusRequester(focus),
                    isError = error != null,
                    supportingText = error?.let { { Text(it) } },
                    singleLine = true,
                    keyboardOptions = KeyboardOptions(autoCorrectEnabled = false, imeAction = ImeAction.Done),
                    keyboardActions = KeyboardActions(onDone = { ok() }),
                )
            }
        },
        confirmButton = { TextButton({ ok() }) { Text(q.getString("ok")) } },
        dismissButton = { TextButton({ Native.answer(n, null) }) { Text(Iris.word("common-cancel")) } },
    )
}

/** Android's file picker, opened once for a question, and the copy after it. */
@Composable
private fun Picker(q: JSONObject?) {
    val context = LocalContext.current.applicationContext
    var asked by rememberSaveable { mutableLongStateOf(0) }
    var keep by rememberSaveable { mutableStateOf(true) }

    fun picked(uris: List<Uri>, tree: Boolean) {
        Iris.picking = false
        val n = asked
        if (uris.isEmpty()) return Native.answer(n, null)
        val keepThem = keep
        var answer: String? = null
        startCopy {
            val files = if (tree) listOf(Picking.tree(context, uris[0])) else Picking.files(context, uris, keepThem)
            answer = JSONArray(files.map { it.path }).toString()
        }.invokeOnCompletion { Iris.later(0) { Native.answer(n, answer) } }
    }
    val one = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { picked(listOfNotNull(it), false) }
    val many = rememberLauncherForActivityResult(ActivityResultContracts.OpenMultipleDocuments()) { picked(it, false) }
    val tree = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocumentTree()) { picked(listOfNotNull(it), true) }

    if (q == null) return
    val n = q.getLong("n")
    LaunchedEffect(n) {
        if (n == asked) return@LaunchedEffect
        asked = n
        keep = q.optBoolean("keep")
        Iris.picking = true
        try {
            when {
                q.getString("kind") == "folder" ->
                    tree.launch(DocumentsContract.buildRootUri("${context.packageName}.documents", "iris"))
                q.optBoolean("multiple") -> many.launch(arrayOf("*/*"))
                else -> one.launch(arrayOf("*/*"))
            }
        } catch (_: ActivityNotFoundException) {
            Iris.picking = false
            Iris.act("toast", Iris.word("android-no-app"))
            Native.answer(n, null)
        }
    }
}
