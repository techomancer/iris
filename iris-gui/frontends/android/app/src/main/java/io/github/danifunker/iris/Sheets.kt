package io.github.danifunker.iris

import android.graphics.Bitmap
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawingPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import kotlinx.coroutines.delay
import org.json.JSONObject

/** Every sheet that is open, in the order one opens from another. */
@Composable
fun Sheets() {
    Iris.section("settings")?.let { Settings(it) }
    Iris.section("prefs")?.let { Preferences(it) }
    Iris.section("new-machine")?.let { NewMachine(it) }
    Iris.section("create-disk")?.let { CreateDisk(it) }
    Iris.section("net")?.let { Network(it) }
    Iris.section("serial")?.let { Serial(it) }
    Iris.section("camera")?.let { Camera(it) }
    Iris.section("bench")?.let { Benchmark(it) }
    Iris.section("browser")?.let { Browser(it) }
    Iris.section("help")?.let { Help(it) }
}

/** A panel over the app; the whole window where that is small. */
@Composable
private fun Sheet(name: String, title: String, width: Dp = 640.dp, tall: Boolean = false, body: @Composable ColumnScope.() -> Unit) {
    val close = { Iris.act("close", name) }
    Dialog(close, DialogProperties(dismissOnClickOutside = false, usePlatformDefaultWidth = false, decorFitsSystemWindows = false)) {
        BoxWithConstraints(Modifier.fillMaxSize().safeDrawingPadding().imePadding(), Alignment.Center) {
            val small = maxWidth < 600.dp || maxHeight < 480.dp
            val size = when {
                small -> Modifier.fillMaxSize()
                tall -> Modifier.padding(24.dp).widthIn(max = width).fillMaxSize()
                else -> Modifier.padding(24.dp).widthIn(max = width).fillMaxWidth()
            }
            Surface(size, if (small) MaterialTheme.shapes.extraSmall else MaterialTheme.shapes.extraLarge, tonalElevation = 2.dp) {
                Column {
                    Row(Modifier.padding(start = 24.dp, top = 8.dp, end = 8.dp), verticalAlignment = Alignment.CenterVertically) {
                        Text(title, Modifier.weight(1f), maxLines = 1, overflow = TextOverflow.Ellipsis, style = MaterialTheme.typography.titleLarge)
                        SymbolButton("\u2715", Iris.word("common-close"), close)
                    }
                    body()
                }
            }
        }
    }
}

/** The part of a sheet that scrolls. */
@Composable
private fun ColumnScope.Scrolling(content: @Composable ColumnScope.() -> Unit) = Column(
    Modifier.weight(1f, false).fillMaxWidth().verticalScroll(rememberScrollState()).padding(24.dp, 12.dp),
    Arrangement.spacedBy(8.dp),
    content = content,
)

@Composable
private fun Buttons(content: @Composable () -> Unit) = Row(
    Modifier.fillMaxWidth().padding(16.dp, 8.dp),
    Arrangement.spacedBy(8.dp, Alignment.End),
    Alignment.CenterVertically,
) { content() }

@Composable
private fun Settings(s: JSONObject) = Sheet("settings", s.getString("title"), 960.dp, tall = true) {
    val pages = s.getJSONArray("sections").objects()
    if (pages.isEmpty()) {
        Text(s.getString("empty"), Modifier.padding(24.dp))
        return@Sheet
    }
    var page by remember(s.getLong("asked")) { mutableStateOf(s.getString("page")) }
    val shown = pages.firstOrNull { it.getString("id") == page } ?: pages.first()
    fun go(id: String) {
        Iris.flush()
        page = id
    }
    @Composable
    fun Content() {
        key(shown.getString("id")) {
            Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(24.dp, 12.dp)) {
                shown.str("summary")?.takeIf { it.isNotEmpty() }?.let {
                    Text(it, Modifier.padding(bottom = 12.dp), MaterialTheme.colorScheme.onSurfaceVariant)
                }
                Fields(shown.getJSONArray("fields").objects())
            }
        }
    }
    BoxWithConstraints(Modifier.weight(1f)) {
        if (maxWidth >= 600.dp) {
            Row {
                LazyColumn(Modifier.width(220.dp).fillMaxHeight().padding(8.dp)) {
                    itemsIndexed(pages) { _, p ->
                        val on = p === shown
                        val back = if (on) MaterialTheme.colorScheme.secondaryContainer else Color.Transparent
                        Row(
                            Modifier.fillMaxWidth().clip(MaterialTheme.shapes.large).background(back).clickable { go(p.getString("id")) }.padding(12.dp),
                            Arrangement.spacedBy(12.dp),
                            Alignment.CenterVertically,
                        ) {
                            Glyph(p.getString("icon"), 20.dp)
                            Text(p.getString("title"))
                        }
                    }
                }
                Content()
            }
        } else {
            Column {
                Row(Modifier.horizontalScroll(rememberScrollState()).padding(horizontal = 16.dp), Arrangement.spacedBy(8.dp)) {
                    for (p in pages) FilterChip(p === shown, { go(p.getString("id")) }, { Text(p.getString("title")) })
                }
                Content()
            }
        }
    }
}

@Composable
private fun Preferences(p: JSONObject) = Sheet("prefs", p.getString("title")) {
    Scrolling {
        for (g in p.getJSONArray("groups").objects()) {
            Text(g.getString("title"), Modifier.padding(top = 8.dp), MaterialTheme.colorScheme.primary, style = MaterialTheme.typography.titleSmall)
            Fields(g.getJSONArray("fields").objects())
        }
    }
}

@Composable
private fun NewMachine(w: JSONObject) = Sheet("new-machine", w.getString("title")) {
    Row(Modifier.padding(24.dp, 4.dp), Arrangement.spacedBy(16.dp), Alignment.CenterVertically) {
        w.str("icon")?.let { Glyph(it, 48.dp) }
        Text(w.getString("heading"), style = MaterialTheme.typography.titleMedium)
    }
    key(w.getInt("step")) {
        Scrolling {
            Fields(w.getJSONArray("fields").objects())
            val summary = w.getJSONArray("summary")
            for (i in 0 until summary.length()) {
                val (label, value) = summary.getJSONArray(i).strings()
                Row(Modifier.fillMaxWidth(), Arrangement.spacedBy(16.dp)) {
                    Text(label, Modifier.weight(1f), MaterialTheme.colorScheme.onSurfaceVariant)
                    Text(value, Modifier.weight(2f))
                }
            }
        }
    }
    val next = w.getJSONObject("next")
    next.str("why")?.let { Text(it, Modifier.padding(horizontal = 24.dp), MaterialTheme.colorScheme.onSurfaceVariant) }
    Buttons {
        w.optJSONObject("back")?.let { b -> TextButton({ Iris.press(b.getString("id")) }) { Text(b.getString("label")) } }
        Button({ Iris.press(next.getString("id")) }, enabled = next.optBoolean("enabled")) { Text(next.getString("label")) }
    }
}

@Composable
private fun Progress(job: JSONObject) = Column(Modifier.fillMaxWidth()) {
    Text(job.getString("text"))
    val done = Modifier.fillMaxWidth().padding(vertical = 8.dp)
    if (job.isNull("fraction")) LinearProgressIndicator(done) else LinearProgressIndicator({ job.getDouble("fraction").toFloat() }, done)
}

@Composable
private fun CreateDisk(d: JSONObject) = Sheet("create-disk", d.getString("title")) {
    val job = d.optJSONObject("job")
    Scrolling {
        Fields(d.getJSONArray("fields").objects())
        job?.let { Progress(it) }
    }
    Buttons {
        val create = d.getJSONObject("create")
        if (job != null) TextButton({ Iris.press(d.getString("cancel")) }) { Text(Iris.word("common-cancel")) }
        Button({ Iris.press(create.getString("id")) }, enabled = create.optBoolean("enabled")) { Text(create.getString("label")) }
    }
}

@Composable
private fun Network(n: JSONObject) = Sheet("net", n.getString("title")) {
    Scrolling { for (l in n.getJSONArray("lines").objects()) WordsLine(l) }
    n.optJSONObject("adopt")?.let { a -> Buttons { Button({ Iris.press(a.getString("id")) }) { Text(a.getString("label")) } } }
}

@Composable
private fun Help(h: JSONObject) = Sheet("help", h.getString("title"), 720.dp) {
    Scrolling { for (l in h.getJSONArray("lines").objects()) WordsLine(l) }
}

@Composable
private fun Serial(s: JSONObject) = Sheet("serial", s.getString("title"), 900.dp, tall = true) {
    val scroll = rememberScrollState()
    val text = s.getString("text")
    // The end stays in view unless the user went back to read.
    var end by remember { mutableStateOf(true) }
    LaunchedEffect(scroll.isScrollInProgress) { if (!scroll.isScrollInProgress) end = scroll.value >= scroll.maxValue - 40 }
    LaunchedEffect(text, scroll.maxValue) { if (end) scroll.scrollTo(scroll.maxValue) }
    SelectionContainer(Modifier.weight(1f).fillMaxWidth().padding(12.dp).background(Color.Black).verticalScroll(scroll)) {
        Text(text, Modifier.horizontalScroll(rememberScrollState()).padding(8.dp), Color(0xFFD8D8D8), fontFamily = FontFamily.Monospace, style = MaterialTheme.typography.bodySmall)
    }
    Text(
        s.getString("status"),
        Modifier.padding(horizontal = 24.dp),
        if (s.getBoolean("error")) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.onSurfaceVariant,
        style = MaterialTheme.typography.bodySmall,
    )
    var line by remember { mutableStateOf("") }
    fun send() {
        Native.set(s.getString("input"), "t", line)
        line = ""
        end = true
    }
    Row(Modifier.padding(12.dp), Arrangement.spacedBy(8.dp), Alignment.CenterVertically) {
        OutlinedTextField(
            line,
            { line = it },
            Modifier.weight(1f),
            placeholder = { Text(s.getString("hint")) },
            singleLine = true,
            textStyle = TextStyle(MaterialTheme.colorScheme.onSurface, fontFamily = FontFamily.Monospace),
            keyboardOptions = KeyboardOptions(autoCorrectEnabled = false, imeAction = ImeAction.Send),
            keyboardActions = KeyboardActions(onSend = { send() }),
        )
        TextButton({ Iris.press(s.getString("interrupt")) }) { Text("Ctrl+C") }
        TextButton({ Iris.press(s.getString("clear")) }) { Text(s.getString("clearLabel")) }
    }
}

/** The camera the machine would use, live, and why it shows nothing. */
@Composable
private fun Camera(c: JSONObject) = Sheet("camera", c.getString("title")) {
    var picture by remember { mutableStateOf<ImageBitmap?>(null) }
    LaunchedEffect(Unit) {
        while (true) {
            // Width, height, then the pixels.
            Native.camera()?.let { p -> picture = Bitmap.createBitmap(p, 2, p[0], p[0], p[1], Bitmap.Config.ARGB_8888).asImageBitmap() }
            delay(33)
        }
    }
    @Composable
    fun Preview(modifier: Modifier) = Box(modifier.background(Color.Black)) {
        picture?.let { Image(it, c.getString("title"), Modifier.fillMaxSize(), contentScale = ContentScale.FillBounds) }
    }
    @Composable
    fun Status() {
        val colors = MaterialTheme.colorScheme
        Text(c.getString("status"), color = if (c.getBoolean("error")) colors.error else colors.onSurfaceVariant)
    }
    @Composable
    fun Flip(modifier: Modifier = Modifier) {
        val flip = c.getJSONObject("flip")
        Button({ Iris.press(flip.getString("id")) }, modifier) { Text(flip.getString("label")) }
    }
    // The whole picture, 4:3 as VINO's is, always fits: nothing here scrolls.
    BoxWithConstraints(Modifier.weight(1f, false).padding(24.dp, 12.dp)) {
        val apart = Arrangement.spacedBy(12.dp)
        if (maxHeight < 360.dp && maxWidth > maxHeight) {
            // A phone on its side: beside the picture, not under it.
            Row(horizontalArrangement = apart) {
                Preview(Modifier.fillMaxHeight().aspectRatio(4f / 3, true))
                Column(Modifier.weight(1f).verticalScroll(rememberScrollState()), apart) {
                    Status()
                    Flip()
                }
            }
        } else {
            Column(verticalArrangement = apart) {
                Preview(Modifier.weight(1f, false).aspectRatio(4f / 3))
                Status()
                Flip(Modifier.align(Alignment.End))
            }
        }
    }
}

@Composable
private fun Benchmark(b: JSONObject) = Sheet("bench", b.getString("title"), 720.dp) {
    val type = MaterialTheme.typography
    Scrolling {
        Fields(b.getJSONArray("fields").objects())
        Text(b.getString("words"), color = MaterialTheme.colorScheme.onSurfaceVariant)
        if (!b.isNull("progress")) LinearProgressIndicator({ b.getDouble("progress").toFloat() }, Modifier.fillMaxWidth())
        b.optJSONObject("results")?.let { r ->
            @Composable
            fun Table(name: String) {
                for (row in r.getJSONArray(name).objects()) {
                    Row(Modifier.fillMaxWidth()) {
                        Column(Modifier.weight(1f)) {
                            Text(row.getString("label"))
                            row.str("note")?.takeIf { it.isNotEmpty() }?.let { Text(it, style = type.bodySmall) }
                        }
                        Text(row.getString("value"), style = type.titleSmall)
                    }
                }
            }
            Table("headline")
            Text(r.getString("categoriesTitle"), style = type.titleSmall)
            Table("categories")
            for (c in r.getJSONArray("caveats").strings()) Text(c, color = MaterialTheme.colorScheme.tertiary)
            Text(r.getString("machineTitle"), style = type.titleSmall)
            Table("machine")
        }
        val text = b.getString("text")
        if (text.isNotEmpty()) {
            Text(b.getString("detailsTitle"), style = type.titleSmall)
            SelectionContainer {
                Text(text, Modifier.horizontalScroll(rememberScrollState()), fontFamily = FontFamily.Monospace, style = type.bodySmall)
            }
        }
    }
    Buttons {
        val (save, start) = b.getJSONObject("save") to b.getJSONObject("start")
        TextButton({ Iris.press(save.getString("id")) }, enabled = save.optBoolean("enabled")) { Text(save.getString("label")) }
        Button({ Iris.press(start.getString("id")) }, enabled = start.optBoolean("enabled")) { Text(start.getString("label")) }
    }
}

// ---- The disk browser --------------------------------------------------------------------

@Composable
private fun Browser(b: JSONObject) {
    Sheet("browser", b.getString("title"), 960.dp, tall = true) {
        val editor = b.optJSONObject("editor")
        if (editor != null) Editor(editor) else Files(b)
    }
}

@Composable
private fun ColumnScope.Files(b: JSONObject) {
    val quiet = MaterialTheme.colorScheme.onSurfaceVariant
    val small = MaterialTheme.typography.bodySmall
    Row(Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()).padding(horizontal = 12.dp), verticalAlignment = Alignment.CenterVertically) {
        var open by remember { mutableStateOf(false) }
        Box {
            TextButton({ open = true }) { Text(b.getString("partition") + "  \u25be") }
            DropdownMenu(open, { open = false }) {
                for (p in b.getJSONArray("partitions").objects()) {
                    DropdownMenuItem(
                        { Column { Text(p.getString("label")); Text(p.getString("detail"), style = small) } },
                        enabled = p.optBoolean("enabled"),
                        onClick = { open = false; Iris.command(p.getString("id")) },
                        trailingIcon = if (p.optBoolean("checked")) ({ Text("\u2713") }) else null,
                    )
                }
            }
        }
        for (d in b.getJSONArray("path").objects()) {
            Text("/", color = quiet)
            TextButton({ Iris.command(d.getString("id")) }) { Text(d.getString("label")) }
        }
    }
    Row(Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()).padding(horizontal = 12.dp), verticalAlignment = Alignment.CenterVertically) {
        for (t in b.getJSONArray("tools").objects()) {
            if (t.optBoolean("rule")) {
                Box(Modifier.width(12.dp))
                continue
            }
            Tip(listOfNotNull(t.getString("label"), t.str("why")).joinToString("\n")) {
                IconButton({ Iris.command(t.getString("id")) }, enabled = t.optBoolean("enabled")) {
                    Glyph(t.getString("icon"), label = t.getString("label"))
                }
            }
        }
        val endings = b.getJSONObject("endings")
        Text(endings.getString("label"), Modifier.padding(horizontal = 12.dp), style = small)
        Switch(endings.optBoolean("on"), { Native.set(endings.getString("id"), "b", it.toString()) })
    }
    b.str("error")?.let { Text(it, Modifier.padding(24.dp, 4.dp), MaterialTheme.colorScheme.error) }
    b.str("notice")?.let { Text(it, Modifier.padding(24.dp, 4.dp), quiet) }
    val offers = b.getJSONArray("offers").objects()
    if (offers.isNotEmpty()) FlowRow(Modifier.padding(horizontal = 12.dp)) { for (o in offers) CommandButton(o) }
    HorizontalDivider()
    val rows = b.getJSONArray("rows").objects()
    val chosen = b.getJSONArray("selection").let { a -> List(a.length()) { a.getInt(it) } }
    // Where a run of rows chosen with one long press begins.
    var several by remember { mutableIntStateOf(0) }
    if (chosen.isEmpty()) several = 0
    LazyColumn(Modifier.weight(1f).fillMaxWidth()) {
        if (rows.isEmpty()) item { Text(b.str("empty").orEmpty(), Modifier.padding(24.dp), quiet) }
        itemsIndexed(rows) { i, r ->
            val on = i in chosen
            fun select(list: List<Int>) = Iris.act("browser-select", list.joinToString(","))
            Row(
                Modifier
                    .fillMaxWidth()
                    .background(if (on) MaterialTheme.colorScheme.secondaryContainer else Color.Transparent)
                    .combinedClickable(
                        // A long press starts choosing several; a tap then adds to them.
                        onLongClick = { several = 1; select(chosen + i) },
                        onDoubleClick = null,
                    ) {
                        when {
                            several > 0 -> select(if (on) chosen - i else chosen + i)
                            r.optBoolean("folder") || on -> Iris.act("browser-activate", "$i")
                            else -> select(listOf(i))
                        }
                    }
                    .padding(24.dp, 8.dp),
                Arrangement.spacedBy(16.dp),
                Alignment.CenterVertically,
            ) {
                Glyph(r.getString("icon"))
                Column {
                    Text(r.getString("name"))
                    Text(r.getString("detail"), color = quiet, style = small)
                }
            }
        }
    }
    b.optJSONObject("job")?.let { j ->
        Column(Modifier.padding(24.dp, 8.dp)) {
            Progress(j)
            j.str("cancel")?.let { id -> TextButton({ Iris.command(id) }) { Text(Iris.word("common-cancel")) } }
        }
    }
}

@Composable
private fun ColumnScope.Editor(e: JSONObject) {
    var text by remember(e.getString("name")) { mutableStateOf(e.getString("text")) }
    Text(e.getString("name") + "   " + e.getString("info"), Modifier.padding(24.dp, 4.dp), style = MaterialTheme.typography.bodySmall)
    OutlinedTextField(
        text,
        {
            text = it
            Iris.edit("editor") { Native.act("editor", it) }
        },
        Modifier.weight(1f).fillMaxWidth().padding(12.dp),
        readOnly = e.optBoolean("readOnly"),
        textStyle = TextStyle(MaterialTheme.colorScheme.onSurface, fontFamily = FontFamily.Monospace),
        keyboardOptions = KeyboardOptions(autoCorrectEnabled = false),
    )
    Buttons {
        CommandButton(e.getJSONObject("close"))
        CommandButton(e.getJSONObject("save"))
    }
}
