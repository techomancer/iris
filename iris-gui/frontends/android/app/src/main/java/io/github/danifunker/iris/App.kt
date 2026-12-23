package io.github.danifunker.iris

import android.graphics.BitmapFactory
import androidx.activity.compose.BackHandler
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.ime
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.DrawerValue
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.LocalContentColor
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalDrawerSheet
import androidx.compose.material3.ModalNavigationDrawer
import androidx.compose.material3.OutlinedCard
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.rememberDrawerState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import java.io.File
import java.text.DateFormat
import java.util.Date
import kotlinx.coroutines.launch
import org.json.JSONObject

/** Library and machine beside each other where there is room, else a drawer. */
private val WIDE = 840.dp

@Composable
fun IrisApp() {
    val main = Iris.section("main") ?: return
    val running = main.optBoolean("running")
    val full = main.optBoolean("fullScreen")
    val drawer = rememberDrawerState(DrawerValue.Closed)
    val scope = rememberCoroutineScope()
    var beside by rememberSaveable { mutableStateOf(true) }

    Surface(Modifier.fillMaxSize(), color = if (full) Color.Black else MaterialTheme.colorScheme.surface) {
        BoxWithConstraints {
            val wide = maxWidth >= WIDE
            // The on-screen keyboard leaves little: what is left goes to the guest.
            val typing = running && WindowInsets.ime.getBottom(LocalDensity.current) > 0
            val bars = !full && !typing
            fun library() {
                if (wide) beside = !beside else scope.launch { if (drawer.isOpen) drawer.close() else drawer.open() }
            }
            // Back is a swipe away while a machine runs: it never leaves IRIS then.
            BackHandler(running) { if (full) Iris.act("full-screen", "false") else library() }
            BackHandler(drawer.isOpen) { scope.launch { drawer.close() } }
            // Unfolded with the drawer open: the library is beside now.
            LaunchedEffect(wide) { if (wide) drawer.snapTo(DrawerValue.Closed) }
            ModalNavigationDrawer(
                // Always a sheet, if an empty one: open and closed are the same
                // place for a drawer with no width.
                drawerContent = { ModalDrawerSheet { if (!wide) Library { scope.launch { drawer.close() } } } },
                drawerState = drawer,
                gesturesEnabled = !wide && (drawer.isOpen || !running),
            ) {
                val pad = if (full) Modifier.imePadding() else Modifier.windowInsetsPadding(WindowInsets.safeDrawing)
                Row(Modifier.fillMaxSize().then(pad)) {
                    if (wide && beside && bars) {
                        Box(Modifier.width(290.dp).fillMaxHeight()) { Library {} }
                    }
                    Column(Modifier.weight(1f)) {
                        if (bars) TopBar(main, ::library)
                        Box(Modifier.weight(1f).fillMaxWidth()) {
                            if (running) Guest(main, full, typing) else Overview()
                        }
                        if (bars) StatusBar()
                    }
                }
            }
        }
    }
    Sheets()
    Questions()
}

// ---- The top bar ----------------------------------------------------------------

@Composable
private fun TopBar(main: JSONObject, library: () -> Unit) {
    BoxWithConstraints {
        val most = maxWidth - 260.dp
        Row(Modifier.fillMaxWidth().padding(horizontal = 4.dp), verticalAlignment = Alignment.CenterVertically) {
            SymbolButton("\u2630", Iris.word("android-library"), library)
            Text(
                main.getString("title"),
                Modifier.weight(1f).padding(horizontal = 8.dp),
                maxLines = 1,
                overflow = TextOverflow.Ellipsis,
                style = MaterialTheme.typography.titleMedium,
            )
            // The machine's name keeps some room; the buttons scroll in the rest.
            Row(Modifier.widthIn(max = most).horizontalScroll(rememberScrollState())) {
                for (t in main.getJSONArray("toolbar").objects()) ToolButton(t)
            }
            MenuButton("\u22ee", Iris.word("android-more"), "more")
        }
    }
}

@Composable
fun MenuButton(symbol: String, label: String, which: String) {
    var open by remember { mutableStateOf(false) }
    Box {
        SymbolButton(symbol, label) { open = true }
        CommandMenu(if (open) which else null) { open = false }
    }
}

@Composable
private fun ToolButton(t: JSONObject) {
    val held = t.str("held")
    if (held != null) return HeldButton(t, held)
    var open by remember { mutableStateOf(false) }
    val menu = t.has("menu")
    Box {
        val label = listOfNotNull(t.getString("label"), t.str("why")).joinToString("\n")
        Tip(label) {
            val on = t.optBoolean("enabled", true)
            IconButton({ if (menu) open = true else Iris.command(t.getString("id")) }, enabled = on || menu) {
                Glyph(t.getString("icon"), label = t.getString("label"))
            }
        }
        if (menu) {
            androidx.compose.material3.DropdownMenu(open, { open = false }) { MenuItems(t.getJSONArray("menu").objects()) { open = false } }
        }
    }
}

/** A tool button with a second action, [held], on a long press; that leaves no room for the hint others show then. */
@Composable
private fun HeldButton(t: JSONObject, held: String) {
    val on = t.optBoolean("enabled", true)
    Box(
        Modifier.size(48.dp).clip(CircleShape)
            .combinedClickable(enabled = on, role = Role.Button, onLongClick = { Iris.command(held) }) { Iris.command(t.getString("id")) },
        Alignment.Center,
    ) {
        val tint = LocalContentColor.current
        Glyph(t.getString("icon"), tint = if (on) tint else tint.copy(alpha = 0.38f), label = t.getString("label"))
    }
}

// ---- The library -------------------------------------------------------------------

@Composable
private fun Library(onPick: () -> Unit) {
    Column(Modifier.fillMaxSize()) {
        LazyColumn(Modifier.weight(1f).fillMaxWidth()) {
            for (g in Iris.list("library")) {
                val folder = g.str("folder")
                item { GroupTitle(g, folder) }
                if (!g.optBoolean("collapsed")) {
                    for (m in g.getJSONArray("rows").objects()) item { MachineRow(m, onPick) }
                }
            }
        }
        HorizontalDivider()
        Row(Modifier.padding(4.dp)) {
            TextButton({ onPick(); Iris.command("menu.new-machine") }) { Text(Iris.word("tb-new-machine")) }
            TextButton({ Iris.command("menu.new-folder") }) { Text(Iris.word("mb-new-folder")) }
        }
    }
}

@Composable
private fun GroupTitle(g: JSONObject, folder: String?) {
    var open by remember { mutableStateOf(false) }
    val toggle = if (folder != null) Modifier.clickable { Iris.act("toggle-folder", folder) } else Modifier
    Row(toggle.fillMaxWidth().padding(start = 16.dp, top = 8.dp), verticalAlignment = Alignment.CenterVertically) {
        val mark = if (folder == null) "" else if (g.optBoolean("collapsed")) "\u25b8 " else "\u25be "
        Text(
            mark + g.getString("title"),
            Modifier.weight(1f).padding(vertical = 8.dp),
            MaterialTheme.colorScheme.primary,
            style = MaterialTheme.typography.labelLarge,
        )
        if (folder != null) {
            Box {
                SymbolButton("\u22ee", Iris.word("android-more")) { open = true }
                androidx.compose.material3.DropdownMenu(open, { open = false }) {
                    for ((word, act) in listOf("mb-rename" to "rename-folder", "mb-delete" to "delete-folder")) {
                        androidx.compose.material3.DropdownMenuItem(
                            { Text(Iris.word(word)) },
                            { open = false; Iris.act(act, folder) },
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun MachineRow(m: JSONObject, onPick: () -> Unit) {
    var menu by remember { mutableStateOf(false) }
    val name = m.getString("name")
    val c = MaterialTheme.colorScheme
    val back = if (m.optBoolean("selected")) c.secondaryContainer else Color.Transparent
    Box {
        Row(
            Modifier
                .padding(horizontal = 8.dp)
                .clip(MaterialTheme.shapes.large)
                .background(back)
                .combinedClickable(onLongClick = { menu = true }) { Iris.act("select", name); onPick() }
                .padding(start = 12.dp, top = 6.dp, bottom = 6.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            Glyph(m.getString("icon"), 32.dp)
            Column(Modifier.weight(1f)) {
                Text(name, maxLines = 1, overflow = TextOverflow.Ellipsis)
                Text(m.getString("subtitle"), color = c.onSurfaceVariant, maxLines = 1, style = MaterialTheme.typography.bodySmall)
            }
            val problem = m.str("problem")
            if (problem != null) Tip(problem) { Dot(c.error) } else if (m.optBoolean("running")) Dot(RUNNING)
            SymbolButton("\u22ee", Iris.word("android-more")) { menu = true }
        }
        CommandMenu(if (menu) "machine:$name" else null) { menu = false }
    }
}

private val RUNNING = Color(0xFF2E9E4F)
private val WRITING = Color(0xFFD98200)

@Composable
private fun Dot(color: Color) = Box(Modifier.size(10.dp).clip(CircleShape).background(color))

// ---- The selected machine -------------------------------------------------------------

/** A saved picture, read again when its file changed. */
@Composable
private fun Picture(p: JSONObject?, modifier: Modifier) {
    val image = remember(p?.toString()) {
        p?.str("path")?.let { path -> if (File(path).exists()) BitmapFactory.decodeFile(path)?.asImageBitmap() else null }
    }
    if (image != null) Image(image, null, modifier, contentScale = ContentScale.Fit)
}

@Composable
private fun Overview() {
    val o = Iris.section("overview")
    if (o == null) {
        Column(Modifier.fillMaxSize(), Arrangement.Center, Alignment.CenterHorizontally) {
            Text(Iris.word("android-no-machine"), Modifier.padding(24.dp))
            Button({ Iris.command("menu.new-machine") }) { Text(Iris.word("tb-new-machine")) }
        }
        return
    }
    val type = MaterialTheme.typography
    val quiet = MaterialTheme.colorScheme.onSurfaceVariant
    Column(
        Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(24.dp),
        Arrangement.spacedBy(16.dp),
        Alignment.CenterHorizontally,
    ) {
        Column(Modifier.widthIn(max = 760.dp).fillMaxWidth(), Arrangement.spacedBy(16.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(16.dp)) {
                Glyph(o.getString("icon"), 64.dp)
                Column(Modifier.weight(1f)) {
                    Text(o.getString("name"), style = type.headlineSmall)
                    Text(o.getString("spec"), color = quiet)
                    o.str("state")?.let { Text(it, color = quiet, style = type.bodySmall) }
                }
            }
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                val start = o.getJSONObject("start")
                Tip(start.str("why")) {
                    Button({ Iris.command(start.getString("id")) }, enabled = start.optBoolean("enabled")) { Text(start.getString("label")) }
                }
                CommandButton(o.getJSONObject("settings"))
            }
            for (w in o.getJSONArray("warnings").objects()) {
                val color = if (w.getString("level") == "error") MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.tertiary
                Text(w.getString("text"), color = color)
            }
            Picture(o.optJSONObject("preview"), Modifier.fillMaxWidth().heightIn(max = 360.dp))
            Text(Iris.word("ov-details"), style = type.titleMedium)
            OutlinedCard(Modifier.fillMaxWidth()) {
                for (r in o.getJSONArray("rows").objects()) {
                    Row(Modifier.fillMaxWidth().padding(16.dp, 10.dp), Arrangement.spacedBy(16.dp), Alignment.CenterVertically) {
                        Glyph(r.getString("icon"))
                        Column(Modifier.weight(1f)) {
                            Text(r.getString("label"), color = quiet, style = type.bodySmall)
                            Text(r.getString("value"))
                            r.str("note")?.takeIf { it.isNotEmpty() }?.let { Text(it, color = quiet, style = type.bodySmall) }
                        }
                        for (b in r.getJSONArray("buttons").objects()) CommandButton(b)
                    }
                }
            }
            val states = o.getJSONArray("states").objects()
            if (o.optBoolean("showStates")) Text(Iris.word("ov-saved-states"), style = type.titleMedium)
            if (states.isEmpty() && o.optBoolean("showStates")) Text(Iris.word("ov-no-states"), color = quiet)
            for (s in states) {
                OutlinedCard(Modifier.fillMaxWidth()) {
                    Row(Modifier.padding(12.dp), Arrangement.spacedBy(12.dp), Alignment.CenterVertically) {
                        Picture(s.optJSONObject("picture"), Modifier.size(96.dp, 72.dp))
                        Column(Modifier.weight(1f)) {
                            Text(s.getString("name"))
                            val saved = if (s.isNull("saved")) "" else {
                                DateFormat.getDateTimeInstance(DateFormat.MEDIUM, DateFormat.SHORT).format(Date(s.getLong("saved") * 1000)) + "   "
                            }
                            Text(saved + s.getString("size"), color = quiet, style = type.bodySmall)
                            FlowRow {
                                val buttons = s.getJSONArray("buttons").objects()
                                for (b in buttons) CommandButton(b, danger = b === buttons.last())
                            }
                        }
                    }
                }
            }
        }
    }
}

// ---- The guest's screen ----------------------------------------------------------------

@Composable
private fun Guest(main: JSONObject, full: Boolean, typing: Boolean) {
    val context = LocalContext.current
    val view = remember { GuestView(context, 0) }
    var keys by rememberSaveable { mutableStateOf(!full) }
    val captured = main.optBoolean("captured")
    LaunchedEffect(captured) { if (captured) view.requestPointerCapture() else view.releasePointerCapture() }
    Column(Modifier.fillMaxSize().background(Color.Black)) {
        Row(Modifier.weight(1f)) {
            AndroidView({ view }, Modifier.weight(1f).fillMaxHeight())
            if (main.optBoolean("dual")) AndroidView({ GuestView(it, 1) }, Modifier.weight(1f).fillMaxHeight())
        }
        main.str("overlay")?.let { Text(it, Modifier.fillMaxWidth().padding(8.dp), Color.White) }
        if (keys) KeysBar(main, view, full, typing) { keys = false } else {
            // Out of the way, but never gone: there may be no other keyboard.
            Box(Modifier.fillMaxWidth().height(20.dp).clickable { keys = true }, Alignment.Center) {
                Text("\u2303", color = Color.Gray)
            }
        }
    }
}

@Composable
private fun KeysBar(main: JSONObject, view: GuestView, full: Boolean, typing: Boolean, hide: () -> Unit) {
    var functions by remember { mutableStateOf(false) }
    Surface(tonalElevation = 3.dp) {
        val latched = main.getJSONArray("latched").strings()
        val apart = Arrangement.spacedBy(6.dp)
        @Composable
        fun chip(label: String, on: Boolean = false, act: () -> Unit) = FilterChip(on, act, { Text(label, maxLines = 1) })
        Row(Modifier.fillMaxWidth().padding(horizontal = 8.dp), apart, Alignment.CenterVertically) {
            Row(Modifier.weight(1f).horizontalScroll(rememberScrollState()), apart, Alignment.CenterVertically) {
                chip("Esc") { Iris.command("menu.send-esc") }
                for (l in main.getJSONArray("latches").strings()) chip(l, l in latched) { Iris.act("latch", l) }
                chip("Ctrl+Alt+Del") { Iris.command("menu.send-ctrl-alt-del") }
                chip("F1\u2013F12", functions) { functions = !functions }
                if (functions) for (n in 1..12) chip("F$n") { Iris.act("function-key", "$n") }
                if (Iris.zoomed) {
                    chip(Iris.word("android-actual-size"), true) {
                        Iris.zoomed = false
                        Iris.act("whole-screen")
                    }
                }
                if (full) chip(Iris.word("android-exit-full-screen")) { Iris.act("full-screen", "false") }
            }
            // These stay in sight while the keys scroll beside them.
            if (main.optBoolean("canCapture")) chip(Iris.word("tb-capture"), main.optBoolean("captured")) { Iris.act("capture") }
            chip(Iris.word("android-keyboard"), typing) { view.keyboard(!typing) }
            SymbolButton("\u2304", Iris.word("common-close"), hide)
        }
    }
}

// ---- The status bar ---------------------------------------------------------------------

@Composable
private fun StatusBar() {
    val s = Iris.section("status") ?: return
    val c = MaterialTheme.colorScheme
    Row(Modifier.fillMaxWidth().padding(horizontal = 12.dp, vertical = 2.dp), Arrangement.spacedBy(8.dp), Alignment.CenterVertically) {
        Text(s.getString("text"), Modifier.weight(1f), c.onSurfaceVariant, maxLines = 1, style = MaterialTheme.typography.bodySmall)
        s.optJSONObject("job")?.let { j ->
            Text(j.getString("text"), style = MaterialTheme.typography.bodySmall)
            LinearProgressIndicator({ j.optDouble("fraction", 0.0).toFloat() }, Modifier.width(100.dp))
            j.str("cancel")?.let { id -> TextButton({ Iris.command(id) }) { Text(Iris.word("common-cancel")) } }
        }
        for (l in s.getJSONArray("lights").objects()) {
            var open by remember(l.getString("id")) { mutableStateOf(false) }
            val color = when (l.getString("state")) {
                "off" -> c.outlineVariant
                "active" -> RUNNING
                "writing" -> WRITING
                "fault" -> c.error
                else -> c.onSurfaceVariant
            }
            Box {
                Tip(l.str("label")) {
                    Box(Modifier.clip(CircleShape).clickable(l.optBoolean("menu")) { open = true }.padding(6.dp)) {
                        Glyph(l.getString("icon"), 18.dp, color, l.str("label"))
                    }
                }
                CommandMenu(if (open) "light:" + l.getString("id") else null) { open = false }
            }
        }
    }
}
