package io.github.danifunker.iris

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedCard
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.focus.onFocusChanged
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import java.time.LocalDateTime
import java.time.ZoneOffset
import java.time.format.DateTimeFormatter
import java.time.format.DateTimeParseException
import kotlin.math.roundToInt
import org.json.JSONObject

/** The fields of a form (iris-gui/frontends/android/src/json.rs), one under another. */
@Composable
fun Fields(list: List<JSONObject>) {
    Column(Modifier.fillMaxWidth(), Arrangement.spacedBy(12.dp)) {
        for ((i, f) in list.withIndex()) key(f.optString("id").ifEmpty { "$i" }) { Field(f) }
    }
}

@Composable
private fun Field(f: JSONObject) {
    val id = f.getString("id")
    val label = f.getString("label")
    val on = f.optBoolean("enabled", true)
    Column(Modifier.fillMaxWidth()) {
        when (f.getString("kind")) {
            "toggle" -> Row(
                Modifier.fillMaxWidth().clickable(on) { Iris.flush(); Native.set(id, "b", (!f.getBoolean("on")).toString()) },
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Text(label, Modifier.weight(1f).padding(end = 16.dp))
                Switch(f.getBoolean("on"), { Iris.flush(); Native.set(id, "b", it.toString()) }, enabled = on)
            }
            "choice" -> Labelled(label) { Choice(f, on) }
            "text" -> TextEdit(
                id, f.optString("value"), label, on, placeholder = f.str("placeholder"), error = f.str("error"),
                type = if (f.optBoolean("digits")) KeyboardType.Number else KeyboardType.Text,
            ) { Native.set(id, "t", it) }
            "number" -> NumberEdit(f, on)
            "datetime" -> {
                val now = clock.format(LocalDateTime.ofEpochSecond(f.getLong("value"), 0, ZoneOffset.UTC))
                TextEdit(id, now, "$label (${f.optString("unit")})", on) { text ->
                    val at = try {
                        LocalDateTime.parse(text.trim(), clock).toEpochSecond(ZoneOffset.UTC)
                    } catch (_: DateTimeParseException) {
                        null
                    }
                    if (at != null) Native.set(id, "n", at.coerceIn(f.getLong("min"), f.getLong("max")).toString())
                    at != null
                }
            }
            "button" -> OutlinedButton({ Iris.press(id) }, enabled = on) { Text(label) }
            "menu" -> AddMenu(f, on)
            "memory" -> Memory(f, on)
            "path" -> Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                val picked = f.str("picked")
                if (picked == null) {
                    Box(Modifier.weight(1f)) { TextEdit(id, f.optString("value"), label, on) { Native.set(id, "t", it) } }
                } else {
                    Column(Modifier.weight(1f)) {
                        if (label.isNotEmpty()) Text(label, color = MaterialTheme.colorScheme.onSurfaceVariant, style = MaterialTheme.typography.bodySmall)
                        FileName(picked)
                    }
                    SymbolButton("\u2715", Iris.word("android-remove-disk")) { Iris.flush(); Native.set(id, "t", "") }
                }
                OutlinedButton({ Iris.press(f.getString("browse")) }, enabled = on) { Text(f.getString("browseLabel")) }
            }
            "cards" -> {
                if (label.isNotEmpty()) Text(label, style = MaterialTheme.typography.titleSmall)
                for (card in f.getJSONArray("cards").objects()) {
                    OutlinedCard(Modifier.fillMaxWidth().padding(vertical = 6.dp)) {
                        Column(Modifier.padding(16.dp)) {
                            val remove = card.str("remove")
                            if (card.getString("title").isNotEmpty() || remove != null) {
                                Row(verticalAlignment = Alignment.CenterVertically) {
                                    Text(card.getString("title"), Modifier.weight(1f), style = MaterialTheme.typography.titleSmall)
                                    if (remove != null) TextButton({ Iris.press(remove) }) { Text(Iris.word("config-remove")) }
                                }
                            }
                            Fields(card.getJSONArray("fields").objects())
                        }
                    }
                }
                FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    for (a in f.getJSONArray("add").objects()) Field(a, Modifier)
                }
            }
            "toml" -> Toml(f)
            "note" -> Note(f)
        }
        val help = f.str("why") ?: f.str("help")
        if (!help.isNullOrEmpty()) {
            Text(help, Modifier.padding(top = 2.dp), color = MaterialTheme.colorScheme.onSurfaceVariant, style = MaterialTheme.typography.bodySmall)
        }
    }
}

/** What follows a table: buttons side by side, not a row each. */
@Composable
private fun Field(f: JSONObject, modifier: Modifier) = Box(modifier) {
    when (f.getString("kind")) {
        "button" -> OutlinedButton({ Iris.press(f.getString("id")) }) { Text(f.getString("label")) }
        "menu" -> AddMenu(f, true)
        else -> Note(f)
    }
}

/** A file's name on one line: too long, it gives way in the middle, so the kind of file stays in sight. */
@Composable
fun FileName(name: String) = Text(name, maxLines = 1, overflow = TextOverflow.MiddleEllipsis)

private val clock = DateTimeFormatter.ofPattern("yyyy-MM-dd HH:mm")

@Composable
private fun Note(f: JSONObject) {
    val c = MaterialTheme.colorScheme
    val color = when (f.optString("level")) {
        "warning" -> c.tertiary
        "error" -> c.error
        else -> c.onSurfaceVariant
    }
    Text(f.optString("text"), color = color, style = MaterialTheme.typography.bodyMedium)
}

@Composable
private fun Labelled(label: String, content: @Composable () -> Unit) = Row(
    Modifier.fillMaxWidth(),
    verticalAlignment = Alignment.CenterVertically,
) {
    if (label.isNotEmpty()) Text(label, Modifier.weight(1f).padding(end = 16.dp))
    content()
}

@Composable
private fun Choice(f: JSONObject, on: Boolean) {
    var open by remember { mutableStateOf(false) }
    val groups = f.getJSONArray("groups").objects()
    val chosen = f.optInt("selected", -1)
    val all = groups.flatMap { it.getJSONArray("options").strings() }
    Box {
        OutlinedButton({ open = true }, Modifier.widthIn(max = 340.dp), enabled = on && all.isNotEmpty()) {
            Text(all.getOrElse(chosen) { "\u2014" }, Modifier.weight(1f, false), maxLines = 1, overflow = TextOverflow.Ellipsis)
            Text("  \u25be")
        }
        DropdownMenu(open, { open = false }, Modifier.heightIn(max = 480.dp)) {
            var n = 0
            for (g in groups) {
                val title = g.getString("title")
                if (title.isNotEmpty()) {
                    Text(title, Modifier.padding(12.dp, 8.dp), MaterialTheme.colorScheme.primary, style = MaterialTheme.typography.labelLarge)
                }
                for (o in g.getJSONArray("options").strings()) {
                    val i = n++
                    DropdownMenuItem(
                        { Text(o) },
                        onClick = {
                            open = false
                            Iris.flush()
                            Native.set(f.getString("id"), "i", i.toString())
                        },
                        trailingIcon = if (i == chosen) ({ Text("\u2713") }) else null,
                    )
                }
            }
        }
    }
}

@Composable
private fun AddMenu(f: JSONObject, on: Boolean) {
    var open by remember { mutableStateOf(false) }
    Box {
        OutlinedButton({ open = true }, enabled = on) { Text(f.getString("label") + "  \u25be") }
        DropdownMenu(open, { open = false }) {
            for (o in f.getJSONArray("items").objects()) {
                DropdownMenuItem(
                    {
                        Column {
                            Text(o.getString("label"))
                            val detail = o.str("why") ?: o.str("detail")
                            if (!detail.isNullOrEmpty()) Text(detail, style = MaterialTheme.typography.bodySmall)
                        }
                    },
                    enabled = o.optBoolean("enabled", true),
                    onClick = {
                        open = false
                        Iris.flush()
                        Native.set(f.getString("id"), "i", o.getInt("index").toString())
                    },
                )
            }
        }
    }
}

/**
 * A line of text, reported when it is done with: at Done, when another
 * control is used, or when it goes away. [commit] says whether it was taken;
 * if not, the old text returns.
 */
@Composable
fun TextEdit(
    id: String,
    value: String,
    label: String,
    enabled: Boolean = true,
    placeholder: String? = null,
    error: String? = null,
    suffix: String? = null,
    type: KeyboardType = KeyboardType.Text,
    commit: (String) -> Any?,
) {
    var text by remember { mutableStateOf(value) }
    var focused by remember { mutableStateOf(false) }
    val focus = LocalFocusManager.current
    // The controllers' text takes over, but not under the user's fingers.
    LaunchedEffect(value, focused) { if (!focused) text = value }
    DisposableEffect(id) { onDispose { Iris.commit(id) } }
    OutlinedTextField(
        text,
        {
            text = it
            Iris.edit(id) { if (commit(it) == false) text = value }
        },
        Modifier.fillMaxWidth().onFocusChanged {
            if (focused && !it.isFocused) Iris.commit(id)
            focused = it.isFocused
        },
        enabled = enabled,
        label = if (label.isEmpty()) null else ({ Text(label) }),
        placeholder = placeholder?.let { { Text(it) } },
        suffix = suffix?.let { { Text(it) } },
        isError = !error.isNullOrEmpty(),
        supportingText = if (error.isNullOrEmpty()) null else ({ Text(error) }),
        singleLine = true,
        keyboardOptions = KeyboardOptions(autoCorrectEnabled = false, keyboardType = type, imeAction = ImeAction.Done),
        keyboardActions = KeyboardActions(onDone = { focus.clearFocus() }),
    )
}

@Composable
private fun NumberEdit(f: JSONObject, on: Boolean) {
    val id = f.getString("id")
    val value = f.getDouble("value")
    val shown = if (value % 1.0 == 0.0) value.toLong().toString() else value.toString()
    val step = f.optJSONObject("step")
    Row(verticalAlignment = Alignment.CenterVertically) {
        Box(Modifier.weight(1f)) {
            val type = if (f.optBoolean("fraction")) KeyboardType.Decimal else KeyboardType.Number
            TextEdit(id, shown, f.getString("label"), on, suffix = f.str("unit"), type = type) { text ->
                val ok = text.trim().replace(',', '.').toDoubleOrNull() != null
                if (ok) Native.set(id, "n", text)
                ok
            }
        }
        if (step != null) {
            for ((sign, by) in listOf("\u2212" to -step.getDouble("by"), "+" to step.getDouble("by"))) {
                val next = value + by
                TextButton({ Iris.flush(); Native.set(id, "n", next.toString()) }, enabled = on && next >= step.getDouble("min") && next <= step.getDouble("max")) {
                    Text(sign, style = MaterialTheme.typography.titleLarge)
                }
            }
        }
    }
}

/** The memory slider moves between the amounts the machine can have. */
@Composable
private fun Memory(f: JSONObject, on: Boolean) {
    val stops = f.getJSONArray("stops").let { a -> List(a.length()) { a.getInt(it) } }
    val mb = f.getDouble("value").toInt()
    val at = stops.indexOfLast { it <= mb }.coerceAtLeast(0)
    var place by remember(at) { mutableFloatStateOf(at.toFloat()) }
    val shown = if (place.roundToInt() == at) mb else stops.getOrElse(place.roundToInt()) { mb }
    Row {
        Text(f.getString("label"), Modifier.weight(1f))
        Text("$shown MB")
    }
    if (stops.size > 1) {
        Slider(
            place,
            { place = it },
            enabled = on,
            valueRange = 0f..(stops.size - 1).toFloat(),
            steps = stops.size - 2,
            onValueChangeFinished = { Native.set(f.getString("id"), "n", stops[place.roundToInt()].toString()) },
        )
    }
}

@Composable
private fun Toml(f: JSONObject) {
    val value = f.getString("value")
    var text by remember(value) { mutableStateOf(value) }
    OutlinedTextField(
        text,
        { text = it },
        Modifier.fillMaxWidth().heightIn(max = 520.dp),
        textStyle = TextStyle(MaterialTheme.colorScheme.onSurface, fontFamily = FontFamily.Monospace),
        keyboardOptions = KeyboardOptions(autoCorrectEnabled = false),
    )
    OutlinedButton({ Native.set(f.getString("apply"), "t", text) }, enabled = text != value) { Text(Iris.word("common-apply")) }
}
