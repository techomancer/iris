package io.github.danifunker.iris

import android.os.Build
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.size
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LocalContentColor
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.PlainTooltip
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TooltipAnchorPosition
import androidx.compose.material3.TooltipBox
import androidx.compose.material3.TooltipDefaults
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.dynamicDarkColorScheme
import androidx.compose.material3.dynamicLightColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.material3.rememberTooltipState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.core.graphics.createBitmap
import org.json.JSONObject

@Composable
fun IrisTheme(content: @Composable () -> Unit) {
    val dark = isSystemInDarkTheme()
    val context = LocalContext.current
    val colors = when {
        Build.VERSION.SDK_INT >= Build.VERSION_CODES.S ->
            if (dark) dynamicDarkColorScheme(context) else dynamicLightColorScheme(context)
        dark -> darkColorScheme()
        else -> lightColorScheme()
    }
    MaterialTheme(colorScheme = colors, content = content)
}

private val drawn = HashMap<Pair<String, Int>, ImageBitmap?>()

/** One of the shared icons, drawn by the native half and coloured here. */
@Composable
fun Glyph(name: String?, size: Dp = 24.dp, tint: Color = LocalContentColor.current, label: String? = null) {
    val px = with(LocalDensity.current) { size.roundToPx() }
    val image = name?.let {
        drawn.getOrPut(it to px) {
            val pixels = IntArray(px * px)
            if (!Native.icon(it, px, pixels)) return@getOrPut null
            createBitmap(px, px).apply { setPixels(pixels, 0, px, 0, 0, px, px) }.asImageBitmap()
        }
    }
    if (image == null) Box(Modifier.size(size)) else Icon(image, label, Modifier.size(size), tint)
}

/** Shows [text] on a long press or under a resting mouse. */
@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun Tip(text: String?, content: @Composable () -> Unit) {
    if (text.isNullOrEmpty()) return content()
    TooltipBox(
        positionProvider = TooltipDefaults.rememberTooltipPositionProvider(TooltipAnchorPosition.Below),
        tooltip = { PlainTooltip { Text(text) } },
        state = rememberTooltipState(),
        content = content,
    )
}

@Composable
fun SymbolButton(symbol: String, label: String, onClick: () -> Unit) = Tip(label) {
    IconButton(onClick, Modifier.semantics { contentDescription = label }) {
        Text(symbol, style = MaterialTheme.typography.titleLarge)
    }
}

/** A button of the controllers': `id`, `label`, `enabled` and `why`. */
@Composable
fun CommandButton(b: JSONObject, danger: Boolean = false, onClick: (() -> Unit)? = null) = Tip(b.str("why")) {
    val colors = if (danger) ButtonDefaults.textButtonColors(contentColor = MaterialTheme.colorScheme.error) else ButtonDefaults.textButtonColors()
    TextButton(onClick ?: { Iris.command(b.getString("id")) }, enabled = b.optBoolean("enabled", true), colors = colors) {
        Text(b.getString("label"))
    }
}

/**
 * A menu asked for when it opens. A submenu takes the menu's place, with a
 * way back: side by side they would not fit a small window.
 */
@Composable
fun CommandMenu(which: String?, onClose: () -> Unit) {
    DropdownMenu(which != null, onClose) {
        if (which != null) {
            val top = remember(which) { Iris.menu(which) }
            MenuItems(top, onClose)
        }
    }
}

@Composable
fun MenuItems(top: List<JSONObject>, onClose: () -> Unit) {
    var path by remember { mutableStateOf(emptyList<JSONObject>()) }
    val here = path.lastOrNull()
    if (here != null) {
        DropdownMenuItem(
            { Text(here.getString("label"), style = MaterialTheme.typography.titleSmall) },
            onClick = { path = path.dropLast(1) },
            leadingIcon = { Text("\u2039", style = MaterialTheme.typography.titleLarge) },
        )
        HorizontalDivider()
    }
    val items = here?.getJSONArray("items").objects().takeIf { here != null } ?: top
    for (item in items) {
        if (item.optBoolean("rule")) {
            HorizontalDivider()
            continue
        }
        val sub = item.has("items")
        DropdownMenuItem(
            { Text(item.getString("label")) },
            enabled = item.optBoolean("enabled", true),
            onClick = {
                if (sub) {
                    path = path + item
                } else {
                    onClose()
                    Iris.command(item.getString("id"))
                }
            },
            leadingIcon = if (item.has("icon")) ({ Glyph(item.getString("icon")) }) else null,
            trailingIcon = when {
                sub -> ({ Text("\u203a", style = MaterialTheme.typography.titleLarge) })
                item.optBoolean("checked") -> ({ Text("\u2713") })
                else -> null
            },
        )
    }
}

/** A line of a check or a help page, by its `kind`. */
@Composable
fun WordsLine(l: JSONObject) {
    val colors = MaterialTheme.colorScheme
    val type = MaterialTheme.typography
    val text = l.getString("text")
    when (l.getString("kind")) {
        "rule" -> HorizontalDivider()
        "heading" -> Text(text, style = type.titleMedium)
        "strong" -> Text(text, style = type.titleSmall)
        "weak" -> Text(text, style = type.bodySmall, color = colors.onSurfaceVariant)
        "good" -> Text("\u2713 $text", color = colors.primary)
        "bad" -> Text("\u2717 $text", color = colors.error)
        "warning" -> Text(text, color = colors.tertiary)
        "code" -> Text(text, style = type.bodySmall, fontFamily = FontFamily.Monospace)
        "link" -> TextButton({ Iris.onEvent?.invoke(JSONObject().put("do", "url").put("text", l.getString("url"))) }) { Text(text) }
        else -> Text(text)
    }
}
