package io.github.danifunker.iris

import android.annotation.SuppressLint
import android.content.Context
import android.graphics.Rect
import android.text.InputType
import android.view.InputDevice
import android.view.KeyCharacterMap
import android.view.KeyEvent
import android.view.MotionEvent
import android.view.PointerIcon
import android.view.SurfaceHolder
import android.view.SurfaceView
import android.view.ViewConfiguration
import android.view.inputmethod.BaseInputConnection
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.InputConnection
import android.view.inputmethod.InputMethodManager
import kotlin.math.abs
import kotlin.math.hypot

/**
 * One of the guest's screens. The native half draws in its surface; this
 * turns what Android reports here into calls for the guest.
 *
 * A finger moves the pointer where it lands, drags with the left button and
 * clicks when it is lifted in place. Two fingers tap for the right button
 * and three for the middle one; two fingers dragged turn the wheel, or move
 * an enlarged picture, and pinched they enlarge it. A mouse is a mouse.
 */
@SuppressLint("ViewConstructor", "ClickableViewAccessibility")
class GuestView(context: Context, private val head: Int) : SurfaceView(context), SurfaceHolder.Callback {
    private val slop = ViewConfiguration.get(context).scaledTouchSlop

    init {
        holder.addCallback(this)
        // The picture is the whole of it: no pop when it takes the keyboard.
        defaultFocusHighlightEnabled = false
        isFocusable = head == 0
        isFocusableInTouchMode = head == 0
        // The guest draws its own pointer.
        pointerIcon = PointerIcon.getSystemIcon(context, PointerIcon.TYPE_NULL)
    }

    // ---- The surface -----------------------------------------------------------

    override fun surfaceCreated(h: SurfaceHolder) {
        val at = h.surfaceFrame
        Native.surface(head, h.surface, at.width(), at.height())
        if (head == 0) requestFocus()
    }

    override fun surfaceChanged(h: SurfaceHolder, format: Int, width: Int, height: Int) = Native.resize(head, width, height)

    /** Nothing may draw in it once this returns; the call waits for that. */
    override fun surfaceDestroyed(h: SurfaceHolder) = Native.surface(head, null, 0, 0)

    override fun onLayout(changed: Boolean, l: Int, t: Int, r: Int, b: Int) {
        super.onLayout(changed, l, t, r, b)
        // A drag from the edge is the guest's, not a swipe back.
        systemGestureExclusionRects = listOf(Rect(0, 0, width, height))
    }

    // ---- Fingers ---------------------------------------------------------------

    private var fingers = 0
    private var downX = 0f
    private var downY = 0f
    private var midX = 0f
    private var midY = 0f
    private var spread = 0f
    private var moved = false
    private var dragging = false

    /** The mouse buttons held, as the guest counts them. */
    private var held = 0

    override fun onTouchEvent(e: MotionEvent): Boolean {
        if (e.isFromSource(InputDevice.SOURCE_MOUSE)) return mouse(e)
        if (head != 0 && e.pointerCount < 2 && fingers < 2) {
            // The second screen can be enlarged; the pointer lives on the first.
            if (e.actionMasked == MotionEvent.ACTION_DOWN) fingers = 0
            return true
        }
        when (e.actionMasked) {
            MotionEvent.ACTION_DOWN -> {
                requestFocus()
                fingers = 1
                moved = false
                dragging = false
                downX = e.x
                downY = e.y
                Native.pointer(e.x, e.y, 0, 0f)
            }
            MotionEvent.ACTION_POINTER_DOWN -> {
                if (dragging) {
                    dragging = false
                    moved = true
                    Native.pointer(e.x, e.y, 0, 0f)
                }
                fingers = maxOf(fingers, e.pointerCount)
                measure(e)
            }
            MotionEvent.ACTION_MOVE ->
                if (fingers > 1) {
                    if (e.pointerCount >= 2) two(e)
                } else {
                    if (!dragging && hypot(e.x - downX, e.y - downY) > slop) {
                        dragging = true
                        Native.pointer(downX, downY, LEFT, 0f)
                    }
                    if (dragging) Native.pointer(e.x, e.y, LEFT, 0f)
                }
            MotionEvent.ACTION_UP -> {
                if (dragging) {
                    Native.pointer(e.x, e.y, 0, 0f)
                } else if (!moved) {
                    click(when (fingers) { 1 -> LEFT; 2 -> RIGHT; else -> MIDDLE })
                }
                fingers = 0
            }
            MotionEvent.ACTION_CANCEL -> {
                if (dragging) Native.pointer(e.x, e.y, 0, 0f)
                fingers = 0
                dragging = false
            }
        }
        return true
    }

    /** Down now and up a moment later: the guest looks at its mouse in turns. */
    private fun click(button: Int) {
        Native.pointer(downX, downY, button, 0f)
        val (x, y) = downX to downY
        postDelayed({ if (!dragging) Native.pointer(x, y, 0, 0f) }, CLICK_MS)
    }

    private fun measure(e: MotionEvent) {
        midX = (e.getX(0) + e.getX(1)) / 2
        midY = (e.getY(0) + e.getY(1)) / 2
        spread = hypot(e.getX(0) - e.getX(1), e.getY(0) - e.getY(1))
    }

    private fun two(e: MotionEvent) {
        val (x, y, s) = Triple(midX, midY, spread)
        measure(e)
        if (!moved) {
            if (hypot(midX - x, midY - y) < slop && abs(spread - s) < slop) {
                midX = x
                midY = y
                spread = s
                return
            }
            moved = true
            return
        }
        if (s > 0 && spread > 0) Iris.zoomed = Native.zoom(head, midX, midY, spread / s)
        Native.drag(head, midX - x, midY - y)
    }

    // ---- A mouse or trackpad ------------------------------------------------------

    private fun buttons(e: MotionEvent): Int {
        val s = e.buttonState
        var b = 0
        if (s and MotionEvent.BUTTON_PRIMARY != 0) b = b or LEFT
        if (s and MotionEvent.BUTTON_SECONDARY != 0) b = b or RIGHT
        if (s and MotionEvent.BUTTON_TERTIARY != 0) b = b or MIDDLE
        if (s and MotionEvent.BUTTON_BACK != 0) b = b or 8
        if (s and MotionEvent.BUTTON_FORWARD != 0) b = b or 16
        return b
    }

    private fun mouse(e: MotionEvent): Boolean {
        if (head != 0) return true
        if (e.actionMasked == MotionEvent.ACTION_DOWN) requestFocus()
        // A trackpad's touch carries no button on some Chromebooks.
        held = if (e.actionMasked == MotionEvent.ACTION_UP || e.actionMasked == MotionEvent.ACTION_CANCEL) 0 else buttons(e)
        val wheel = if (e.actionMasked == MotionEvent.ACTION_SCROLL) -e.getAxisValue(MotionEvent.AXIS_VSCROLL) else 0f
        Native.pointer(e.x, e.y, held, wheel)
        return true
    }

    override fun onHoverEvent(e: MotionEvent) = if (e.isFromSource(InputDevice.SOURCE_MOUSE)) mouse(e) else super.onHoverEvent(e)

    override fun onGenericMotionEvent(e: MotionEvent) =
        if (e.isFromSource(InputDevice.SOURCE_MOUSE)) mouse(e) else super.onGenericMotionEvent(e)

    override fun onCapturedPointerEvent(e: MotionEvent): Boolean {
        var (dx, dy) = 0f to 0f
        if (e.isFromSource(InputDevice.SOURCE_TOUCHPAD)) {
            // Before Android 15 a captured trackpad reports its fingers.
            if (e.actionMasked == MotionEvent.ACTION_MOVE && e.historySize >= 0 && e.pointerCount == 1) {
                dx = e.x - padX
                dy = e.y - padY
            }
            padX = e.x
            padY = e.y
        } else {
            for (i in 0 until e.historySize) {
                dx += e.getHistoricalX(i)
                dy += e.getHistoricalY(i)
            }
            dx += e.x
            dy += e.y
        }
        val wheel = if (e.actionMasked == MotionEvent.ACTION_SCROLL) -e.getAxisValue(MotionEvent.AXIS_VSCROLL) else 0f
        Native.motion(dx, dy, buttons(e), wheel)
        return true
    }

    private var padX = 0f
    private var padY = 0f

    override fun onPointerCaptureChange(captured: Boolean) {
        super.onPointerCaptureChange(captured)
        if (!captured) Iris.act("release")
    }

    // ---- Keys -------------------------------------------------------------------

    /**
     * A real keyboard's keys go to the guest before any input method sees
     * them. Keys an input method made have no scan code and come later.
     */
    override fun onKeyPreIme(code: Int, e: KeyEvent): Boolean = e.scanCode != 0 && e.deviceId != KeyCharacterMap.VIRTUAL_KEYBOARD && key(e)

    override fun onKeyDown(code: Int, e: KeyEvent) = key(e) || super.onKeyDown(code, e)

    override fun onKeyUp(code: Int, e: KeyEvent) = key(e) || super.onKeyUp(code, e)

    private fun key(e: KeyEvent): Boolean =
        e.action != KeyEvent.ACTION_MULTIPLE && Native.key(e.scanCode, e.keyCode, e.action == KeyEvent.ACTION_DOWN, e.repeatCount > 0)

    fun keyboard(show: Boolean) {
        val ime = context.getSystemService(InputMethodManager::class.java)
        if (show) {
            requestFocus()
            ime.showSoftInput(this, 0)
        } else {
            ime.hideSoftInputFromWindow(windowToken, 0)
        }
    }

    override fun onCheckIsTextEditor() = head == 0

    override fun onCreateInputConnection(info: EditorInfo): InputConnection {
        // Each letter as it is typed: no words being guessed at.
        info.inputType =
            InputType.TYPE_CLASS_TEXT or InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD or InputType.TYPE_TEXT_FLAG_NO_SUGGESTIONS
        info.imeOptions = EditorInfo.IME_FLAG_NO_FULLSCREEN or EditorInfo.IME_FLAG_NO_EXTRACT_UI or EditorInfo.IME_ACTION_NONE
        return Typing()
    }

    private inner class Typing : BaseInputConnection(this, false) {
        /** What an input method is still composing, already typed. */
        private var composing = ""

        override fun commitText(text: CharSequence, cursor: Int): Boolean {
            replace(text.toString())
            composing = ""
            return true
        }

        override fun setComposingText(text: CharSequence, cursor: Int): Boolean {
            replace(text.toString())
            composing = text.toString()
            return true
        }

        override fun finishComposingText(): Boolean {
            composing = ""
            return true
        }

        override fun deleteSurroundingText(before: Int, after: Int): Boolean {
            erase(before)
            return true
        }

        private fun replace(text: String) {
            val same = composing.commonPrefixWith(text).length
            erase(composing.length - same)
            if (text.length > same) Native.act("type", text.substring(same))
        }

        private fun erase(n: Int) = repeat(n) {
            Native.key(0, KeyEvent.KEYCODE_DEL, true, false)
            Native.key(0, KeyEvent.KEYCODE_DEL, false, false)
        }
    }

    private companion object {
        const val LEFT = 1
        const val RIGHT = 2
        const val MIDDLE = 4
        const val CLICK_MS = 60L
    }
}
