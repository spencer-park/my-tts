"""A field that records a global hotkey: focus it, press a key combination, done."""

from __future__ import annotations

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QFocusEvent, QKeyEvent, QMouseEvent
from PySide6.QtWidgets import QLineEdit, QWidget

from ..hotkey import hotkey_from_native

RECORDING_PLACEHOLDER = "키 조합을 누르세요…"

# Listed in the same order as Hotkey.__str__ so the preview matches the final text.
_MODIFIERS = (
    (Qt.KeyboardModifier.ControlModifier, "Ctrl"),
    (Qt.KeyboardModifier.AltModifier, "Alt"),
    (Qt.KeyboardModifier.ShiftModifier, "Shift"),
    (Qt.KeyboardModifier.MetaModifier, "Win"),
)
_MODIFIER_KEY_NAMES = {
    Qt.Key.Key_Control: "Ctrl",
    Qt.Key.Key_Alt: "Alt",
    Qt.Key.Key_AltGr: "Alt",
    Qt.Key.Key_Shift: "Shift",
    Qt.Key.Key_Meta: "Win",
    Qt.Key.Key_Super_L: "Win",
    Qt.Key.Key_Super_R: "Win",
}


def _held_modifiers(event: QKeyEvent) -> set[str]:
    return {name for flag, name in _MODIFIERS if event.modifiers() & flag}


class HotkeyEdit(QLineEdit):
    """Read-only, centered field showing the current hotkey; records a new one while focused.

    `recorded(Hotkey)` fires for the first non-modifier key pressed while recording. Whether the
    combination is acceptable is up to the receiver. `recording_changed(bool)` lets the window
    suspend the registered global hotkey while the user is choosing a new one.
    """

    recorded = Signal(object)
    recording_changed = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._hotkey_text = ""
        self._recording = False
        self.setReadOnly(True)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setContextMenuPolicy(Qt.ContextMenuPolicy.NoContextMenu)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("누른 다음 새 단축키를 눌러 바꿀 수 있어요. Esc를 누르면 그대로 둬요.")

    def set_hotkey_text(self, text: str) -> None:
        """Remember the current hotkey and show it (once recording is over, if it is running)."""
        self._hotkey_text = text
        if not self._recording:
            self.setText(text)

    def hotkey_text(self) -> str:
        return self._hotkey_text

    def is_recording(self) -> bool:
        return self._recording

    # ---- Qt event handlers -----------------------------------------------------------------

    def event(self, event: QEvent) -> bool:
        # While recording, every key combination belongs to this field, not to window shortcuts.
        if self._recording and event.type() == QEvent.Type.ShortcutOverride:
            event.accept()
            return True
        return super().event(event)

    def focusInEvent(self, event: QFocusEvent) -> None:  # noqa: N802 - Qt override
        super().focusInEvent(event)
        # Focus that merely comes back with the window must not silently suspend the hotkey;
        # a click (see mousePressEvent) or Enter starts recording in that case.
        if event.reason() not in (Qt.FocusReason.ActiveWindowFocusReason, Qt.FocusReason.PopupFocusReason):
            self._set_recording(True)

    def focusOutEvent(self, event: QFocusEvent) -> None:  # noqa: N802 - Qt override
        super().focusOutEvent(event)
        self._set_recording(False)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802 - Qt override
        super().mousePressEvent(event)
        if self.hasFocus():
            self._set_recording(True)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 - Qt override
        if not self._recording:
            if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space) and not _held_modifiers(
                event
            ):
                self._set_recording(True)
                return
            super().keyPressEvent(event)
            return

        held = _held_modifiers(event)
        key = event.key()
        if key == Qt.Key.Key_Escape and not held:
            self.clearFocus()  # cancel: focusOutEvent shows the remembered hotkey again
            return
        if key in _MODIFIER_KEY_NAMES:
            held.add(_MODIFIER_KEY_NAMES[key])
        else:
            hotkey = hotkey_from_native(
                event.nativeVirtualKey(), "Ctrl" in held, "Alt" in held, "Shift" in held, "Win" in held
            )
            if hotkey is not None:
                self.recorded.emit(hotkey)
                self.clearFocus()
                return
        self._show_preview(held)

    def keyReleaseEvent(self, event: QKeyEvent) -> None:  # noqa: N802 - Qt override
        if not self._recording:
            super().keyReleaseEvent(event)
            return
        held = _held_modifiers(event)
        held.discard(_MODIFIER_KEY_NAMES.get(event.key(), ""))
        self._show_preview(held)

    # ---- helpers ---------------------------------------------------------------------------

    def _show_preview(self, held: set[str]) -> None:
        names = [name for _flag, name in _MODIFIERS if name in held]
        self.setText("+".join(names) + "+…" if names else "")

    def _set_recording(self, recording: bool) -> None:
        if recording == self._recording:
            return
        self._recording = recording
        if recording:
            self.setPlaceholderText(RECORDING_PLACEHOLDER)
            self.setText("")
        else:
            self.setPlaceholderText("")
            self.setText(self._hotkey_text)
        self.recording_changed.emit(recording)
