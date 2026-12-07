"""Speaking-style picker: the preset styles plus an instruction the user writes themselves."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QComboBox, QDialog, QInputDialog, QWidget

from ..styles import STYLE_PRESETS, normalize_instruct, preset_for, style_label

CUSTOM_ENTRY_TEXT = "직접 입력…"
CUSTOM_ITEM_PREFIX = "직접: "
_DIALOG_TITLE = "말투 직접 입력"
_DIALOG_LABEL = (
    "어떻게 말할지 짧게 적어 주세요. 영어로 쓰면 더 잘 따라요.\n예: Speak in a playful, teasing tone."
)


class StyleCombo(QComboBox):
    """Combo box of speaking styles.

    Items: every preset (item data and tooltip = its instruction), then "직접 입력…", which asks
    for a free-form instruction. A custom instruction gets its own item, "직접: …", just before
    "직접 입력…"; it stays in the list after switching to a preset so the user can go back to it.
    `style_changed(instruct)` is emitted only for changes the user makes.
    """

    style_changed = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._instruct = ""
        self._custom = ""
        self._last_index = 0
        for preset in STYLE_PRESETS:
            self.addItem(preset.label, preset.instruct)
            self.setItemData(self.count() - 1, preset.instruct, Qt.ItemDataRole.ToolTipRole)
        self.addItem(CUSTOM_ENTRY_TEXT)
        self.setCurrentIndex(0)
        self.activated.connect(self._on_activated)

    def instruct(self) -> str:
        """The selected instruction ("" = the voice's own default style)."""
        return self._instruct

    def set_instruct(self, instruct: str) -> None:
        """Select `instruct` (a preset or a custom instruction) without emitting style_changed."""
        self._select(normalize_instruct(instruct))

    # ---- Qt event handlers -----------------------------------------------------------------

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802 - Qt override
        # Scrolling onto "직접 입력…" would pop up a dialog out of nowhere; stop at the item before.
        if event.angleDelta().y() < 0 and self.currentIndex() >= self._entry_index() - 1:
            event.accept()
            return
        super().wheelEvent(event)

    # ---- helpers ---------------------------------------------------------------------------

    def _entry_index(self) -> int:
        return self.count() - 1

    def _custom_index(self) -> int:
        """Index of the "직접: …" item, or -1 while there is none."""
        return len(STYLE_PRESETS) if self.count() > len(STYLE_PRESETS) + 1 else -1

    def _select(self, instruct: str) -> None:
        preset = preset_for(instruct)
        if preset is not None:
            index = STYLE_PRESETS.index(preset)
        else:
            index = self._store_custom(instruct)
        self._instruct = instruct
        self._last_index = index
        self.setCurrentIndex(index)

    def _store_custom(self, instruct: str) -> int:
        """Create or update the "직접: …" item for `instruct` and return its index."""
        self._custom = instruct
        text = CUSTOM_ITEM_PREFIX + style_label(instruct)
        index = self._custom_index()
        if index < 0:
            index = len(STYLE_PRESETS)
            self.insertItem(index, text, instruct)
        else:
            self.setItemText(index, text)
            self.setItemData(index, instruct)
        self.setItemData(index, instruct, Qt.ItemDataRole.ToolTipRole)
        return index

    def _on_activated(self, index: int) -> None:
        if index == self._entry_index():
            self._ask_custom()
            return
        instruct = normalize_instruct(self.itemData(index) or "")
        self._last_index = index
        if instruct != self._instruct:
            self._instruct = instruct
            self.style_changed.emit(instruct)

    def _ask_custom(self) -> None:
        dialog = QInputDialog(self)
        dialog.setWindowTitle(_DIALOG_TITLE)
        dialog.setLabelText(_DIALOG_LABEL)
        dialog.setOption(QInputDialog.InputDialogOption.UsePlainTextEditForTextInput)
        dialog.setTextValue(self._custom)
        dialog.setOkButtonText("확인")
        dialog.setCancelButtonText("취소")
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        instruct = normalize_instruct(dialog.textValue()) if accepted else ""
        dialog.deleteLater()
        if not instruct:
            self.setCurrentIndex(self._last_index)  # cancelled or empty: back to the previous style
            return
        previous = self._instruct
        self._select(instruct)
        if instruct != previous:
            self.style_changed.emit(instruct)
