"""Frequent-phrase buttons ("chips") and the dialog that adds or edits a phrase."""

from __future__ import annotations

import html
from collections.abc import Callable

from PySide6.QtCore import QPoint, QSize, Qt
from PySide6.QtGui import QKeySequence, QShortcut, QTextCursor
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ..phrases import Phrase
from ..styles import style_label
from . import theme
from .flow_layout import FlowLayout
from .style_combo import StyleCombo

MAX_PHRASE_CHARS = 300
MAX_LABEL_CHARS = 20
STYLE_UNSUPPORTED_NOTE = "말투는 1.7B 모델로 학습한 음성에서만 적용돼요"
EMPTY_TEXT = "자주 쓰는 말을 추가하면 버튼 한 번으로 바로 말할 수 있어요."
CHIP_SPACING = 6
MAX_VISIBLE_ROWS = 3


def phrase_tooltip(phrase: Phrase, ready: bool, shortcut: str = "") -> str:
    """Rich-text tooltip (so long phrases wrap): full text, style, shortcut and audio state."""
    lines = [html.escape(phrase.text).replace("\n", "<br>")]
    if phrase.style:
        lines.append(f"말투: {html.escape(style_label(phrase.style))}")
    if shortcut:
        lines.append(f"단축키: {html.escape(shortcut)}")
    lines.append("바로 재생돼요" if ready else "누르면 음성을 만든 뒤 재생해요")
    return "<qt>" + "<br>".join(lines) + "</qt>"


def find_phrase(phrases: list[Phrase], phrase_id: str) -> Phrase | None:
    return next((p for p in phrases if p.id == phrase_id), None)


class PhraseEditDialog(QDialog):
    """Asks for a phrase's text, an optional button label and a speaking style."""

    def __init__(
        self,
        parent: QWidget | None = None,
        phrase: Phrase | None = None,
        *,
        text: str = "",
        style_supported: bool = True,
    ) -> None:
        super().__init__(parent)
        editing = phrase is not None
        self.setWindowTitle("자주 쓰는 문장 수정" if editing else "자주 쓰는 문장 추가")
        self.setMinimumWidth(440)

        self._text_edit = QPlainTextEdit()
        self._text_edit.setPlainText(phrase.text if phrase is not None else text)
        self._text_edit.setPlaceholderText("버튼을 누르면 말할 문장")
        self._text_edit.setTabChangesFocus(True)
        self._text_edit.setFixedHeight(96)
        self._counter = QLabel()
        self._counter.setAlignment(Qt.AlignmentFlag.AlignRight)

        self._label_edit = QLineEdit(phrase.label if phrase is not None else "")
        self._label_edit.setMaxLength(MAX_LABEL_CHARS)
        self._label_edit.setPlaceholderText("비우면 문장 앞부분이 보여요")

        self._style_combo = StyleCombo()
        self._style_combo.set_instruct(phrase.style if phrase is not None else "")

        buttons = QDialogButtonBox()
        self._ok_button = QPushButton("저장" if editing else "추가")
        self._ok_button.setObjectName("Primary")  # before adding: the style sheet reads it when polishing
        self._ok_button.setDefault(True)
        buttons.addButton(self._ok_button, QDialogButtonBox.ButtonRole.AcceptRole)
        buttons.addButton("취소", QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.setSpacing(6)
        layout.addWidget(QLabel("문장"))
        layout.addWidget(self._text_edit)
        layout.addWidget(self._counter)
        layout.addWidget(QLabel("버튼 이름"))
        layout.addWidget(self._label_edit)
        layout.addSpacing(6)
        layout.addWidget(QLabel("말투"))
        layout.addWidget(self._style_combo)
        if not style_supported:
            note = QLabel(STYLE_UNSUPPORTED_NOTE)
            note.setObjectName("Muted")
            note.setWordWrap(True)
            layout.addWidget(note)
        layout.addSpacing(10)
        layout.addWidget(buttons)

        for keys in ("Ctrl+Return", "Ctrl+Enter"):
            QShortcut(QKeySequence(keys), self).activated.connect(self.accept)
        self._text_edit.textChanged.connect(self._update_state)
        self._update_state()
        self._text_edit.moveCursor(QTextCursor.MoveOperation.End)
        self._text_edit.setFocus()

    def values(self) -> tuple[str, str, str]:
        """(text, label, style) as entered, with surrounding whitespace removed."""
        return (
            self._text_edit.toPlainText().strip(),
            self._label_edit.text().strip(),
            self._style_combo.instruct(),
        )

    def accept(self) -> None:
        if self._is_valid():
            super().accept()

    def _is_valid(self) -> bool:
        text = self._text_edit.toPlainText().strip()
        return bool(text) and len(text) <= MAX_PHRASE_CHARS

    def _update_state(self) -> None:
        length = len(self._text_edit.toPlainText().strip())
        self._counter.setText(f"{length}/{MAX_PHRASE_CHARS}")
        self._counter.setObjectName("ErrorText" if length > MAX_PHRASE_CHARS else "Muted")
        theme.repolish(self._counter)
        self._ok_button.setEnabled(self._is_valid())


class _ChipScrollArea(QScrollArea):
    """Holds the chips: as tall as their rows up to MAX_VISIBLE_ROWS, then it scrolls.

    The height is worked out from the full width, so a scroll bar appearing cannot change it.
    """

    def __init__(self, content: QWidget, flow: FlowLayout) -> None:
        super().__init__()
        self._flow = flow
        self._last_height = -1
        self.setWidget(content)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.viewport().setAutoFillBackground(False)
        content.setAutoFillBackground(False)

    def _row_height(self) -> int:
        for index in range(self._flow.count()):
            item = self._flow.itemAt(index)
            if item is not None and not item.isEmpty():
                return item.sizeHint().height()
        return 0

    def _wanted_height(self) -> int:
        row = self._row_height()
        cap = MAX_VISIBLE_ROWS * row + (MAX_VISIBLE_ROWS - 1) * CHIP_SPACING
        return min(self._flow.heightForWidth(max(self.width(), 1)), cap)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt override
        return QSize(super().sizeHint().width(), self._wanted_height())

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt override
        return QSize(0, min(self._wanted_height(), self._row_height()))

    def refresh_height(self) -> None:
        height = self._wanted_height()
        if height != self._last_height:
            self._last_height = height
            self.updateGeometry()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().resizeEvent(event)
        self.refresh_height()


class PhrasePanel(QWidget):
    """Section with the phrase chips: click plays, right-click edits, moves or deletes."""

    def __init__(
        self, controller, text_source: Callable[[], str] | None = None, parent: QWidget | None = None
    ):
        super().__init__(parent)
        self._controller = controller
        self._text_source = text_source
        self._chips: dict[str, QPushButton] = {}

        title = QLabel("자주 쓰는 문장")
        title.setObjectName("SectionTitle")
        self._add_button = QPushButton("추가")
        self._add_button.setToolTip("자주 쓰는 문장을 버튼으로 만들어요")
        self._add_button.clicked.connect(self.open_add_dialog)
        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        header.addWidget(title)
        header.addStretch(1)
        header.addWidget(self._add_button)

        self._empty_label = QLabel(EMPTY_TEXT)
        self._empty_label.setObjectName("Muted")
        self._empty_label.setWordWrap(True)
        self._chip_area = QWidget()
        self._flow = FlowLayout(self._chip_area, h_spacing=CHIP_SPACING, v_spacing=CHIP_SPACING)
        self._chip_scroll = _ChipScrollArea(self._chip_area, self._flow)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addLayout(header)
        layout.addWidget(self._empty_label)
        layout.addWidget(self._chip_scroll)

        controller.phrases_changed.connect(self.rebuild)
        controller.voices_changed.connect(self.rebuild)
        controller.voice_state_changed.connect(self._on_voice_state_changed)
        controller.style_changed.connect(self.rebuild)
        controller.phrase_ready_changed.connect(self._update_chip)
        self.rebuild()

    # ---- public ----------------------------------------------------------------------------

    def rebuild(self) -> None:
        """Recreate the chips from the controller's phrase list."""
        self._flow.clear()
        self._chips.clear()
        phrases = self._controller.phrase_list()
        for phrase in phrases:
            chip = QPushButton(phrase.display)
            chip.setObjectName("Chip")
            chip.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            chip.clicked.connect(lambda _checked=False, pid=phrase.id: self._controller.play_phrase(pid))
            chip.customContextMenuRequested.connect(
                lambda pos, pid=phrase.id, button=chip: self._show_menu(pid, button.mapToGlobal(pos))
            )
            self._apply_ready(chip, phrase)
            self._flow.addWidget(chip)
            chip.show()
            self._chips[phrase.id] = chip
        self._empty_label.setVisible(not phrases)
        self._chip_scroll.setVisible(bool(phrases))
        self._chip_area.updateGeometry()
        self._chip_scroll.refresh_height()

    def open_add_dialog(self) -> None:
        """Ask for a new phrase, prefilled with the text source's current text."""
        text = self._text_source() if self._text_source is not None else ""
        dialog = PhraseEditDialog(self, text=text, style_supported=self._controller.style_supported)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._controller.add_phrase(*dialog.values())
        dialog.deleteLater()

    # ---- slots -----------------------------------------------------------------------------

    def _on_voice_state_changed(self, _state: str, _detail: str) -> None:
        self.rebuild()

    def _update_chip(self, phrase_id: str) -> None:
        chip = self._chips.get(phrase_id)
        phrase = find_phrase(self._controller.phrase_list(), phrase_id)
        if chip is not None and phrase is not None:
            self._apply_ready(chip, phrase)

    # ---- helpers ---------------------------------------------------------------------------

    def _apply_ready(self, chip: QPushButton, phrase: Phrase) -> None:
        ready = bool(self._controller.is_phrase_ready(phrase))
        chip.setProperty("ready", ready)
        chip.setToolTip(phrase_tooltip(phrase, ready))
        theme.repolish(chip)

    def _show_menu(self, phrase_id: str, global_pos: QPoint) -> None:
        phrases = self._controller.phrase_list()
        index = next((i for i, p in enumerate(phrases) if p.id == phrase_id), -1)
        if index < 0:
            return
        menu = QMenu(self)
        edit_action = menu.addAction("수정…")
        regenerate_action = menu.addAction("다시 만들기")
        regenerate_action.setEnabled(self._controller.current_voice is not None)
        forward_action = menu.addAction("앞으로 옮기기")
        forward_action.setEnabled(index > 0)
        back_action = menu.addAction("뒤로 옮기기")
        back_action.setEnabled(index < len(phrases) - 1)
        menu.addSeparator()
        delete_action = menu.addAction("지우기…")
        chosen = menu.exec(global_pos)
        menu.deleteLater()
        # The chips may have been rebuilt while the menu was open: from here on use only the id.
        if chosen is edit_action:
            self._edit_phrase(phrase_id)
        elif chosen is regenerate_action:
            self._controller.regenerate_phrase(phrase_id)
        elif chosen is forward_action:
            self._controller.move_phrase(phrase_id, -1)
        elif chosen is back_action:
            self._controller.move_phrase(phrase_id, 1)
        elif chosen is delete_action:
            self._delete_phrase(phrase_id)

    def _edit_phrase(self, phrase_id: str) -> None:
        phrase = find_phrase(self._controller.phrase_list(), phrase_id)
        if phrase is None:
            return
        dialog = PhraseEditDialog(self, phrase, style_supported=self._controller.style_supported)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self._controller.update_phrase(phrase_id, *dialog.values())
        dialog.deleteLater()

    def _delete_phrase(self, phrase_id: str) -> None:
        phrase = find_phrase(self._controller.phrase_list(), phrase_id)
        if phrase is None:
            return
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle("자주 쓰는 문장 지우기")
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setText(f"‘{phrase.display}’ 버튼을 지울까요?")
        # Named before adding: QMessageBox.addButton() polishes the button right away.
        delete_button = QPushButton("지우기")
        delete_button.setObjectName("Danger")
        box.addButton(delete_button, QMessageBox.ButtonRole.DestructiveRole)
        cancel_button = box.addButton("취소", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(cancel_button)
        box.exec()
        confirmed = box.clickedButton() is delete_button
        box.deleteLater()
        if confirmed:
            self._controller.remove_phrase(phrase_id)
