"""Keys that switch the speaking style (Ctrl+1 to Ctrl+5 by default) and the dialog that sets them.

The keys work while the main window or the mini input bar is the active window. They are not
global hotkeys on purpose: games often use Ctrl+number themselves.
"""

from __future__ import annotations

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QKeySequenceEdit,
    QLabel,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..settings import MAX_STYLE_SHORTCUTS, default_style_shortcuts
from ..styles import style_label
from .style_combo import StyleCombo

PHRASE_KEYS_TEXT = "Alt+1~9"
_STRONG_MODIFIERS = (
    Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier | Qt.KeyboardModifier.MetaModifier
)
# Editing keys a text box needs for itself.
_EDITING_KEYS = (
    QKeySequence.StandardKey.Copy,
    QKeySequence.StandardKey.Cut,
    QKeySequence.StandardKey.Paste,
    QKeySequence.StandardKey.Undo,
    QKeySequence.StandardKey.Redo,
    QKeySequence.StandardKey.SelectAll,
    QKeySequence.StandardKey.DeleteStartOfWord,
    QKeySequence.StandardKey.DeleteEndOfWord,
    QKeySequence.StandardKey.MoveToNextWord,
    QKeySequence.StandardKey.MoveToPreviousWord,
)


def display_text(key: str) -> str:
    """A stored key ("Ctrl+1") as Windows shows it."""
    return QKeySequence(key).toString(QKeySequence.SequenceFormat.NativeText)


def describe_shortcuts(shortcuts: list[tuple[str, str]]) -> str:
    """One line per key, for tooltips: "Ctrl+2  밝고 신나게"."""
    if not shortcuts:
        return "말투 단축키가 없어요"
    return "\n".join(f"{display_text(key)}  {style_label(style)}" for key, style in shortcuts)


def shortcut_problem(sequence: QKeySequence, mini_bar_hotkey: str = "") -> str | None:
    """Why `sequence` cannot be a style key, or None if it can."""
    if sequence.isEmpty():
        return "단축키 칸을 누른 뒤 쓸 조합을 눌러 주세요."
    combination = sequence[0]
    key = combination.key()
    modifiers = combination.keyboardModifiers()
    function_key = Qt.Key.Key_F1.value <= key.value <= Qt.Key.Key_F24.value
    if not modifiers & _STRONG_MODIFIERS and not function_key:
        return "Ctrl이나 Alt를 함께 눌러 주세요. 그냥 누르는 키는 글자 입력을 막아요."
    only_alt = modifiers == Qt.KeyboardModifier.AltModifier
    if only_alt and Qt.Key.Key_1.value <= key.value <= Qt.Key.Key_9.value:
        return f"{PHRASE_KEYS_TEXT}는 미니 입력 바에서 자주 쓰는 문장을 재생하는 키예요."
    for standard in _EDITING_KEYS:
        if any(
            sequence.matches(binding) == QKeySequence.SequenceMatch.ExactMatch
            for binding in QKeySequence.keyBindings(standard)
        ):
            return "복사, 붙여넣기 같은 글자 편집에 쓰는 조합이에요."
    if (
        mini_bar_hotkey
        and sequence.matches(QKeySequence(mini_bar_hotkey)) == QKeySequence.SequenceMatch.ExactMatch
    ):
        return "미니 입력 바를 여닫는 단축키와 같아요."
    return None


class StyleShortcutBinder(QObject):
    """Puts the style keys on one window and keeps them in step with the settings."""

    def __init__(self, window: QWidget, controller) -> None:
        super().__init__(window)
        self._window = window
        self._controller = controller
        self._shortcuts: list[QShortcut] = []
        controller.style_shortcuts_changed.connect(self.rebuild)
        self.rebuild()

    def rebuild(self) -> None:
        for shortcut in self._shortcuts:
            shortcut.setEnabled(False)
            shortcut.deleteLater()
        self._shortcuts.clear()
        for key, style in self._controller.style_shortcuts():
            sequence = QKeySequence(key)
            if sequence.isEmpty():
                continue
            shortcut = QShortcut(sequence, self._window)
            shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
            shortcut.setAutoRepeat(False)
            shortcut.activated.connect(lambda style=style: self._controller.switch_style(style))
            self._shortcuts.append(shortcut)


class _ShortcutRow(QWidget):
    remove_requested = Signal(QWidget)

    def __init__(self, key: str, style: str) -> None:
        super().__init__()
        self.key_edit = QKeySequenceEdit(QKeySequence(key))
        self.key_edit.setMaximumSequenceLength(1)
        self.key_edit.setClearButtonEnabled(True)
        self.key_edit.setFixedWidth(160)
        self.key_edit.setToolTip("칸을 누르고 쓸 조합을 눌러요 (예: Ctrl+1)")
        self.style_combo = StyleCombo()
        self.style_combo.set_instruct(style)
        remove = QToolButton()
        remove.setObjectName("IconButton")
        remove.setText("✕")
        remove.setToolTip("이 단축키 지우기")
        remove.clicked.connect(lambda: self.remove_requested.emit(self))
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        layout.addWidget(self.key_edit)
        layout.addWidget(self.style_combo, 1)
        layout.addWidget(remove)

    def key_text(self) -> str:
        return self.key_edit.keySequence().toString(QKeySequence.SequenceFormat.PortableText)


class StyleShortcutDialog(QDialog):
    """Edit which key switches to which style."""

    def __init__(self, controller, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._controller = controller
        self._rows: list[_ShortcutRow] = []
        self.setWindowTitle("말투 단축키")
        self.setMinimumWidth(460)

        intro = QLabel(
            "단축키를 누르면 입력하는 문장의 말투가 바로 바뀌어요. 메인 창과 미니 입력 바에서 동작해요.\n"
            f"자주 쓰는 문장 재생은 {PHRASE_KEYS_TEXT}예요."
        )
        intro.setObjectName("Muted")
        intro.setWordWrap(True)
        self._rows_layout = QVBoxLayout()
        self._rows_layout.setSpacing(6)
        self._add_button = QPushButton("단축키 추가")
        self._add_button.clicked.connect(self._add_empty_row)
        reset = QPushButton("기본값으로")
        reset.setToolTip("Ctrl+1~5: 기본, 밝고 신나게, 차분하게, 슬프게, 화난 듯이")
        reset.clicked.connect(self._reset)
        tools = QHBoxLayout()
        tools.addWidget(self._add_button)
        tools.addWidget(reset)
        tools.addStretch(1)
        self._error = QLabel()
        self._error.setObjectName("ErrorText")
        self._error.setWordWrap(True)
        self._error.hide()
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._save)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.addWidget(intro)
        if not controller.style_supported:
            note = QLabel("지금 음성은 말투를 지원하지 않아요. 말투는 1.7B 음성에서만 적용돼요.")
            note.setObjectName("ErrorText")
            note.setWordWrap(True)
            layout.addWidget(note)
        layout.addLayout(self._rows_layout)
        layout.addLayout(tools)
        layout.addWidget(self._error)
        layout.addWidget(buttons)

        for key, style in controller.style_shortcuts():
            self._add_row(key, style)
        self._update_add_button()

    def _add_row(self, key: str, style: str) -> _ShortcutRow:
        row = _ShortcutRow(key, style)
        row.remove_requested.connect(self._remove_row)
        self._rows.append(row)
        self._rows_layout.addWidget(row)
        self._update_add_button()
        return row

    def _add_empty_row(self) -> None:
        used = {row.key_text().lower() for row in self._rows}
        free = next((f"Ctrl+{n}" for n in range(1, 10) if f"ctrl+{n}" not in used), "")
        row = self._add_row(free, "")
        row.key_edit.setFocus()

    def _remove_row(self, row: QWidget) -> None:
        if row in self._rows:
            self._rows.remove(row)
            row.deleteLater()
        self._update_add_button()

    def _reset(self) -> None:
        for row in list(self._rows):
            self._remove_row(row)
        for entry in default_style_shortcuts():
            self._add_row(entry["key"], entry["style"])

    def _update_add_button(self) -> None:
        self._add_button.setEnabled(len(self._rows) < MAX_STYLE_SHORTCUTS)

    def _show_error(self, text: str) -> None:
        self._error.setText(text)
        self._error.show()

    def _save(self) -> None:
        shortcuts: list[tuple[str, str]] = []
        seen: set[str] = set()
        hotkey = self._controller.settings.hotkey if self._controller.settings.hotkey_enabled else ""
        for number, row in enumerate(self._rows, 1):
            problem = shortcut_problem(row.key_edit.keySequence(), hotkey)
            if problem:
                self._show_error(f"{number}번째 줄: {problem}")
                row.key_edit.setFocus()
                return
            key = row.key_text()
            if key.lower() in seen:
                self._show_error(f"{display_text(key)} 단축키를 두 번 썼어요.")
                row.key_edit.setFocus()
                return
            seen.add(key.lower())
            shortcuts.append((key, row.style_combo.instruct()))
        self._controller.set_style_shortcuts(shortcuts)
        self.accept()


def edit_style_shortcuts(parent: QWidget, controller) -> None:
    StyleShortcutDialog(controller, parent).exec()
