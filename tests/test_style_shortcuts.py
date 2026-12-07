"""Style shortcuts: which keys are allowed, the tooltip text and the keys bound to a window."""

from __future__ import annotations

import pytest
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QKeySequence
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QLineEdit, QVBoxLayout, QWidget

from mytts.settings import DEFAULT_HOTKEY
from mytts.styles import STYLE_PRESETS
from mytts.ui.style_shortcuts import StyleShortcutBinder, describe_shortcuts, shortcut_problem

BRIGHT = STYLE_PRESETS[1].instruct
CALM = STYLE_PRESETS[2].instruct
CTRL = Qt.KeyboardModifier.ControlModifier
ALT = Qt.KeyboardModifier.AltModifier


@pytest.fixture(autouse=True)
def _gui(qapp):
    return qapp


@pytest.mark.parametrize("key", ["Ctrl+1", "Ctrl+5", "Ctrl+9", "Ctrl+Alt+3", "Ctrl+Shift+2", "Alt+Q", "F5"])
def test_allowed_keys(key):
    assert shortcut_problem(QKeySequence(key), DEFAULT_HOTKEY) is None


@pytest.mark.parametrize(
    ("key", "reason"),
    [
        ("", "눌러 주세요"),
        ("A", "Ctrl이나 Alt"),
        ("Shift+A", "Ctrl이나 Alt"),
        ("5", "Ctrl이나 Alt"),
        ("Alt+1", "Alt+1~9"),
        ("Alt+9", "Alt+1~9"),
        ("Ctrl+C", "글자 편집"),
        ("Ctrl+V", "글자 편집"),
        ("Ctrl+X", "글자 편집"),
        ("Ctrl+A", "글자 편집"),
        ("Ctrl+Z", "글자 편집"),
        ("Ctrl+Left", "글자 편집"),
        (DEFAULT_HOTKEY, "여닫는"),
    ],
)
def test_rejected_keys(key, reason):
    problem = shortcut_problem(QKeySequence(key), DEFAULT_HOTKEY)
    assert problem is not None
    assert reason in problem


def test_the_mini_bar_key_is_free_while_its_hotkey_is_off():
    assert shortcut_problem(QKeySequence(DEFAULT_HOTKEY), "") is None


def test_describe_shortcuts():
    assert describe_shortcuts([("Ctrl+1", ""), ("Ctrl+2", BRIGHT)]).splitlines() == [
        "Ctrl+1  기본",
        "Ctrl+2  밝고 신나게",
    ]
    assert describe_shortcuts([]) == "말투 단축키가 없어요"


class FakeController(QObject):
    style_shortcuts_changed = Signal()

    def __init__(self, shortcuts: list[tuple[str, str]]) -> None:
        super().__init__()
        self.shortcuts = shortcuts
        self.switched: list[str] = []

    def style_shortcuts(self) -> list[tuple[str, str]]:
        return list(self.shortcuts)

    def switch_style(self, style: str) -> None:
        self.switched.append(style)


@pytest.fixture
def window():
    widget = QWidget()
    edit = QLineEdit()
    QVBoxLayout(widget).addWidget(edit)
    widget.show()
    widget.activateWindow()
    assert QTest.qWaitForWindowActive(widget)
    edit.setFocus()
    yield widget, edit
    widget.close()
    widget.deleteLater()


def test_keys_switch_the_style_while_typing(window):
    widget, edit = window
    controller = FakeController([("Ctrl+1", ""), ("Ctrl+2", BRIGHT)])
    StyleShortcutBinder(widget, controller)

    QTest.keyClicks(edit, "hi")  # QTest only types Latin-1 text
    QTest.keyClick(edit, Qt.Key.Key_2, CTRL)
    QTest.keyClick(edit, Qt.Key.Key_1, CTRL)
    QTest.keyClick(edit, Qt.Key.Key_3, CTRL)  # not bound

    assert controller.switched == [BRIGHT, ""]
    assert edit.text() == "hi"  # the shortcut keys typed nothing


def test_changed_keys_replace_the_old_ones(window):
    widget, edit = window
    controller = FakeController([("Ctrl+1", "")])
    StyleShortcutBinder(widget, controller)

    controller.shortcuts = [("Ctrl+Alt+1", CALM)]
    controller.style_shortcuts_changed.emit()
    QTest.keyClick(edit, Qt.Key.Key_1, CTRL)
    QTest.keyClick(edit, Qt.Key.Key_1, CTRL | ALT)

    assert controller.switched == [CALM]
