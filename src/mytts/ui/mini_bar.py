"""Mini input bar: a small always-on-top window for typing over a game or OBS.

The global hotkey toggles it. Opening it remembers the window that was in front, takes the
keyboard focus and restores the last IME mode (Hangul or English); closing it saves the IME mode
and hands the focus back to the remembered window.
"""

from __future__ import annotations

import logging

from PySide6.QtCore import QEvent, QObject, QPoint, QRect, Qt, QTimer
from PySide6.QtGui import QCloseEvent, QGuiApplication, QKeyEvent, QMouseEvent
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .. import win32
from ..phrases import Phrase
from ..styles import style_label
from . import theme
from .flow_layout import FlowLayout
from .phrase_panel import phrase_tooltip
from .style_shortcuts import StyleShortcutBinder, describe_shortcuts

log = logging.getLogger(__name__)

BAR_WIDTH = 560
BOTTOM_GAP = 80
MAX_HISTORY = 50
MAX_PHRASE_KEYS = 9
STYLE_LABEL_CHARS = 12
NOTICE_MS = 5000
# The IME context is only usable once Windows has finished activating the window.
_IME_DELAY_MS = 50
# Activation flickers while the bar opens; only a loss that lasts this long hides the bar.
_DEACTIVATION_CHECK_MS = 150

PLACEHOLDERS = {
    "ready": "말할 내용을 입력하고 Enter",
    "loading": "음성을 불러오는 중이에요. 미리 입력해도 돼요",
    "no_voice": "먼저 메인 창에서 음성을 추가하세요",
    "error": "음성에 문제가 있어요. 메인 창을 확인하세요",
}
_STATE_TIPS = {
    "ready": "준비됐어요",
    "loading": "음성을 불러오는 중이에요",
    "no_voice": "음성이 없어요",
    "error": "음성에 문제가 있어요",
    "speaking": "말하는 중이에요",
}


class MiniBar(QWidget):
    """Frameless tool window: one input line, the current style, a stop button and up to nine phrase
    chips. Alt+1 to Alt+9 play the chips; the style shortcuts (Ctrl+1 to Ctrl+5 by default) work here too."""

    def __init__(self, controller) -> None:
        super().__init__(
            None,
            Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint,
        )
        self._controller = controller
        self._history: list[str] = []
        self._history_pos = 0
        self._draft = ""
        self._previous_hwnd = 0
        self._was_active = False
        self._drag_offset: QPoint | None = None
        self._chips: dict[str, QPushButton] = {}

        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_QuitOnClose, False)
        self.setWindowTitle("MyTTS 미니 입력 바")
        self.setFixedWidth(BAR_WIDTH)

        self._dot = QLabel()
        self._dot.setObjectName("StateDot")
        self._edit = QLineEdit()
        self._edit.setObjectName("MiniBarEdit")
        self._edit.installEventFilter(self)
        self._stop_button = QToolButton()
        self._stop_button.setObjectName("IconButton")
        self._stop_button.setText("■")
        self._stop_button.setToolTip("정지")
        self._stop_button.setFixedSize(34, 34)
        stop_font = self._stop_button.font()
        stop_font.setPointSize(13)
        self._stop_button.setFont(stop_font)
        self._stop_button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._stop_button.clicked.connect(self._on_stop_clicked)
        self._style_label = QLabel()
        self._style_label.setObjectName("Muted")

        self._notice = QLabel()
        self._notice.setObjectName("ErrorText")
        self._notice.setWordWrap(True)
        self._notice.hide()
        self._chip_area = QWidget()
        self._flow = FlowLayout(self._chip_area, h_spacing=6, v_spacing=6)

        row = QHBoxLayout()
        row.setSpacing(8)
        row.addSpacing(2)
        row.addWidget(self._dot, 0, Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(self._edit, 1)
        row.addWidget(self._style_label, 0, Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(self._stop_button, 0, Qt.AlignmentFlag.AlignVCenter)

        self._frame = QFrame()
        self._frame.setObjectName("MiniBarFrame")
        frame_layout = QVBoxLayout(self._frame)
        frame_layout.setContentsMargins(10, 10, 10, 10)
        frame_layout.setSpacing(8)
        frame_layout.addLayout(row)
        frame_layout.addWidget(self._notice)
        frame_layout.addWidget(self._chip_area)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(self._frame)

        self._notice_timer = QTimer(self)
        self._notice_timer.setSingleShot(True)
        self._notice_timer.setInterval(NOTICE_MS)
        self._notice_timer.timeout.connect(self._hide_notice)
        self._deactivation_timer = QTimer(self)
        self._deactivation_timer.setSingleShot(True)
        self._deactivation_timer.setInterval(_DEACTIVATION_CHECK_MS)
        self._deactivation_timer.timeout.connect(self._check_deactivated)

        controller.voice_state_changed.connect(self._on_voice_state_changed)
        controller.speaking_changed.connect(self._on_speaking_changed)
        controller.voices_changed.connect(self._on_voices_changed)
        controller.phrases_changed.connect(self._rebuild_chips)
        controller.style_changed.connect(self._rebuild_chips)
        controller.style_changed.connect(self._refresh_style)
        controller.style_shortcuts_changed.connect(self._refresh_style)
        controller.phrase_ready_changed.connect(self._update_chip)
        controller.message.connect(self._on_message)
        self._style_binder = StyleShortcutBinder(self, controller)
        self._rebuild_chips()
        self._refresh_state()
        self._refresh_style()

    # ---- public ----------------------------------------------------------------------------

    def open_bar(self) -> None:
        """Show the bar (or bring it forward) with the keyboard focus in the input line."""
        self._remember_foreground()
        if not self.isVisible():
            self._was_active = False
            self._fit_height()
            self.move(self._start_position())
            self.show()
        self._activate()

    def close_bar(self, restore_focus: bool = True) -> None:
        """Hide the bar, keep its IME mode for next time and give the focus back if asked."""
        if not self.isVisible():
            return
        hangul = win32.get_ime_hangul(int(self.winId()))
        if hangul is not None:
            self._controller.set_mini_bar_hangul(hangul)
        self._drag_offset = None
        self._deactivation_timer.stop()
        self._hide_notice()
        self.hide()
        previous, self._previous_hwnd = self._previous_hwnd, 0
        if restore_focus and win32.is_window(previous):
            win32.activate_window(previous)

    def toggle(self) -> None:
        """Hotkey action: open, close when it is in front, or bring it forward when it is not."""
        if not self.isVisible():
            self.open_bar()
        elif self.isActiveWindow():
            self.close_bar()
        else:
            self._remember_foreground()
            self._activate()

    # ---- Qt event handlers -----------------------------------------------------------------

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt override
        if watched is self._edit and event.type() == QEvent.Type.KeyPress and self._handle_key(event):
            return True
        return super().eventFilter(watched, event)

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802 - Qt override
        super().changeEvent(event)
        if event.type() == QEvent.Type.ActivationChange:
            if self.isActiveWindow():
                self._was_active = True
            self._deactivation_timer.start()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 - Qt override
        self.close_bar()  # e.g. Alt+F4: same as Esc
        super().closeEvent(event)

    # Presses on the frame, the dot, the notice or between chips reach the bar itself (the
    # input line and the buttons take theirs), so dragging works everywhere except on controls.
    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802 - Qt override
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = event.globalPosition().toPoint() - self.pos()
            self.setCursor(Qt.CursorShape.SizeAllCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802 - Qt override
        if self._drag_offset is not None and event.buttons() & Qt.MouseButton.LeftButton:
            self.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802 - Qt override
        if self._drag_offset is not None and event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = None
            self.unsetCursor()
            self._controller.set_mini_bar_pos(self.x(), self.y())
            event.accept()
            return
        super().mouseReleaseEvent(event)

    # ---- keys ------------------------------------------------------------------------------

    def _handle_key(self, event: QKeyEvent) -> bool:
        key = event.key()
        modifiers = event.modifiers()
        ctrl = bool(modifiers & Qt.KeyboardModifier.ControlModifier)
        alt = bool(modifiers & Qt.KeyboardModifier.AltModifier)
        shift_or_meta = bool(
            modifiers & (Qt.KeyboardModifier.ShiftModifier | Qt.KeyboardModifier.MetaModifier)
        )
        keypad = bool(modifiers & Qt.KeyboardModifier.KeypadModifier)
        plain = not ctrl and not alt and not shift_or_meta
        # Enter and history keys run on the next event-loop turn, so a Korean syllable still being
        # composed in the IME is committed to the text first.
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and plain:
            QTimer.singleShot(0, self._submit)
        elif key == Qt.Key.Key_Escape and plain:
            self.close_bar()
        elif key == Qt.Key.Key_Up and plain:
            QTimer.singleShot(0, self._history_back)
        elif key == Qt.Key.Key_Down and plain:
            QTimer.singleShot(0, self._history_forward)
        elif alt and not ctrl and not shift_or_meta and not keypad and Qt.Key.Key_1 <= key <= Qt.Key.Key_9:
            # Top-row digits only: Alt with number-pad digits types Windows Alt codes.
            self._play_nth(key - Qt.Key.Key_1)
        else:
            return False
        return True

    def _submit(self) -> None:
        text = self._edit.text().strip()
        if not text or not self._controller.speak(text):
            return
        self._edit.clear()
        self._remember_sent(text)
        if self._controller.settings.mini_bar_hide_after_send:
            self.close_bar()

    def _remember_sent(self, text: str) -> None:
        if not self._history or self._history[-1] != text:
            self._history.append(text)
            del self._history[:-MAX_HISTORY]
        self._history_pos = len(self._history)
        self._draft = ""

    def _history_back(self) -> None:
        if self._history_pos <= 0:
            return
        if self._history_pos == len(self._history):
            self._draft = self._edit.text()  # keep the unsent text for when the user comes back down
        self._history_pos -= 1
        self._edit.setText(self._history[self._history_pos])

    def _history_forward(self) -> None:
        if self._history_pos >= len(self._history):
            return
        self._history_pos += 1
        at_draft = self._history_pos == len(self._history)
        self._edit.setText(self._draft if at_draft else self._history[self._history_pos])

    def _play_nth(self, index: int) -> None:
        phrases = self._controller.phrase_list()[:MAX_PHRASE_KEYS]
        if index < len(phrases):
            self._play_phrase(phrases[index].id)

    def _play_phrase(self, phrase_id: str) -> None:
        if self._controller.play_phrase(phrase_id) and self._controller.settings.mini_bar_hide_after_send:
            self.close_bar()

    # ---- controller signals ----------------------------------------------------------------

    def _on_voice_state_changed(self, _state: str, _detail: str) -> None:
        self._refresh_state()

    def _on_speaking_changed(self, _speaking: bool) -> None:
        self._refresh_state()

    def _on_voices_changed(self) -> None:
        self._rebuild_chips()
        self._refresh_state()

    def _on_message(self, text: str, is_error: bool) -> None:
        if not is_error or not self.isVisible():
            return
        self._notice.setText(text)
        self._notice.show()
        self._notice_timer.start()
        self._fit_height()

    def _on_stop_clicked(self) -> None:
        self._controller.stop()

    def _refresh_state(self) -> None:
        state = self._controller.voice_state
        speaking = bool(self._controller.speaking)
        self._edit.setPlaceholderText(PLACEHOLDERS.get(state, PLACEHOLDERS["ready"]))
        dot_state = "speaking" if speaking else state
        tip = _STATE_TIPS.get(dot_state, "")
        detail = self._controller.voice_detail
        if dot_state == "error" and detail:
            tip = f"{tip}: {detail}"
        self._dot.setProperty("state", dot_state)
        self._dot.setToolTip(tip)
        theme.repolish(self._dot)
        self._stop_button.setEnabled(speaking)

    def _rebuild_chips(self) -> None:
        self._flow.clear()
        self._chips.clear()
        phrases = self._controller.phrase_list()[:MAX_PHRASE_KEYS]
        for number, phrase in enumerate(phrases, start=1):
            chip = QPushButton(f"{number} {phrase.display}")
            chip.setObjectName("Chip")
            chip.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # the input line keeps the focus and the IME
            chip.clicked.connect(lambda _checked=False, pid=phrase.id: self._play_phrase(pid))
            self._apply_ready(chip, phrase, number)
            self._flow.addWidget(chip)
            chip.show()
            self._chips[phrase.id] = chip
        self._chip_area.setVisible(bool(phrases))
        self._fit_height()

    def _update_chip(self, phrase_id: str) -> None:
        chip = self._chips.get(phrase_id)
        if chip is None:
            return
        phrases = self._controller.phrase_list()[:MAX_PHRASE_KEYS]
        number = next((i for i, p in enumerate(phrases, start=1) if p.id == phrase_id), 0)
        if number:
            self._apply_ready(chip, phrases[number - 1], number)

    def _apply_ready(self, chip: QPushButton, phrase: Phrase, number: int) -> None:
        ready = bool(self._controller.is_phrase_ready(phrase))
        chip.setProperty("ready", ready)
        chip.setToolTip(phrase_tooltip(phrase, ready, shortcut=f"Alt+{number}"))
        theme.repolish(chip)

    def _refresh_style(self) -> None:
        """Show the style typed text is spoken in; hidden for voices that ignore styles."""
        controller = self._controller
        supported = controller.style_supported
        self._style_label.setVisible(supported)
        if supported:
            self._style_label.setText(style_label(controller.settings.speech_style, STYLE_LABEL_CHARS))
            self._style_label.setToolTip("지금 말투\n" + describe_shortcuts(controller.style_shortcuts()))

    # ---- window helpers --------------------------------------------------------------------

    def _hide_notice(self) -> None:
        self._notice_timer.stop()
        if not self._notice.isHidden():
            self._notice.hide()
            self._fit_height()

    def _fit_height(self) -> None:
        """Make the window exactly as tall as its content needs at the fixed width."""
        for widget in (self._chip_area, self._notice, self._frame):
            widget.updateGeometry()
        self.layout().activate()
        height = self.heightForWidth(BAR_WIDTH)
        if height <= 0:
            height = self.sizeHint().height()
        self.setFixedHeight(height)

    def _start_position(self) -> QPoint:
        """The saved position when it is on a screen, else bottom centre of the primary screen."""
        saved = self._controller.settings.mini_bar_pos
        if saved:
            point = QPoint(int(saved[0]), int(saved[1]))
            screen = QGuiApplication.screenAt(point)
            if screen is not None:
                return self._inside(point, screen.availableGeometry())
        area = QGuiApplication.primaryScreen().availableGeometry()
        x = area.x() + (area.width() - self.width()) // 2
        y = area.y() + area.height() - BOTTOM_GAP - self.height()
        return self._inside(QPoint(x, y), area)

    def _inside(self, point: QPoint, area: QRect) -> QPoint:
        """`point` moved just enough to keep the whole bar inside `area`."""
        x = max(area.left(), min(point.x(), area.x() + area.width() - self.width()))
        y = max(area.top(), min(point.y(), area.y() + area.height() - self.height()))
        return QPoint(x, y)

    def _activate(self) -> None:
        self.raise_()
        self.activateWindow()
        win32.activate_window(int(self.winId()))
        self._edit.setFocus(Qt.FocusReason.OtherFocusReason)
        QTimer.singleShot(_IME_DELAY_MS, self._restore_ime_mode)

    def _restore_ime_mode(self) -> None:
        if self.isVisible():
            win32.set_ime_hangul(int(self.winId()), self._controller.settings.mini_bar_hangul)

    def _remember_foreground(self) -> None:
        hwnd = win32.get_foreground_window()
        self._previous_hwnd = 0 if not hwnd or self._is_own_window(hwnd) else hwnd

    @staticmethod
    def _is_own_window(hwnd: int) -> bool:
        return any(int(widget.internalWinId() or 0) == hwnd for widget in QApplication.topLevelWidgets())

    def _check_deactivated(self) -> None:
        if (
            self.isVisible()
            and self._was_active
            and not self.isActiveWindow()
            and self._controller.settings.mini_bar_hide_after_send
        ):
            log.debug("Mini bar lost activation; hiding it")
            self.close_bar(restore_focus=False)
