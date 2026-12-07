"""Main window: voice choice, text input with style and speed, phrases, output and mini-bar options."""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import QByteArray, QMimeData, QSize, Qt, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import (
    QCloseEvent,
    QDesktopServices,
    QDragEnterEvent,
    QDropEvent,
    QKeyEvent,
    QShowEvent,
    QTextCursor,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSlider,
    QStackedWidget,
    QStatusBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .. import APP_NAME, paths, win32
from ..audio_output import OutputDevice
from ..controller import AppController
from ..hotkey import Hotkey
from ..settings import SPEED_MAX, SPEED_MIN, VOLUME_MAX, VOLUME_MIN
from ..voices import format_bytes
from . import theme
from .help_dialog import show_help
from .hotkey_edit import HotkeyEdit
from .phrase_panel import PhrasePanel
from .style_combo import StyleCombo
from .style_shortcuts import StyleShortcutBinder, describe_shortcuts, edit_style_shortcuts
from .voice_import import import_voice

log = logging.getLogger(__name__)

_INFO_MESSAGE_MS = 6000
_ERROR_MESSAGE_MS = 15000
_DEFAULT_SIZE = QSize(540, 800)
_SPEED_STEP = 5  # percent


def _card() -> QFrame:
    card = QFrame()
    card.setObjectName("Card")
    return card


def _label(text: str, object_name: str = "") -> QLabel:
    label = QLabel(text)
    if object_name:
        label.setObjectName(object_name)
    return label


def _speed_text(percent: int) -> str:
    text = f"{percent / 100:.2f}"
    return (text[:-1] if text.endswith("0") else text) + "x"


class SpeechEdit(QPlainTextEdit):
    """Enter speaks, Shift+Enter starts a new line, Up in an empty box recalls the last text."""

    submitted = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.last_sent = ""

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt override
        # About four lines. The default hint is much taller and squeezed the phrase chips;
        # the box still takes any extra height because its card has the stretch.
        margins = 2 * (int(self.document().documentMargin()) + self.frameWidth())
        return QSize(super().sizeHint().width(), 4 * self.fontMetrics().lineSpacing() + margins)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802 - Qt override
        key = event.key()
        shift = event.modifiers() & Qt.KeyboardModifier.ShiftModifier
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not shift:
            # Deferred so that a Korean IME composition is committed to the text first.
            QTimer.singleShot(0, self.submitted.emit)
            event.accept()
            return
        if key == Qt.Key.Key_Up and not self.toPlainText() and self.last_sent:
            self.setPlainText(self.last_sent)
            self.moveCursor(QTextCursor.MoveOperation.End)
            event.accept()
            return
        super().keyPressEvent(event)


class MainWindow(QMainWindow):
    mini_bar_requested = Signal()

    def __init__(self, controller: AppController) -> None:
        super().__init__()
        self._controller = controller
        self.setWindowTitle(APP_NAME)
        self.setAcceptDrops(True)

        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(14, 14, 14, 8)
        root.setSpacing(10)
        root.addWidget(self._build_voice_card())
        self._stack = QStackedWidget()
        self._stack.addWidget(self._build_empty_page())
        self._stack.addWidget(self._build_speech_page())
        root.addWidget(self._stack, 1)
        root.addWidget(self._build_output_card())
        root.addWidget(self._build_mini_bar_card())
        self.setCentralWidget(central)
        self._build_status_bar()

        self._connect_controller()
        self._load_settings_into_widgets()
        self._refresh_voices()
        self._refresh_state()
        self._refresh_devices()
        self._refresh_hotkey()
        self._refresh_style()
        self._refresh_style_keys()
        self._restore_geometry()

    # ---- layout ----------------------------------------------------------------------------

    def _build_voice_card(self) -> QFrame:
        card = _card()
        layout = QVBoxLayout(card)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(6)

        row = QHBoxLayout()
        row.setSpacing(8)
        row.addWidget(_label("음성", "SectionTitle"))
        self._voice_combo = QComboBox()
        self._voice_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._voice_combo.setPlaceholderText("음성 없음")
        self._voice_combo.activated.connect(self._on_voice_chosen)
        row.addWidget(self._voice_combo, 1)
        add_button = QPushButton("추가")
        add_button.setToolTip("학습한 음성 폴더(checkpoint-epoch-N)를 추가해요")
        add_button.clicked.connect(self._import_voice)
        row.addWidget(add_button)

        self._voice_menu = QMenu(self)
        self._rename_action = self._voice_menu.addAction("이름 바꾸기…", self._rename_voice)
        self._open_folder_action = self._voice_menu.addAction("폴더 열기", self._open_voice_folder)
        self._reload_action = self._voice_menu.addAction("다시 불러오기", self._controller.reload_voice)
        self._voice_menu.addSeparator()
        self._remove_action = self._voice_menu.addAction("지우기…", self._remove_voice)
        self._voice_menu.addSeparator()
        self._voice_menu.addAction("가져온 음성 보관 폴더 열기", self._open_user_voices_folder)
        self._voice_menu.aboutToShow.connect(self._update_voice_menu)
        menu_button = QToolButton()
        menu_button.setObjectName("IconButton")
        menu_button.setText("⋯")
        menu_button.setToolTip("음성 관리")
        menu_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        menu_button.setStyleSheet("QToolButton::menu-indicator { image: none; width: 0px; }")
        menu_button.setMenu(self._voice_menu)
        row.addWidget(menu_button)
        layout.addLayout(row)

        status = QHBoxLayout()
        status.setSpacing(8)
        self._state_dot = QLabel()
        self._state_dot.setObjectName("StateDot")
        self._state_dot.setFixedSize(10, 10)
        status.addWidget(self._state_dot, 0, Qt.AlignmentFlag.AlignVCenter)
        self._state_label = _label("", "Muted")
        self._state_label.setWordWrap(True)
        status.addWidget(self._state_label, 1)
        layout.addLayout(status)
        return card

    def _build_empty_page(self) -> QWidget:
        page = _card()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(28, 24, 28, 24)
        layout.setSpacing(12)
        layout.addStretch(1)
        title = _label("음성 폴더를 추가해 주세요", "EmptyTitle")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)
        body = _label(
            "Colab에서 학습한 결과 폴더(checkpoint-epoch-N)를 고르거나 "
            "이 창에 끌어다 놓으면 바로 쓸 수 있어요.\n"
            "MyTTS.exe 옆 voices 폴더에 넣어 두어도 돼요.",
            "Muted",
        )
        body.setWordWrap(True)
        body.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(body)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        choose = QPushButton("음성 폴더 선택")
        choose.setObjectName("Primary")
        choose.clicked.connect(self._import_voice)
        buttons.addWidget(choose)
        help_button = QPushButton("도움말")
        help_button.clicked.connect(self._show_help)
        buttons.addWidget(help_button)
        buttons.addStretch(1)
        layout.addLayout(buttons)
        self._problems_label = _label("", "ErrorText")
        self._problems_label.setWordWrap(True)
        self._problems_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._problems_label.hide()
        layout.addWidget(self._problems_label)
        layout.addStretch(1)
        return page

    def _build_speech_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)

        card = _card()
        box = QVBoxLayout(card)
        box.setContentsMargins(12, 12, 12, 10)
        box.setSpacing(8)
        self._text_edit = SpeechEdit()
        self._text_edit.setPlaceholderText("말할 내용을 입력하세요")
        self._text_edit.setTabChangesFocus(True)
        self._text_edit.setMinimumHeight(90)
        self._text_edit.submitted.connect(self._speak)
        box.addWidget(self._text_edit, 1)

        options = QHBoxLayout()
        options.setSpacing(8)
        options.addWidget(_label("말투", "Muted"))
        self._style_combo = StyleCombo()
        self._style_combo.style_changed.connect(self._controller.set_speech_style)
        options.addWidget(self._style_combo)
        self._style_keys_button = QPushButton("단축키")
        self._style_keys_button.clicked.connect(self._edit_style_shortcuts)
        options.addWidget(self._style_keys_button)
        options.addSpacing(12)
        options.addWidget(_label("속도", "Muted"))
        self._speed_slider = QSlider(Qt.Orientation.Horizontal)
        self._speed_slider.setRange(round(SPEED_MIN * 100), round(SPEED_MAX * 100))
        self._speed_slider.setSingleStep(_SPEED_STEP)
        self._speed_slider.setPageStep(_SPEED_STEP * 2)
        self._speed_slider.setMinimumWidth(110)
        self._speed_slider.setToolTip("음높이는 그대로 두고 빠르기만 바꿔요")
        self._speed_slider.valueChanged.connect(self._on_speed_changed)
        options.addWidget(self._speed_slider, 1)
        self._speed_value = _label("1.0x", "Muted")
        self._speed_value.setMinimumWidth(42)
        options.addWidget(self._speed_value)
        box.addLayout(options)

        actions = QHBoxLayout()
        actions.setSpacing(8)
        hint = _label("Enter 말하기 · Shift+Enter 줄바꿈 · ↑ 이전 문장", "Muted")
        hint.setWordWrap(True)
        actions.addWidget(hint, 1)
        self._stop_button = QPushButton("정지")
        self._stop_button.setObjectName("Danger")
        self._stop_button.clicked.connect(self._controller.stop)
        actions.addWidget(self._stop_button)
        self._speak_button = QPushButton("말하기")
        self._speak_button.setObjectName("Primary")
        self._speak_button.clicked.connect(self._speak)
        actions.addWidget(self._speak_button)
        box.addLayout(actions)
        layout.addWidget(card, 1)

        phrase_card = _card()
        phrase_box = QVBoxLayout(phrase_card)
        phrase_box.setContentsMargins(12, 10, 12, 12)
        self._phrase_panel = PhrasePanel(self._controller, text_source=self._current_text)
        phrase_box.addWidget(self._phrase_panel)
        layout.addWidget(phrase_card)
        return page

    def _build_output_card(self) -> QFrame:
        card = _card()
        grid = QGridLayout(card)
        grid.setContentsMargins(12, 10, 12, 10)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(8)
        grid.addWidget(_label("출력", "SectionTitle"), 0, 0, 1, 3)
        grid.addWidget(_label("장치", "Muted"), 1, 0)
        self._device_combo = QComboBox()
        self._device_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._device_combo.setMinimumContentsLength(16)
        self._device_combo.activated.connect(self._on_device_chosen)
        grid.addWidget(self._device_combo, 1, 1)
        refresh = QToolButton()
        refresh.setObjectName("IconButton")
        refresh.setText("⟳")
        refresh.setToolTip("장치 다시 찾기 (헤드셋을 꽂았거나 VB-CABLE을 설치했을 때)")
        refresh.clicked.connect(self._controller.refresh_devices)
        grid.addWidget(refresh, 1, 2)
        grid.addWidget(_label("음량", "Muted"), 2, 0)
        self._volume_slider = QSlider(Qt.Orientation.Horizontal)
        self._volume_slider.setRange(VOLUME_MIN, VOLUME_MAX)
        self._volume_slider.setSingleStep(5)
        self._volume_slider.setPageStep(10)
        self._volume_slider.valueChanged.connect(self._on_volume_changed)
        grid.addWidget(self._volume_slider, 2, 1)
        self._volume_value = _label("100%", "Muted")
        self._volume_value.setMinimumWidth(42)
        grid.addWidget(self._volume_value, 2, 2)
        grid.setColumnStretch(1, 1)
        return card

    def _build_mini_bar_card(self) -> QFrame:
        card = _card()
        layout = QVBoxLayout(card)
        layout.setContentsMargins(12, 10, 12, 10)
        layout.setSpacing(8)

        header = QHBoxLayout()
        header.addWidget(_label("미니 입력 바", "SectionTitle"))
        header.addStretch(1)
        open_button = QPushButton("열기")
        open_button.setToolTip("게임이나 방송 화면 위에 작은 입력 창을 띄워요")
        open_button.clicked.connect(self.mini_bar_requested)
        header.addWidget(open_button)
        layout.addLayout(header)

        hotkey_row = QHBoxLayout()
        hotkey_row.setSpacing(8)
        self._hotkey_check = QCheckBox("단축키로 열고 닫기")
        self._hotkey_check.toggled.connect(self._controller.set_hotkey_enabled)
        hotkey_row.addWidget(self._hotkey_check)
        self._hotkey_edit = HotkeyEdit()
        self._hotkey_edit.setFixedWidth(170)
        self._hotkey_edit.recorded.connect(self._on_hotkey_recorded)
        self._hotkey_edit.recording_changed.connect(self._on_hotkey_recording)
        hotkey_row.addWidget(self._hotkey_edit)
        hotkey_row.addStretch(1)
        layout.addLayout(hotkey_row)
        self._hotkey_error_label = _label("", "ErrorText")
        self._hotkey_error_label.setWordWrap(True)
        self._hotkey_error_label.hide()
        layout.addWidget(self._hotkey_error_label)

        options = QHBoxLayout()
        options.setSpacing(16)
        self._hide_after_send_check = QCheckBox("보낸 뒤 미니 바 숨기기")
        self._hide_after_send_check.toggled.connect(self._controller.set_mini_bar_hide_after_send)
        options.addWidget(self._hide_after_send_check)
        self._on_top_check = QCheckBox("이 창 항상 위에")
        self._on_top_check.toggled.connect(self._set_always_on_top)
        options.addWidget(self._on_top_check)
        options.addStretch(1)
        layout.addLayout(options)
        return card

    def _build_status_bar(self) -> None:
        bar = QStatusBar()
        bar.setSizeGripEnabled(False)
        self._status_label = QLabel()
        self._status_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        bar.addWidget(self._status_label, 1)
        self._stats_label = _label("", "Muted")
        bar.addPermanentWidget(self._stats_label)
        help_button = QToolButton()
        help_button.setObjectName("IconButton")
        help_button.setText("도움말")
        help_button.clicked.connect(self._show_help)
        bar.addPermanentWidget(help_button)
        self.setStatusBar(bar)
        self._message_timer = QTimer(self)
        self._message_timer.setSingleShot(True)
        self._message_timer.timeout.connect(self._clear_message)

    def _connect_controller(self) -> None:
        controller = self._controller
        controller.voices_changed.connect(self._refresh_voices)
        controller.voice_state_changed.connect(self._on_voice_state_changed)
        controller.activity_changed.connect(self._refresh_state)
        controller.devices_changed.connect(self._refresh_devices)
        controller.hotkey_changed.connect(self._refresh_hotkey)
        controller.style_changed.connect(self._refresh_style)
        controller.style_shortcuts_changed.connect(self._refresh_style_keys)
        self._style_binder = StyleShortcutBinder(self, controller)
        controller.message.connect(self._show_message)
        controller.stats_changed.connect(self._show_stats)

    def _load_settings_into_widgets(self) -> None:
        settings = self._controller.settings
        for widget, value in (
            (self._volume_slider, settings.volume),
            (self._speed_slider, round(settings.speech_speed * 100)),
        ):
            widget.blockSignals(True)
            widget.setValue(value)
            widget.blockSignals(False)
        self._volume_value.setText(f"{settings.volume}%")
        self._speed_value.setText(_speed_text(self._speed_slider.value()))
        for check, value in (
            (self._hide_after_send_check, settings.mini_bar_hide_after_send),
            (self._on_top_check, settings.always_on_top),
        ):
            check.blockSignals(True)
            check.setChecked(value)
            check.blockSignals(False)

    # ---- refresh from the controller -------------------------------------------------------

    @Slot()
    def _refresh_voices(self) -> None:
        controller = self._controller
        combo = self._voice_combo
        combo.blockSignals(True)
        combo.clear()
        for voice in controller.voices:
            combo.addItem(voice.label + (" (기본 포함)" if voice.bundled else ""), voice.id)
            combo.setItemData(
                combo.count() - 1,
                f"{voice.path}\n{format_bytes(voice.size_bytes)}",
                Qt.ItemDataRole.ToolTipRole,
            )
        current = controller.current_voice
        combo.setCurrentIndex(combo.findData(current.id) if current else -1)
        combo.setEnabled(bool(controller.voices))
        combo.blockSignals(False)
        self._stack.setCurrentIndex(1 if controller.voices else 0)

        problems = controller.voice_problems
        if problems:
            lines = [f"쓸 수 없는 폴더: {folder.name} — {reason}" for folder, reason in problems[:3]]
            self._problems_label.setText("\n".join(lines))
        self._problems_label.setVisible(bool(problems))
        self._refresh_actions()

    @Slot(str, str)
    def _on_voice_state_changed(self, _state: str, _detail: str) -> None:
        current = self._controller.current_voice
        if current is not None and self._voice_combo.currentData() != current.id:
            self._voice_combo.blockSignals(True)
            self._voice_combo.setCurrentIndex(self._voice_combo.findData(current.id))
            self._voice_combo.blockSignals(False)
        self._refresh_state()

    @Slot()
    def _refresh_state(self) -> None:
        controller = self._controller
        state = controller.voice_state
        if controller.playing:
            dot, text = "speaking", "말하는 중…"
        elif controller.busy and state == "loading":
            dot, text = "loading", "음성을 불러오는 중이에요. 끝나면 바로 말해요."
        elif controller.busy:
            dot, text = "speaking", "음성을 만드는 중…"
        elif state == "ready":
            dot, text = "ready", f"준비됨 · {controller.voice_detail}"
        elif state == "loading":
            dot, text = "loading", "음성을 불러오는 중이에요. 처음에는 1~2분 걸릴 수 있어요."
        elif state == "error":
            dot, text = "error", controller.voice_detail
        else:
            dot, text = "no_voice", "음성이 없어요. 음성 폴더를 추가해 주세요."
        self._state_dot.setProperty("state", dot)
        theme.repolish(self._state_dot)
        self._state_label.setText(text)
        self._refresh_actions()

    def _refresh_actions(self) -> None:
        controller = self._controller
        usable = controller.current_voice is not None and controller.voice_state != "error"
        self._speak_button.setEnabled(usable)
        self._stop_button.setEnabled(controller.speaking)

    @Slot()
    def _refresh_devices(self) -> None:
        controller = self._controller
        combo = self._device_combo
        combo.blockSignals(True)
        combo.clear()
        combo.addItem("Windows 기본 장치", None)
        selected = 0
        for device in controller.devices:
            combo.addItem(device.name, device)
            if device == controller.current_device:
                selected = combo.count() - 1
        combo.setCurrentIndex(selected)
        combo.blockSignals(False)

    @Slot()
    def _refresh_hotkey(self) -> None:
        settings = self._controller.settings
        self._hotkey_check.blockSignals(True)
        self._hotkey_check.setChecked(settings.hotkey_enabled)
        self._hotkey_check.blockSignals(False)
        self._hotkey_edit.set_hotkey_text(settings.hotkey)
        self._hotkey_edit.setEnabled(settings.hotkey_enabled)
        self._set_hotkey_error(self._controller.hotkey_error)

    def _refresh_style_keys(self) -> None:
        self._style_keys_button.setToolTip(
            "말투 단축키 (누르면 바꿀 수 있어요)\n" + describe_shortcuts(self._controller.style_shortcuts())
        )

    def _refresh_style(self) -> None:
        controller = self._controller
        self._style_combo.set_instruct(controller.settings.speech_style)
        supported = controller.style_supported
        self._style_combo.setEnabled(supported)
        self._style_combo.setToolTip(
            "말투 지시는 1.7B 음성에서 적용돼요. 학습한 음성은 지시를 약하게 따를 수 있어요."
            if supported
            else "말투는 1.7B 모델로 학습한 음성에서만 적용돼요."
        )

    @Slot(str, bool)
    def _show_message(self, text: str, error: bool) -> None:
        self._status_label.setText(text)
        self._status_label.setToolTip(text)
        self._status_label.setObjectName("ErrorText" if error else "")
        theme.repolish(self._status_label)
        self._message_timer.start(_ERROR_MESSAGE_MS if error else _INFO_MESSAGE_MS)

    @Slot()
    def _clear_message(self) -> None:
        self._status_label.clear()
        self._status_label.setToolTip("")

    @Slot(float, float)
    def _show_stats(self, audio_seconds: float, generation_seconds: float) -> None:
        self._stats_label.setText(f"최근 음성 {audio_seconds:.1f}초 · 생성 {generation_seconds:.1f}초")

    # ---- user actions ----------------------------------------------------------------------

    def _current_text(self) -> str:
        return self._text_edit.toPlainText().strip()

    @Slot()
    def _speak(self) -> None:
        text = self._current_text()
        if text and self._controller.speak(text):
            self._text_edit.last_sent = text
            self._text_edit.clear()

    @Slot(int)
    def _on_voice_chosen(self, index: int) -> None:
        voice_id = self._voice_combo.itemData(index)
        if isinstance(voice_id, str):
            self._controller.select_voice(voice_id)

    @Slot()
    def _import_voice(self, path: Path | None = None) -> None:
        import_voice(self, self._controller, path)

    @Slot()
    def _update_voice_menu(self) -> None:
        voice = self._controller.current_voice
        has_voice = voice is not None
        editable = has_voice and not voice.bundled
        self._rename_action.setEnabled(editable)
        self._remove_action.setEnabled(editable)
        self._open_folder_action.setEnabled(has_voice)
        self._reload_action.setEnabled(has_voice)

    @Slot()
    def _rename_voice(self) -> None:
        voice = self._controller.current_voice
        if voice is None or voice.bundled:
            return
        name, ok = QInputDialog.getText(self, "음성 이름 바꾸기", "새 이름", text=voice.name)
        if ok:
            error = self._controller.rename_voice(voice, name)
            if error:
                QMessageBox.warning(self, "이름 바꾸기", error)

    @Slot()
    def _open_voice_folder(self) -> None:
        voice = self._controller.current_voice
        if voice is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(voice.path)))

    @Slot()
    def _open_user_voices_folder(self) -> None:
        folder = paths.user_voices_dir()
        folder.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    @Slot()
    def _remove_voice(self) -> None:
        voice = self._controller.current_voice
        if voice is None or voice.bundled:
            return
        answer = QMessageBox.question(
            self,
            "음성 지우기",
            f"'{voice.name}' 음성을 지울까요?\n폴더({format_bytes(voice.size_bytes)})는 휴지통으로 옮겨져요.",
        )
        if answer == QMessageBox.StandardButton.Yes:
            self._controller.remove_voice(voice)

    @Slot(int)
    def _on_device_chosen(self, index: int) -> None:
        device = self._device_combo.itemData(index)
        self._controller.select_device(device if isinstance(device, OutputDevice) else None)

    @Slot(int)
    def _on_volume_changed(self, value: int) -> None:
        self._volume_value.setText(f"{value}%")
        self._controller.set_volume(value)

    @Slot(int)
    def _on_speed_changed(self, value: int) -> None:
        snapped = round(value / _SPEED_STEP) * _SPEED_STEP
        if snapped != value:
            self._speed_slider.setValue(snapped)
            return
        self._speed_value.setText(_speed_text(value))
        self._controller.set_speed(value / 100)

    @Slot(object)
    def _on_hotkey_recorded(self, hotkey: Hotkey) -> None:
        error = self._controller.set_hotkey(hotkey)
        if error:
            self._set_hotkey_error(error)

    @Slot(bool)
    def _on_hotkey_recording(self, recording: bool) -> None:
        if recording:
            self._set_hotkey_error(None)
            self._controller.suspend_hotkeys()
        else:
            self._controller.resume_hotkeys()

    def _set_hotkey_error(self, error: str | None) -> None:
        self._hotkey_error_label.setText(error or "")
        self._hotkey_error_label.setVisible(bool(error))

    @Slot(bool)
    def _set_always_on_top(self, on_top: bool) -> None:
        self._controller.set_always_on_top(on_top)
        win32.set_topmost(int(self.winId()), on_top)

    @Slot()
    def _edit_style_shortcuts(self) -> None:
        edit_style_shortcuts(self, self._controller)

    def _show_help(self) -> None:
        show_help(self)

    # ---- window ----------------------------------------------------------------------------

    def bring_to_front(self) -> None:
        if self.isMinimized():
            self.showNormal()
        self.show()
        self.raise_()
        self.activateWindow()
        win32.activate_window(int(self.winId()))

    def _restore_geometry(self) -> None:
        saved = self._controller.settings.main_geometry
        if saved and self.restoreGeometry(QByteArray.fromBase64(saved.encode("ascii"))):
            return
        self.resize(_DEFAULT_SIZE)

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802 - Qt override
        super().showEvent(event)
        if self._controller.settings.always_on_top:
            win32.set_topmost(int(self.winId()), True)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 - Qt override
        self._controller.set_main_geometry(bytes(self.saveGeometry().toBase64()).decode("ascii"))
        event.accept()
        QApplication.quit()

    @staticmethod
    def _dropped_folder(mime: QMimeData) -> Path | None:
        for url in mime.urls():
            if url.isLocalFile():
                path = Path(url.toLocalFile())
                if path.is_dir():
                    return path
        return None

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802 - Qt override
        if self._dropped_folder(event.mimeData()) is not None:
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802 - Qt override
        folder = self._dropped_folder(event.mimeData())
        if folder is None:
            event.ignore()
            return
        event.acceptProposedAction()
        # Leave the drop handler first: a dialog opened here would freeze Explorer's drag.
        QTimer.singleShot(0, lambda: self._import_voice(folder))
