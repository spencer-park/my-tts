"""Import a fine-tuned voice folder: pick the folder and checkpoint, name it, copy it with progress."""

from __future__ import annotations

import logging
import re
import threading
from pathlib import Path

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QDialog, QFileDialog, QInputDialog, QMessageBox, QProgressDialog, QWidget

from ..voices import (
    ImportCancelled,
    VoiceFolderError,
    VoiceInfo,
    find_checkpoints,
    folder_size,
    format_bytes,
    inspect_voice_folder,
)

log = logging.getLogger(__name__)

_TITLE = "음성 가져오기"
_FOLDER_DIALOG_TITLE = "음성 폴더 선택 — checkpoint-epoch-N 폴더나 그 상위 폴더"
_COPYING_TEXT = "음성 폴더를 복사하는 중…"
_PROGRESS_STEPS = 1000
_EPOCH_RE = re.compile(r"checkpoint-epoch-\d+$")


def import_voice(parent: QWidget | None, controller, path: Path | None = None) -> None:
    """Ask for a voice folder (unless `path` is given), then copy it into the voice library.

    Runs the copy on a background thread with a progress dialog and calls
    `controller.voice_imported(voice)` when it is done. Problems are shown to the user.
    """
    if path is None:
        chosen = QFileDialog.getExistingDirectory(parent, _FOLDER_DIALOG_TITLE)
        if not chosen:
            return
        path = Path(chosen)

    QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
    try:
        checkpoints = find_checkpoints(path)
    finally:
        QGuiApplication.restoreOverrideCursor()
    if not checkpoints:
        try:
            inspect_voice_folder(path)  # raises with the specific reason
        except VoiceFolderError as exc:
            _warn(parent, "이 폴더에서 음성을 찾지 못했어요.", str(exc))
            return
        checkpoints = [path]

    source = _choose_checkpoint(parent, path, checkpoints)
    if source is None:
        return
    try:
        info = inspect_voice_folder(source)
    except VoiceFolderError as exc:
        _warn(parent, "이 음성 폴더는 쓸 수 없어요.", str(exc))
        return

    name = _ask_name(parent, info.speakers[0])
    if name is None:
        return
    job = _ImportJob(parent, controller, source, name)
    job.start()


def _choose_checkpoint(parent: QWidget | None, root: Path, checkpoints: list[Path]) -> Path | None:
    """The only checkpoint, or the one the user picks (newest epoch first)."""
    if len(checkpoints) == 1:
        return checkpoints[0]
    items = []
    for index, checkpoint in enumerate(checkpoints):
        relative = checkpoint.relative_to(root) if checkpoint != root else Path(checkpoint.name)
        text = str(relative)
        if index == 0 and _EPOCH_RE.search(checkpoint.name):
            text += " (가장 최근)"
        items.append(text)
    dialog = QInputDialog(parent)
    dialog.setWindowTitle(_TITLE)
    dialog.setLabelText("학습 결과가 여러 개 있어요. 가져올 체크포인트를 골라 주세요.")
    dialog.setOption(QInputDialog.InputDialogOption.UseListViewForComboBoxItems)
    dialog.setComboBoxItems(items)
    dialog.setComboBoxEditable(False)
    dialog.setTextValue(items[0])
    dialog.setOkButtonText("다음")
    dialog.setCancelButtonText("취소")
    dialog.resize(460, 320)
    accepted = dialog.exec() == QDialog.DialogCode.Accepted
    chosen = dialog.textValue()
    dialog.deleteLater()
    if not accepted or chosen not in items:
        return None
    return checkpoints[items.index(chosen)]


def _ask_name(parent: QWidget | None, default: str) -> str | None:
    dialog = QInputDialog(parent)
    dialog.setWindowTitle(_TITLE)
    dialog.setLabelText("음성 목록에 보일 이름을 정해 주세요.")
    dialog.setTextValue(default)
    dialog.setOkButtonText("가져오기")
    dialog.setCancelButtonText("취소")
    dialog.resize(380, dialog.sizeHint().height())
    accepted = dialog.exec() == QDialog.DialogCode.Accepted
    name = dialog.textValue().strip()
    dialog.deleteLater()
    if not accepted:
        return None
    return name or default


def _warn(parent: QWidget | None, text: str, detail: str = "") -> None:
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Warning)
    box.setWindowTitle(_TITLE)
    box.setTextFormat(Qt.TextFormat.PlainText)
    box.setText(text + (f"\n\n{detail}" if detail else ""))
    box.addButton("확인", QMessageBox.ButtonRole.AcceptRole)
    box.exec()
    box.deleteLater()


class _Bridge(QObject):
    """Emitted from the copy thread; the queued connections deliver on the GUI thread."""

    # object, not int: byte counts above 2 GB overflow a C++ int.
    progress = Signal(object, object)
    finished = Signal(object)
    failed = Signal(object)


class _ImportJob(QObject):
    """One running import: the copy thread, its progress dialog and the result handling."""

    def __init__(self, parent: QWidget | None, controller, source: Path, name: str) -> None:
        super().__init__()
        self._parent = parent
        self._controller = controller
        self._library = controller.library
        self._source = source
        self._name = name
        self._cancel = threading.Event()
        self._done = False
        self._shown_text = ""
        self._total_text = format_bytes(folder_size(source))

        self._bridge = _Bridge()
        # Slots are methods of this GUI-thread object, so Qt queues the calls to the GUI thread.
        self._bridge.progress.connect(self._on_progress)
        self._bridge.finished.connect(self._on_finished)
        self._bridge.failed.connect(self._on_failed)

        self._dialog = QProgressDialog(self._label(""), "취소", 0, _PROGRESS_STEPS, parent)
        self._dialog.setWindowTitle(_TITLE)
        self._dialog.setWindowModality(Qt.WindowModality.WindowModal)
        self._dialog.setMinimumDuration(0)
        self._dialog.setAutoClose(False)
        self._dialog.setAutoReset(False)
        self._dialog.setMinimumWidth(380)
        self._dialog.canceled.connect(self._on_canceled)
        self._thread = threading.Thread(target=self._run, name="voice-import", daemon=True)

    def start(self) -> None:
        _active_jobs.add(self)
        log.info("Importing voice %r from %s (%s)", self._name, self._source, self._total_text)
        self._dialog.setValue(0)
        self._dialog.show()
        self._thread.start()

    def _label(self, copied_text: str) -> str:
        size = f"{copied_text} / {self._total_text}" if copied_text else self._total_text
        return f"{_COPYING_TEXT}\n{self._name} · {size}"

    # ---- copy thread -----------------------------------------------------------------------

    def _run(self) -> None:
        try:
            voice = self._library.import_folder(
                self._source, self._name, self._bridge.progress.emit, self._cancel
            )
        except Exception as exc:  # noqa: BLE001 - every failure is reported on the GUI thread
            self._bridge.failed.emit(exc)
        else:
            self._bridge.finished.emit(voice)

    # ---- GUI thread ------------------------------------------------------------------------

    def _on_canceled(self) -> None:
        if not self._done:
            log.info("Voice import cancelled by the user")
            self._cancel.set()

    def _on_progress(self, copied: int, total: int) -> None:
        if self._done:
            return
        copied_text = format_bytes(copied)
        if copied_text != self._shown_text:
            self._shown_text = copied_text
            self._dialog.setLabelText(self._label(copied_text))
        self._dialog.setValue(min(_PROGRESS_STEPS, copied * _PROGRESS_STEPS // total) if total else 0)

    def _on_finished(self, voice: VoiceInfo) -> None:
        self._finish()
        log.info("Imported voice %r into %s", voice.name, voice.path)
        self._controller.voice_imported(voice)

    def _on_failed(self, exc: Exception) -> None:
        self._finish()
        if isinstance(exc, ImportCancelled):
            return
        if isinstance(exc, (VoiceFolderError, OSError)):
            log.warning("Voice import failed: %s", exc)
            _warn(self._parent, "음성을 가져오지 못했어요.", str(exc))
            return
        log.error("Voice import failed unexpectedly", exc_info=exc)
        _warn(self._parent, "음성을 가져오지 못했어요.", f"예상하지 못한 오류가 났어요: {exc}")

    def _finish(self) -> None:
        self._done = True
        self._dialog.close()
        self._dialog.deleteLater()
        _active_jobs.discard(self)


# Imports in progress. Holding them here keeps the job objects (and their signal bridges)
# alive while the copy runs, whatever happens to the widget that started them.
_active_jobs: set[_ImportJob] = set()
