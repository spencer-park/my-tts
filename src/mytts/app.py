"""Entry point: logging, single instance, windows and shutdown, plus a self-test for packaged builds.

`MyTTS.exe --self-test` loads the TTS and audio libraries without opening a window and exits
with 0 on success; the result is written to the log file.
"""

from __future__ import annotations

import hashlib
import logging
import logging.handlers
import os
import sys
import tempfile
import threading
from pathlib import Path

from . import APP_ID, APP_NAME, __version__, paths
from .engine import configure_offline_mode

log = logging.getLogger(__name__)

SELF_TEST_FLAG = "--self-test"
LOG_FILE_NAME = "mytts.log"


def _ensure_std_streams() -> None:
    """A windowed build has no stdout/stderr; libraries that print to them would fail."""
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:
            setattr(sys, name, open(os.devnull, "w", encoding="utf-8"))  # noqa: SIM115 - process lifetime


def _setup_logging() -> None:
    log_dir = paths.log_dir()
    log_dir.mkdir(parents=True, exist_ok=True)
    handler = logging.handlers.RotatingFileHandler(
        log_dir / LOG_FILE_NAME, maxBytes=2_000_000, backupCount=3, encoding="utf-8"
    )
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s [%(threadName)s] %(name)s: %(message)s")
    )
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(handler)
    # qwen_tts imports `sox`, which warns at length that the SoX program is missing; the app
    # never calls SoX. A filter, because importing `sox` resets that logger's level.
    logging.getLogger("sox").addFilter(lambda record: record.levelno >= logging.ERROR)
    if not paths.is_frozen():
        console = logging.StreamHandler()
        console.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
        root.addHandler(console)

    def excepthook(exc_type, exc, tb) -> None:
        logging.getLogger("mytts").critical("Unhandled exception", exc_info=(exc_type, exc, tb))

    def thread_excepthook(args: threading.ExceptHookArgs) -> None:
        name = args.thread.name if args.thread is not None else "?"
        logging.getLogger("mytts").critical(
            "Unhandled exception in thread %s",
            name,
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )

    sys.excepthook = excepthook
    threading.excepthook = thread_excepthook


def _install_korean_translator(app) -> None:
    """Korean text for Qt's own strings: dialog buttons (OK, Cancel, Yes), edit menus."""
    from PySide6.QtCore import QLibraryInfo, QLocale, QTranslator

    translator = QTranslator(app)
    folder = QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)
    if translator.load(QLocale(QLocale.Language.Korean, QLocale.Country.SouthKorea), "qtbase", "_", folder):
        app.installTranslator(translator)
    else:
        log.warning("Korean Qt translation not found in %s; dialog buttons stay in English", folder)


def run_self_test() -> int:
    """Load the TTS stack and the audio libraries. Returns a process exit code."""
    try:
        import numpy as np
        import qwen_tts  # noqa: F401 - importing is the check
        import soundfile
        import torch
        import transformers

        from .audio_output import list_output_devices, resample
        from .time_stretch import time_stretch

        tone = np.sin(np.linspace(0.0, 2.0 * np.pi * 220.0, 24000, dtype=np.float32))
        stretched = time_stretch(tone, 1.25, 24000)
        converted = resample(stretched, 24000, 48000)
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "check.wav"
            soundfile.write(wav_path, converted, 48000, subtype="FLOAT")
            soundfile.read(wav_path, dtype="float32")
        devices = list_output_devices()
        log.info(
            "Self-test passed: torch %s (CUDA available: %s), transformers %s, %d output devices",
            torch.__version__,
            torch.cuda.is_available(),
            transformers.__version__,
            len(devices),
        )
    except Exception:
        log.exception("Self-test failed")
        return 1
    return 0


def _instance_key() -> str:
    # One instance per data folder, so a test copy with MYTTS_DATA_DIR can run next to the real one.
    digest = hashlib.sha1(str(paths.config_dir()).lower().encode("utf-8")).hexdigest()[:12]
    return f"{APP_ID}-{digest}"


def _run_gui() -> int:
    from PySide6.QtWidgets import QApplication

    from . import win32
    from .controller import AppController
    from .single_instance import SingleInstance
    from .ui import theme
    from .ui.icon import app_icon
    from .ui.main_window import MainWindow
    from .ui.mini_bar import MiniBar

    win32.set_app_user_model_id(APP_ID)
    app = QApplication(sys.argv[:1])
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(__version__)
    app.setWindowIcon(app_icon())
    _install_korean_translator(app)

    instance = SingleInstance(_instance_key())
    if not instance.acquire():
        log.info("%s is already running; asked it to come to the front", APP_NAME)
        return 0
    theme.apply(app)

    controller = AppController(app)
    window = MainWindow(controller)
    mini_bar = MiniBar(controller)
    controller.mini_bar_toggle_requested.connect(mini_bar.toggle)
    window.mini_bar_requested.connect(mini_bar.open_bar)
    instance.activated.connect(window.bring_to_front)
    window.show()
    controller.start()
    try:
        return app.exec()
    finally:
        controller.shutdown()
        log.info("%s stopped", APP_NAME)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    _ensure_std_streams()
    configure_offline_mode()
    paths.ensure_dirs()
    # librosa's numba functions cache compiled code; keep it with the app's other files.
    os.environ.setdefault("NUMBA_CACHE_DIR", str(paths.cache_dir() / "numba"))
    _setup_logging()
    log.info("%s %s starting (packaged: %s)", APP_NAME, __version__, paths.is_frozen())
    if SELF_TEST_FLAG in args:
        return run_self_test()
    return _run_gui()
