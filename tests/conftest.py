"""Shared fixtures. Everything runs offline: no model, no audio device, no global hotkey."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterable
from pathlib import Path

import pytest
from PySide6.QtCore import QCoreApplication
from PySide6.QtWidgets import QApplication

# Files of a checkpoint written by the official fine-tuning script (finetuning/sft_12hz.py),
# relative to the checkpoint folder, with small dummy contents.
CHECKPOINT_FILES: dict[str, bytes] = {
    "model.safetensors": b"\x00" * 256,
    "generation_config.json": b'{"do_sample": true}',
    "tokenizer_config.json": b"{}",
    "vocab.json": b"{}",
    "merges.txt": b"#version: 0.2\n",
    "speech_tokenizer/config.json": b"{}",
    "speech_tokenizer/model.safetensors": b"\x01" * 128,
}


def _default_config() -> dict:
    return {
        "model_type": "qwen3_tts",
        "tts_model_type": "custom_voice",
        "tts_model_size": "1b7",
        "talker_config": {"spk_id": {"MyVoice": 3000}},
    }


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    """One Qt application for the whole session, on the offscreen platform so no window shows."""
    app = QApplication.instance()
    if app is None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication([])
    return app


@pytest.fixture(scope="session")
def qcore_app(qapp: QApplication) -> QCoreApplication:
    """The application object for tests that only need an event loop."""
    return qapp


@pytest.fixture
def make_checkpoint() -> Callable[..., Path]:
    """Return `make(folder, *, omit=(), config=None, config_text=None, **config_overrides)`.

    It writes a synthetic fine-tuned checkpoint folder and returns its path. `omit` lists files
    (relative paths, "config.json" included) to leave out; `config` replaces the whole config,
    `config_text` writes raw text instead of JSON, and keyword arguments override config keys.
    """

    def make(
        folder: Path,
        *,
        omit: Iterable[str] = (),
        config: dict | None = None,
        config_text: str | None = None,
        **config_overrides: object,
    ) -> Path:
        omitted = set(omit)
        folder.mkdir(parents=True, exist_ok=True)
        if "config.json" not in omitted:
            if config_text is None:
                data = dict(config) if config is not None else _default_config()
                data.update(config_overrides)
                config_text = json.dumps(data)
            (folder / "config.json").write_text(config_text, encoding="utf-8")
        for relative, content in CHECKPOINT_FILES.items():
            if relative in omitted:
                continue
            path = folder / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        return folder

    return make
