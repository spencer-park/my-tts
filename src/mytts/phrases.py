"""Frequent phrases and their pre-generated audio."""

from __future__ import annotations

import contextlib
import hashlib
import logging
import os
import shutil
import tempfile
import uuid
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from .storage import read_json, write_json_atomic
from .styles import normalize_instruct

log = logging.getLogger(__name__)

# How many characters of the text a button shows when it has no label.
_AUTO_LABEL_CHARS = 14


@dataclass
class Phrase:
    id: str
    text: str
    label: str = ""
    # Speaking-style instruction used when generating this phrase ("" = the voice's default).
    style: str = ""

    @property
    def display(self) -> str:
        if self.label.strip():
            return self.label.strip()
        text = " ".join(self.text.split())
        return text if len(text) <= _AUTO_LABEL_CHARS else text[: _AUTO_LABEL_CHARS - 1] + "…"


class PhraseStore:
    """Ordered list of phrases saved in phrases.json."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._phrases: list[Phrase] = []
        self._load()

    def _load(self) -> None:
        raw = read_json(self._path, [])
        phrases: list[Phrase] = []
        if isinstance(raw, list):
            for entry in raw:
                if not isinstance(entry, dict):
                    continue
                text = entry.get("text")
                if not isinstance(text, str) or not text.strip():
                    continue
                phrase_id = entry.get("id") if isinstance(entry.get("id"), str) else uuid.uuid4().hex
                label = entry.get("label") if isinstance(entry.get("label"), str) else ""
                style = entry.get("style") if isinstance(entry.get("style"), str) else ""
                phrases.append(
                    Phrase(id=phrase_id, text=text.strip(), label=label, style=normalize_instruct(style))
                )
        self._phrases = phrases

    def save(self) -> None:
        write_json_atomic(self._path, [asdict(p) for p in self._phrases])

    def all(self) -> list[Phrase]:
        return list(self._phrases)

    def get(self, phrase_id: str) -> Phrase | None:
        return next((p for p in self._phrases if p.id == phrase_id), None)

    def add(self, text: str, label: str = "", style: str = "") -> Phrase:
        phrase = Phrase(
            id=uuid.uuid4().hex, text=text.strip(), label=label.strip(), style=normalize_instruct(style)
        )
        self._phrases.append(phrase)
        self.save()
        return phrase

    def update(self, phrase_id: str, text: str, label: str, style: str) -> Phrase | None:
        phrase = self.get(phrase_id)
        if phrase is None:
            return None
        phrase.text = text.strip()
        phrase.label = label.strip()
        phrase.style = normalize_instruct(style)
        self.save()
        return phrase

    def remove(self, phrase_id: str) -> None:
        self._phrases = [p for p in self._phrases if p.id != phrase_id]
        self.save()

    def move(self, phrase_id: str, offset: int) -> None:
        index = next((i for i, p in enumerate(self._phrases) if p.id == phrase_id), None)
        if index is None:
            return
        target = max(0, min(len(self._phrases) - 1, index + offset))
        if target == index:
            return
        phrase = self._phrases.pop(index)
        self._phrases.insert(target, phrase)
        self.save()


class PhraseCache:
    """WAV files of generated phrases, keyed by voice fingerprint, speaking style and exact text."""

    def __init__(self, root: Path) -> None:
        self._root = root

    @staticmethod
    def _key(text: str, style: str) -> str:
        text = text.strip()
        style = normalize_instruct(style)
        return f"{style}\x00{text}" if style else text

    def path_for(self, voice_fingerprint: str, text: str, style: str = "") -> Path:
        digest = hashlib.sha1(self._key(text, style).encode("utf-8")).hexdigest()[:20]
        return self._root / voice_fingerprint / f"{digest}.wav"

    def has(self, voice_fingerprint: str, text: str, style: str = "") -> bool:
        return self.path_for(voice_fingerprint, text, style).is_file()

    def load(self, voice_fingerprint: str, text: str, style: str = "") -> tuple[np.ndarray, int] | None:
        path = self.path_for(voice_fingerprint, text, style)
        if not path.is_file():
            return None
        try:
            audio, rate = sf.read(path, dtype="float32", always_2d=False)
        except (OSError, RuntimeError) as exc:
            log.warning("Dropping unreadable cached phrase %s: %s", path, exc)
            self.discard(voice_fingerprint, text, style)
            return None
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        return audio.astype(np.float32), int(rate)

    def store(self, voice_fingerprint: str, text: str, audio: np.ndarray, rate: int, style: str = "") -> None:
        path = self.path_for(voice_fingerprint, text, style)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".", suffix=".wav", dir=path.parent)
        os.close(fd)
        try:
            sf.write(tmp_name, np.asarray(audio, dtype=np.float32), rate, subtype="FLOAT")
            os.replace(tmp_name, path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)
            raise

    def discard(self, voice_fingerprint: str, text: str, style: str = "") -> None:
        with contextlib.suppress(OSError):
            self.path_for(voice_fingerprint, text, style).unlink()

    def prune(self, voice_fingerprint: str, keep: Iterable[tuple[str, str]]) -> None:
        """Delete one voice's cached audio except the given (text, style) entries."""
        folder = self._root / voice_fingerprint
        if not folder.is_dir():
            return
        keep_names = {self.path_for(voice_fingerprint, text, style).name for text, style in keep}
        for file in folder.glob("*.wav"):
            # Names starting with "." are files that store() is still writing.
            if file.name not in keep_names and not file.name.startswith("."):
                with contextlib.suppress(OSError):
                    file.unlink()

    def clear_voice(self, voice_fingerprint: str) -> None:
        """Delete all cached audio of one voice (used when the voice is removed)."""
        shutil.rmtree(self._root / voice_fingerprint, ignore_errors=True)
