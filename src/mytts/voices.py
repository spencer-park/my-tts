"""Voice folders: validation, discovery, and the on-disk voice library.

A "voice folder" is one checkpoint written by the official Qwen3-TTS fine-tuning script
(`finetuning/sft_12hz.py`), e.g. `output/checkpoint-epoch-9`. It is a complete model:

    config.json              tts_model_type == "custom_voice", talker_config.spk_id = {name: 3000}
    model.safetensors        weights with the speaker embedding baked in
    generation_config.json   sampling defaults
    vocab.json, merges.txt, tokenizer_config.json   text tokenizer
    speech_tokenizer/        Qwen3-TTS-Tokenizer-12Hz (codec decoder)
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import re
import shutil
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .storage import read_json, write_json_atomic

log = logging.getLogger(__name__)

META_FILE = "mytts-voice.json"
_WEIGHT_FILES = ("model.safetensors", "model.safetensors.index.json")
_REQUIRED_FILES = ("generation_config.json", "tokenizer_config.json", "vocab.json", "merges.txt")
_MODEL_SIZE_LABELS = {"0b6": "0.6B", "1b7": "1.7B"}
_EPOCH_RE = re.compile(r"checkpoint-epoch-(\d+)$")
_COPY_CHUNK = 8 * 1024 * 1024
# Keep this much free space on top of the voice itself when importing.
_DISK_MARGIN = 500 * 1024 * 1024


class VoiceFolderError(Exception):
    """The folder cannot be used as a voice. The message is shown to the user as-is."""


class ImportCancelled(Exception):
    """The user cancelled a voice import."""


@dataclass(frozen=True)
class CheckpointInfo:
    speakers: tuple[str, ...]
    model_size: str


@dataclass(frozen=True)
class VoiceInfo:
    id: str
    name: str
    path: Path
    speakers: tuple[str, ...]
    model_size: str
    size_bytes: int
    bundled: bool
    fingerprint: str

    @property
    def speaker(self) -> str:
        return self.speakers[0]

    @property
    def label(self) -> str:
        return f"{self.name} · {self.model_size}" if self.model_size else self.name


def format_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.0f}{unit}" if unit in ("B", "KB") else f"{value:.1f}{unit}"
        value /= 1024
    return f"{value:.1f}GB"


def _read_config(path: Path) -> dict:
    config_path = path / "config.json"
    if not config_path.is_file():
        raise VoiceFolderError(
            "config.json이 없습니다. Qwen3-TTS 학습 결과 폴더(checkpoint-epoch-N)를 선택하세요."
        )
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise VoiceFolderError(f"config.json을 읽을 수 없습니다: {exc}") from exc
    if not isinstance(config, dict):
        raise VoiceFolderError("config.json 형식이 올바르지 않습니다.")
    return config


def inspect_voice_folder(path: Path) -> CheckpointInfo:
    """Check that `path` is a usable fine-tuned checkpoint. Raises VoiceFolderError if not."""
    if not path.is_dir():
        raise VoiceFolderError(f"폴더를 찾을 수 없습니다: {path}")
    config = _read_config(path)

    model_type = config.get("model_type")
    if model_type != "qwen3_tts":
        raise VoiceFolderError(f"Qwen3-TTS 모델이 아닙니다 (model_type: {model_type}).")
    tts_type = config.get("tts_model_type")
    if tts_type == "base":
        raise VoiceFolderError(
            "학습 전 기본(Base) 모델입니다. 파인튜닝이 끝난 결과 폴더(checkpoint-epoch-N)를 넣어 주세요."
        )
    if tts_type != "custom_voice":
        raise VoiceFolderError(
            f"지원하지 않는 모델 종류입니다 (tts_model_type: {tts_type}). "
            "파인튜닝 결과 폴더만 쓸 수 있습니다."
        )
    talker = config.get("talker_config")
    speakers_map = talker.get("spk_id") if isinstance(talker, dict) else None
    if not isinstance(speakers_map, dict) or not speakers_map:
        raise VoiceFolderError("config.json에 화자 정보(talker_config.spk_id)가 없습니다.")

    missing: list[str] = []
    if not any((path / name).is_file() for name in _WEIGHT_FILES):
        missing.append("model.safetensors")
    missing.extend(name for name in _REQUIRED_FILES if not (path / name).is_file())
    speech_tokenizer = path / "speech_tokenizer"
    if not (speech_tokenizer / "config.json").is_file():
        missing.append("speech_tokenizer/config.json")
    if not speech_tokenizer.is_dir() or not any(speech_tokenizer.glob("*.safetensors")):
        missing.append("speech_tokenizer/model.safetensors")
    if missing:
        raise VoiceFolderError("필요한 파일이 없습니다: " + ", ".join(missing))

    size_key = str(config.get("tts_model_size", "")).lower()
    return CheckpointInfo(
        speakers=tuple(str(name) for name in speakers_map),
        model_size=_MODEL_SIZE_LABELS.get(size_key, ""),
    )


def _is_checkpoint_dir(path: Path) -> bool:
    try:
        config = _read_config(path)
    except VoiceFolderError:
        return False
    return config.get("model_type") == "qwen3_tts" and config.get("tts_model_type") == "custom_voice"


def _checkpoint_sort_key(path: Path) -> tuple[int, int, str]:
    match = _EPOCH_RE.search(path.name)
    # Highest epoch first, then other folders by name.
    return (0, -int(match.group(1)), "") if match else (1, 0, str(path).lower())


def find_checkpoints(root: Path, max_depth: int = 3) -> list[Path]:
    """Find fine-tuned checkpoint folders at or below `root`, newest epoch first."""
    found: list[Path] = []
    frontier = [(root, 0)]
    while frontier:
        folder, depth = frontier.pop()
        if _is_checkpoint_dir(folder):
            found.append(folder)
            continue  # a checkpoint never contains another one
        if depth >= max_depth:
            continue
        try:
            children = [c for c in folder.iterdir() if c.is_dir() and not c.name.startswith(".")]
        except OSError:
            continue
        frontier.extend((child, depth + 1) for child in children)
    return sorted(found, key=_checkpoint_sort_key)


def folder_size(path: Path) -> int:
    total = 0
    for dirpath, _dirnames, filenames in os.walk(path):
        for name in filenames:
            with contextlib.suppress(OSError):
                total += (Path(dirpath) / name).stat().st_size
    return total


def _fingerprint(path: Path) -> str:
    """Identifies the exact weights, so cached phrase audio is dropped when the model changes."""
    parts = [str(path.resolve()).lower()]
    for name in _WEIGHT_FILES:
        weights = path / name
        if weights.is_file():
            stat = weights.stat()
            parts.append(f"{name}:{stat.st_size}:{stat.st_mtime_ns}")
    return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:16]


_INVALID_NAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def safe_folder_name(name: str) -> str:
    # Cut before trimming: Windows drops a trailing space or dot, which would change the name.
    cleaned = _INVALID_NAME_CHARS.sub("_", name).strip()[:60].rstrip(". ")
    # Device names stay reserved with any extension ("NUL.txt" is NUL), so mark the stem.
    stem, dot, rest = cleaned.partition(".")
    if stem.rstrip(" ").upper() in _RESERVED_NAMES:
        cleaned = f"{stem}_{dot}{rest}"
    return cleaned or "voice"


class VoiceLibrary:
    """Voices shipped next to the app (read-only) plus voices the user imported (copied in)."""

    def __init__(self, user_dir: Path, bundled_dir: Path | None = None) -> None:
        self.user_dir = user_dir
        self.bundled_dir = bundled_dir

    # ---- discovery -------------------------------------------------------------------------

    def scan(self) -> tuple[list[VoiceInfo], list[tuple[Path, str]]]:
        """Return (voices, problems). `problems` lists folders that were skipped and why."""
        voices: list[VoiceInfo] = []
        problems: list[tuple[Path, str]] = []
        sources = ((self.bundled_dir, True), (self.user_dir, False))
        for base, bundled in sources:
            if base is None or not base.is_dir():
                continue
            for child in sorted(base.iterdir(), key=lambda p: p.name.lower()):
                if not child.is_dir() or child.name.startswith("."):
                    continue
                try:
                    voices.append(self._load(child, bundled))
                except VoiceFolderError as exc:
                    log.warning("Skipping voice folder %s: %s", child, exc)
                    problems.append((child, str(exc)))
        return voices, problems

    def _load(self, folder: Path, bundled: bool) -> VoiceInfo:
        checkpoint = folder
        if not (folder / "config.json").is_file():
            # A whole training output folder was dropped in: use its newest checkpoint.
            candidates = find_checkpoints(folder, max_depth=2)
            if not candidates:
                inspect_voice_folder(folder)  # raises with the specific reason
            checkpoint = candidates[0]
        info = inspect_voice_folder(checkpoint)
        meta = read_json(folder / META_FILE, {})
        name = meta.get("name") if isinstance(meta, dict) else None
        if not isinstance(name, str) or not name.strip():
            name = folder.name
        prefix = "bundled" if bundled else "user"
        return VoiceInfo(
            id=f"{prefix}:{folder.name}",
            name=name.strip(),
            path=checkpoint,
            speakers=info.speakers,
            model_size=info.model_size,
            size_bytes=folder_size(checkpoint),
            bundled=bundled,
            fingerprint=_fingerprint(checkpoint),
        )

    # ---- changes ---------------------------------------------------------------------------

    def import_folder(
        self,
        source: Path,
        name: str,
        progress: Callable[[int, int], None] | None = None,
        cancel: threading.Event | None = None,
    ) -> VoiceInfo:
        """Copy a validated checkpoint folder into the user voice folder."""
        inspect_voice_folder(source)
        files = [p for p in source.rglob("*") if p.is_file()]
        total = sum(p.stat().st_size for p in files)
        self.user_dir.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(self.user_dir).free
        if total + _DISK_MARGIN > free:
            raise VoiceFolderError(
                f"디스크 공간이 부족합니다. 필요: {format_bytes(total)}, 남은 공간: {format_bytes(free)}"
            )

        staging = self.user_dir / f".importing-{uuid.uuid4().hex[:8]}"
        copied = 0
        try:
            for src in files:
                dst = staging / src.relative_to(source)
                dst.parent.mkdir(parents=True, exist_ok=True)
                with open(src, "rb") as fin, open(dst, "wb") as fout:
                    while chunk := fin.read(_COPY_CHUNK):
                        if cancel is not None and cancel.is_set():
                            raise ImportCancelled()
                        fout.write(chunk)
                        copied += len(chunk)
                        if progress is not None:
                            progress(copied, total)
            write_json_atomic(
                staging / META_FILE,
                {
                    "name": name.strip() or source.name,
                    "imported_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "source": str(source),
                },
            )
            target = self._unique_target(safe_folder_name(name or source.name))
            os.replace(staging, target)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        return self._load(target, bundled=False)

    def _unique_target(self, base_name: str) -> Path:
        candidate = self.user_dir / base_name
        counter = 2
        while candidate.exists():
            candidate = self.user_dir / f"{base_name} ({counter})"
            counter += 1
        return candidate

    def _root_folder(self, voice: VoiceInfo) -> Path:
        prefix, _, folder_name = voice.id.partition(":")
        base = self.user_dir if prefix == "user" else self.bundled_dir
        if base is None or folder_name in ("", ".", "..") or Path(folder_name).name != folder_name:
            raise VoiceFolderError("음성 폴더 위치를 알 수 없습니다.")
        return base / folder_name

    def rename(self, voice: VoiceInfo, new_name: str) -> None:
        if voice.bundled:
            raise VoiceFolderError("앱에 포함된 음성은 이름을 바꿀 수 없습니다.")
        folder = self._root_folder(voice)
        meta = read_json(folder / META_FILE, {})
        if not isinstance(meta, dict):
            meta = {}
        meta["name"] = new_name.strip() or voice.name
        write_json_atomic(folder / META_FILE, meta)

    def remove(self, voice: VoiceInfo, delete: Callable[[Path], None]) -> None:
        """Remove an imported voice. `delete` performs the removal (e.g. move to Recycle Bin)."""
        if voice.bundled:
            raise VoiceFolderError(
                "앱에 포함된 음성은 지울 수 없습니다. 앱 폴더의 voices 폴더에서 직접 지우세요."
            )
        folder = self._root_folder(voice)
        if folder.resolve().parent != self.user_dir.resolve():
            raise VoiceFolderError("음성 폴더 위치가 올바르지 않습니다.")
        delete(folder)
