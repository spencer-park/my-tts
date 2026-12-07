"""Where the app keeps its files.

- Settings and phrases: %APPDATA%/MyTTS
- Imported voices, phrase audio cache, logs: %LOCALAPPDATA%/MyTTS
- Voices shipped with the app: a `voices` folder next to MyTTS.exe (repo root in development)

Set MYTTS_DATA_DIR to redirect everything except shipped voices (used by tests).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from . import APP_ID


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def app_base_dir() -> Path:
    """Folder holding the executable when packaged, or the repository root in development."""
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def bundled_voices_dir() -> Path:
    return app_base_dir() / "voices"


def _override_root() -> Path | None:
    value = os.environ.get("MYTTS_DATA_DIR")
    return Path(value) if value else None


def config_dir() -> Path:
    root = _override_root()
    if root is not None:
        return root / "config"
    base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
    return Path(base) / APP_ID


def local_dir() -> Path:
    root = _override_root()
    if root is not None:
        return root / "local"
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(base) / APP_ID


def user_voices_dir() -> Path:
    return local_dir() / "voices"


def cache_dir() -> Path:
    return local_dir() / "cache"


def log_dir() -> Path:
    return local_dir() / "logs"


def settings_file() -> Path:
    return config_dir() / "settings.json"


def phrases_file() -> Path:
    return config_dir() / "phrases.json"


def ensure_dirs() -> None:
    for folder in (config_dir(), user_voices_dir(), cache_dir(), log_dir()):
        folder.mkdir(parents=True, exist_ok=True)
