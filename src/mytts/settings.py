"""User settings persisted as JSON."""

from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from .storage import read_json, write_json_atomic
from .styles import STYLE_PRESETS, normalize_instruct

log = logging.getLogger(__name__)

DEFAULT_HOTKEY = "Ctrl+Alt+T"
VOLUME_MIN = 0
VOLUME_MAX = 200
SPEED_MIN = 0.7
SPEED_MAX = 1.5
MAX_STYLE_SHORTCUTS = 9


def default_style_shortcuts() -> list[dict[str, str]]:
    """Ctrl+1 to Ctrl+5: the voice's own style, then the first four style presets."""
    return [
        {"key": f"Ctrl+{number}", "style": preset.instruct}
        for number, preset in enumerate(STYLE_PRESETS[:5], 1)
    ]


@dataclass
class Settings:
    voice_id: str | None = None
    # None means "follow the Windows default output device".
    output_device_name: str | None = None
    output_device_hostapi: str | None = None
    volume: int = 100
    # Playback speed with the pitch kept; 1.0 plays audio as generated.
    speech_speed: float = 1.0
    # Speaking-style instruction for typed text ("" = the voice's own default style).
    speech_style: str = ""
    hotkey_enabled: bool = True
    hotkey: str = DEFAULT_HOTKEY
    always_on_top: bool = False
    mini_bar_hide_after_send: bool = True
    mini_bar_pos: list[int] | None = None
    # Last IME mode used in the mini bar (True = Hangul). Restored when the bar opens.
    mini_bar_hangul: bool = True
    main_geometry: str | None = None
    # Keys that switch the typed-text style: [{"key": "Ctrl+1", "style": instruct}, ...].
    # Keys use Qt's portable text form; they work while the main window or the mini bar is active.
    style_shortcuts: list[dict[str, str]] = field(default_factory=default_style_shortcuts)

    @classmethod
    def load(cls, path: Path) -> Settings:
        raw = read_json(path, {})
        settings = cls()
        if not isinstance(raw, dict):
            log.warning("Ignoring settings file with unexpected content: %r", type(raw))
            return settings
        for spec in fields(cls):
            if spec.name in raw:
                value = _coerce(spec.name, raw[spec.name], getattr(settings, spec.name))
                setattr(settings, spec.name, value)
        return settings

    def save(self, path: Path) -> None:
        write_json_atomic(path, asdict(self))


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _coerce_style_shortcuts(value: Any, default: list[dict[str, str]]) -> list[dict[str, str]]:
    """Keep well-formed entries: a non-empty key used once, and a style instruction."""
    if not isinstance(value, list):
        return default
    result: list[dict[str, str]] = []
    seen: set[str] = set()
    for entry in value:
        if not isinstance(entry, dict):
            continue
        key, style = entry.get("key"), entry.get("style")
        if not isinstance(key, str) or not key.strip() or not isinstance(style, str):
            continue
        key = key.strip()
        if key.lower() in seen:
            continue
        seen.add(key.lower())
        result.append({"key": key, "style": normalize_instruct(style)})
        if len(result) == MAX_STYLE_SHORTCUTS:
            break
    return result


def _coerce(name: str, value: Any, default: Any) -> Any:
    """Return `value` if it has the shape the field expects, otherwise `default`."""
    if name == "volume":
        return max(VOLUME_MIN, min(VOLUME_MAX, int(value))) if _is_number(value) else default
    if name == "speech_speed":
        return round(max(SPEED_MIN, min(SPEED_MAX, float(value))), 2) if _is_number(value) else default
    if name == "speech_style":
        return normalize_instruct(value) if isinstance(value, str) else default
    if name == "style_shortcuts":
        return _coerce_style_shortcuts(value, default)
    if name == "mini_bar_pos":
        if (
            isinstance(value, list)
            and len(value) == 2
            and all(isinstance(v, int) and not isinstance(v, bool) for v in value)
        ):
            return value
        return None
    if name in ("voice_id", "output_device_name", "output_device_hostapi", "main_geometry"):
        return value if value is None or isinstance(value, str) else default
    if isinstance(default, bool):
        return value if isinstance(value, bool) else default
    if isinstance(default, str):
        return value if isinstance(value, str) and value else default
    return default
