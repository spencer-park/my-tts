"""Global hotkeys: Win32 RegisterHotKey, delivered through Qt's native event filter.

Registering with hWnd=NULL posts WM_HOTKEY to the GUI thread's message queue, where Qt hands it
to native event filters. Because the hotkey is user input addressed to this process, Windows
lets the app bring its window to the foreground in response.
"""

from __future__ import annotations

import ctypes
import logging
import re
import sys
from ctypes import wintypes
from dataclasses import dataclass

from PySide6.QtCore import QAbstractNativeEventFilter, QCoreApplication, QObject, Signal

log = logging.getLogger(__name__)

MOD_ALT = 0x0001
MOD_CONTROL = 0x0002
MOD_SHIFT = 0x0004
MOD_WIN = 0x0008
_MOD_NOREPEAT = 0x4000
_WM_HOTKEY = 0x0312
_ERROR_HOTKEY_ALREADY_REGISTERED = 1409

_MODIFIER_NAMES = ((MOD_CONTROL, "Ctrl"), (MOD_ALT, "Alt"), (MOD_SHIFT, "Shift"), (MOD_WIN, "Win"))
_MODIFIER_ALIASES = {
    "ctrl": MOD_CONTROL,
    "control": MOD_CONTROL,
    "alt": MOD_ALT,
    "shift": MOD_SHIFT,
    "win": MOD_WIN,
    "meta": MOD_WIN,
}

_KEY_NAMES: dict[int, str] = {
    0x08: "Backspace",
    0x09: "Tab",
    0x0D: "Enter",
    0x13: "Pause",
    0x20: "Space",
    0x21: "PageUp",
    0x22: "PageDown",
    0x23: "End",
    0x24: "Home",
    0x25: "Left",
    0x26: "Up",
    0x27: "Right",
    0x28: "Down",
    0x2C: "PrintScreen",
    0x2D: "Insert",
    0x2E: "Delete",
    0x6A: "Num*",
    0x6B: "Num+",
    0x6D: "Num-",
    0x6E: "Num.",
    0x6F: "Num/",
    0x91: "ScrollLock",
    0xBA: ";",
    0xBB: "=",
    0xBC: ",",
    0xBD: "-",
    0xBE: ".",
    0xBF: "/",
    0xC0: "`",
    0xDB: "[",
    0xDC: "\\",
    0xDD: "]",
    0xDE: "'",
}
for _code in range(0x30, 0x3A):
    _KEY_NAMES[_code] = chr(_code)
for _code in range(0x41, 0x5B):
    _KEY_NAMES[_code] = chr(_code)
for _i in range(10):
    _KEY_NAMES[0x60 + _i] = f"Num{_i}"
for _i in range(24):
    _KEY_NAMES[0x70 + _i] = f"F{_i + 1}"
_KEYS_BY_NAME = {name.lower(): code for code, name in _KEY_NAMES.items()}
# Splits "Ctrl+Alt+T". A "+" at the very end belongs to the key name: "Ctrl+Num+" is Ctrl with
# the keypad plus key. (The main-keyboard plus key is written "=", its unshifted character.)
_SEPARATOR_RE = re.compile(r"\+(?!\s*$)")

# Keys that may be used without Ctrl/Alt/Win because they never produce text.
_STANDALONE_OK = {0x13, 0x2D, 0x91, *range(0x70, 0x88)}
# Virtual-key codes of the modifier keys themselves (pressed alone while recording).
MODIFIER_VKS = {0x10, 0x11, 0x12, 0x5B, 0x5C, 0xA0, 0xA1, 0xA2, 0xA3, 0xA4, 0xA5}


@dataclass(frozen=True)
class Hotkey:
    modifiers: int
    vk: int

    def __str__(self) -> str:
        parts = [name for flag, name in _MODIFIER_NAMES if self.modifiers & flag]
        parts.append(_KEY_NAMES.get(self.vk, f"0x{self.vk:02X}"))
        return "+".join(parts)


def parse_hotkey(text: str) -> Hotkey:
    """Parse "Ctrl+Alt+T" style text. Raises ValueError."""
    tokens = [t.strip() for t in _SEPARATOR_RE.split(text.strip())]
    if any(not t for t in tokens):
        raise ValueError(f"단축키 형식이 올바르지 않습니다: {text}")
    modifiers = 0
    key: int | None = None
    for token in tokens:
        lower = token.lower()
        if lower in _MODIFIER_ALIASES:
            modifiers |= _MODIFIER_ALIASES[lower]
        elif key is None and lower in _KEYS_BY_NAME:
            key = _KEYS_BY_NAME[lower]
        else:
            raise ValueError(f"알 수 없는 키입니다: {token}")
    if key is None:
        raise ValueError("단축키에 일반 키가 없습니다 (예: Ctrl+Alt+T).")
    return Hotkey(modifiers, key)


def hotkey_problem(hotkey: Hotkey) -> str | None:
    """Return why `hotkey` is a bad choice, or None if it is fine."""
    strong = hotkey.modifiers & (MOD_CONTROL | MOD_ALT | MOD_WIN)
    if not strong and hotkey.vk not in _STANDALONE_OK:
        return "Ctrl, Alt, Win 중 하나 이상을 함께 눌러 주세요. 글자 입력을 가로채지 않기 위해서입니다."
    return None


def hotkey_from_native(vk: int, ctrl: bool, alt: bool, shift: bool, win: bool) -> Hotkey | None:
    """Build a hotkey from a recorded key press. Returns None for modifier-only presses."""
    if vk in MODIFIER_VKS or vk not in _KEY_NAMES:
        return None
    modifiers = (
        (MOD_CONTROL if ctrl else 0)
        | (MOD_ALT if alt else 0)
        | (MOD_SHIFT if shift else 0)
        | (MOD_WIN if win else 0)
    )
    return Hotkey(modifiers, vk)


class _HotkeyFilter(QAbstractNativeEventFilter):
    def __init__(self, callback) -> None:
        super().__init__()
        self._callback = callback

    def nativeEventFilter(self, event_type, message):  # noqa: N802 - Qt override
        try:
            kind = event_type.data() if hasattr(event_type, "data") else bytes(event_type)
            if kind == b"windows_generic_MSG":
                msg = wintypes.MSG.from_address(int(message))
                if msg.message == _WM_HOTKEY:
                    self._callback(int(msg.wParam))
                    return True, 0
        except Exception:  # noqa: BLE001 - never let an exception escape into Qt's event loop
            log.exception("Hotkey filter failed")
        return False, 0


class GlobalHotkeys(QObject):
    """Registers hotkeys on the GUI thread and emits `activated(id)` when one is pressed."""

    activated = Signal(int)

    def __init__(self, app: QCoreApplication) -> None:
        super().__init__()
        self._registered: dict[int, Hotkey] = {}
        self._available = sys.platform == "win32"
        self._filter = _HotkeyFilter(self.activated.emit)
        if self._available:
            self._user32 = ctypes.WinDLL("user32", use_last_error=True)
            self._user32.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
            self._user32.RegisterHotKey.restype = wintypes.BOOL
            self._user32.UnregisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int]
            self._user32.UnregisterHotKey.restype = wintypes.BOOL
            app.installNativeEventFilter(self._filter)

    def register(self, hotkey_id: int, hotkey: Hotkey) -> str | None:
        """Register (or re-register) a hotkey. Returns an error message, or None on success."""
        self.unregister(hotkey_id)
        if not self._available:
            return "이 운영체제에서는 전역 단축키를 쓸 수 없습니다."
        if not self._user32.RegisterHotKey(None, hotkey_id, hotkey.modifiers | _MOD_NOREPEAT, hotkey.vk):
            error = ctypes.get_last_error()
            log.warning("RegisterHotKey(%s) failed with error %d", hotkey, error)
            if error == _ERROR_HOTKEY_ALREADY_REGISTERED:
                return f"{hotkey}는 다른 프로그램이 이미 쓰고 있습니다. 다른 조합을 골라 주세요."
            return f"{hotkey} 단축키를 등록하지 못했습니다 (오류 {error})."
        self._registered[hotkey_id] = hotkey
        log.info("Registered hotkey %s (id %d)", hotkey, hotkey_id)
        return None

    def unregister(self, hotkey_id: int) -> None:
        if hotkey_id in self._registered and self._available:
            self._user32.UnregisterHotKey(None, hotkey_id)
        self._registered.pop(hotkey_id, None)

    def unregister_all(self) -> None:
        for hotkey_id in list(self._registered):
            self.unregister(hotkey_id)
