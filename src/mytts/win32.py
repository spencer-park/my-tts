"""Thin ctypes wrappers for the few Win32 calls Qt does not cover."""

from __future__ import annotations

import ctypes
import logging
import shutil
import sys
from ctypes import wintypes
from pathlib import Path

log = logging.getLogger(__name__)

IS_WINDOWS = sys.platform == "win32"

if IS_WINDOWS:
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    imm32 = ctypes.WinDLL("imm32", use_last_error=True)
    shell32 = ctypes.WinDLL("shell32", use_last_error=True)

    user32.GetForegroundWindow.restype = wintypes.HWND
    user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    user32.SetForegroundWindow.restype = wintypes.BOOL
    user32.IsWindow.argtypes = [wintypes.HWND]
    user32.IsWindow.restype = wintypes.BOOL
    user32.BringWindowToTop.argtypes = [wintypes.HWND]
    user32.BringWindowToTop.restype = wintypes.BOOL
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.GetWindowThreadProcessId.restype = wintypes.DWORD
    user32.AttachThreadInput.argtypes = [wintypes.DWORD, wintypes.DWORD, wintypes.BOOL]
    user32.AttachThreadInput.restype = wintypes.BOOL
    user32.SetWindowPos.argtypes = [
        wintypes.HWND,
        wintypes.HWND,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        wintypes.UINT,
    ]
    user32.SetWindowPos.restype = wintypes.BOOL
    kernel32.GetCurrentThreadId.restype = wintypes.DWORD

    HIMC = wintypes.HANDLE
    imm32.ImmGetContext.argtypes = [wintypes.HWND]
    imm32.ImmGetContext.restype = HIMC
    imm32.ImmReleaseContext.argtypes = [wintypes.HWND, HIMC]
    imm32.ImmReleaseContext.restype = wintypes.BOOL
    imm32.ImmGetConversionStatus.argtypes = [
        HIMC,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.POINTER(wintypes.DWORD),
    ]
    imm32.ImmGetConversionStatus.restype = wintypes.BOOL
    imm32.ImmSetConversionStatus.argtypes = [HIMC, wintypes.DWORD, wintypes.DWORD]
    imm32.ImmSetConversionStatus.restype = wintypes.BOOL
    imm32.ImmSetOpenStatus.argtypes = [HIMC, wintypes.BOOL]
    imm32.ImmSetOpenStatus.restype = wintypes.BOOL

    class _SHFILEOPSTRUCTW(ctypes.Structure):
        _fields_ = [
            ("hwnd", wintypes.HWND),
            ("wFunc", wintypes.UINT),
            ("pFrom", wintypes.LPCWSTR),
            ("pTo", wintypes.LPCWSTR),
            ("fFlags", ctypes.c_ushort),
            ("fAnyOperationsAborted", wintypes.BOOL),
            ("hNameMappings", ctypes.c_void_p),
            ("lpszProgressTitle", wintypes.LPCWSTR),
        ]

    shell32.SHFileOperationW.argtypes = [ctypes.POINTER(_SHFILEOPSTRUCTW)]
    shell32.SHFileOperationW.restype = ctypes.c_int
    shell32.SetCurrentProcessExplicitAppUserModelID.argtypes = [wintypes.LPCWSTR]
    shell32.SetCurrentProcessExplicitAppUserModelID.restype = ctypes.c_long

_HWND_TOPMOST = -1
_HWND_NOTOPMOST = -2
_SWP_NOSIZE = 0x0001
_SWP_NOMOVE = 0x0002
_SWP_NOACTIVATE = 0x0010
_IME_CMODE_NATIVE = 0x0001  # Hangul mode in the Korean IME
_FO_DELETE = 3
_FOF_SILENT = 0x0004
_FOF_NOCONFIRMATION = 0x0010
_FOF_ALLOWUNDO = 0x0040
_FOF_NOERRORUI = 0x0400


def set_app_user_model_id(app_id: str) -> None:
    """Give the app its own taskbar identity (otherwise it groups under python.exe in development)."""
    if not IS_WINDOWS:
        return
    result = shell32.SetCurrentProcessExplicitAppUserModelID(app_id)
    if result != 0:
        log.debug("SetCurrentProcessExplicitAppUserModelID failed: 0x%08X", result & 0xFFFFFFFF)


def get_foreground_window() -> int:
    if not IS_WINDOWS:
        return 0
    return int(user32.GetForegroundWindow() or 0)


def is_window(hwnd: int) -> bool:
    return bool(IS_WINDOWS and hwnd and user32.IsWindow(hwnd))


def activate_window(hwnd: int) -> bool:
    """Bring `hwnd` to the foreground, working around the foreground lock if needed."""
    if not IS_WINDOWS or not hwnd:
        return False
    if user32.SetForegroundWindow(hwnd):
        return True
    foreground = user32.GetForegroundWindow()
    their_thread = user32.GetWindowThreadProcessId(foreground, None) if foreground else 0
    our_thread = kernel32.GetCurrentThreadId()
    attached = False
    if their_thread and their_thread != our_thread:
        attached = bool(user32.AttachThreadInput(our_thread, their_thread, True))
    try:
        user32.BringWindowToTop(hwnd)
        user32.SetForegroundWindow(hwnd)
    finally:
        if attached:
            user32.AttachThreadInput(our_thread, their_thread, False)
    return int(user32.GetForegroundWindow() or 0) == int(hwnd)


def set_topmost(hwnd: int, on_top: bool) -> bool:
    if not IS_WINDOWS or not hwnd:
        return False
    insert_after = wintypes.HWND(_HWND_TOPMOST if on_top else _HWND_NOTOPMOST)
    flags = _SWP_NOMOVE | _SWP_NOSIZE | _SWP_NOACTIVATE
    return bool(user32.SetWindowPos(hwnd, insert_after, 0, 0, 0, 0, flags))


def get_ime_hangul(hwnd: int) -> bool | None:
    """True if the window's IME is in Hangul mode, None if there is no IME context."""
    if not IS_WINDOWS or not hwnd:
        return None
    himc = imm32.ImmGetContext(hwnd)
    if not himc:
        return None
    try:
        conversion = wintypes.DWORD()
        sentence = wintypes.DWORD()
        if not imm32.ImmGetConversionStatus(himc, ctypes.byref(conversion), ctypes.byref(sentence)):
            return None
        return bool(conversion.value & _IME_CMODE_NATIVE)
    finally:
        imm32.ImmReleaseContext(hwnd, himc)


def set_ime_hangul(hwnd: int, hangul: bool) -> bool:
    """Switch the window's IME between Hangul and English input."""
    if not IS_WINDOWS or not hwnd:
        return False
    himc = imm32.ImmGetContext(hwnd)
    if not himc:
        return False
    try:
        conversion = wintypes.DWORD()
        sentence = wintypes.DWORD()
        if not imm32.ImmGetConversionStatus(himc, ctypes.byref(conversion), ctypes.byref(sentence)):
            return False
        imm32.ImmSetOpenStatus(himc, True)
        mode = conversion.value | _IME_CMODE_NATIVE if hangul else conversion.value & ~_IME_CMODE_NATIVE
        return bool(imm32.ImmSetConversionStatus(himc, mode, sentence.value))
    finally:
        imm32.ImmReleaseContext(hwnd, himc)


def move_to_recycle_bin(path: Path) -> None:
    """Delete `path` recoverably (Recycle Bin). Falls back to permanent removal off Windows."""
    if not IS_WINDOWS:
        shutil.rmtree(path)
        return
    operation = _SHFILEOPSTRUCTW()
    operation.wFunc = _FO_DELETE
    operation.pFrom = str(path.resolve()) + "\0"  # list must end with two NULs
    operation.fFlags = _FOF_ALLOWUNDO | _FOF_NOCONFIRMATION | _FOF_SILENT | _FOF_NOERRORUI
    result = shell32.SHFileOperationW(ctypes.byref(operation))
    if result != 0 or operation.fAnyOperationsAborted:
        raise OSError(f"휴지통으로 옮기지 못했습니다 (code {result}): {path}")
