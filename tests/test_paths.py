"""Data folder locations, including the MYTTS_DATA_DIR override."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from mytts import APP_ID, paths

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def data_root(tmp_path, monkeypatch) -> Path:
    root = tmp_path / "data"
    monkeypatch.setenv("MYTTS_DATA_DIR", str(root))
    return root


@pytest.fixture
def appdata(tmp_path, monkeypatch) -> tuple[Path, Path]:
    roaming, local = tmp_path / "Roaming", tmp_path / "Local"
    monkeypatch.delenv("MYTTS_DATA_DIR", raising=False)
    monkeypatch.setenv("APPDATA", str(roaming))
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    return roaming, local


def test_override_redirects_every_location(data_root):
    assert paths.config_dir() == data_root / "config"
    assert paths.local_dir() == data_root / "local"
    assert paths.settings_file() == data_root / "config" / "settings.json"
    assert paths.phrases_file() == data_root / "config" / "phrases.json"
    assert paths.user_voices_dir() == data_root / "local" / "voices"
    assert paths.cache_dir() == data_root / "local" / "cache"
    assert paths.log_dir() == data_root / "local" / "logs"


def test_override_is_read_on_every_call(tmp_path, monkeypatch):
    monkeypatch.setenv("MYTTS_DATA_DIR", str(tmp_path / "one"))
    assert paths.settings_file() == tmp_path / "one" / "config" / "settings.json"
    monkeypatch.setenv("MYTTS_DATA_DIR", str(tmp_path / "two"))
    assert paths.settings_file() == tmp_path / "two" / "config" / "settings.json"


def test_ensure_dirs_creates_the_folders(data_root):
    paths.ensure_dirs()
    paths.ensure_dirs()  # a second call is harmless
    for folder in (paths.config_dir(), paths.user_voices_dir(), paths.cache_dir(), paths.log_dir()):
        assert folder.is_dir()
        assert folder.is_relative_to(data_root)


def test_without_override_uses_appdata(appdata):
    roaming, local = appdata
    assert paths.config_dir() == roaming / APP_ID
    assert paths.settings_file() == roaming / APP_ID / "settings.json"
    assert paths.phrases_file() == roaming / APP_ID / "phrases.json"
    assert paths.local_dir() == local / APP_ID
    assert paths.user_voices_dir() == local / APP_ID / "voices"
    assert paths.cache_dir() == local / APP_ID / "cache"
    assert paths.log_dir() == local / APP_ID / "logs"


def test_an_empty_override_is_ignored(appdata, monkeypatch):
    roaming, local = appdata
    monkeypatch.setenv("MYTTS_DATA_DIR", "")
    assert paths.config_dir() == roaming / APP_ID
    assert paths.local_dir() == local / APP_ID


def test_falls_back_to_the_home_folder_without_appdata(monkeypatch):
    for name in ("MYTTS_DATA_DIR", "APPDATA", "LOCALAPPDATA"):
        monkeypatch.delenv(name, raising=False)
    assert paths.config_dir() == Path.home() / "AppData" / "Roaming" / APP_ID
    assert paths.local_dir() == Path.home() / "AppData" / "Local" / APP_ID


def test_bundled_voices_are_in_the_repository_during_development():
    assert not paths.is_frozen()
    assert paths.app_base_dir() == REPO_ROOT
    assert paths.bundled_voices_dir() == REPO_ROOT / "voices"


def test_bundled_voices_are_next_to_the_exe_when_packaged(tmp_path, monkeypatch):
    exe = tmp_path / "MyTTS" / "MyTTS.exe"
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(exe))
    assert paths.is_frozen()
    assert paths.app_base_dir() == exe.resolve().parent
    assert paths.bundled_voices_dir() == exe.resolve().parent / "voices"
