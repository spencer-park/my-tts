"""Settings.load/save: defaults, type checks, clamping and corrupt files."""

from __future__ import annotations

import json
import re
from dataclasses import fields

import pytest

from mytts.settings import DEFAULT_HOTKEY, MAX_STYLE_SHORTCUTS, Settings, default_style_shortcuts
from mytts.styles import STYLE_PRESETS


def load_with(tmp_path, **values) -> Settings:
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(values), encoding="utf-8")
    return Settings.load(path)


def load_text(tmp_path, text: str) -> Settings:
    path = tmp_path / "settings.json"
    path.write_text(text, encoding="utf-8")
    return Settings.load(path)


def test_missing_file_gives_defaults(tmp_path):
    settings = Settings.load(tmp_path / "missing" / "settings.json")
    assert settings == Settings()
    assert settings.voice_id is None
    assert settings.output_device_name is None
    assert (settings.volume, settings.speech_speed, settings.speech_style) == (100, 1.0, "")
    assert (settings.hotkey_enabled, settings.hotkey) == (True, DEFAULT_HOTKEY)
    assert settings.mini_bar_pos is None


def test_round_trip(tmp_path):
    original = Settings(
        voice_id="user:내 목소리",
        output_device_name="스피커(Realtek(R) Audio)",
        output_device_hostapi="Windows WASAPI",
        volume=135,
        speech_speed=1.25,
        speech_style="Speak softly, almost in a whisper.",
        hotkey_enabled=False,
        hotkey="Ctrl+Shift+K",
        always_on_top=True,
        mini_bar_hide_after_send=False,
        mini_bar_pos=[-1200, 340],
        mini_bar_hangul=False,
        main_geometry="AdnQywADAAAAAAJ=",
    )
    path = tmp_path / "config" / "settings.json"

    original.save(path)

    assert Settings.load(path) == original
    assert "스피커" in path.read_text(encoding="utf-8")  # readable UTF-8, not \u escapes
    assert [p.name for p in path.parent.iterdir()] == ["settings.json"]


def test_every_field_is_saved(tmp_path):
    path = tmp_path / "settings.json"
    Settings().save(path)
    assert set(json.loads(path.read_text(encoding="utf-8"))) == {field.name for field in fields(Settings)}


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (150, 150),
        (0, 0),
        (200, 200),
        (250, 200),
        (-5, 0),
        (10**12, 200),
        (150.0, 150),
        (True, 100),
        ("80", 100),
    ],
)
def test_volume_is_checked_and_clamped(tmp_path, value, expected):
    volume = load_with(tmp_path, volume=value).volume
    assert volume == expected
    assert type(volume) is int


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (1.25, 1.25),
        (1, 1.0),
        (0.7, 0.7),
        (1.5, 1.5),
        (0.5, 0.7),
        (3, 1.5),
        (-1, 0.7),
        (1.234, 1.23),
        (True, 1.0),
        (False, 1.0),
        ("1.2", 1.0),
        (None, 1.0),
        ([1.2], 1.0),
    ],
)
def test_speech_speed_is_checked_and_clamped(tmp_path, value, expected):
    speed = load_with(tmp_path, speech_speed=value).speech_speed
    assert speed == expected
    assert type(speed) is float


@pytest.mark.parametrize("raw", ["NaN", "Infinity", "-Infinity"])
def test_non_finite_numbers_are_rejected(tmp_path, raw):
    settings = load_text(tmp_path, f'{{"volume": {raw}, "speech_speed": {raw}}}')
    assert (settings.volume, settings.speech_speed) == (100, 1.0)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("  Speak \n softly.  ", "Speak softly."),
        ("", ""),
        ("x" * 300, "x" * 200),
        (5, ""),
        (None, ""),
    ],
)
def test_speech_style_is_normalized(tmp_path, value, expected):
    assert load_with(tmp_path, speech_style=value).speech_style == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ([10, 20], [10, 20]),
        ([-1920, 0], [-1920, 0]),
        ([10], None),
        ([1, 2, 3], None),
        ([1.5, 2], None),
        ([True, 2], None),
        (["1", "2"], None),
        ("10,20", None),
        ({"x": 1, "y": 2}, None),
        (None, None),
    ],
)
def test_mini_bar_pos_must_be_two_ints(tmp_path, value, expected):
    assert load_with(tmp_path, mini_bar_pos=value).mini_bar_pos == expected


@pytest.mark.parametrize("name", ["voice_id", "output_device_name", "output_device_hostapi", "main_geometry"])
def test_optional_text_fields(tmp_path, name):
    assert getattr(load_with(tmp_path, **{name: "값"}), name) == "값"
    assert getattr(load_with(tmp_path, **{name: None}), name) is None
    for wrong in (5, ["x"], True):
        assert getattr(load_with(tmp_path, **{name: wrong}), name) is None


@pytest.mark.parametrize(
    "name", ["hotkey_enabled", "always_on_top", "mini_bar_hide_after_send", "mini_bar_hangul"]
)
def test_flags_must_be_booleans(tmp_path, name):
    default = getattr(Settings(), name)
    assert getattr(load_with(tmp_path, **{name: not default}), name) is (not default)
    for wrong in ("true", 1, 0, None, []):
        assert getattr(load_with(tmp_path, **{name: wrong}), name) is default


@pytest.mark.parametrize(
    ("value", "expected"),
    [("Ctrl+Shift+K", "Ctrl+Shift+K"), ("", DEFAULT_HOTKEY), (5, DEFAULT_HOTKEY), (None, DEFAULT_HOTKEY)],
)
def test_hotkey_text(tmp_path, value, expected):
    assert load_with(tmp_path, hotkey=value).hotkey == expected


def test_unknown_keys_are_ignored(tmp_path):
    settings = load_with(tmp_path, volume=120, retired_option=True)
    assert settings.volume == 120
    assert not hasattr(settings, "retired_option")


@pytest.mark.parametrize("text", ["[1, 2]", '"text"', "null", "42"])
def test_a_file_that_is_not_an_object_gives_defaults(tmp_path, text):
    assert load_text(tmp_path, text) == Settings()


def test_a_corrupt_file_gives_defaults_and_is_kept_aside(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text('{"volume": 150,', encoding="utf-8")

    assert Settings.load(path) == Settings()

    assert not path.exists()
    [backup] = tmp_path.glob("settings.json.corrupt-*")
    assert re.fullmatch(r"settings\.json\.corrupt-\d{8}-\d{6}", backup.name)
    assert backup.read_text(encoding="utf-8") == '{"volume": 150,'

    Settings(volume=80).save(path)  # the next save does not touch the backup
    assert backup.read_text(encoding="utf-8") == '{"volume": 150,'
    assert Settings.load(path).volume == 80


def test_default_style_shortcuts_are_ctrl_1_to_5():
    presets = STYLE_PRESETS[:5]
    expected = [{"key": f"Ctrl+{n}", "style": preset.instruct} for n, preset in enumerate(presets, 1)]
    assert default_style_shortcuts() == expected
    assert Settings().style_shortcuts == expected
    assert expected[0] == {"key": "Ctrl+1", "style": ""}  # Ctrl+1 goes back to the plain voice


def test_removing_every_style_shortcut_survives_a_restart(tmp_path):
    assert load_with(tmp_path, style_shortcuts=[]).style_shortcuts == []


@pytest.mark.parametrize("value", [None, "Ctrl+1", {"key": "Ctrl+1", "style": ""}, 3])
def test_style_shortcuts_that_are_not_a_list_give_defaults(tmp_path, value):
    assert load_with(tmp_path, style_shortcuts=value).style_shortcuts == default_style_shortcuts()


def test_style_shortcut_entries_are_checked(tmp_path):
    loaded = load_with(
        tmp_path,
        style_shortcuts=[
            {"key": " Ctrl+2 ", "style": "  Speak   softly. "},
            {"key": "ctrl+2", "style": ""},  # the same key again
            {"key": "  ", "style": ""},  # no key
            {"key": "Ctrl+3"},  # no style
            {"key": 4, "style": ""},  # the key is not text
            {"key": "Ctrl+4", "style": None},
            "Ctrl+5",  # not an entry
            {"key": "F5", "style": ""},
        ],
    )
    assert loaded.style_shortcuts == [
        {"key": "Ctrl+2", "style": "Speak softly."},
        {"key": "F5", "style": ""},
    ]


def test_style_shortcuts_are_capped(tmp_path):
    many = [{"key": f"Ctrl+Alt+F{n}", "style": ""} for n in range(1, MAX_STYLE_SHORTCUTS + 4)]
    loaded = load_with(tmp_path, style_shortcuts=many).style_shortcuts
    assert [entry["key"] for entry in loaded] == [entry["key"] for entry in many[:MAX_STYLE_SHORTCUTS]]
