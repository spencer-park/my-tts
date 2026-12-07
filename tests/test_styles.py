"""Speaking-style instructions: normalization, presets and labels."""

from __future__ import annotations

import pytest

from mytts.styles import (
    MAX_INSTRUCT_CHARS,
    STYLE_PRESETS,
    StylePreset,
    normalize_instruct,
    preset_for,
    style_label,
    supports_style,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("  Speak \n\t softly.  ", "Speak softly."),
        ("Speak softly.", "Speak softly."),
        ("", ""),
        ("   \n", ""),
    ],
)
def test_normalize_instruct_collapses_whitespace(raw, expected):
    assert normalize_instruct(raw) == expected


def test_normalize_instruct_caps_the_length():
    result = normalize_instruct("Speak slowly " * 40)
    assert 0 < len(result) <= MAX_INSTRUCT_CHARS
    assert ("Speak slowly " * 40).startswith(result.rstrip())


def test_normalized_instructions_stay_the_same_when_normalized_again():
    # "word " * 100 collapses to 499 characters; the cap at 200 lands right after a space.
    once = normalize_instruct("word " * 100)
    assert normalize_instruct(once) == once
    assert once == once.strip()


def test_default_preset_comes_first_and_has_no_instruction():
    assert STYLE_PRESETS[0] == StylePreset("기본", "")


def test_presets_are_unique_and_already_normalized():
    assert len({preset.label for preset in STYLE_PRESETS}) == len(STYLE_PRESETS)
    assert len({preset.instruct for preset in STYLE_PRESETS}) == len(STYLE_PRESETS)
    for preset in STYLE_PRESETS:
        assert normalize_instruct(preset.instruct) == preset.instruct


@pytest.mark.parametrize("preset", STYLE_PRESETS, ids=lambda preset: preset.label)
def test_preset_for_finds_each_preset(preset):
    assert preset_for(preset.instruct) is preset
    assert preset_for(f"  {preset.instruct}\n") is preset


def test_preset_for_an_unknown_instruction():
    assert preset_for("Speak like a pirate.") is None


def test_style_label_of_presets():
    assert style_label("") == "기본"
    assert style_label("Speak slowly and clearly.") == "천천히 또박또박"
    assert style_label("  Speak slowly   and clearly. ") == "천천히 또박또박"


def test_style_label_of_a_short_custom_instruction():
    assert style_label("Be happy.") == "Be happy."
    assert style_label("  Be   happy.  ") == "Be happy."
    assert style_label("x" * 16) == "x" * 16


def test_style_label_truncates_a_long_custom_instruction():
    label = style_label("Speak like a tired pirate at dawn.")
    assert label == "Speak like a ti…"
    assert len(label) == 16
    assert style_label("Speak like a tired pirate.", max_chars=10) == "Speak lik…"


@pytest.mark.parametrize(("model_size", "supported"), [("1.7B", True), ("0.6B", False), ("", False)])
def test_supports_style(model_size, supported):
    assert supports_style(model_size) is supported
