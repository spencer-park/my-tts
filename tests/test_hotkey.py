"""Hotkey text parsing and validation (nothing is registered with Windows here)."""

from __future__ import annotations

import pytest

from mytts.hotkey import (
    MOD_ALT,
    MOD_CONTROL,
    MOD_SHIFT,
    MOD_WIN,
    MODIFIER_VKS,
    Hotkey,
    hotkey_from_native,
    hotkey_problem,
    parse_hotkey,
)


@pytest.mark.parametrize(
    ("text", "hotkey", "canonical"),
    [
        ("Ctrl+Alt+T", Hotkey(MOD_CONTROL | MOD_ALT, 0x54), "Ctrl+Alt+T"),
        ("ctrl+shift+f5", Hotkey(MOD_CONTROL | MOD_SHIFT, 0x74), "Ctrl+Shift+F5"),
        ("Win+Num0", Hotkey(MOD_WIN, 0x60), "Win+Num0"),
        ("Alt+,", Hotkey(MOD_ALT, 0xBC), "Alt+,"),
        ("Shift+Control+Meta+A", Hotkey(MOD_CONTROL | MOD_SHIFT | MOD_WIN, 0x41), "Ctrl+Shift+Win+A"),
        (" Ctrl + Alt + Space ", Hotkey(MOD_CONTROL | MOD_ALT, 0x20), "Ctrl+Alt+Space"),
        ("F13", Hotkey(0, 0x7C), "F13"),
    ],
)
def test_parse_and_format_round_trip(text, hotkey, canonical):
    parsed = parse_hotkey(text)
    assert parsed == hotkey
    assert str(parsed) == canonical
    assert parse_hotkey(canonical) == parsed


@pytest.mark.parametrize(
    "text",
    ["", "+", "Ctrl+", "+T", "Ctrl++", "Ctrl+Alt", "Shift", "Ctrl+Foo", "Hyper+A", "Ctrl+A+B", "F5+F6"],
)
def test_parse_rejects_bad_text(text):
    with pytest.raises(ValueError):
        parse_hotkey(text)


def test_every_recordable_key_survives_saving_as_text():
    # The settings keep str(hotkey); a recorded key that cannot be parsed back is lost on restart.
    failures = []
    for vk in range(256):
        hotkey = hotkey_from_native(vk, ctrl=True, alt=False, shift=True, win=False)
        if hotkey is None:
            continue
        try:
            if parse_hotkey(str(hotkey)) != hotkey:
                failures.append(str(hotkey))
        except ValueError:
            failures.append(str(hotkey))
    assert failures == []


@pytest.mark.parametrize("text", ["T", "Shift+T", "5", "Space", "Num0", "Shift+Enter", "Delete"])
def test_keys_that_type_text_need_ctrl_alt_or_win(text):
    problem = hotkey_problem(parse_hotkey(text))
    assert problem is not None
    assert "Ctrl" in problem


@pytest.mark.parametrize(
    "text",
    [
        "Ctrl+T",
        "Alt+T",
        "Win+T",
        "Ctrl+Shift+5",
        "F1",
        "F12",
        "F24",
        "Shift+F5",
        "Pause",
        "ScrollLock",
        "Insert",
    ],
)
def test_acceptable_hotkeys(text):
    assert hotkey_problem(parse_hotkey(text)) is None


@pytest.mark.parametrize("vk", sorted(MODIFIER_VKS))
def test_pressing_only_a_modifier_records_nothing(vk):
    assert hotkey_from_native(vk, ctrl=True, alt=True, shift=True, win=True) is None


@pytest.mark.parametrize("vk", [0x00, 0x07, 0x14, 0x5D, 0xFF])
def test_unknown_keys_record_nothing(vk):
    assert hotkey_from_native(vk, ctrl=True, alt=False, shift=False, win=False) is None


@pytest.mark.parametrize(
    ("flags", "modifiers"),
    [
        ((False, False, False, False), 0),
        ((True, False, False, False), MOD_CONTROL),
        ((False, True, False, False), MOD_ALT),
        ((False, False, True, False), MOD_SHIFT),
        ((False, False, False, True), MOD_WIN),
        ((True, True, True, True), MOD_CONTROL | MOD_ALT | MOD_SHIFT | MOD_WIN),
    ],
)
def test_recorded_modifiers(flags, modifiers):
    ctrl, alt, shift, win = flags
    assert hotkey_from_native(0x54, ctrl, alt, shift, win) == Hotkey(modifiers, 0x54)


def test_all_modifiers_are_written_in_a_fixed_order():
    assert str(hotkey_from_native(0x54, True, True, True, True)) == "Ctrl+Alt+Shift+Win+T"
