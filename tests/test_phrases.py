"""Frequent phrases: the phrase list on disk and the cache of pre-generated audio."""

from __future__ import annotations

import json
import re

import numpy as np
import pytest
import soundfile as sf

from mytts.phrases import Phrase, PhraseCache, PhraseStore
from mytts.styles import MAX_INSTRUCT_CHARS

SOFT = "Speak softly, almost in a whisper."
FP = "0123456789abcdef"
OTHER_FP = "fedcba9876543210"
TEXT = "오늘도 방송 봐 주셔서 고마워요!"


def is_new_id(value: str) -> bool:
    return re.fullmatch(r"[0-9a-f]{32}", value) is not None


def tone(value: float = 0.25, samples: int = 2400) -> np.ndarray:
    return (np.sin(np.linspace(0.0, 40.0 * np.pi, samples)) * value).astype(np.float32)


@pytest.fixture
def path(tmp_path):
    return tmp_path / "config" / "phrases.json"


# ---- PhraseStore ---------------------------------------------------------------------------


def test_new_store_is_empty_and_writes_nothing(path):
    assert PhraseStore(path).all() == []
    assert not path.exists()


def test_add_cleans_up_and_saves(path):
    store = PhraseStore(path)
    phrase = store.add("  안녕하세요 여러분  ", label=" 인사 ", style="  Speak   softly. ")

    assert (phrase.text, phrase.label, phrase.style) == ("안녕하세요 여러분", "인사", "Speak softly.")
    assert is_new_id(phrase.id)
    assert store.get(phrase.id) is phrase
    assert json.loads(path.read_text(encoding="utf-8")) == [
        {"id": phrase.id, "text": "안녕하세요 여러분", "label": "인사", "style": "Speak softly."}
    ]
    assert PhraseStore(path).all() == [phrase]


def test_add_keeps_the_order(path):
    store = PhraseStore(path)
    added = [store.add(text) for text in ("하나", "둘", "셋")]
    assert len({phrase.id for phrase in added}) == 3
    assert [phrase.text for phrase in PhraseStore(path).all()] == ["하나", "둘", "셋"]


def test_update_changes_and_saves(path):
    store = PhraseStore(path)
    first, second = store.add("first"), store.add("second")

    updated = store.update(first.id, " changed ", " label ", f"  {SOFT}  ")

    assert updated is store.get(first.id)
    assert (updated.text, updated.label, updated.style) == ("changed", "label", SOFT)
    assert PhraseStore(path).all() == [Phrase(first.id, "changed", "label", SOFT), second]


def test_update_of_an_unknown_id_changes_nothing(path):
    store = PhraseStore(path)
    store.add("only")
    before = path.read_bytes()
    assert store.update("missing", "a", "b", "") is None
    assert path.read_bytes() == before


def test_move_reorders_within_bounds(path):
    store = PhraseStore(path)
    a, b, c = (store.add(text) for text in ("a", "b", "c"))

    store.move(c.id, -1)
    assert [p.id for p in store.all()] == [a.id, c.id, b.id]
    store.move(a.id, -1)  # already first
    assert [p.id for p in store.all()] == [a.id, c.id, b.id]
    store.move(a.id, 10)  # clamped to the end
    assert [p.id for p in store.all()] == [c.id, b.id, a.id]
    store.move("missing", 1)
    assert [p.id for p in store.all()] == [c.id, b.id, a.id]

    assert [p.id for p in PhraseStore(path).all()] == [c.id, b.id, a.id]


def test_remove(path):
    store = PhraseStore(path)
    a, b, c = (store.add(text) for text in ("a", "b", "c"))
    store.remove(b.id)
    store.remove("missing")
    assert store.all() == [a, c]
    assert store.get(b.id) is None
    assert PhraseStore(path).all() == [a, c]


def test_all_returns_a_copy(path):
    store = PhraseStore(path)
    store.add("a")
    store.all().clear()
    assert len(store.all()) == 1


def test_malformed_entries_are_ignored(path):
    path.parent.mkdir(parents=True)
    entries = [
        {"id": "keep", "text": "  정상 문장  ", "label": "라벨", "style": SOFT},
        "just a string",
        42,
        None,
        ["list"],
        {"id": "empty", "text": ""},
        {"id": "blank", "text": "   "},
        {"id": "number", "text": 5},
        {"label": "no text"},
        {"text": "아이디 없음"},
        {"id": 7, "text": "숫자 아이디"},
        {"id": "odd", "text": "이상한 값", "label": 3, "style": ["x"]},
    ]
    path.write_text(json.dumps(entries), encoding="utf-8")

    phrases = PhraseStore(path).all()

    assert [p.text for p in phrases] == ["정상 문장", "아이디 없음", "숫자 아이디", "이상한 값"]
    assert phrases[0] == Phrase("keep", "정상 문장", "라벨", SOFT)
    assert is_new_id(phrases[1].id) and is_new_id(phrases[2].id)
    assert phrases[3] == Phrase("odd", "이상한 값", "", "")


@pytest.mark.parametrize("content", ['{"text": "not a list"}', '"text"', "null", "3"])
def test_a_file_that_is_not_a_list_gives_an_empty_store(path, content):
    path.parent.mkdir(parents=True)
    path.write_text(content, encoding="utf-8")
    assert PhraseStore(path).all() == []


def test_a_corrupt_file_is_kept_aside(path):
    path.parent.mkdir(parents=True)
    path.write_text('[{"text": "반쯤 저장', encoding="utf-8")
    assert PhraseStore(path).all() == []
    assert not path.exists()
    [backup] = path.parent.glob("phrases.json.corrupt-*")
    assert backup.read_text(encoding="utf-8") == '[{"text": "반쯤 저장'


def test_style_is_persisted_and_normalized_on_load(path):
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            [
                {"id": "a", "text": "하나", "style": "  Speak \n softly.  "},
                {"id": "b", "text": "둘", "style": "x" * (MAX_INSTRUCT_CHARS + 50)},
                {"id": "c", "text": "셋"},
            ]
        ),
        encoding="utf-8",
    )
    store = PhraseStore(path)
    assert [p.style for p in store.all()] == ["Speak softly.", "x" * MAX_INSTRUCT_CHARS, ""]
    store.save()
    assert [entry["style"] for entry in json.loads(path.read_text(encoding="utf-8"))] == [
        "Speak softly.",
        "x" * MAX_INSTRUCT_CHARS,
        "",
    ]


@pytest.mark.parametrize(
    ("text", "label", "shown"),
    [
        ("아무 문장이나 길게 길게 적어 봅니다", "  짧은 이름 ", "짧은 이름"),
        ("안녕   하세요\n여러분", "", "안녕 하세요 여러분"),
        ("가" * 14, "", "가" * 14),
        ("가" * 15, "", "가" * 13 + "…"),
        ("abcdefghijklmnopqrstuvwxyz", "   ", "abcdefghijklm…"),
    ],
)
def test_phrase_display(text, label, shown):
    display = Phrase(id="p", text=text, label=label).display
    assert display == shown
    if not label.strip():
        assert len(display) <= 14


# ---- PhraseCache ---------------------------------------------------------------------------


def test_store_and_load_round_trip(tmp_path):
    cache = PhraseCache(tmp_path / "cache")
    audio = tone()
    assert not cache.has(FP, TEXT)
    assert cache.load(FP, TEXT) is None

    cache.store(FP, TEXT, audio, 24000)

    assert cache.has(FP, TEXT)
    loaded, rate = cache.load(FP, TEXT)
    assert rate == 24000
    assert loaded.dtype == np.float32
    np.testing.assert_array_equal(loaded, audio)


def test_store_converts_to_float32(tmp_path):
    cache = PhraseCache(tmp_path / "cache")
    audio = np.linspace(-0.5, 0.5, 1000)  # float64
    cache.store(FP, TEXT, audio, 48000)
    loaded, rate = cache.load(FP, TEXT)
    assert (loaded.dtype, rate) == (np.float32, 48000)
    np.testing.assert_array_equal(loaded, audio.astype(np.float32))


def test_lookups_ignore_surrounding_whitespace_and_style_spacing(tmp_path):
    cache = PhraseCache(tmp_path / "cache")
    cache.store(FP, f"  {TEXT} ", tone(), 24000, style="Speak   softly.")
    assert cache.has(FP, TEXT, "Speak softly.")
    assert not cache.has(FP, TEXT)


def test_each_style_has_its_own_entry(tmp_path):
    cache = PhraseCache(tmp_path / "cache")
    plain, soft = tone(0.1), tone(0.5)
    cache.store(FP, TEXT, plain, 24000)
    cache.store(FP, TEXT, soft, 24000, style=SOFT)

    assert cache.path_for(FP, TEXT) != cache.path_for(FP, TEXT, SOFT)
    np.testing.assert_array_equal(cache.load(FP, TEXT)[0], plain)
    np.testing.assert_array_equal(cache.load(FP, TEXT, SOFT)[0], soft)

    cache.discard(FP, TEXT, SOFT)
    assert cache.has(FP, TEXT)
    assert not cache.has(FP, TEXT, SOFT)


def test_each_voice_has_its_own_entries(tmp_path):
    cache = PhraseCache(tmp_path / "cache")
    cache.store(FP, TEXT, tone(0.1), 24000)
    assert not cache.has(OTHER_FP, TEXT)
    cache.store(OTHER_FP, TEXT, tone(0.2), 24000)
    np.testing.assert_array_equal(cache.load(FP, TEXT)[0], tone(0.1))
    np.testing.assert_array_equal(cache.load(OTHER_FP, TEXT)[0], tone(0.2))


def test_discard_of_a_missing_entry_is_harmless(tmp_path):
    PhraseCache(tmp_path / "cache").discard(FP, TEXT)


def test_store_leaves_no_temporary_files(tmp_path):
    cache = PhraseCache(tmp_path / "cache")
    cache.store(FP, TEXT, tone(0.1), 24000)
    cache.store(FP, TEXT, tone(0.3), 24000)  # overwrite
    assert list((tmp_path / "cache" / FP).iterdir()) == [cache.path_for(FP, TEXT)]
    np.testing.assert_array_equal(cache.load(FP, TEXT)[0], tone(0.3))


def test_prune_keeps_only_the_listed_entries(tmp_path):
    cache = PhraseCache(tmp_path / "cache")
    for text, style in (("A", ""), ("A", SOFT), ("B", ""), ("C", SOFT)):
        cache.store(FP, text, tone(), 24000, style=style)
    cache.store(OTHER_FP, "B", tone(), 24000)

    cache.prune(FP, keep=[(" A ", ""), ("C", f"  {SOFT} ")])

    assert cache.has(FP, "A")
    assert cache.has(FP, "C", SOFT)
    assert not cache.has(FP, "A", SOFT)
    assert not cache.has(FP, "B")
    assert cache.has(OTHER_FP, "B")  # other voices are untouched


def test_prune_leaves_files_that_are_still_being_written(tmp_path):
    cache = PhraseCache(tmp_path / "cache")
    cache.store(FP, "A", tone(), 24000)
    partial = tmp_path / "cache" / FP / ".tmp1234.wav"
    partial.write_bytes(b"RIFF")
    cache.prune(FP, keep=[])
    assert not cache.has(FP, "A")
    assert partial.exists()


def test_prune_of_an_unknown_voice_is_harmless(tmp_path):
    PhraseCache(tmp_path / "cache").prune(FP, keep=[("A", "")])


def test_clear_voice(tmp_path):
    cache = PhraseCache(tmp_path / "cache")
    cache.store(FP, "A", tone(), 24000)
    cache.store(FP, "B", tone(), 24000, style=SOFT)
    cache.store(OTHER_FP, "A", tone(), 24000)

    cache.clear_voice(FP)

    assert not (tmp_path / "cache" / FP).exists()
    assert not cache.has(FP, "A") and not cache.has(FP, "B", SOFT)
    assert cache.has(OTHER_FP, "A")
    cache.clear_voice("never-cached")


def test_an_unreadable_file_is_dropped(tmp_path):
    cache = PhraseCache(tmp_path / "cache")
    path = cache.path_for(FP, TEXT)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"this is not a wav file")
    assert cache.load(FP, TEXT) is None
    assert not path.exists()


def test_a_stereo_file_is_mixed_to_mono(tmp_path):
    cache = PhraseCache(tmp_path / "cache")
    left, right = tone(0.2), tone(0.6)
    path = cache.path_for(FP, TEXT)
    path.parent.mkdir(parents=True)
    sf.write(path, np.stack([left, right], axis=1), 48000, subtype="FLOAT")

    audio, rate = cache.load(FP, TEXT)

    assert (audio.ndim, audio.dtype, rate) == (1, np.float32, 48000)
    np.testing.assert_allclose(audio, (left + right) / 2, atol=1e-6)
