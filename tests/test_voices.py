"""Voice folders: validation, checkpoint discovery and the on-disk voice library."""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from mytts import voices
from mytts.voices import (
    META_FILE,
    ImportCancelled,
    VoiceFolderError,
    VoiceInfo,
    VoiceLibrary,
    find_checkpoints,
    folder_size,
    format_bytes,
    inspect_voice_folder,
    safe_folder_name,
)

# Files a checkpoint needs besides config.json, in the order the error message lists them.
REQUIRED_FILES = [
    "model.safetensors",
    "generation_config.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "speech_tokenizer/config.json",
    "speech_tokenizer/model.safetensors",
]


def missing_files(error: pytest.ExceptionInfo[VoiceFolderError]) -> list[str]:
    prefix = "필요한 파일이 없습니다: "
    message = str(error.value)
    assert message.startswith(prefix), message
    return message[len(prefix) :].split(", ")


def tree(folder: Path) -> dict[str, bytes]:
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


# ---- inspect_voice_folder ------------------------------------------------------------------


def test_inspect_accepts_a_fine_tuned_checkpoint(make_checkpoint, tmp_path):
    info = inspect_voice_folder(make_checkpoint(tmp_path / "checkpoint-epoch-9"))
    assert info.speakers == ("MyVoice",)
    assert info.model_size == "1.7B"


@pytest.mark.parametrize(
    ("size", "label"),
    [("1b7", "1.7B"), ("0b6", "0.6B"), ("1B7", "1.7B"), ("7b", ""), (None, "")],
)
def test_inspect_labels_the_model_size(make_checkpoint, tmp_path, size, label):
    folder = make_checkpoint(tmp_path / "ckpt", tts_model_size=size)
    assert inspect_voice_folder(folder).model_size == label


def test_inspect_without_a_size_entry(make_checkpoint, tmp_path):
    config = {
        "model_type": "qwen3_tts",
        "tts_model_type": "custom_voice",
        "talker_config": {"spk_id": {"MyVoice": 3000}},
    }
    assert inspect_voice_folder(make_checkpoint(tmp_path / "ckpt", config=config)).model_size == ""


def test_inspect_lists_every_speaker(make_checkpoint, tmp_path):
    folder = make_checkpoint(tmp_path / "ckpt", talker_config={"spk_id": {"Alice": 3000, "bob": 3001}})
    assert inspect_voice_folder(folder).speakers == ("Alice", "bob")


def test_inspect_accepts_sharded_weights(make_checkpoint, tmp_path):
    folder = make_checkpoint(tmp_path / "ckpt", omit=["model.safetensors"])
    (folder / "model.safetensors.index.json").write_text("{}", encoding="utf-8")
    assert inspect_voice_folder(folder).speakers == ("MyVoice",)


def test_inspect_rejects_a_missing_folder(tmp_path):
    with pytest.raises(VoiceFolderError, match="폴더를 찾을 수 없습니다"):
        inspect_voice_folder(tmp_path / "nowhere")


def test_inspect_rejects_a_folder_without_config(make_checkpoint, tmp_path):
    folder = make_checkpoint(tmp_path / "ckpt", omit=["config.json"])
    with pytest.raises(VoiceFolderError, match="config.json이 없습니다"):
        inspect_voice_folder(folder)


def test_inspect_rejects_unparsable_config(make_checkpoint, tmp_path):
    folder = make_checkpoint(tmp_path / "ckpt", config_text='{"model_type": "qwen3_tts",')
    with pytest.raises(VoiceFolderError, match="config.json을 읽을 수 없습니다"):
        inspect_voice_folder(folder)


def test_inspect_rejects_config_that_is_not_an_object(make_checkpoint, tmp_path):
    folder = make_checkpoint(tmp_path / "ckpt", config_text="[1, 2, 3]")
    with pytest.raises(VoiceFolderError, match="config.json 형식이 올바르지 않습니다"):
        inspect_voice_folder(folder)


def test_inspect_rejects_other_model_types(make_checkpoint, tmp_path):
    folder = make_checkpoint(tmp_path / "ckpt", model_type="llama")
    with pytest.raises(VoiceFolderError, match=r"Qwen3-TTS 모델이 아닙니다 \(model_type: llama\)"):
        inspect_voice_folder(folder)


def test_inspect_explains_base_models_separately(make_checkpoint, tmp_path):
    folder = make_checkpoint(tmp_path / "Qwen3-TTS-12Hz-1.7B-Base", tts_model_type="base")
    with pytest.raises(VoiceFolderError) as error:
        inspect_voice_folder(folder)
    message = str(error.value)
    assert "기본(Base) 모델" in message
    assert "checkpoint-epoch-N" in message
    assert "지원하지 않는 모델 종류" not in message


@pytest.mark.parametrize("tts_type", ["voice_design", None])
def test_inspect_rejects_other_tts_model_types(make_checkpoint, tmp_path, tts_type):
    folder = make_checkpoint(tmp_path / "ckpt", tts_model_type=tts_type)
    with pytest.raises(
        VoiceFolderError, match=f"지원하지 않는 모델 종류입니다 \\(tts_model_type: {tts_type}\\)"
    ):
        inspect_voice_folder(folder)


@pytest.mark.parametrize("talker", [{}, {"spk_id": {}}, {"spk_id": ["MyVoice"]}, "talker", None])
def test_inspect_requires_speaker_ids(make_checkpoint, tmp_path, talker):
    folder = make_checkpoint(tmp_path / "ckpt", talker_config=talker)
    with pytest.raises(VoiceFolderError, match=r"talker_config\.spk_id"):
        inspect_voice_folder(folder)


@pytest.mark.parametrize("name", REQUIRED_FILES)
def test_inspect_names_each_missing_file(make_checkpoint, tmp_path, name):
    folder = make_checkpoint(tmp_path / "ckpt", omit=[name])
    with pytest.raises(VoiceFolderError) as error:
        inspect_voice_folder(folder)
    assert missing_files(error) == [name]


def test_inspect_lists_all_missing_files_at_once(make_checkpoint, tmp_path):
    folder = make_checkpoint(tmp_path / "ckpt", omit=REQUIRED_FILES)
    with pytest.raises(VoiceFolderError) as error:
        inspect_voice_folder(folder)
    assert missing_files(error) == REQUIRED_FILES


# ---- find_checkpoints ----------------------------------------------------------------------


def test_find_checkpoints_lists_the_newest_epoch_first(make_checkpoint, tmp_path):
    out = tmp_path / "output"
    for epoch in (1, 9, 10, 2):
        make_checkpoint(out / f"checkpoint-epoch-{epoch}")
    assert find_checkpoints(out) == [out / f"checkpoint-epoch-{epoch}" for epoch in (10, 9, 2, 1)]


def test_find_checkpoints_accepts_a_checkpoint_itself(make_checkpoint, tmp_path):
    checkpoint = make_checkpoint(tmp_path / "checkpoint-epoch-3")
    assert find_checkpoints(checkpoint) == [checkpoint]


def test_find_checkpoints_lists_other_folder_names_after_epochs(make_checkpoint, tmp_path):
    for name in ("zeta", "Alpha", "checkpoint-epoch-1"):
        make_checkpoint(tmp_path / name)
    assert find_checkpoints(tmp_path) == [
        tmp_path / "checkpoint-epoch-1",
        tmp_path / "Alpha",
        tmp_path / "zeta",
    ]


def test_find_checkpoints_stops_at_the_depth_limit(make_checkpoint, tmp_path):
    shallow = make_checkpoint(tmp_path / "d1" / "d2" / "checkpoint-epoch-1")  # depth 3
    deep = make_checkpoint(tmp_path / "d1" / "d2" / "d3" / "checkpoint-epoch-2")  # depth 4
    assert find_checkpoints(tmp_path) == [shallow]
    assert find_checkpoints(tmp_path, max_depth=4) == [deep, shallow]
    assert find_checkpoints(tmp_path, max_depth=2) == []


def test_find_checkpoints_skips_hidden_base_and_nested_folders(make_checkpoint, tmp_path):
    outer = make_checkpoint(tmp_path / "checkpoint-epoch-1")
    make_checkpoint(outer / "inner" / "checkpoint-epoch-7")  # a checkpoint never holds another
    make_checkpoint(tmp_path / ".trash" / "checkpoint-epoch-5")
    make_checkpoint(tmp_path / "Qwen3-TTS-12Hz-1.7B-Base", tts_model_type="base")
    assert find_checkpoints(tmp_path) == [outer]


def test_find_checkpoints_in_a_missing_folder(tmp_path):
    assert find_checkpoints(tmp_path / "missing") == []


# ---- VoiceLibrary.scan ---------------------------------------------------------------------


def test_scan_lists_bundled_voices_then_user_voices(make_checkpoint, tmp_path):
    bundled, user = tmp_path / "bundled", tmp_path / "user"
    make_checkpoint(bundled / "Station")
    make_checkpoint(user / "mine", tts_model_size="0b6")

    found, problems = VoiceLibrary(user, bundled).scan()

    assert problems == []
    assert [voice.id for voice in found] == ["bundled:Station", "user:mine"]
    station, mine = found
    assert station.bundled and not mine.bundled
    assert station.name == "Station"
    assert station.path == bundled / "Station"
    assert station.speakers == ("MyVoice",)
    assert station.speaker == "MyVoice"
    assert (station.model_size, mine.model_size) == ("1.7B", "0.6B")
    assert station.label == "Station · 1.7B"
    assert station.size_bytes == folder_size(station.path) > 0
    assert re.fullmatch(r"[0-9a-f]{16}", station.fingerprint)
    assert station.fingerprint != mine.fingerprint


def test_scan_sorts_by_name_and_skips_hidden_folders_and_files(make_checkpoint, tmp_path):
    user = tmp_path / "user"
    for name in ("beta", "Alpha", ".importing-1a2b3c4d"):
        make_checkpoint(user / name)
    (user / "readme.txt").write_text("not a voice", encoding="utf-8")
    found, problems = VoiceLibrary(user).scan()
    assert [voice.id for voice in found] == ["user:Alpha", "user:beta"]
    assert problems == []


def test_scan_without_voice_folders(tmp_path):
    assert VoiceLibrary(tmp_path / "missing", tmp_path / "also-missing").scan() == ([], [])
    assert VoiceLibrary(tmp_path / "missing").scan() == ([], [])


def test_scan_uses_the_newest_checkpoint_of_a_training_output(make_checkpoint, tmp_path):
    run = tmp_path / "user" / "MyRun"
    for epoch in (3, 12, 7):
        make_checkpoint(run / f"checkpoint-epoch-{epoch}")
    (run / "train.log").write_text("loss 0.1", encoding="utf-8")

    found, problems = VoiceLibrary(tmp_path / "user").scan()

    assert problems == []
    assert [voice.id for voice in found] == ["user:MyRun"]
    assert found[0].name == "MyRun"
    assert found[0].path == run / "checkpoint-epoch-12"


def test_scan_finds_checkpoints_one_level_deeper(make_checkpoint, tmp_path):
    run = tmp_path / "user" / "MyRun"
    make_checkpoint(run / "output" / "checkpoint-epoch-2")
    found, _ = VoiceLibrary(tmp_path / "user").scan()
    assert [voice.path for voice in found] == [run / "output" / "checkpoint-epoch-2"]


def test_scan_reports_unusable_folders_as_problems(make_checkpoint, tmp_path):
    user = tmp_path / "user"
    make_checkpoint(user / "ok")
    make_checkpoint(user / "broken", omit=["vocab.json"])
    make_checkpoint(user / "base", tts_model_type="base")
    (user / "empty").mkdir()

    found, problems = VoiceLibrary(user).scan()

    assert [voice.id for voice in found] == ["user:ok"]
    reasons = {path.name: reason for path, reason in problems}
    assert set(reasons) == {"base", "broken", "empty"}
    assert all(path.parent == user for path, _ in problems)
    assert "vocab.json" in reasons["broken"]
    assert "config.json" in reasons["empty"]
    assert "Base" in reasons["base"]


def test_scan_uses_the_name_from_the_meta_file(make_checkpoint, tmp_path):
    folder = make_checkpoint(tmp_path / "user" / "folder1")
    (folder / META_FILE).write_text(json.dumps({"name": "  내 목소리  "}), encoding="utf-8")
    [voice], _ = VoiceLibrary(tmp_path / "user").scan()
    assert voice.name == "내 목소리"
    assert voice.id == "user:folder1"


@pytest.mark.parametrize("meta", ['{"name": "   "}', '{"name": 5}', '["name"]', "{broken"])
def test_scan_falls_back_to_the_folder_name(make_checkpoint, tmp_path, meta):
    folder = make_checkpoint(tmp_path / "user" / "folder1")
    (folder / META_FILE).write_text(meta, encoding="utf-8")
    [voice], problems = VoiceLibrary(tmp_path / "user").scan()
    assert voice.name == "folder1"
    assert problems == []


# ---- VoiceLibrary.import_folder ------------------------------------------------------------


@pytest.fixture
def source(make_checkpoint, tmp_path) -> Path:
    return make_checkpoint(tmp_path / "colab" / "output" / "checkpoint-epoch-9")


@pytest.fixture
def user_dir(tmp_path) -> Path:
    return tmp_path / "user"  # created by the library when needed


def test_import_copies_every_file_and_writes_the_name(source, user_dir):
    library = VoiceLibrary(user_dir)
    original = tree(source)

    voice = library.import_folder(source, "  내 목소리 ")

    target = user_dir / "내 목소리"
    assert voice.id == "user:내 목소리"
    assert voice.name == "내 목소리"
    assert voice.path == target
    assert not voice.bundled
    copied = tree(target)
    meta = json.loads(copied.pop(META_FILE))
    assert copied == original
    assert tree(source) == original  # the source is left alone
    assert meta["name"] == "내 목소리"
    assert meta["source"] == str(source)
    assert meta["imported_at"]
    assert [found.id for found in library.scan()[0]] == [voice.id]


def test_import_picks_unique_folder_names(source, user_dir):
    library = VoiceLibrary(user_dir)
    imported = [library.import_folder(source, "목소리") for _ in range(3)]
    assert [voice.id for voice in imported] == ["user:목소리", "user:목소리 (2)", "user:목소리 (3)"]
    assert {voice.name for voice in imported} == {"목소리"}
    assert sorted(voice.name for voice in library.scan()[0]) == ["목소리"] * 3


def test_import_without_a_name_uses_the_source_folder_name(source, user_dir):
    voice = VoiceLibrary(user_dir).import_folder(source, "")
    assert voice.name == "checkpoint-epoch-9"
    assert voice.id == "user:checkpoint-epoch-9"


def test_import_replaces_characters_windows_does_not_allow(source, user_dir):
    voice = VoiceLibrary(user_dir).import_folder(source, "a/b:c?")
    assert voice.id == "user:a_b_c_"
    assert voice.name == "a/b:c?"


def test_import_with_a_long_name_cut_at_a_space(source, user_dir):
    # The folder name is cut to 60 characters; here the cut lands right after a space.
    name = "가" * 59 + " 나다"
    library = VoiceLibrary(user_dir)
    voice = library.import_folder(source, name)
    found, problems = library.scan()
    assert problems == []
    assert [entry.id for entry in found] == [voice.id]
    assert voice.name == name


def test_import_rejects_an_invalid_source(make_checkpoint, tmp_path, user_dir):
    broken = make_checkpoint(tmp_path / "broken", omit=["merges.txt"])
    with pytest.raises(VoiceFolderError, match="merges.txt"):
        VoiceLibrary(user_dir).import_folder(broken, "x")
    assert not user_dir.exists() or list(user_dir.iterdir()) == []


def test_import_reports_progress_up_to_the_total(source, user_dir, monkeypatch):
    monkeypatch.setattr(voices, "_COPY_CHUNK", 16)  # several chunks per file, like real weights
    calls: list[tuple[int, int]] = []

    VoiceLibrary(user_dir).import_folder(
        source, "v", progress=lambda done, total: calls.append((done, total))
    )

    total = folder_size(source)
    done = [copied for copied, _ in calls]
    assert {reported_total for _, reported_total in calls} == {total}
    assert done == sorted(done)
    assert len(calls) > len(tree(source))
    assert calls[-1] == (total, total)


def test_import_cancelled_before_it_starts_leaves_nothing(source, user_dir):
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(ImportCancelled):
        VoiceLibrary(user_dir).import_folder(source, "v", cancel=cancel)
    assert list(user_dir.iterdir()) == []


def test_import_cancelled_midway_removes_the_partial_copy(source, user_dir, monkeypatch):
    monkeypatch.setattr(voices, "_COPY_CHUNK", 16)
    cancel = threading.Event()

    def progress(done: int, total: int) -> None:
        if done >= 100:
            cancel.set()

    library = VoiceLibrary(user_dir)
    with pytest.raises(ImportCancelled):
        library.import_folder(source, "v", progress=progress, cancel=cancel)
    assert list(user_dir.glob(".importing-*")) == []
    assert list(user_dir.iterdir()) == []
    assert library.scan() == ([], [])


def test_import_refuses_when_the_disk_is_almost_full(source, user_dir, monkeypatch):
    free = folder_size(source) + voices._DISK_MARGIN - 1
    monkeypatch.setattr(
        shutil, "disk_usage", lambda path: SimpleNamespace(total=free * 2, used=free, free=free)
    )
    with pytest.raises(VoiceFolderError, match="디스크 공간이 부족합니다"):
        VoiceLibrary(user_dir).import_folder(source, "v")
    assert list(user_dir.iterdir()) == []


def test_import_accepts_exactly_enough_free_space(source, user_dir, monkeypatch):
    free = folder_size(source) + voices._DISK_MARGIN
    monkeypatch.setattr(
        shutil, "disk_usage", lambda path: SimpleNamespace(total=free * 2, used=free, free=free)
    )
    assert VoiceLibrary(user_dir).import_folder(source, "v").id == "user:v"


# ---- rename / remove -----------------------------------------------------------------------


def test_rename_changes_the_display_name_only(source, user_dir):
    library = VoiceLibrary(user_dir)
    voice = library.import_folder(source, "old")

    library.rename(voice, "  새 이름  ")

    meta = json.loads((user_dir / "old" / META_FILE).read_text(encoding="utf-8"))
    assert meta["name"] == "새 이름"
    assert meta["source"] == str(source)  # other fields are kept
    [renamed], _ = library.scan()
    assert (renamed.id, renamed.name) == ("user:old", "새 이름")


def test_rename_to_a_blank_name_keeps_the_current_name(source, user_dir):
    library = VoiceLibrary(user_dir)
    voice = library.import_folder(source, "old")
    library.rename(voice, "   ")
    assert library.scan()[0][0].name == "old"


def test_rename_a_voice_copied_in_by_hand(make_checkpoint, user_dir):
    make_checkpoint(user_dir / "copied")
    library = VoiceLibrary(user_dir)
    [voice], _ = library.scan()
    library.rename(voice, "이름")
    assert library.scan()[0][0].name == "이름"


def test_remove_hands_the_voice_folder_to_delete(source, user_dir):
    library = VoiceLibrary(user_dir)
    voice = library.import_folder(source, "v")
    deleted: list[Path] = []
    library.remove(voice, deleted.append)
    assert deleted == [user_dir / "v"]


def test_remove_a_training_output_deletes_the_whole_folder(make_checkpoint, user_dir):
    run = user_dir / "MyRun"
    for epoch in (1, 2):
        make_checkpoint(run / f"checkpoint-epoch-{epoch}")
    library = VoiceLibrary(user_dir)
    [voice], _ = library.scan()
    deleted: list[Path] = []
    library.remove(voice, deleted.append)
    assert deleted == [run]


def test_bundled_voices_cannot_be_renamed_or_removed(make_checkpoint, tmp_path, user_dir):
    bundled = tmp_path / "bundled"
    make_checkpoint(bundled / "Shipped")
    library = VoiceLibrary(user_dir, bundled)
    [voice], _ = library.scan()
    deleted: list[Path] = []

    with pytest.raises(VoiceFolderError):
        library.rename(voice, "x")
    with pytest.raises(VoiceFolderError):
        library.remove(voice, deleted.append)

    assert deleted == []
    assert not (bundled / "Shipped" / META_FILE).exists()


@pytest.mark.parametrize("voice_id", ["user:", "user:..", "user:../outside", "user:sub/inner"])
def test_remove_refuses_folders_outside_the_user_folder(tmp_path, user_dir, voice_id):
    user_dir.mkdir()
    voice = VoiceInfo(
        id=voice_id,
        name="x",
        path=tmp_path,
        speakers=("MyVoice",),
        model_size="",
        size_bytes=0,
        bundled=False,
        fingerprint="0" * 16,
    )
    deleted: list[Path] = []
    with pytest.raises(VoiceFolderError):
        VoiceLibrary(user_dir).remove(voice, deleted.append)
    assert deleted == []


# ---- helpers -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("내 목소리", "내 목소리"),
        ('a<b>c:d"e/f\\g|h?i*j', "a_b_c_d_e_f_g_h_i_j"),
        ("tab\there\x00", "tab_here_"),
        ("  name. . ", "name"),
        ("", "voice"),
        ("   ", "voice"),
        ("...", "voice"),
    ],
)
def test_safe_folder_name(name, expected):
    assert safe_folder_name(name) == expected


def test_safe_folder_name_caps_the_length():
    assert safe_folder_name("가" * 100) == "가" * 60


@pytest.mark.parametrize(
    "name",
    ["a" * 59 + " bcd", "b" * 59 + ".cd", "c" * 58 + ". d"],
    ids=["space-at-cut", "dot-at-cut", "dot-space-at-cut"],
)
def test_safe_folder_name_never_ends_with_a_space_or_dot(name):
    # Windows drops trailing spaces and dots from folder names, so the name on disk would differ.
    result = safe_folder_name(name)
    assert 0 < len(result) <= 60
    assert not result.endswith((" ", "."))


_DEVICE_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


@pytest.mark.parametrize(
    "name",
    ["CON", "com1", "nul ", "LPT9", "con.txt", "Nul.voice"],
    ids=["CON", "com1", "nul-space", "LPT9", "con.txt", "Nul.voice"],
)
def test_safe_folder_name_avoids_reserved_device_names(name):
    # Windows treats a device name followed by any extension (NUL.txt) as the device itself.
    result = safe_folder_name(name)
    assert result
    assert result.split(".")[0].rstrip(" ").upper() not in _DEVICE_NAMES


@pytest.mark.parametrize(
    ("size", "text"),
    [
        (0, "0B"),
        (512, "512B"),
        (1023, "1023B"),
        (1024, "1KB"),
        (10 * 1024, "10KB"),
        (1024**2, "1.0MB"),
        (int(1.5 * 1024**2), "1.5MB"),
        (1024**3, "1.0GB"),
        (int(3.4 * 1024**3), "3.4GB"),
        (5000 * 1024**3, "5000.0GB"),
    ],
)
def test_format_bytes(size, text):
    assert format_bytes(size) == text


def test_fingerprint_is_stable_and_changes_with_new_weights(make_checkpoint, user_dir):
    folder = make_checkpoint(user_dir / "v")
    library = VoiceLibrary(user_dir)
    first = library.scan()[0][0].fingerprint
    assert library.scan()[0][0].fingerprint == first

    (folder / "model.safetensors").write_bytes(b"\x02" * 300)  # retrained weights

    assert library.scan()[0][0].fingerprint != first


def test_fingerprint_changes_when_weights_are_rewritten_with_the_same_size(make_checkpoint, user_dir):
    folder = make_checkpoint(user_dir / "v")
    library = VoiceLibrary(user_dir)
    first = library.scan()[0][0].fingerprint
    weights = folder / "model.safetensors"
    stat = weights.stat()
    os.utime(weights, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10_000_000_000))
    assert library.scan()[0][0].fingerprint != first


def test_fingerprint_differs_between_folders_with_the_same_files(make_checkpoint, user_dir):
    first = make_checkpoint(user_dir / "one")
    second = user_dir / "two"
    shutil.copytree(first, second)  # copytree keeps modification times
    found, _ = VoiceLibrary(user_dir).scan()
    assert len({voice.fingerprint for voice in found}) == 2
