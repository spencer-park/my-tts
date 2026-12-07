"""JSON helpers: reads that keep broken files, atomic writes."""

from __future__ import annotations

import re

import pytest

from mytts.storage import read_json, write_json_atomic


def test_read_json_returns_the_default_for_a_missing_file(tmp_path):
    default = {"fresh": True}
    assert read_json(tmp_path / "missing.json", default) is default
    assert read_json(tmp_path / "no" / "such" / "dir.json", []) == []


def test_read_json_parses_utf8(tmp_path):
    path = tmp_path / "data.json"
    path.write_text('{"name": "내 목소리", "values": [1, 2.5, null, true]}', encoding="utf-8")
    assert read_json(path, None) == {"name": "내 목소리", "values": [1, 2.5, None, True]}


@pytest.mark.parametrize(
    "content",
    [b'{"name": "half', b"", b'{"a": 1} trailing', b"\xff\xfe\x00 not utf-8"],
    ids=["truncated", "empty", "trailing-data", "bad-encoding"],
)
def test_read_json_moves_an_unparsable_file_aside(tmp_path, content):
    path = tmp_path / "data.json"
    path.write_bytes(content)

    assert read_json(path, "fallback") == "fallback"

    assert not path.exists()
    [backup] = tmp_path.glob("data.json.corrupt-*")
    assert re.fullmatch(r"data\.json\.corrupt-\d{8}-\d{6}", backup.name)
    assert backup.read_bytes() == content


def test_read_json_of_an_unreadable_path_returns_the_default(tmp_path):
    folder = tmp_path / "data.json"
    folder.mkdir()  # opening a folder as a file fails with an OSError
    assert read_json(folder, ["default"]) == ["default"]
    assert folder.is_dir()
    assert list(tmp_path.glob("*.corrupt-*")) == []


def test_write_json_atomic_round_trip(tmp_path):
    path = tmp_path / "a" / "b" / "data.json"
    data = {"name": "내 목소리", "values": [1, 2.5, None, True], "nested": {"x": []}}

    write_json_atomic(path, data)

    assert read_json(path, None) == data
    assert "내 목소리" in path.read_text(encoding="utf-8")
    assert [p.name for p in path.parent.iterdir()] == ["data.json"]


def test_write_json_atomic_replaces_an_existing_file(tmp_path):
    path = tmp_path / "data.json"
    write_json_atomic(path, {"version": 1})
    write_json_atomic(path, {"version": 2})
    assert read_json(path, None) == {"version": 2}
    assert [p.name for p in tmp_path.iterdir()] == ["data.json"]


def test_write_json_atomic_failure_keeps_the_old_file_and_no_temp_files(tmp_path):
    path = tmp_path / "data.json"
    write_json_atomic(path, {"version": 1})

    with pytest.raises(TypeError):
        write_json_atomic(path, {"version": object()})

    assert read_json(path, None) == {"version": 1}
    assert [p.name for p in tmp_path.iterdir()] == ["data.json"]
