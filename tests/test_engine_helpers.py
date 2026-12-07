"""Engine helpers that work without a model (torch is never imported here)."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mytts import engine
from mytts.engine import _normalize_speaker_keys, max_new_tokens_for, trim_silence

SRC = Path(__file__).resolve().parents[1] / "src"
FRAMES_PER_SECOND = 12.5  # codec frames per second of audio

# ---- max_new_tokens_for --------------------------------------------------------------------


@pytest.mark.parametrize("text", ["", "네", "안녕하세요.", "가" * 9])
def test_short_sentences_get_the_minimum_budget(text):
    assert max_new_tokens_for(text) == 75


@pytest.mark.parametrize("length", [360, 1000, 10_000])
def test_budget_is_capped(length):
    assert max_new_tokens_for("가" * length) == 2048


def test_budget_grows_with_length_between_the_limits():
    budgets = [max_new_tokens_for("가" * length) for length in range(600)]
    assert budgets == sorted(budgets)
    assert min(budgets) == 75
    assert max(budgets) == 2048
    assert budgets[20] < budgets[100] < budgets[300]


def test_budget_leaves_room_for_slow_speech():
    # Four characters per second is slow speech; the budget must never cut it off.
    for length in range(1, 400):
        assert max_new_tokens_for("가" * length) / FRAMES_PER_SECOND >= length / 4


# ---- trim_silence --------------------------------------------------------------------------


def test_trim_keeps_a_60_ms_margin():
    rate = 1000  # 60 ms = 60 samples
    audio = np.zeros(1000, dtype=np.float32)
    audio[400:500] = 0.5
    trimmed = trim_silence(audio, rate)
    np.testing.assert_array_equal(trimmed, audio[340:560])
    assert trimmed.dtype == np.float32


def test_trim_margin_at_the_model_rate():
    audio = np.zeros(24000, dtype=np.float32)
    audio[12000:12100] = 0.3
    assert trim_silence(audio, 24000).size == 100 + 2 * int(24000 * 0.06)


def test_trim_treats_sound_below_one_percent_of_the_peak_as_silence():
    audio = np.full(1000, 0.004, dtype=np.float32)  # 0.8 % of the peak
    audio[400:500] = 0.5
    np.testing.assert_array_equal(trim_silence(audio, 1000), audio[340:560])


def test_trim_keeps_quiet_but_audible_sound():
    audio = np.zeros(1000, dtype=np.float32)
    audio[100] = 0.006  # 1.2 % of the peak
    audio[400:500] = 0.5
    np.testing.assert_array_equal(trim_silence(audio, 1000), audio[40:560])


def test_trim_uses_the_absolute_level():
    audio = np.zeros(1000, dtype=np.float32)
    audio[400:500] = -0.5
    np.testing.assert_array_equal(trim_silence(audio, 1000), audio[340:560])


def test_trim_margin_stops_at_the_edges():
    audio = np.zeros(1000, dtype=np.float32)
    audio[:10] = 0.5
    audio[-5:] = -0.5
    np.testing.assert_array_equal(trim_silence(audio, 1000), audio)


def test_trim_with_a_custom_margin():
    audio = np.zeros(1000, dtype=np.float32)
    audio[400:500] = 0.5
    np.testing.assert_array_equal(trim_silence(audio, 1000, keep_seconds=0.0), audio[400:500])


def test_all_silent_audio_is_returned_unchanged():
    audio = np.zeros(4800, dtype=np.float32)
    np.testing.assert_array_equal(trim_silence(audio, 24000), audio)
    assert trim_silence(audio, 24000).size == audio.size


def test_empty_audio_is_returned_unchanged():
    assert trim_silence(np.zeros(0, dtype=np.float32), 24000).size == 0


# ---- speaker names -------------------------------------------------------------------------


def test_speaker_keys_are_lowercased_with_dialect_flags():
    config = SimpleNamespace(spk_id={"MyVoice": 3000}, spk_is_dialect=None)
    _normalize_speaker_keys(config)
    assert config.spk_id == {"myvoice": 3000}
    assert config.spk_is_dialect == {"myvoice": False}


def test_existing_dialect_entries_are_kept():
    config = SimpleNamespace(
        spk_id={"Eric": 2875, "MyVoice": 3000}, spk_is_dialect={"Eric": "sichuan_dialect"}
    )
    _normalize_speaker_keys(config)
    assert config.spk_id == {"eric": 2875, "myvoice": 3000}
    assert config.spk_is_dialect == {"eric": "sichuan_dialect", "myvoice": False}


def test_missing_speaker_tables_become_empty():
    config = SimpleNamespace(spk_id=None, spk_is_dialect=None)
    _normalize_speaker_keys(config)
    assert (config.spk_id, config.spk_is_dialect) == ({}, {})


# ---- no model loaded -----------------------------------------------------------------------


def test_a_new_engine_has_nothing_loaded():
    tts = engine.TtsEngine()
    assert (tts.voice, tts.device, tts.last_stats) == (None, None, None)
    assert tts.sample_rate == 24000
    tts.unload()  # nothing to unload


def test_synthesize_before_loading_raises_a_user_facing_error():
    with pytest.raises(engine.EngineError):
        next(engine.TtsEngine().synthesize("안녕하세요.", threading.Event()))


def test_offline_mode_keeps_explicit_user_choices(monkeypatch):
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        monkeypatch.setenv(name, "placeholder")  # restored after the test
        monkeypatch.delenv(name)
    monkeypatch.setenv("HF_HUB_DISABLE_TELEMETRY", "0")

    engine.configure_offline_mode()

    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["TRANSFORMERS_OFFLINE"] == "1"
    assert os.environ["HF_HUB_DISABLE_TELEMETRY"] == "0"


def test_importing_the_engine_does_not_load_torch():
    code = "import sys, mytts.engine; print(sorted(m for m in ('torch', 'qwen_tts') if m in sys.modules))"
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=120, check=True
    )
    assert result.stdout.strip() == "[]"
