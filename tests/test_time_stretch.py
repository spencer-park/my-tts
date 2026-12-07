"""time_stretch: pitch-preserving speed change (WSOLA). Pure numpy; no audio device, no Qt."""

from __future__ import annotations

import numpy as np
import pytest

from mytts.time_stretch import _frame_length, time_stretch

RATE = 24000
FRAME = _frame_length(RATE)
SPEEDS = [0.5, 0.7, 0.8, 1.25, 1.5, 2.0]


def harmonic_tone(seconds: float, freq: float = 220.0) -> np.ndarray:
    """A steady tone with two overtones, peak 0.5."""
    t = np.arange(round(seconds * RATE)) / RATE
    phase = 2.0 * np.pi * freq * t
    tone = np.sin(phase) + 0.5 * np.sin(2.0 * phase + 0.3) + 0.25 * np.sin(3.0 * phase + 1.1)
    return (0.5 * tone / np.max(np.abs(tone))).astype(np.float32)


def speech_like(seconds: float = 3.0) -> np.ndarray:
    """Harmonic tone gliding between 120 and 220 Hz, shaped into syllables with pauses between them."""
    t = np.arange(round(seconds * RATE)) / RATE
    f0 = 170.0 + 50.0 * np.sin(2.0 * np.pi * 0.45 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / RATE
    voice = sum(np.sin(h * phase + 0.7 * h) / h for h in range(1, 13))
    envelope = np.zeros_like(t)
    syllables = [  # (start s, length s, level)
        (0.10, 0.22, 1.0),
        (0.36, 0.18, 0.7),
        (0.58, 0.30, 0.9),
        (1.05, 0.20, 0.6),
        (1.30, 0.25, 1.0),
        (1.62, 0.16, 0.8),
        (1.95, 0.28, 0.75),
        (2.30, 0.22, 0.95),
        (2.58, 0.20, 0.65),
    ]
    for start, length, level in syllables:
        rise = np.clip((t - start) / 0.025, 0.0, 1.0)
        fall = np.clip((start + length - t) / 0.05, 0.0, 1.0)
        envelope += level * np.sin(0.5 * np.pi * rise * fall) ** 2
    audio = voice * envelope
    return (0.5 * audio / np.max(np.abs(audio))).astype(np.float32)


def rms(audio: np.ndarray) -> float:
    return float(np.sqrt(np.mean(audio.astype(np.float64) ** 2)))


def moving_rms(audio: np.ndarray, width: int) -> np.ndarray:
    """RMS of audio[i : i + width] for every i."""
    power = np.concatenate(([0.0], np.cumsum(audio.astype(np.float64) ** 2)))
    return np.sqrt(np.maximum(power[width:] - power[:-width], 0.0) / width)


def dominant_frequency(audio: np.ndarray) -> float:
    size = 4 * audio.size
    spectrum = np.abs(np.fft.rfft(audio * np.hanning(audio.size), size))
    return float(np.fft.rfftfreq(size, 1.0 / RATE)[np.argmax(spectrum)])


# ---- length, dtype and the identity case ---------------------------------------------------

LENGTHS = [0, 1, 2, 3, 17, 100, 101, FRAME - 1, FRAME, FRAME + 1, 2 * FRAME + 3, 1001, 3 * RATE, 3 * RATE + 1]


@pytest.mark.parametrize("length", LENGTHS)
@pytest.mark.parametrize("speed", SPEEDS)
def test_output_length_is_exact(speed, length):
    audio = np.random.default_rng(length).uniform(-0.5, 0.5, length).astype(np.float32)
    out = time_stretch(audio, speed, RATE)
    assert out.ndim == 1
    assert out.size == round(length / speed)
    assert out.dtype == np.float32
    assert np.all(np.isfinite(out))


@pytest.mark.parametrize("speed", [0.1, 0.25, 3.0, 10.0, 1000.0])
def test_speeds_outside_the_app_range_still_work(speed):
    audio = harmonic_tone(1.0)
    out = time_stretch(audio, speed, RATE)
    assert out.size == round(audio.size / speed)
    assert out.dtype == np.float32
    assert np.all(np.isfinite(out))


@pytest.mark.parametrize("rate", [8000, 16000, 22050, 44100, 48000])
def test_other_sample_rates(rate):
    audio = np.random.default_rng(rate).uniform(-0.5, 0.5, rate).astype(np.float32)
    for speed in (0.7, 1.5):
        out = time_stretch(audio, speed, rate)
        assert out.size == round(rate / speed)
        assert np.all(np.isfinite(out))


@pytest.mark.parametrize("speed", [1.0, 1.0005, 0.9995])
def test_speed_of_one_returns_the_input_unchanged(speed):
    audio = harmonic_tone(0.5)
    out = time_stretch(audio, speed, RATE)
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out, audio)


def test_speed_of_one_converts_to_float32():
    audio = np.linspace(-1.0, 1.0, 1000)  # float64
    out = time_stretch(audio, 1.0, RATE)
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out, audio.astype(np.float32))


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int16])
def test_empty_input_gives_empty_float32(dtype):
    out = time_stretch(np.zeros(0, dtype=dtype), 0.7, RATE)
    assert out.size == 0
    assert out.dtype == np.float32


@pytest.mark.parametrize("dtype", [np.float16, np.float64, np.int16, np.int32])
def test_other_dtypes_are_converted_by_value(dtype):
    tone = harmonic_tone(1.0)
    scale = 30000.0 if np.issubdtype(dtype, np.integer) else 1.0
    audio = (tone * scale).astype(dtype)
    out = time_stretch(audio, 1.25, RATE)
    assert out.dtype == np.float32
    assert out.size == round(audio.size / 1.25)
    assert rms(out) == pytest.approx(rms(audio), rel=0.1)  # same scale: integers are not rescaled


def test_input_array_is_not_modified():
    audio = harmonic_tone(1.0)
    original = audio.copy()
    time_stretch(audio, 0.7, RATE)
    np.testing.assert_array_equal(audio, original)


# ---- what a listener hears -----------------------------------------------------------------


@pytest.mark.parametrize("speed", [0.7, 1.5])
def test_pitch_is_kept(speed):
    out = time_stretch(harmonic_tone(2.0), speed, RATE)
    assert dominant_frequency(out) == pytest.approx(220.0, rel=0.01)


@pytest.mark.parametrize("speed", SPEEDS)
def test_level_of_a_steady_tone_is_kept(speed):
    audio = harmonic_tone(2.0)
    out = time_stretch(audio, speed, RATE)
    assert rms(out) == pytest.approx(rms(audio), rel=0.1)
    assert np.max(np.abs(out)) <= 1.1 * np.max(np.abs(audio))


@pytest.mark.parametrize("speed", SPEEDS)
def test_no_clicks_in_a_steady_tone(speed):
    # A splice or a gap would show up as a sample-to-sample jump far above the tone's own slope.
    audio = harmonic_tone(2.0)
    out = time_stretch(audio, speed, RATE)
    assert np.max(np.abs(np.diff(out))) <= 1.1 * np.max(np.abs(np.diff(audio)))


@pytest.mark.parametrize("speed", SPEEDS)
def test_silent_gap_moves_with_the_speed(speed):
    audio = harmonic_tone(3.0)
    audio[round(1.4 * RATE) : round(1.6 * RATE)] = 0.0
    out = time_stretch(audio, speed, RATE)

    width = round(0.005 * RATE)
    quiet = moving_rms(out, width) < 0.5 * rms(harmonic_tone(1.0))
    edges = np.flatnonzero(np.diff(np.concatenate(([0], quiet.astype(np.int8), [0]))))
    runs = edges.reshape(-1, 2)
    first, last = runs[np.argmax(runs[:, 1] - runs[:, 0])]
    gap_start = (first + width / 2) / RATE
    gap_end = (last + width / 2) / RATE

    assert gap_start == pytest.approx(1.4 / speed, abs=0.02)
    assert gap_end == pytest.approx(1.6 / speed, abs=0.02)


@pytest.mark.parametrize("speed", SPEEDS)
def test_sound_at_the_very_start_and_end_is_neither_cut_nor_faded(speed):
    burst = harmonic_tone(0.05)
    audio = np.zeros(RATE, dtype=np.float32)
    audio[: burst.size] = burst
    audio[-burst.size :] = burst
    out = time_stretch(audio, speed, RATE)

    assert out[0] == pytest.approx(audio[0], abs=1e-3)
    assert out[-1] == pytest.approx(audio[-1], abs=1e-3)
    span = round((burst.size / speed) + 0.01 * RATE)  # the stretched burst plus a little slack
    expected = float(np.sum(burst.astype(np.float64) ** 2)) / speed
    assert float(np.sum(out[:span].astype(np.float64) ** 2)) == pytest.approx(expected, rel=0.3)
    assert float(np.sum(out[-span:].astype(np.float64) ** 2)) == pytest.approx(expected, rel=0.3)


@pytest.mark.parametrize("speed", [0.7, 1.5])
def test_speech_like_envelope_gets_no_new_dips_or_spikes(speed):
    # Compare 10 ms windows of the output with the input around the matching time. WSOLA may move
    # content up to about 15 ms off the proportional time map, so the output level has to stay within
    # the range the input covers in that neighbourhood. Levels below -30 dB re the peak count as -30 dB.
    audio = speech_like()
    out = time_stretch(audio, speed, RATE)
    ratio = (audio.size - 1) / (out.size - 1)
    out_rms = moving_rms(out, 240)
    in_width = round(240 * ratio)  # the same content, measured on the input
    in_rms = moving_rms(audio, in_width)
    floor = np.max(in_rms) * 10 ** (-30 / 20)
    reach = round(0.015 * RATE)
    tolerance = 10 ** (3 / 20)

    for start in range(0, out_rms.size, 60):
        mapped = round((start + 120) * ratio - in_width / 2)
        nearby = in_rms[max(0, mapped - reach) : max(1, mapped + reach + 1)]
        low, high = max(nearby.min(), floor), max(nearby.max(), floor)
        level = max(out_rms[start], floor)
        assert low / tolerance <= level <= high * tolerance, f"at {start / RATE:.3f} s"


# ---- invalid arguments ---------------------------------------------------------------------


@pytest.mark.parametrize("speed", [0.0, -0.5, -1.0, float("nan"), float("inf"), float("-inf")])
def test_invalid_speed_raises(speed):
    with pytest.raises(ValueError):
        time_stretch(harmonic_tone(0.1), speed, RATE)


@pytest.mark.parametrize("rate", [0, -24000, float("nan"), float("inf")])
def test_invalid_rate_raises(rate):
    with pytest.raises(ValueError):
        time_stretch(harmonic_tone(0.1), 1.25, rate)


@pytest.mark.parametrize("shape", [(), (2, 100), (100, 1), (0, 2)])
def test_input_that_is_not_1d_raises(shape):
    with pytest.raises(ValueError):
        time_stretch(np.zeros(shape, dtype=np.float32), 1.25, RATE)


def test_arguments_are_checked_even_when_nothing_would_change():
    with pytest.raises(ValueError):
        time_stretch(np.zeros(0, dtype=np.float32), 0.0, RATE)
    with pytest.raises(ValueError):
        time_stretch(np.zeros((2, 2), dtype=np.float32), 1.0, RATE)
    with pytest.raises(ValueError):
        time_stretch(np.zeros(10, dtype=np.float32), 1.0, 0)


@pytest.mark.parametrize("values", [np.zeros(10, dtype=np.complex64), np.zeros(10, dtype=bool)])
def test_non_numeric_samples_raise(values):
    with pytest.raises(TypeError):
        time_stretch(values, 1.25, RATE)
