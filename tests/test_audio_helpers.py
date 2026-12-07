"""Audio output helpers. No Player is created and no stream is opened."""

from __future__ import annotations

import math

import numpy as np
import pytest

from mytts.audio_output import OutputDevice, effective_gain, find_device, resample

# ---- resample ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("src_rate", "dst_rate", "samples"),
    [(24000, 48000, 24000), (24000, 44100, 1000), (48000, 24000, 4800), (24000, 16000, 999)],
)
def test_resample_scales_the_length(src_rate, dst_rate, samples):
    out = resample(np.zeros(samples, dtype=np.float32), src_rate, dst_rate)
    assert out.dtype == np.float32
    assert out.size == math.ceil(samples * dst_rate / src_rate)


def test_resample_at_the_same_rate_keeps_the_samples():
    audio = np.linspace(-1.0, 1.0, 100, dtype=np.float32)
    out = resample(audio, 24000, 24000)
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out, audio)


def test_resample_converts_to_float32():
    audio = np.linspace(-1.0, 1.0, 100)  # float64
    for dst_rate in (24000, 48000):
        assert resample(audio, 24000, dst_rate).dtype == np.float32
    np.testing.assert_array_equal(resample(audio, 24000, 24000), audio.astype(np.float32))


def test_resample_of_empty_audio():
    out = resample(np.zeros(0), 24000, 48000)
    assert (out.size, out.dtype) == (0, np.float32)


def test_resample_keeps_pitch_and_level():
    rate = 24000
    tone = (0.5 * np.sin(2 * np.pi * 440.0 * np.arange(rate) / rate)).astype(np.float32)
    out = resample(tone, rate, 48000)
    spectrum = np.abs(np.fft.rfft(out))
    peak_hz = np.argmax(spectrum) * 48000 / out.size
    assert peak_hz == pytest.approx(440.0, abs=2.0)
    middle = out[out.size // 4 : 3 * out.size // 4]
    assert float(np.max(np.abs(middle))) == pytest.approx(0.5, rel=0.02)


# ---- effective_gain ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("volume", "peak", "gain"),
    [
        (100, 0.5, 1.0),
        (100, 0.0, 1.0),
        (100, 0.98, 1.0),
        (50, 0.5, 0.5),
        (200, 0.3, 2.0),
        (0, 0.5, 0.0),
        (0, 2.0, 0.0),
        (-20, 0.5, 0.0),
    ],
)
def test_effective_gain(volume, peak, gain):
    assert effective_gain(volume, peak) == pytest.approx(gain)


@pytest.mark.parametrize(("volume", "peak"), [(200, 0.8), (100, 1.5), (150, 0.9)])
def test_gain_is_reduced_to_avoid_clipping(volume, peak):
    gain = effective_gain(volume, peak)
    assert gain * peak == pytest.approx(0.98)
    assert gain < volume / 100


def test_gain_never_clips_and_never_exceeds_the_volume():
    for volume in range(0, 201, 5):
        for peak in np.linspace(0.01, 2.0, 60):
            gain = effective_gain(volume, float(peak))
            assert gain * peak <= 0.98 + 1e-9
            assert gain <= volume / 100 + 1e-12


# ---- find_device ---------------------------------------------------------------------------

WASAPI, MME, DSOUND = "Windows WASAPI", "MME", "Windows DirectSound"
SPEAKERS = "스피커(Realtek(R) Audio)"
CABLE = "CABLE Input (VB-Audio Virtual Cable)"


def device(index: int, name: str, hostapi: str) -> OutputDevice:
    return OutputDevice(index=index, name=name, hostapi=hostapi, samplerate=48000, channels=2)


DEVICES = [
    device(1, SPEAKERS, MME),
    device(2, CABLE, MME),
    device(7, SPEAKERS, WASAPI),
    device(8, CABLE, WASAPI),
]


@pytest.mark.parametrize("name", [None, ""])
def test_find_device_without_a_name(name):
    assert find_device(DEVICES, name, WASAPI) is None


def test_find_device_prefers_the_saved_host_api():
    assert find_device(DEVICES, SPEAKERS, WASAPI) == DEVICES[2]
    assert find_device(DEVICES, CABLE, MME) == DEVICES[1]


def test_find_device_falls_back_to_another_host_api():
    assert find_device(DEVICES, CABLE, DSOUND) == DEVICES[1]
    assert find_device(DEVICES[2:], SPEAKERS, MME) == DEVICES[2]


def test_find_device_without_a_saved_host_api_takes_the_first_match():
    assert find_device(DEVICES, SPEAKERS, None) == DEVICES[0]


def test_find_device_that_is_gone():
    assert find_device(DEVICES, "Headphones (USB)", WASAPI) is None
    assert find_device([], SPEAKERS, WASAPI) is None
