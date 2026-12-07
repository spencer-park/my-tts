"""Pitch-preserving speed change for speech clips (WSOLA time-scale modification).

WSOLA (waveform-similarity overlap-add) rebuilds a clip from short Hann-windowed frames of the
original. The frames sit on the output at (at most) half-frame spacing; each one is read from the
input near the position the speed calls for, shifted by up to a quarter frame to where its waveform
lines up best with the frame it is cross-faded with. Nothing is resampled, so the pitch is unchanged,
and every output sample is a weighted average of input samples, so the level cannot overshoot.
"""

from __future__ import annotations

import math

import numpy as np

# Covers two or more pitch periods of a low voice while keeping onsets crisp. Measured on recorded
# speech, 26-36 ms frames all work; the shorter ones gave slightly more coherent cross-fades.
_FRAME_SECONDS = 0.030
# Below this many samples there is no waveform to align; such clips are simply resampled.
_MIN_FRAME = 16
_IDENTITY_TOLERANCE = 1e-3


def time_stretch(audio: np.ndarray, speed: float, rate: int) -> np.ndarray:
    """Return `audio` played `speed` times as fast, with the pitch unchanged.

    `speed` > 1 makes the clip shorter, < 1 longer; the result has exactly round(len(audio) / speed)
    samples. Input of any float or integer dtype is converted to float32 by value (integers are not
    rescaled). For an empty clip or a speed within 1e-3 of 1.0 the input itself is returned as float32.
    The first and last input samples map to the first and last output samples, so clip edges are
    neither cut nor faded.

    Raises ValueError for a speed or rate that is not a positive finite number or audio that is not
    1-D, and TypeError for audio that does not hold real numbers.
    """
    samples = np.asarray(audio)
    if samples.ndim != 1:
        raise ValueError(f"audio must be a 1-D array, got shape {samples.shape}")
    if samples.dtype.kind not in "fiu":
        raise TypeError(f"audio must hold float or integer samples, got dtype {samples.dtype}")
    speed = float(speed)
    if not math.isfinite(speed) or speed <= 0.0:
        raise ValueError(f"speed must be a positive finite number, got {speed}")
    rate_hz = float(rate)
    if not math.isfinite(rate_hz) or rate_hz <= 0.0:
        raise ValueError(f"rate must be a positive number, got {rate}")

    samples = samples.astype(np.float32, copy=False)
    if samples.size == 0 or abs(speed - 1.0) <= _IDENTITY_TOLERANCE:
        return samples
    n_out = round(samples.size / speed)
    frame = min(_frame_length(rate_hz), samples.size - samples.size % 2)
    if frame < _MIN_FRAME or n_out < 2:
        return _interpolate(samples, n_out)
    return _wsola(samples, n_out, frame)


def _frame_length(rate: float) -> int:
    """Analysis frame length in samples (even, so neighbouring frames overlap by exactly half)."""
    return max(_MIN_FRAME, 2 * round(rate * _FRAME_SECONDS / 2))


def _interpolate(samples: np.ndarray, n_out: int) -> np.ndarray:
    """Linear resampling, used only when a clip or its result is too short to hold one frame."""
    positions = np.linspace(0.0, samples.size - 1, n_out)
    return np.interp(positions, np.arange(samples.size), samples).astype(np.float32)


def _wsola(samples: np.ndarray, n_out: int, frame: int) -> np.ndarray:
    """WSOLA for a clip of at least `frame` samples; returns exactly `n_out` float32 samples."""
    n_in = samples.size
    half = frame // 2
    tolerance = frame // 4

    # Output frame centres run from the first to the last output sample, at most half a frame apart.
    # The first frame is centred on the first input sample and the last on the last input sample, so
    # the clip's start and end are reproduced exactly; frames in between follow the proportional map.
    n_hops = -(-(n_out - 1) // half)
    index = np.arange(n_hops + 1, dtype=np.int64)
    centers = (2 * index * (n_out - 1) + n_hops) // (2 * n_hops)
    nominal = (2 * centers * (n_in - 1) + (n_out - 1)) // (2 * (n_out - 1)) - half

    # Search windows for the inner frames: +-tolerance around the nominal start, slid (not clipped)
    # to stay inside the clip. Reading past an edge would cross-fade the clip with the zero padding
    # and dip the level of the first or last syllable.
    max_start = n_in - frame
    low = np.clip(nominal - tolerance, 0, max(max_start - 2 * tolerance, 0))
    high = np.minimum(low + 2 * tolerance, max_start)

    # All positions below are indices into `padded`, where input sample i sits at i + half.
    padded = np.zeros(n_in + 2 * half, dtype=np.float32)
    padded[half : half + n_in] = samples
    centers_list = centers.tolist()
    low_list = (low + half).tolist()
    high_list = (high + half).tolist()
    nominal_list = (nominal + half).tolist()
    # Frame starts. A start of 0 centres the first frame on input sample 0; n_in - 1 centres the last
    # frame on input sample n_in - 1.
    starts = [0] * (n_hops + 1)
    starts[n_hops] = n_in - 1

    for k in range(1, n_hops):
        lo, hi = low_list[k], high_list[k]
        hop = centers_list[k] - centers_list[k - 1]
        overlap = frame - hop
        # Natural continuation of the previous frame over the stretch where the two are cross-faded.
        follow = starts[k - 1] + hop
        score = np.correlate(padded[lo : hi + overlap], padded[follow : follow + overlap], "valid")
        if k == n_hops - 1:
            # The last frame is fixed, so the frame before it also has to line up with that one.
            next_hop = centers_list[k + 1] - centers_list[k]
            last = starts[n_hops]
            score += np.correlate(
                padded[lo + next_hop : hi + frame], padded[last : last + frame - next_hop], "valid"
            )
        best = int(np.argmax(score))
        if score[best] <= 0.0:  # silence or nothing similar: stay on the proportional time map
            best = min(max(nominal_list[k] - lo, 0), hi - lo)
        starts[k] = lo + best

    # Overlap-add, then divide by the summed window. Neighbouring centres are at most half a frame
    # apart, so the summed periodic Hann window is at least 1 everywhere in the output.
    window = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(frame) / frame)).astype(np.float32)
    out = np.zeros(n_out + frame, dtype=np.float32)
    weight = np.zeros(n_out + frame, dtype=np.float32)
    for center, start in zip(centers_list, starts, strict=True):
        out[center : center + frame] += window * padded[start : start + frame]
        weight[center : center + frame] += window
    return out[half : half + n_out] / weight[half : half + n_out]
