"""Audio output: device listing and a background player with live volume and instant stop.

Playback runs on its own thread with blocking writes in small blocks, so volume changes apply
within one block and Stop takes effect almost immediately. Audio is resampled to the device's own
rate, which is what WASAPI shared mode requires.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from math import gcd

import numpy as np
import sounddevice as sd
from scipy.signal import resample_poly

from .time_stretch import time_stretch

log = logging.getLogger(__name__)

# Host APIs in order of preference. WASAPI reports full device names; MME truncates them.
_PREFERRED_HOSTAPIS = ("Windows WASAPI", "MME", "Windows DirectSound")
_BLOCK_SECONDS = 0.04
_IDLE_STOP_SECONDS = 0.4
_PEAK_LIMIT = 0.98


@dataclass(frozen=True)
class OutputDevice:
    index: int
    name: str
    hostapi: str
    samplerate: int
    channels: int


def list_output_devices() -> list[OutputDevice]:
    """Output devices from the most suitable host API (WASAPI on Windows)."""
    hostapis = sd.query_hostapis()
    by_api: dict[str, list[OutputDevice]] = {}
    for index, info in enumerate(sd.query_devices()):
        if info["max_output_channels"] <= 0:
            continue
        api_name = hostapis[info["hostapi"]]["name"]
        by_api.setdefault(api_name, []).append(
            OutputDevice(
                index=index,
                name=info["name"],
                hostapi=api_name,
                samplerate=int(info["default_samplerate"]),
                channels=min(2, int(info["max_output_channels"])),
            )
        )
    for api_name in _PREFERRED_HOSTAPIS:
        if by_api.get(api_name):
            return by_api[api_name]
    return [device for devices in by_api.values() for device in devices]


def default_output_device(devices: list[OutputDevice]) -> OutputDevice | None:
    """The Windows default output device, expressed in the same host API as `devices`."""
    if not devices:
        return None
    hostapis = sd.query_hostapis()
    for api in hostapis:
        if api["name"] == devices[0].hostapi:
            default_index = api["default_output_device"]
            for device in devices:
                if device.index == default_index:
                    return device
    return devices[0]


def find_device(devices: list[OutputDevice], name: str | None, hostapi: str | None) -> OutputDevice | None:
    if not name:
        return None
    for device in devices:
        if device.name == name and (hostapi is None or device.hostapi == hostapi):
            return device
    for device in devices:  # same device, different host API than last time
        if device.name == name:
            return device
    return None


def reinitialize_backend() -> None:
    """Re-scan audio devices (PortAudio only sees devices that existed when it started)."""
    sd._terminate()
    sd._initialize()


def resample(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    if src_rate == dst_rate or audio.size == 0:
        return audio
    divisor = gcd(src_rate, dst_rate)
    return resample_poly(audio, dst_rate // divisor, src_rate // divisor).astype(np.float32)


def effective_gain(volume_percent: int, peak: float) -> float:
    """Linear gain for a volume of 0-200%, reduced if it would clip this audio."""
    gain = max(0, volume_percent) / 100.0
    if peak > 0 and gain * peak > _PEAK_LIMIT:
        gain = _PEAK_LIMIT / peak
    return gain


@dataclass
class _Item:
    audio: np.ndarray  # mono float32
    rate: int
    epoch: int


class Player:
    """Plays mono float32 clips in order on one output device."""

    def __init__(
        self,
        on_playing_changed: Callable[[bool], None] | None = None,
        on_error: Callable[[str], None] | None = None,
    ) -> None:
        self._on_playing_changed = on_playing_changed
        self._on_error = on_error
        self._queue: queue.Queue[_Item | None] = queue.Queue()
        self._lock = threading.RLock()  # guards the stream and PortAudio (re)initialization
        self._device: OutputDevice | None = None
        self._stream: sd.OutputStream | None = None
        self._stream_device: OutputDevice | None = None
        self._volume = 100
        self._speed = 1.0
        self._epoch = 0
        self._playing = False
        self._last_write = 0.0
        self._error_epoch = -1
        self._closed = threading.Event()
        self._thread = threading.Thread(target=self._run, name="audio-player", daemon=True)
        self._thread.start()

    # ---- control (any thread) --------------------------------------------------------------

    @property
    def epoch(self) -> int:
        return self._epoch

    def set_device(self, device: OutputDevice | None) -> None:
        """None means the Windows default output device."""
        with self._lock:
            self._device = device
            self._close_stream()

    def set_volume(self, percent: int) -> None:
        self._volume = int(percent)

    def set_speed(self, speed: float) -> None:
        """Playback speed with the pitch kept (1.0 = as generated). Applies from the next clip."""
        self._speed = float(speed)

    def enqueue(self, audio: np.ndarray, rate: int, epoch: int | None = None) -> None:
        """Queue a clip. Clips stamped with an epoch older than the last stop() are dropped."""
        if audio.size == 0:
            return
        self._queue.put(
            _Item(np.asarray(audio, dtype=np.float32), int(rate), self._epoch if epoch is None else epoch)
        )

    def stop(self) -> None:
        """Drop everything queued and cut off what is playing."""
        self._epoch += 1
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def refresh_devices(self) -> None:
        with self._lock:
            self._close_stream()
            reinitialize_backend()

    def close(self) -> None:
        self._closed.set()
        self.stop()
        self._queue.put(None)
        self._thread.join(timeout=2)
        with self._lock:
            self._close_stream()

    # ---- playback thread -------------------------------------------------------------------

    def _run(self) -> None:
        while not self._closed.is_set():
            try:
                item = self._queue.get(timeout=0.1)
            except queue.Empty:
                self._stop_if_idle()
                continue
            if item is None or item.epoch != self._epoch:
                continue
            try:
                self._play(item)
            except Exception as exc:  # device unplugged, driver error, ...
                log.exception("Playback failed")
                with self._lock:
                    self._close_stream()
                self._report_error(item.epoch, f"출력 장치로 소리를 보내지 못했습니다: {exc}")
        self._set_playing(False)

    def _resolve_device(self) -> OutputDevice:
        if self._device is not None:
            return self._device
        devices = list_output_devices()
        device = default_output_device(devices)
        if device is None:
            raise RuntimeError("사용할 수 있는 출력 장치가 없습니다.")
        return device

    def _open_stream(self) -> sd.OutputStream:
        device = self._resolve_device()
        extra = sd.WasapiSettings(exclusive=False) if device.hostapi == "Windows WASAPI" else None
        stream = sd.OutputStream(
            device=device.index,
            samplerate=device.samplerate,
            channels=device.channels,
            dtype="float32",
            latency="high",
            extra_settings=extra,
        )
        self._stream_device = device
        log.info("Opened output stream on %s (%s, %d Hz)", device.name, device.hostapi, device.samplerate)
        return stream

    def _close_stream(self) -> None:
        stream, self._stream = self._stream, None
        self._stream_device = None
        if stream is not None:
            try:
                stream.abort()
                stream.close()
            except Exception:  # noqa: BLE001 - closing a broken stream must not raise
                log.debug("Error while closing stream", exc_info=True)

    def _play(self, item: _Item) -> None:
        with self._lock:
            if self._stream is None:
                self._stream = self._open_stream()
            stream = self._stream
            device = self._stream_device
        assert device is not None
        audio = item.audio
        speed = self._speed
        if abs(speed - 1.0) >= 0.01:
            audio = time_stretch(audio, speed, item.rate)
        data = resample(audio, item.rate, device.samplerate)
        peak = float(np.max(np.abs(data))) if data.size else 0.0
        block = max(256, int(device.samplerate * _BLOCK_SECONDS))
        self._set_playing(True)
        for start in range(0, len(data), block):
            if item.epoch != self._epoch or self._closed.is_set():
                with self._lock:
                    if stream is self._stream and stream.active:
                        stream.abort()  # discard audio already buffered in the device
                return
            chunk = data[start : start + block] * effective_gain(self._volume, peak)
            frames = (
                np.repeat(chunk[:, None], device.channels, axis=1) if device.channels > 1 else chunk[:, None]
            )
            with self._lock:
                if stream is not self._stream:
                    return  # device changed or backend refreshed mid-clip
                if not stream.active:
                    stream.start()
                stream.write(np.ascontiguousarray(frames, dtype=np.float32))
            self._last_write = time.monotonic()

    def _stop_if_idle(self) -> None:
        with self._lock:
            stream = self._stream
            if stream is None or not stream.active:
                if self._playing and self._queue.empty():
                    self._set_playing(False)
                return
            if time.monotonic() - self._last_write < _IDLE_STOP_SECONDS or not self._queue.empty():
                return
            try:
                stream.stop()  # waits until the device has played what was written
            except Exception:  # noqa: BLE001
                log.debug("Error while stopping stream", exc_info=True)
        self._set_playing(False)

    def _set_playing(self, playing: bool) -> None:
        if playing != self._playing:
            self._playing = playing
            if self._on_playing_changed is not None:
                self._on_playing_changed(playing)

    def _report_error(self, epoch: int, message: str) -> None:
        if epoch == self._error_epoch:
            return  # one message per utterance is enough
        self._error_epoch = epoch
        if self._on_error is not None:
            self._on_error(message)
