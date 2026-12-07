"""Runs model work on one background thread and feeds generated audio to the player.

Job order: voice loading first, then speech requests in the order they were made, then
pre-generation of phrase audio. A speech request interrupts phrase pre-generation, which is
re-queued afterwards.
"""

from __future__ import annotations

import itertools
import logging
import queue
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

import numpy as np
from PySide6.QtCore import QObject, Signal

from .audio_output import Player
from .engine import EngineError, SynthesisCancelled, TtsEngine
from .phrases import PhraseCache
from .styles import normalize_instruct
from .voices import VoiceInfo

log = logging.getLogger(__name__)

_PRIORITY = {"quit": -1, "load": 0, "unload": 0, "task": 0, "speak": 1, "precache": 2}


@dataclass(order=True)
class _Job:
    priority: int
    seq: int
    kind: str = field(compare=False)
    generation: int = field(compare=False)
    voice: VoiceInfo | None = field(default=None, compare=False)
    text: str = field(default="", compare=False)
    style: str = field(default="", compare=False)
    phrase_id: str | None = field(default=None, compare=False)
    # (voice fingerprint, text, style) when the result is kept as phrase audio
    cache_key: tuple[str, str, str] | None = field(default=None, compare=False)
    epoch: int = field(default=0, compare=False)
    task: Callable[[], None] | None = field(default=None, compare=False)
    cancel: threading.Event = field(default_factory=threading.Event, compare=False)


class TtsService(QObject):
    # "no_voice" | "loading" | "ready" | "error", plus a detail string for display
    state_changed = Signal(str, str)
    # True while speech requests are queued or being generated
    busy_changed = Signal(bool)
    error = Signal(str)
    phrase_cached = Signal(str)
    # audio seconds, generation seconds of the last finished request
    stats = Signal(float, float)

    def __init__(self, engine: TtsEngine, player: Player, cache: PhraseCache) -> None:
        super().__init__()
        self._engine = engine
        self._player = player
        self._cache = cache
        self._queue: queue.PriorityQueue[_Job] = queue.PriorityQueue()
        self._seq = itertools.count()
        self._lock = threading.Lock()
        self._queued: list[_Job] = []
        self._current: _Job | None = None
        self._generation = 0
        self._target_voice: VoiceInfo | None = None
        self._pending_speech = 0
        self._precache_keys: set[tuple[str, str]] = set()
        self._thread = threading.Thread(target=self._run, name="tts-worker", daemon=True)
        self._thread.start()

    # ---- requests (GUI thread) -------------------------------------------------------------

    @property
    def target_voice(self) -> VoiceInfo | None:
        return self._target_voice

    @property
    def busy(self) -> bool:
        """Speech is queued or being generated."""
        with self._lock:
            return self._pending_speech > 0

    def refresh_target(self, voice: VoiceInfo) -> None:
        """Take new details of the voice in use (such as a new name) without loading it again."""
        with self._lock:
            current = self._target_voice
            if current is not None and current.id == voice.id and current.fingerprint == voice.fingerprint:
                self._target_voice = voice

    def load_voice(self, voice: VoiceInfo | None) -> None:
        """Switch to `voice` (None unloads). Drops queued work that belonged to the old voice."""
        with self._lock:
            self._generation += 1
            self._target_voice = voice
            # Earlier loads are superseded; speech and phrase work were meant for the old voice.
            dropped_speech = self._cancel_queued(
                lambda job: job.kind in ("load", "unload", "speak", "precache")
            )
            if self._current is not None and self._current.kind in ("speak", "precache"):
                self._current.cancel.set()
            self._precache_keys.clear()
        # Announced before the job is queued, so it always reaches listeners before the result.
        self.state_changed.emit("loading" if voice else "no_voice", voice.name if voice else "")
        with self._lock:
            self._put(_Job(0, 0, "load" if voice else "unload", self._generation, voice=voice))
        self._player.stop()
        self._speech_dropped(dropped_speech)

    def speak(self, text: str, *, style: str = "", phrase_id: str | None = None, cache: bool = False) -> bool:
        """Queue `text` for speech in the given speaking style.

        With cache=True, stored audio for the text is reused, and newly generated audio is
        stored. Stored audio plays at once when nothing else is waiting to be spoken, even while
        the model is still loading; otherwise it waits its turn so the order stays as requested.
        """
        voice = self._target_voice
        text = text.strip()
        style = normalize_instruct(style)
        if voice is None or not text:
            return False
        with self._lock:
            idle = self._pending_speech == 0
        if cache and idle:
            cached = self._cache.load(voice.fingerprint, text, style)
            if cached is not None:
                audio, rate = cached
                self._player.enqueue(audio, rate)
                return True
        with self._lock:
            self._pending_speech += 1
        # Announced before the job is queued, so it always arrives before the "done" update.
        self.busy_changed.emit(True)
        with self._lock:
            job = _Job(
                0,
                0,
                "speak",
                self._generation,
                text=text,
                style=style,
                phrase_id=phrase_id,
                cache_key=(voice.fingerprint, text, style) if cache else None,
                epoch=self._player.epoch,
            )
            self._put(job)
            if self._current is not None and self._current.kind == "precache":
                self._current.cancel.set()  # speech first; the phrase is re-queued
        return True

    def precache(self, items: Iterable[tuple[str, str, str]]) -> None:
        """Generate audio for (phrase_id, text, style) entries that are not cached yet."""
        voice = self._target_voice
        if voice is None:
            return
        with self._lock:
            for phrase_id, raw_text, raw_style in items:
                text = raw_text.strip()
                style = normalize_instruct(raw_style)
                key = (text, style)
                if not text or key in self._precache_keys or self._cache.has(voice.fingerprint, text, style):
                    continue
                self._precache_keys.add(key)
                self._put(
                    _Job(
                        0,
                        0,
                        "precache",
                        self._generation,
                        text=text,
                        style=style,
                        phrase_id=phrase_id,
                        cache_key=(voice.fingerprint, text, style),
                    )
                )

    def submit(self, task: Callable[[], None]) -> None:
        """Run `task` on the worker thread.

        It runs after loads, unloads and tasks queued before it, but ahead of queued speech and
        phrase pre-generation.
        """
        with self._lock:
            self._put(_Job(0, 0, "task", self._generation, task=task))

    def stop(self) -> None:
        """Cancel speech that is queued or being generated, and silence the player."""
        with self._lock:
            dropped = self._cancel_queued(lambda job: job.kind == "speak")
            if self._current is not None and self._current.kind == "speak":
                self._current.cancel.set()
        self._player.stop()
        self._speech_dropped(dropped)

    def shutdown(self) -> None:
        with self._lock:
            self._cancel_queued(lambda job: True)
            if self._current is not None:
                self._current.cancel.set()
            self._queue.put(_Job(_PRIORITY["quit"], next(self._seq), "quit", self._generation))
        self._thread.join(timeout=5)

    # ---- internals -------------------------------------------------------------------------

    def _put(self, job: _Job) -> None:
        """Queue a job (caller holds the lock). Priority and order are assigned here."""
        job.priority = _PRIORITY[job.kind]
        job.seq = next(self._seq)
        self._queued.append(job)
        self._queue.put(job)

    def _cancel_queued(self, predicate: Callable[[_Job], bool]) -> int:
        """Cancel matching queued jobs (caller holds the lock). Returns how many were speech."""
        speech = 0
        keep: list[_Job] = []
        for job in self._queued:
            if predicate(job):
                job.cancel.set()
                if job.kind == "speak":
                    speech += 1
                if job.kind == "precache":
                    self._precache_keys.discard((job.text, job.style))
            else:
                keep.append(job)
        self._queued = keep
        return speech

    def _speech_dropped(self, count: int) -> None:
        if count <= 0:
            return
        with self._lock:
            self._pending_speech = max(0, self._pending_speech - count)
            busy = self._pending_speech > 0
        self.busy_changed.emit(busy)

    def _run(self) -> None:
        while True:
            job = self._queue.get()
            if job.kind == "quit":
                return
            with self._lock:
                if job in self._queued:
                    self._queued.remove(job)
                if job.cancel.is_set():
                    continue  # speech counters were adjusted when it was cancelled
                self._current = job
            requeued = False
            try:
                self._execute(job)
            except SynthesisCancelled:
                log.info("%s job cancelled", job.kind)
                if job.kind == "precache":
                    requeued = self._requeue_precache(job)
            except EngineError as exc:
                self.error.emit(str(exc))
            except Exception as exc:  # noqa: BLE001 - report and keep the worker alive
                log.exception("%s job failed", job.kind)
                if job.kind == "precache":
                    self.error.emit(f"자주 쓰는 문장 음성을 미리 만들지 못했습니다: {exc}")
                else:
                    self.error.emit(f"처리 중 오류가 났습니다: {exc}")
            finally:
                with self._lock:
                    self._current = None
                    if job.kind == "precache" and not requeued:
                        self._precache_keys.discard((job.text, job.style))
                if job.kind == "speak":
                    self._finish_speech()

    def _finish_speech(self) -> None:
        # A running job is never counted by _cancel_queued, so it is always released here.
        with self._lock:
            self._pending_speech = max(0, self._pending_speech - 1)
            busy = self._pending_speech > 0
        self.busy_changed.emit(busy)

    def _requeue_precache(self, job: _Job) -> bool:
        with self._lock:
            if job.generation != self._generation or job.cache_key is None:
                return False
            self._precache_keys.add((job.text, job.style))
            self._put(
                _Job(
                    0,
                    0,
                    "precache",
                    job.generation,
                    text=job.text,
                    style=job.style,
                    phrase_id=job.phrase_id,
                    cache_key=job.cache_key,
                )
            )
            return True

    def _execute(self, job: _Job) -> None:
        if job.kind == "load":
            self._do_load(job)
        elif job.kind == "unload":
            self._engine.unload()
        elif job.kind == "task":
            assert job.task is not None
            job.task()
        elif job.kind == "speak":
            self._do_speak(job)
        elif job.kind == "precache":
            self._do_precache(job)

    def _is_current_generation(self, job: _Job) -> bool:
        with self._lock:
            return job.generation == self._generation

    def _do_load(self, job: _Job) -> None:
        assert job.voice is not None
        try:
            device = self._engine.load(job.voice)
        except Exception as exc:  # noqa: BLE001 - any failure leaves the voice unusable
            if not isinstance(exc, EngineError):
                log.exception("Loading %s failed", job.voice.path)
            message = str(exc) if isinstance(exc, EngineError) else f"음성을 불러오지 못했습니다: {exc}"
            if self._is_current_generation(job):
                self.state_changed.emit("error", message)
            return
        if self._is_current_generation(job):
            self.state_changed.emit("ready", device.description)

    def _voice_loaded(self) -> bool:
        target = self._target_voice
        loaded = self._engine.voice
        return target is not None and loaded is not None and loaded.id == target.id

    def _do_speak(self, job: _Job) -> None:
        if job.cache_key is not None:
            cached = self._cache.load(*job.cache_key)
            if cached is not None:
                audio, rate = cached
                self._player.enqueue(audio, rate, epoch=job.epoch)
                return
        if not self._voice_loaded():
            raise EngineError("음성이 준비되지 않아 말할 수 없습니다. 음성 상태를 확인해 주세요.")
        rate = self._engine.sample_rate
        parts: list[np.ndarray] = []
        audio_seconds = 0.0
        generation_seconds = 0.0
        for audio in self._engine.synthesize(job.text, job.cancel, instruct=job.style):
            if job.cancel.is_set():
                raise SynthesisCancelled()
            self._player.enqueue(audio, rate, epoch=job.epoch)
            if self._engine.last_stats is not None:
                audio_seconds += self._engine.last_stats[0]
                generation_seconds += self._engine.last_stats[1]
            if job.cache_key is not None:
                parts.append(audio)
        if job.cache_key is not None and parts and self._is_current_generation(job):
            fingerprint, text, style = job.cache_key
            self._cache.store(fingerprint, text, np.concatenate(parts), rate, style)
            if job.phrase_id:
                self.phrase_cached.emit(job.phrase_id)
        if audio_seconds > 0:
            self.stats.emit(audio_seconds, generation_seconds)

    def _do_precache(self, job: _Job) -> None:
        assert job.cache_key is not None
        fingerprint, text, style = job.cache_key
        if not self._is_current_generation(job) or self._cache.has(fingerprint, text, style):
            return
        if not self._voice_loaded():
            return  # the voice failed to load; that was already reported once
        parts = list(self._engine.synthesize(text, job.cancel, instruct=style))
        if job.cancel.is_set():
            raise SynthesisCancelled()
        if parts and self._is_current_generation(job):
            self._cache.store(fingerprint, text, np.concatenate(parts), self._engine.sample_rate, style)
            if job.phrase_id:
                self.phrase_cached.emit(job.phrase_id)
