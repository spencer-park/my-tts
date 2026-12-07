"""TtsService with a fake engine and player: job order, phrase audio, Stop and voice switching.

Signals are emitted on the worker thread, so they are connected with DirectConnection to
thread-safe recorders, and every wait has a deadline.
"""

from __future__ import annotations

import dataclasses
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import Qt

from mytts.engine import ComputeDevice, EngineError, SynthesisCancelled
from mytts.phrases import PhraseCache
from mytts.service import TtsService
from mytts.text_split import split_sentences
from mytts.voices import VoiceInfo

RATE = 24000
TIMEOUT = 5.0
DIRECT = Qt.ConnectionType.DirectConnection
SOFT = "Speak softly, almost in a whisper."


def encode(text: str) -> np.ndarray:
    """Fake audio whose samples spell `text` (exact in float32 and in FLOAT WAV files)."""
    return np.array([ord(ch) for ch in text], dtype=np.float32) / 65536.0


def decode(audio: np.ndarray) -> str:
    return "".join(chr(round(float(sample) * 65536.0)) for sample in np.asarray(audio).reshape(-1))


def wait_until(predicate: Callable[[], object], what: str, timeout: float = TIMEOUT) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out waiting for {what}")
        time.sleep(0.002)


def ends_idle(calls: list) -> bool:
    return bool(calls) and calls[-1] is False


def make_voice(name: str = "내 목소리", fingerprint: str = "fp-a") -> VoiceInfo:
    return VoiceInfo(
        id=f"user:{name}",
        name=name,
        path=Path("voices") / name,
        speakers=("MyVoice",),
        model_size="1.7B",
        size_bytes=0,
        bundled=False,
        fingerprint=fingerprint,
    )


class Recorder:
    """Collects signal arguments from any thread."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._calls: list = []

    def record(self, *args) -> None:
        with self._cond:
            self._calls.append(args[0] if len(args) == 1 else args)
            self._cond.notify_all()

    @property
    def calls(self) -> list:
        with self._cond:
            return list(self._calls)

    def wait_for(self, predicate: Callable[[list], bool], timeout: float = TIMEOUT) -> list:
        with self._cond:
            if not self._cond.wait_for(lambda: predicate(self._calls), timeout):
                raise AssertionError(f"timed out; recorded so far: {self._calls!r}")
            return list(self._calls)


class FakeEngine:
    """Stands in for TtsEngine. Instant by default; tests can hold loading and generation."""

    def __init__(self) -> None:
        self.voice: VoiceInfo | None = None
        self.sample_rate = RATE
        self.last_stats: tuple[float, float] | None = None
        self.load_error: Exception | None = None
        self.load_gate = threading.Event()  # load() waits until it is set
        self.load_gate.set()
        self.permits: threading.Semaphore | None = None  # when set, each sentence takes a permit
        self.wake_on_cancel = True  # like the real engine, generation notices `cancel` right away
        self.unloads = 0
        self._released = threading.Event()
        self._lock = threading.Lock()
        self._loads: list[VoiceInfo] = []
        self._calls: list[tuple[str, str, VoiceInfo | None]] = []

    @property
    def loads(self) -> list[VoiceInfo]:
        with self._lock:
            return list(self._loads)

    @property
    def calls(self) -> list[tuple[str, str, VoiceInfo | None]]:
        """(text, instruct, voice loaded at the time) for each synthesize() call."""
        with self._lock:
            return list(self._calls)

    def texts(self) -> list[str]:
        return [text for text, _, _ in self.calls]

    def hold_sentences(self, wake_on_cancel: bool = True) -> None:
        self.wake_on_cancel = wake_on_cancel
        self.permits = threading.Semaphore(0)

    def release_sentences(self, count: int = 1000) -> None:
        assert self.permits is not None
        self.permits.release(count)

    def release_all(self) -> None:
        """Teardown: let every wait end."""
        self._released.set()
        self.load_gate.set()

    # ---- the TtsEngine interface used by the service ----------------------------------------

    def load(self, voice: VoiceInfo) -> ComputeDevice:
        with self._lock:
            self._loads.append(voice)
        self.load_gate.wait(TIMEOUT)
        if self.load_error is not None:
            raise self.load_error
        self.voice = voice
        return ComputeDevice("cpu", "CPU")

    def unload(self) -> None:
        with self._lock:
            self.unloads += 1
        self.voice = None

    def synthesize(self, text: str, cancel: threading.Event, instruct: str = ""):
        with self._lock:
            self._calls.append((text, instruct, self.voice))
        for sentence in split_sentences(text):
            self._wait_for_permit(cancel)
            if cancel.is_set():
                raise SynthesisCancelled()
            self.last_stats = (0.5, 0.25)
            yield encode(f"{instruct}|{sentence}" if instruct else sentence)

    def _wait_for_permit(self, cancel: threading.Event) -> None:
        permits = self.permits
        if permits is None:
            return
        deadline = time.monotonic() + TIMEOUT
        while not permits.acquire(timeout=0.002):
            if self._released.is_set() or (self.wake_on_cancel and cancel.is_set()):
                return
            if time.monotonic() > deadline:
                return  # never hang the worker if a test forgot to release


class FakePlayer:
    """Records queued clips as (decoded text, rate, epoch passed in). stop() starts a new epoch."""

    def __init__(self) -> None:
        self.epoch = 0
        self.on_stop: Callable[[], object] | None = None
        self._cond = threading.Condition()
        self._items: list[tuple[str, int, int | None]] = []

    def enqueue(self, audio: np.ndarray, rate: int, epoch: int | None = None) -> None:
        with self._cond:
            self._items.append((decode(audio), int(rate), epoch))
            self._cond.notify_all()

    def stop(self) -> None:
        self.epoch += 1
        if self.on_stop is not None:
            self.on_stop()

    @property
    def items(self) -> list[tuple[str, int, int | None]]:
        with self._cond:
            return list(self._items)

    def texts(self) -> list[str]:
        return [text for text, _, _ in self.items]

    def wait_for_count(self, count: int, timeout: float = TIMEOUT) -> list[str]:
        with self._cond:
            if not self._cond.wait_for(lambda: len(self._items) >= count, timeout):
                raise AssertionError(f"timed out; played so far: {self._items!r}")
        return self.texts()


class ObservedCache(PhraseCache):
    """The real PhraseCache, also noting which texts the worker thread looked up."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.worker_lookups = Recorder()

    def has(self, voice_fingerprint: str, text: str, style: str = "") -> bool:
        if threading.current_thread() is not threading.main_thread():
            self.worker_lookups.record(text)
        return super().has(voice_fingerprint, text, style)


@pytest.fixture
def h(qcore_app, tmp_path):
    fake_engine = FakeEngine()
    player = FakePlayer()
    cache = ObservedCache(tmp_path / "cache")
    service = TtsService(fake_engine, player, cache)
    recorders = {
        name: Recorder() for name in ("state_changed", "busy_changed", "error", "phrase_cached", "stats")
    }
    for name, recorder in recorders.items():
        getattr(service, name).connect(recorder.record, DIRECT)
    yield SimpleNamespace(
        service=service,
        engine=fake_engine,
        player=player,
        cache=cache,
        states=recorders["state_changed"],
        busy=recorders["busy_changed"],
        errors=recorders["error"],
        cached=recorders["phrase_cached"],
        stats=recorders["stats"],
    )
    fake_engine.release_all()
    service.shutdown()


def load_ready(h, voice: VoiceInfo) -> None:
    before = len(h.states.calls)
    h.service.load_voice(voice)
    calls = h.states.wait_for(lambda c: len(c) >= before + 2)
    assert calls[before:] == [("loading", voice.name), ("ready", "CPU")]


# ---- loading -------------------------------------------------------------------------------


def test_loading_reports_loading_then_ready(h):
    voice = make_voice()
    h.engine.load_gate.clear()

    h.service.load_voice(voice)

    assert h.service.target_voice is voice
    assert h.states.calls == [("loading", voice.name)]
    h.engine.load_gate.set()
    assert h.states.wait_for(lambda c: len(c) >= 2) == [("loading", voice.name), ("ready", "CPU")]
    assert h.engine.loads == [voice]


def test_loading_is_announced_before_a_fast_load_reports_ready(h):
    # Hold the GUI thread inside load_voice() until the worker has finished loading.
    h.player.on_stop = lambda: h.states.wait_for(lambda c: ("ready", "CPU") in c, timeout=2.0)
    voice = make_voice()
    h.service.load_voice(voice)
    assert h.states.wait_for(lambda c: len(c) >= 2) == [("loading", voice.name), ("ready", "CPU")]


def test_a_newer_voice_supersedes_loads_still_pending(h):
    first, second, third = make_voice("A", "fa"), make_voice("B", "fb"), make_voice("C", "fc")
    h.engine.load_gate.clear()
    h.service.load_voice(first)
    wait_until(lambda: h.engine.loads == [first], "the first load to start")

    h.service.load_voice(second)
    h.service.load_voice(third)
    h.engine.load_gate.set()

    h.states.wait_for(lambda c: ("ready", "CPU") in c)
    assert h.states.calls == [("loading", "A"), ("loading", "B"), ("loading", "C"), ("ready", "CPU")]
    assert h.engine.loads == [first, third]
    assert h.engine.voice is third


def test_unloading_reports_no_voice(h):
    load_ready(h, make_voice())
    h.service.load_voice(None)
    assert h.states.calls[-1] == ("no_voice", "")
    assert h.service.target_voice is None
    wait_until(lambda: h.engine.unloads == 1, "the engine to unload")
    assert h.service.speak("목소리가 없으면 말할 수 없어요.") is False


@pytest.mark.parametrize(
    ("failure", "message"),
    [
        (EngineError("음성 폴더를 불러오지 못했습니다: 테스트"), "음성 폴더를 불러오지 못했습니다: 테스트"),
        (RuntimeError("디스크 오류"), "음성을 불러오지 못했습니다: 디스크 오류"),
    ],
)
def test_a_failed_load_is_reported_once(h, failure, message):
    voice = make_voice()
    h.engine.load_error = failure
    h.engine.load_gate.clear()
    h.service.load_voice(voice)
    h.service.precache([("p1", "첫 번째 문장입니다.", ""), ("p2", "두 번째 문장입니다.", SOFT)])
    h.engine.load_gate.set()

    assert h.states.wait_for(lambda c: len(c) >= 2) == [("loading", voice.name), ("error", message)]

    # Phrase jobs run in order, so once the worker looks at a later one, p1 and p2 are done.
    h.service.precache([("p3", "세 번째 문장입니다.", "")])
    h.cache.worker_lookups.wait_for(lambda texts: "세 번째 문장입니다." in texts)
    assert h.errors.calls == []
    assert h.engine.calls == []
    assert h.cached.calls == []

    # Typed speech, however, says why it cannot be spoken.
    assert h.service.speak("들리시나요?")
    [error] = h.errors.wait_for(lambda c: len(c) >= 1)
    assert "음성이 준비되지 않아" in error
    h.busy.wait_for(ends_idle)
    assert not h.service.busy


def test_refresh_target_takes_new_details_of_the_loaded_voice_only(h):
    h.service.refresh_target(make_voice())  # nothing loaded: ignored
    assert h.service.target_voice is None

    voice = make_voice("옛 이름", "fp-a")
    load_ready(h, voice)
    renamed = dataclasses.replace(voice, name="새 이름")
    h.service.refresh_target(renamed)
    assert h.service.target_voice is renamed

    # Another voice, or the same folder with new weights, needs load_voice() instead.
    h.service.refresh_target(make_voice("다른 목소리", "fp-a"))
    h.service.refresh_target(dataclasses.replace(voice, fingerprint="fp-new"))
    assert h.service.target_voice is renamed

    # Nothing was loaded again, and speech keeps working with the refreshed details.
    assert h.service.speak("이름만 바뀌었어요.")
    assert h.player.wait_for_count(1) == ["이름만 바뀌었어요."]
    assert h.engine.loads == [voice]
    assert h.states.calls == [("loading", "옛 이름"), ("ready", "CPU")]
    assert h.errors.calls == []


# ---- speech --------------------------------------------------------------------------------


def test_speak_needs_a_voice_and_some_text(h):
    assert h.service.speak("목소리가 아직 없어요.") is False
    load_ready(h, make_voice())
    assert h.service.speak("   \n ") is False
    assert h.busy.calls == []
    assert h.player.items == []


def test_speech_requested_while_loading_plays_after_the_load(h):
    voice = make_voice()
    h.engine.load_gate.clear()
    h.service.load_voice(voice)
    wait_until(lambda: h.engine.loads == [voice], "loading to start")

    assert h.service.speak("모델이 준비되면 말할게요.") is True
    assert h.busy.calls == [True]
    assert h.service.busy
    assert h.engine.calls == []
    assert h.player.items == []

    h.engine.load_gate.set()

    assert h.player.wait_for_count(1) == ["모델이 준비되면 말할게요."]
    assert h.engine.calls == [("모델이 준비되면 말할게요.", "", voice)]
    assert h.states.calls == [("loading", voice.name), ("ready", "CPU")]
    assert h.busy.wait_for(ends_idle) == [True, False]
    assert not h.service.busy


def test_speech_with_cache_stores_the_audio_and_reports_the_phrase(h):
    voice = make_voice()
    load_ready(h, voice)
    text = "첫 번째 문장입니다. 두 번째 문장입니다."

    assert h.service.speak(text, phrase_id="p1", cache=True)

    assert h.cached.wait_for(lambda c: len(c) >= 1) == ["p1"]
    assert h.player.texts() == ["첫 번째 문장입니다.", "두 번째 문장입니다."]  # streamed per sentence
    audio, rate = h.cache.load(voice.fingerprint, text)
    assert (decode(audio), rate) == ("첫 번째 문장입니다.두 번째 문장입니다.", RATE)
    assert h.stats.wait_for(lambda c: len(c) >= 1) == [(1.0, 0.5)]


def test_a_cached_phrase_plays_at_once_when_nothing_is_waiting(h):
    voice = make_voice()
    load_ready(h, voice)
    h.cache.store(voice.fingerprint, "자주 쓰는 말이에요", encode("저장된 소리"), 22050)

    assert h.service.speak("  자주 쓰는 말이에요 ", phrase_id="p1", cache=True)

    assert h.player.items == [("저장된 소리", 22050, None)]  # queued before speak() returned
    assert h.engine.calls == []
    assert h.busy.calls == []
    assert not h.service.busy
    assert h.cached.calls == []


def test_a_cached_phrase_plays_at_once_even_while_the_voice_loads(h):
    voice = make_voice()
    h.cache.store(voice.fingerprint, "자주 쓰는 말이에요", encode("저장된 소리"), RATE)
    h.engine.load_gate.clear()
    h.service.load_voice(voice)

    assert h.service.speak("자주 쓰는 말이에요", cache=True)

    assert h.player.texts() == ["저장된 소리"]
    assert h.engine.calls == []


def test_a_cached_phrase_waits_for_speech_requested_before_it(h):
    voice = make_voice()
    load_ready(h, voice)
    h.cache.store(voice.fingerprint, "자주 쓰는 말이에요", encode("저장된 소리"), RATE)
    h.engine.hold_sentences()

    assert h.service.speak("먼저 요청한 문장이에요.")
    assert h.service.speak("자주 쓰는 말이에요", phrase_id="p1", cache=True)
    assert h.player.items == []  # the stored clip does not jump the queue

    h.engine.release_sentences()

    assert h.player.wait_for_count(2) == ["먼저 요청한 문장이에요.", "저장된 소리"]
    h.busy.wait_for(ends_idle)
    assert h.engine.texts() == ["먼저 요청한 문장이에요."]  # the stored audio was reused
    assert h.cached.calls == []


def test_style_is_passed_as_instruct_and_cached_separately(h):
    voice = make_voice()
    load_ready(h, voice)
    text = "오늘 정말 즐거웠어요."

    assert h.service.speak(text, style=f"  {SOFT}  ", phrase_id="soft", cache=True)
    assert h.cached.wait_for(lambda c: len(c) >= 1) == ["soft"]
    assert h.service.speak(text, phrase_id="plain", cache=True)
    assert h.cached.wait_for(lambda c: len(c) >= 2) == ["soft", "plain"]

    assert [(spoken, instruct) for spoken, instruct, _ in h.engine.calls] == [(text, SOFT), (text, "")]
    assert decode(h.cache.load(voice.fingerprint, text, SOFT)[0]) == f"{SOFT}|{text}"
    assert decode(h.cache.load(voice.fingerprint, text)[0]) == text

    wait_until(lambda: not h.service.busy, "speech to finish")
    count = len(h.player.items)
    assert h.service.speak(text, style=SOFT, cache=True)  # stored now, so it plays at once
    assert h.player.texts()[count:] == [f"{SOFT}|{text}"]
    assert len(h.engine.calls) == 2


def test_stop_cancels_queued_and_running_speech(h):
    load_ready(h, make_voice())
    epoch = h.player.epoch
    # The worker only notices Stop when the test lets it, which keeps the signal order fixed.
    h.engine.hold_sentences(wake_on_cancel=False)
    assert h.service.speak("첫 번째 문장입니다. 두 번째 문장입니다.")
    assert h.service.speak("기다리던 다른 문장입니다.")
    h.engine.release_sentences(1)
    h.player.wait_for_count(1)  # the first sentence is out; the second is being generated

    h.service.stop()
    assert h.player.epoch == epoch + 1
    h.engine.release_sentences()

    assert h.busy.wait_for(ends_idle) == [True, True, True, False]
    assert not h.service.busy
    # Only the first sentence reached the player, stamped with the epoch stop() ended.
    assert h.player.items == [("첫 번째 문장입니다.", RATE, epoch)]

    # The queued request never runs; speech requested after Stop plays in the new epoch.
    assert h.service.speak("새로운 문장을 말합니다.")
    h.player.wait_for_count(2)
    assert h.player.items[-1] == ("새로운 문장을 말합니다.", RATE, epoch + 1)
    assert h.engine.texts() == ["첫 번째 문장입니다. 두 번째 문장입니다.", "새로운 문장을 말합니다."]
    assert h.errors.calls == []


# ---- phrase pre-generation -----------------------------------------------------------------


def test_precache_generates_missing_phrases_without_playing_them(h):
    voice = make_voice()
    load_ready(h, voice)
    h.cache.store(voice.fingerprint, "이미 저장된 문장입니다.", encode("저장됨"), RATE)

    h.service.precache(
        [
            ("p1", "이미 저장된 문장입니다.", ""),
            ("p2", "  새로 만들 문장입니다. ", ""),
            ("p3", "새로 만들 문장입니다.", ""),  # same text and style as p2
            ("p4", "새로 만들 문장입니다.", SOFT),  # another style is another entry
            ("p5", "   ", ""),
        ]
    )

    h.cached.wait_for(lambda c: {"p2", "p4"} <= set(c))
    assert [(text, instruct) for text, instruct, _ in h.engine.calls] == [
        ("새로 만들 문장입니다.", ""),
        ("새로 만들 문장입니다.", SOFT),
    ]
    assert decode(h.cache.load(voice.fingerprint, "새로 만들 문장입니다.")[0]) == "새로 만들 문장입니다."
    assert (
        decode(h.cache.load(voice.fingerprint, "새로 만들 문장입니다.", SOFT)[0])
        == f"{SOFT}|새로 만들 문장입니다."
    )
    assert decode(h.cache.load(voice.fingerprint, "이미 저장된 문장입니다.")[0]) == "저장됨"
    assert h.player.items == []
    assert h.busy.calls == []


def test_speech_interrupts_precache_which_finishes_afterwards(h):
    voice = make_voice()
    load_ready(h, voice)
    h.engine.hold_sentences()
    h.service.precache([("p1", "미리 만들어 둘 문장입니다.", "")])
    wait_until(lambda: h.engine.texts() == ["미리 만들어 둘 문장입니다."], "pre-generation to start")

    assert h.service.speak("지금 바로 말할 문장입니다.")
    h.engine.release_sentences()

    assert h.cached.wait_for(lambda c: len(c) >= 1) == ["p1"]
    assert h.engine.texts() == [
        "미리 만들어 둘 문장입니다.",
        "지금 바로 말할 문장입니다.",
        "미리 만들어 둘 문장입니다.",
    ]
    assert h.player.texts() == ["지금 바로 말할 문장입니다."]
    assert (
        decode(h.cache.load(voice.fingerprint, "미리 만들어 둘 문장입니다.")[0])
        == "미리 만들어 둘 문장입니다."
    )
    assert h.errors.calls == []


# ---- switching voices ----------------------------------------------------------------------


def test_switching_voices_drops_the_old_voices_work(h):
    first, second = make_voice("첫 목소리", "fp-a"), make_voice("둘째 목소리", "fp-b")
    load_ready(h, first)
    h.engine.hold_sentences(wake_on_cancel=False)
    assert h.service.speak("첫 목소리로 말하는 중이에요.")
    wait_until(lambda: len(h.engine.calls) == 1, "speech to start")
    assert h.service.speak("첫 목소리로 기다리던 문장이에요.")
    h.service.precache([("pa", "첫 목소리용 자주 쓰는 말이에요.", "")])
    epoch = h.player.epoch

    h.service.load_voice(second)
    assert h.service.target_voice is second
    assert h.player.epoch == epoch + 1  # whatever was playing is cut off
    h.engine.release_sentences()

    h.states.wait_for(lambda c: len(c) >= 4)
    assert h.states.calls == [
        ("loading", first.name),
        ("ready", "CPU"),
        ("loading", second.name),
        ("ready", "CPU"),
    ]
    h.busy.wait_for(ends_idle)

    # New work for the second voice runs; the first voice's queued work never does.
    assert h.service.speak("둘째 목소리로 말해요.")
    h.service.precache([("pb", "둘째 목소리용 자주 쓰는 말이에요.", "")])
    assert h.cached.wait_for(lambda c: len(c) >= 1) == ["pb"]
    assert [(text, used) for text, _, used in h.engine.calls] == [
        ("첫 목소리로 말하는 중이에요.", first),
        ("둘째 목소리로 말해요.", second),
        ("둘째 목소리용 자주 쓰는 말이에요.", second),
    ]
    assert h.player.texts() == ["둘째 목소리로 말해요."]
    assert not h.cache.has(first.fingerprint, "첫 목소리용 자주 쓰는 말이에요.")
    assert h.engine.loads == [first, second]
    assert h.errors.calls == []
    assert not h.service.busy


# ---- tasks and shutdown --------------------------------------------------------------------


def test_submitted_tasks_run_on_the_worker_after_earlier_loads(h):
    voice = make_voice()
    seen: dict[str, object] = {}
    done = threading.Event()

    def task() -> None:
        seen["thread"] = threading.current_thread()
        seen["voice"] = h.engine.voice
        done.set()

    h.engine.load_gate.clear()
    h.service.load_voice(voice)
    h.service.submit(task)
    wait_until(lambda: h.engine.loads == [voice], "loading to start")
    assert not done.is_set()

    h.engine.load_gate.set()

    assert done.wait(TIMEOUT)
    assert seen["thread"] is not threading.main_thread()
    assert seen["thread"].name == "tts-worker"
    assert seen["voice"] is voice


def test_a_failing_task_is_reported_and_the_worker_keeps_going(h):
    def broken() -> None:
        raise OSError("파일이 사용 중입니다")

    done = threading.Event()
    h.service.submit(broken)
    h.service.submit(done.set)

    assert done.wait(TIMEOUT)
    assert h.errors.wait_for(lambda c: len(c) >= 1) == ["처리 중 오류가 났습니다: 파일이 사용 중입니다"]


def test_shutdown_returns_promptly_while_speech_is_generating(h):
    workers: list[threading.Thread] = []
    h.service.submit(lambda: workers.append(threading.current_thread()))
    wait_until(lambda: workers, "the worker to run a task")
    load_ready(h, make_voice())
    h.engine.hold_sentences()
    assert h.service.speak("아주 오래 걸리는 문장입니다.")
    wait_until(lambda: len(h.engine.calls) == 1, "generation to start")

    started = time.monotonic()
    h.service.shutdown()

    assert time.monotonic() - started < 2.0
    assert not workers[0].is_alive()
    assert h.player.items == []
