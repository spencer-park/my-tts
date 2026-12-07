"""Qwen3-TTS inference for one loaded voice folder.

Only used from the TTS worker thread. torch and qwen_tts are imported lazily so the window
appears before the (slow) model stack is loaded.
"""

from __future__ import annotations

import gc
import logging
import os
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

from .text_split import split_sentences
from .voices import VoiceInfo

log = logging.getLogger(__name__)

# Pause inserted between sentences of one utterance.
SENTENCE_GAP_SECONDS = 0.18
# Short silence before the first sentence so a freshly started output stream does not clip it.
LEAD_IN_SECONDS = 0.05
# The talker emits 12.5 codec frames per second of audio. The per-sentence frame budget guards
# against a model that never emits its end token (it would otherwise run for minutes on CPU).
_FRAMES_PER_SECOND = 12.5
_MAX_AUDIO_SECONDS_PER_CHAR = 0.45
_MIN_AUDIO_SECONDS = 6.0
_MAX_NEW_TOKENS = 2048
# The official fine-tuning script trains with the language-less ("Auto") codec prefix.
LANGUAGE = "Auto"


class EngineError(Exception):
    """A failure the user should see. The message is Korean, ready for display."""


class SynthesisCancelled(Exception):
    """Generation was stopped by the user."""


@dataclass(frozen=True)
class ComputeDevice:
    kind: str  # "cuda" or "cpu"
    description: str


def configure_offline_mode() -> None:
    """Voice folders are local; never let Hugging Face libraries reach the network."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def max_new_tokens_for(sentence: str) -> int:
    seconds = max(_MIN_AUDIO_SECONDS, len(sentence) * _MAX_AUDIO_SECONDS_PER_CHAR + 2.0)
    return int(min(_MAX_NEW_TOKENS, seconds * _FRAMES_PER_SECOND))


def trim_silence(audio: np.ndarray, rate: int, keep_seconds: float = 0.06) -> np.ndarray:
    """Cut leading/trailing near-silence (below 1% of the peak), keeping a short margin."""
    if audio.size == 0:
        return audio
    peak = float(np.max(np.abs(audio)))
    if peak <= 0:
        return audio
    loud = np.flatnonzero(np.abs(audio) > peak * 0.01)
    if loud.size == 0:
        return audio
    keep = int(rate * keep_seconds)
    start = max(0, int(loud[0]) - keep)
    end = min(audio.size, int(loud[-1]) + keep + 1)
    return audio[start:end]


def describe_load_error(exc: BaseException) -> str:
    """Why a voice folder failed to load, in plain words, with the technical detail at the end."""
    detail = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
    text = str(exc).lower()
    if (
        type(exc).__name__ == "SafetensorError"
        or "deserializ" in text
        or "header too" in text
        or "incomplete metadata" in text
    ):
        reason = "모델 파일이 손상됐거나 덜 복사됐어요. 학습 결과 폴더를 다시 받아서 넣어 주세요."
    elif isinstance(exc, MemoryError) or "not enough memory" in text or "out of memory" in text:
        reason = "메모리가 부족해요. 다른 프로그램을 닫고 '다시 불러오기'를 눌러 주세요."
    else:
        reason = "음성 폴더를 불러오지 못했어요."
    return f"{reason} ({detail})"


class TtsEngine:
    def __init__(self) -> None:
        self._tts = None
        self._voice: VoiceInfo | None = None
        self._speaker = ""
        self._sample_rate = 24000
        self._device: ComputeDevice | None = None
        self._cancel: threading.Event | None = None
        self.last_stats: tuple[float, float] | None = None  # (audio seconds, generation seconds)

    @property
    def voice(self) -> VoiceInfo | None:
        return self._voice

    @property
    def device(self) -> ComputeDevice | None:
        return self._device

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    # ---- loading ---------------------------------------------------------------------------

    def load(self, voice: VoiceInfo) -> ComputeDevice:
        self.unload()
        configure_offline_mode()
        try:
            import torch
            from qwen_tts import Qwen3TTSModel
        except Exception as exc:  # broken install / missing DLL
            log.exception("Could not import the TTS stack")
            raise EngineError(f"TTS 엔진을 불러오지 못했습니다: {exc}") from exc

        use_cuda = torch.cuda.is_available() and os.environ.get("MYTTS_FORCE_CPU") != "1"
        started = time.perf_counter()
        tts = None
        device: ComputeDevice | None = None
        if use_cuda:
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
            try:
                tts = self._from_pretrained(Qwen3TTSModel, voice, dtype=dtype, device_map="cuda:0")
                device = ComputeDevice("cuda", f"GPU · {torch.cuda.get_device_name(0)}")
            except torch.cuda.OutOfMemoryError:
                log.warning("Not enough GPU memory for %s; falling back to CPU", voice.path)
                tts = None
                gc.collect()
                torch.cuda.empty_cache()
        if tts is None:
            tts = self._from_pretrained(Qwen3TTSModel, voice, dtype=torch.float32, device_map=None)
            device = ComputeDevice("cpu", f"CPU · {torch.get_num_threads()}스레드")
        assert device is not None
        tts.model.eval()

        _normalize_speaker_keys(tts.model.config.talker_config)
        speaker = voice.speaker.lower()
        if speaker not in tts.model.config.talker_config.spk_id:
            raise EngineError(f"음성 폴더에 화자 '{voice.speaker}' 정보가 없습니다.")
        self._install_cancel_hook(tts)

        self._tts = tts
        self._voice = voice
        self._speaker = speaker
        self._device = device
        self._sample_rate = int(tts.model.speech_tokenizer.get_output_sample_rate())
        log.info("Loaded %s on %s in %.1fs", voice.path, device.description, time.perf_counter() - started)

        # Warm up kernels and surface incompatibilities now rather than on the first real request.
        try:
            self._generate("안녕하세요.", threading.Event(), max_new_tokens=8)
        except Exception as exc:
            log.exception("Warm-up generation failed")
            self.unload()
            raise EngineError(f"음성을 불러왔지만 시험 생성에 실패했습니다: {exc}") from exc
        return device

    @staticmethod
    def _from_pretrained(model_cls, voice: VoiceInfo, dtype, device_map):
        kwargs = {"dtype": dtype, "low_cpu_mem_usage": True, "attn_implementation": "sdpa"}
        if device_map is not None:
            kwargs["device_map"] = device_map
        try:
            return model_cls.from_pretrained(str(voice.path), **kwargs)
        except Exception as exc:
            if type(exc).__name__ == "OutOfMemoryError":
                raise
            log.exception("Loading %s failed", voice.path)
            raise EngineError(describe_load_error(exc)) from exc

    def _install_cancel_hook(self, tts) -> None:
        """Let Stop interrupt generation between codec frames.

        qwen_tts does not forward stopping criteria to the talker, so wrap the talker's
        generate() and add a criterion that raises when the active cancel event is set.
        """
        import torch
        from transformers import StoppingCriteria, StoppingCriteriaList

        engine = self

        class _CancelCheck(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                event = engine._cancel
                if event is not None and event.is_set():
                    raise SynthesisCancelled()
                return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)

        talker = tts.model.talker
        original_generate = talker.generate

        def generate_with_cancel(*args, **kwargs):
            criteria = kwargs.get("stopping_criteria") or StoppingCriteriaList()
            criteria.append(_CancelCheck())
            kwargs["stopping_criteria"] = criteria
            return original_generate(*args, **kwargs)

        talker.generate = generate_with_cancel

    def unload(self) -> None:
        if self._tts is None:
            return
        self._tts = None
        self._voice = None
        self._device = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001 - best effort cleanup
            log.debug("CUDA cache cleanup failed", exc_info=True)

    # ---- synthesis -------------------------------------------------------------------------

    def synthesize(self, text: str, cancel: threading.Event, instruct: str = "") -> Iterator[np.ndarray]:
        """Yield audio for `text` one sentence at a time (mono float32 at `sample_rate`).

        `instruct` is a speaking-style instruction; qwen_tts applies it to 1.7B models only.
        """
        if self._tts is None:
            raise EngineError("음성이 아직 준비되지 않았습니다.")
        sentences = split_sentences(text)
        for index, sentence in enumerate(sentences):
            if cancel.is_set():
                raise SynthesisCancelled()
            audio = trim_silence(self._generate(sentence, cancel, instruct=instruct), self._sample_rate)
            parts = [audio]
            if index == 0:
                parts.insert(0, np.zeros(int(self._sample_rate * LEAD_IN_SECONDS), dtype=np.float32))
            if index < len(sentences) - 1:
                parts.append(np.zeros(int(self._sample_rate * SENTENCE_GAP_SECONDS), dtype=np.float32))
            yield np.concatenate(parts)

    def _generate(
        self,
        sentence: str,
        cancel: threading.Event,
        max_new_tokens: int | None = None,
        instruct: str = "",
    ) -> np.ndarray:
        import torch

        limit = max_new_tokens or max_new_tokens_for(sentence)
        started = time.perf_counter()
        self._cancel = cancel
        try:
            with torch.inference_mode():
                wavs, rate = self._tts.generate_custom_voice(
                    text=sentence,
                    speaker=self._speaker,
                    language=LANGUAGE,
                    instruct=instruct or None,
                    max_new_tokens=limit,
                )
        finally:
            self._cancel = None
        elapsed = time.perf_counter() - started
        self._sample_rate = int(rate)
        audio = np.nan_to_num(np.asarray(wavs[0], dtype=np.float32).reshape(-1))
        seconds = audio.size / float(rate) if rate else 0.0
        self.last_stats = (seconds, elapsed)
        log.info(
            "Generated %.2fs of audio in %.2fs for %d chars%s",
            seconds,
            elapsed,
            len(sentence),
            " (styled)" if instruct else "",
        )
        return audio


def _normalize_speaker_keys(talker_config) -> None:
    """qwen_tts looks speakers up lower-cased; sft_12hz.py stores the name as typed."""
    talker_config.spk_id = {str(k).lower(): v for k, v in (talker_config.spk_id or {}).items()}
    dialects = {str(k).lower(): v for k, v in (talker_config.spk_is_dialect or {}).items()}
    for name in talker_config.spk_id:
        dialects.setdefault(name, False)
    talker_config.spk_is_dialect = dialects
