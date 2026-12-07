"""Speaking-style instructions ("instruct") for Qwen3-TTS voices.

The 1.7B model reads a short natural-language instruction such as "Speak in a sad tone." and
adjusts emotion, tone and pace. qwen_tts ignores instructions for 0.6B models. A voice
fine-tuned from a Base checkpoint was not trained on instructions, so how strongly it follows
them depends on the voice. The presets are in English, the language of most official examples.
"""

from __future__ import annotations

from dataclasses import dataclass

MAX_INSTRUCT_CHARS = 200


@dataclass(frozen=True)
class StylePreset:
    label: str
    instruct: str


STYLE_PRESETS: tuple[StylePreset, ...] = (
    StylePreset("기본", ""),
    StylePreset("밝고 신나게", "Speak in a bright, cheerful and excited tone."),
    StylePreset("차분하게", "Speak in a calm, gentle and steady tone."),
    StylePreset("슬프게", "Speak in a sad, disappointed tone."),
    StylePreset("화난 듯이", "Speak in an angry, irritated tone."),
    StylePreset("놀란 듯이", "Speak in a surprised, astonished tone."),
    StylePreset("속삭이듯", "Speak softly, almost in a whisper."),
    StylePreset("천천히 또박또박", "Speak slowly and clearly."),
)


def normalize_instruct(instruct: str) -> str:
    """Collapse whitespace and cap the length, so equal instructions compare equal."""
    return " ".join(instruct.split())[:MAX_INSTRUCT_CHARS].rstrip()


def preset_for(instruct: str) -> StylePreset | None:
    key = normalize_instruct(instruct)
    return next((preset for preset in STYLE_PRESETS if preset.instruct == key), None)


def style_label(instruct: str, max_chars: int = 16) -> str:
    """Short display name: the preset's Korean label, or the start of a custom instruction."""
    preset = preset_for(instruct)
    if preset is not None:
        return preset.label
    text = normalize_instruct(instruct)
    return text if len(text) <= max_chars else text[: max_chars - 1] + "…"


def supports_style(model_size: str) -> bool:
    """qwen_tts drops the instruction unless the model is the 1.7B size."""
    return model_size == "1.7B"
