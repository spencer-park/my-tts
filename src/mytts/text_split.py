"""Split input text into sentence-sized pieces.

Each piece is synthesized separately so the first sentence can start playing while the rest is
still being generated. Very short pieces are merged into a neighbour (better prosody, fewer model
calls) and very long ones are cut at a comma or space (bounded wait for the first audio).
"""

from __future__ import annotations

import unicodedata

_ENDERS = set(".!?…。！？")
_CLOSERS = set("\"'”’」』)]）")
_SOFT_BREAKS = (", ", "，", "、", " ")


def _is_speakable(text: str) -> bool:
    return any(unicodedata.category(ch)[0] in "LN" for ch in text)


def _speakable_len(text: str) -> int:
    return sum(1 for ch in text if unicodedata.category(ch)[0] in "LN")


def _is_boundary_follower(ch: str) -> bool:
    """True if a sentence may end right before `ch` (avoids splitting 3.14 or example.com)."""
    if ch.isspace():
        return True
    if ch.isascii():
        return not ch.isalnum()
    return True  # Hangul, CJK, etc. directly after "." still starts a new sentence


def _split_line(line: str) -> list[str]:
    pieces: list[str] = []
    start = 0
    i = 0
    n = len(line)
    while i < n:
        if line[i] in _ENDERS:
            j = i
            while j < n and line[j] in _ENDERS:
                j += 1
            while j < n and line[j] in _CLOSERS:
                j += 1
            if j >= n or _is_boundary_follower(line[j]):
                pieces.append(line[start:j].strip())
                start = j
            i = j
        else:
            i += 1
    if start < n:
        pieces.append(line[start:].strip())
    return [p for p in pieces if p]


def _cut_long(piece: str, max_chars: int) -> list[str]:
    parts: list[str] = []
    rest = piece
    while len(rest) > max_chars:
        cut = -1
        for sep in _SOFT_BREAKS:
            pos = rest.rfind(sep, max_chars // 2, max_chars)
            if pos != -1:
                cut = pos + len(sep)
                break
        if cut == -1:
            cut = max_chars
        parts.append(rest[:cut].strip())
        rest = rest[cut:].strip()
    if rest:
        parts.append(rest)
    return [p for p in parts if p]


def split_sentences(text: str, max_chars: int = 100, min_chars: int = 6) -> list[str]:
    """Return speakable pieces of `text`, in order."""
    raw: list[str] = []
    for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = " ".join(line.split())
        if line:
            raw.extend(_split_line(line))

    merged: list[str] = []
    pending = ""  # short pieces waiting to be attached to the next piece
    for piece in raw:
        candidate = f"{pending} {piece}".strip() if pending else piece
        if _speakable_len(candidate) < min_chars:
            pending = candidate
            continue
        merged.append(candidate)
        pending = ""
    if pending:
        if merged and len(merged[-1]) + 1 + len(pending) <= max_chars:
            merged[-1] = f"{merged[-1]} {pending}"
        else:
            merged.append(pending)

    result: list[str] = []
    for piece in merged:
        result.extend(_cut_long(piece, max_chars))
    return [p for p in result if _is_speakable(p)]
