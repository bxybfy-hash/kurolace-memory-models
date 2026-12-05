"""`3B-Sent` natural sentence splitter for long composite memories.

Splits composite long-term memory entries only at natural sentence boundaries (`。！？；\\n!?`),
merges fragments shorter than `min_chars` with their neighbor to avoid fragment noise, and caps
total spans at `max_spans`.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

DELIMITERS = set("。！？；\n!?")


@dataclass(frozen=True)
class TextSpan:
    start: int
    end: int
    text: str


def split_sentences(content: str, min_chars: int = 10, max_spans: int = 8) -> List[TextSpan]:
    trimmed = content.strip()
    if not trimmed:
        return []
    base_offset = max(0, content.find(trimmed))

    raw_ranges: List[tuple[int, int]] = []
    start = 0
    i = 0
    n = len(trimmed)
    while i < n:
        if trimmed[i] in DELIMITERS:
            j = i + 1
            while j < n and trimmed[j] in DELIMITERS:
                j += 1
            s, e = start, j
            while s < e and trimmed[s].isspace():
                s += 1
            while e > s and trimmed[e - 1].isspace():
                e -= 1
            if e > s:
                raw_ranges.append((s, e))
            start = j
            i = j
        else:
            i += 1
    if start < n:
        s, e = start, n
        while s < e and trimmed[s].isspace():
            s += 1
        while e > s and trimmed[e - 1].isspace():
            e -= 1
        if e > s:
            raw_ranges.append((s, e))

    if not raw_ranges:
        return [TextSpan(base_offset, base_offset + len(trimmed), trimmed)]

    merged: List[tuple[int, int]] = []
    pending_start = -1
    for rs, re_ in raw_ranges:
        eff_start = pending_start if pending_start >= 0 else rs
        if (re_ - eff_start) < min_chars:
            if merged:
                prev_s, _ = merged.pop()
                merged.append((prev_s, re_))
                pending_start = -1
            else:
                pending_start = eff_start
        else:
            merged.append((eff_start, re_))
            pending_start = -1
    if pending_start >= 0:
        last_e = raw_ranges[-1][1]
        if merged:
            prev_s, _ = merged.pop()
            merged.append((prev_s, last_e))
        else:
            merged.append((pending_start, last_e))

    while len(merged) > max_spans:
        _, tail_e = merged.pop()
        prev_s, _ = merged.pop()
        merged.append((prev_s, tail_e))

    out: List[TextSpan] = []
    for rs, re_ in merged:
        abs_s = base_offset + rs
        abs_e = base_offset + re_
        txt = content[abs_s:abs_e].strip()
        if txt:
            out.append(TextSpan(abs_s, abs_e, txt))
    return out
