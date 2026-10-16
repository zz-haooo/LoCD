"""Quote -> token-prefix locator.

The attributor quotes a short span of the trajectory; we locate it (exact ->
whitespace-normalized -> fuzzy) and take the token right before it as s_k.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass
class MatchResult:
    char_start: int
    char_end: int
    level: str


_WS = re.compile(r"\s+")


def _normalize(s: str) -> str:
    return _WS.sub(" ", s).strip()


def locate_span(
    response_text: str,
    quote: str,
    fuzzy_threshold: float = 0.8,
    min_quote_chars: int = 4,
) -> MatchResult:
    """Locate ``quote`` inside ``response_text`` and return char span + level."""
    q = quote.strip()
    if len(q) < min_quote_chars:
        return MatchResult(-1, -1, "fail")

    # L1: exact substring
    idx = response_text.find(q)
    if idx != -1:
        return MatchResult(idx, idx + len(q), "exact")

    # L2: whitespace-normalized substring, then map back to raw offset
    norm_resp = _normalize(response_text)
    norm_q = _normalize(q)
    nidx = norm_resp.find(norm_q)
    if nidx != -1:
        raw_start = _map_norm_to_raw(response_text, nidx)
        raw_end = _map_norm_to_raw(response_text, nidx + len(norm_q))
        if raw_start is not None and raw_end is not None:
            return MatchResult(raw_start, raw_end, "normalized")

    # L3: fuzzy alignment -- anchor on the longest common block, then score the
    # aligned window locally (global ratio is misleading since response >> quote)
    sm = difflib.SequenceMatcher(None, response_text, q, autojunk=False)
    block = sm.find_longest_match(0, len(response_text), 0, len(q))
    if block.size > 0:
        char_start = max(0, block.a - block.b)
        char_end = min(len(response_text), char_start + len(q))
        window = response_text[char_start:char_end]
        if difflib.SequenceMatcher(None, window, q, autojunk=False).ratio() >= fuzzy_threshold:
            return MatchResult(char_start, char_end, "fuzzy")

    return MatchResult(-1, -1, "fail")


def _map_norm_to_raw(raw: str, norm_pos: int) -> Optional[int]:
    """Map a position in the whitespace-normalized string back to raw index."""
    count = 0
    i = 0
    n = len(raw)
    while i < n and raw[i].isspace():
        i += 1
    prev_space = False
    while i < n:
        c = raw[i]
        if c.isspace():
            if not prev_space:
                if count == norm_pos:
                    return i
                count += 1
                prev_space = True
        else:
            if count == norm_pos:
                return i
            count += 1
            prev_space = False
        i += 1
    return n if count == norm_pos else None


def char_to_tok_start(offsets: List[Tuple[int, int]], char_pos: int) -> int:
    """First token index whose span reaches past ``char_pos`` (prefix end)."""
    for i, (s, e) in enumerate(offsets):
        if e > char_pos:
            return i
    return len(offsets)
