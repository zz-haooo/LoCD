"""Truncate the hint-conditioned generation into a local correction.

Cuts snap to unit boundaries and are bounded by [min_tokens, max_tokens].
"""

from __future__ import annotations

import re
from typing import Callable, List, Tuple

from locd.core.config import TruncationConfig

EncodeFn = Callable[[str], List[int]]

_SENT = re.compile(r"(?<=[.!?])\s+")


def _split_units(text: str, config: TruncationConfig) -> List[str]:
    """Split into units, keeping trailing separators attached to each unit."""
    if config.split_mode == "sentence":
        parts, last = [], 0
        for m in _SENT.finditer(text):
            parts.append(text[last:m.end()])
            last = m.end()
        if last < len(text):
            parts.append(text[last:])
        return parts or [text]
    delimiter = config.delimiter
    units, start = [], 0
    n, dlen = len(text), len(delimiter)
    while start < n:
        idx = text.find(delimiter, start)
        if idx == -1:
            units.append(text[start:])
            break
        units.append(text[start: idx + dlen])
        start = idx + dlen
    return units or [text]


def truncate(
    raw_text: str,
    config: TruncationConfig,
    encode: EncodeFn,
    quote_tok_len: int = 0,
) -> Tuple[str, List[int], str]:
    """Return (correction_text, correction_ids, stop_reason).

    quote_bounded accumulates whole units up to a cap derived from the quoted
    span's length; full keeps the whole regeneration.
    """
    if config.kind == "full":
        ids = encode(raw_text)
        if len(ids) > config.max_tokens:
            return raw_text, ids[: config.max_tokens], "full_max_len"
        return raw_text, ids, "full"

    if config.kind != "quote_bounded":
        raise ValueError(f"unknown truncation kind {config.kind!r}")

    cap = int(round(quote_tok_len * config.quote_len_factor))
    cap = max(config.min_tokens, min(config.max_tokens, cap))
    acc, ids = "", []
    for u in _split_units(raw_text, config):
        cand = acc + u
        cand_ids = encode(cand)
        if len(cand_ids) > cap and ids and len(ids) >= config.min_tokens:
            break
        acc, ids = cand, cand_ids
    if not ids:
        ids = encode(acc or raw_text)[:cap]
        return (acc or raw_text)[: len(ids)], ids, "quote_cap_hardcut"
    if len(ids) > config.max_tokens:
        return acc, ids[: config.max_tokens], "quote_cap_hardcut"
    return acc, ids, "quote_bounded"
