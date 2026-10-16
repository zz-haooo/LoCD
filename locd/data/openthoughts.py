"""OpenThoughts loader, reward and feedback construction.

The reference `solution` is privileged context for the attributor only; it
never enters a training target.
"""

from __future__ import annotations

import re


from locd.data.verifiers.math import (  # noqa: F401,E402
    _extract_choice,
    _is_choice,
    _last_boxed,
    verify,
)


_THINK_LEAD = re.compile(r"^\s*(?:<think>)?.*?</think>\s*", flags=re.DOTALL)


def strip_thinking(text: str) -> str:
    """Remove a leading <think>...</think> block (Qwen3 emits an empty one in
    non-thinking mode).
    """
    cleaned = _THINK_LEAD.sub("", text, count=1)
    return cleaned if "</think>" in text else text

