"""Math verifier: boxed-answer grading."""
from __future__ import annotations

import re
from typing import Optional


def _last_boxed(s: str) -> Optional[str]:
    idx = s.rfind("\\boxed{")
    if idx < 0:
        return None
    i, depth = idx + 7, 1
    while i < len(s) and depth > 0:
        if s[i] == "{":
            depth += 1
        elif s[i] == "}":
            depth -= 1
        i += 1
    return s[idx + 7 : i - 1] if depth == 0 else None


def _strip_wrap(s: str) -> str:
    """Unwrap \\text{..}/\\mathrm{..}/\\mathbf{..} and trim."""
    s = s.strip()
    m = re.match(r"^\\(?:text|mathrm|mathbf|mathsf)\{([^}]*)\}$", s)
    if m:
        s = m.group(1)
    return s.strip()


def _is_choice(gold: str) -> bool:
    g = _strip_wrap(gold).strip("() .")
    return len(g) == 1 and g in "ABCDE"


def _extract_choice(response: str) -> Optional[str]:
    box = _last_boxed(response)
    scope = box if box is not None else response[-200:]
    # prefer "(C)" / "C." / "C:" / standalone C near the boxed answer
    m = re.search(r"\(?\s*([A-E])\s*\)?\s*[\.\:\)]", scope)
    if not m:
        m = re.search(r"\b([A-E])\b", scope)
    return m.group(1) if m else None


def _norm(s: str) -> str:
    s = s.strip().replace(" ", "").replace("\\left", "").replace("\\right", "")
    s = s.replace("\\!", "").replace("\\,", "").rstrip(".")
    return s


def verify(response: str, answer: str) -> float:
    """Judge correctness for multiple-choice (option letter) and boxed answers."""
    if _is_choice(answer):
        pred = _extract_choice(response)
        gold = _strip_wrap(answer).strip("() .")
        return 1.0 if pred is not None and pred == gold else 0.0

    pred = _last_boxed(response)
    if pred is None:
        m = re.findall(r"answer\s*(?:is|:)\s*([^\n\.]+)", response, flags=re.IGNORECASE)
        pred = m[-1] if m else None
    if pred is None:
        return 0.0
    return 1.0 if _norm(pred) == _norm(answer) else 0.0


class MathVerifier:
    """Adapter for the verifier registry (see verifiers/__init__.py)."""

    scene = "math"
    required_columns = ("answer",)

    def verify_batch(self, rows: list) -> list:
        return [float(verify(r["response"], str(r.get("answer", "")))) for r in rows]
