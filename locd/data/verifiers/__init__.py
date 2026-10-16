"""Rollout-verifier registry: dispatch correctness grading by ``data_source``.

Each verifier declares the non-tensor batch columns it needs
(``required_columns``). To add a domain, add a Verifier module and one entry in
VERIFIERS.
"""
from __future__ import annotations

from typing import Dict, List, Sequence

from locd.data.verifiers.alfworld import AlfworldVerifier
from locd.data.verifiers.code import CodeVerifier
from locd.data.verifiers.math import MathVerifier
from locd.data.verifiers.webshop import WebshopVerifier

DEFAULT_KEY = "math"

_SOURCE_TO_KEY = {
    "codeforces": "code",
    "alfworld": "alfworld",
    "webshop": "webshop",
}

VERIFIERS: Dict[str, object] = {
    "math": MathVerifier(),
    "code": CodeVerifier(),
    "alfworld": AlfworldVerifier(),
    "webshop": WebshopVerifier(),
}


def scene_for_source(data_source) -> str:
    """One `data_source` value -> its scene/verifier key."""
    return _SOURCE_TO_KEY.get(str(data_source), DEFAULT_KEY)


def scene_for_sources(data_sources) -> str:
    """A batch's `data_source` column -> the scene for the whole batch.

    The first non-default scene wins; a mixed batch raises.
    """
    if data_sources is None:
        return DEFAULT_KEY
    seen = {scene_for_source(s) for s in data_sources}
    non_default = sorted(seen - {DEFAULT_KEY})
    if len(non_default) > 1:
        raise ValueError(
            f"batch mixes scenes {non_default}: attribution prompts, truncation "
            f"units and verifiers are all scene-wide, so one scene must win. "
            f"Set trainer.attr_scene explicitly if this is intended.")
    return non_default[0] if non_default else DEFAULT_KEY


def get_verifier(key: str):
    if key not in VERIFIERS:
        raise ValueError(f"unknown verifier key {key!r}; known: {sorted(VERIFIERS)}")
    return VERIFIERS[key]


def verify_rollouts(data_sources: Sequence[str], responses: Sequence[str],
                    columns: Dict[str, list]) -> List[float]:
    """Grade every rollout with the verifier its data_source selects."""
    by_key: Dict[str, List[int]] = {}
    for i, ds in enumerate(data_sources):
        by_key.setdefault(_SOURCE_TO_KEY.get(str(ds), DEFAULT_KEY), []).append(i)

    out: List[float] = [0.0] * len(responses)
    for key, idxs in by_key.items():
        v = get_verifier(key)
        rows = []
        for i in idxs:
            row = {"response": responses[i]}
            for c in v.required_columns:
                vals = columns.get(c)
                if vals is not None:
                    row[c] = vals[i]
            rows.append(row)
        for i, r in zip(idxs, v.verify_batch(rows)):
            out[i] = float(r)
    return out
