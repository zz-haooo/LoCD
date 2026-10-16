"""Verifier adapter for ALFWorld (see data/alfworld_judge.py)."""
from __future__ import annotations

import os
from typing import List, Tuple

from locd.data.alfworld_judge import verify_alfworld_responses


def _default_workers() -> int:
    """Judge pool size (each worker holds a textworld env)."""
    try:
        return max(1, int(os.environ.get("ALFWORLD_JUDGE_WORKERS", "8")))
    except ValueError:
        return 8


class AlfworldVerifier:
    """Adapter for the verifier registry (see verifiers/__init__.py)."""

    scene = "alfworld"
    required_columns = (
        "alfworld_game_file", "alfworld_gold_prefix", "alfworld_gold_action",
        "alfworld_gold_facts_hash", "alfworld_gold_obs_next",
    )

    @staticmethod
    def _ctx(row: dict) -> dict:
        return {
            "game_file": row.get("alfworld_game_file"),
            "gold_prefix": row.get("alfworld_gold_prefix"),
            "gold_action": row.get("alfworld_gold_action"),
            "gold_facts_hash": row.get("alfworld_gold_facts_hash"),
            "gold_obs_next": row.get("alfworld_gold_obs_next"),
            "step_index": row.get("alfworld_step_index"),
        }

    def verify_batch_with_feedback(self, rows: list) -> Tuple[List[float], List[str]]:
        return verify_alfworld_responses([r["response"] for r in rows],
                                         [self._ctx(r) for r in rows],
                                         workers=_default_workers())

    def verify_batch(self, rows: list) -> list:
        rewards, _ = self.verify_batch_with_feedback(rows)
        return rewards
