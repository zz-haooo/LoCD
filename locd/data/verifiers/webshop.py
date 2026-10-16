"""Verifier adapter for WebShop (state equivalence via the judge service)."""
from __future__ import annotations

from typing import List, Tuple

from locd.data.webshop_judge import verify_webshop_responses


class WebshopVerifier:
    """Adapter for the verifier registry (see verifiers/__init__.py)."""

    scene = "webshop"
    required_columns = (
        "webshop_goal_id", "webshop_gold_prefix", "webshop_gold_obs_next",
        "webshop_gold_url_next",
    )

    @staticmethod
    def _ctx(row: dict) -> dict:
        return {
            "goal_id": row.get("webshop_goal_id"),
            "gold_prefix": row.get("webshop_gold_prefix"),
            "gold_obs_next": row.get("webshop_gold_obs_next"),
            "gold_url_next": row.get("webshop_gold_url_next"),
            "step_index": row.get("webshop_step_index"),
        }

    def verify_batch_with_feedback(self, rows: list) -> Tuple[List[float], List[str]]:
        return verify_webshop_responses([r["response"] for r in rows],
                                        [self._ctx(r) for r in rows])

    def verify_batch(self, rows: list) -> list:
        rewards, _ = self.verify_batch_with_feedback(rows)
        return rewards
