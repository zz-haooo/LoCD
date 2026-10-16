"""Code verifier: execution-based grading (wraps code_judge)."""
from __future__ import annotations

from locd.data.code_judge import verify_code_responses


class CodeVerifier:
    """Adapter for the verifier registry; uses tests_json / checker_code / time_limit."""

    scene = "code"
    required_columns = ("tests_json", "checker_code", "time_limit")

    def verify_batch(self, rows: list) -> list:
        return [
            float(r) for r in verify_code_responses(
                [r["response"] for r in rows],
                [str(r.get("tests_json") or "[]") for r in rows],
                [str(r.get("checker_code") or "") for r in rows],
                [float(r.get("time_limit") or 2.0) for r in rows],
            )
        ]
