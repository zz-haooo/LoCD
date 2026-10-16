"""CPU integration test for the code scene of the in-loop pipeline.

Uses a real failed generation + its pool row and a mocked generate_fn; checks the
code attribution prompt, span location, blank-line correction units, the
execution-based corr_* diagnostics and the no-hint control.

Run: PYTHONPATH=$PWD/verl:$PWD python3 locd/tests/test_code_scene.py
"""
import json
import re

import pandas as pd

from locd.paths import DEFAULT_MODEL as MODEL, WORKSPACE as WS  # noqa: E402


def main() -> int:
    from transformers import AutoTokenizer
    from locd.core.inloop import InLoopRewriteBuilder

    tok = AutoTokenizer.from_pretrained(MODEL)
    gens = pd.read_json(f"{WS}/code/probes/results/a1_gens.jsonl", lines=True)
    pool = pd.read_parquet(f"{WS}/code/train/codeforces_pool_1793.parquet")
    pool_ids = {r["id"] for r in pool["extra_info"]}
    cand = gens[(~gens["ok"]) & gens["has_code"] & gens["id"].isin(pool_ids)]
    assert len(cand) > 0, "no failed A1 generation matched the pool"
    fail = cand.iloc[0]
    row = pool[[r["id"] == fail["id"] for r in pool["extra_info"]]].iloc[0]
    print(f"problem {fail['id']} (band {fail['band']}), response {len(fail['text'])} chars")

    builder = InLoopRewriteBuilder(tok, rewrite_max_tokens=2048, scene="code",
                                   quote_len_factor=10.0)
    eff = builder.effective_settings()
    assert eff["scene"] == "code" and eff["truncation.split_mode"] == "delimiter"

    calls = []

    def gen_fn(prompt_ids_list, greedy=False):
        text = tok.decode([t for t in prompt_ids_list[0] if t >= 0])
        calls.append(text)
        if len(calls) == 1:
            sents = re.split(r"(?<=[.!?\n])\s+", fail["text"])
            span = next(s for s in sents if 30 < len(s) < 200)
            return [json.dumps({"attributions": [{
                "span": span,
                "hint": "When scanning the array you recompute max() over a slice "
                        "inside the loop, which is O(n*k) and cannot fit the limit; "
                        "track the window maximum with a deque instead."}]})]
        return ["```python\nimport sys\nfrom collections import deque\n\n"
                "data = sys.stdin.buffer.read().split()\n\nn = int(data[0])\n\n"
                "print(n)\n```\n"]

    judge_ctx = [{"tests_json": row["tests_json"],
                  "checker_code": row["checker_code"],
                  "time_limit": row["time_limit"]}]
    sp, tp, rs, is_sft, is_rw, stats = builder.build(
        prompt_messages=[list(row["content"])],
        questions=[row["problem"]],
        responses_text=[fail["text"]],
        solutions=[row["pi_solution"]],
        rewards=[0.0],
        generate_fn=gen_fn,
        correct_mode="sft", include_failed=True,
        routing_mode="verified", feedbacks=None, finished=[False],
        answers=[""], judge_ctx=judge_ctx)

    failures = []
    # 1. code attribution prompt
    assert "competitive-programming coach" in calls[0], "code system prompt not used"
    assert "FAILED on the official tests" in calls[0]
    assert row["pi_solution"][:60] in calls[0], "PI not shown to the attributor"
    assert "\\boxed" not in calls[0], "math wording leaked into the code prompt"
    # 2. rewrite sample produced and located
    assert stats.get("rewrite_samples", 0) == 1, f"no rewrite sample: {stats}"
    assert is_rw == [True]
    assert stats.get("traj_no_attr", 0) == 0, f"attribution came back empty: {stats}"
    # 3. correction is code-shaped (delimiter units; no mid-sentence mangling)
    corr = tok.decode(rs[0])
    print("correction head:", repr(corr[:80]))
    assert "```python" in corr
    # 4. corr diagnostics ran through the execution judge
    assert stats.get("corr_checked", 0) >= 1, f"corr diagnostics did not run: {stats}"
    print("corr stats:", {k: v for k, v in stats.items() if k.startswith("corr")})
    print("full stats:", stats)

    if failures:
        print("FAILED:", failures)
        return 1

    # ---- no-hint control (trainer.rewrite_inject_hint=False) ----
    # teacher_ids == student_ids on rewrite rows.
    builder2 = InLoopRewriteBuilder(tok, rewrite_max_tokens=2048, scene="code",
                                    inject_hint=False, quote_len_factor=10.0)
    assert builder2.effective_settings()["rewrite.inject_hint"] is False
    calls2 = []

    def gen_fn2(prompt_ids_list, greedy=False):
        calls2.append(tok.decode([t for t in prompt_ids_list[0] if t >= 0]))
        if len(calls2) == 1:
            sents = re.split(r"(?<=[.!?\n])\s+", fail["text"])
            span = next(s for s in sents if 30 < len(s) < 200)
            return [json.dumps({"attributions": [{"span": span,
                                                  "hint": "use a deque"}]})]
        return ["```python\nimport sys\n\nprint(1)\n```\n"]

    sp2, tp2, rs2, is_sft2, is_rw2, stats2 = builder2.build(
        prompt_messages=[list(row["content"])], questions=[row["problem"]],
        responses_text=[fail["text"]], solutions=[row["pi_solution"]], rewards=[0.0],
        generate_fn=gen_fn2, routing_mode="verified", finished=[False],
        answers=[""], judge_ctx=[{"tests_json": row["tests_json"],
                                  "checker_code": row["checker_code"],
                                  "time_limit": row["time_limit"]}])
    assert stats2.get("rewrite_samples", 0) == 1, f"no-hint arm lost its rewrite sample: {stats2}"
    assert sp2[-1] == tp2[-1], "no-hint arm: teacher view differs from student view!"
    print("NO-HINT CONTROL OK (teacher == student on the rewrite row)")

    print("\nCODE-SCENE INTEGRATION OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
