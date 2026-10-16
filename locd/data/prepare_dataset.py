"""Dataset preparer: registered dataset -> training parquet with per-example PI.

    python -m locd.data.prepare_dataset --dataset openthoughts --val_ratio 0.02
    python -m locd.data.prepare_dataset --dataset math500

Output columns:
    content      : chat messages, student view (problem only)
    pi_solution  : per-example reference solution
    pi_feedback  : per-example textual critique ("" if none)
    problem / answer / reward_model / data_source / ability / extra_info
"""

from __future__ import annotations

import argparse
import os

import pandas as pd

from locd.paths import DatasetSpec, get_dataset

STUDENT_TEMPLATE = "Problem: {problem}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}."


def _as_dict(x):
    try:
        return dict(x)
    except Exception:
        return {}


def _pick(row, pf: dict, key: str) -> str:
    """Look up a field in pi_fields first, then at top level."""
    if not key:
        return ""
    if key in pf and pf[key] is not None:
        return str(pf[key])
    try:
        v = row.get(key)
    except Exception:
        v = None
    return str(v) if v is not None else ""


def convert(spec: DatasetSpec, out: str, limit: int = 0, val_ratio: float = 0.0):
    df = pd.read_parquet(spec.src)
    rows = []
    for i in range(len(df)):
        r = df.iloc[i]
        pf = _as_dict(r.get("pi_fields"))
        rm = _as_dict(r.get("reward_model"))
        problem = _pick(r, pf, spec.problem_key).strip()
        solution = _pick(r, pf, spec.solution_key).strip()
        feedback = _pick(r, pf, spec.feedback_key).strip()
        answer = (_pick(r, pf, spec.answer_key) or str(rm.get("ground_truth", ""))).strip()
        if not problem:
            continue
        if not answer and not (solution or feedback):
            continue
        rows.append(
            {
                "content": [{"role": "user", "content": STUDENT_TEMPLATE.format(problem=problem)}],
                "pi_solution": solution,
                "pi_feedback": feedback,
                "problem": problem,
                "answer": answer,
                "data_source": str(r.get("data_source", spec.name)),
                "ability": str(r.get("ability", "math")),
                "reward_model": {"style": rm.get("style", "rule"), "ground_truth": answer},
                "extra_info": {"index": int(i), "has_solution": bool(solution),
                               "has_feedback": bool(feedback), "verifiable": bool(answer)},
            }
        )
        if limit and len(rows) >= limit:
            break

    full = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if val_ratio > 0 and len(full) > 1:
        n_val = max(1, int(len(full) * val_ratio))
        base, ext = os.path.splitext(out)
        full.iloc[n_val:].to_parquet(out, index=False)
        full.iloc[:n_val].to_parquet(f"{base}_val{ext}", index=False)
        print(f"[write] train={len(full)-n_val} -> {out}")
        print(f"[write] val={n_val} -> {base}_val{ext}")
    else:
        full.to_parquet(out, index=False)
        print(f"[write] {len(full)} rows -> {out}")

    n_sol = int(full["pi_solution"].str.len().gt(0).sum()) if len(full) else 0
    n_fb = int(full["pi_feedback"].str.len().gt(0).sum()) if len(full) else 0
    n_ans = int(full["answer"].str.len().gt(0).sum()) if len(full) else 0
    print(f"[stats] rows={len(full)} with_solution={n_sol} ({100*n_sol/max(len(full),1):.1f}%) "
          f"with_feedback={n_fb} ({100*n_fb/max(len(full),1):.1f}%) "
          f"verifiable={n_ans} ({100*n_ans/max(len(full),1):.1f}%)")
    if n_sol:
        print(f"[stats] avg solution chars={int(full['pi_solution'].str.len().mean())}")
    if n_fb:
        print(f"[stats] avg feedback chars={int(full[full['pi_feedback'].str.len() > 0]['pi_feedback'].str.len().mean())}")
    if n_ans < len(full):
        print(f"[stats] {len(full)-n_ans} rows have NO answer -> run training with "
              f"trainer.routing_mode=all (no verifier)")


OPENTHOUGHTS_HF = "siyanzhao/Openthoughts_math_30k_opsd"


def download_openthoughts(out: str, seed: int = 42) -> int:
    """HF OpenThoughts-math-30k -> source parquet with pi_fields (same mapping,
    filter and seed-42 shuffle as the OPSD repo).
    """
    import random

    import datasets

    ds = datasets.load_dataset(OPENTHOUGHTS_HF, split="train")
    records = []
    for ex in ds:
        problem, solution, answer = ex.get("problem"), ex.get("solution"), ex.get("Answer")
        if not problem or not solution or answer is None or not str(answer).strip():
            continue
        records.append({
            "data_source": "openthoughts",
            "prompt": [{"role": "user", "content": STUDENT_TEMPLATE.format(problem=problem)}],
            "ability": "math",
            "reward_model": {"style": "rule", "ground_truth": str(answer)},
            "pi_fields": {"problem": problem, "solution": solution, "answer": str(answer)},
        })
    random.seed(seed)
    random.shuffle(records)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    pd.DataFrame(records).to_parquet(out)
    print(f"[download] {len(ds)} HF rows -> {len(records)} with problem/solution/answer -> {out}")
    return len(records)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="openthoughts", help="key in paths.DATASETS")
    ap.add_argument("--out", default=None, help="defaults to DatasetSpec.opcd_train")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--val_ratio", type=float, default=0.0)
    ap.add_argument("--download", action="store_true",
                    help="first (re)build the source parquet from the Hub (openthoughts only)")
    args = ap.parse_args()

    spec = get_dataset(args.dataset)
    if args.download:
        if spec.name != "openthoughts":
            raise SystemExit("--download is only defined for openthoughts")
        download_openthoughts(spec.src)
    convert(spec, args.out or spec.opcd_train, args.limit, args.val_ratio)


if __name__ == "__main__":
    main()
