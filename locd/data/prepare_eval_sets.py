"""Materialise benchmark test sets as local parquet snapshots with normalised answers.

    python -m locd.data.prepare_eval_sets                 # all missing sets
    python -m locd.data.prepare_eval_sets --only olympiadbench --force

runtime/evaluate.py reads ``<DATA_DIR>/eval_<name>.parquet`` as a plain
(problem, answer) table, so answer normalisation happens here (e.g. OlympiadBench
stores a list repr). Minerva's Python-expression answers are left untouched.
"""

from __future__ import annotations

import argparse
import ast
import os
from typing import Callable, Dict, List, Optional, Tuple

# name -> (repo, config, split, problem_field, answer_field)
# A repo of the form "local:<path>" is read from disk instead of the Hub.
SOURCES: Dict[str, Tuple[str, Optional[str], str, str, str]] = {
    "math500": ("HuggingFaceH4/MATH-500", None, "test", "problem", "answer"),
    "minerva": ("math-ai/minervamath", None, "test", "question", "answer"),
    "olympiadbench": ("math-ai/olympiadbench", None, "test", "question", "final_answer"),
    "amo": ("meituan-longcat/AMO-Bench", None, "test", "prompt", "answer"),
    "hmmt_nov25": ("MathArena/hmmt_nov_2025", None, "train", "problem", "answer"),
    "indomain": ("local:{DATA_DIR}/openthoughts_train_val.parquet",
                 None, "", "problem", "answer"),
}

EXTRA_COLUMNS = ("is_multiple_answer", "unit", "subject", "modality", "difficulty",
                 "id", "question_id", "answer_type")


def _normalise_listish(raw: str) -> str:
    """``"['$2^{1009}$']"`` -> ``$2^{1009}$``; multi-answer rows joined by ", ".

    Returns the input unchanged when it is not a list repr, so the function is
    safe to apply to datasets that already store a plain answer.
    """
    s = str(raw).strip()
    if not (s.startswith("[") and s.endswith("]")):
        return s
    try:
        v = ast.literal_eval(s)
    except (ValueError, SyntaxError):
        return s
    if not isinstance(v, (list, tuple)):
        return s
    parts = [str(x).strip() for x in v if str(x).strip()]
    return ", ".join(parts) if parts else s


def _normalise_boxed(raw: str) -> str:
    """AMO-Bench stores ``\\boxed{...}``; strip it with the evaluator's own extractor."""
    from locd.runtime.evaluate import extract_boxed_answer

    s = str(raw).strip()
    return extract_boxed_answer(s) or s


NORMALISERS: Dict[str, Callable[[str], str]] = {
    "olympiadbench": _normalise_listish,
    "amo": _normalise_boxed,
}


def build(name: str, out_dir: str, force: bool = False) -> Optional[str]:
    import pandas as pd

    repo, cfg, split, pf, af = SOURCES[name]
    path = os.path.join(out_dir, f"eval_{name}.parquet")
    if os.path.exists(path) and not force:
        print(f"[skip] {name}: {path} already exists (use --force to rebuild)")
        return path

    if repo.startswith("local:"):
        from locd.paths import DATA_DIR
        src = repo[len("local:"):].format(DATA_DIR=DATA_DIR)
        if not os.path.exists(src):
            raise FileNotFoundError(f"{name}: local source missing: {src}")
        ds = pd.read_parquet(src).to_dict("records")
        features = set(ds[0]) if ds else set()
    else:
        from datasets import load_dataset

        hf = load_dataset(repo, cfg, split=split) if cfg else load_dataset(repo, split=split)
        ds, features = hf, set(hf.features)

    norm = NORMALISERS.get(name, lambda x: str(x).strip())

    rows: List[dict] = []
    dropped = 0
    for r in ds:
        problem = str(r[pf]).strip()
        answer = norm(r[af])
        if not problem or not answer or answer.lower() in ("none", "nan"):
            dropped += 1
            continue
        row = {"problem": problem, "answer": answer}
        for c in EXTRA_COLUMNS:
            if c in features:
                row[c] = str(r[c])
        rows.append(row)

    if not rows:
        raise RuntimeError(f"{name}: every row was dropped -- field names are wrong")

    df = pd.DataFrame(rows)
    os.makedirs(out_dir, exist_ok=True)
    df.to_parquet(path, index=False)
    print(f"[export] {name}: {len(df)} problems -> {path}"
          + (f"  ({dropped} dropped: empty problem/answer)" if dropped else ""))
    return path


def selfcheck(name: str, out_dir: str, sample: int = 0) -> Tuple[int, int]:
    """Feed each ground truth back as the prediction; a correct grader must accept it."""
    import pandas as pd

    from locd.runtime.evaluate import grade_answer

    df = pd.read_parquet(os.path.join(out_dir, f"eval_{name}.parquet"))
    if sample:
        df = df.head(sample)
    ok = sum(1 for _, r in df.iterrows() if grade_answer(str(r["answer"]), str(r["answer"])))
    return ok, len(df)


def main() -> None:
    from locd.paths import DATA_DIR

    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=sorted(SOURCES),
                    choices=sorted(SOURCES))
    ap.add_argument("--out_dir", default=DATA_DIR)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--check_sample", type=int, default=0,
                    help="self-check only the first N rows (0 = all)")
    a = ap.parse_args()

    for name in a.only:
        build(name, a.out_dir, force=a.force)

    print("\n=== grader self-check (ground truth must grade as correct) ===")
    worst = 1.0
    for name in a.only:
        ok, n = selfcheck(name, a.out_dir, a.check_sample)
        rate = ok / n if n else 0.0
        worst = min(worst, rate)
        flag = "OK " if rate >= 0.95 else "!! "
        print(f"[{flag}] {name:14s} {ok}/{n} = {rate:5.1%}")
    if worst < 0.95:
        print("\n!! A pass rate below 95% means the answer column is not in a form the\n"
              "!! grader understands. Fix the normaliser before spending GPU time --\n"
              "!! evaluation would report a plausible-looking but meaningless number.")


if __name__ == "__main__":
    main()
