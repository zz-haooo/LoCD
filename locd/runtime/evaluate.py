"""Math evaluation (same protocol as the OPSD repo).

    non-thinking chat template, val_n=12, temperature=1.0, top_p=0.8,
    top_k=-1, max_new_tokens=38912, graded with `math_verify`

Primary metric: avg@n.

Usage:
    python -m locd.runtime.evaluate --model <hf_dir> --dataset aime24 --out r.json
    python -m locd.runtime.evaluate summarize --dir <eval_dir>
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
from typing import Optional

DATASETS = {
    # name -> (hf repo, split, problem field, answer field)
    "aime24": ("HuggingFaceH4/aime_2024", "train", "problem", "answer"),
    "aime25": ("yentinglin/aime_2025", "train", "problem", "answer"),
    "hmmt25": ("MathArena/hmmt_feb_2025", "train", "problem", "answer"),
    "hmmt_nov25": ("MathArena/hmmt_nov_2025", "train", "problem", "answer"),
    "math500": ("HuggingFaceH4/MATH-500", "test", "problem", "answer"),
    # Local snapshots only (answers normalised by data/prepare_eval_sets.py).
    "minerva": ("math-ai/minervamath", "test", "problem", "answer"),
    "olympiadbench": ("math-ai/olympiadbench", "test", "problem", "answer"),
    "amo": ("meituan-longcat/AMO-Bench", "test", "problem", "answer"),
    "indomain": ("local:openthoughts_train_val", "", "problem", "answer"),
}

USER_TEMPLATE = "{problem}\n\nPlease reason step by step, and put your final answer within \\boxed{{}}."


def extract_boxed_answer(text: str) -> Optional[str]:
    """Last \\boxed{...} with brace matching (same behaviour as the OPSD eval)."""
    idx = text.rfind("\\boxed")
    if idx < 0:
        return None
    i, depth, close = idx, 0, None
    while i < len(text):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                close = i
                break
        i += 1
    if close is None:
        return None
    inner = text[idx:close + 1]
    return inner[7:-1].strip() if inner.startswith("\\boxed{") else None


def grade_answer(predicted: Optional[str], ground_truth: str) -> bool:
    if predicted is None:
        return False
    try:
        from math_verify import parse, verify

        p = predicted if "$" in predicted else f"${predicted}$"
        g = ground_truth if "$" in ground_truth else f"${ground_truth}$"
        return bool(verify(parse(g, fallback_mode="no_fallback"),
                           parse(p, fallback_mode="no_fallback"), timeout_seconds=5))
    except Exception:
        norm = lambda s: s.replace("$", "").replace(" ", "").lower().strip()
        return norm(predicted) == norm(ground_truth)


def load_problems(dataset: str, limit: Optional[int] = None):
    """Load (problem, answer) pairs, preferring a local parquet snapshot."""
    import pandas as pd

    repo, split, pf, af = DATASETS[dataset]
    from locd.paths import DATA_DIR

    candidates = [
        os.path.join(DATA_DIR, f"eval_{dataset}.parquet"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "_data", f"eval_{dataset}.parquet"),
    ]
    local = next((p for p in candidates if os.path.exists(p)), None)
    if local:
        df = pd.read_parquet(local)
        rows = [(str(r[pf]), str(r[af])) for _, r in df.iterrows()]
        print(f"[data] {dataset}: {len(rows)} problems from local snapshot {local}", flush=True)
    else:
        from datasets import load_dataset

        print(f"[data] {dataset}: no local snapshot in {candidates[0]}; falling back to hub/cache "
              f"(will fail under HF_HUB_OFFLINE=1 -- run `export_eval_sets()` to fix)", flush=True)
        ds = load_dataset(repo, split=split)
        rows = [(str(r[pf]), str(r[af])) for r in ds]
        print(f"[data] {dataset}: {len(rows)} problems from hub/cache", flush=True)
    if not rows:
        raise RuntimeError(f"no problems loaded for {dataset}")
    return rows[:limit] if limit else rows


def export_eval_sets(out_dir: Optional[str] = None):
    """One-off: materialise the benchmark sets as parquet next to the data."""
    from datasets import load_dataset

    from locd.paths import DATA_DIR

    out_dir = out_dir or DATA_DIR
    os.makedirs(out_dir, exist_ok=True)
    for name, (repo, split, _, _) in DATASETS.items():
        try:
            path = os.path.join(out_dir, f"eval_{name}.parquet")
            load_dataset(repo, split=split).to_parquet(path)
            print(f"[export] {name} -> {path}")
        except Exception as e:  # pragma: no cover
            print(f"[export] {name} FAILED: {type(e).__name__}: {e}")


def _distinct_n(ids, n: int = 4) -> float:
    """Fraction of unique n-grams in a sample; low values indicate looping."""
    if len(ids) <= n:
        return 1.0
    grams = {tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)}
    return len(grams) / (len(ids) - n + 1)


def evaluate(
    model: str,
    dataset: str,
    val_n: int = 12,
    temperature: float = 1.0,
    top_p: float = 0.8,
    top_k: int = -1,
    max_new_tokens: int = 38912,
    max_model_len: int = 40960,
    tensor_parallel_size: int = 8,
    gpu_memory_utilization: float = 0.9,
    limit: Optional[int] = None,
    save_generations: bool = False,
) -> dict:
    from collections import Counter

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    problems = load_problems(dataset, limit)
    print(f"[eval] {dataset}: {len(problems)} problems x n={val_n} | model={model}", flush=True)

    tok = AutoTokenizer.from_pretrained(model, trust_remote_code=False)
    try:
        import json as _json
        _cfg_path = os.path.join(model, "config.json")
        _max_pos = _json.load(open(_cfg_path)).get("max_position_embeddings")
        if _max_pos and max_model_len > int(_max_pos):
            print(f"[eval] clamping max_model_len {max_model_len} -> {_max_pos} "
                  f"(model's max_position_embeddings)", flush=True)
            max_model_len = int(_max_pos)
    except Exception as _e:  # noqa: BLE001 -- optional clamp, never fatal
        print(f"[eval] could not read config.json for clamp ({_e!r})", flush=True)
    prompts = [
        tok.apply_chat_template(
            [{"role": "user", "content": USER_TEMPLATE.format(problem=p)}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        for p, _ in problems
    ]

    llm = LLM(
        model=model,
        tensor_parallel_size=tensor_parallel_size,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        enforce_eager=True,
        trust_remote_code=False,
        distributed_executor_backend="mp",
    )
    sp = SamplingParams(n=val_n, temperature=temperature, top_p=top_p, top_k=top_k,
                        max_tokens=max_new_tokens)
    outputs = llm.generate(prompts, sp, use_tqdm=True)

    per_problem, n_correct_total, n_total, n_formatted = [], 0, 0, 0
    n_pass, n_maj = 0, 0
    all_lens, correct_lens, wrong_lens, n_truncated = [], [], [], 0
    all_d4, clean_lens = [], []
    for (problem, gold), out in zip(problems, outputs):
        texts = [o.text for o in out.outputs]
        lens = [len(o.token_ids) for o in out.outputs]
        d4 = [_distinct_n(list(o.token_ids), 4) for o in out.outputs]
        preds = [extract_boxed_answer(t) for t in texts]
        oks = [grade_answer(p, gold) for p in preds]
        fmt = [p is not None for p in preds]

        n_correct_total += sum(oks)
        n_total += len(oks)
        n_formatted += sum(fmt)
        n_pass += int(any(oks))
        all_lens.extend(lens)
        all_d4.extend(d4)
        correct_lens.extend(l for l, ok in zip(lens, oks) if ok)
        wrong_lens.extend(l for l, ok in zip(lens, oks) if not ok)
        n_truncated += sum(1 for l in lens if l >= max_new_tokens)
        clean_lens.extend(l for l, r in zip(lens, d4)
                          if l < max_new_tokens and r >= 0.30)
        voted = [p for p, f in zip(preds, fmt) if f]
        if voted:
            top = Counter(voted).most_common(1)[0][0]
            n_maj += int(grade_answer(top, gold))

        rec = {
            "problem": problem, "gold": gold,
            "n_correct": sum(oks), "n_samples": len(oks),
            "acc": sum(oks) / max(len(oks), 1),
            "predictions": preds,
            "gen_lens": lens,
            "distinct4": [round(x, 3) for x in d4],
        }
        if save_generations:
            rec["generations"] = texts
        per_problem.append(rec)

    def _pct(xs, q):
        if not xs:
            return None
        s = sorted(xs)
        return s[min(int(q * len(s)), len(s) - 1)]

    n_problems = max(len(problems), 1)
    result = {
        "model": model,
        "dataset": dataset,
        "n_problems": len(problems),
        "val_n": val_n,
        "sampling": {"temperature": temperature, "top_p": top_p, "top_k": top_k,
                     "max_new_tokens": max_new_tokens, "thinking": False},
        f"avg@{val_n}": round(100.0 * n_correct_total / max(n_total, 1), 2),
        f"pass@{val_n}": round(100.0 * n_pass / n_problems, 2),
        f"maj@{val_n}": round(100.0 * n_maj / n_problems, 2),
        "format_rate": round(100.0 * n_formatted / max(n_total, 1), 2),
        "gen_len": {
            "mean": round(sum(all_lens) / max(len(all_lens), 1), 1),
            "p50": _pct(all_lens, 0.50),
            "p90": _pct(all_lens, 0.90),
            "mean_correct": round(sum(correct_lens) / max(len(correct_lens), 1), 1) if correct_lens else None,
            "mean_wrong": round(sum(wrong_lens) / max(len(wrong_lens), 1), 1) if wrong_lens else None,
            "truncated_rate": round(100.0 * n_truncated / max(len(all_lens), 1), 2),
            "mean_clean": round(sum(clean_lens) / max(len(clean_lens), 1), 1) if clean_lens else None,
        },
        "repetition": {
            "distinct4_mean": round(sum(all_d4) / max(len(all_d4), 1), 3),
            "distinct4_p10": round(_pct(all_d4, 0.10), 3) if all_d4 else None,
            "loop_rate": round(100.0 * sum(1 for r in all_d4 if r < 0.30) / max(len(all_d4), 1), 2),
            "loop_or_truncated_rate": round(
                100.0 * sum(1 for l, r in zip(all_lens, all_d4)
                            if r < 0.30 or l >= max_new_tokens) / max(len(all_lens), 1), 2),
        },
        "per_problem": per_problem,
    }
    g = result["gen_len"]
    rp = result["repetition"]
    print(f"[eval] {dataset} avg@{val_n}={result[f'avg@{val_n}']} "
          f"pass@{val_n}={result[f'pass@{val_n}']} format={result['format_rate']} "
          f"| gen_len mean={g['mean']} clean={g['mean_clean']} p50={g['p50']} "
          f"correct={g['mean_correct']} wrong={g['mean_wrong']} trunc={g['truncated_rate']}% "
          f"| distinct4={rp['distinct4_mean']} loop={rp['loop_rate']}% "
          f"loop_or_trunc={rp['loop_or_truncated_rate']}%",
          flush=True)
    return result


def summarize(directory: str) -> None:
    """Print a step x dataset table of avg@n from a directory of result JSONs."""
    rows = {}
    for path in sorted(glob.glob(os.path.join(directory, "**", "eval_*.json"), recursive=True)):
        try:
            with open(path) as f:
                d = json.load(f)
        except Exception:
            continue
        key = next((k for k in d if k.startswith("avg@")), None)
        if key is None:
            continue
        m = re.search(r"eval_([a-z0-9]+)_(base|step\d+)\.json$", os.path.basename(path))
        ds, step = (m.group(1), m.group(2)) if m else (d.get("dataset", "?"), "?")
        rows.setdefault(step, {})[ds] = d[key]

    datasets = sorted({ds for v in rows.values() for ds in v})

    def order(s):
        return -1 if s == "base" else int(re.sub(r"\D", "", s) or 0)

    print(f"{'step':<10}" + "".join(f"{d:>10}" for d in datasets))
    for step in sorted(rows, key=order):
        print(f"{step:<10}" + "".join(f"{rows[step].get(d, float('nan')):>10.2f}" for d in datasets))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", default="eval", choices=["eval", "summarize", "export"])
    ap.add_argument("--model", help="HF model dir (merge verl ckpts first, see run_eval.sh)")
    ap.add_argument("--dataset", default="aime24", choices=sorted(DATASETS))
    ap.add_argument("--out", default=None)
    ap.add_argument("--dir", default=None, help="for summarize mode")
    ap.add_argument("--val_n", type=int, default=12)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_p", type=float, default=0.8)
    ap.add_argument("--top_k", type=int, default=-1)
    ap.add_argument("--max_new_tokens", type=int, default=38912)
    ap.add_argument("--max_model_len", type=int, default=40960)
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--gpu_mem_util", type=float, default=0.9)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--save_generations", action="store_true")
    args = ap.parse_args()

    if args.mode == "summarize":
        summarize(args.dir or ".")
        return
    if args.mode == "export":
        export_eval_sets(args.dir)
        return

    assert args.model, "--model is required"
    result = evaluate(
        model=args.model, dataset=args.dataset, val_n=args.val_n,
        temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
        max_new_tokens=args.max_new_tokens, max_model_len=args.max_model_len,
        tensor_parallel_size=args.tp, gpu_memory_utilization=args.gpu_mem_util,
        limit=args.limit, save_generations=args.save_generations,
    )
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)
        print(f"[write] {args.out}", flush=True)


if __name__ == "__main__":
    main()
