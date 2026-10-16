"""Code evaluation on Codeforces-422.

Execution-based grading (data/verifiers/code). Primary metric avg@n with a
per-rating breakdown. `judge` re-scores a saved generations file without a GPU.

Protocol: non-thinking chat template, n=12, temperature=0.7.

Usage:
    python3 -m locd.runtime.evaluate_code run \
        --model <hf_dir> --out eval_cf422_step100.json [--n 12] [--tag step100]
    python3 -m locd.runtime.evaluate_code judge --gens gens.jsonl --out judged.json
    python3 -m locd.runtime.evaluate_code summarize --dir <eval_dir>
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Dict, List

from locd.paths import CODE_TESTSET

SYSTEM = "You are a helpful assistant that solves competitive programming problems step by step."
USER_SUFFIX = (
    "\n\nSolve the problem. First explain your reasoning, then give a complete "
    "Python 3 solution in a ```python code block. The solution must read input "
    "from stdin and print the output to stdout."
)

RATING_BUCKETS = [(800, 1200), (1200, 1600), (1600, 2000), (2000, 2500), (2500, 4000)]


def load_testset(path: str = None) -> List[dict]:
    import pandas as pd

    path = path or CODE_TESTSET
    df = pd.read_parquet(path)
    rows = []
    for _, r in df.iterrows():
        rows.append({
            "id": r["id"],
            "rating": float(r["rating"]) if r["rating"] == r["rating"] else None,
            "statement": r["statement"],
            "tests": json.loads(r["tests_json"]),
            "checker_code": str(r.get("checker_code") or ""),
            "time_limit": float(r.get("time_limit") or 2.0),
        })
    return rows


def _judge_task(t):
    """Module-level (picklable): judge ONE response, return (pi, ri, verdict, has_code)."""
    from locd.data.code_judge import judge_python
    from locd.data.code_judge import extract_code

    pi, ri, prob, resp = t
    code, _lang = extract_code(resp)
    if not code or not prob["tests"]:
        return pi, ri, 0.0, False
    try:
        r = judge_python(code, [(a, b) for a, b in prob["tests"]],
                         timeout=max(6.0, prob["time_limit"] * 5.0),
                         checker_code=(prob["checker_code"] or None))
        v = 1.0 if r.get("ok") else 0.0
    except Exception:  # noqa: BLE001
        v = 0.0
    return pi, ri, v, True


def judge_generations(problems: List[dict], gens: Dict[str, List[str]],
                      workers: int = 32) -> List[dict]:
    """Judge {problem_id: [n responses]} against each problem's tests."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    resp_lists = [gens.get(p["id"], []) for p in problems]
    tasks = [(pi, ri, prob, resp)
             for pi, (prob, rs) in enumerate(zip(problems, resp_lists))
             for ri, resp in enumerate(rs)]
    verdicts = [[0.0] * len(rs) for rs in resp_lists]
    has_code = [[False] * len(rs) for rs in resp_lists]

    if not tasks:
        return [{"id": p["id"], "rating": p["rating"],
                 "verdicts": [], "format_ok": []} for p in problems]

    ctx = mp.get_context("fork")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        for pi, ri, v, hc in ex.map(_judge_task, tasks, chunksize=16):
            verdicts[pi][ri] = v
            has_code[pi][ri] = hc

    return [{"id": p["id"], "rating": p["rating"],
             "verdicts": verdicts[i], "format_ok": has_code[i]}
            for i, p in enumerate(problems)]


def build_report(results: List[dict], n_samples: int, model: str, tag: str,
                 protocol: dict = None, trunc_rate: float = None) -> dict:
    judged = [r for r in results if r["verdicts"]]
    by_bucket = {}
    for lo, hi in RATING_BUCKETS:
        sub = [r for r in judged if r["rating"] is not None and lo <= r["rating"] < hi]
        if not sub:
            continue
        rates = [sum(r["verdicts"]) / len(r["verdicts"]) for r in sub]
        passes = [1.0 if any(r["verdicts"]) else 0.0 for r in sub]
        by_bucket[f"{lo}-{hi}"] = {
            "n_problems": len(sub),
            "avg_at_n": round(sum(rates) / len(sub), 4),
            "pass_at_n": round(sum(passes) / len(sub), 4),
        }
    rates = [sum(r["verdicts"]) / len(r["verdicts"]) for r in judged]
    all_fmt = [f for r in judged for f in r["format_ok"]]
    na = [r for r in judged if r["rating"] is None]
    # Sampling args are recorded when known; re-judged files fall back to the defaults.
    proto = {"n": n_samples, "temperature": 0.7, "max_tokens": 4096}
    if protocol:
        proto.update(protocol)
    proto.update({"thinking": False, "metric": "avg@n (mean per-problem pass rate)"})
    return {
        "model": model, "tag": tag, "dataset": "codeforces_test_422",
        "protocol": proto,
        "trunc_rate": trunc_rate,
        "n_problems": len(judged), "n_samples_total": sum(len(r["verdicts"]) for r in judged),
        "avg_at_n": round(sum(rates) / len(judged), 4) if judged else 0.0,
        "format_rate": round(sum(all_fmt) / max(len(all_fmt), 1), 4),
        "buckets": by_bucket,
        "no_rating_problems": len(na),
    }


def cmd_run(args):
    import pandas as pd  # noqa: F401  (vLLM env check happens lazily)
    from transformers import AutoTokenizer

    problems = load_testset(args.testset)
    print(f"[eval-code] {len(problems)} problems, n={args.n}, temp={args.temperature}")
    gens_path = args.out.replace(".json", "_gens.jsonl")

    gens = None
    if os.path.exists(gens_path):
        try:
            loaded: Dict[str, List[str]] = {}
            with open(gens_path, encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    loaded[rec["id"]] = rec["responses"]
            if set(loaded) == {p["id"] for p in problems}:
                gens = loaded
                print(f"[eval-code] reusing saved generations -> {gens_path}")
        except (json.JSONDecodeError, KeyError, TypeError):
            gens = None

    if gens is None:
        from vllm import LLM, SamplingParams
        tok = AutoTokenizer.from_pretrained(args.model)
        prompts = []
        for p in problems:
            msgs = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": p["statement"] + USER_SUFFIX}]
            prompts.append(tok.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))
        llm = LLM(model=args.model, tensor_parallel_size=args.tp, dtype="auto",
                  gpu_memory_utilization=0.85, max_model_len=args.max_model_len, seed=0)
        sp = SamplingParams(temperature=args.temperature, top_p=args.top_p,
                            max_tokens=args.max_tokens, n=args.n)
        outs = llm.generate(prompts, sp)

        gens = {p["id"]: [o.text for o in out.outputs] for p, out in zip(problems, outs)}
        finish = {p["id"]: [o.finish_reason for o in out.outputs] for p, out in zip(problems, outs)}
        with open(gens_path, "w", encoding="utf-8") as f:
            for pid, texts in gens.items():
                f.write(json.dumps({"id": pid, "responses": texts,
                                    "finish_reasons": finish[pid]}, ensure_ascii=False) + "\n")
        print(f"[eval-code] generations saved -> {gens_path}")

    trunc_rate = None
    try:
        fr = []
        with open(gens_path, encoding="utf-8") as f:
            for line in f:
                fr += json.loads(line).get("finish_reasons") or []
        if fr:
            trunc_rate = round(sum(r == "length" for r in fr) / len(fr), 4)
    except (OSError, json.JSONDecodeError):
        pass

    results = judge_generations(problems, gens, workers=args.workers)
    rep = build_report(results, args.n, args.model, args.tag,
                       protocol={"temperature": args.temperature, "top_p": args.top_p,
                                 "max_tokens": args.max_tokens,
                                 "max_model_len": args.max_model_len},
                       trunc_rate=trunc_rate)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    print(f"[eval-code] report -> {args.out}")


def cmd_judge(args):
    problems = load_testset(args.testset)
    gens = {}
    with open(args.gens, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                gens[r["id"]] = r["responses"]
    n = max(len(v) for v in gens.values()) if gens else 0
    results = judge_generations(problems, gens, workers=args.workers)
    rep = build_report(results, n, args.model, args.tag)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    print(json.dumps(rep, indent=2, ensure_ascii=False))


def cmd_summarize(args):
    rows = []
    for path in sorted(glob.glob(os.path.join(args.dir, "*.json"))):
        with open(path, encoding="utf-8") as f:
            try:
                d = json.load(f)
            except Exception:
                continue
        if "avg_at_n" not in d:
            continue
        rows.append((os.path.basename(path), d.get("model", "?"), d.get("tag", "?"),
                     d["avg_at_n"], d.get("format_rate", 0), d.get("buckets", {})))
    print(f"{'file':<44}{'tag':<12}{'avg@n':>8}{'fmt':>7}  buckets")
    for name, model, tag, avg, fmt, buckets in rows:
        bk = " ".join(f"{k.split('-')[0]}+:{v['avg_at_n']:.3f}" for k, v in buckets.items())
        print(f"{name:<44}{tag:<12}{avg:>8.4f}{fmt:>7.3f}  {bk}")
    if not rows:
        print("(no eval_code result jsons found)")


def main():
    ap = argparse.ArgumentParser(prog="evaluate_code")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="generate (GPU) + judge (CPU) + report")
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tag", default="base")
    p.add_argument("--testset", default=None)
    p.add_argument("--n", type=int, default=12)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--max_tokens", type=int, default=4096)
    p.add_argument("--max_model_len", type=int, default=8192)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--workers", type=int, default=32)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("judge", help="re-judge saved generations (CPU only)")
    p.add_argument("--gens", required=True, help="jsonl: {id, responses[]}")
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="from_gens")
    p.add_argument("--tag", default="rejudged")
    p.add_argument("--testset", default=None)
    p.add_argument("--workers", type=int, default=32)
    p.set_defaults(func=cmd_judge)

    p = sub.add_parser("summarize", help="aggregate a directory of reports")
    p.add_argument("--dir", required=True)
    p.set_defaults(func=cmd_summarize)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
