"""WebShop episode evaluation.

The model interacts with the site from the initial search page to its own
terminal state (or the step cap) and is scored by the official WebShop reward.

success     = done with reward >= 1
mean_reward = official attribute-matching score over all goals
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from locd.paths import DATA_DIR  # noqa: E402


def stratified_goals(rows, n_goals: int, seed: int):
    """rows: list of task dicts with 'category'. Largest-first interleave."""
    if n_goals <= 0 or n_goals >= len(rows):
        return list(range(len(rows)))
    by_cat = {}
    for i, r in enumerate(rows):
        by_cat.setdefault(r.get("category") or "unknown", []).append(i)
    rng = random.Random(seed)
    for cat in sorted(by_cat, key=lambda c: -len(by_cat[c])):
        rng.shuffle(by_cat[cat])
    out = []
    while len(out) < n_goals:
        added = False
        for cat in sorted(by_cat, key=lambda c: -len(by_cat[c])):
            if by_cat[cat]:
                out.append(by_cat[cat].pop())
                added = True
                if len(out) >= n_goals:
                    break
        if not added:
            break
    return sorted(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", default="dev", choices=("dev", "test"))
    # "off" = the official index split (data/webshop_official.py);
    # "v1" = the stratified random split of data/webshop_split.py.
    ap.add_argument("--tasks", default="off", choices=("off", "v1"))
    ap.add_argument("--task_file", default="",
                    help="explicit parquet path; overrides --tasks/--split")
    ap.add_argument("--n_goals", type=int, default=150)
    ap.add_argument("--max_steps", type=int, default=10)
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--max_model_len", type=int, default=12800)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import pandas as pd
    from locd.data.webshop_judge import step_webshop_episodes
    from locd.core.webshop_rollout import run_episodes
    from locd.runtime.generators import VLLMEngine
    from transformers import AutoTokenizer

    tag = "v1" if args.tasks == "v1" else "off"
    task_file = args.task_file or (
        os.path.join(DATA_DIR, f"webshop_task_{tag}_{args.split}.parquet"))
    df = pd.read_parquet(task_file)
    tasks_all = [json.loads(str(x)) for x in df["webshop_task_json"]]
    sel = stratified_goals(tasks_all, args.n_goals, args.seed)
    tasks = [tasks_all[i] for i in sel]
    print(f"[probe] tasks={task_file} split={args.split} goals={len(tasks)}"
          f"/{len(tasks_all)} max_steps={args.max_steps} "
          f"T={args.temperature}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    engine = VLLMEngine(args.model, gpu_memory_utilization=0.85,
                        max_model_len=args.max_model_len,
                        tensor_parallel_size=args.tp, seed=args.seed,
                        enforce_eager=False)

    def generate(ids_list):
        return engine.continue_from_ids(
            ids_list, temperature=args.temperature, top_p=args.top_p, max_tokens=256)

    t0 = time.time()
    eps = run_episodes(tasks, tok, generate, step_webshop_episodes,
                       max_steps=args.max_steps,
                       max_prompt_tokens=args.max_model_len - 320, log=print)
    dt = time.time() - t0

    n = len(eps)
    succ = [e for e in eps if e.success]
    done = [e for e in eps if e.finished and not e.no_action]
    rewards = [e.final_reward for e in eps]
    by_cat = {}
    for e in eps:
        d = by_cat.setdefault(e.task.get("category") or "unknown",
                              {"n": 0, "succ": 0})
        d["n"] += 1
        d["succ"] += int(e.success)
    rep = {
        "model": args.model, "split": args.split, "task_file": task_file,
        "n_goals": n,
        "max_steps": args.max_steps, "temperature": args.temperature,
        "success_rate": round(len(succ) / n, 4),
        "done_rate": round(len(done) / n, 4),
        "mean_reward": round(sum(rewards) / n, 4),
        "mean_steps": round(sum(len(e.steps) for e in eps) / n, 2),
        "no_action_rate": round(sum(e.no_action for e in eps) / n, 4),
        "stopped_early_rate": round(sum(e.stopped_early for e in eps) / n, 4),
        "per_category_success": {c: round(d["succ"] / d["n"], 4)
                                 for c, d in sorted(by_cat.items())},
        "per_category_n": {c: d["n"] for c, d in sorted(by_cat.items())},
        "rollout_seconds": round(dt, 1),
    }
    rep["per_goal"] = [{
        "goal_id": e.goal_id, "category": e.task.get("category") or "unknown",
        "success": bool(e.success), "reward": round(e.final_reward, 4),
        "steps": len(e.steps), "done": bool(e.finished and not e.no_action),
        "no_action": bool(e.no_action), "stopped_early": bool(e.stopped_early),
        "actions": [s["action"] for s in e.steps],
    } for e in eps]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(rep, f, indent=2)
    print(f"[probe] success={rep['success_rate']*100:.2f} done={rep['done_rate']*100:.2f} "
          f"mean_reward={rep['mean_reward']:.3f} mean_steps={rep['mean_steps']} "
          f"({dt:.0f}s) -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
