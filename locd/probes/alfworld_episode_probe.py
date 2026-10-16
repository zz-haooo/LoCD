"""ALFWorld episode evaluation.

The agent plays each game from the initial observation until the simulator
terminates it (or the step cap) and is scored by TextWorld's ``won`` flag.
Per-task-type success is reported.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from locd.paths import AGENT_DATA_DIR as AGENT_DIR  # noqa: E402


def stratified_games(rows, n_games: int, seed: int):
    """Largest-task-type-first interleave (mirrors the webshop probe)."""
    if n_games <= 0 or n_games >= len(rows):
        return list(range(len(rows)))
    by_tt = {}
    for i, r in enumerate(rows):
        by_tt.setdefault(r.get("task_type") or "unknown", []).append(i)
    rng = random.Random(seed)
    for tt in sorted(by_tt, key=lambda t: -len(by_tt[t])):
        rng.shuffle(by_tt[tt])
    out = []
    while len(out) < n_games:
        added = False
        for tt in sorted(by_tt, key=lambda t: -len(by_tt[t])):
            if by_tt[tt]:
                out.append(by_tt[tt].pop())
                added = True
                if len(out) >= n_games:
                    break
        if not added:
            break
    return sorted(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", default="valid_unseen",
                    choices=("dev", "valid_seen", "valid_unseen", "train"))
    ap.add_argument("--n_games", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=50)
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--max_model_len", type=int, default=4096)
    ap.add_argument("--max_prompt_tokens", type=int, default=2048)
    ap.add_argument("--history", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dump_n", type=int, default=0,
                    help="dump raw generations of the first N games")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import pandas as pd
    from transformers import AutoTokenizer

    from locd.core.alfworld_rollout import run_episodes
    from locd.data.alfworld_episode import step_alfworld_episodes
    from locd.runtime.generators import VLLMEngine

    os.environ.setdefault("ALFWORLD_EP_WORKERS", str(args.workers))
    df = pd.read_parquet(f"{AGENT_DIR}/alfworld_task_{args.split}.parquet")
    tasks_all = [json.loads(str(x)) for x in df["alfworld_task_json"]]
    sel = stratified_games(tasks_all, args.n_games, args.seed)
    tasks = [tasks_all[i] for i in sel]
    print(f"[probe] split={args.split} games={len(tasks)}/{len(tasks_all)} "
          f"max_steps={args.max_steps} "
          f"T={args.temperature}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    engine = VLLMEngine(args.model, gpu_memory_utilization=0.85,
                        max_model_len=args.max_model_len,
                        tensor_parallel_size=args.tp, seed=args.seed,
                        enforce_eager=False)

    def generate(ids_list):
        return engine.continue_from_ids(
            ids_list, temperature=args.temperature, top_p=args.top_p,
            max_tokens=512)

    t0 = time.time()
    eps = run_episodes(tasks, tok, generate, step_alfworld_episodes,
                       max_steps=args.max_steps,
                       max_prompt_tokens=args.max_prompt_tokens,
                       history_length=args.history, log=print)
    dt = time.time() - t0

    n = len(eps)
    by_tt = {}
    for e in eps:
        d = by_tt.setdefault(e.task.get("task_type") or "unknown",
                             {"n": 0, "succ": 0})
        d["n"] += 1
        d["succ"] += int(e.success)
    n_act = max(sum(len(e.steps) for e in eps), 1)
    rep = {
        "model": args.model, "split": args.split,
        "n_games": n,
        "max_steps": args.max_steps, "temperature": args.temperature,
        "history_length": args.history,
        "max_prompt_tokens_budget": args.max_prompt_tokens,
        # ALFWorld's own success criterion (TextWorld `won`)
        "success_rate": round(sum(e.success for e in eps) / n, 4),
        "mean_steps": round(sum(len(e.steps) for e in eps) / n, 2),
        "no_action_rate": round(sum(e.no_action for e in eps) / n, 4),
        "stopped_early_rate": round(sum(e.stopped_early for e in eps) / n, 4),
        "step_cap_rate": round(sum(1 for e in eps if not e.finished
                                   and not e.stopped_early) / n, 4),
        "invalid_action_rate": round(sum(1 for e in eps for s in e.steps
                                         if s.get("invalid")) / n_act, 4),
        "untagged_action_rate": round(sum(1 for e in eps for s in e.steps
                                          if s.get("parse") != "tag") / n_act, 4),
        "unparsed_rate": round(sum(e.n_unparsed for e in eps) / n_act, 4),
        "parse_breakdown": {p: sum(1 for e in eps for s in e.steps
                                   if s.get("parse") == p)
                            for p in ("tag", "admissible", "line", "empty")},
        "invalid_by_parse": {
            p: round(sum(1 for e in eps for s in e.steps
                         if s.get("parse") == p and s.get("invalid"))
                     / max(sum(1 for e in eps for s in e.steps
                               if s.get("parse") == p), 1), 4)
            for p in ("tag", "admissible", "line", "empty")},
        "mean_resp_chars": round(sum(len(str(s.get("gen", "")))
                                     for e in eps for s in e.steps) / n_act, 1),
        "unclosed_action_rate": round(sum(
            1 for e in eps for s in e.steps
            if "<action>" in str(s.get("gen", ""))
            and "</action>" not in str(s.get("gen", ""))) / n_act, 4),
        "prompt_tokens_max": max([e.max_prompt_tokens for e in eps] or [0]),
        "replay_steps": sum(e.replay_steps for e in eps),
        "actions": n_act,
        "per_task_type_success": {t: round(d["succ"] / d["n"], 4)
                                  for t, d in sorted(by_tt.items())},
        "per_task_type_n": {t: d["n"] for t, d in sorted(by_tt.items())},
        "rollout_seconds": round(dt, 1),
    }
    rep["per_game"] = [{
        "trial_id": e.trial_id, "task_type": e.task.get("task_type"),
        "success": bool(e.success), "steps": len(e.steps),
        "finished": bool(e.finished), "no_action": bool(e.no_action),
        "stopped_early": bool(e.stopped_early),
        "actions": [s["action"] for s in e.steps],
    } for e in eps]

    if args.dump_n > 0:
        rep["raw_generations"] = [
            {"trial_id": e.trial_id,
             "gens": [str(s.get("gen", "")) for s in e.steps[:6]]}
            for e in eps[:args.dump_n]]
    rep["untagged_samples"] = [
        {"trial_id": e.trial_id, "step": k, "parse": s.get("parse"),
         "action": s.get("action"), "obs_after": str(s.get("obs", ""))[:80],
         "gen": str(s.get("gen", ""))[:700]}
        for e in eps for k, s in enumerate(e.steps)
        if s.get("parse") != "tag"][:8]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(rep, f, indent=2)
    print(f"[probe] success={rep['success_rate'] * 100:.2f} "
          f"mean_steps={rep['mean_steps']} "
          f"cap={rep['step_cap_rate'] * 100:.1f}% "
          f"invalid={rep['invalid_action_rate'] * 100:.1f}% "
          f"untagged={rep['untagged_action_rate'] * 100:.1f}% "
          f"resp_chars={rep['mean_resp_chars']} "
          f"prompt_max={rep['prompt_tokens_max']}/{args.max_prompt_tokens} "
          f"replay={rep['replay_steps']}/{rep['actions']} "
          f"({dt:.0f}s) -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
