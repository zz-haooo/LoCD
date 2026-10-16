"""Build per-turn ALFWorld rows with ground-truth history.

For every game the handcoded expert plays once under a per-game seed and we
record (obs, admissible, gold_action, obs_next, facts_hash) per step. The
game-level parquet used for episode training (data/alfworld_tasks.py) reuses
these gold trajectories.

CLI
    python -m locd.data.alfworld --limit 40            # smoke
    python -m locd.data.alfworld --workers 16          # full build
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from typing import Dict, List, Optional, Sequence

from locd.paths import ALFWORLD_PACKAGE_PARENT, ALFWORLD_ROOT

EXPERT_STEP_CAP = 60
# Rows whose rendered prompt exceeds this are dropped.
MAX_PROMPT_CHARS = 26_000

_SEED_SALT = "opsd-alfworld-gold-v1"

ALFWORLD_SYSTEM = (
    "You are an expert household agent operating in the ALFWorld simulator. "
    "You are inside a home. You perceive the room you are in and act with text "
    "commands: go to a receptacle, look around, examine an object, take, put, "
    "open, close, heat, cool, clean, slice and use. The task you must complete "
    "is stated in the first observation.\n\n"
    "At each step you receive the current observation and the list of "
    "admissible actions. First reason step by step -- where can the object you "
    "need be, what are you holding, what should be done next -- and enclose "
    "this reasoning in <think> </think> tags. Then output exactly ONE action, "
    "copied exactly from the admissible actions of the current observation, "
    "inside <action> </action> tags."
)


def _user_msg(obs: str, admissible: Sequence[str]) -> str:
    return (f"{obs}\n\nYour admissible actions of the current situation are: "
            f"[{', '.join(admissible)}].")


def seed_for(game_file: str) -> int:
    import hashlib

    return int(hashlib.sha1(
        _SEED_SALT.encode() + game_file.encode()).hexdigest()[:8], 16)


def _init_worker() -> None:
    os.environ.setdefault("ALFWORLD_DATA", ALFWORLD_ROOT)
    if ALFWORLD_PACKAGE_PARENT not in sys.path:
        sys.path.insert(0, ALFWORLD_PACKAGE_PARENT)
    import textworld  # noqa: F401  fail fast if missing


def _facts_hash(facts) -> str:
    from locd.data.alfworld_judge import _facts_hash as h

    return h(facts)


def play_game(game_file: str) -> Optional[dict]:
    """One game -> gold trajectory record, or None if the expert failed. Seeded per
    game so the recorded gold is reproducible.
    """
    import textworld
    import textworld.gym
    from alfworld.agents.environment.alfred_tw_env import (
        AlfredDemangler, AlfredInfos, AlfredExpert)

    random.seed(seed_for(game_file))
    req = textworld.EnvInfos(won=True, admissible_commands=True, facts=True,
                             extras=["expert_plan"])
    env_id = textworld.gym.register_games(
        [game_file], req, batch_size=1, asynchronous=False,
        max_episode_steps=EXPERT_STEP_CAP + 5,
        wrappers=[AlfredDemangler, AlfredInfos, AlfredExpert("handcoded")])
    env = textworld.gym.make(env_id)
    try:
        obs, infos = env.reset()
        steps: List[dict] = []
        done, guard = False, 0
        while not done and guard < EXPERT_STEP_CAP:
            action = infos["extra.expert_plan"][0][0]
            rec = {"obs": str(obs[0] or "").strip(),
                   "admissible": list(infos["admissible_commands"][0]),
                   "action": action}
            obs, _, dones, infos = env.step([action])
            rec["obs_next"] = str(obs[0] or "").strip()
            rec["facts_hash"] = _facts_hash(infos["facts"][0])
            steps.append(rec)
            done, guard = dones[0], guard + 1
        won = bool(infos["won"][0])
        if not won or not steps:
            return None
    finally:
        try:
            env.close()
        except Exception:
            pass

    trial_dir = os.path.dirname(game_file)
    task_desc, high_descs = "", []
    try:
        with open(os.path.join(trial_dir, "traj_data.json")) as fh:
            anns = json.load(fh).get("turk_annotations") or {}
            first = (anns.get("anns") or [{}])[0]
            task_desc = str(first.get("task_desc") or "").strip()
            high_descs = [str(d) for d in (first.get("high_descs") or [])]
    except Exception:
        pass
    return {
        "trial_id": "/".join(game_file.rstrip("/").split(os.sep)[-3:-1]),
        "game_file": game_file,
        "task_type": os.path.basename(os.path.dirname(
            os.path.dirname(game_file))).split("-")[0],
        "task_desc": task_desc,
        "high_descs": high_descs,
        "seed": seed_for(game_file),
        "won": won,
        "steps": steps,
    }


def collect_gold(games: Sequence[str], workers: int = 16,
                 progress: bool = True) -> List[dict]:
    import multiprocessing as mp

    if not games:
        return []
    ctx = mp.get_context("spawn")
    n = min(workers, len(games))
    t0 = time.time()
    with ctx.Pool(n, initializer=_init_worker) as pool:
        it = pool.imap_unordered(play_game, games, chunksize=1)
        if progress:
            try:
                from tqdm import tqdm
                it = tqdm(it, total=len(games), desc="expert play", mininterval=5)
            except Exception:
                pass
        out = [r for r in it if r is not None]
    dt = time.time() - t0
    print(f"[alfworld] expert solved {len(out)}/{len(games)} games "
          f"in {dt:.0f}s ({dt / max(1, len(games)):.2f}s/game, {n} workers)")
    return out


def build_rows(record: dict) -> List[dict]:
    """One gold record -> one row per turn, in the shared per-turn column contract."""
    steps = record["steps"]
    n = len(steps)
    plan = [s["action"] for s in steps]
    rows: List[dict] = []
    for k in range(n):
        msgs: List[dict] = [{"role": "system", "content": ALFWORLD_SYSTEM}]
        # Ground-truth prefix: executed observations + the gold action.
        for j in range(k):
            msgs.append({"role": "user",
                         "content": _user_msg(steps[j]["obs"],
                                              steps[j]["admissible"])})
            msgs.append({"role": "assistant",
                         "content": f"<action>{steps[j]['action']}</action>"})
        user_k = _user_msg(steps[k]["obs"], steps[k]["admissible"])
        msgs.append({"role": "user", "content": user_k})
        if sum(len(m["content"]) for m in msgs) > MAX_PROMPT_CHARS:
            continue
        suffix = plan[k + 1:k + 4]
        rows.append({
            "content": msgs,
            # PI: the exact gold command.
            "pi_solution": steps[k]["action"],
            "pi_feedback": "",
            "problem": user_k,
            "answer": "",
            "data_source": "alfworld",
            "reward_model": {"style": "rule", "ground_truth": ""},
            "extra_info": {
                "id": f"{record['trial_id']}:{k}",
                "test_category": record["task_type"],
                "turn_index": k, "n_turns": n,
                "task_desc": record["task_desc"],
                "high_descs": record["high_descs"],
                "plan_suffix": suffix,
                "response_gold": f"<action>{steps[k]['action']}</action>",
                "seed": record["seed"],
            },
            "alfworld_game_file": record["game_file"],
            "alfworld_gold_prefix": json.dumps(plan[:k], ensure_ascii=False),
            "alfworld_gold_action": steps[k]["action"],
            "alfworld_gold_facts_hash": steps[k]["facts_hash"],
            "alfworld_gold_obs_next": steps[k]["obs_next"],
            "alfworld_step_index": k,
            "alfworld_n_steps": n,
            "alfworld_task_type": record["task_type"],
        })
    return rows


def _stats(records: List[dict], rows_by_split: Dict[str, List[dict]],
           games: int) -> dict:
    lens = sorted(len(r["steps"]) for r in records)

    def pct(p):
        return lens[min(len(lens) - 1, int(len(lens) * p))] if lens else 0

    per_tt = {}
    for r in records:
        d = per_tt.setdefault(r["task_type"],
                              {"games": 0, "expert_fail": 0, "turns": 0})
        d["games"] += 1
        d["turns"] += len(r["steps"])
    return {
        "n_games_total": games,
        "n_games_expert_solved": len(records),
        "n_games_expert_failed": games - len(records),
        "turns_per_game": {"p50": pct(0.5), "p95": pct(0.95), "max": lens[-1] if lens else 0},
        "per_task_type": per_tt,
        "rows": {k: len(v) for k, v in rows_by_split.items()},
        "prompt_chars": {
            k: (int(sum(len(m["content"]) for row in v for m in row["content"])
                    / max(1, len(v))) if v else 0)
            for k, v in rows_by_split.items()},
    }


def build(workers: int = 16, limit: int = 0, force: bool = False,
          splits: Sequence[str] = ("train", "dev", "test")) -> None:
    import pandas as pd

    from locd.data import alfworld_split
    from locd.paths import alfworld_parquet

    out_paths = {s: alfworld_parquet(s) for s in splits}
    if limit:
        out_paths = {s: p.replace(".parquet", ".smoke.parquet")
                     for s, p in out_paths.items()}
    if not force and any(os.path.exists(p) for p in out_paths.values()):
        raise SystemExit(f"[alfworld] refusing to overwrite existing parquet(s): "
                         f"{[p for p in out_paths.values() if os.path.exists(p)]}; "
                         f"pass --force")
    if not os.path.exists(alfworld_split.SPLIT_PATH):
        alfworld_split.build()

    import glob as _glob

    pattern = os.path.join(ALFWORLD_ROOT, "json_2.1.1", "train",
                           "*-*", "trial_*", "game.tw-pddl")
    games = sorted(_glob.glob(pattern))
    if limit:
        by_tt: Dict[str, List[str]] = {}
        for g in games:
            by_tt.setdefault(alfworld_split.trial_id(g).split("-")[0], []).append(g)
        pick: List[str] = []
        i = 0
        while len(pick) < limit:
            added = False
            for tt in sorted(by_tt):
                if i < len(by_tt[tt]):
                    pick.append(by_tt[tt][i]); added = True
                    if len(pick) >= limit:
                        break
            if not added:
                break
            i += 1
        games = pick
    records = collect_gold(games, workers=workers)
    rows_by_split: Dict[str, List[dict]] = {s: [] for s in splits}
    n_overflow = 0
    for rec in records:
        try:
            sp = alfworld_split.split_of(rec["trial_id"])
        except KeyError:
            sp = "train"
        if sp not in rows_by_split:
            continue
        n_all = len(rec["steps"])
        rs = build_rows(rec)
        n_overflow += n_all - len(rs)
        rows_by_split[sp] += rs
    for s in splits:
        df = pd.DataFrame(rows_by_split[s])
        os.makedirs(os.path.dirname(out_paths[s]), exist_ok=True)
        df.to_parquet(out_paths[s], index=False)
        print(f"[alfworld] wrote {out_paths[s]}: {len(df)} rows")
    stats = _stats(records, rows_by_split, len(games))
    stats["rows_dropped_prompt_overflow"] = n_overflow
    stats["max_prompt_chars"] = MAX_PROMPT_CHARS
    spath = os.path.join(os.path.dirname(out_paths[splits[0]]),
                         "alfworld_build_stats.json")
    with open(spath, "w") as fh:
        json.dump(stats, fh, indent=2)
    print(f"[alfworld] stats -> {spath}")
    print(json.dumps({k: v for k, v in stats.items()
                      if k in ("n_games_expert_solved", "n_games_expert_failed",
                               "rows", "rows_dropped_prompt_overflow",
                               "turns_per_game")}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0,
                    help="smoke build on N games (stratified across task types)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--splits", default="train,dev,test")
    a = ap.parse_args()
    build(workers=a.workers, limit=a.limit, force=a.force,
          splits=tuple(s for s in a.splits.split(",") if s))
