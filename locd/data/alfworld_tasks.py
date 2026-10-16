"""Game-level parquet for ALFWorld episode training (one row per game).

Splits: train / dev come from data/alfworld_split.py (train folder only; dev is
used for step selection); valid_seen / valid_unseen are the official folders.
train / dev keep only games the expert solved; validation splits keep every
game (success is the simulator's ``won``).

Usage
    PYTHONPATH=$REPO python -m locd.data.alfworld_tasks build \
        --splits train,dev,valid_seen,valid_unseen --workers 16
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Dict, List

from locd.paths import AGENT_DATA_DIR as AGENT_DIR  # noqa: E402
OFFICIAL_EVAL = ("valid_seen", "valid_unseen")


def _game_files(folder: str) -> List[str]:
    from locd.paths import ALFWORLD_ROOT

    pat = os.path.join(ALFWORLD_ROOT, "json_2.1.1", folder,
                       "*-*", "trial_*", "game.tw-pddl")
    return sorted(glob.glob(pat))


def _trial_id(game_file: str) -> str:
    parts = game_file.rstrip("/").split(os.sep)
    return "/".join(parts[-3:-1])


def _task_meta(game_file: str) -> Dict[str, object]:
    """task_desc / high_descs from the trial's human annotations (same source
    data/alfworld.py uses), plus the task type from the directory name.
    """
    trial_dir = os.path.dirname(game_file)
    task_desc, high = "", []
    try:
        with open(os.path.join(trial_dir, "traj_data.json")) as fh:
            anns = json.load(fh).get("turk_annotations") or {}
            first = (anns.get("anns") or [{}])[0]
            task_desc = str(first.get("task_desc") or "").strip()
            high = [str(d) for d in (first.get("high_descs") or [])]
    except Exception:
        pass
    return {
        "task_type": os.path.basename(os.path.dirname(
            os.path.dirname(game_file))).split("-")[0],
        "task_desc": task_desc,
        "high_descs": high,
    }


def gold_from_perturn() -> Dict[str, dict]:
    """{game_file: {gold_actions, gold_hashes}} from the per-turn parquets."""
    import pandas as pd

    out: Dict[str, dict] = {}
    for s in ("train", "dev", "test"):
        p = os.path.join(AGENT_DIR, f"alfworld_all_{s}.parquet")
        if not os.path.exists(p):
            continue
        df = pd.read_parquet(p)
        df = df.sort_values(["alfworld_game_file", "alfworld_step_index"])
        for gf, g in df.groupby("alfworld_game_file", sort=True):
            g = g.sort_values("alfworld_step_index")
            out[str(gf)] = {
                "gold_actions": [str(a) for a in g["alfworld_gold_action"]],
                "gold_hashes": [str(h) for h in g["alfworld_gold_facts_hash"]],
                "gold_obs": [str(o) for o in g["alfworld_gold_obs_next"]],
            }
    return out


def _replay_projected(arg):
    """Worker: one reset + k steps, recording the projected state hash per gold action."""
    game_file, actions = arg
    try:
        import locd.data.alfworld_episode as ae

        cache, order = {}, []
        env = ae._get_env(cache, order, game_file)
        env.reset()
        hashes = []
        won = False
        for a in actions:
            obs, _, dones, infos = env.step([str(a)])
            hashes.append(ae.state_hash(infos["facts"][0]))
            won = bool(infos["won"][0])
            if dones[0]:
                break
        try:
            env.close()
        except Exception:
            pass
        return game_file, hashes, won, ""
    except Exception as e:  # noqa: BLE001
        return game_file, [], False, f"{type(e).__name__}: {e}"


def _pool_init():
    import locd.data.alfworld_episode as ae
    ae._worker_init()


def recompute_gold_hashes(gold: Dict[str, dict], workers: int = 16
                          ) -> Dict[str, dict]:
    """Re-derive gold_hashes under the episode-mode projection. Games whose recorded
    expert plan no longer wins are dropped.
    """
    import multiprocessing as mp

    items = [(gf, d["gold_actions"]) for gf, d in gold.items()
             if d["gold_actions"]]
    ctx = mp.get_context("spawn")
    out: Dict[str, dict] = {}
    n_lost = n_err = 0
    with ctx.Pool(max(1, workers), initializer=_pool_init) as pool:
        it = pool.imap_unordered(_replay_projected, items, chunksize=4)
        try:
            from tqdm import tqdm
            it = tqdm(it, total=len(items), desc="gold replay (projected)",
                      mininterval=10)
        except Exception:
            pass
        for gf, hashes, won, err in it:
            if err:
                n_err += 1
                continue
            if not won or len(hashes) != len(gold[gf]["gold_actions"]):
                n_lost += 1
                continue
            out[gf] = {"gold_actions": gold[gf]["gold_actions"],
                       "gold_hashes": hashes,
                       "gold_obs": gold[gf].get("gold_obs") or []}
    print(f"[alfworld_tasks] projected gold: {len(out)}/{len(items)} games "
          f"(replay no longer won: {n_lost}, errors: {n_err})")
    return out


def task_row(task: dict) -> dict:
    """Parquet row for one game. The initial observation is not stored; the rollout
    asks the simulator for it.
    """
    tid = str(task["trial_id"])
    gold = task["gold_actions"]
    return {
        # Minimal prompt for verl's dataloader; the episode path rebuilds the real one.
        "content": [{"role": "user", "content": str(task.get("task_desc") or
                                                    task["task_type"])}],
        "pi_solution": gold[0] if gold else "",
        "pi_feedback": "",
        "problem": str(task.get("task_desc") or task["task_type"]),
        "answer": "",
        "data_source": "alfworld",
        "reward_model": {"style": "rule", "ground_truth": ""},
        "extra_info": {"id": f"{tid}:task", "test_category": task["task_type"],
                       "n_turns": len(gold), "task_level": True},
        "alfworld_game_file": str(task["game_file"]),
        "alfworld_trial_id": tid,
        "alfworld_task_type": str(task["task_type"]),
        "alfworld_step_index": 0,
        "alfworld_gold_prefix": "[]",
        "alfworld_gold_action": gold[0] if gold else "",
        "alfworld_gold_facts_hash": (task["gold_hashes"][0]
                                     if task["gold_hashes"] else ""),
        "alfworld_gold_obs_next": "",
        "alfworld_n_steps": len(gold),
        "alfworld_task_json": json.dumps(task, ensure_ascii=False),
    }


def build_split(split: str, gold: Dict[str, dict], out_path: str) -> int:
    import pandas as pd

    from locd.data.alfworld_split import ids_for

    if split in OFFICIAL_EVAL:
        games = _game_files(split)
        require_gold = False
    else:
        wanted = set(ids_for(split))
        games = [g for g in _game_files("train") if _trial_id(g) in wanted]
        require_gold = True

    tasks: List[dict] = []
    n_nogold = 0
    for gf in games:
        g = gold.get(gf) or {"gold_actions": [], "gold_hashes": [],
                             "gold_obs": []}
        if require_gold and not g["gold_actions"]:
            n_nogold += 1
            continue
        meta = _task_meta(gf)
        tasks.append({
            "trial_id": _trial_id(gf), "game_file": gf,
            "task_type": meta["task_type"], "task_desc": meta["task_desc"],
            "high_descs": meta["high_descs"],
            "gold_actions": g["gold_actions"], "gold_hashes": g["gold_hashes"],
            "gold_obs": g.get("gold_obs") or [],
        })
    out = pd.DataFrame([task_row(t) for t in tasks])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    out.to_parquet(out_path)
    n_gold = sum(1 for t in tasks if t["gold_actions"])
    print(f"[alfworld_tasks] {split}: games={len(games)} rows={len(out)} "
          f"(with_expert={n_gold}, no_expert_dropped={n_nogold}) -> {out_path}")
    return len(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build", "stats"))
    ap.add_argument("--splits", default="train,dev,valid_seen,valid_unseen")
    ap.add_argument("--out_dir", default=AGENT_DIR)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--raw_hashes", action="store_true",
                    help="skip the projected-hash replay (debug only: the "
                         "episode judge would then never match)")
    args = ap.parse_args()

    gold = gold_from_perturn()
    print(f"[alfworld_tasks] expert trajectories available: {len(gold)} games")
    if args.cmd == "stats":
        from locd.data.alfworld_split import ids_for
        for s in ("train", "dev", "test"):
            ids = set(ids_for(s))
            games = [g for g in _game_files("train") if _trial_id(g) in ids]
            n = sum(1 for g in games if gold.get(g))
            print(f"  split {s:12s}: {len(games):5d} games, with_expert={n:5d}")
        for s in OFFICIAL_EVAL:
            print(f"  official {s:9s}: {len(_game_files(s)):5d} games")
        return 0

    if not args.raw_hashes:
        # gold_hashes must use the same projection as the episode judge.
        gold = recompute_gold_hashes(gold, workers=args.workers)

    for s in [x.strip() for x in args.splits.split(",") if x.strip()]:
        out = os.path.join(args.out_dir, f"alfworld_task_{s}.parquet")
        if os.path.exists(out) and not args.force:
            print(f"[alfworld_tasks] {out} exists (use --force)")
            continue
        build_split(s, gold, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
