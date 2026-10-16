"""Goal-level parquet for WebShop episode training (one row per goal).

The prompt is the system message plus step 0's observation; everything after
that is produced by the model during training. `webshop_task_json` carries the
full gold episode.

Usage:
    PYTHONPATH=$REPO python -m locd.data.webshop_tasks [--splits train,dev,test]
"""
from __future__ import annotations

import argparse
import json
import os

import pandas as pd

from locd.paths import webshop_parquet


def task_from_group(gid: int, g) -> dict:
    """Gold episode dict for one goal, from its per-turn rows (sorted by step)."""
    ei = dict(g.iloc[0]["extra_info"])
    content = list(g.iloc[0]["content"])
    return {
        "goal_id": int(gid),
        "instruction": str(ei.get("task_desc") or ""),
        "category": str(ei.get("test_category") or "unknown"),
        "gold_actions": [str(a) for a in g["pi_solution"]],
        "gold_obs": [str(o) for o in g["webshop_gold_obs_next"]],
        "gold_urls": [str(u) for u in g["webshop_gold_url_next"]],
        "n_turns": int(len(g)),
        "prompt0": [dict(m) for m in content],
    }


def task_row(task: dict) -> dict:
    """Parquet row for one goal-level task."""
    gid = int(task["goal_id"])
    content = [dict(m) for m in task["prompt0"]]
    gold_a = task["gold_actions"]
    return {
        "content": content,
        "pi_solution": gold_a[0] if gold_a else "",
        "pi_feedback": "",
        "problem": task["instruction"],
        "answer": "",
        "data_source": "webshop",
        "reward_model": {"style": "rule", "ground_truth": ""},
        "extra_info": {"id": f"webshop_g{gid}:task", "test_category": task["category"],
                       "n_turns": task["n_turns"], "task_level": True},
        "webshop_goal_id": gid,
        "webshop_step_index": 0,
        "webshop_gold_prefix": "[]",
        "webshop_gold_obs_next": task["gold_obs"][0] if task["gold_obs"] else "",
        "webshop_gold_url_next": task["gold_urls"][0] if task["gold_urls"] else "",
        "webshop_task_json": json.dumps(task, ensure_ascii=False),
    }


def build_split(split: str, out_path: str) -> int:
    df = pd.read_parquet(webshop_parquet(split))
    df = df.sort_values(["webshop_goal_id", "webshop_step_index"]).reset_index(drop=True)
    rows = []
    for gid, g in df.groupby("webshop_goal_id", sort=True):
        g = g.sort_values("webshop_step_index")
        rows.append(task_row(task_from_group(int(gid), g)))
    out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    out.to_parquet(out_path)
    print(f"[webshop_tasks] {split}: {len(out)} goals -> {out_path}")
    return len(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="train,dev,test")
    from locd.paths import DATA_DIR
    ap.add_argument("--out_dir", default=DATA_DIR)
    args = ap.parse_args()
    for split in args.splits.split(","):
        build_split(split.strip(),
                    os.path.join(args.out_dir, f"webshop_task_{split.strip()}.parquet"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
