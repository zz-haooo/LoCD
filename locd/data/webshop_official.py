"""Official WebShop split (by goal index) and the goal-level task parquet.

test = goals 0..499, dev = 500..1499, train = 1500.., as in the WebShop release.
Test keeps all 500 goals (episode scoring needs no expert trajectory; prompt0
of expert-less goals comes from the simulator); train / dev need gold.

Usage:
    PYTHONPATH=$REPO $LOCD_WEBSHOP_ENV/bin/python \
        -m locd.data.webshop_official build --splits train,dev,test
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List

# Official index ranges (half-open), from the WebShop release. `dev` is the
# release's 'eval'.
OFFICIAL: Dict[str, range] = {
    "test": range(0, 500),
    "dev": range(500, 1500),
    "train": range(1500, 12087),
}
N_GOALS_TOTAL = 12087
from locd.paths import DATA_DIR as OUT_DIR  # noqa: E402


def split_of(goal_id: int) -> str:
    for k, r in OFFICIAL.items():
        if int(goal_id) in r:
            return k
    raise KeyError(goal_id)


def gold_tasks() -> Dict[int, dict]:
    import pandas as pd

    from locd.data.webshop_tasks import task_from_group
    from locd.paths import webshop_parquet

    out: Dict[int, dict] = {}
    for s in ("train", "dev", "test"):
        df = pd.read_parquet(webshop_parquet(s))
        df = df.sort_values(["webshop_goal_id", "webshop_step_index"])
        for gid, g in df.groupby("webshop_goal_id", sort=True):
            gid = int(gid)
            if gid in out:
                raise RuntimeError(f"goal {gid} appears in two splits")
            out[gid] = task_from_group(gid, g.sort_values("webshop_step_index"))
    return out


def _manifest() -> Dict[int, dict]:
    from locd.paths import WEBSHOP_MANIFEST
    return {int(g["goal_id"]): g for g in json.load(open(WEBSHOP_MANIFEST))}


def prompt0_via_env(goal_ids: List[int]) -> Dict[int, List[dict]]:
    """{goal_id: [system, user(initial page)]} built from the live simulator
    (same construction as data/webshop.py for k=0).
    """
    if not goal_ids:
        return {}
    from locd.core.prompts.webshop import WEBSHOP_SYSTEM
    from locd.data.webshop import _norm, _user_msg
    from locd.data.webshop_judge_service import _get_env

    env = _get_env()
    out: Dict[int, List[dict]] = {}
    for gid in goal_ids:
        env.reset(session=int(gid))
        acts = env.get_available_actions()
        adm = sorted({_norm(c) for c in acts.get("clickables", []) if _norm(c)})
        out[int(gid)] = [
            {"role": "system", "content": WEBSHOP_SYSTEM},
            {"role": "user", "content": _user_msg(env.observation, adm)},
        ]
    return out


def verify_prompt0(gold: Dict[int, dict], n: int = 20) -> None:
    """Cross-check the env-built prompt0 against the parquet one."""
    ids = [g for g in sorted(gold) if g in OFFICIAL["test"]][:n]
    if not ids:
        print("[webshop_official] verify_prompt0: no overlap to check")
        return
    built = prompt0_via_env(ids)
    bad = []
    for gid in ids:
        a = json.dumps(built[gid], sort_keys=True)
        b = json.dumps([dict(m) for m in gold[gid]["prompt0"]], sort_keys=True)
        if a != b:
            bad.append(gid)
    if bad:
        raise AssertionError(
            f"env-built prompt0 differs from the parquet on {len(bad)}/{len(ids)} "
            f"goals (e.g. {bad[:5]}) -- the expert-less test goals would carry a "
            f"different first page than every other goal. Fix before building.")
    print(f"[webshop_official] verify_prompt0: {len(ids)}/{len(ids)} identical")


def build_split(split: str, gold: Dict[int, dict], out_path: str,
                allow_no_expert: bool) -> int:
    import pandas as pd

    from locd.data.webshop_tasks import task_row

    rng = OFFICIAL[split]
    have = [g for g in rng if g in gold]
    missing = [g for g in rng if g not in gold]
    tasks = [gold[g] for g in have]

    if allow_no_expert and missing:
        man = _manifest()
        env_p0 = prompt0_via_env(missing)
        for g in missing:
            m = man[g]
            tasks.append({
                "goal_id": int(g),
                "instruction": str(m.get("instruction") or ""),
                "category": str(m.get("top_category") or "unknown"),
                "gold_actions": [], "gold_obs": [], "gold_urls": [], "n_turns": 0,
                "prompt0": env_p0[int(g)],
            })
    elif missing:
        print(f"[webshop_official] {split}: dropping {len(missing)} goals with no "
              f"expert trajectory (training needs gold)")

    tasks.sort(key=lambda t: int(t["goal_id"]))
    out = pd.DataFrame([task_row(t) for t in tasks])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    out.to_parquet(out_path)
    n_gold = sum(1 for t in tasks if t["gold_actions"])
    print(f"[webshop_official] {split}: official_range={len(rng)} rows={len(out)} "
          f"(with_expert={n_gold}, expert_less={len(out) - n_gold}) -> {out_path}")
    return len(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build", "stats"))
    ap.add_argument("--splits", default="train,dev,test")
    ap.add_argument("--out_dir", default=OUT_DIR)
    ap.add_argument("--verify_n", type=int, default=20)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    gold = gold_tasks()
    print(f"[webshop_official] goals with an expert trajectory: {len(gold)} / "
          f"{N_GOALS_TOTAL}")
    if args.cmd == "stats":
        for k, r in OFFICIAL.items():
            n = sum(1 for g in r if g in gold)
            print(f"  official {k:5s}: {len(r):5d} goals, with_expert={n:5d} "
                  f"({n / len(r) * 100:.1f}%)")
        return 0

    splits = [s.strip() for s in args.splits.split(",") if s.strip()]
    if "test" in splits:
        verify_prompt0(gold, args.verify_n)
    for s in splits:
        out = os.path.join(args.out_dir, f"webshop_task_off_{s}.parquet")
        if os.path.exists(out) and not args.force:
            print(f"[webshop_official] {out} exists (use --force)")
            continue
        build_split(s, gold, out, allow_no_expert=(s == "test"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
