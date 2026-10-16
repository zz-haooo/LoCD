"""Partition of the ALFWorld train-folder games into train / dev / test.

* The unit is the game (trial directory), stratified by the six task types.
* 70/15/15 over all 3,553 train games; valid_seen / valid_unseen never enter.
* Written once, then immutable (`build` refuses to overwrite).
"""
from __future__ import annotations

import glob
import json
import os
import random
from typing import Dict, List, Sequence

from locd.paths import AGENT_DATA_DIR, ALFWORLD_ROOT

SPLIT_PATH = os.path.join(AGENT_DATA_DIR, "alfworld_split.json")
TASK_TYPES = (
    "pick_and_place_simple",
    "look_at_obj_in_light",
    "pick_clean_then_place_in_recep",
    "pick_cool_then_place_in_recep",
    "pick_heat_then_place_in_recep",
    "pick_two_obj_and_place",
)
FRACTIONS = {"train": 0.70, "dev": 0.15, "test": 0.15}
SEED = 20260913


def trial_id(game_file: str) -> str:
    """``<task_type>-<obj>-..-<id>/<trial_dir>`` -- unique and stable."""
    parts = game_file.rstrip("/").split(os.sep)
    return "/".join(parts[-3:-1])


def _all_task_ids() -> Dict[str, List[str]]:
    """Game ids per task type, from the train split of json_2.1.1."""
    import yaml

    out: Dict[str, List[str]] = {t: [] for t in TASK_TYPES}
    pattern = os.path.join(ALFWORLD_ROOT, "json_2.1.1", "train",
                           "*-*", "trial_*", "game.tw-pddl")
    for g in sorted(glob.glob(pattern)):
        tt = os.path.basename(os.path.dirname(os.path.dirname(g))).split("-")[0]
        if tt not in out:
            continue
        with open(g) as fh:
            if not yaml.safe_load(fh).get("solvable"):
                continue
        out[tt].append(trial_id(g))
    return out


def build(path: str = SPLIT_PATH, force: bool = False) -> dict:
    if os.path.exists(path) and not force:
        raise SystemExit(
            f"[alfworld-split] {path} already exists. Overwriting it would "
            f"invalidate every number reported against it; pass force=True "
            f"only if you intend that.")
    per_tt = _all_task_ids()
    split: Dict[str, List[str]] = {"train": [], "dev": [], "test": []}
    for tt in TASK_TYPES:
        ids = list(per_tt[tt])
        # Seeded per task type so adding one later cannot reshuffle the rest.
        random.Random(f"{SEED}:{tt}").shuffle(ids)
        n = len(ids)
        n_tr = int(round(FRACTIONS["train"] * n))
        n_dev = int(round(FRACTIONS["dev"] * n))
        split["train"] += ids[:n_tr]
        split["dev"] += ids[n_tr:n_tr + n_dev]
        split["test"] += ids[n_tr + n_dev:]
    for k in split:
        split[k] = sorted(split[k])
    assert not (set(split["train"]) & set(split["dev"]))
    assert not (set(split["train"]) & set(split["test"]))
    assert not (set(split["dev"]) & set(split["test"]))
    assert sum(len(v) for v in split.values()) == sum(len(v) for v in per_tt.values())
    meta = {"seed": SEED, "fractions": FRACTIONS,
            "n": {k: len(v) for k, v in split.items()},
            "per_task_type": {
                tt: {k: sum(1 for i in split[k] if i.split("-")[0] == tt)
                     for k in split}
                for tt in TASK_TYPES}}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        json.dump({"meta": meta, "split": split}, fh, indent=2)
    print(f"[alfworld-split] wrote {path}: {meta['n']}")
    return split


_CACHE: Dict[str, Dict[str, set]] = {}


def load(path: str = SPLIT_PATH) -> Dict[str, set]:
    """{'train': {ids}, 'dev': {ids}, 'test': {ids}}."""
    if path not in _CACHE:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{path} missing -- run "
                f"`python -m locd.data.alfworld_split build`")
        d = json.load(open(path))["split"]
        _CACHE[path] = {k: set(v) for k, v in d.items()}
    return _CACHE[path]


def split_of(task_id: str, path: str = SPLIT_PATH) -> str:
    s = load(path)
    for k in ("train", "dev", "test"):
        if task_id in s[k]:
            return k
    raise KeyError(task_id)


def ids_for(split: str, task_types: Sequence[str] = TASK_TYPES,
            path: str = SPLIT_PATH) -> List[str]:
    """Game ids of one split, optionally restricted to some task types."""
    s = load(path)
    if split not in s:
        raise ValueError(f"split must be train|dev|test, got {split!r}")
    return sorted(i for i in s[split] if i.split("-")[0] in tuple(task_types))


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "build":
        build(force="--force" in sys.argv)
    else:
        s = load()
        print(json.dumps({k: len(v) for k, v in s.items()}, indent=2))
