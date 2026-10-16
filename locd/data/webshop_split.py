"""Write-once stratified 70/15/15 split of the WebShop goals (per-turn builder)."""
from __future__ import annotations

import json
import os
import random
from collections import defaultdict

from locd.paths import WEBSHOP_MANIFEST

SPLIT_FILE = os.path.join(os.path.dirname(WEBSHOP_MANIFEST), "webshop_split.json")
RATIOS = {"train": 0.70, "dev": 0.15, "test": 0.15}
SEED = 20260915


def build(force: bool = False) -> None:
    if os.path.exists(SPLIT_FILE) and not force:
        print(f"[split] {SPLIT_FILE} exists; refusing to overwrite "
              f"(pass force=True to rebuild)")
        return
    goals = json.load(open(WEBSHOP_MANIFEST))
    by_cat = defaultdict(list)
    for g in goals:
        by_cat[g["top_category"] or "unknown"].append(g["goal_id"])
    rng = random.Random(SEED)
    split = {"train": [], "dev": [], "test": []}
    for cat in sorted(by_cat):
        ids = sorted(by_cat[cat])
        rng.shuffle(ids)
        n = len(ids)
        n_train = round(n * RATIOS["train"])
        n_dev = round(n * RATIOS["dev"])
        split["train"] += ids[:n_train]
        split["dev"] += ids[n_train:n_train + n_dev]
        split["test"] += ids[n_train + n_dev:]
    for k in split:
        split[k] = sorted(split[k])
    with open(SPLIT_FILE, "w") as f:
        json.dump(split, f)
    print(f"[split] {len(goals)} goals / {len(by_cat)} categories -> "
          f"train={len(split['train'])} dev={len(split['dev'])} "
          f"test={len(split['test'])} ({SPLIT_FILE})")


if __name__ == "__main__":
    import sys
    build(force="--force" in sys.argv)
