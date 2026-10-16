"""WebShop per-turn dataset builder (runs under the WebShop env's python).

Subcommands:
  manifest   dump every goal (id, asin, instruction, options, price cap)
  build      scripted-expert trajectory per goal (kept only if reward == 1.0)
             -> one row per turn
  selfcheck  consistency checks on the produced parquet

The scripted expert searches with a cleaned instruction, locates the goal asin
across up to 4 result pages, clicks the required options and buys.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import re
import sys
from typing import List, Optional


_LOCD_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _LOCD_ROOT not in sys.path:
    sys.path.insert(0, _LOCD_ROOT)

MAX_PROMPT_CHARS = 24_000
PAST_OBS_CHARS = 600  # past pages are truncated; the current page carries the state
MAX_RESULT_PAGES = 4


def make_env():
    from locd.paths import WEBSHOP_JAVA_HOME, WEBSHOP_PACKAGE_ROOT
    os.environ.setdefault("JAVA_HOME", WEBSHOP_JAVA_HOME)
    sys.path.insert(0, WEBSHOP_PACKAGE_ROOT)
    import web_agent_site.engine.engine as E
    from pyserini.search.lucene import LuceneSearcher

    from locd.paths import WEBSHOP_INDEX, WEBSHOP_RAW_DIR

    E.init_search_engine = lambda num_products=None: LuceneSearcher(WEBSHOP_INDEX)
    from web_agent_site.envs import WebAgentTextEnv

    return WebAgentTextEnv(
        observation_mode="text",
        file_path=os.path.join(WEBSHOP_RAW_DIR, "items_human.json"),
        attr_path=os.path.join(WEBSHOP_RAW_DIR, "items_ins_v2_human.json"),
        human_goals=True,
    )


def _norm(s) -> str:
    return str(s).lower().strip()


def clean_instruction(text: str) -> str:
    """Learnable 'what a person would type' query from the instruction."""
    t = _norm(text)
    t = re.split(r",? and price lower than|price lower than|under \d", t)[0]
    t = re.split(r",? (and )?(with )?(color|size|style|material|pattern)\s*:", t)[0]
    t = re.sub(r"^(i would like to buy|i'm looking for|find me|i need|please find me)\s*(a|an|the)?\s*", "", t)
    t = t.replace("please", "").replace("that is", "").replace("which is", "")
    t = re.sub(r"[^a-z0-9 ]", " ", t)
    words = [w for w in t.split() if len(w) > 1]
    while words and words[-1] in {"and", "it", "one", "with", "for"}:
        words.pop()
    return " ".join(words)


def _search_queries(goal) -> List[str]:
    cands = [clean_instruction(goal["instruction_text"])]
    raw = _norm(goal["instruction_text"])
    if raw and raw != cands[0]:
        cands.append(raw)
    q = _norm(goal.get("query", ""))
    if q and q not in cands:
        cands.append(q)
    return cands


def expert_trajectory_full(env, goal_idx: int) -> Optional[List[dict]]:
    goal = env.server.goals[goal_idx]
    env.reset(session=goal_idx)

    def admissible():
        acts = env.get_available_actions()
        return sorted({_norm(c) for c in acts.get("clickables", []) if _norm(c)})

    def do(action, steps):
        pre_obs, clicks = env.observation, admissible()
        obs, r, done, _ = env.step(action)
        steps.append({"obs": pre_obs, "admissible": clicks,
                      "action": action, "obs_next": obs,
                      "url_next": env.browser.current_url})
        return obs, float(r), bool(done)

    steps: List[dict] = []
    asin_l = _norm(goal["asin"])
    clicked = False
    for q in _search_queries(goal):
        obs, r, done = do(f"search[{q}]", steps)
        if done:
            return None
        for _page in range(MAX_RESULT_PAGES):
            clicks = admissible()
            if asin_l in clicks:
                obs, r, done = do(f"click[{asin_l}]", steps)
                clicked = True
                break
            if "next >" in clicks:
                obs, r, done = do("click[next >]", steps)
            else:
                break
        if clicked:
            break
        if "back to search" in admissible():
            env.step("click[back to search]")
    if not clicked:
        return None

    goal_opts = goal.get("goal_options") or {}
    opt_values = (list(goal_opts.values()) if isinstance(goal_opts, dict)
                  else list(goal_opts))
    done, r = False, 0.0
    for val in opt_values:
        if done:
            return None
        clicks = admissible()
        v = _norm(val)
        target = v if v in clicks else next(
            (c for c in clicks if v in c or c in v), None)
        if target is None:
            return None
        obs, r, done = do(f"click[{target}]", steps)
    if not done:
        clicks = admissible()
        if "buy now" not in clicks:
            return None
        obs, r, done = do("click[Buy Now]", steps)
    if not done or r < 0.999:
        return None
    return steps


def _user_msg(obs: str, admissible: List[str]) -> str:
    acts = ", ".join(admissible[:60])
    return (f"{obs}\n\nYour admissible actions of the current situation are: "
            f"[{acts}].\nYou may also type a search query as "
            f"search[...]. Give exactly ONE action inside <action> </action> "
            f"tags.")


def build_rows(goal: dict, goal_idx: int, steps: List[dict]) -> List[dict]:
    from locd.core.prompts.webshop import WEBSHOP_SYSTEM

    n = len(steps)
    plan = [s["action"] for s in steps]
    instruction = goal["instruction_text"]
    top_cat = str(goal.get("product_category") or "unknown").split("\u203a")[0].strip()
    rows: List[dict] = []
    for k in range(n):
        msgs = [{"role": "system", "content": WEBSHOP_SYSTEM}]
        for j in range(k):
            past_obs = steps[j]["obs"][:PAST_OBS_CHARS]
            msgs.append({"role": "user", "content": _user_msg(past_obs, steps[j]["admissible"])})
            msgs.append({"role": "assistant",
                         "content": f"<action>{steps[j]['action']}</action>"})
        user_k = _user_msg(steps[k]["obs"], steps[k]["admissible"])
        msgs.append({"role": "user", "content": user_k})
        if sum(len(m["content"]) for m in msgs) > MAX_PROMPT_CHARS:
            continue
        rows.append({
            "content": msgs,
            "pi_solution": steps[k]["action"],
            "pi_feedback": "",
            "problem": user_k,
            "answer": "",
            "data_source": "webshop",
            "reward_model": {"style": "rule", "ground_truth": ""},
            "extra_info": {
                "id": f"webshop_g{goal_idx}:{k}",
                "test_category": top_cat,
                "turn_index": k, "n_turns": n,
                "task_desc": instruction,
                "high_descs": plan[:k],
                "plan_suffix": plan[k + 1:k + 4],
                "response_gold": f"<action>{steps[k]['action']}</action>",
                "seed": 208590000 + goal_idx,
            },
            "webshop_goal_id": goal_idx,
            "webshop_step_index": k,
            "webshop_gold_prefix": json.dumps(plan[:k], ensure_ascii=False),
            "webshop_gold_obs_next": steps[k]["obs_next"],
            "webshop_gold_url_next": steps[k]["url_next"],
        })
    return rows


def cmd_manifest(args):
    from locd.paths import WEBSHOP_MANIFEST

    env = make_env()
    goals = []
    for i, g in enumerate(env.server.goals):
        goals.append({
            "goal_id": i, "asin": g["asin"],
            "instruction": g["instruction_text"],
            "category": str(g.get("product_category") or ""),
            "top_category": str(g.get("product_category") or "unknown").split("\u203a")[0].strip(),
            "goal_options": g.get("goal_options"),
            "price_upper": g.get("price_upper"),
            "query": g.get("query"),
        })
    with open(WEBSHOP_MANIFEST, "w") as f:
        json.dump(goals, f, ensure_ascii=False)
    print(f"[manifest] {len(goals)} goals -> {WEBSHOP_MANIFEST}")


def _build_shard(args):
    goal_ids, split = args
    env = _SHARD_ENV[0]
    rows = []
    n_fail = 0
    for gi in goal_ids:
        steps = expert_trajectory_full(env, gi)
        if steps is None:
            n_fail += 1
            continue
        rows.extend(build_rows(env.server.goals[gi], gi, steps))
    return rows, n_fail


_SHARD_ENV: List = []


def _shard_init():
    """Each worker loads its own env: the Lucene/JVM state does not survive fork."""
    if not _SHARD_ENV:
        _SHARD_ENV.append(make_env())


def cmd_build(args):
    import pandas as pd
    from locd.paths import WEBSHOP_MANIFEST, webshop_parquet

    split_file = os.path.join(os.path.dirname(WEBSHOP_MANIFEST), "webshop_split.json")
    split = json.load(open(split_file))[args.split]
    out = webshop_parquet(args.split)
    if os.path.exists(out) and not args.force:
        print(f"[build] {out} exists (use --force to rebuild)")
        return

    n_proc = max(1, args.workers)
    shards = [split[i::n_proc] for i in range(n_proc)]
    ctx = mp.get_context("spawn")
    with ctx.Pool(n_proc, initializer=_shard_init) as pool:
        results = pool.map(_build_shard, [(shard, args.split) for shard in shards])
    rows, fails = [], 0
    for r, nf in results:
        rows.extend(r)
        fails += nf
    df = pd.DataFrame(rows)
    df.to_parquet(out)
    print(f"[build] {args.split}: goals={len(split)} expert_fail={fails} "
          f"rows={len(df)} -> {out}")


def cmd_selfcheck(args):
    import pandas as pd
    from locd.data.webshop_judge import extract_action
    from locd.paths import webshop_parquet

    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")

    df = pd.read_parquet(webshop_parquet("train"))
    check("rows non-empty", len(df) > 1000, f"n={len(df)}")
    check("data_source all webshop", (df.data_source == "webshop").all())
    gold = df.extra_info.map(lambda e: extract_action(e["response_gold"]))
    check("gold extractable", gold.notna().all() and (gold.str.len() > 0).all())
    check("verifier columns present",
          {"webshop_goal_id", "webshop_gold_prefix", "webshop_gold_obs_next"}
          <= set(df.columns))
    check("prompt budget", df.content.map(
        lambda m: sum(len(x["content"]) for x in m)).max() <= MAX_PROMPT_CHARS)
    ids = {s: set(pd.read_parquet(webshop_parquet(s)).webshop_goal_id)
           for s in ("train", "dev", "test")}
    check("splits disjoint", not (ids["train"] & ids["dev"])
          and not (ids["train"] & ids["test"]) and not (ids["dev"] & ids["test"]))
    print("[selfcheck]", "ALL OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("manifest")
    b = sub.add_parser("build")
    b.add_argument("--split", default="train", choices=("train", "dev", "test"))
    b.add_argument("--workers", type=int, default=8)
    b.add_argument("--force", action="store_true")
    sub.add_parser("selfcheck")
    args = ap.parse_args()
    {"manifest": cmd_manifest, "build": cmd_build,
     "selfcheck": cmd_selfcheck}[args.cmd](args)


if __name__ == "__main__":
    main()
