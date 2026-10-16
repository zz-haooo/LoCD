"""Per-turn execution-based judge for ALFWorld.

A turn is correct iff executing the model's action from the gold prefix leaves
the world in the same state (facts hash + observation) as the gold action. This
accepts paraphrases and equivalent actions and rejects exploration that goes
nowhere. Gold facts hashes are recorded at build time (data/alfworld.py).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_ACTION = re.compile(r"<action>\s*(.*?)\s*</action>", re.DOTALL)

_CACHE: Dict[str, Tuple[float, str]] = {}
_CACHE_CAP = 100_000

_MAX_REPLAY_STEPS = 200


def extract_action(response: str) -> Tuple[Optional[str], str]:
    """Model text -> (action, source), source in {"tag", "line", "none"}.
    <think> blocks are stripped first so a candidate inside the reasoning is not graded.
    """
    text = _THINK.sub("", response or "").strip()
    if not text:
        return None, "none"
    m = _ACTION.findall(text)
    if m:
        a = m[-1].strip()
        return (a, "tag") if a else (None, "none")
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if lines:
        return lines[-1].strip(), "line"
    return None, "none"


def _package_parent() -> str:
    from locd.paths import ALFWORLD_PACKAGE_PARENT

    return ALFWORLD_PACKAGE_PARENT


def _alfworld_root() -> str:
    from locd.paths import ALFWORLD_ROOT

    return ALFWORLD_ROOT


def _init_worker(package_parent: str) -> None:
    """Runs once per pool worker: import the env stack, start the game cache."""
    global _ENV_CACHE, _ENV_ORDER, _COUNTER
    import sys

    # Must be set before any alfworld import (alfworld/info.py reads it at import time).
    os.environ.setdefault("ALFWORLD_DATA",
                          _alfworld_root())
    if package_parent not in sys.path:
        sys.path.insert(0, package_parent)
    import textworld  # noqa: F401  (fails fast if textworld is missing)

    _ENV_CACHE = {}
    _ENV_ORDER = []
    _COUNTER = 0


def _canonical_facts(facts) -> List[str]:
    """Fact set -> sorted list of rendered propositions (order-independent)."""
    out = []
    for f in facts:
        try:
            args = ",".join(a.name for a in f.arguments)
        except Exception:
            args = ",".join(str(a) for a in f.arguments)
        out.append(f"{f.name}({args})")
    return sorted(out)


def _facts_hash(facts) -> str:
    blob = json.dumps(_canonical_facts(facts))
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]


def _get_env(game_file: str, cache_cap: int = 16):
    """One env per game, LRU-evicted. Loading is ~1.5 s; a replay is ~10 ms."""
    global _ENV_CACHE, _ENV_ORDER, _COUNTER
    import textworld
    import textworld.gym
    from alfworld.agents.environment.alfred_tw_env import (
        AlfredDemangler, AlfredInfos)

    env = _ENV_CACHE.get(game_file)
    if env is not None:
        return env
    while len(_ENV_ORDER) >= cache_cap:
        old = _ENV_ORDER.pop(0)
        e = _ENV_CACHE.pop(old, None)
        if e is not None:
            try:
                e.close()
            except Exception:
                pass
    from locd.paths import resolve_alfworld_game

    req = textworld.EnvInfos(won=True, admissible_commands=True, facts=True)
    env_id = textworld.gym.register_games(
        [resolve_alfworld_game(game_file)], req, batch_size=1, asynchronous=False,
        max_episode_steps=_MAX_REPLAY_STEPS,
        wrappers=[AlfredDemangler, AlfredInfos])
    env = textworld.gym.make(env_id)
    _COUNTER += 1
    _ENV_CACHE[game_file] = env
    _ENV_ORDER.append(game_file)
    return env


def _judge_one(task: dict) -> dict:
    """Worker-side: replay prefix, execute action, compare (facts, obs)."""
    action = task.get("action")
    if not action:
        return {"reward": 0.0, "feedback": task.get("no_action_feedback", ""),
                "source": "none"}
    try:
        env = _get_env(task["game_file"])
        env.reset()
        prefix = task.get("gold_prefix") or []
        if len(prefix) + 1 > _MAX_REPLAY_STEPS:
            return {"reward": 0.0, "feedback": "judge refused: prefix too long",
                    "source": "err"}
        for cmd in prefix:
            env.step([cmd])
        obs_after, _, _, infos = env.step([action])
        got = _facts_hash(infos["facts"][0])
    except Exception as e:
        import traceback
        return {"reward": 0.0,
                "feedback": f"judge error while executing the action: "
                            f"{traceback.format_exc()[-600:]} ({type(e).__name__}: {e})",
                "source": "err"}
    obs_after = str(obs_after[0] or "").strip()
    gold_obs = str(task.get("gold_obs_next") or "").strip()
    if got == task["gold_facts_hash"] and obs_after == gold_obs:
        return {"reward": 1.0, "feedback": "", "source": task.get("source", "")}
    fb = (f"Your action '{action}' did not produce the required state "
          f"change. The observation after it was:\n{obs_after[:600]}\n"
          f"The correct action at this step is '{task['gold_action']}', "
          f"after which the observation would be:\n{gold_obs[:600]}")
    return {"reward": 0.0, "feedback": fb, "source": task.get("source", "")}


_POOL = None
_POOL_WORKERS = 0


def _judge_group(tasks: list) -> list:
    """Worker-side: judge all tasks of one game_file, so each game is loaded once."""
    return [_judge_one(t) for t in tasks]


def _get_pool(workers: int):
    global _POOL, _POOL_WORKERS
    if _POOL is not None and _POOL_WORKERS == workers:
        return _POOL
    if _POOL is not None:
        _POOL.terminate()
        _POOL = None
    import atexit
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    _POOL = ctx.Pool(workers, initializer=_init_worker,
                     initargs=(_package_parent(),))
    _POOL_WORKERS = workers
    atexit.register(lambda: _POOL is not None and _POOL.terminate())
    return _POOL


def _load(v, default):
    """Decode a value that may be JSON; only strings that look like containers are parsed."""
    if isinstance(v, (str, bytes)):
        s = v.strip()
        if s[:1] in ("[", "{"):
            try:
                return json.loads(s)
            except Exception:
                return default
        return v
    return v if v is not None else default


def _norm_ctx(ctx: dict) -> dict:
    """Accept short-key ctx dicts or raw parquet rows (``alfworld_*`` columns)."""
    out = dict(ctx)
    if not out.get("game_file"):
        out["game_file"] = out.get("alfworld_game_file")
    for short, col in (("gold_prefix", "alfworld_gold_prefix"),
                       ("gold_action", "alfworld_gold_action"),
                       ("gold_facts_hash", "alfworld_gold_facts_hash"),
                       ("gold_obs_next", "alfworld_gold_obs_next"),
                       ("step_index", "alfworld_step_index")):
        if out.get(short) is None:
            out[short] = out.get(col)
    return out


def _cache_key(response: str, ctx: dict) -> Optional[str]:
    try:
        blob = json.dumps({
            "r": response,
            "g": str(ctx.get("game_file") or ctx.get("alfworld_game_file")),
            "k": str(ctx.get("step_index") or ctx.get("alfworld_step_index")),
        }, sort_keys=True)
    except Exception:
        return None
    return hashlib.sha1(blob.encode("utf-8", "ignore")).hexdigest()


_NO_ACTION_FEEDBACK = (
    "No action was found in the response -- the action must be given "
    "inside <action> </action> tags, chosen from the admissible "
    "actions of the current observation.")


def verify_alfworld_responses(responses: Sequence[str], ctxs: Sequence[dict],
                              workers: int = 8, timeout: float = 60.0,
                              ) -> Tuple[List[float], List[str]]:
    """Batched grading. Returns (rewards, feedbacks) aligned with the input."""
    n = len(responses)
    rewards: List[float] = [0.0] * n
    feedbacks: List[str] = [""] * n
    todo: List[int] = []
    keys: List[Optional[str]] = [None] * n
    for i in range(n):
        k = _cache_key(responses[i], ctxs[i])
        keys[i] = k
        if k is not None and k in _CACHE:
            rewards[i], feedbacks[i] = _CACHE[k]
        else:
            todo.append(i)
    if not todo:
        return rewards, feedbacks

    tasks: List[dict] = []
    task_idx: List[int] = []
    for i in todo:
        action, source = extract_action(responses[i])
        ctx = _norm_ctx(ctxs[i])
        if action is None:
            rewards[i] = 0.0
            feedbacks[i] = _NO_ACTION_FEEDBACK
            continue
        tasks.append({
            "game_file": ctx.get("game_file"),
            "gold_prefix": _load(ctx.get("gold_prefix"), []),
            "gold_action": str(ctx.get("gold_action") or ""),
            "gold_facts_hash": str(ctx.get("gold_facts_hash") or ""),
            "gold_obs_next": str(ctx.get("gold_obs_next") or ""),
            "step_index": ctx.get("step_index"),
            "action": action,
            "source": source,
        })
        task_idx.append(i)
    if not tasks:
        return rewards, feedbacks

    pool = _get_pool(max(1, workers))
    from collections import defaultdict

    groups = defaultdict(list)
    for i, t in zip(task_idx, tasks):
        groups[t["game_file"]].append((i, t))
    futs = []
    for game, rows in groups.items():
        futs.append((game, rows,
                     pool.apply_async(_judge_group, ([t for _, t in rows],))))
    group_timeout = max(timeout, 30.0 * max(len(rows) for rows in groups.values()))
    for game, rows, fut in futs:
        try:
            outs = fut.get(timeout=group_timeout)
        except Exception as e:
            outs = [{"reward": 0.0,
                     "feedback": f"judge timed out or died: "
                                 f"{type(e).__name__}: {e}",
                     "source": "err"}] * len(rows)
        for (i, _t), out in zip(rows, outs):
            rewards[i] = float(out["reward"])
            fb = str(out["feedback"])
            if out.get("source") == "line":
                fb = ("(The response had no <action> tag; the last line was "
                      "taken as the action.)\n" + fb)
            feedbacks[i] = fb
            if keys[i] is not None and len(_CACHE) < _CACHE_CAP:
                _CACHE[keys[i]] = (rewards[i], fb)
    return rewards, feedbacks
