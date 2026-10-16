"""Episode-mode simulator access for ALFWorld.

Runs the agent's own action from the agent's own prefix and reports the new
state. TextWorld cannot fork a state, so stepping from an arbitrary prefix is a
replay; two things keep it cheap:

* Sticky sharding: each worker owns a fixed shard of games (md5(game_file) % n),
  so a game is loaded at most once per worker.
* Incremental stepping: each cached env remembers the prefix it has applied; an
  exact match applies one action, a strict prefix replays only the tail,
  anything else falls back to reset + full replay.

States are compared by a projected fact hash (``state_hash``).
"""
from __future__ import annotations

import multiprocessing as mp
import os
import queue
from typing import Dict, List, Optional

_MAX_REPLAY_STEPS = 200
# Per-worker env cache (LRU over env slots). ALFWORLD_EP_GAME_CACHE is an alias.
_ENV_CAP = int(os.environ.get("ALFWORLD_EP_ENV_CAP",
                              os.environ.get("ALFWORLD_EP_GAME_CACHE", "32")))
_GAME_SLOTS = int(os.environ.get("ALFWORLD_EP_GAME_SLOTS", "4"))

# State projection: drop path-dependent bookkeeping so that two different
# winning routes compare equal.
PATH_DEPENDENT_PREDICATES = frozenset({"checked", "not_atlocation"})


def project_facts(canonical_facts) -> list:
    """Drop path-dependent bookkeeping from a canonical fact list."""
    return [f for f in canonical_facts
            if f.split("(")[0] not in PATH_DEPENDENT_PREDICATES]


def state_hash(facts) -> str:
    """Projected state hash, shared by the gold recorder (alfworld_tasks) and the judge."""
    import hashlib
    import json as _json

    from locd.data.alfworld_judge import _canonical_facts

    blob = _json.dumps(project_facts(_canonical_facts(facts)))
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]


def _worker_init() -> None:
    import sys

    from locd.paths import ALFWORLD_PACKAGE_PARENT, ALFWORLD_ROOT

    os.environ.setdefault("ALFWORLD_DATA", ALFWORLD_ROOT)
    if ALFWORLD_PACKAGE_PARENT not in sys.path:
        sys.path.insert(0, ALFWORLD_PACKAGE_PARENT)
    import textworld  # noqa: F401
    import textworld.gym  # noqa: F401


def _make_env(game_file: str):
    import textworld
    import textworld.gym
    from alfworld.agents.environment.alfred_tw_env import (
        AlfredDemangler, AlfredInfos)

    from locd.paths import resolve_alfworld_game

    req = textworld.EnvInfos(won=True, admissible_commands=True, facts=True)
    env_id = textworld.gym.register_games(
        [resolve_alfworld_game(game_file)], req, batch_size=1, asynchronous=False,
        max_episode_steps=_MAX_REPLAY_STEPS,
        wrappers=[AlfredDemangler, AlfredInfos])
    return textworld.gym.make(env_id)


def _get_env(cache: dict, order: list, game_file: str):
    """Bare env without position bookkeeping (used by alfworld_tasks._replay_projected)."""
    return _make_env(game_file)


def _touch(order: list, entry: dict) -> None:
    try:
        order.remove(entry)
    except ValueError:
        pass
    order.append(entry)


def _acquire(cache: dict, order: list, game_file: str, prefix: list) -> dict:
    """Pick the env slot that can serve `prefix` most cheaply: exact match, else a
    strict prefix (replay the tail), else a fresh slot, else LRU eviction.
    """
    slots = cache.setdefault(game_file, [])
    for e in slots:
        if not e["done"] and e["prefix"] == prefix and e["state"] is not None:
            e["_mode"] = "exact"
            _touch(order, e)
            return e
    best = None
    for e in slots:
        if e["done"] or e["state"] is None:
            continue
        n = len(e["prefix"])
        if n < len(prefix) and e["prefix"] == prefix[:n]:
            if best is None or n > len(best["prefix"]):
                best = e
    if best is not None:
        best["_mode"] = "tail"
        _touch(order, best)
        return best
    if len(slots) < _GAME_SLOTS and len(order) < _ENV_CAP:
        entry = {"game_file": game_file, "env": _make_env(game_file),
                 "prefix": [], "done": False, "won": False, "state": None,
                 "_mode": "replay"}
        slots.append(entry)
        order.append(entry)
        return entry
    for e in order:
        if e["game_file"] == game_file:
            e["_mode"] = "replay"
            _touch(order, e)
            return e
    while len(order) >= _ENV_CAP:
        old = order.pop(0)
        peers = cache.get(old["game_file"])
        if peers and old in peers:
            peers.remove(old)
        try:
            old["env"].close()
        except Exception:
            pass
    entry = {"game_file": game_file, "env": _make_env(game_file),
             "prefix": [], "done": False, "won": False, "state": None,
             "_mode": "replay"}
    slots.append(entry)
    order.append(entry)
    return entry


def _apply(entry: dict, cmd: str) -> None:
    obs, _, dones, infos = entry["env"].step([str(cmd)])
    entry["prefix"].append(str(cmd))
    entry["done"] = bool(dones[0])
    entry["won"] = bool(infos["won"][0])
    entry["state"] = {
        "obs": str(obs[0] or "").strip(),
        "admissible": list(infos["admissible_commands"][0]),
        "facts_hash": state_hash(infos["facts"][0]),
    }


def _reset(entry: dict) -> None:
    obs, infos = entry["env"].reset()
    entry["prefix"] = []
    entry["done"] = False
    entry["won"] = False
    entry["state"] = {
        "obs": str(obs[0] or "").strip(),
        "admissible": list(infos["admissible_commands"][0]),
        "facts_hash": state_hash(infos["facts"][0]),
    }


def _step_one(cache: dict, order: list, job: dict) -> dict:
    """Bring an env to `prefix`, apply `action` (None = just observe) and report the
    resulting state, plus the equivalence verdict when gold hashes are given.
    """
    try:
        prefix = [str(c) for c in (job.get("prefix") or [])]
        if len(prefix) + 1 > _MAX_REPLAY_STEPS:
            return {"error": "prefix too long", "obs": "", "admissible": [],
                    "done": True, "won": False, "replayed_steps": 0}
        entry = _acquire(cache, order, str(job["game_file"]), prefix)
        mode = entry.pop("_mode", "replay")
        replayed = 0
        if mode == "exact":
            pass
        elif mode == "tail":
            for cmd in prefix[len(entry["prefix"]):]:
                _apply(entry, cmd)
                replayed += 1
                if entry["done"]:
                    break
        else:
            _reset(entry)
            for cmd in prefix:
                _apply(entry, cmd)
                replayed += 1
                if entry["done"]:
                    break
        if job.get("action") and not entry["done"]:
            _apply(entry, str(job["action"]))
        out = {
            "obs": entry["state"]["obs"],
            "admissible": list(entry["state"]["admissible"]),
            "done": entry["done"],
            "won": entry["won"],
            "facts_hash": entry["state"]["facts_hash"],
            "replayed_steps": replayed,
        }
    except Exception as e:  # noqa: BLE001
        import traceback
        for _e in cache.get(str(job.get("game_file") or ""), []):
            _e["state"] = None
            _e["prefix"] = []
            _e.pop("_mode", None)
        return {"error": f"{type(e).__name__}: {e}",
                "trace": traceback.format_exc()[-400:],
                "obs": "", "admissible": [], "done": True, "won": False,
                "replayed_steps": 0}

    gold_hashes = job.get("gold_facts_hashes")
    if gold_hashes:
        gh = list(gold_hashes)
        idx = -1
        for j in range(len(gh) - 1, -1, -1):
            if gh[j] == out["facts_hash"]:
                idx = j
                break
        out["gold_progress"] = idx
        out["match"] = idx >= 0
        k = job.get("gold_step_index")
        out["pos_match"] = (k is not None and 0 <= int(k) < len(gh)
                            and gh[int(k)] == out["facts_hash"])
    return out


def _worker_loop(in_q, out_q) -> None:
    _worker_init()
    cache: dict = {}
    order: list = []
    while True:
        try:
            batch = in_q.get()
        except (EOFError, KeyboardInterrupt):
            return
        if batch is None:
            return
        out_q.put([(i, _step_one(cache, order, j)) for i, j in batch])


class AlfworldEpisodeRunner:
    """Sticky-sharded pool of persistent ALFWorld envs."""

    def __init__(self, workers: int = 8):
        self.n = max(1, int(workers))
        ctx = mp.get_context("spawn")
        self.in_qs = [ctx.Queue() for _ in range(self.n)]
        self.out_q = ctx.Queue()
        self.procs = []
        for w in range(self.n):
            p = ctx.Process(target=_worker_loop,
                            args=(self.in_qs[w], self.out_q), daemon=True)
            p.start()
            self.procs.append(p)
        print(f"[alfworld_ep] {self.n} episode workers started "
              f"(env cache {_ENV_CAP}/worker, {_GAME_SLOTS} slots/game, "
              f"incremental stepping on)", flush=True)

    def _shard(self, game_file: str) -> int:
        # Sticky sharding; md5 rather than hash() (str hashes are salted per process).
        import hashlib
        h = hashlib.md5(str(game_file).encode("utf-8")).hexdigest()[:8]
        return int(h, 16) % self.n

    def step(self, jobs: List[dict], timeout: float = 600.0) -> List[dict]:
        if not jobs:
            return []
        results: List[Optional[dict]] = [None] * len(jobs)
        shards: Dict[int, list] = {}
        for i, j in enumerate(jobs):
            shards.setdefault(self._shard(j["game_file"]), []).append((i, j))
        for w, batch in shards.items():
            self.in_qs[w].put(batch)
        got = 0
        timed_out = False
        while got < len(shards):
            try:
                for i, r in self.out_q.get(timeout=timeout):
                    if 0 <= i < len(results):
                        results[i] = r
                got += 1
            except queue.Empty:
                timed_out = True
                break
        if timed_out:
            # Drain late shards so they cannot corrupt the next round.
            while True:
                try:
                    self.out_q.get_nowait()
                except queue.Empty:
                    break
        # A timeout cannot corrupt incremental stepping: a mismatched slot is replayed.
        return [r if r is not None else
                {"error": "episode step timeout", "obs": "", "admissible": [],
                 "done": True, "won": False, "replayed_steps": 0}
                for r in results]

    def close(self) -> None:
        for q in self.in_qs:
            try:
                q.put(None)
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()


_RUNNER: Optional[AlfworldEpisodeRunner] = None


def get_runner(workers: int = 0) -> AlfworldEpisodeRunner:
    global _RUNNER
    if _RUNNER is None:
        if workers <= 0:
            workers = int(os.environ.get("ALFWORLD_EP_WORKERS", "8"))
        _RUNNER = AlfworldEpisodeRunner(workers)
    return _RUNNER


def step_alfworld_episodes(jobs: List[dict]) -> List[dict]:
    """StepFn for core/alfworld_rollout.run_episodes."""
    return get_runner().step(jobs)
