"""Client for the WebShop judge service (data/webshop_judge_service.py).

Connection: WEBSHOP_JUDGE_HOST / WEBSHOP_JUDGE_PORT.
"""
from __future__ import annotations

import json
import os
import re
import socket
from typing import List, Tuple

_ACTION_RE = re.compile(r"<action>(.*?)</action>", re.S)


def extract_action(text: str) -> str:
    """Tag first, bare last non-empty line as the ALFWorld-style fallback."""
    m = _ACTION_RE.search(str(text or ""))
    if m:
        return m.group(1).strip()
    for line in reversed(str(text or "").strip().splitlines()):
        line = line.strip()
        if line:
            return line
    return ""


def _service_addr() -> Tuple[str, int]:
    return (os.environ.get("WEBSHOP_JUDGE_HOST", "127.0.0.1"),
            int(os.environ.get("WEBSHOP_JUDGE_PORT", "19876")))


def _request(payload: dict, timeout: float = 900.0) -> dict:
    host, port = _service_addr()
    for attempt in (1, 2):
        try:
            with socket.create_connection((host, port), timeout=30) as s:
                s.settimeout(timeout)
                s.sendall((json.dumps(payload) + "\n").encode())
                buf = b""
                while not buf.endswith(b"\n"):
                    chunk = s.recv(1 << 20)
                    if not chunk:
                        raise ConnectionError("service closed early")
                    buf += chunk
            return json.loads(buf.decode())
        except (OSError, ConnectionError) as e:
            if attempt == 2:
                raise RuntimeError(
                    f"WebShop judge service unreachable at {host}:{port} "
                    f"({e!r}). Start it on this node with: "
                    f"source locd/scripts/webshop_judge.sh && ensure_webshop_judge"
                ) from e


def step_webshop_episodes(jobs: List[dict],
                          timeout: float = 900.0) -> List[dict]:
    """One interactive step per job, for whole-episode rollouts.
    action=None returns the state after the prefix.
    """
    if not jobs:
        return []
    out = _request({"op": "episode_step", "jobs": jobs}, timeout=timeout)
    if out.get("error"):
        raise RuntimeError(f"webshop judge service error: {out['error']}")
    return out["results"]


def verify_webshop_responses(responses: List[str], ctxs: List[dict],
                             workers: int = 0) -> Tuple[List[float], List[str]]:
    """State-equivalence judging via the service."""
    assert len(responses) == len(ctxs)
    if not responses:
        return [], []
    jobs, keep = [], []
    for i, (resp, ctx) in enumerate(zip(responses, ctxs)):
        action = extract_action(resp)
        if not action:
            continue
        jobs.append({
            "goal_id": int(ctx["goal_id"]),
            "prefix": json.loads(ctx.get("gold_prefix") or "[]"),
            "student_action": action,
            "gold_obs_next": ctx.get("gold_obs_next") or "",
            "gold_url_next": ctx.get("gold_url_next") or "",
        })
        keep.append(i)
    rewards = [0.0] * len(responses)
    feedbacks = ["The response contained no action."] * len(responses)
    if not jobs:
        return rewards, feedbacks
    out = _request({"jobs": jobs})
    if out.get("error"):
        raise RuntimeError(f"webshop judge service error: {out['error']}")
    dbg = os.environ.get("WEBSHOP_JUDGE_DEBUG_DUMP")
    if dbg:
        with open(dbg, "w") as f:
            json.dump({"request_jobs": jobs[:4],
                       "response_results": out["results"][:4]}, f,
                      ensure_ascii=False, indent=1)
    for i, res in zip(keep, out["results"]):
        rewards[i] = float(res.get("reward", 0.0))
        feedbacks[i] = str(res.get("diag") or "")
    return rewards, feedbacks
