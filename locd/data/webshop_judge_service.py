"""WebShop judge service (runs under the WebShop env's python).

The WebShop simulator needs pyserini + JVM + spacy, so it lives in its own
environment; this process keeps a pool of env workers and serves batches over
TCP (newline-delimited JSON, one request per connection). The training-side
client is data/webshop_judge.py.

Usage:
  JAVA_HOME=... $LOCD_WEBSHOP_ENV/bin/python -m locd.data.webshop_judge_service \
      --port 19876 --workers 2
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import queue
import socket
import sys
import threading

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
from locd.paths import (  # noqa: E402
    WEBSHOP_INDEX, WEBSHOP_JAVA_HOME, WEBSHOP_PACKAGE_ROOT, WEBSHOP_RAW_DIR)

os.environ.setdefault("JAVA_HOME", WEBSHOP_JAVA_HOME)
WS_ROOT = WEBSHOP_PACKAGE_ROOT
RAW = WEBSHOP_RAW_DIR

_GENV = None


def _get_env():
    """One WebAgentTextEnv per worker process, lazily, on the human world."""
    global _GENV
    if _GENV is None:
        if WS_ROOT not in sys.path:
            sys.path.insert(0, WS_ROOT)
        import web_agent_site.engine.engine as E
        from pyserini.search.lucene import LuceneSearcher

        idx = WEBSHOP_INDEX
        E.init_search_engine = lambda num_products=None: LuceneSearcher(idx)
        from web_agent_site.envs import WebAgentTextEnv

        _GENV = WebAgentTextEnv(
            observation_mode="text",
            file_path=os.path.join(RAW, "items_human.json"),
            attr_path=os.path.join(RAW, "items_ins_v2_human.json"),
            human_goals=True,
        )
    return _GENV


def _page_items(obs: str, k: int = 8):
    """Rough item-list extraction for the diagnostic sentence."""
    import re
    return re.findall(r"\b(b0[0-9a-z]{8})\b", str(obs).lower())[:k]


_DONE_URL_RE = None


def _is_done_url(url: str) -> bool:
    """The Buy Now page URL is a random session token, so treat it as a wildcard
    (the done-page observation is the real check).
    """
    global _DONE_URL_RE
    import re
    if _DONE_URL_RE is None:
        _DONE_URL_RE = re.compile(r"https?://[^/]+/[a-z0-9]{10}$")
    return bool(_DONE_URL_RE.match(str(url or "")))


def _page_equiv(obs: str, url: str, gold_obs: str, gold_url: str,
                target_asins=None) -> bool:
    """Page-state equivalence. Any of three sufficient conditions: the item(s) the
    gold path needs next are on the page; the gold page's whole item set is on the
    page; or identical observation and URL.
    """
    if gold_url and "/search_results/" in str(gold_url):
        mine = _page_items(obs, k=12)
        if target_asins and all(a in mine for a in target_asins):
            return True
        gold_items = _page_items(gold_obs, k=12)
        if gold_items and all(a in mine for a in gold_items):
            return True
    return (str(obs) == str(gold_obs)
            and (not gold_url or str(url) == str(gold_url)
                 or _is_done_url(gold_url)))


def _diag(obs: str, gold_next: str) -> str:
    """Diagnostic sentence for the attribution feedback block."""
    mine, gold = _page_items(obs), _page_items(gold_next)
    if mine == gold:
        diag = ("Your action produced a different page from the one the "
                "correct action produces.")
    elif not mine:
        diag = ("Your action did not lead to a product listing or item page; "
                f"the correct action leads to a page containing "
                f"{', '.join(gold[:3]) or 'the required item'}.")
    elif not gold:
        diag = ("Your action led to a product listing but the correct action "
                "stays on / moves to the required item page.")
    else:
        missing = [a for a in gold if a not in mine]
        diag = ("The page your action produced does not contain "
                f"{', '.join(missing[:3]) if missing else 'the required items'}; "
                "the correct action produces a page with "
                f"{', '.join(gold[:3])}.")
    return diag[:400]


def _purchase_report(env, sid: str) -> str:
    """Checklist of a finished purchase from the simulator's own reward terms
    (attributes, options, price), so it never disagrees with the score.
    """
    try:
        from web_agent_site.engine.goal import (get_attribute_reward,
                                                get_option_reward)
        s = env.server.user_sessions[sid]
        goal, info = s["goal"], s.get("verbose_info") or {}
        asin = s.get("asin")
        prod = env.server.product_item_dict[asin]
        price = env.server.product_prices.get(asin)
        chosen = [str(v) for v in (s.get("options") or {}).values()]
        lines = [f"Bought: {str(prod.get('name', ''))[:120]} ({asin}), price {price}"]
        if info:
            r_type = float(info.get("r_type", 1.0))
            lines.append("- product type: matches the request" if r_type >= 1.0 else
                         "- product type: does NOT match the request" if r_type <= 0.1 else
                         "- product type: only loosely matches the request")
        cap = goal.get("price_upper") or 0
        if cap > 0:
            ok = price is not None and price <= cap
            lines.append(f"- price {price} vs cap {cap}: {'ok' if ok else 'OVER the cap'}")
        for att in goal.get("attributes") or []:
            _, n = get_attribute_reward(prod, {"attributes": [att]})
            lines.append(f"- attribute '{att}': {'found' if n else 'NOT found'} in the bought product")
        gopts = goal.get("goal_options") or {}
        gopts = list(gopts.items()) if isinstance(gopts, dict) else list(gopts)
        for g in gopts:
            _, n = get_option_reward(chosen, [g])
            lines.append(f"- option {g[0] + '=' if isinstance(g, tuple) else ''}"
                         f"{g[1] if isinstance(g, tuple) else g}: "
                         + ("selected" if n else "NOT selected"))
        if not chosen and gopts:
            lines.append("(no option was selected before buying)")
        return "\n".join(lines)
    except Exception:  # noqa: BLE001 -- optional feedback, never fatal
        return ""


def judge_one(job: dict) -> dict:
    env = _get_env()
    goal_id = int(job["goal_id"])
    env.reset(session=goal_id)
    for a in job.get("prefix") or []:
        env.step(str(a))
    obs, _, done, _ = env.step(str(job["student_action"]))
    gold_next = str(job.get("gold_obs_next") or "")
    gold_url = str(job.get("gold_url_next") or "")
    url = getattr(env.browser, "current_url", "")
    if _page_equiv(obs, url, gold_next, gold_url,
                   target_asins=job.get("gold_target_asins")):
        return {"reward": 1.0, "diag": ""}
    return {"reward": 0.0, "diag": _diag(obs, gold_next)}


def episode_step_one(job: dict) -> dict:
    """One stateless step: reset(goal) -> replay `prefix` -> apply `action`.
    action=None observes the state after the prefix.
    """
    env = _get_env()
    goal_id = int(job["goal_id"])
    env.reset(session=goal_id)
    for a in job.get("prefix") or []:
        env.step(str(a))
    sid = env.session
    if job.get("action"):
        obs, reward, done, _ = env.step(str(job["action"]))
    else:
        obs = env.observation
        reward, done = 0.0, False
    url = getattr(env.browser, "current_url", "")
    out = {"obs": str(obs), "url": str(url), "done": bool(done),
           "reward": float(reward or 0.0)}
    if done:
        out["purchase_report"] = _purchase_report(env, sid)
    gold_obs = str(job.get("gold_obs_next") or "")
    gold_url = str(job.get("gold_url_next") or "")
    if gold_obs:
        out["match"] = bool(_page_equiv(obs, url, gold_obs, gold_url,
                                        target_asins=job.get("gold_target_asins")))
        if not out["match"]:
            out["diag"] = _diag(obs, gold_obs)
        else:
            out["diag"] = ""
    return out


_JOB_FNS = {"verify": judge_one, "episode_step": episode_step_one}


def _worker_loop(in_q: mp.Queue, out_q: mp.Queue):
    while True:
        try:
            jobs = in_q.get()
        except (EOFError, KeyboardInterrupt):
            return
        if jobs is None:
            return
        out_q.put([(i, _JOB_FNS.get(j.get("op", "verify"), judge_one)(j))
                   for i, j in jobs])


class JudgeService:
    def __init__(self, workers: int):
        self.n = max(1, workers)
        self.in_qs = [mp.Queue() for _ in range(self.n)]
        self.out_q = mp.Queue()
        self.procs = []
        # The worker pool is shared across connections: serialise the fan-out.
        self._lock = threading.Lock()
        # spawn, not fork: the env's Lucene/JVM state does not survive fork.
        ctx = mp.get_context("spawn")
        for w in range(self.n):
            p = ctx.Process(target=_worker_loop,
                            args=(self.in_qs[w], self.out_q), daemon=True)
            p.start()
            self.procs.append(p)
        print(f"[service] {self.n} judge workers started (envs load lazily)",
              flush=True)

    def handle(self, jobs: list) -> list:
        with self._lock:
            return self._handle_locked(jobs)

    def _handle_locked(self, jobs: list) -> list:
        results = [None] * len(jobs)
        shards = [[(i, j) for i, j in enumerate(jobs) if i % self.n == w]
                  for w in range(self.n)]
        n_sent = 0
        for w, shard in enumerate(shards):
            if shard:
                self.in_qs[w].put(shard)
                n_sent += 1
        got = 0
        timed_out = False
        while got < n_sent:
            try:
                for i, r in self.out_q.get(timeout=600):
                    if 0 <= i < len(results):
                        results[i] = r
                got += 1
            except queue.Empty:
                timed_out = True
                break
        if timed_out:
            while True:
                try:
                    self.out_q.get_nowait()
                except queue.Empty:
                    break
        return [r if r is not None else {"reward": 0.0, "diag": "judge timeout"}
                for r in results]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=int(os.environ.get("WEBSHOP_JUDGE_PORT", "19876")))
    ap.add_argument("--workers", type=int, default=int(os.environ.get("WEBSHOP_JUDGE_WORKERS", "2")))
    args = ap.parse_args()

    svc = JudgeService(args.workers)
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, args.port))
    srv.listen(8)
    print(f"[service] listening on {args.host}:{args.port}", flush=True)

    while True:
        conn, addr = srv.accept()
        threading.Thread(target=_serve_conn, args=(conn, svc), daemon=True).start()


def _serve_conn(conn, svc):
    try:
        conn.settimeout(900)
        buf = b""
        while not buf.endswith(b"\n"):
            chunk = conn.recv(1 << 20)
            if not chunk:
                return
            buf += chunk
        req = json.loads(buf.decode())
        op = str(req.get("op") or "verify")
        jobs = [dict(j, op=op) if "op" not in j else j for j in req["jobs"]]
        results = svc.handle(jobs)
        conn.sendall((json.dumps({"results": results}) + "\n").encode())
    except Exception as e:  # noqa: BLE001
        try:
            conn.sendall((json.dumps({"results": [], "error": repr(e)}) + "\n").encode())
        except OSError:
            pass
    finally:
        conn.close()


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
