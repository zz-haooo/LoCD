"""Whole-episode rollout for WebShop.

An episode plays the role of one chain of thought and one step (a search or a
click) the role of one localized span. Successful episodes give one-hot
positives; each failed episode gets one attribution call that reads the numbered
steps plus the site's purchase report and returns up to K (step, hint) pairs.
Only the flagged step is regenerated -- a step is atomic, so there is no
truncation -- and make_correction_filter checks it in the environment before it
enters the loss.
"""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from locd.core.prompts.webshop import (
    WEBSHOP_STEP_ATTRIBUTION_SYSTEM, WEBSHOP_STEP_ATTRIBUTION_USER)

StepFn = Callable[[List[dict]], List[dict]]
GenerateIdsFn = Callable[[List[List[int]]], List[str]]
ChatFn = Callable[[List[List[dict]]], List[str]]

def _extract_action(text: str) -> str:
    from locd.data.webshop_judge import extract_action
    return extract_action(str(text or ""))


def _strip_thinking(text: str) -> str:
    from locd.data.openthoughts import strip_thinking
    return strip_thinking(str(text or ""))


def truncate_obs(obs: str, head: int = 700, tail: int = 500) -> str:
    """Keep the instruction header and the actions footer of a history observation."""
    obs = str(obs or "")
    if len(obs) <= head + tail + 80:
        return obs
    return obs[:head] + "\n[... page content omitted ...]\n" + obs[-tail:]


@dataclass
class EpisodeTraj:
    task: dict                       # one webshop_task_json dict
    messages: List[dict]
    prompts: List[List[dict]] = field(default_factory=list)
    steps: List[dict] = field(default_factory=list)
    finished: bool = False
    stopped_early: bool = False
    no_action: bool = False
    success: bool = False
    final_reward: float = 0.0

    @property
    def goal_id(self) -> int:
        return int(self.task["goal_id"])


def _compact_conv(messages: List[dict], head: int, tail: int) -> List[dict]:
    """Copy of the conversation with all but the LAST user turn's obs compacted."""
    out = [dict(m) for m in messages]
    user_idx = [i for i, m in enumerate(out) if m.get("role") == "user"]
    for i in user_idx[:-1]:
        out[i] = dict(out[i], content=truncate_obs(out[i]["content"], head, tail))
    return out


def run_episodes(tasks: List[dict], tok, generate_ids_fn: GenerateIdsFn,
                 step_fn: StepFn, max_steps: int = 10,
                 max_prompt_tokens: int = 11500, first_responses: Optional[List[str]] = None,
                 obs_head: int = 700, obs_tail: int = 500,
                 log: Callable[[str], None] = print) -> List[EpisodeTraj]:
    """Roll out every task to completion. `first_responses` optionally supplies
    step 0's generation for each task.
    """
    eps = [EpisodeTraj(task=t, messages=[dict(m) for m in t.get("prompt0") or []])
           for t in tasks]
    if any(not e.messages for e in eps):
        raise ValueError("webshop task_json is missing prompt0 -- rebuild the "
                         "task parquet with locd.data.webshop_tasks")
    for _i, _e in enumerate(eps):
        _e.task = dict(_e.task, _idx=_i)

    for r in range(max_steps):
        live = [e for e in eps if not e.finished and not e.stopped_early]
        if not live:
            break
        ready = []
        for e in live:
            conv = _compact_conv(e.messages, obs_head, obs_tail)
            ids = tok.apply_chat_template(conv, add_generation_prompt=True,
                                          enable_thinking=False)
            if len(ids) > max_prompt_tokens:
                e.stopped_early = True
                continue
            e.prompts.append(conv)
            ready.append((e, ids))
        if not ready:
            break
        if r == 0 and first_responses is not None:
            texts = [first_responses[e.task["_idx"]] for e, _ in ready]
        else:
            texts = generate_ids_fn([ids for _, ids in ready])

        to_step = []
        for (e, _), text in zip(ready, texts):
            clean = _strip_thinking(text)
            act = _extract_action(clean)
            if not act:
                e.no_action = True
                e.finished = True
                continue
            e.steps.append({"action": act, "gen": clean})
            e.messages.append({"role": "assistant", "content": clean})
            to_step.append(e)
        if not to_step:
            break

        jobs = []
        for e in to_step:
            jobs.append({
                "goal_id": e.goal_id,
                "prefix": [s["action"] for s in e.steps[:-1]],
                "action": e.steps[-1]["action"],
            })
        results = step_fn(jobs)
        for e, res in zip(to_step, results):
            st = e.steps[-1]
            st.update(obs=res.get("obs", ""), url=res.get("url", ""),
                      done=bool(res.get("done")), reward=float(res.get("reward") or 0.0),
                      report=res.get("purchase_report") or "")
            e.messages.append({"role": "user", "content": st["obs"]})
            if st["done"]:
                e.finished = True
                e.final_reward = st["reward"]
                e.success = st["reward"] >= 0.999

    stats = {
        "episodes": float(len(eps)),
        "success": float(sum(e.success for e in eps)),
        "done_partial": float(sum(1 for e in eps
                                  if e.finished and not e.no_action and not e.success)),
        "no_action": float(sum(e.no_action for e in eps)),
        "stopped_early": float(sum(e.stopped_early for e in eps)),
        "mean_steps": round(sum(len(e.steps) for e in eps) / max(len(eps), 1), 2),
    }
    log(f"[webshop_ep] {stats}")
    return eps


def _fmt_steps_block(e: EpisodeTraj, obs_head: int = 400, obs_tail: int = 250) -> str:
    lines = []
    for k, st in enumerate(e.steps):
        obs = truncate_obs(st.get("obs", ""), obs_head, obs_tail)
        lines.append(f"[Step {k + 1}] PAGE: {obs}\n  ->  ACTION: {st['action']}")
    return "\n".join(lines)


def _fmt_feedback_block(e: EpisodeTraj) -> str:
    """The environment's feedback: how the episode ended and, for a purchase, which
    requirements were met or missed.
    """
    lines = []
    if e.finished and not e.no_action:
        lines.append(f"The episode ended with a purchase at step {len(e.steps)}; "
                     f"the simulator's score is {e.final_reward:.2f} out of 1.00.")
        rep = e.steps[-1].get("report") or ""
        if rep:
            lines.append("The simulator's check of the purchase:")
            lines.append(rep)
    elif e.no_action:
        lines.append("The episode ended because the agent stopped emitting actions; "
                     "nothing was bought.")
    elif e.stopped_early:
        lines.append("The episode was cut off by the context limit; nothing was bought.")
    else:
        lines.append(f"The step budget ran out after {len(e.steps)} steps; nothing was bought.")
    return "\n".join(lines)


def parse_step_attributions(text: str, n_steps: int,
                            max_flags: int = 3) -> List[dict]:
    """Parse the step-attribution JSON; 1-based step numbers, validated."""
    m = re.search(r"\{.*\}", str(text or ""), re.S)
    if not m:
        return []
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    out, seen = [], set()
    for it in (obj.get("attributions") or [])[:max_flags]:
        try:
            k = int(it.get("step"))
            hint = str(it.get("hint") or "").strip()
        except (TypeError, ValueError):
            continue
        if not (1 <= k <= n_steps) or not hint or k in seen:
            continue
        seen.add(k)
        out.append({"step": k - 1, "hint": hint})
    return out


def step_attribute_episodes(eps: List[EpisodeTraj], chat_fn: ChatFn,
                            max_flags: int = 3,
                            log: Callable[[str], None] = print
                            ) -> Dict[int, List[dict]]:
    """One episode-level attribution call per FAILED episode."""
    failed = [i for i, e in enumerate(eps)
              if not e.success and e.steps and not e.stopped_early]
    if not failed:
        return {}
    convs = []
    for i in failed:
        e = eps[i]
        convs.append([
            {"role": "system", "content": WEBSHOP_STEP_ATTRIBUTION_SYSTEM},
            {"role": "user", "content": WEBSHOP_STEP_ATTRIBUTION_USER.format(
                instruction=e.task.get("instruction") or "",
                steps_block=_fmt_steps_block(e),
                feedback_block=_fmt_feedback_block(e),
                max_flags=max_flags)},
        ])
    texts = chat_fn(convs)
    out: Dict[int, List[dict]] = {}
    n_flags = 0
    for i, text in zip(failed, texts):
        flags = parse_step_attributions(text, len(eps[i].steps), max_flags)
        if flags:
            out[i] = flags
            n_flags += len(flags)
    log(f"[webshop_ep] step-attribution: {len(out)}/{len(failed)} failed episodes "
        f"flagged, {n_flags} (step, hint) pairs")
    return out


@dataclass
class StepSample:
    sid: str
    messages: List[dict]
    question: str
    response: str
    solution: str
    reward: float                 # 1 -> self-CE branch, 0 -> rewrite branch
    feedback: str
    step: int
    goal_id: int
    forced: Optional[list] = None


def build_training_samples(eps: List[EpisodeTraj],
                           attrs: Dict[int, List[dict]],
                           seed: int = 0,
                           max_pos_success: int = 2,
                           max_flags_per_ep: int = 2,
                           log: Callable[[str], None] = print) -> List[StepSample]:
    """Route episodes by outcome into per-step rows: up to `max_pos_success`
    positives for a success, rewrite rows for the flagged steps of a failure.
    """
    from locd.core.dtypes import Attribution

    rng = random.Random(seed)
    out: List[StepSample] = []
    n_pos = n_rw = 0

    def _mk(e: EpisodeTraj, k: int, reward: float, forced=None) -> StepSample:
        st = e.steps[k]
        return StepSample(
            sid=f"g{e.goal_id}:s{k}",
            messages=[dict(m) for m in e.prompts[k]],
            question=truncate_obs(st.get("obs", ""), 500, 300),
            response=st.get("gen") or st["action"],
            solution="",
            reward=reward,
            feedback=_fmt_feedback_block(e) if reward < 1 else "",
            step=k, goal_id=e.goal_id, forced=forced)

    for i, e in enumerate(eps):
        if e.stopped_early or not e.steps:
            continue
        if e.success:
            rest = list(range(len(e.steps) - 1))
            rng.shuffle(rest)
            for k in [len(e.steps) - 1] + rest[: max_pos_success - 1]:
                out.append(_mk(e, k, 1.0))
                n_pos += 1
            continue
        for f in list(attrs.get(i) or [])[: max_flags_per_ep]:
            k = f["step"]
            if k >= len(e.steps):
                continue
            attr = Attribution(
                hint=f["hint"], prefix_tok_end=0,
                matched_span=e.steps[k]["action"], match_level="exact",
                meta={"goal_id": e.goal_id,
                      "own_prefix": [s["action"] for s in e.steps[:k]],
                      "page_before": (e.steps[k - 1].get("obs", "") if k > 0
                                      else (e.task.get("prompt0") or [{}])[-1].get("content", "")),
                      "conv": [dict(m) for m in e.prompts[k]],
                      "step_index": k,
                      "orig_reward": float(e.final_reward if e.finished else 0.0)})
            out.append(_mk(e, k, 0.0, forced=[attr]))
            n_rw += 1
    log(f"[webshop_ep] samples: {len(out)} (positives={n_pos}, rewrite={n_rw})")
    return out


def _page_core(text) -> str:
    """Whitespace-normalised page text without the admissible-actions suffix."""
    t = re.sub(r"\s+", " ", str(text or "")).strip()
    return t.split(" Your admissible actions", 1)[0]


def make_correction_filter(step_fn: StepFn, tok=None, generate_ids_fn=None,
                           max_steps: int = 10, max_prompt_tokens: int = 11500,
                           verify: str = "format", obs_head: int = 700,
                           obs_tail: int = 500,
                           log: Callable[[str], None] = print):
    """Batched correction filter for InLoopRewriteBuilder.build().

    "format": the correction parses to an action and the page changes.
    "outcome": additionally play the episode out from the fix and keep it only if
    the final reward beats the original one.
    """
    if verify not in ("format", "outcome"):
        raise ValueError(f"verify must be format|outcome, got {verify!r}")
    if verify == "outcome" and (tok is None or generate_ids_fn is None):
        raise ValueError("verify=outcome needs tok and generate_ids_fn")
    state = {"checked": 0, "kept": 0, "cheap_dropped": 0, "extra_steps": 0,
             "improved": 0, "not_better": 0}

    def _filter(items, results) -> List[bool]:
        keep = [False] * len(items)
        pend = []
        for i, ((traj, attr), rr) in enumerate(zip(items, results)):
            meta = getattr(attr, "meta", None) or {}
            text = _strip_thinking(getattr(rr, "correction_text", "") or "")
            act = _extract_action(text)
            if not act or "goal_id" not in meta:
                state["cheap_dropped"] += 1
                continue
            pend.append({"idx": i, "meta": meta, "action": act, "text": text})
        state["checked"] += len(pend)
        if not pend:
            return keep
        res = step_fn([{"goal_id": int(p["meta"]["goal_id"]),
                        "prefix": list(p["meta"].get("own_prefix") or []),
                        "action": p["action"]} for p in pend])
        live = []
        for p, r in zip(pend, res):
            before = _page_core(p["meta"].get("page_before"))
            after = _page_core(r.get("obs"))
            if r.get("error") or not after or after == before:
                state["cheap_dropped"] += 1
                continue
            if verify == "format":
                keep[p["idx"]] = True
                state["kept"] += 1
                continue
            base = float(p["meta"].get("orig_reward") or 0.0)
            if r.get("done"):
                better = float(r.get("reward") or 0.0) > base + 1e-6
                keep[p["idx"]] = better
                state["kept"] += int(better)
                state["improved" if better else "not_better"] += 1
                continue
            k = int(p["meta"].get("step_index", 0))
            conv = [dict(m) for m in p["meta"]["conv"]]
            conv.append({"role": "assistant", "content": p["text"]})
            conv.append({"role": "user", "content": str(r.get("obs") or "")})
            live.append({"idx": p["idx"], "base": base, "conv": conv,
                         "prefix": list(p["meta"].get("own_prefix") or []) + [p["action"]],
                         "budget": max(0, int(max_steps) - (k + 1)),
                         "goal_id": int(p["meta"]["goal_id"]), "reward": 0.0})
        if verify == "format":
            return keep

        all_live, scored = list(live), set()
        while live:
            ready = []
            for q in live:
                if q["budget"] <= 0:
                    continue
                conv = _compact_conv(q["conv"], obs_head, obs_tail)
                ids = tok.apply_chat_template(conv, add_generation_prompt=True,
                                              enable_thinking=False)
                if len(ids) > max_prompt_tokens:
                    continue
                ready.append((q, ids))
            if not ready:
                break
            texts = generate_ids_fn([ids for _, ids in ready])
            acting, jobs = [], []
            for (q, _), text in zip(ready, texts):
                clean = _strip_thinking(text)
                act = _extract_action(clean)
                if not act:
                    q["budget"] = 0
                    continue
                q["conv"].append({"role": "assistant", "content": clean})
                jobs.append({"goal_id": q["goal_id"], "prefix": list(q["prefix"]),
                             "action": act})
                q["prefix"].append(act)
                q["budget"] -= 1
                acting.append(q)
            if not jobs:
                break
            state["extra_steps"] += len(jobs)
            nxt = []
            for q, r in zip(acting, step_fn(jobs)):
                if r.get("error"):
                    q["budget"] = 0
                    continue
                if r.get("done"):
                    q["reward"] = float(r.get("reward") or 0.0)
                    q["budget"] = 0
                    continue
                q["conv"].append({"role": "user", "content": str(r.get("obs") or "")})
                if q["budget"] > 0:
                    nxt.append(q)
            live = [q for q in nxt if q["budget"] > 0]
            still = {id(q) for q in live}
            for q in acting:
                if id(q) not in still:
                    scored.add(id(q))
                    better = q["reward"] > q["base"] + 1e-6
                    keep[q["idx"]] = better
                    state["kept"] += int(better)
                    state["improved" if better else "not_better"] += 1
        state["not_better"] += sum(1 for q in all_live if id(q) not in scored)
        return keep

    _filter.batched = True
    _filter.state = state
    return _filter
