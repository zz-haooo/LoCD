"""Whole-episode rollout for ALFWorld.

The model plays from the initial observation to a terminal state (or the step
cap); a failed episode gets one attribution call, and only the flagged steps
are regenerated with their hint. The prompt keeps only the last
``HISTORY_LENGTH`` (observation, action) pairs, so it does not grow with the
episode. Success is the simulator's ``won`` flag.
"""
from __future__ import annotations

import json
import os
import random
import re
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from locd.core.prompts.alfworld import (
    ALFWORLD_STEP_ATTRIBUTION_SYSTEM, ALFWORLD_STEP_ATTRIBUTION_USER)

GenerateIdsFn = Callable[[List[List[int]]], List[str]]
StepFn = Callable[[List[dict]], List[dict]]

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_STRAY_THINK = re.compile(r"</?think>")
_ACTION = re.compile(r"<action>\s*(.*?)\s*</action>", re.DOTALL)
_MD_LABEL = re.compile(r"^\**\s*(?:action|action to take|next action)\s*\**\s*:?\s*",
                       re.IGNORECASE)

# SERL setting (env.history_length=2).
HISTORY_LENGTH = int(os.environ.get("ALFWORLD_EP_HISTORY", "2"))
MAX_ADMISSIBLE = 60
HIST_OBS_CHARS = 300


def render_prompt(task_desc: str, history: List[dict], obs: str,
                  admissible, history_length: int = HISTORY_LENGTH) -> str:
    """Single-turn rollout prompt in the SERL / verl-agent format."""
    from locd.core.prompts.alfworld import (
        ALFWORLD_ROLLOUT_NO_HIS, ALFWORLD_ROLLOUT_WITH_HIS)

    adm = "\n ".join(f"'{a}'" for a in list(admissible or [])[:MAX_ADMISSIBLE]
                     if a != "help")
    if not history or history_length <= 0:
        return ALFWORLD_ROLLOUT_NO_HIS.format(
            current_observation=obs, admissible_actions=adm)
    recent = history[-history_length:]
    start = len(history) - len(recent)
    lines = []
    for j, rec in enumerate(recent):
        n = start + j + 1
        o = str(rec.get("obs", ""))
        if len(o) > HIST_OBS_CHARS:
            o = o[:HIST_OBS_CHARS] + " ...[truncated]"
        lines.append(f"[Observation {n}: '{o}', Action {n}: '{rec.get('action', '')}']")
    return ALFWORLD_ROLLOUT_WITH_HIS.format(
        task_description=task_desc,
        step_count=len(history),
        history_length=len(recent),
        action_history="\n".join(lines),
        current_step=len(history) + 1,
        current_observation=obs,
        admissible_actions=adm)


def strip_thinking(text: str) -> str:
    """Remove the reasoning: paired <think>...</think> blocks and stray tags."""
    return _STRAY_THINK.sub("", _THINK.sub("", str(text or ""))).strip()


def _clean_line(line: str) -> str:
    """Strip markdown decoration a free-form answer may carry."""
    s = _MD_LABEL.sub("", str(line or "").strip())
    s = s.strip("*` ").strip()
    return s.rstrip(".").strip()


def extract_action(text: str, admissible=None) -> str:
    """Model text -> command: the last <action> tag, else the longest admissible
    command mentioned in the text, else the last non-empty line.
    """
    t = strip_thinking(text)
    if not t:
        return ""
    m = _ACTION.findall(t)
    if m and m[-1].strip():
        return _clean_line(m[-1])
    if admissible:
        low = t.lower()
        hits = [(low.rfind(str(a).lower()), len(str(a)), str(a))
                for a in admissible if str(a) and str(a).lower() in low]
        if hits:
            hits.sort(key=lambda h: (h[0], h[1]))
            return hits[-1][2]
    lines = [_clean_line(l) for l in t.splitlines() if _clean_line(l)]
    return lines[-1] if lines else ""


# TextWorld's refusal messages (the action left the world untouched).
_INVALID_PREFIXES = ("nothing happens",)


def _prefix_actions(steps) -> List[str]:
    """Executable prefix: steps without a parsed action are skipped."""
    return [s["action"] for s in steps if s.get("action")]


def _is_invalid(obs: str) -> bool:
    return str(obs or "").strip().lower().startswith(_INVALID_PREFIXES)


@dataclass
class EpisodeTraj:
    task: dict
    history: List[dict] = field(default_factory=list)
    obs: str = ""
    admissible: List[str] = field(default_factory=list)
    prompts: List[List[dict]] = field(default_factory=list)
    steps: List[dict] = field(default_factory=list)
    finished: bool = False
    stopped_early: bool = False
    no_action: bool = False
    success: bool = False            # simulator `won`
    n_unparsed: int = 0
    max_prompt_tokens: int = 0
    replay_steps: int = 0

    @property
    def game_file(self) -> str:
        return str(self.task["game_file"])

    @property
    def trial_id(self) -> str:
        return str(self.task.get("trial_id") or self.task["game_file"])


def run_episodes(tasks: List[dict], tok, generate_ids_fn: GenerateIdsFn,
                 step_fn: StepFn, max_steps: int = 50,
                 max_prompt_tokens: int = 2048,
                 history_length: int = HISTORY_LENGTH,
                 log: Callable[[str], None] = print) -> List[EpisodeTraj]:
    """Roll out every task (game) until the simulator terminates it."""
    eps = [EpisodeTraj(task=dict(t, _idx=i)) for i, t in enumerate(tasks)]

    init = step_fn([{"game_file": e.game_file, "prefix": [], "action": None}
                    for e in eps])
    for e, r in zip(eps, init):
        if r.get("error"):
            e.stopped_early = True
            continue
        e.obs = str(r["obs"])
        e.admissible = list(r["admissible"])

    for _r in range(max_steps):
        live = [e for e in eps if not e.finished and not e.stopped_early
                and e.obs]
        if not live:
            break
        ready = []
        for e in live:
            rendered = render_prompt(
                str(e.task.get("task_desc") or e.task.get("task_type") or ""),
                e.history, e.obs, e.admissible, history_length=history_length)
            conv = [{"role": "user", "content": rendered}]
            ids = tok.apply_chat_template(conv, add_generation_prompt=True,
                                          enable_thinking=False)
            e.max_prompt_tokens = max(e.max_prompt_tokens, len(ids))
            if len(ids) > max_prompt_tokens:
                e.stopped_early = True
                continue
            e.prompts.append(conv)
            ready.append((e, ids))
        if not ready:
            break
        texts = generate_ids_fn([ids for _, ids in ready])

        to_step = []
        for (e, _), text in zip(ready, texts):
            act = extract_action(text, e.admissible)
            if not act:
                e.steps.append({
                    "action": "", "gen": str(text or "").strip(),
                    "prompt_obs": e.obs, "parse": "empty",
                    "prompt_admissible": list(e.admissible or []),
                    "obs": e.obs, "admissible": list(e.admissible or []),
                    "done": False, "won": False, "invalid": True,
                    "error": ""})
                e.n_unparsed += 1
                e.history.append({"obs": "Nothing happens.",
                                  "action": "(no valid action produced)"})
                continue
            parse = ("tag" if _ACTION.search(strip_thinking(text))
                     else ("admissible" if act in (e.admissible or [])
                           else "line"))
            e.steps.append({"action": act, "gen": str(text or "").strip(),
                            "prompt_obs": e.obs, "parse": parse,
                            "prompt_admissible": list(e.admissible or [])})
            to_step.append(e)
        if not to_step:
            break

        jobs = [{
            "game_file": e.game_file,
            "prefix": _prefix_actions(e.steps[:-1]),
            "action": e.steps[-1]["action"],
        } for e in to_step]
        for e, res in zip(to_step, step_fn(jobs)):
            st = e.steps[-1]
            st.update(obs=res.get("obs", ""),
                      admissible=list(res.get("admissible") or []),
                      done=bool(res.get("done")), won=bool(res.get("won")),
                      invalid=_is_invalid(res.get("obs", "")),
                      error=res.get("error") or "")
            e.replay_steps += int(res.get("replayed_steps", 0) or 0)
            if res.get("error"):
                e.finished = True
                continue
            e.history.append({"obs": st["obs"], "action": st["action"]})
            e.obs = str(st["obs"])
            e.admissible = list(st["admissible"])
            if st["done"]:
                e.finished = True
                e.success = bool(st["won"])

    n_act = max(sum(len(e.steps) for e in eps), 1)
    for e in eps:
        e.no_action = bool(e.steps) and e.n_unparsed == len(e.steps)
    stats = {
        "episodes": float(len(eps)),
        "success": float(sum(e.success for e in eps)),
        "done_partial": float(sum(1 for e in eps
                                  if e.finished and not e.success
                                  and not e.no_action)),
        "no_action": float(sum(e.no_action for e in eps)),
        "stopped_early": float(sum(e.stopped_early for e in eps)),
        "mean_steps": round(sum(len(e.steps) for e in eps) / max(len(eps), 1), 2),
        "invalid_action_rate": round(sum(1 for e in eps for s in e.steps
                                         if s.get("invalid")) / n_act, 4),
        "untagged_action_rate": round(sum(1 for e in eps for s in e.steps
                                          if s.get("parse") != "tag") / n_act, 4),
        "unparsed_rate": round(sum(e.n_unparsed for e in eps) / n_act, 4),
        "max_prompt_tokens": max([e.max_prompt_tokens for e in eps] or [0]),
        "replay_steps": float(sum(e.replay_steps for e in eps)),
    }
    log(f"[alfworld_ep] {stats}")
    return eps


def first_invalid(e: EpisodeTraj) -> int:
    """First step the simulator refused. -1 = none."""
    for k, st in enumerate(e.steps):
        if st.get("invalid") and st.get("parse") != "empty":
            return k
    return -1


def first_stall(e: EpisodeTraj, patience: int = 3) -> int:
    """First step of `patience` consecutive steps that changed nothing. -1 = none."""
    run, prev = 0, None
    for k, st in enumerate(e.steps):
        act = st.get("action") or ""
        idle = bool(st.get("invalid")) or (act != "" and act == prev) \
            or act.split(" ", 1)[0] in ("look", "inventory")
        run = run + 1 if idle else 0
        prev = act
        if run >= patience:
            return k - patience + 1
    return -1


ATTR_STEPS_CHAR_BUDGET = int(os.environ.get("ALFWORLD_ATTR_CHAR_BUDGET",
                                            "12000"))
ATTR_OBS_HEAD_MAX = 420
ATTR_OBS_HEAD_MIN = 140


def _fmt_steps_block(e: EpisodeTraj, obs_head: Optional[int] = None) -> str:
    if obs_head is None:
        n = max(len(e.steps), 1)
        obs_head = max(ATTR_OBS_HEAD_MIN,
                       min(ATTR_OBS_HEAD_MAX, ATTR_STEPS_CHAR_BUDGET // n))
    lines = []
    for k, st in enumerate(e.steps):
        obs = str(st.get("obs", ""))
        if len(obs) > obs_head:
            obs = obs[:obs_head] + " ...[truncated]"
        act = st.get("action") or "(no executable action produced)"
        lines.append(f"[Step {k + 1}] ACTION: {act}\n"
                     f"  -> OBSERVATION: {obs}")
    return "\n".join(lines)


def _fmt_outcome_block(e: EpisodeTraj) -> str:
    """The ONLY correctness signal: the episode's outcome."""
    extra = ("" if not e.n_unparsed else
             f" On {e.n_unparsed} of its steps the agent produced no "
             f"executable action at all, and those steps were wasted.")
    n_bad = sum(1 for st in e.steps if st.get("invalid") and st.get("parse") != "empty")
    if n_bad:
        extra += (f" The simulator answered \"Nothing happens.\" (the action had "
                  f"no effect) on {n_bad} of its steps.")
    if e.no_action:
        return ("The agent's episode FAILED: it never produced a single "
                "executable action.")
    if e.stopped_early:
        return ("The agent's episode was cut off by the context limit before "
                "completing the task." + extra)
    if not e.finished:
        return (f"The agent's episode FAILED: it used all "
                f"{len(e.steps)} allowed steps without completing the task."
                + extra)
    return ("The agent's episode FAILED: it terminated without completing "
            "the task." + extra)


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
            k = int(it.get("step")) - 1
        except (TypeError, ValueError):
            continue
        hint = str(it.get("hint") or "").strip()
        if not hint or not (0 <= k < n_steps) or k in seen:
            continue
        seen.add(k)
        out.append({"step": k, "hint": hint})
    return out


def step_attribute_episodes(eps: List[EpisodeTraj],
                            chat_fn: Callable[[List[List[dict]]], List[str]],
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
            {"role": "system", "content": ALFWORLD_STEP_ATTRIBUTION_SYSTEM},
            {"role": "user", "content": ALFWORLD_STEP_ATTRIBUTION_USER.format(
                task=e.task.get("task_desc") or e.task.get("task_type") or "",
                steps_block=_fmt_steps_block(e),
                outcome_block=_fmt_outcome_block(e),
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
    log(f"[alfworld_ep] step-attribution: {len(out)}/{len(failed)} failed "
        f"episodes flagged, {n_flags} (step, hint) pairs")
    return out


def _default_hint(e: EpisodeTraj, k: int) -> str:
    """Fallback hint for a mechanically-localized problem step: only what the
    simulator itself reported.
    """
    if e.steps[k].get("invalid"):
        return ("the simulator answered that this action had no effect; redo "
                "this step with an admissible action that applies to the "
                "objects and receptacles you can currently act on")
    return ("this action did not get any closer to completing the task; redo "
            "this step with an action that actually changes the situation "
            "instead of inspecting it again")


@dataclass
class StepSample:
    sid: str
    messages: List[dict]
    question: str
    response: str
    solution: str
    reward: float
    feedback: str
    step: int
    trial_id: str
    forced: Optional[list] = None


def _problem_step(e: EpisodeTraj) -> int:
    """Fallback step when the attributor gave nothing: the first refused action,
    else the start of the first stall (never an unparsed step).
    """
    k = first_invalid(e)
    if k < 0:
        k = first_stall(e)
    if k < 0:
        return -1
    while k < len(e.steps) and e.steps[k].get("parse") == "empty":
        k += 1
    return k if k < len(e.steps) else -1


def build_training_samples(eps: List[EpisodeTraj],
                           attrs: Dict[int, List[dict]],
                           seed: int = 0,
                           max_pos_success: int = 2,
                           max_flags_per_ep: int = 1,
                           stats: Optional[dict] = None,
                           log: Callable[[str], None] = print) -> List[StepSample]:
    """Route episodes by outcome (`won`) into per-step rows: positives for a won
    episode, rewrite rows for the flagged steps of a failed one.
    """
    from locd.core.dtypes import Attribution

    rng = random.Random(seed)
    out: List[StepSample] = []
    n_pos = n_rw = n_unloc = 0

    def _mk(e: EpisodeTraj, k: int, reward: float, forced=None) -> StepSample:
        st = e.steps[k]
        return StepSample(
            sid=f"{e.trial_id}:s{k}",
            messages=[dict(m) for m in e.prompts[k]],
            question=str(e.prompts[k][-1]["content"])[:1200],
            response=st.get("gen") or st["action"],
            solution="",
            reward=reward,
            feedback=_step_feedback(e, k),
            step=k, trial_id=e.trial_id, forced=forced)

    for i, e in enumerate(eps):
        if e.stopped_early or not e.steps or len(e.prompts) < len(e.steps):
            continue
        if e.success:
            order = [k for k in range(len(e.steps))
                     if e.steps[k].get("parse") != "empty"]
            if not order:
                continue
            if max_pos_success <= 0:
                pick = order
            else:
                last = order[-1]
                rest = order[:-1]
                rng.shuffle(rest)
                pick = [last] + rest[: max_pos_success - 1]
            for k in pick:
                out.append(_mk(e, k, 1.0))
                n_pos += 1
            continue
        flags = [f for f in (attrs.get(i) or [])
                 if 0 <= f["step"] < len(e.steps)
                 and e.steps[f["step"]].get("parse") != "empty"
                 ][: max_flags_per_ep]
        if not flags:
            p = _problem_step(e)
            if p >= 0:
                flags = [{"step": p, "hint": _default_hint(e, p)}]
            else:
                n_unloc += 1
        for f in flags:
            k = f["step"]
            if k >= len(e.steps) or k >= len(e.prompts):
                continue
            attr = Attribution(
                hint=f["hint"], prefix_tok_end=0,
                matched_span=e.steps[k]["action"], match_level="exact",
                meta={"trial_id": e.trial_id, "game_file": e.game_file,
                      "own_prefix": _prefix_actions(e.steps[:k]),
                      "task_desc": str(e.task.get("task_desc")
                                       or e.task.get("task_type") or ""),
                      "history": [{"obs": e.steps[j]["obs"],
                                   "action": e.steps[j]["action"]}
                                  for j in range(k)],
                      "step_index": k,
                      "steps_taken": len(e.steps),
                      "admissible": list(e.steps[k].get("prompt_admissible")
                                         or [])})
            out.append(_mk(e, k, 0.0, forced=[attr]))
            n_rw += 1
    if stats is not None:
        stats.update(positives=n_pos, rewrite=n_rw, unlocalized=n_unloc,
                     won_episodes=sum(1 for e in eps if e.success))
    log(f"[alfworld_ep] samples: {len(out)} (positives={n_pos} from "
        f"{sum(1 for e in eps if e.success)} won episodes, rewrite={n_rw}, "
        f"unlocalized_failed={n_unloc})")
    return out


def _step_feedback(e: EpisodeTraj, k: int) -> str:
    st = e.steps[k]
    if st.get("error"):
        return "The simulator could not execute this action."
    if st.get("invalid"):
        return "The simulator answered that this action had no effect."
    return "This step is part of an episode that did not complete the task."


def make_correction_filter(step_fn: StepFn, tok=None, generate_ids_fn=None,
                           max_extra_steps: int = 40,
                           episode_max_steps: int = 50,
                           max_prompt_tokens: int = 2048,
                           history_length: int = HISTORY_LENGTH,
                           verify: str = "format",
                           log: Callable[[str], None] = print):
    """Batched correction filter for InLoopRewriteBuilder.build().

    "format": the correction parses to an admissible action the simulator executes
    without refusal. "outcome": additionally continue the rollout and keep it only
    if the episode is won.
    """
    state = {"checked": 0, "kept": 0, "error": 0, "cheap_dropped": 0,
             "extra_steps": 0, "budget_sum": 0}
    if verify not in ("format", "outcome"):
        raise ValueError(f"verify must be format|outcome, got {verify!r}")

    def _budget(meta: dict) -> int:
        k = int(meta.get("step_index", 0) or 0)
        return max(1, min(int(episode_max_steps) - (k + 1),
                          int(max_extra_steps)))

    def _filter(items, results) -> List[bool]:
        n = len(items)
        keep = [False] * n
        pend = []
        for i, ((traj, attr), rr) in enumerate(zip(items, results)):
            meta = getattr(attr, "meta", None) or {}
            game_file = str(meta.get("game_file") or "")
            action = extract_action(getattr(rr, "correction_text", "") or "",
                                    meta.get("admissible"))
            if not game_file or not action:
                state["cheap_dropped"] += 1
                continue
            pend.append({"idx": i, "meta": meta, "action": action})
        state["checked"] += len(pend)
        if not pend:
            return keep

        res = step_fn([{"game_file": p["meta"]["game_file"],
                        "prefix": list(p["meta"].get("own_prefix") or []),
                        "action": p["action"]} for p in pend])
        live = []
        for p, r in zip(pend, res):
            if r.get("error"):
                state["error"] += 1
                continue
            if r["done"]:
                keep[p["idx"]] = bool(r["won"])
                state["kept"] += int(bool(r["won"]))
                continue
            if _is_invalid(r.get("obs", "")):
                state["cheap_dropped"] += 1
                continue
            budget = _budget(p["meta"])
            state["budget_sum"] += budget
            live.append({
                "idx": p["idx"], "meta": p["meta"], "budget": budget,
                "prefix": list(p["meta"].get("own_prefix") or []) + [p["action"]],
                "history": (list(p["meta"].get("history") or [])
                            + [{"obs": r["obs"], "action": p["action"]}]),
                "obs": str(r["obs"]), "admissible": list(r.get("admissible") or []),
            })

        if verify == "format":
            for p in live:
                keep[p["idx"]] = True
                state["kept"] += 1
            return keep

        if not live or tok is None or generate_ids_fn is None:
            for p in live:
                keep[p["idx"]] = True
                state["kept"] += 1
            return keep

        for _r in range(max(p["budget"] for p in live)):
            if not live:
                break
            ready = []
            for p in live:
                if p["budget"] <= 0:
                    continue
                rendered = render_prompt(
                    str(p["meta"].get("task_desc") or ""), p["history"],
                    p["obs"], p["admissible"], history_length=history_length)
                ids = tok.apply_chat_template(
                    [{"role": "user", "content": rendered}],
                    add_generation_prompt=True, enable_thinking=False)
                if len(ids) > max_prompt_tokens:
                    continue
                ready.append((p, ids))
            if not ready:
                break
            texts = generate_ids_fn([ids for _, ids in ready])
            jobs, acting = [], []
            for (p, _), text in zip(ready, texts):
                act = extract_action(text, p.get("admissible"))
                if not act:
                    continue
                p["prefix"].append(act)
                p["budget"] -= 1
                p["_pending_action"] = act
                jobs.append({"game_file": p["meta"]["game_file"],
                             "prefix": p["prefix"][:-1], "action": act})
                acting.append(p)
            if not jobs:
                break
            state["extra_steps"] += len(jobs)
            still = []
            for p, r in zip(acting, step_fn(jobs)):
                if r.get("error"):
                    continue
                if r["done"]:
                    keep[p["idx"]] = bool(r["won"])
                    state["kept"] += int(bool(r["won"]))
                    continue
                p["history"].append({"obs": r["obs"],
                                     "action": p.get("_pending_action", "")})
                p["obs"] = str(r["obs"])
                p["admissible"] = list(r.get("admissible") or [])
                if p["budget"] > 0:
                    still.append(p)
            live = still
        return keep

    _filter.batched = True
    _filter.state = state
    return _filter

