"""Attribution: locate the critical span of a failed trajectory and attach a hint.

The model quotes the first erroneous span and writes a hint; the quote is
matched back to the response and ``prefix_tok_end`` points to the token right
before it, so the correction fully replaces the flagged content.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from typing import Callable, List

from locd.core.config import AttributorConfig
from locd.core.matcher import char_to_tok_start, locate_span
from locd.core.prompts import (COUNTERFACTUAL_BLOCK, build_feedback_block,
                                       get_prompt_pack)
from locd.core.dtypes import Attribution, Trajectory

GeneratorFn = Callable[[List[List[dict]]], List[str]]


class BaseAttributor:
    def __init__(self, config: AttributorConfig):
        self.config = config

    def attribute(self, traj: Trajectory) -> List[Attribution]:  # pragma: no cover
        raise NotImplementedError

    def attribute_batch(self, trajs: List[Trajectory]) -> List[List[Attribution]]:
        """Attribute many trajectories at once."""
        return [self.attribute(t) for t in trajs]

    def _finalize(self, raw: List[Attribution]) -> List[Attribution]:
        """Dedup by prefix position (merge near-duplicates) and cap at max_states."""
        seen = set()
        out: List[Attribution] = []
        for a in sorted(raw, key=lambda x: x.prefix_tok_end):
            if a.prefix_tok_end in seen:
                continue
            seen.add(a.prefix_tok_end)
            out.append(a)
            if len(out) >= self.config.max_states:
                break
        return out


class FeedbackLLMAttributor(BaseAttributor):
    """Main method: ground external feedback to a span of the student's trajectory."""

    def __init__(self, config: AttributorConfig, generator: GeneratorFn):
        super().__init__(config)
        self.generator = generator
        self.parse_stats: Counter = Counter()

    def _build_messages(self, traj: Trajectory) -> List[dict]:
        feedback_block = build_feedback_block(
            traj.feedback or "", traj.ground_truth or ""
        )
        pack = get_prompt_pack(getattr(self.config, "scene", "math"))
        if pack.attribution_user is None:
            raise ValueError(
                f"scene {pack.scene!r} has no per-sample attribution prompt: its "
                "episode pipeline attributes once per failed episode "
                "(core/webshop_rollout.py, core/alfworld_rollout.py)")
        user = pack.attribution_user.format(
            question=traj.question,
            response=traj.response_text,
            feedback_block=feedback_block,
            max_states=self.config.max_states,
            counterfactual_block=(
                COUNTERFACTUAL_BLOCK if self.config.counterfactual_filter else ""),
        )
        return [
            {"role": "system", "content": pack.attribution_system},
            {"role": "user", "content": user},
        ]

    def _parse(self, text: str) -> List[dict]:
        """Extract the attribution list; reasons for an empty result go to parse_stats."""
        _dump_dir = os.environ.get("ATTR_DUMP_DIR")
        if _dump_dir:
            try:
                os.makedirs(_dump_dir, exist_ok=True)
                with open(os.path.join(_dump_dir, f"attr_raw_{os.getpid()}.jsonl"), "a") as f:
                    f.write(json.dumps({"raw": text[:4000]}, ensure_ascii=False) + "\n")
            except OSError:
                pass
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not m:
            self.parse_stats["parse_no_json"] += 1
            return []
        try:
            items = json.loads(m.group(0)).get("attributions", []) or []
        except Exception:
            self.parse_stats["parse_bad_json"] += 1
            return []
        if not isinstance(items, list):
            self.parse_stats["parse_not_a_list"] += 1
            return []
        kept = [it for it in items if isinstance(it, dict)]
        if len(kept) < len(items):
            self.parse_stats["parse_dropped_non_dict"] += len(items) - len(kept)
        if not kept:
            self.parse_stats["parse_empty_list"] += 1
        else:
            self.parse_stats["parse_ok"] += 1
        return kept

    def attribute(self, traj: Trajectory) -> List[Attribution]:
        completion = self.generator([self._build_messages(traj)])[0]
        return self.attribute_from_completion(traj, completion)

    def attribute_batch(self, trajs: List[Trajectory]) -> List[List[Attribution]]:
        """ONE batched generation for all trajectories, then locate each span."""
        if not trajs:
            return []
        completions = self.generator([self._build_messages(t) for t in trajs])
        return [self.attribute_from_completion(t, c) for t, c in zip(trajs, completions)]

    def attribute_from_completion(self, traj: Trajectory, completion: str) -> List[Attribution]:
        """Locate attributions from an already-generated completion."""
        raw: List[Attribution] = []
        for item in self._parse(completion):
            span = (item.get("span") or "").strip()
            hint = (item.get("hint") or "").strip()
            if not span:
                self.parse_stats["span_missing"] += 1
                continue
            mr = locate_span(
                traj.response_text, span,
                fuzzy_threshold=self.config.fuzzy_threshold,
                min_quote_chars=self.config.min_quote_chars,
            )
            self.parse_stats["span_total"] += 1
            if mr.level == "fail":
                self.parse_stats["span_match_fail"] += 1
                continue
            self.parse_stats["span_located"] += 1
            prefix_tok_end = char_to_tok_start(traj.response_offsets, mr.char_start)
            raw.append(
                Attribution(
                    hint=hint,
                    prefix_tok_end=prefix_tok_end,
                    matched_span=span,
                    match_level=mr.level,
                    meta={"char_start": mr.char_start, "char_end": mr.char_end},
                )
            )
        return self._finalize(raw)
