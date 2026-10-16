"""Localized context distillation (LoCD) inside verl's PPO step.

Per step, failed rollouts are attributed (critical span + hint), the span is
regenerated from the student's own prefix with the hint in context, and the
result is truncated to a local correction. Each correction becomes a sample
whose two views share the same response tokens:

    student : chat(x)        + y_<k  -> correction
    teacher : chat(x + hint) + y_<k  -> correction

so the token-level KL lands on the correction only. Correct rollouts are
trained with one-hot CE (``correct_mode="sft"``).
"""

from __future__ import annotations

import os
from collections import Counter
from typing import Callable, Dict, List, Optional, Tuple

from locd.core.attributor import FeedbackLLMAttributor
from locd.core.config import AttributorConfig, PipelineConfig, RewriteConfig, TruncationConfig
from locd.core.dtypes import Trajectory
from locd.core.rewriter import LLMRewriter
from locd.core.tokenization import build_trajectory

GenerateFn = Callable[[List[List[int]]], List[str]]


class _TokAdapter:
    """Adapts verl's HF tokenizer to the interface core/tokenization.py defines."""

    def __init__(self, tok):
        if not getattr(tok, "is_fast", False):
            raise ValueError("LoCD needs a fast tokenizer (offset mapping)")
        self.tok = tok

    @property
    def eos_token_id(self):
        return getattr(self.tok, "eos_token_id", None)

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        return self.tok.encode(text, add_special_tokens=add_special_tokens)

    def decode(self, ids) -> str:
        return self.tok.decode(list(ids), skip_special_tokens=True)

    def encode_with_offsets(self, text: str):
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        return enc["input_ids"], [tuple(o) for o in enc["offset_mapping"]]

    def apply_chat_template(self, messages, add_generation_prompt=True, enable_thinking=False):
        return self.tok.apply_chat_template(messages, tokenize=True,
                                            add_generation_prompt=add_generation_prompt,
                                            enable_thinking=enable_thinking)


class InLoopRewriteBuilder:
    """One instance per trainer; `build()` is called once per training step."""

    def __init__(self, tokenizer, cfg: Optional[PipelineConfig] = None,
                 rewrite_max_tokens: int = 1024,
                 hint_injection: str = "user_turn",
                 inject_hint: bool = True,
                 counterfactual_filter: bool = False,
                 quote_len_factor: Optional[float] = None,
                 truncation_kind: str = "quote_bounded",
                 scene: str = "math"):
        self.cfg = cfg or PipelineConfig()
        self.tok = _TokAdapter(tokenizer)
        from locd.core.config import SCENES as _SCENES
        if scene not in _SCENES:
            raise ValueError(f"scene must be one of {list(_SCENES)}, got {scene!r}")
        self.scene = scene
        self.attr_cfg = AttributorConfig(counterfactual_filter=counterfactual_filter,
                                         scene=scene)
        if truncation_kind not in ("quote_bounded", "full"):
            raise ValueError(f"truncation_kind must be quote_bounded|full, got {truncation_kind!r}")
        if scene == "code":
            _trunc_kw = {"split_mode": "delimiter"}
        elif scene == "alfworld":
            _trunc_kw = {"split_mode": "delimiter", "delimiter": "\n"}
        else:
            _trunc_kw = {}
        if quote_len_factor is not None:
            _trunc_kw["quote_len_factor"] = float(quote_len_factor)
        self.trunc = TruncationConfig(kind=truncation_kind, max_tokens=rewrite_max_tokens,
                                      **_trunc_kw)
        if hint_injection not in ("user_turn", "assistant_note", "extra_user"):
            raise ValueError(f"hint_injection must be user_turn|assistant_note|extra_user, got {hint_injection!r}")
        self.hint_injection = hint_injection
        self.inject_hint = bool(inject_hint)

    def effective_settings(self) -> dict:
        """Effective in-loop settings (some config defaults are overridden here)."""
        return {
            "scene": self.scene,
            "attributor.max_states": self.attr_cfg.max_states,
            "attributor.fuzzy_threshold": self.attr_cfg.fuzzy_threshold,
            "attributor.min_quote_chars": self.attr_cfg.min_quote_chars,
            "attributor.counterfactual_filter": self.attr_cfg.counterfactual_filter,
            "truncation.kind": self.trunc.kind,
            "truncation.max_tokens": self.trunc.max_tokens,
            "truncation.quote_len_factor": self.trunc.quote_len_factor,
            "truncation.min_tokens": self.trunc.min_tokens,
            "truncation.split_mode": self.trunc.split_mode,
            "truncation.delimiter": self.trunc.delimiter,
            "rewrite.hint_injection": self.hint_injection,
            "rewrite.inject_hint": self.inject_hint,
        }

    def _make_generator(self, generate_fn: GenerateFn, greedy: bool = False):
        """Wrap the trainer's token-level generate into a chat-style generator.

        `greedy=True` is used for attribution, which must emit strict JSON; the rewrite
        keeps the rollout's sampling parameters to stay on-policy.
        """

        def _chat(convs: List[List[dict]]) -> List[str]:
            ids = [self.tok.apply_chat_template(c, add_generation_prompt=True,
                                                enable_thinking=False) for c in convs]
            # Optional JSON prefill for attribution (ATTR_JSON_PREFILL=1), for models that
            # ignore the strict-JSON instruction.
            prefill = ""
            if greedy and os.environ.get("ATTR_JSON_PREFILL", "0") == "1":
                prefill = '{"attributions": [{"span": "'
                pf_ids = self.tok.encode(prefill)
                ids = [list(i) + pf_ids for i in ids]
            try:
                outs = generate_fn(ids, greedy=greedy)
            except TypeError:
                outs = generate_fn(ids)
            if prefill:
                outs = [prefill + o for o in outs]
            return outs

        return _chat

    def build(
        self,
        prompt_messages: List[List[dict]],
        questions: List[str],
        responses_text: List[str],
        solutions: List[str],
        rewards: List[float],
        generate_fn: GenerateFn,
        sample_ids: Optional[List[str]] = None,
        correct_mode: str = "opsd",
        include_failed: bool = True,
        share_restart_cue: bool = True,
        routing_mode: str = "verified",
        feedbacks: Optional[List[Optional[str]]] = None,
        finished: Optional[List[bool]] = None,
        answers: Optional[List[str]] = None,
        judge_ctx: Optional[List[Optional[dict]]] = None,
        forced_attrs: Optional[List] = None,
        correction_filter=None,
    ) -> Tuple[List[List[int]], List[List[int]], List[List[int]], List[bool], List[bool], Dict]:
        """Turn one step's rollouts into distillation samples.

        Returns (student_prompts, teacher_prompts, responses, is_sft, is_rewrite, stats).

        correct_mode      : "sft" (one-hot CE), "opsd" (KL to a teacher that sees the
                            reference solution) or "none" (dropped).
        routing_mode      : "verified" splits on reward; "all_verified" rewrites every
                            rollout; "all" uses no verifier.
        forced_attrs      : per-sample precomputed attributions (agent episodes).
        correction_filter : callable per correction (or batched=True); False drops it.
        """
        from locd.data.openthoughts import strip_thinking
        from locd.core.prompts import REWRITE_RESTART_CUE, get_prompt_pack

        pack = get_prompt_pack(self.scene)

        if correct_mode not in ("opsd", "sft", "none"):
            raise ValueError(f"correct_mode must be opsd|sft|none, got {correct_mode!r}")

        stats = Counter()
        n = len(responses_text)
        sample_ids = sample_ids or [f"s{i}" for i in range(n)]

        student_prompts: List[List[int]] = []
        teacher_prompts: List[List[int]] = []
        responses: List[List[int]] = []
        is_sft: List[bool] = []
        is_rewrite: List[bool] = []

        # Route: verified-correct -> correct_mode, everything else -> LoCD.
        if routing_mode not in ("verified", "all", "all_verified"):
            raise ValueError(
                f"routing_mode must be verified|all_verified|all, got {routing_mode!r}")
        failed: List[Trajectory] = []
        failed_answers: List[Optional[str]] = []
        failed_ctx: List[Optional[dict]] = []
        failed_idx: List[int] = []
        for i in range(n):
            stats["trajectories"] += 1
            clean = strip_thinking(responses_text[i])
            verified_correct = (routing_mode == "verified"
                                and rewards[i] is not None and rewards[i] >= 1.0)
            if verified_correct:
                stats["correct_traj"] += 1
                if correct_mode == "none" or not clean.strip():
                    continue
                msgs = [dict(m) for m in prompt_messages[i]]
                student_ids = self.tok.apply_chat_template(
                    msgs, add_generation_prompt=True, enable_thinking=False)
                resp_ids = self.tok.encode(clean)
                if not resp_ids:
                    continue
                # Responses are capped at max_response_length.
                resp_ids = resp_ids[: self.trunc.max_tokens]

                # Restore the EOS lost in the decode/encode round-trip. `finished[i]` is the
                # terminating token id (None if length-capped).
                eos_id = getattr(self.tok, "eos_token_id", None)
                fin = True if finished is None else finished[i]
                if isinstance(fin, bool):
                    append_id = eos_id if fin else None
                else:
                    append_id = fin
                if append_id is not None and len(resp_ids) < self.trunc.max_tokens \
                        and (not resp_ids or resp_ids[-1] != append_id):
                    resp_ids = resp_ids + [append_id]
                    stats["correct_eos_restored"] += 1

                if correct_mode == "sft":
                    # One-hot CE downstream: teacher view = student view.
                    teacher_ids = list(student_ids)
                    branch_sft = True
                    stats["correct_sft_samples"] += 1
                else:
                    # Teacher sees the reference solution (OPSD-style).
                    sol = (solutions[i] or "").strip()
                    if not sol:
                        continue
                    t_msgs = [dict(m) for m in msgs]
                    t_msgs[-1]["content"] = pack.pi_user_template.format(
                        prompt=t_msgs[-1]["content"], solution=sol,
                        transition=pack.pi_transition)
                    teacher_ids = self.tok.apply_chat_template(
                        t_msgs, add_generation_prompt=True, enable_thinking=False)
                    branch_sft = False
                    stats["correct_locd_samples"] += 1
                    stats["pi_uses"] += 1

                student_prompts.append(list(student_ids))
                teacher_prompts.append(list(teacher_ids))
                responses.append(list(resp_ids))
                is_sft.append(branch_sft)
                is_rewrite.append(False)
                stats["samples"] += 1
                continue

            stats["fail_traj"] += 1
            if not include_failed:
                continue
            # Attributor feedback: dataset feedback if present, else derived from the reward.
            fb = (feedbacks[i] if feedbacks and feedbacks[i] else None)
            if fb is None:
                if routing_mode == "all":
                    fb = ""
                else:
                    fb = (pack.feedback_correct if (rewards[i] or 0.0) >= 1
                          else pack.feedback_incorrect)
            failed.append(build_trajectory(
                self.tok, sample_ids[i], prompt_messages[i], questions[i], clean,
                feedback=fb,
                ground_truth=solutions[i], reward=rewards[i], enable_thinking=False,
            ))
            failed_ctx.append(judge_ctx[i] if judge_ctx is not None else None)
            failed_answers.append(answers[i] if answers else None)
            failed_idx.append(i)

        if not failed:
            return student_prompts, teacher_prompts, responses, is_sft, is_rewrite, dict(stats)

        # ---- A2: one batched attribution call (skipped for forced samples) ----
        forced: List[Optional[list]] = [None] * len(failed)
        need_llm = list(range(len(failed)))
        if forced_attrs is not None:
            forced, need_llm = [], []
            for k, i in enumerate(failed_idx):
                fa = forced_attrs[i] if i < len(forced_attrs) else None
                forced.append(list(fa) if fa else None)
                if fa is None:
                    need_llm.append(k)
        attrs_per_traj: List[Optional[list]] = [None] * len(failed)
        if need_llm:
            attributor = FeedbackLLMAttributor(
                self.attr_cfg, self._make_generator(generate_fn, greedy=True))
            llm_attrs = attributor.attribute_batch([failed[k] for k in need_llm])
            stats.update(attributor.parse_stats)
            stats["pi_uses"] += len(need_llm)
            for k, a in zip(need_llm, llm_attrs):
                attrs_per_traj[k] = a
        stats["pi_uses"] += sum(1 for f in forced if f)
        for k, fa in enumerate(forced):
            if fa is not None:
                attrs_per_traj[k] = fa
                stats["forced_attr_samples"] += 1

        items = []
        item_answers = []
        item_ctx: List[Optional[dict]] = []
        for (traj, _ans, _ctx), attrs in zip(zip(failed, failed_answers, failed_ctx), attrs_per_traj):
            stats["attributions"] += len(attrs)
            if not attrs:
                stats["traj_no_attr"] += 1
                continue
            for a in attrs:
                stats[f"match_{a.match_level}"] += 1
                items.append((traj, a))
                item_answers.append(_ans)
                item_ctx.append(_ctx)
        if not items:
            return student_prompts, teacher_prompts, responses, is_sft, is_rewrite, dict(stats)

        # ---- A3/A4: one batched hint-conditioned rewrite + truncation ----
        rewriter = LLMRewriter(
            RewriteConfig(inject_hint=self.inject_hint,
                          hint_injection=self.hint_injection,
                          scene=self.scene),
            self.trunc, self.tok, generate_fn)
        results = rewriter.rewrite_batch(items)

        batch_keep: Optional[List[bool]] = None
        if correction_filter is not None and getattr(correction_filter,
                                                     "batched", False):
            try:
                batch_keep = list(correction_filter(items, results))
                if len(batch_keep) != len(items):
                    raise ValueError(
                        f"batched correction_filter returned {len(batch_keep)} "
                        f"verdicts for {len(items)} items")
            except Exception:  # noqa: BLE001
                # A failing verifier drops everything rather than train on unverified corrections.
                stats["corr_filter_error"] += len(items)
                batch_keep = [False] * len(items)

        for _i, ((traj, attr), rr) in enumerate(zip(items, results)):
            if not rr.correction_ids:
                stats["empty_correction"] += 1
                continue
            stats[f"trunc_{rr.stop_reason}"] += 1
            if batch_keep is not None:
                if not batch_keep[_i]:
                    stats["corr_filter_dropped"] += 1
                    continue
            elif correction_filter is not None:
                try:
                    keep = bool(correction_filter(traj, attr, rr))
                except Exception:  # noqa: BLE001
                    stats["corr_filter_error"] += 1
                    keep = False
                if not keep:
                    stats["corr_filter_dropped"] += 1
                    continue
            # Teacher: chat(x + hint) + y_<k; student: chat(x) + y_<k. Both share the
            # correction as response, so the student context is a real inference state.
            teacher_ids = rewriter.build_continuation_ids(traj, attr)
            student_ids = list(traj.prompt_ids) + list(traj.response_ids[: attr.prefix_tok_end])
            if self.hint_injection == "assistant_note" and share_restart_cue:
                student_ids = student_ids + self.tok.encode(REWRITE_RESTART_CUE)
                stats["shared_cue"] += 1
            corr_ids = list(rr.correction_ids)[: self.trunc.max_tokens]
            student_prompts.append(student_ids)
            teacher_prompts.append(teacher_ids)
            responses.append(corr_ids)
            is_sft.append(False)
            is_rewrite.append(True)
            stats["samples"] += 1
            stats["rewrite_samples"] += 1
            stats["correction_tokens"] += len(corr_ids)

        # Diagnostics: splice each correction onto its prefix and re-verify it.
        if items and self.scene == "code":
            import json as _json
            from locd.data.code_judge import extract_code as _extract_code
            from locd.data.code_judge import judge_python as _judge_python

            for (traj, attr), rr, ctx in zip(items, results, item_ctx):
                if not rr.correction_ids or ctx is None:
                    continue
                spliced = self.tok.decode(
                    list(traj.response_ids[: attr.prefix_tok_end])) + (rr.correction_text or "")
                code, _lang = _extract_code(spliced)
                if not code:
                    continue
                stats["corr_checked"] += 1
                try:
                    tests = [(t[0], t[1]) for t in _json.loads(str(ctx.get("tests_json") or "[]"))]
                    if not tests:
                        continue
                    r = _judge_python(
                        code, tests,
                        timeout=max(6.0, float(ctx.get("time_limit") or 2.0) * 5.0),
                        checker_code=(str(ctx.get("checker_code")) or None) or None)
                except Exception:
                    stats["corr_verify_error"] += 1
                    continue
                stats["corr_answered"] += 1
                if r.get("ok"):
                    stats["corr_correct"] += 1
            if stats.get("corr_answered"):
                stats["corr_acc_of_answered"] = round(
                    stats["corr_correct"] / stats["corr_answered"], 3)
            if stats.get("corr_checked"):
                stats["corr_answer_rate"] = round(
                    stats["corr_answered"] / stats["corr_checked"], 3)
        elif answers is not None and items:
            import re as _re
            from locd.data.openthoughts import (
                verify as _verify, _is_choice, _extract_choice, _last_boxed)
            _ANS_RE = _re.compile(r"answer\s*(?:is|:)\s*([^\n\.]+)", _re.IGNORECASE)

            def _gradable(text: str, gold: str) -> bool:
                if _is_choice(gold):
                    return _extract_choice(text) is not None
                return _last_boxed(text) is not None or bool(_ANS_RE.search(text))

            for (traj, attr), rr, ans in zip(items, results, item_answers):
                if not rr.correction_ids or ans is None:
                    continue
                stats["corr_checked"] += 1
                spliced = self.tok.decode(
                    list(traj.response_ids[: attr.prefix_tok_end])) + (rr.correction_text or "")
                try:
                    if not _gradable(spliced, ans):
                        continue
                    r = _verify(spliced, ans)
                except Exception:
                    stats["corr_verify_error"] += 1
                    continue
                stats["corr_answered"] += 1
                if r >= 1.0:
                    stats["corr_correct"] += 1
            if stats.get("corr_answered"):
                stats["corr_acc_of_answered"] = round(
                    stats["corr_correct"] / stats["corr_answered"], 3)
            if stats.get("corr_checked"):
                stats["corr_answer_rate"] = round(
                    stats["corr_answered"] / stats["corr_checked"], 3)

        if stats["rewrite_samples"]:
            stats["avg_correction_len"] = round(
                stats["correction_tokens"] / stats["rewrite_samples"], 1)
        return student_prompts, teacher_prompts, responses, is_sft, is_rewrite, dict(stats)
