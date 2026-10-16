"""Hint-conditioned local rewrite: continue generation from the flagged state s_k.

The hint only conditions generation and never enters ``correction_ids``.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Callable, List

from locd.core.config import RewriteConfig, TruncationConfig
from locd.core.prompts import REWRITE_HINT_PREFIX, USER_HINT_TEMPLATE
from locd.core.truncation import truncate
from locd.core.dtypes import Attribution, RewriteResult, Trajectory

ContinuationFn = Callable[[List[List[int]]], List[str]]


class LLMRewriter:
    """Real hint-conditioned partial rollout from s_k."""

    def __init__(
        self,
        config: RewriteConfig,
        trunc: TruncationConfig,
        tokenizer,
        continuation_fn: ContinuationFn,
    ):
        self.config = config
        self.trunc = trunc
        self.tokenizer = tokenizer
        self.continuation_fn = continuation_fn

    def _encode(self, text: str) -> List[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    def build_continuation_ids(self, traj: Trajectory, attr: Attribution) -> List[int]:
        """Generation prompt for the rewrite: prompt (+ hint) + y_<k."""
        prefix_ids = list(traj.response_ids[: attr.prefix_tok_end])

        if self.config.hint_injection == "extra_user":
            # extra_user: hint as its own user turn after the last message.
            msgs = deepcopy(list(traj.prompt_messages))
            if self.config.inject_hint and attr.hint:
                msgs = msgs + [{
                    "role": "user",
                    "content": USER_HINT_TEMPLATE.format(prompt="", hint=attr.hint).lstrip("\n"),
                }]
            base = list(self.tokenizer.apply_chat_template(
                msgs, add_generation_prompt=True, enable_thinking=False))
            return base + prefix_ids

        if self.config.hint_injection == "user_turn":
            # user_turn: hint appended to the user message; the assistant turn is the
            # student's own prefix.
            msgs = deepcopy(list(traj.prompt_messages))
            if self.config.inject_hint and attr.hint:
                msgs[-1]["content"] = USER_HINT_TEMPLATE.format(
                    prompt=msgs[-1]["content"], hint=attr.hint)
            base = list(self.tokenizer.apply_chat_template(
                msgs, add_generation_prompt=True, enable_thinking=False))
            return base + prefix_ids

        # assistant_note: hint spliced into the assistant turn.
        ids = list(traj.prompt_ids) + prefix_ids
        if self.config.inject_hint and attr.hint:
            ids += self._encode(REWRITE_HINT_PREFIX.format(hint=attr.hint))
        return ids

    def rewrite_batch(self, items: List[tuple]) -> List[RewriteResult]:
        """items: list of (traj, attr). Batched for vLLM efficiency."""
        prompts = [self.build_continuation_ids(t, a) for (t, a) in items]
        raw_texts = self.continuation_fn(prompts)
        results = []
        for (traj, attr), raw in zip(items, raw_texts):
            quote_tok_len = len(self._encode(attr.matched_span)) if attr.matched_span else 0
            text, ids, stop = truncate(raw, self.trunc, self._encode, quote_tok_len=quote_tok_len)
            results.append(RewriteResult(text, ids, stop_reason=stop))
        return results

    def rewrite(self, traj: Trajectory, attr: Attribution) -> RewriteResult:
        return self.rewrite_batch([(traj, attr)])[0]
