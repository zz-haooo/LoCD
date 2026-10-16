"""Tokenization helpers and the Trajectory builder.

Relies on a fast tokenizer's offset mapping for exact quote -> token alignment.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from locd.core.dtypes import Trajectory


def build_trajectory(
    tokenizer,
    sample_id: str,
    prompt_messages: List[Dict[str, str]],
    question: str,
    response_text: str,
    feedback: Optional[str] = None,
    ground_truth: Optional[str] = None,
    reward: Optional[float] = None,
    enable_thinking: bool = False,
    meta: Optional[dict] = None,
) -> Trajectory:
    prompt_ids = tokenizer.apply_chat_template(
        prompt_messages, add_generation_prompt=True, enable_thinking=enable_thinking)
    response_ids, offsets = tokenizer.encode_with_offsets(response_text)
    return Trajectory(
        sample_id=sample_id,
        prompt_messages=prompt_messages,
        question=question,
        response_text=response_text,
        prompt_ids=list(prompt_ids),
        response_ids=list(response_ids),
        response_offsets=offsets,
        feedback=feedback,
        reward=reward,
        ground_truth=ground_truth,
        meta=meta or {},
    )
