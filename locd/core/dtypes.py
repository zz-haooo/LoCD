"""Plain dataclasses shared across the LoCD pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Trajectory:
    """One student rollout plus everything needed to attribute/rewrite it."""

    sample_id: str
    prompt_messages: List[Dict[str, str]]          # chat messages for x (system/user)
    question: str                                  # raw problem text (for prompts)
    response_text: str                             # y  (student trajectory, no hint)
    prompt_ids: List[int]                          # token ids of the templated prompt
    response_ids: List[int]                        # token ids of y
    response_offsets: List[tuple] = field(default_factory=list)  # per-resp-token (char_s, char_e)
    feedback: Optional[str] = None                 # external NL feedback f
    reward: Optional[float] = None                 # task reward if available
    ground_truth: Optional[str] = None             # gold answer / solution
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Attribution:
    """One (hint, token prefix) pair produced by the attributor."""

    hint: str                                      # h_k : how to fix, process-level
    prefix_tok_end: int                            # response-token index: s_k ends here
    matched_span: str = ""                         # the quote the attributor pointed at
    match_level: str = "exact"                     # exact|normalized|fuzzy|fail
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RewriteResult:
    """A hint-conditioned local correction (after truncation)."""

    correction_text: str                           # tilde a_k (already truncated)
    correction_ids: List[int]
    stop_reason: str = "unknown"                    # why truncation stopped
    meta: Dict[str, Any] = field(default_factory=dict)
