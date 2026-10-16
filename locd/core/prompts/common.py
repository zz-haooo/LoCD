"""Scene-agnostic prompt pieces: hint injection, feedback blocks, counterfactual filter."""
from __future__ import annotations

# Optional (AttributorConfig.counterfactual_filter): drop hints that describe
# something the model would have done anyway.
COUNTERFACTUAL_BLOCK = """\
- Apply a COUNTERFACTUAL test before flagging: if a competent solver continuing
  from this point WITHOUT your hint would still plausibly reach the correct
  answer, do NOT flag it -- your hint would carry no information. Flag only
  places where the current line of reasoning cannot reach the answer, or where
  the natural next step is wrong.
"""

# hint_injection="assistant_note": hint block + restart cue spliced into the
# assistant turn (the cue is shared by both views).
REWRITE_RESTART_CUE = "\n\nLet me redo this step from here.\n\n"
REWRITE_HINT_NOTE = "\n\n[Note: {hint}]"
REWRITE_HINT_PREFIX = REWRITE_HINT_NOTE + REWRITE_RESTART_CUE

# hint_injection="user_turn" (default): the hint goes into the user turn, the
# same position OPSD uses for privileged information.
USER_HINT_TEMPLATE = (
    "{prompt}\n\n[Guidance for this attempt (do not mention or acknowledge this "
    "note in your answer): {hint}]"
)


def build_feedback_block(feedback: str, ground_truth: str) -> str:
    """Privileged block shown to the attributor: feedback plus the reference."""
    parts = []
    if feedback:
        parts.append(feedback.strip())
    if ground_truth:
        parts.append(f"Reference solution / answer:\n{ground_truth.strip()}")
    return "\n\n".join(parts) if parts else "(no reference information provided)"
