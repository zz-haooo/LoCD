"""Prompt package.

Scene-specific prompts live in math.py / code.py / webshop.py / alfworld.py;
``get_prompt_pack(scene)`` in registry.py is the dispatch point. Only the
scene-agnostic pieces are re-exported here.
"""
from locd.core.prompts.common import (  # noqa: F401
    COUNTERFACTUAL_BLOCK,
    REWRITE_HINT_PREFIX,
    REWRITE_RESTART_CUE,
    USER_HINT_TEMPLATE,
    build_feedback_block,
)
from locd.core.prompts.registry import get_prompt_pack  # noqa: F401
