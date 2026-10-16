"""Prompt-pack registry: the single dispatch point for scene-specific prompts.

To add a scene, add a module with the same constant names and one PromptPack
entry here.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from locd.core.prompts.webshop import (
    WEBSHOP_FEEDBACK_CORRECT, WEBSHOP_FEEDBACK_INCORRECT,
    WEBSHOP_PI_TRANSITION, WEBSHOP_PI_USER_TEMPLATE,
)
from locd.core.prompts.alfworld import (
    ALFWORLD_FEEDBACK_CORRECT, ALFWORLD_FEEDBACK_INCORRECT,
    ALFWORLD_PI_TRANSITION, ALFWORLD_PI_USER_TEMPLATE,
)
from locd.core.prompts.code import (
    CODE_ATTRIBUTION_SYSTEM, CODE_ATTRIBUTION_USER, CODE_FEEDBACK_CORRECT,
    CODE_FEEDBACK_INCORRECT, CODE_PI_TRANSITION, CODE_PI_USER_TEMPLATE,
)
from locd.core.prompts.math import (
    ATTRIBUTION_SYSTEM, ATTRIBUTION_USER, FEEDBACK_CORRECT, FEEDBACK_INCORRECT,
    PI_TRANSITION, PI_USER_TEMPLATE,
)


@dataclass(frozen=True)
class PromptPack:
    """All scene-specific prompts behind one scene-neutral interface.

    Format keys:
      attribution_user : {question} {response} {feedback_block} {max_states}
                         {counterfactual_block}
      pi_user_template : {prompt} {solution} {transition}
    """
    scene: str
    attribution_system: Optional[str]   # None for the episode scenes (WebShop, ALFWorld)
    attribution_user: Optional[str]
    feedback_correct: str
    feedback_incorrect: str
    pi_user_template: str  # OPSD-style teacher prompt
    pi_transition: str


PACKS: dict = {
    "math": PromptPack(
        scene="math",
        attribution_system=ATTRIBUTION_SYSTEM,
        attribution_user=ATTRIBUTION_USER,
        feedback_correct=FEEDBACK_CORRECT,
        feedback_incorrect=FEEDBACK_INCORRECT,
        pi_user_template=PI_USER_TEMPLATE,
        pi_transition=PI_TRANSITION,
    ),
    "code": PromptPack(
        scene="code",
        attribution_system=CODE_ATTRIBUTION_SYSTEM,
        attribution_user=CODE_ATTRIBUTION_USER,
        feedback_correct=CODE_FEEDBACK_CORRECT,
        feedback_incorrect=CODE_FEEDBACK_INCORRECT,
        pi_user_template=CODE_PI_USER_TEMPLATE,
        pi_transition=CODE_PI_TRANSITION,
    ),
    "alfworld": PromptPack(
        scene="alfworld",
        attribution_system=None,
        attribution_user=None,
        feedback_correct=ALFWORLD_FEEDBACK_CORRECT,
        feedback_incorrect=ALFWORLD_FEEDBACK_INCORRECT,
        pi_user_template=ALFWORLD_PI_USER_TEMPLATE,
        pi_transition=ALFWORLD_PI_TRANSITION,
    ),
    "webshop": PromptPack(
        scene="webshop",
        attribution_system=None,
        attribution_user=None,
        feedback_correct=WEBSHOP_FEEDBACK_CORRECT,
        feedback_incorrect=WEBSHOP_FEEDBACK_INCORRECT,
        pi_user_template=WEBSHOP_PI_USER_TEMPLATE,
        pi_transition=WEBSHOP_PI_TRANSITION,
    ),
}


def get_prompt_pack(scene: str) -> PromptPack:
    if scene not in PACKS:
        raise ValueError(f"unknown scene {scene!r}; known: {sorted(PACKS)}")
    return PACKS[scene]
