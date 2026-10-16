"""Prompts for the ALFWorld scene.

Rollout: one <action> per step with the last 2 observations in context.
Attribution: one greedy call per failed episode; the feedback is the trajectory
itself (including the simulator's refusals) plus the outcome. A hint may name a
seen object or receptacle but never writes out the command.
"""
from __future__ import annotations

ALFWORLD_STEP_ATTRIBUTION_SYSTEM = (
    "You are a careful coach of a household agent operating in a simulated "
    "home. You are shown the task and the agent's FULL attempt (every action "
    "and what it observed). The episode FAILED. Your job is to find the step "
    "where the attempt actually went wrong, using only what the agent itself "
    "saw and what the environment reported, and to give a concrete hint the "
    "agent can act on at that point."
)

ALFWORLD_STEP_ATTRIBUTION_USER = """\
# Task
{task}

# The agent's attempt (its own trajectory, step by step)
{steps_block}

# What the environment reported
{outcome_block}

# Instructions
- Identify the step of the AGENT's attempt where the episode was actually
  decided. Return AT MOST {max_flags} items. One well-aimed step is the normal
  answer; never invent extra ones.
- Prefer the EARLIEST step that causes the failure. A step that merely
  inherits an earlier mistake is not the place to fix it.
- Read the observations the way the environment gives them: "Nothing happens."
  means the action had no effect (wrong object copy, a missing prerequisite
  such as opening a receptacle or holding the object, or an action that does
  not apply here). Look for the first such step, for repeated actions or
  repeated looking and examining that never changed the situation, for objects
  the agent saw but did not use, and for a prerequisite the task needs
  (clean / heat / cool, opening a receptacle) that is missing or out of order.
- The agent's step numbers are the ones printed in its own trajectory (1-based).
- The hint must be CONCRETE and usable AT THAT STEP, built from what the agent
  has already observed: name the actual receptacle ('countertop 1') and object
  ('mug 2') and the state they were in. \"Explore more carefully\" is useless.
  Do NOT name anything the agent never saw.
- You MAY name the receptacle or object that should be acted on, but do NOT
  write out the command itself. The agent must still compose the action from
  its admissible list.
- Do NOT mention this analysis in the hint: the agent only sees the hint.

# Output format (strict JSON, no extra text)
{{"attributions": [{{"step": <1-based step number in the AGENT's trajectory>, "hint": "<concrete hint naming the actual receptacle, object and state>"}}]}}
"""


# OPSD-style PI templates (correct_mode="opsd").
ALFWORLD_PI_TRANSITION = (
    "\n\nAfter reading the reference above, make sure you understand WHY that "
    "action is the right one for the current situation -- which receptacle or "
    "object it names, what you are currently holding, and what the task still "
    "needs. Do not copy the reference. Now decide for yourself what this step "
    "requires:\n"
)
ALFWORLD_PI_USER_TEMPLATE = (
    "{prompt}\n\n"
    "Here is a reference for what this step should do:\n"
    "=== Reference Begin ===\n{solution}\n=== Reference End ===\n"
    "{transition}\n"
    # The format instruction must match the student's rollout format (reasoning
    # followed by one <action>); otherwise the KL drags the student off it.
    "Now reason step-by-step about the current situation -- briefly -- and "
    "then give exactly ONE action, copied exactly from the admissible actions "
    "of the current observation, inside <action> </action> tags."
)

ALFWORLD_FEEDBACK_CORRECT = (
    "The action for this step produced the required state of the world, but "
    "the choice of action or the reasoning behind it may still be improvable."
)
ALFWORLD_FEEDBACK_INCORRECT = (
    "The action for this step failed: after executing it, the state of the "
    "world is not what the correct action would have produced. Locate the "
    "first sentence of reasoning, or the action, that decides the failure."
)

# Rollout prompt, following the SERL / verl-agent ALFWorld setting (single turn,
# last 2 observations). Reasoning is required but not wrapped in <think> tags:
# Qwen3's non-thinking template already closes an empty <think> block.
ALFWORLD_ROLLOUT_NO_HIS = """\
You are an expert agent operating in the ALFRED Embodied Environment.
Your current observation is: {current_observation}
Your admissible actions of the current situation are: [{admissible_actions}].

Now it's your turn to take an action.
You should first reason step-by-step about the current situation: where the object you need can be, what you are holding, and what the task still needs. Keep the reasoning brief.
Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.
"""

ALFWORLD_ROLLOUT_WITH_HIS = """\
You are an expert agent operating in the ALFRED Embodied Environment. Your task is to: {task_description}
Prior to this step, you have already taken {step_count} step(s). Below are the most recent {history_length} observations and the corresponding actions you took: {action_history}
You are now at step {current_step} and your current observation is: {current_observation}
Your admissible actions of the current situation are: [{admissible_actions}].

Now it's your turn to take an action.
You should first reason step-by-step about the current situation: where the object you need can be, what you are holding, and what the task still needs. Keep the reasoning brief.
Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.
"""
