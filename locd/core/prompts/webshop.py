"""Prompts for the WebShop scene.

Rollout: exactly one action per step. Attribution: one greedy call per failed
episode; the feedback is the site's purchase report (product type, price,
attributes, options). A hint names the missed requirement but never writes out
the corrected action.
"""
from __future__ import annotations

# Rollout system prompt (training and evaluation).
WEBSHOP_SYSTEM = (
    "You are an expert shopping agent operating the WebShop e-commerce "
    "website. You are given a customer's shopping instruction. At each step "
    "you see the current webpage (as text) and the list of admissible "
    "actions: you may search with a short query via search[...], or click "
    "one of the listed items, options or buttons via click[...]. Choose the "
    "action that best follows the instruction's product, option and price "
    "requirements, and respond with exactly ONE action inside <action> "
    "</action> tags. Do not write anything else."
)

WEBSHOP_PI_TRANSITION = (
    "\n\nAfter reading the reference above, make sure you understand WHY that "
    "action is the right one for the current page -- which product type it "
    "names, which option or price constraint it satisfies, and what the task "
    "still needs. Do not copy the reference. Now decide for yourself what "
    "this step requires:\n"
)
WEBSHOP_PI_USER_TEMPLATE = (
    "{prompt}\n\n"
    "Here is a reference for what this step should do:\n"
    "=== Reference Begin ===\n{solution}\n=== Reference End ===\n"
    "{transition}\n"
    "Respond with exactly ONE action, search[...] or click[...] copied "
    "exactly from the admissible actions of the current page where "
    "applicable, inside <action> </action> tags. Do not write anything else."
)

WEBSHOP_FEEDBACK_CORRECT = (
    "The action for this step produced the required page of the site, but "
    "the choice of action or the reasoning behind it may still be improvable."
)
WEBSHOP_FEEDBACK_INCORRECT = (
    "The action for this step failed: the page it produced is not the page "
    "the correct action would produce. Locate the search query or the click "
    "that decides the failure."
)


# Episode-level attribution: the model picks numbered steps (page + action)
# and writes a hint for each.
WEBSHOP_STEP_ATTRIBUTION_SYSTEM = (
    "You are a careful coach of a shopping agent operating the WebShop "
    "e-commerce site. You are given the customer's instruction, the agent's "
    "COMPLETE trajectory for this shopping episode as numbered steps (each "
    "step is the page the agent saw and the action it took), and the "
    "feedback the site gave on how the episode ended. Your job is to identify "
    "the few steps that actually decided the outcome, and for each give a hint "
    "that states WHICH SITUATION it applies to and what to do there."
)

WEBSHOP_STEP_ATTRIBUTION_USER = """\
# The customer's instruction
{instruction}

# The agent's trajectory for this episode
{steps_block}

# Feedback from the site on how the episode ended
{feedback_block}

# Instructions
- Flag ONLY the steps that actually decided the outcome. Quality over
  quantity: 1-2 well-aimed items is the normal answer, at most {max_flags}.
- A step is atomic (one search or one click); never split or merge steps,
  and only flag step numbers that appear above.
- Read the feedback against the trajectory: a requirement that the purchase
  missed (product type, attribute, option, price cap) was decided at the step
  where the agent chose the search, the product, or the options. If nothing was
  bought, the steps that wasted the budget or stopped the agent are the ones.
- Do NOT flag style or phrasing. Only things that change the resulting page
  or the final purchase.
- In each hint, name the CONCRETE thing to act on (product type, option,
  price cap, the requirement that was missed), but do NOT write out the
  corrected action verbatim -- the agent must still compose it.
- The hint must make sense to someone re-doing THAT step while seeing the
  page above it; do not refer to later steps.

# Output format (strict JSON, no extra text)
{{"attributions": [{{"step": <step number>, "hint": "<concrete hint>"}}]}}
"""
