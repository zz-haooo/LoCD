"""Prompts for the math scene."""
from __future__ import annotations

# Attribution. No worked example (the model would copy it); hints must be
# concrete; the flagged sentence is deleted together with everything after it.

ATTRIBUTION_SYSTEM = (
    "You are a careful reasoning coach. You are given a problem, a student's "
    "attempt, and privileged reference information. Your job is to point at the "
    "specific sentences in the student's attempt where the reasoning first goes "
    "wrong or could be decisively improved, and for each give a process-level "
    "hint that states WHICH SITUATION it applies to and what to do there."
)

ATTRIBUTION_USER = """\
# Problem
{question}

# Student attempt
{response}

# Reference information (PRIVILEGED -- for your diagnosis only)
{feedback_block}

# Instructions
- Read the # Feedback line above FIRST. If it states the final answer is
  INCORRECT, then a genuine reasoning error necessarily exists somewhere in the
  attempt, and your job is to locate the first one -- "the attempt looks mostly
  reasonable" is NOT a reason to give up, because a wrong final answer
  guarantees that some concrete sentence goes wrong. Return an empty list ONLY
  if, after checking the attempt step by step against the reference
  information, you truly cannot pin down any single sentence where the
  reasoning goes wrong -- never as a way to be safe or polite.
- Flag ONLY genuine mistakes or clearly suboptimal steps that actually affect
  the outcome. Quality over quantity.
- Return AT MOST {max_states} items, and only the ones genuinely worth fixing.
  If a step is correct and reasonable, do NOT flag it. Never invent problems
  just to reach the maximum.
- Do NOT flag presentation: wording, formatting, verbosity, "could be stated more
  clearly", restating the problem, or a step that is correct but unjustified.
  Only mathematical content that changes the outcome.
- For each real issue: COPY one COMPLETE SENTENCE verbatim from the student
  attempt, marking exactly where the problem begins. Keep it SHORT -- one
  sentence, at most about 200 characters. If the faulty step is a long formula
  block, copy only the sentence that INTRODUCES it, not the block.
- IMPORTANT -- what happens to that sentence: it, and everything after it, is
  DELETED, and the student rewrites from its first character WITHOUT being able
  to see it. Therefore:
    * start the span at the beginning of a complete sentence; never start
      mid-sentence, inside a formula, or inside a LaTeX block;
    * in the hint, do NOT point back at the deleted text with "this
      calculation", "this step", "the above" or "it" -- neither the student nor
      the teacher can see it any more.
- Copy the sentence exactly as it appears so it can be located, and prefer the
  FIRST place things go wrong.
- The hint must be PROCESS-LEVEL guidance, and it must be CONCRETE: name the
  actual quantities, relations, equations or variables of THIS problem. State the
  situation it applies to, then what to do there, and -- where useful -- which
  tempting route to avoid and why. A hint that only states a general principle
  ("derive properties first", "be careful with signs", "avoid assumptions") is
  useless, because the student cannot act on it.
- Do NOT state the final numerical answer or copy the reference answer. The
  student must still do the work.
{counterfactual_block}
# What a good hint looks like (STRUCTURE ONLY -- there is deliberately no worked
# example here, so there is nothing for you to copy)
A good hint reads, in this order:
  1. the SITUATION, naming the concrete objects involved --
     "When computing <the specific quantity> from <the specific given relation>";
  2. the ACTION, concrete enough to carry out --
     "express <X> in terms of <Y> and substitute it into <the specific equation>";
  3. optionally the TEMPTING ROUTE to avoid, with the reason --
     "rather than <the shortcut>, which <why it fails here>".
Replace every <...> with the real quantities, relations and variable names from
THIS attempt. If your hint would read exactly the same for a different problem,
it is too vague -- rewrite it.

# Output format (strict JSON, no extra text)
{{"attributions": [{{"span": "<one complete sentence copied verbatim from the attempt, <=200 chars>", "hint": "<concrete, process-level hint naming this problem's quantities>"}}]}}
"""

# OPSD-style PI templates (verbatim from the OPSD repo).
PI_TRANSITION = (
    "\n\nAfter reading the reference solution above, make sure you truly understand "
    "the reasoning behind each step — do not copy or paraphrase it. Now, using your "
    "own words and independent reasoning, derive the same final answer to the problem above. "
    "Think step by step, explore different approaches, and don't be afraid to backtrack "
    "or reconsider if something doesn't work out:\n"
)
PI_USER_TEMPLATE = (
    "{prompt}\n\n"
    "Here is a reference solution to this problem:\n"
    "=== Reference Solution Begin ===\n{solution}\n=== Reference Solution End ===\n"
    "{transition}\n"
    "Please reason step by step, and put your final answer within \\boxed{{}}."
)

FEEDBACK_CORRECT = "The final answer is correct but the reasoning may be improvable."
FEEDBACK_INCORRECT = "The final answer is incorrect; locate where the reasoning first goes wrong."
