"""Prompts for the code scene (Codeforces)."""
from __future__ import annotations

CODE_ATTRIBUTION_SYSTEM = (
    "You are a careful competitive-programming coach. You are given a problem, "
    "a student's attempt (reasoning followed by a Python program), and "
    "privileged reference information. Your job is to point at the specific "
    "sentence in the reasoning, or the specific line of code, where the "
    "attempt first goes wrong or could be decisively improved, and for each "
    "give a process-level hint that states WHICH SITUATION it applies to and "
    "what to do there."
)

CODE_ATTRIBUTION_USER = """\
# Problem
{question}

# Student attempt (reasoning, then the program in a ```python block)
{response}

# Reference information (PRIVILEGED -- for your diagnosis only)
{feedback_block}

# Instructions
- The program FAILED on the official tests (wrong answer, crash, or timeout).
  Flag ONLY the first genuine defect that actually decides the failure: a
  wrong step in the reasoning (an incorrect invariant, a misread constraint,
  a wrong complexity assumption) or the first code line that implements that
  wrong step. Quality over quantity.
- Return AT MOST {max_states} items, and only the ones genuinely worth fixing.
  If a step is correct and reasonable, do NOT flag it. Never invent problems
  just to reach the maximum.
- Do NOT flag style: variable names, comments, formatting, "could be more
  pythonic". Only things that change correctness or complexity.
- For each real issue: COPY one SHORT span verbatim from the attempt --
  either one COMPLETE sentence of the reasoning, or one COMPLETE code line
  (a full statement, not a fragment of an expression). At most about 200
  characters. Prefer the FIRST place things go wrong.
- IMPORTANT -- what happens to that span: it, and everything after it, is
  DELETED, and the student rewrites from the start of that span WITHOUT being
  able to see it. Therefore:
    * start the span at the beginning of a complete sentence or a complete
      code line; never start mid-sentence or inside an expression;
    * in the hint, do NOT point back at the deleted text with "this
      calculation", "this line", "the above" or "it" -- neither the student
      nor the teacher can see it any more.
- Copy the span exactly as it appears so it can be located.
- The hint must be PROCESS-LEVEL guidance, and it must be CONCRETE: name the
  actual variables, data structures, constraints or complexity bounds of THIS
  problem. State the situation it applies to, then what to do there, and --
  where useful -- which tempting route to avoid and why. Saying "the algorithm
  is wrong, use a different one" or "check your indices" is useless because
  the student cannot act on it.
- You MAY name the intended approach ("a monotonic stack", "binary search on
  the answer") -- but you must NOT write out the corrected code, and must NOT
  paste or adapt code from the reference. The student must still implement it.
{counterfactual_block}
# What a good hint looks like (STRUCTURE ONLY -- there is deliberately no
# worked example here, so there is nothing for you to copy)
A good hint reads, in this order:
  1. the SITUATION, naming the concrete objects involved --
     "When updating dp[i] from the previous row in the loop over pairs";
  2. the ACTION, concrete enough to carry out --
     "you need the maximum over the window [i-k, i-1], which a deque gives in
     O(1), not the plain max() over the slice";
  3. optionally the TEMPTING ROUTE to avoid, with the reason --
     "rather than recomputing max(x[j-k:j]) each step, which is O(n*k) and
     will not fit the 2-second limit for n=2*10^5".
Replace every reference with the real names from THIS attempt. If your hint
would read exactly the same for a different problem, it is too vague --
rewrite it.

# Output format (strict JSON, no extra text)
{{"attributions": [{{"span": "<one complete reasoning sentence or complete code line, copied verbatim, <=200 chars>", "hint": "<concrete, process-level hint naming this problem's objects>"}}]}}
"""

# OPSD-style PI templates: same as math, but the answer is a program.
CODE_PI_TRANSITION = (
    "\n\nAfter reading the reference above, make sure you truly understand the "
    "reasoning behind it — do not copy or paraphrase the code. Now solve the "
    "problem yourself with your own reasoning, then give a complete Python 3 "
    "solution. Think step by step, and feel free to backtrack and reconsider "
    "if an approach does not work out:\n"
)
CODE_PI_USER_TEMPLATE = (
    "{prompt}\n\n"
    "Here is a reference solution to this problem:\n"
    "=== Reference Solution Begin ===\n{solution}\n=== Reference Solution End ===\n"
    "{transition}\n"
    "Present your final solution in a ```python code block. The solution must "
    "read input from stdin and print the output to stdout."
)

CODE_FEEDBACK_CORRECT = (
    "The submitted program passed the official tests, but the reasoning or the "
    "implementation may still be improvable."
)
CODE_FEEDBACK_INCORRECT = (
    "The submitted program failed the official tests (wrong answer, crash, or "
    "timeout); locate where the reasoning or the code first goes wrong."
)
