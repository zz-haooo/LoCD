"""CPU test of the WebShop episode pipeline (real simulator, mocked LLM).

The mock agents are scripted from stored expert actions only to get agents that
are known to win or lose; the code under test never reads them.

  1. a winning agent produces positives only;
  2. a losing agent: the purchase report names what was missed, the attribution
     prompt carries it, and only rewrite rows are emitted;
  3. correction filter: "format" keeps executable actions, "outcome" keeps a fix
     only if the replayed episode scores higher;
  4. nothing sent to the simulator mentions an expert.

Run with the judge service listening:
  WEBSHOP_JUDGE_PORT=19880 python locd/tests/test_webshop_episode.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from locd.paths import DATA_DIR, DEFAULT_MODEL  # noqa: E402
os.environ.setdefault("WEBSHOP_JUDGE_PORT", "19880")

import pandas as pd  # noqa: E402

from locd.core.prompts.webshop import WEBSHOP_STEP_ATTRIBUTION_USER  # noqa: E402
from locd.core.webshop_rollout import (  # noqa: E402
    build_training_samples, make_correction_filter, parse_step_attributions,
    run_episodes, _fmt_feedback_block, _fmt_steps_block)
from locd.data.webshop_judge import step_webshop_episodes  # noqa: E402


class _Tok:
    def __init__(self, model=os.environ.get("LOCD_TOKENIZER", DEFAULT_MODEL)):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model)

    def apply_chat_template(self, convs, add_generation_prompt=True, enable_thinking=False):
        return self.tok.apply_chat_template(
            convs, tokenize=True, add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking)


class _RR:
    def __init__(self, text):
        self.correction_text = text
        self.correction_ids = [1, 2, 3]


def _scripted(tok, tasks, policy):
    """generate_fn that answers each live episode with policy(task, step)."""
    state = {}

    def generate(ids_list):
        outs = []
        for ids in ids_list:
            text = tok.tok.decode(ids)
            for t in tasks:
                if t["instruction"][:80] in text:
                    r = state.get(t["goal_id"], 0)
                    state[t["goal_id"]] = r + 1
                    outs.append(f"<action>{policy(t, r)}</action>")
                    break
            else:
                outs.append("<action>search[toothpaste]</action>")
        return outs
    return generate


def _winner(t, r):
    acts = t["gold_actions"]
    return acts[r] if r < len(acts) else "click[Buy Now]"


def _loser(t, r):
    """Search like the expert, open the first product and buy at once (no options)."""
    acts = t["gold_actions"]
    if r == 0:
        return acts[0]
    if r == 1:
        return next(a for a in acts[1:] if a.startswith("click[") and a.lower().startswith("click[b0"))
    return "click[Buy Now]"


def main() -> int:
    tok = _Tok()
    df = pd.read_parquet(DATA_DIR + "/webshop_task_off_train.parquet")
    pool = [json.loads(str(x)) for x in df["webshop_task_json"]]
    tasks = [t for t in pool if t["gold_actions"] and any(
        a.startswith("click[") and not a.lower().startswith(("click[b0", "click[buy", "click[back", "click[next", "click[<", "click[>"))
        for a in t["gold_actions"][2:-1])][:6]
    assert len(tasks) >= 4, len(tasks)

    # ---- 1. winning agent -------------------------------------------------
    eps = run_episodes(tasks, tok, _scripted(tok, tasks, _winner), step_webshop_episodes,
                       max_steps=10, max_prompt_tokens=11000)
    assert all(e.success for e in eps), [(e.goal_id, e.final_reward) for e in eps]
    samples = build_training_samples(eps, {}, seed=1)
    assert samples and all(s.reward == 1.0 for s in samples)
    print(f"[1] winning agent: {len(eps)}/{len(eps)} success, {len(samples)} positives, 0 rewrite")

    # ---- 2. losing agent: the simulator names what was missed --------------
    eps = run_episodes(tasks, tok, _scripted(tok, tasks, _loser), step_webshop_episodes,
                       max_steps=10, max_prompt_tokens=11000)
    assert not any(e.success for e in eps)
    bought = [x for x in eps if x.finished and not x.no_action]
    assert bought, "the losing agent must complete at least one purchase"
    e = bought[0]
    fb = _fmt_feedback_block(e)
    unbought = [x for x in eps if not (x.finished and not x.no_action) and x.steps]
    for x in unbought:
        assert "nothing was bought" in _fmt_feedback_block(x)
    print("    feedback block of the first losing episode:\n      " + fb.replace("\n", "\n      "))
    assert "NOT selected" in fb or "NOT found" in fb or "OVER the cap" in fb or "does NOT match" in fb, fb
    assert "Bought:" in fb
    # no expert wording anywhere in what the attributor is shown
    prompt = WEBSHOP_STEP_ATTRIBUTION_USER.format(
        instruction=e.task["instruction"], steps_block=_fmt_steps_block(e),
        feedback_block=fb, max_flags=3)
    for w in ("expert", "EXPERT", "PRIVILEGED", "gold"):
        assert w not in prompt, f"'{w}' leaked into the attribution prompt"
    flags = parse_step_attributions(
        '{"attributions": [{"step": 2, "hint": "choose the required option before buying"}]}',
        n_steps=len(e.steps), max_flags=3)
    assert flags and flags[0]["step"] == 1
    print(f"[2] losing agent: prompt carries the purchase report ({len(prompt)} chars), no expert wording")

    # ---- 2b. routing by outcome: rewrite rows only, no positives -----------
    attrs = {i: [{"step": min(1, len(ep.steps) - 1), "hint": "choose the required option before buying"}]
             for i, ep in enumerate(eps)}
    samples = build_training_samples(eps, attrs, seed=1)
    rw = [s for s in samples if s.reward == 0]
    pos = [s for s in samples if s.reward == 1]
    assert rw and not pos, (len(rw), len(pos))
    assert all(s.forced and s.forced[0].meta.get("own_prefix") is not None for s in rw)
    assert all("gold" not in " ".join(s.forced[0].meta) for s in rw)
    print(f"[2b] routing: {len(rw)} rewrite rows, {len(pos)} positives (failed episodes give none)")

    # ---- 3. correction filter, bar = format --------------------------------
    filt = make_correction_filter(step_webshop_episodes)
    s = rw[0]
    attr = s.forced[0]
    task = next(t for t in tasks if t["goal_id"] == s.goal_id)
    own_prefix = attr.meta["own_prefix"]
    ok_action = task["gold_actions"][len(own_prefix)]

    def run(f, text, a=attr):
        return f([(None, a)], [_RR(text)])[0]

    assert run(filt, f"<action>{ok_action}</action>"), "an executable step must be KEPT"
    assert not run(filt, "<action>click[not a real button xyz]</action>"), "no-op must be DROPPED"
    assert not run(filt, "no action here"), "unparseable must be DROPPED"
    print(f"[3] format filter OK (checked={filt.state['checked']}, kept={filt.state['kept']})")

    # ---- 3b. bar = outcome: play the episode out from the fix ---------------
    base = attr.meta["orig_reward"]
    assert attr.meta["conv"] and attr.meta["step_index"] == len(own_prefix)

    def continuation(policy):
        """generate_ids_fn for one item: step i is policy(task, len(own_prefix) + 1 + i)."""
        n = {"i": 0}

        def gen(ids_list):
            outs = []
            for _ in ids_list:
                outs.append(f"<action>{policy(task, len(own_prefix) + 1 + n['i'])}</action>")
                n["i"] += 1
            return outs
        return gen

    def ofilt(policy):
        return make_correction_filter(step_webshop_episodes, tok=tok,
                                      generate_ids_fn=continuation(policy),
                                      max_steps=10, max_prompt_tokens=11000,
                                      verify="outcome")

    f_win = ofilt(_winner)
    assert run(f_win, f"<action>{ok_action}</action>"), \
        f"a fix whose continuation buys the right product (reward 1.0 > {base}) must be KEPT"
    assert f_win.state["improved"] == 1 and f_win.state["extra_steps"] > 0
    f_lose = ofilt(lambda t, r: "click[Buy Now]")
    assert not run(f_lose, f"<action>{ok_action}</action>"), \
        "a fix after which the agent still buys without options (no gain) must be DROPPED"
    assert f_lose.state["not_better"] == 1
    assert not run(ofilt(_winner), "<action>click[not a real button xyz]</action>")
    assert not run(ofilt(_winner), "no action here")
    f_idle = make_correction_filter(step_webshop_episodes, tok=tok,
                                    generate_ids_fn=lambda ids: ["I am thinking." for _ in ids],
                                    max_steps=10, max_prompt_tokens=11000, verify="outcome")
    assert not run(f_idle, f"<action>{ok_action}</action>")
    try:
        make_correction_filter(step_webshop_episodes, verify="outcome")
        raise AssertionError("verify=outcome without tok/generate must be rejected")
    except ValueError:
        pass
    print(f"[3b] outcome filter OK (base reward {base:.2f}; winning continuation kept, "
          f"unchanged-outcome continuation dropped, idle continuation dropped)")

    print("TEST WEBSHOP EPISODE: ALL OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
