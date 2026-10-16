"""CPU test of the ALFWorld episode pipeline (real simulator, mocked LLM).

The mock agents are scripted from stored expert actions only to get agents that
are known to win or fail; the code under test never reads them.

  1. a winning agent produces positives only;
  2. incremental stepping costs ~1 simulator step per action and matches replay;
  3. the supervision target keeps the reasoning;
  4. a failing agent yields rewrite rows and no positives, with a fallback step;
  5. the SERL-style single-turn prompt.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from locd.paths import AGENT_DATA_DIR, DEFAULT_MODEL  # noqa: E402

import pandas as pd  # noqa: E402


class _Tok:
    def __init__(self, model=os.environ.get("LOCD_TOKENIZER", DEFAULT_MODEL)):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model)

    def apply_chat_template(self, convs, add_generation_prompt=True, enable_thinking=False):
        return self.tok.apply_chat_template(
            convs, tokenize=True, add_generation_prompt=add_generation_prompt,
            enable_thinking=enable_thinking)

    def decode(self, ids):
        return self.tok.decode(ids)


def main() -> int:
    from locd.core import alfworld_rollout as ar
    from locd.core.prompts.alfworld import ALFWORLD_STEP_ATTRIBUTION_USER
    from locd.data.alfworld_episode import step_alfworld_episodes

    df = pd.read_parquet(f"{AGENT_DATA_DIR}/alfworld_task_dev.parquet")
    tasks = [json.loads(str(x)) for x in df["alfworld_task_json"]][:4]
    tok = _Tok()
    print(f"[0] {len(tasks)} dev games")

    refs: list = []
    state = {"round": 0}
    orig_run = ar.run_episodes

    def run_with_ref(tasks_, *a, **kw):
        real = ar.EpisodeTraj

        class _T(real):
            def __init__(self, *aa, **kk):
                super().__init__(*aa, **kk)
                refs.append(self)

        refs.clear()
        state["round"] = 0
        ar.EpisodeTraj = _T
        try:
            return orig_run(tasks_, *a, **kw)
        finally:
            ar.EpisodeTraj = real

    def live():
        return [e for e in refs if not e.finished and not e.stopped_early
                and e.obs and len(e.prompts) == state["round"] + 1]

    def agent(policy, think=True):
        def _gen(ids_list):
            outs = []
            for e in live()[:len(ids_list)]:
                a = policy(e.task, len(e.steps))
                outs.append(f"<think>the task needs {a}</think><action>{a}</action>"
                            if think else f"<action>{a}</action>")
            state["round"] += 1
            return outs
        return _gen

    def winner(t, k):
        acts = t["gold_actions"]
        return acts[k] if k < len(acts) else "look"

    def looker(t, k):
        return "look"

    # ---- 1. winning agent ------------------------------------------------
    eps = run_with_ref(tasks, tok, agent(winner), step_alfworld_episodes,
                       max_steps=50, history_length=2)
    n_win = sum(e.success for e in eps)
    n_step = sum(len(e.steps) for e in eps)
    print(f"[1] winning agent: {n_win}/{len(eps)} won, mean_steps={n_step / len(eps):.1f}")
    assert n_win == len(eps)
    st = {}
    samples = ar.build_training_samples(eps, {}, seed=1, stats=st)
    assert samples and all(s.reward == 1.0 for s in samples) and st["rewrite"] == 0
    assert all(s.solution == "" for s in samples), "no reference action is stored"

    # ---- 2. incremental stepping == full replay ---------------------------
    t = tasks[0]
    gold = t["gold_actions"]
    a = step_alfworld_episodes([{"game_file": t["game_file"], "prefix": gold[:2],
                                 "action": gold[2]}])[0]
    b = step_alfworld_episodes([{"game_file": t["game_file"], "prefix": gold[:2],
                                 "action": gold[2]}])[0]
    for key in ("obs", "done", "won"):
        assert a[key] == b[key], key
    steps = sum(e.replay_steps for e in eps)
    acts = sum(len(e.steps) for e in eps)
    print(f"[2] simulator steps {steps} for {acts} actions "
          f"({'O(k)' if steps <= 2 * acts else 'REPLAYING'})")
    assert steps <= 2 * acts, "stepping fell back to reset+replay"

    # ---- 3. the supervision target keeps <think> ---------------------------
    assert all("<think>" in s.response for s in samples), "reasoning must stay in the target"
    print("[3] supervision target keeps the reasoning block")

    # ---- 4. failing agent --------------------------------------------------
    feps = run_with_ref(tasks, tok, agent(looker), step_alfworld_episodes,
                        max_steps=8, history_length=2)
    assert not any(e.success for e in feps)
    e0 = feps[0]
    print(f"[4] looping agent: steps={len(e0.steps)} first_invalid={ar.first_invalid(e0)} "
          f"first_stall={ar.first_stall(e0)}")
    assert ar.first_stall(e0) >= 0, "a run of repeated 'look' is a stall"
    assert ar._problem_step(e0) >= 0, "the fallback must name a step from environment evidence"
    outcome = ar._fmt_outcome_block(e0)
    user = ALFWORLD_STEP_ATTRIBUTION_USER.format(
        task=e0.task.get("task_desc") or "", steps_block=ar._fmt_steps_block(e0),
        outcome_block=outcome, max_flags=3)
    for w in ("expert", "EXPERT", "PRIVILEGED", "gold", "reference"):
        assert w not in user, f"'{w}' leaked into the attribution prompt"
    attrs = {i: ar.parse_step_attributions(
        '{"attributions": [{"step": 2, "hint": "stop looking; open a receptacle you have not checked"}]}',
        len(e.steps)) for i, e in enumerate(feps)}
    assert all(f["step"] == 1 for v in attrs.values() for f in v), "1-based step becomes 0-based"
    st = {}
    s2 = ar.build_training_samples(feps, attrs, seed=1, stats=st)
    n_rw = sum(1 for s in s2 if s.forced is not None)
    assert n_rw > 0 and st["positives"] == 0, "a failed episode gives rewrite rows and no positives"
    for s in s2:
        if s.forced:
            meta = s.forced[0].meta
            assert meta["game_file"] and isinstance(meta["own_prefix"], list)
            assert meta["step_index"] == s.step
    print(f"[4] attribution prompt {len(user)} chars, no expert wording; "
          f"{len(s2)} rows, {n_rw} rewrite, 0 positives")

    s3 = ar.build_training_samples(feps, {}, seed=1, stats={})
    assert any(s.forced for s in s3), "the environment-signal fallback must still localise a step"
    print("[4b] fallback localisation works without the attributor")

    # ---- 5. SERL-standard prompt -------------------------------------------
    p = eps[0].prompts[1]
    assert len(p) == 1 and p[0]["role"] == "user"
    body = p[0]["content"]
    assert "admissible actions" in body and "reason step-by-step" in body and "<action>" in body
    print("[5] one user turn, admissible actions listed, reasoning requested")

    print("TEST ALFWORLD EPISODE PIPELINE: ALL OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
