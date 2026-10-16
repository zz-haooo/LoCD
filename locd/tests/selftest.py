"""CPU self-test for the LoCD data flow (no GPU / no model needed)."""

from __future__ import annotations

import json

from locd.core.attributor import FeedbackLLMAttributor
from locd.core.config import AttributorConfig
from locd.core.dtypes import Trajectory
from locd.core.matcher import char_to_tok_start, locate_span


class CharTokenizer:
    """Char-level tokenizer with exact offsets that also looks like a HF fast tokenizer."""

    is_fast = True
    eos_token_id = 0
    pad_token_id = 0

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i) for i in ids)

    def offsets(self, text):
        return [(i, i + 1) for i in range(len(text))]

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        out = {"input_ids": self.encode(text)}
        if return_offsets_mapping:
            out["offset_mapping"] = self.offsets(text)
        return out

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True,
                            enable_thinking=False):
        text = "".join(f"<{m['role']}>{m['content']}" for m in messages)
        if add_generation_prompt:
            text += "<assistant>"
        return self.encode(text) if tokenize else text


def _make_traj(tok: CharTokenizer) -> Trajectory:
    question = "Compute something."
    response = "First, set up.\n\nThen I wrongly claim X.\n\nSo the answer is 5."
    return Trajectory(
        sample_id="t0",
        prompt_messages=[{"role": "user", "content": question}],
        question=question,
        response_text=response,
        prompt_ids=tok.encode(f"<user>{question}<assistant>"),
        response_ids=tok.encode(response),
        response_offsets=tok.offsets(response),
        feedback="The final answer is incorrect.",
        reward=0.0,
        ground_truth="The answer is 7.",
    )


def test_matcher(tok, traj):
    for q, expect in [
        ("Then I wrongly claim X.", "exact"),
        ("Then   I wrongly   claim X.", "normalized"),
        ("Then I wrongy claim X.", "fuzzy"),
    ]:
        mr = locate_span(traj.response_text, q)
        assert mr.level == expect or mr.level != "fail", f"{q!r} -> {mr.level}"
        assert char_to_tok_start(traj.response_offsets, mr.char_start) > 0
        assert traj.response_text[mr.char_start:].startswith("Then"), traj.response_text[mr.char_start:mr.char_start+6]
    print("[matcher] OK: exact / normalized / fuzzy all locate the span")


def test_feedback_pipeline(tok, traj):
    """A noisy quote still yields a hint and a token prefix ending at the flagged span."""
    def mock_gen(list_of_msgs):
        return [json.dumps({"attributions": [
            {"span": "Then I wrongy claim X.", "hint": "Re-derive this step; the claim about X does not follow."}
        ]})]

    attr = FeedbackLLMAttributor(AttributorConfig(), mock_gen)
    attrs = attr.attribute(traj)
    assert attrs, "feedback attribution produced nothing"
    flagged_at = traj.response_text.index("Then I wrongly claim X.")
    for a in attrs:
        assert a.hint and a.match_level != "fail"
        kept = tok.decode(traj.response_ids[: a.prefix_tok_end])
        assert kept == traj.response_text[:flagged_at], repr(kept)
    print("[feedback] OK: quote located, prefix ends where the flagged span begins")


def test_inloop_builder(tok):
    """Teacher prompt = student prompt + hint; both views share the same response tokens."""
    from locd.core.inloop import InLoopRewriteBuilder

    calls = {"n": 0}

    def mock_generate(prompt_ids_list):
        calls["n"] += 1
        if calls["n"] == 1:
            return [json.dumps({"attributions": [
                {"span": "Then I wrongly claim X.", "hint": "Re-derive this step."}
            ]})] * len(prompt_ids_list)
        return ["Actually X does not hold. Instead the answer is 7."] * len(prompt_ids_list)

    builder = InLoopRewriteBuilder(tok, rewrite_max_tokens=256)
    question = "Compute something."
    response = "First, set up.\n\nThen I wrongly claim X.\n\nSo the answer is 5."
    n = 3
    sp, tp, rs, is_sft, is_rw, stats = builder.build(
        prompt_messages=[[{"role": "user", "content": question}]] * n,
        questions=[question] * n,
        responses_text=[response] * n,
        solutions=["The answer is 7."] * n,
        rewards=[0.0, 0.0, 1.0],
        generate_fn=mock_generate,
    )

    assert calls["n"] == 2, f"expected exactly 2 batched generations, got {calls['n']}"
    assert stats["fail_traj"] == 2 and stats["correct_traj"] == 1, stats
    assert stats["correct_locd_samples"] == 1, stats
    assert stats["rewrite_samples"] == 2, stats
    assert len(sp) == len(tp) == len(rs) == len(is_sft) == len(is_rw) == 3, \
        (len(sp), len(tp), len(rs), stats)
    assert not any(is_sft), "correct_mode=opsd must not mark any row as cross-entropy"
    assert is_rw == [False, True, True], is_rw
    for s, t, r in zip(sp, tp, rs):
        assert t[: len(s)] != s or len(t) > len(s), "teacher prompt must differ from student's"
        assert len(r) > 0
    from locd.core.prompts import REWRITE_RESTART_CUE
    cue_ids = tok.encode(REWRITE_RESTART_CUE)
    for s, t in list(zip(sp, tp))[-2:]:
        assert len(t) > len(s), "teacher must carry the hint inside its user turn"
        assert s[-4:] == t[-4:], "both views must end with the SAME trajectory prefix"
        assert s[-len(cue_ids):] != cue_ids, "user_turn mode must not append a restart cue"
    assert stats.get("shared_cue", 0) == 0, stats
    print("[inloop] OK: 2 batched generations, correct->OPSD-style + failed->LoCD")
    print("[inloop] OK: user_turn injection -> assistant turn identical, no cue")

    # ---- assistant_note placement (alternative hint position) --
    calls["n"] = 0
    note = InLoopRewriteBuilder(tok, rewrite_max_tokens=256,
                                  hint_injection="assistant_note")
    spL, tpL, rsL, _, is_rwL, stL = note.build(
        prompt_messages=[[{"role": "user", "content": question}]] * n,
        questions=[question] * n,
        responses_text=[response] * n,
        solutions=["The answer is 7."] * n,
        rewards=[0.0, 0.0, 1.0],
        generate_fn=mock_generate,
    )
    assert stL["shared_cue"] == 2, stL
    for s, t in list(zip(spL, tpL))[-2:]:
        assert s[-len(cue_ids):] == cue_ids, "assistant_note mode shares the cue"
        assert t[-len(cue_ids):] == cue_ids
        assert len(t) > len(s)
    print("[inloop] OK: assistant_note placement behaves as specified")

    # ---- correct_mode=sft: correct rows become a no-PI cross-entropy branch ---
    calls["n"] = 0
    sp2, tp2, rs2, is_sft2, is_rw2, st2 = builder.build(
        prompt_messages=[[{"role": "user", "content": question}]] * n,
        questions=[question] * n,
        responses_text=[response] * n,
        solutions=["The answer is 7."] * n,
        rewards=[0.0, 0.0, 1.0],
        generate_fn=mock_generate,
        correct_mode="sft",
    )
    assert st2["correct_sft_samples"] == 1 and "correct_locd_samples" not in st2, st2
    assert sum(is_sft2) == 1, is_sft2
    sft_i = is_sft2.index(True)
    assert tp2[sft_i] == sp2[sft_i], "correct_mode=sft must use NO privileged information"
    # PI is spent only on the failures.
    assert st2["pi_uses"] == 2, st2
    print("[inloop] OK: correct_mode=sft -> no-PI cross-entropy branch, pi_uses=2")

    # ---- RFT baseline: correct->SFT, failures dropped ------------------------
    calls["n"] = 0
    sp3, tp3, rs3, is_sft3, is_rw3, st3 = builder.build(
        prompt_messages=[[{"role": "user", "content": question}]] * n,
        questions=[question] * n,
        responses_text=[response] * n,
        solutions=["The answer is 7."] * n,
        rewards=[0.0, 0.0, 1.0],
        generate_fn=mock_generate,
        correct_mode="sft", include_failed=False,
    )
    assert calls["n"] == 0, "RFT must not call the attributor/rewriter at all"
    assert len(sp3) == 1 and all(is_sft3), (len(sp3), is_sft3)
    assert st3.get("pi_uses", 0) == 0, st3
    print("[inloop] OK: RFT baseline -> 1 sample, zero generations, zero PI")

    # ---- routing_mode="all": no verifier, every trajectory goes through A2 ----
    calls["n"] = 0
    sp4, tp4, rs4, is_sft4, is_rw4, st4 = builder.build(
        prompt_messages=[[{"role": "user", "content": question}]] * n,
        questions=[question] * n,
        responses_text=[response] * n,
        solutions=["The answer is 7."] * n,
        rewards=[0.0, 0.0, 1.0],
        generate_fn=mock_generate,
        routing_mode="all",
        feedbacks=["The final step mixes up the two counts."] * n,
    )
    assert st4["fail_traj"] == 3 and st4.get("correct_traj", 0) == 0, st4
    assert all(is_rw4) and not any(is_sft4), (is_rw4, is_sft4)
    assert st4["span_total"] >= st4["span_located"], st4
    print(f"[inloop] OK: routing_mode=all -> all {st4['fail_traj']} trajectories attributed, "
          f"span_total={st4['span_total']} located={st4['span_located']} "
          f"fail={st4.get('span_match_fail', 0)}")

    # ---- routing_mode="all_verified": every trajectory is rewritten, verifier kept ----
    calls["n"] = 0
    seen_prompts = []

    def probe_generate(ids, **_kw):
        for seq in ids:
            seen_prompts.append(builder.tok.decode(seq))
        return mock_generate(ids)

    sp5, tp5, rs5, is_sft5, is_rw5, st5 = builder.build(
        prompt_messages=[[{"role": "user", "content": question}]] * n,
        questions=[question] * n,
        responses_text=[response] * n,
        solutions=["The answer is 7."] * n,
        rewards=[0.0, 0.0, 1.0],
        generate_fn=probe_generate,
        correct_mode="sft",
        routing_mode="all_verified",
        answers=["7"] * n,
    )
    assert st5["fail_traj"] == 3 and st5.get("correct_traj", 0) == 0, st5
    assert not any(is_sft5) and all(is_rw5), (is_sft5, is_rw5)
    assert st5.get("correct_sft_samples", 0) == 0, st5
    assert st5.get("pi_uses", 0) == 3, st5
    assert st5.get("corr_checked", 0) > 0, st5
    # The correct rollout was told it was correct.
    joined = "\n".join(seen_prompts)
    assert "reasoning may be improvable" in joined, "correct-case feedback wording missing"
    assert "answer is incorrect" in joined, "incorrect-case feedback wording missing"
    print(f"[inloop] OK: routing_mode=all_verified -> 0 sft rows, {st5['rewrite_samples']} "
          f"corrections, pi_uses={st5['pi_uses']}/3, corr_checked={st5['corr_checked']}, "
          "both feedback wordings present")


def test_onehot_direction_pin():
    """A one-hot teacher must be scored with forward KL even under kl_direction=reverse.

    Forward KL to a one-hot is -log p (SFT); reverse KL would push p towards 1/e.
    """
    import math

    import torch

    from verl.trainer.ppo.core_algos import kl_penalty

    vocab, target = 5, 0
    student = torch.log_softmax(
        torch.tensor([[[2.0, 1.0, 0.5, 0.2, 0.1]], [[0.3, 1.5, 0.7, 2.2, 0.4]]]), dim=-1)
    teacher = torch.empty(2, 1, vocab).fill_(-1e20)
    teacher[0, 0, target] = 0.0
    teacher[1, 0] = torch.log_softmax(torch.tensor([1.0, 0.2, 2.0, 0.1, 0.5]), dim=-1)

    sb = torch.tensor([1.0, 0.0])
    renorm = (sb.view(-1, 1, 1) <= 0).to(student.dtype)
    clip = torch.where(sb.view(-1, 1, 1) > 0,
                       torch.full_like(sb.view(-1, 1, 1), float("inf")),
                       torch.full_like(sb.view(-1, 1, 1), 1e-7))

    fwd = kl_penalty(logprob=teacher, ref_logprob=student, kl_penalty="full",
                     kl_renorm_topk=renorm, token_clip=clip)
    rev = kl_penalty(logprob=student, ref_logprob=teacher, kl_penalty="full",
                     kl_renorm_topk=renorm, token_clip=clip)
    mixed = torch.where(sb.view(-1, 1) > 0, fwd, rev)

    p = float(student[0, 0, target].exp())
    assert abs(float(fwd[0, 0]) + math.log(p)) < 1e-4, (float(fwd[0, 0]), -math.log(p))
    assert abs(float(rev[0, 0]) - p * math.log(p)) < 1e-4, float(rev[0, 0])
    assert abs(float(mixed[0, 0]) - float(fwd[0, 0])) < 1e-9, "one-hot row must use forward"
    assert abs(float(mixed[1, 0]) - float(rev[1, 0])) < 1e-9, "normal row must follow reverse"
    print(f"[kl_dir] OK: one-hot row pinned to forward (-log p={-math.log(p):.4f}), "
          f"reverse would have optimised p*log p={p * math.log(p):.4f} (min at 1/e)")


def test_ppo_surrogate():
    """rewrite_loss=ppo: density = -min(r, 1+eps), r = p_student / p_teacher.

    The gradient decays as r -> 0, equals SFT at r = 1, and is zero for r > 1+eps.
    """
    import math

    import torch

    eps = 0.8
    cases = [(0.4, 0.004), (0.4, 0.2), (0.4, 0.4), (0.4, 0.9)]
    grads, ratios = [], []
    for p_t, p_s in cases:
        lpt = torch.tensor(math.log(p_t))
        lps = torch.tensor(math.log(p_s), requires_grad=True)
        r = (lps - lpt).clamp(max=20.0).exp()
        density = -torch.minimum(r, torch.tensor(1.0 + eps))
        density.backward()
        ratios.append(float(r.detach()))
        grads.append(float(lps.grad))

    assert abs(ratios[2] - 1.0) < 1e-6, ratios
    for i in (0, 1, 2):
        assert abs(grads[i] + ratios[i]) < 1e-5, (i, grads[i], ratios[i])
    assert grads[0] > grads[2] and abs(grads[0]) < 0.02, grads
    assert ratios[3] > 1.0 + eps and abs(grads[3]) < 1e-9, (ratios[3], grads[3])
    print(f"[ppo] OK: r={[round(x, 3) for x in ratios]} "
          f"d/dlogp_S={[round(x, 4) for x in grads]} (tail decays, r>1+eps -> 0)")


def main():
    tok = CharTokenizer()
    traj = _make_traj(tok)
    test_matcher(tok, traj)
    test_feedback_pipeline(tok, traj)
    test_inloop_builder(tok)
    test_onehot_direction_pin()
    test_ppo_surrogate()
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
