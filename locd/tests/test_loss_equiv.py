"""Numerical equivalence: verl's `kl_penalty("full")` vs the OPSD reference loss.

The reference is `generalized_jsd_loss` in the OPSD repo ($LOCD_REFERENCE_REPO)
with beta=0, jsd_token_clip and the full vocabulary:

    jsd  = F.kl_div(student_log_probs, teacher_log_probs, reduction="none",
                    log_target=True)                       # forward KL, (B, T, V)
    jsd  = jsd.clamp(max=token_clip)                       # per (token, vocab) element
    loss = jsd[labels != -100].sum() / mask.sum()

Asserted here: the KL direction and that the clip is applied before the
vocabulary sum.

Run:
    cd <repo> && python3 -m locd.tests.test_loss_equiv
"""

from __future__ import annotations

import os
import sys

import torch
import torch.nn.functional as F

from verl.trainer.ppo.core_algos import agg_loss, kl_penalty

B, T, V = 3, 7, 64
TOKEN_CLIP = 1e-7


def make_inputs(seed: int = 0):
    """Fixed random logits + a label mask with padding, mirroring a real batch."""
    g = torch.Generator().manual_seed(seed)
    student_logits = torch.randn(B, T, V, generator=g, dtype=torch.float64)
    teacher_logits = 1.5 * student_logits + 0.5 * torch.randn(
        B, T, V, generator=g, dtype=torch.float64
    )
    labels = torch.ones(B, T, dtype=torch.long)
    labels[0, -2:] = -100
    labels[1, :1] = -100
    return student_logits, teacher_logits, labels


def reference_loss(student_logits, teacher_logits, labels, *, beta=0.0,
                   token_clip=TOKEN_CLIP, top_k=None):
    """Transcription of opsd_trainer.generalized_jsd_loss (reduction='batchmean')."""
    if top_k is not None and top_k > 0:
        _, idx = torch.topk(teacher_logits, k=top_k, dim=-1)
        student_logits = torch.gather(student_logits, -1, idx)
        teacher_logits = torch.gather(teacher_logits, -1, idx)

    student_log_probs = F.log_softmax(student_logits, dim=-1)
    teacher_log_probs = F.log_softmax(teacher_logits, dim=-1)

    if beta == 0:
        jsd = F.kl_div(student_log_probs, teacher_log_probs, reduction="none", log_target=True)
    elif beta == 1:
        jsd = F.kl_div(teacher_log_probs, student_log_probs, reduction="none", log_target=True)
    else:
        raise NotImplementedError("only the beta in {0,1} endpoints are used here")

    if token_clip is not None:
        jsd = jsd.clamp(max=token_clip)

    mask = labels != -100
    jsd = jsd[mask]
    return jsd.sum() / mask.sum()


def reference_loss_via_real_module(student_logits, teacher_logits, labels, *, beta, token_clip):
    """Same, but calling the actual reference implementation if importable
    (returns None otherwise).
    """
    try:
        ref = os.environ.get("LOCD_REFERENCE_REPO", "")
        if not ref:
            return None
        sys.path.insert(0, ref)
        from opsd_trainer import OPSDTrainer  # type: ignore
    except Exception as exc:  # pragma: no cover - environment dependent
        print(f"[warn] cannot import reference opsd_trainer ({type(exc).__name__}: {exc});"
              " falling back to the in-file transcription only")
        return None
    fn = OPSDTrainer.generalized_jsd_loss
    return fn(
        student_logits, teacher_logits, labels=labels, beta=beta,
        temperature=1.0, reduction="batchmean", token_clip=token_clip,
    )


def verl_loss(student_logits, teacher_logits, labels, *, kl_loss_type="full",
              kl_direction="auto", on_policy_merge=True, token_clip=None,
              clip_after_sum=False, topk=0, renorm_topk=False):
    """What dp_actor optimises (logprob=student, ref_logprob=teacher -> reverse KL)."""
    student_log_probs = F.log_softmax(student_logits, dim=-1)
    teacher_log_probs = F.log_softmax(teacher_logits, dim=-1)

    if topk and topk > 0:
        _, idx = torch.topk(teacher_log_probs, k=topk, dim=-1)
        student_log_probs = torch.gather(student_log_probs, -1, idx)
        teacher_log_probs = torch.gather(teacher_log_probs, -1, idx)

    if kl_direction == "auto":
        teacher_weighted = not on_policy_merge
    elif kl_direction == "forward":
        teacher_weighted = True
    elif kl_direction == "reverse":
        teacher_weighted = False
    else:
        raise ValueError(kl_direction)

    if teacher_weighted:
        lp, ref = teacher_log_probs, student_log_probs
    else:
        lp, ref = student_log_probs, teacher_log_probs

    kld = kl_penalty(logprob=lp, ref_logprob=ref, kl_penalty=kl_loss_type,
                     kl_renorm_topk=renorm_topk,
                     token_clip=None if clip_after_sum else token_clip)
    if clip_after_sum and token_clip is not None:
        kld = kld.clamp(max=token_clip)
    mask = (labels != -100).to(kld.dtype)
    return agg_loss(loss_mat=kld, loss_mask=mask, loss_agg_mode="token-mean")


def main() -> int:
    s, t, labels = make_inputs()
    failures = []

    # -- 0. keep the transcription honest against the real reference module ----
    for beta in (0.0, 1.0):
        real = reference_loss_via_real_module(s, t, labels, beta=beta, token_clip=TOKEN_CLIP)
        if real is not None:
            mine = reference_loss(s, t, labels, beta=beta, token_clip=TOKEN_CLIP)
            d = abs(float(real) - float(mine))
            print(f"[check] transcription vs real module (beta={beta}): {d:.3e}")
            if d > 1e-9:
                failures.append(f"transcription drifted from opsd_trainer (beta={beta}, d={d:.3e})")

    ref_fwd = float(reference_loss(s, t, labels, beta=0.0, token_clip=TOKEN_CLIP))
    ref_fwd_noclip = float(reference_loss(s, t, labels, beta=0.0, token_clip=None))
    ref_rev_noclip = float(reference_loss(s, t, labels, beta=1.0, token_clip=None))

    opcd_path = float(verl_loss(s, t, labels))
    fixed = float(verl_loss(s, t, labels, kl_direction="forward", token_clip=TOKEN_CLIP))
    clip_after = float(verl_loss(s, t, labels, kl_direction="forward",
                                 token_clip=TOKEN_CLIP, clip_after_sum=True))

    print()
    print(f"{'reference forward-KL + clip1e-7 (TARGET)':<48}{ref_fwd:> 14.8f}")
    print(f"{'reference forward-KL, no clip':<48}{ref_fwd_noclip:> 14.8f}")
    print(f"{'reference reverse-KL, no clip':<48}{ref_rev_noclip:> 14.8f}")
    print(f"{'verl path (kl_direction=auto, merge=True)':<48}{opcd_path:> 14.8f}")
    print(f"{'verl kl_direction=forward + kl_token_clip':<48}{fixed:> 14.8f}")
    print(f"{'verl forward, clip AFTER vocab-sum (wrong)':<48}{clip_after:> 14.8f}")
    print()

    # -- 1. THE GATE: the fixed configuration must match the reference ---------
    if abs(fixed - ref_fwd) < 1e-9:
        print("[ok] kl_direction=forward + kl_token_clip=1e-7 matches the reference")
    else:
        failures.append(f"fixed verl loss != reference: {fixed:.8f} vs {ref_fwd:.8f}")

    # -- 2. the OPCD-equivalent path must be unchanged ---------------------------
    if abs(opcd_path - ref_rev_noclip) < 1e-9:
        print("[ok] OPCD-equivalent path unchanged (reverse KL, no clip)")
    else:
        failures.append("OPCD-equivalent path changed")

    # -- 3. clip position must matter (guards against a no-op clip) -----------
    if abs(clip_after - ref_fwd) < 1e-9:
        failures.append("clip position turned out not to matter -- revisit the test")
    else:
        print("[ok] clip is applied per-(token,vocab), before the vocabulary sum")

    # -- 4. fallback path: renormalised top-k == reference's top_k branch ------
    for k in (8, 32):
        ref_k = float(reference_loss(s, t, labels, beta=0.0, token_clip=None, top_k=k))
        ours_k = float(verl_loss(s, t, labels, kl_direction="forward", topk=k,
                                 renorm_topk=True))
        d = abs(ref_k - ours_k)
        print(f"[check] renorm top-{k}: ours {ours_k:.8f} vs reference {ref_k:.8f} (d={d:.2e})")
        if d > 1e-9:
            failures.append(f"renormalised top-{k} does not match the reference top_k branch")

    # -- 5. cross-entropy branch: one-hot teacher + no clip == -log p_student ---
    sp = F.log_softmax(s, dim=-1)
    realized = torch.randint(0, V, (B, T))
    onehot_teacher = torch.full_like(sp, -1e20)
    onehot_teacher.scatter_(-1, realized.unsqueeze(-1), 0.0)

    ce_ref = -sp.gather(-1, realized.unsqueeze(-1)).squeeze(-1)
    mask = (labels != -100).to(ce_ref.dtype)
    ce_ref_scalar = float(agg_loss(loss_mat=ce_ref, loss_mask=mask, loss_agg_mode="token-mean"))

    kld_ce = kl_penalty(logprob=onehot_teacher, ref_logprob=sp, kl_penalty="full",
                        kl_renorm_topk=False, token_clip=None)
    ce_ours = float(agg_loss(loss_mat=kld_ce, loss_mask=mask, loss_agg_mode="token-mean"))
    d = abs(ce_ref_scalar - ce_ours)
    print(f"[check] one-hot teacher == cross-entropy: {ce_ours:.8f} vs {ce_ref_scalar:.8f} (d={d:.2e})")
    if d > 1e-9:
        failures.append(f"one-hot teacher != cross-entropy (d={d:.2e})")

    kld_ce_clipped = kl_penalty(logprob=onehot_teacher, ref_logprob=sp, kl_penalty="full",
                                kl_renorm_topk=False, token_clip=TOKEN_CLIP)
    ce_clipped = float(agg_loss(loss_mat=kld_ce_clipped, loss_mask=mask, loss_agg_mode="token-mean"))
    if abs(ce_clipped - ce_ours) < 1e-9:
        failures.append("clipping did not affect the cross-entropy branch -- check the test")
    else:
        print(f"[check] clip would destroy it ({ce_clipped:.2e}), so the CE branch must opt out")

    # -- 6. per-sample tensor clip: CE rows unclipped, KL rows clipped ---------
    tp_ = F.log_softmax(t, dim=-1)
    mixed_teacher = tp_.clone()
    mixed_teacher[0] = onehot_teacher[0]
    is_sft = torch.tensor([1.0, 0.0, 0.0]).view(B, 1, 1)
    clip_t = torch.where(is_sft > 0, torch.full_like(is_sft, float("inf")),
                         torch.full_like(is_sft, TOKEN_CLIP))
    kld_mixed = kl_penalty(logprob=mixed_teacher, ref_logprob=sp, kl_penalty="full",
                           kl_renorm_topk=False, token_clip=clip_t)
    row0_ok = torch.allclose(kld_mixed[0], kld_ce[0], atol=1e-9)
    kld_kl_only = kl_penalty(logprob=tp_, ref_logprob=sp, kl_penalty="full",
                             kl_renorm_topk=False, token_clip=TOKEN_CLIP)
    rows12_ok = torch.allclose(kld_mixed[1:], kld_kl_only[1:], atol=1e-9)
    print(f"[check] per-sample clip: sft row unclipped={row0_ok}  kl rows clipped={rows12_ok}")
    if not (row0_ok and rows12_ok):
        failures.append("per-sample tensor clip did not route the two branches correctly")

    print()
    if failures:
        print("FAILED:")
        for f in failures:
            print(f"  - {f}")
        return 1
    print("PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
