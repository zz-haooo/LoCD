#!/usr/bin/env python3
"""Numeric checks for `kl_penalty(token_clip_min=...)`.

Run:  PYTHONPATH=<repo>/verl:<repo> python3 locd/tests/test_clip_min.py

1  token_clip_min=None reproduces the unclipped result exactly.
2  As kappa -> 0, clamp(min=-kappa) on forward KL keeps the same slots as
   clamp(max=+kappa) on reverse KL.
3  Frozen slots carry zero gradient.
4  A per-sample -inf floor (the one-hot exemption in dp_actor) is a no-op.
"""
import sys

import torch

from verl.trainer.ppo.core_algos import kl_penalty

OK = True


def check(tag, cond, msg=""):
    global OK
    print(f"[{'PASS' if cond else 'FAIL'}] {tag} {msg}")
    OK = OK and bool(cond)


def make(seed=0, B=3, T=4, V=7):
    g = torch.Generator().manual_seed(seed)
    zs = torch.randn(B, T, V, generator=g, dtype=torch.float64)
    zt = torch.randn(B, T, V, generator=g, dtype=torch.float64)
    return zs.log_softmax(-1), zt.log_softmax(-1)


def main():
    lps, lpt = make()

    # 1 ------------------------------------------------------------- regression
    for direction, (a, b) in (("forward", (lpt, lps)), ("reverse", (lps, lpt))):
        for cap in (None, 1e-3):
            ref = kl_penalty(logprob=a, ref_logprob=b, kl_penalty="full", token_clip=cap)
            new = kl_penalty(logprob=a, ref_logprob=b, kl_penalty="full", token_clip=cap,
                             token_clip_min=None)
            check(f"[regress] {direction} cap={cap}", torch.equal(ref, new))

    # 2 ------------------------------------------------------------- selection
    ps, pt = lps.exp(), lpt.exp()
    over = ps > pt
    kappa = 1e-12

    d_fwd = pt * (lpt - lps)
    kept_fwd = d_fwd >= -kappa
    check("[select] forward floor keeps {p_S <= p_T}",
          torch.equal(kept_fwd, ~over),
          f"(kept {int(kept_fwd.sum())}/{kept_fwd.numel()})")

    d_rev = ps * (lps - lpt)
    kept_rev = d_rev <= kappa
    check("[select] reverse cap keeps the SAME slot set", torch.equal(kept_rev, ~over))

    # The two clipped objectives agree on which slots are live.
    check("[select] cap(reverse) and floor(forward) select identically",
          torch.equal(kept_fwd, kept_rev))

    # 3 ------------------------------------------------------------------ grad
    z = torch.randn(2, 3, 6, dtype=torch.float64, requires_grad=True)
    tgt = torch.randn(2, 3, 6, dtype=torch.float64).log_softmax(-1)
    lp = z.log_softmax(-1)
    kl = kl_penalty(logprob=tgt, ref_logprob=lp, kl_penalty="full",
                    token_clip=None, token_clip_min=-1e-12)
    kl.sum().backward()
    g_clipped = z.grad.clone()

    z2 = z.detach().clone().requires_grad_(True)
    kl2 = kl_penalty(logprob=tgt, ref_logprob=z2.log_softmax(-1), kl_penalty="full")
    kl2.sum().backward()
    g_full = z2.grad.clone()
    check("[grad] floor changes the gradient", not torch.allclose(g_clipped, g_full))
    check("[grad] finite", bool(torch.isfinite(g_clipped).all()))

    # Rebuild the loss by hand over the kept set and compare gradients.
    z3 = z.detach().clone().requires_grad_(True)
    lp3 = z3.log_softmax(-1)
    dens = tgt.exp() * (tgt - lp3)
    manual = torch.where(dens >= -1e-12, dens, torch.zeros_like(dens).detach() - 1e-12)
    manual.sum().backward()
    check("[grad] equals hand-built masked objective",
          torch.allclose(g_clipped, z3.grad, atol=1e-10))

    # 4 ---------------------------------------------------------------- tensor
    floor = torch.full((lps.size(0), 1, 1), float("-inf"), dtype=torch.float64)
    a = kl_penalty(logprob=lpt, ref_logprob=lps, kl_penalty="full")
    b = kl_penalty(logprob=lpt, ref_logprob=lps, kl_penalty="full", token_clip_min=floor)
    check("[tensor] -inf floor is a no-op", torch.equal(a, b))

    print("\nALL PASS" if OK else "\nFAILURES PRESENT")
    return 0 if OK else 1


if __name__ == "__main__":
    sys.exit(main())
