"""Merge a verl FSDP sharded actor checkpoint into a single HF model dir.

Usage:
    python -m locd.runtime.merge_fsdp_ckpt \
        --ckpt /path/to/runs/EXP/global_step_100/actor \
        --out  /path/to/merged_hf_dir \
        --base /path/to/base_hf_model          # config/tokenizer source
"""
from __future__ import annotations

import argparse
import glob
import os

import torch


def load_shard_dicts(ckpt_dir: str):
    files = glob.glob(os.path.join(ckpt_dir, "model_world_size_*_rank_*.pt"))
    if not files:
        raise FileNotFoundError(f"no model_world_size_*_rank_*.pt under {ckpt_dir}")
    import re
    def _rank(f: str) -> int:
        m = re.search(r"_rank_(\d+)\.pt$", f)
        if not m:
            raise ValueError(f"cannot parse rank from {f}")
        return int(m.group(1))
    files = sorted(files, key=_rank)
    shards = []
    for f in files:
        sd = torch.load(f, map_location="cpu", weights_only=False)
        shards.append(sd)
    keys = set(shards[0].keys())
    for i, sd in enumerate(shards[1:], start=1):
        if set(sd.keys()) != keys:
            raise ValueError(f"rank {i} key set differs from rank 0 "
                             f"(only_r0={len(keys - set(sd))}, only_ri="
                             f"{len(set(sd) - keys)})")
    return shards


def merge_key(shards, key) -> torch.Tensor:
    locals_ = []
    for sd in shards:
        t = sd[key]
        if hasattr(t, "to_local"):
            t = t.to_local()
        locals_.append(t.detach().to(torch.float32) if False else t.detach())
    ref_shape = locals_[0].shape
    if any(t.shape != ref_shape for t in locals_):
        raise ValueError(f"{key}: inconsistent shard shapes {[tuple(t.shape) for t in locals_]}")
    if len(locals_) > 1 and all(torch.equal(locals_[0], t) for t in locals_[1:]):
        return locals_[0]
    return torch.cat(locals_, dim=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    shards = load_shard_dicts(args.ckpt)
    print(f"[merge] {len(shards)} rank shards, {len(shards[0])} tensors each")

    model = AutoModelForCausalLM.from_pretrained(
        args.base, torch_dtype=getattr(torch, args.dtype), trust_remote_code=True)
    base_sd = model.state_dict()

    merged, n_repl, n_cat, skipped = {}, 0, 0, []
    for key in shards[0]:
        full = merge_key(shards, key)
        if key not in base_sd:
            skipped.append(key)
            continue
        if tuple(base_sd[key].shape) != tuple(full.shape):
            raise ValueError(f"{key}: ckpt {tuple(full.shape)} != base "
                             f"{tuple(base_sd[key].shape)}")
        merged[key] = full.to(base_sd[key].dtype)
    for key, t in merged.items():
        base_sd[key] = t
    print(f"[merge] merged={len(merged)} (replicated={n_repl}, concat={n_cat}) "
          f"skipped(not in base)={skipped[:4]}{'...' if len(skipped) > 4 else ''}")

    model.load_state_dict(base_sd, strict=True)
    os.makedirs(args.out, exist_ok=True)
    model.save_pretrained(args.out, safe_serialization=True)
    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    tok.save_pretrained(args.out)
    print(f"[merge] wrote merged HF model + tokenizer -> {args.out}")


if __name__ == "__main__":
    main()
