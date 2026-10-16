"""Merged-checkpoint sanity check: one greedy generation on a single GPU.

Catches scrambled merges, which emit fluent garbage and silently score ~0.
Run it as a module (vLLM's spawn start method re-imports the main module).

Usage:
    python -m locd.runtime.merge_sanity <merged_hf_dir>
Exit code 0 iff the greedy reply to "Say the word: banana" contains "banana".
"""
from __future__ import annotations

import sys


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: python -m locd.runtime.merge_sanity <merged_dir>",
              file=sys.stderr)
        return 2
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = sys.argv[1]
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=torch.bfloat16, device_map="cuda:0")
    ids = tok.apply_chat_template(
        [{"role": "user", "content": "Say the word: banana"}],
        tokenize=True, add_generation_prompt=True, enable_thinking=False,
        return_tensors="pt").to("cuda:0")
    out = model.generate(ids, max_new_tokens=20, do_sample=False,
                         pad_token_id=tok.eos_token_id)
    text = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()
    print("GEN:", text[:100])
    ok = "banana" in text.lower()
    print("SANITY", "OK" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
