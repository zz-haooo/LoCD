"""LiveCodeBench v6 problem file for the vendored runner (third_party/livecodebench).

Downloads ``test6.jsonl`` (175 problems) from ``livecodebench/code_generation_lite``
and checks it against a pinned sha256.

Usage:
    python -m locd.data.livecodebench download
    python -m locd.data.livecodebench verify
"""
from __future__ import annotations

import argparse
import hashlib
import os
import shutil

from locd.paths import REPO_ROOT

LCB_ROOT = os.path.join(REPO_ROOT, "third_party", "livecodebench")
DATA_DIR = os.path.join(LCB_ROOT, "code_generation_lite")
HF_REPO = "livecodebench/code_generation_lite"
FILES = {
    "test6.jsonl": "bb4c364f71921c4495a6ad15abe1a927350b720009f4933e2e71f8af0f6fd1f5",
}


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify(data_dir: str = DATA_DIR) -> int:
    bad = 0
    for name, want in FILES.items():
        p = os.path.join(data_dir, name)
        if not os.path.isfile(p):
            print(f"[lcb] MISSING {p}")
            bad += 1
            continue
        got = _sha256(p)
        ok = got == want
        bad += 0 if ok else 1
        print(f"[lcb] {'OK ' if ok else 'BAD'} {name} sha256={got}")
    return 1 if bad else 0


def download(data_dir: str = DATA_DIR) -> int:
    from huggingface_hub import hf_hub_download

    os.makedirs(data_dir, exist_ok=True)
    for name in FILES:
        dst = os.path.join(data_dir, name)
        if os.path.isfile(dst) and _sha256(dst) == FILES[name]:
            print(f"[lcb] {name} already present")
            continue
        src = hf_hub_download(HF_REPO, name, repo_type="dataset")
        shutil.copyfile(src, dst)
    return verify(data_dir)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("download", "verify"))
    ap.add_argument("--data_dir", default=DATA_DIR)
    a = ap.parse_args()
    return download(a.data_dir) if a.cmd == "download" else verify(a.data_dir)


if __name__ == "__main__":
    raise SystemExit(main())
