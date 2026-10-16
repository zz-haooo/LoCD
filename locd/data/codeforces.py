"""Code-domain data: Codeforces training pool and the CF-422 test set.

Sources (Hugging Face): open-r1/codeforces (verifiable train/test and generated
tests).

Outputs (under $LOCD_CODE_DATA_DIR, default $LOCD_WORKSPACE/code):
  train/codeforces_pool_1793.parquet     PI = editorial
  eval/testset_codeforces_422.parquet    examples + official + generated tests

Pool: rating in [800, 1600), non-empty editorial, stdio input, restricted to the
1,793 ids in manifests/codeforces_pool_1793.txt.

Usage:
    python -m locd.data.codeforces download            # ~6 GB
    python -m locd.data.codeforces build_pool
    python -m locd.data.codeforces build_testset
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
from typing import Dict, List

import pandas as pd

from locd.paths import CODE_DATA_DIR

RAW_DIR = os.environ.get("LOCD_CODE_RAW_DIR", os.path.join(CODE_DATA_DIR, "raw"))
MANIFEST = os.path.join(os.path.dirname(__file__), "manifests", "codeforces_pool_1793.txt")

SYSTEM = "You are a helpful assistant that solves competitive programming problems step by step."
USER_SUFFIX = (
    "\n\nSolve the problem. First explain your reasoning, then give a complete "
    "Python 3 solution in a ```python code block. The solution must read input "
    "from stdin and print the output to stdout."
)

_COLS = ["id", "title", "description", "input_format", "output_format", "note",
         "examples", "rating", "editorial", "official_tests", "generated_checker",
         "input_mode", "time_limit", "contest_start_year"]

# Accepted raw layouts: the HF snapshot and a flat-file layout.
_GLOBS = {
    "train": ["verifiable/train-*.parquet", "codeforces_verifiable_train_*.parquet"],
    "test": ["verifiable/test-*.parquet", "codeforces_verifiable_test.parquet"],
    "gentests": ["verifiable_tests/test-*.parquet", "generated_tests/test-*.parquet"],
    "cots": ["solutions_py/train-*.parquet", "cots_solutions_py_*.parquet"],
}


def _files(kind: str, raw_dir: str) -> List[str]:
    for pat in _GLOBS[kind]:
        fs = sorted(glob.glob(os.path.join(raw_dir, pat)))
        if fs:
            return fs
    raise FileNotFoundError(f"no {kind} parquet under {raw_dir} (tried {_GLOBS[kind]}); "
                            f"run `python -m locd.data.codeforces download`")


def _arr(v) -> list:
    """Array-valued field -> list (iterrows yields numpy arrays; `or []` is unsafe)."""
    return [] if v is None else list(v)


def assemble_statement(row) -> str:
    """Codeforces-style statement from the raw fields."""
    parts: List[str] = []
    title = (row.get("title") or "").strip()
    desc = (row.get("description") or "").strip()
    if title:
        parts.append(f"# {title}")
    if desc:
        parts.append(desc)
    inf = (row.get("input_format") or "").strip()
    if inf:
        parts.append("## Input\n" + inf)
    outf = (row.get("output_format") or "").strip()
    if outf:
        parts.append("## Output\n" + outf)
    exs = _arr(row.get("examples"))
    if exs:
        blocks = ["## Examples"]
        for k, ex in enumerate(exs, 1):
            blocks.append(f"### Example {k}\nInput\n{ex.get('input', '')}\nOutput\n{ex.get('output', '')}")
        parts.append("\n\n".join(blocks))
    note = (row.get("note") or "").strip()
    if note:
        parts.append("## Note\n" + note)
    return "\n\n".join(p for p in parts if p)


def _pool_rows(pool: pd.DataFrame, pi_col: str) -> list:
    rows = []
    for i, (_, r) in enumerate(pool.iterrows()):
        statement = assemble_statement(r)
        ex, off = _arr(r.get("examples")), _arr(r.get("official_tests"))
        tests = [[t.get("input", ""), t.get("output", "")] for t in (ex + off)[:8]]
        rows.append({
            "content": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": statement + USER_SUFFIX},
            ],
            "pi_solution": str(r[pi_col]),
            "problem": statement,
            "answer": "",
            "data_source": "codeforces",
            "ability": "code",
            "reward_model": {"style": "rule", "ground_truth": ""},
            "extra_info": {
                "index": i,
                "has_solution": True,
                "id": r["id"],
                "rating": int(r["rating"]),
                "has_checker": bool(r.get("generated_checker") is not None),
                "n_tests": len(tests),
            },
            "tests_json": json.dumps(tests),
            "checker_code": str(r["generated_checker"]) if r.get("generated_checker") is not None else "",
            "time_limit": float(r.get("time_limit") or 2.0),
        })
    return rows


def _manifest_ids() -> List[str]:
    return [l.strip() for l in open(MANIFEST) if l.strip() and not l.startswith("#")]


def build_pool(raw_dir: str, out_dir: str) -> Dict[str, str]:
    df = pd.concat([pd.read_parquet(f, columns=_COLS) for f in _files("train", raw_dir)],
                   ignore_index=True)
    pool = df[(df["input_mode"] == "stdio") & df["rating"].notna()
              & (df["rating"] >= 800) & (df["rating"] < 1600)
              & (df["editorial"].fillna("").astype(str).str.len() > 0)].reset_index(drop=True)
    ids = set(_manifest_ids())
    sel = pool[pool["id"].isin(ids)].reset_index(drop=True)
    print(f"[codeforces] candidate pool {len(pool)} problems; manifest {len(ids)}; selected {len(sel)}")
    if len(sel) != len(ids):
        missing = sorted(ids - set(sel["id"]))[:10]
        raise RuntimeError(f"{len(ids) - len(sel)} manifest ids not in the candidate pool "
                           f"(e.g. {missing}) -- the raw snapshot differs from the published one")
    os.makedirs(os.path.join(out_dir, "train"), exist_ok=True)
    name = "codeforces_pool_1793.parquet"
    p = os.path.join(out_dir, "train", name)
    pd.DataFrame(_pool_rows(sel, "editorial")).to_parquet(p, index=False)
    print(f"[codeforces] {name}: {len(sel)} rows -> {p}")
    return {name: p}


def build_testset(raw_dir: str, out_dir: str) -> str:
    gen = pd.concat([pd.read_parquet(f) for f in _files("gentests", raw_dir)], ignore_index=True)
    gen = gen.drop_duplicates("id").reset_index(drop=True)
    off_ids = set(pd.concat([pd.read_parquet(f, columns=["id"]) for f in _files("test", raw_dir)])["id"])
    if set(gen["id"]) != off_ids:
        raise RuntimeError("generated-test ids != official test split ids")
    rows = []
    for _, r in gen.iterrows():
        ex, off, g = _arr(r.get("examples")), _arr(r.get("official_tests")), _arr(r.get("generated_tests"))
        rows.append({
            "id": r["id"],
            "rating": float(r["rating"]) if r.get("rating") is not None and r["rating"] == r["rating"] else None,
            "statement": assemble_statement(r),
            "tests_json": json.dumps([[t.get("input", ""), t.get("output", "")] for t in ex + off + g]),
            "n_examples": len(ex), "n_official": len(off), "n_generated": len(g),
            "has_checker": bool(r.get("generated_checker") is not None),
            "checker_code": str(r["generated_checker"]) if r.get("generated_checker") is not None else "",
            "input_mode": r.get("input_mode"),
            "time_limit": float(r.get("time_limit") or 2.0),
            "official_complete": bool(r.get("official_tests_complete")),
            "tags_json": json.dumps(list(_arr(r.get("tags")))),
        })
    os.makedirs(os.path.join(out_dir, "eval"), exist_ok=True)
    p = os.path.join(out_dir, "eval", "testset_codeforces_422.parquet")
    out = pd.DataFrame(rows)
    out.to_parquet(p, index=False)
    tot = out["n_examples"] + out["n_official"] + out["n_generated"]
    print(f"[codeforces] testset: {len(out)} problems, tests/problem p50={tot.median():.0f} -> {p}")
    return p


def _digest(path: str) -> str:
    """Content digest independent of parquet encoding: rows -> canonical JSON."""
    df = pd.read_parquet(path)
    h = hashlib.md5()
    for rec in df.to_dict(orient="records"):
        h.update(json.dumps(rec, sort_keys=True, default=lambda o: o.tolist()
                            if hasattr(o, "tolist") else str(o)).encode())
    return h.hexdigest()


def verify(out_dir: str, ref_dir: str) -> bool:
    ok = True
    for rel in ("train/codeforces_pool_1793.parquet",
                "eval/testset_codeforces_422.parquet"):
        a, b = os.path.join(out_dir, rel), os.path.join(ref_dir, rel)
        if not (os.path.exists(a) and os.path.exists(b)):
            print(f"[verify] skip {rel} (missing on one side)")
            continue
        da, db = _digest(a), _digest(b)
        same = da == db
        ok &= same
        print(f"[verify] {rel}: {'IDENTICAL' if same else 'DIFFERENT'} ({da} vs {db})")
    return ok


def download(raw_dir: str) -> None:
    from huggingface_hub import snapshot_download
    os.makedirs(raw_dir, exist_ok=True)
    snapshot_download("open-r1/codeforces", repo_type="dataset", local_dir=raw_dir,
                      allow_patterns=["verifiable/*.parquet", "verifiable_tests/test-*.parquet"])
    print(f"[codeforces] raw snapshot -> {raw_dir}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("download", "build_pool", "build_testset", "build", "verify"))
    ap.add_argument("--raw_dir", default=RAW_DIR)
    ap.add_argument("--out_dir", default=CODE_DATA_DIR)
    ap.add_argument("--ref_dir", default=None, help="verify: directory with reference files")
    a = ap.parse_args()
    if a.cmd == "download":
        download(a.raw_dir)
    if a.cmd in ("build_pool", "build"):
        build_pool(a.raw_dir, a.out_dir)
    if a.cmd in ("build_testset", "build"):
        build_testset(a.raw_dir, a.out_dir)
    if a.cmd == "verify":
        return 0 if verify(a.out_dir, a.ref_dir or CODE_DATA_DIR) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
