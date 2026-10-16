"""Execution-based judge for Codeforces.

Generated programs run in subprocesses with resource limits (address space, CPU
time, file size, wall clock), a minimal environment and a private temp dir.
There is no network isolation; run untrusted code inside a container.

Checker convention (open-r1/codeforces ``generated_checker``):
  python checker.py <input> <expected output> <submission>  -> prints 1 / 0
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import resource
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Sequence, Tuple

_THINK = re.compile(r"<think>.*?</think>", re.DOTALL)
_PY_LANGS = {"python", "py", "python3"}

_CACHE: Dict[str, bool] = {}
_CACHE_CAP = 200_000


def extract_code(response: str) -> Tuple[str, str]:
    """Last ```python block wins; fall back to the last fenced block."""
    text = _THINK.sub("", response or "")
    blocks = re.findall(r"```(\w*)[ \t]*\n(.*?)```", text, re.DOTALL)
    if not blocks:
        return "", ""
    for lang, code in reversed(blocks):
        if lang.lower() in _PY_LANGS:
            return code.strip(), "python"
    lang, code = blocks[-1]
    return code.strip(), (lang.lower() or "python")


def _limits(mem_mb: int, cpu_s: int):
    def _apply():
        resource.setrlimit(resource.RLIMIT_AS, (mem_mb * 1024 * 1024,) * 2)
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 2))
        resource.setrlimit(resource.RLIMIT_FSIZE, (64 * 1024 * 1024,) * 2)
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    return _apply


def _run(cmd: List[str], stdin: Optional[str], timeout: float,
         mem_mb: int = 2048, cwd: Optional[str] = None) -> Tuple[Optional[str], str, int]:
    try:
        p = subprocess.run(
            cmd, input=stdin, capture_output=True, text=True, timeout=timeout,
            preexec_fn=_limits(mem_mb, int(timeout) + 2), cwd=cwd,
            env={"PATH": "/usr/bin:/bin", "HOME": cwd or "/tmp", "LC_ALL": "C"},
        )
        return p.stdout, p.stderr, p.returncode
    except subprocess.TimeoutExpired:
        return None, "TIMEOUT", -1
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}: {e}", -2


def _norm(s: Optional[str]) -> str:
    return "\n".join(l.rstrip() for l in (s or "").strip().splitlines()).strip()


def _run_checker(checker_path: str, in_path: str, exp_path: str, sub_path: str,
                 timeout: float) -> Tuple[bool, str]:
    out, err, rc = _run([sys.executable, checker_path, in_path, exp_path, sub_path],
                        None, timeout=timeout)
    if rc != 0:
        return False, f"checker_rc{rc}:{(err or '')[-120:]}"
    verdict = (out or "").strip().split()
    return (bool(verdict) and verdict[0] == "1"), (out or "").strip()[:50]


def judge_python(code: str, tests: List[Tuple[str, str]], timeout: float = 10.0,
                 mem_mb: int = 2048, checker_code: Optional[str] = None) -> Dict:
    """Judge `code` against `tests` = [(stdin, expected_stdout), ...]. Fail-fast.

    With checker_code, an exact match is accepted directly; other outputs go to the checker.
    """
    if not code:
        return {"ok": False, "stage": "no_code", "n_run": 0}
    with tempfile.TemporaryDirectory(prefix="cfjudge_") as d:
        path = os.path.join(d, "sol.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(code)
        checker_path = os.path.join(d, "checker.py")
        if checker_code:
            with open(checker_path, "w", encoding="utf-8") as f:
                f.write(checker_code)
        in_path, exp_path, sub_path = (os.path.join(d, n) for n in ("in.txt", "exp.txt", "sub.txt"))
        out, err, rc = _run([sys.executable, "-m", "py_compile", path], None, timeout=15, cwd=d)
        if rc != 0:
            return {"ok": False, "stage": "compile", "err": (err or "")[:300], "n_run": 0}
        for i, (inp, exp) in enumerate(tests):
            out, err, rc = _run([sys.executable, path], inp, timeout=timeout, cwd=d)
            if rc != 0:
                return {"ok": False, "stage": f"runtime(test{i})", "err": (err or "")[-300:], "n_run": i + 1}
            if _norm(out) == _norm(exp):
                continue
            if checker_code is None:
                return {"ok": False, "stage": f"mismatch(test{i})", "n_run": i + 1}
            with open(in_path, "w", encoding="utf-8") as f:
                f.write(inp)
            with open(exp_path, "w", encoding="utf-8") as f:
                f.write(exp)
            with open(sub_path, "w", encoding="utf-8") as f:
                f.write(out or "")
            ok, info = _run_checker(checker_path, in_path, exp_path, sub_path,
                                    timeout=min(timeout, 30.0))
            if not ok:
                return {"ok": False, "stage": f"checker(test{i}):{info}", "n_run": i + 1}
        return {"ok": True, "stage": "pass", "n_run": len(tests)}


def _cache_key(response: str, tests_json: str, checker_code: str, timeout: float) -> Optional[str]:
    if len(_CACHE) >= _CACHE_CAP:
        _CACHE.clear()
    h = hashlib.md5(
        f"{response}||{tests_json}||{checker_code}||{timeout:.1f}".encode("utf-8")
    ).hexdigest()
    return h


def verify_code_responses(responses: Sequence[str], tests_jsons: Sequence[str],
                          checker_codes: Sequence[str], time_limits: Sequence[float],
                          workers: int = 24) -> List[float]:
    """Batch entry point for the training loop. Returns 1.0/0.0 per response (cached)."""
    def one(i: int) -> float:
        resp = str(responses[i])
        tj = str(tests_jsons[i] or "[]")
        cc = str(checker_codes[i] or "")
        tl = max(6.0, float(time_limits[i] or 2.0) * 5.0)
        key = _cache_key(resp, tj, cc, tl)
        if key in _CACHE:
            return 1.0 if _CACHE[key] else 0.0
        code, _lang = extract_code(resp)
        if not code:
            _CACHE[key] = False
            return 0.0
        try:
            tests = [(t[0], t[1]) for t in json.loads(tj)]
        except Exception:  # noqa: BLE001
            tests = []
        if not tests:
            _CACHE[key] = False
            return 0.0
        try:
            r = judge_python(code, tests, timeout=tl, checker_code=(cc or None))
        except Exception:  # noqa: BLE001
            r = {"ok": False}
        _CACHE[key] = bool(r.get("ok"))
        return 1.0 if r.get("ok") else 0.0

    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(one, range(len(responses))))
