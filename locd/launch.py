"""Training launcher: one YAML file per setting -> `python -m verl.trainer.main_ppo`.

    bash locd/scripts/train.sh configs/<domain>.yaml \
        [--seed N] [--name EXP] [--dry-run] [hydra.key=value ...]

YAML sections:
    name:      run name (<name>-s<seed> unless --name)
    services:  [webshop_judge]        started (if absent) before training
    env:       {KEY: value}           exported to the trainer process
    overrides: {hydra.dotted.key: value}

Values are passed to hydra verbatim. `{NAME}` placeholders expand to MODEL,
DATA_DIR, CODE_DATA_DIR, AGENT_DATA_DIR, OUT_DIR and EXP.
"""
from __future__ import annotations

import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys
import time

import yaml

from locd import paths

DERIVED = (
    "data.seed",
    "actor_rollout_ref.actor.ppo_max_token_len_per_gpu",
    "actor_rollout_ref.actor.ppo_mini_batch_size",
    "actor_rollout_ref.rollout.max_num_batched_tokens",
)
SECTIONS = ("name", "services", "env", "overrides")
SERVICES = {"webshop_judge"}

BASE_ENV = {
    "NCCL_TIMEOUT": "36000",
    "TOKENIZERS_PARALLELISM": "true",
    "HYDRA_FULL_ERROR": "1",
    "PYTHONUNBUFFERED": "1",
}


def _check_duplicates(node, path: str) -> None:
    """PyYAML silently keeps the last of two equal keys; refuse instead."""
    if isinstance(node, yaml.MappingNode):
        keys = [k.value for k, _ in node.value]
        dup = sorted({k for k in keys if keys.count(k) > 1})
        if dup:
            raise SystemExit(f"[launch] {path}: key(s) set twice: {dup}")
        for _, v in node.value:
            _check_duplicates(v, path)


def _load(path: str) -> dict:
    with open(path) as f:
        text = f.read()
    _check_duplicates(yaml.compose(text, Loader=yaml.BaseLoader), path)
    raw = yaml.load(text, Loader=yaml.BaseLoader) or {}
    unknown = set(raw) - set(SECTIONS)
    if unknown:
        raise SystemExit(f"[launch] {path}: unknown section(s) {sorted(unknown)}")
    return {"name": raw.get("name"), "services": list(raw.get("services", [])),
            "env": dict(raw.get("env", {})), "overrides": dict(raw.get("overrides", {}))}


def _expand(value: str, table: dict) -> str:
    def sub(m):
        if m.group(1) not in table:
            raise SystemExit(f"[launch] unknown placeholder {{{m.group(1)}}} in {value!r}")
        return table[m.group(1)]
    return re.sub(r"\{([A-Z_]+)\}", sub, value)


def build(config: str, seed: int, name: str | None, extra: list[str]):
    cfg = _load(config)
    ov = cfg["overrides"]
    bad = [k for k in DERIVED if k in ov]
    if bad:
        raise SystemExit(f"[launch] {config}: derived key(s) must not be set: {bad}")
    for item in extra:
        if "=" not in item:
            raise SystemExit(f"[launch] override must be key=value, got {item!r}")
        k, v = item.split("=", 1)
        ov[k.lstrip("+")] = v
    if not cfg["name"] and not name:
        raise SystemExit(f"[launch] {config}: no `name` and no --name")
    exp = name or f"{cfg['name']}-s{seed}"
    table = {"MODEL": paths.DEFAULT_MODEL, "DATA_DIR": paths.DATA_DIR,
             "CODE_DATA_DIR": paths.CODE_DATA_DIR, "AGENT_DATA_DIR": paths.AGENT_DATA_DIR,
             "OUT_DIR": paths.OUT_DIR, "EXP": exp}
    ov = {k: _expand(v, table) for k, v in ov.items()}
    env = {k: _expand(v, table) for k, v in cfg["env"].items()}
    for s in cfg["services"]:
        if s not in SERVICES:
            raise SystemExit(f"[launch] unknown service {s!r} (known: {sorted(SERVICES)})")

    def need(k):
        if k not in ov:
            raise SystemExit(f"[launch] {config}: required key {k} is not set")
        return ov[k]

    a = "actor_rollout_ref."
    ov["data.seed"] = str(seed)
    ov[a + "actor.ppo_max_token_len_per_gpu"] = str(
        int(need("data.max_prompt_length")) + int(need("data.max_response_length")))
    ov[a + "actor.ppo_mini_batch_size"] = str(
        int(need("data.train_batch_size")) * int(need(a + "rollout.n")))
    ov[a + "rollout.max_num_batched_tokens"] = need(a + "rollout.max_model_len")
    ov["hydra.run.dir"] = os.path.join(paths.LOG_DIR, "hydra", time.strftime("%Y-%m-%d"),
                                       time.strftime("%H-%M-%S"))
    if ov.get("trainer.alfworld_episode") == "True":
        env["ALFWORLD_EP_HISTORY"] = need("trainer.alfworld_ep_history")
    return cfg, exp, ov, env


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("config")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--name", default=None, help="run name (default <name>-s<seed>)")
    ap.add_argument("--dry-run", action="store_true", help="print the command, launch nothing")
    a, extra = ap.parse_known_args()
    unknown_flags = [x for x in extra if x.startswith("--")]
    if unknown_flags:
        ap.error(f"unknown option(s) {unknown_flags}")
    cfg, exp, ov, env = build(a.config, a.seed, a.name, extra)

    for k in ("data.train_files", "data.val_files"):
        if not os.path.isfile(ov.get(k, "")):
            print(f"[launch] ABORT: missing {k}={ov.get(k)} (see README, Data)", file=sys.stderr)
            return 1

    run_env = dict(os.environ)
    for k, v in BASE_ENV.items():
        run_env.setdefault(k, v)
    hf = run_env.get("HF_HOME", os.path.join(paths.WORKSPACE, "hf_cache"))
    run_env.setdefault("HF_MODULES_CACHE", os.path.join(hf, "modules"))
    run_env.setdefault("TRANSFORMERS_CACHE", os.path.join(hf, "hub"))
    run_env.setdefault("HF_HUB_OFFLINE", "1")
    for k, v in env.items():
        run_env.setdefault(k, v)
    if "ALFWORLD_EP_HISTORY" in env:
        run_env["ALFWORLD_EP_HISTORY"] = env["ALFWORLD_EP_HISTORY"]

    py = shutil.which("python3", path=run_env.get("PATH")) or sys.executable
    cmd = [py, "-m", "verl.trainer.main_ppo"] + [f"{k}={v}" for k, v in ov.items()]
    print(f"[launch] {a.config} -> {exp}  (seed {a.seed}, services {cfg['services'] or '-'})")
    if a.dry_run:
        for k, v in env.items():
            print(f"export {k}={shlex.quote(v)}")
        print(" \\\n    ".join(shlex.quote(c) for c in cmd))
        return 0

    try:
        os.makedirs(run_env["HF_MODULES_CACHE"], exist_ok=True)
    except OSError as e:
        print(f"[launch] note: cannot create HF_MODULES_CACHE ({e}); continuing", file=sys.stderr)
    if "webshop_judge" in cfg["services"]:
        judge = os.path.join(paths.PKG_ROOT, "scripts", "webshop_judge.sh")
        rc = subprocess.call(["bash", "-c", f"source {shlex.quote(judge)} && ensure_webshop_judge"],
                             env=run_env)
        if rc != 0:
            print("[launch] ABORT: webshop judge service did not come up", file=sys.stderr)
            return 1
    os.chdir(paths.REPO_ROOT)
    os.execve(py, cmd, run_env)


if __name__ == "__main__":
    raise SystemExit(main())
