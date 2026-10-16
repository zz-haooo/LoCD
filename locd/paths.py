"""Every path the code touches.

Each setting resolves from (1) the environment variable, (2) ``<repo>/local.env``
(git-ignored KEY=VALUE file, also sourced by scripts/env.sh), (3) a default under
the repository / workspace.

Workspace layout: data/ code/ agent/ runs/ logs/ under $LOCD_WORKSPACE.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG_ROOT = os.path.join(REPO_ROOT, "locd")


def _load_local_env(path: str) -> None:
    """KEY=VALUE lines (``export`` prefix and quotes allowed); never overrides
    a variable that is already set, so the environment always wins. Values are
    literal -- no ``$VAR`` expansion, so that bash and Python agree.
    """
    if not os.path.isfile(path):
        return
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export "):].strip()
            key, val = line.split("=", 1)
            key, val = key.strip(), val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val


_load_local_env(os.environ.get("LOCD_LOCAL_ENV", os.path.join(REPO_ROOT, "local.env")))


def _env(key: str, default: str) -> str:
    return os.environ.get(key) or default


WORKSPACE = _env("LOCD_WORKSPACE", os.path.join(REPO_ROOT, "workspace"))
DATA_DIR = _env("LOCD_DATA_DIR", os.path.join(WORKSPACE, "data"))
OUT_DIR = _env("LOCD_OUT_DIR", os.path.join(WORKSPACE, "runs"))
LOG_DIR = _env("LOCD_LOG_DIR", os.path.join(WORKSPACE, "logs"))
MODELS_DIR = _env("LOCD_MODELS_DIR", os.path.join(WORKSPACE, "models"))


def model_path(name: str = "Qwen3-8B") -> str:
    """Resolve a model name (or absolute path) to a local path."""
    return name if os.path.isabs(name) else os.path.join(MODELS_DIR, name)


DEFAULT_MODEL = _env("LOCD_MODEL", model_path("Qwen3-8B"))


@dataclass
class DatasetSpec:
    """A math-style source parquet (rows carry ``pi_fields``) and how to read it."""

    name: str
    src: str
    problem_key: str = "problem"
    solution_key: str = "solution"
    answer_key: str = "answer"
    feedback_key: str = ""
    scene: str = "math"

    @property
    def opcd_train(self) -> str:
        return os.path.join(DATA_DIR, f"{self.name}_train.parquet")

    @property
    def opcd_val(self) -> str:
        return os.path.join(DATA_DIR, f"{self.name}_train_val.parquet")


OPENTHOUGHTS_SRC = _env("LOCD_OPENTHOUGHTS_SRC",
                        os.path.join(WORKSPACE, "data_src", "openthoughts", "train.parquet"))

DATASETS: Dict[str, DatasetSpec] = {
    "openthoughts": DatasetSpec("openthoughts", OPENTHOUGHTS_SRC),
}


def get_dataset(name: str) -> DatasetSpec:
    if name not in DATASETS:
        raise KeyError(f"unknown dataset '{name}'; known: {sorted(DATASETS)}")
    return DATASETS[name]


CODE_DATA_DIR = _env("LOCD_CODE_DATA_DIR", os.path.join(WORKSPACE, "code"))
CODE_TESTSET = os.path.join(CODE_DATA_DIR, "eval", "testset_codeforces_422.parquet")


AGENT_DATA_DIR = _env("LOCD_AGENT_DATA_DIR", os.path.join(WORKSPACE, "agent"))
# Data root in the layout the alfworld package expects (json_2.1.1/...).
ALFWORLD_ROOT = _env("ALFWORLD_DATA", os.path.join(WORKSPACE, "alfworld_data"))
ALFWORLD_PACKAGE_PARENT = _env("LOCD_ALFWORLD_PACKAGE_PARENT",
                               os.path.join(WORKSPACE, "envs", "alfworld"))

_ALFWORLD_ANCHOR = "json_2.1.1" + os.sep


def resolve_alfworld_game(game_file: str) -> str:
    """Map a task parquet's ``game_file`` onto this machine's ALFWORLD_DATA."""
    gf = str(game_file)
    if not os.path.isabs(gf):
        return os.path.join(ALFWORLD_ROOT, gf)
    if os.path.exists(gf):
        return gf
    i = gf.find(_ALFWORLD_ANCHOR)
    return os.path.join(ALFWORLD_ROOT, gf[i:]) if i >= 0 else gf


def alfworld_parquet(split: str) -> str:
    """Expert per-turn rows (data/alfworld.py); input of data/alfworld_tasks.py."""
    if split not in ("train", "dev", "test"):
        raise ValueError(f"split must be train|dev|test, got {split!r}")
    return os.path.join(AGENT_DATA_DIR, f"alfworld_all_{split}.parquet")


# WebShop: the simulator runs under its own python env
# (data/webshop_judge_service.py).
WEBSHOP_ENV = _env("LOCD_WEBSHOP_ENV", os.path.join(WORKSPACE, "envs", "serl-webshop"))
WEBSHOP_JAVA_HOME = _env("LOCD_WEBSHOP_JAVA_HOME", os.path.join(WEBSHOP_ENV, "lib", "jvm"))
WEBSHOP_PACKAGE_ROOT = _env("LOCD_WEBSHOP_PACKAGE_ROOT",
                            os.path.join(WORKSPACE, "envs", "webshop"))
WEBSHOP_RAW_DIR = _env("LOCD_WEBSHOP_RAW_DIR", os.path.join(DATA_DIR, "webshop_raw"))
WEBSHOP_INDEX = _env("LOCD_WEBSHOP_INDEX",
                     os.path.join(WEBSHOP_PACKAGE_ROOT, "search_engine", "indexes_human"))
WEBSHOP_MANIFEST = os.path.join(WEBSHOP_RAW_DIR, "goals_manifest.json")


def webshop_parquet(split: str) -> str:
    """Expert per-turn rows (data/webshop.py); input of data/webshop_official.py."""
    if split not in ("train", "dev", "test"):
        raise ValueError(f"unknown webshop split {split!r}")
    return os.path.join(DATA_DIR, f"webshop_all_{split}.parquet")


def out_path(*parts: str) -> str:
    p = os.path.join(OUT_DIR, *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p
