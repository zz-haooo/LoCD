# Learning from Interaction Experience via Localized Context Distillation

![Overview: off-policy, on-policy, and localized context distillation](assets/overview.png)

This repository is the official implementation of the paper *Learning from
Interaction Experience via Localized Context Distillation*.

# Introduction

Reinforcement learning from a scalar reward tells a model *that* a trajectory
failed, not *where*. LoCD turns each failure into supervision on the span that
actually went wrong:

* **Localization.** The policy reads its own failed trajectory together with the
  domain's feedback, quotes the first erroneous span and writes a hint. The
  quote is matched back to the trajectory and converted into a token prefix, so
  the flagged content and everything after it is replaced.
* **Localized distillation.** The span is regenerated from the student's own
  prefix with the hint in context, and a frozen teacher that also sees the hint
  supervises **only** that correction with a token-level KL. The student's view
  never contains the hint, so the privileged context is distilled away rather
  than imitated.

One training loop covers four domains. What the localizer reads besides the
trajectory is the domain's own feedback:

| Domain | Trajectory | Local error | Feedback | Verifier |
|---|---|---|---|---|
| MATH | one solution | a sentence | reference solution | `\boxed{}` match |
| CODE | one program | a code block | editorial | test execution |
| WebShop | one episode (≤ 10 steps) | one step | the site's purchase report | official reward |
| ALFWorld | one episode (≤ 50 steps) | one step | the simulator's responses | TextWorld `won` |

In the two agent domains no expert trajectory is used for training or
evaluation, and a correction enters the loss only after the environment has
checked it.

We train Qwen3-8B on 1 node × 8 H200 GPUs; distributed settings beyond that
follow the [verl documentation](https://verl.readthedocs.io/).

# Getting Started

```bash
pip install -r requirements.txt && pip install -e verl
```

`verl/` is a fork; see [verl/PATCHES.md](verl/PATCHES.md) for what we changed
and [the verl docs](https://verl.readthedocs.io/en/latest/start/install.html)
for the base environment. The scripts put `verl/` first on `PYTHONPATH` — an
installed verl has none of the loss changes and would silently train a
different objective.

Site paths (models, datasets, output root) are read from `local.env`:

```bash
cp local.env.example local.env   # everything defaults to <repo>/workspace
```

WebShop needs a separate environment for its simulator (pyserini + JVM + spaCy
`en_core_web_lg`); ALFWorld needs `textworld[pddl]`, the `alfworld` package and
its game data.

# Base Model

```bash
huggingface-cli download Qwen/Qwen3-8B --local-dir $LOCD_MODELS_DIR/Qwen3-8B --resume-download
```

# Datasets

```bash
export PYTHONPATH=$PWD/verl:$PWD
```

MATH — OpenThoughts-math-30k (28,839 train) and nine evaluation sets:

```bash
python -m locd.data.prepare_dataset --download --val_ratio 0.02
python -m locd.data.prepare_eval_sets
```

CODE — a 1,793-problem Codeforces pool with official editorials as the
reference, plus CF-422 and LiveCodeBench v6 for evaluation:

```bash
python -m locd.data.codeforces download && python -m locd.data.codeforces build
python -m locd.data.livecodebench download
```

WebShop and ALFWorld — goal- and game-level task files; `webshop` must run under
the simulator's python:

```bash
python -m locd.data.webshop manifest && python -m locd.data.webshop build --split train
python -m locd.data.webshop_official build
python -m locd.data.alfworld_split build && python -m locd.data.alfworld
python -m locd.data.alfworld_tasks build
```

# Training

One self-contained config per domain:

```bash
bash locd/scripts/train.sh configs/math.yaml
bash locd/scripts/train.sh configs/code.yaml
bash locd/scripts/train.sh configs/webshop.yaml
bash locd/scripts/train.sh configs/alfworld.yaml
```

`train.sh` accepts a few launcher options and forwards any `key=value` pair to
Hydra as a config override:

```bash
bash locd/scripts/train.sh configs/math.yaml --seed 2     # run name: locd-math-s2
bash locd/scripts/train.sh configs/math.yaml --name my-run # custom run name
bash locd/scripts/train.sh configs/math.yaml --dry-run    # print the command only
bash locd/scripts/train.sh configs/math.yaml trainer.total_training_steps=200
```

Runs take ~1.5 h (MATH), ~3–4 h (CODE), ~3.5 h (WebShop) and ~10 h (ALFWorld),
and checkpoints land in `$LOCD_WORKSPACE/runs/<run>/global_step_<k>/`. The
WebShop config starts its judge service automatically.

The method runs inside verl's PPO step, so it shares the rollout and the
training loop with the distillation baselines. Localization, rewriting and
truncation are in `locd/core/inloop.py` (`build`, lines ~152–476); the trainer
side is `verl/verl/trainer/ppo/ray_trainer.py` (`_build_locd_batches`, lines
~1125–1350); the two-branch loss is `verl/verl/workers/actor/dp_actor.py`
(lines ~617–895) over `core_algos.kl_penalty` (lines ~831–920).

# Evaluation

Checkpoints are sharded by FSDP, so each step is merged into a HuggingFace
directory, evaluated, and removed again:

```bash
EXP=locd-math-s1     bash locd/scripts/eval_math.sh
EXP=locd-code-s1     bash locd/scripts/eval_code_cf.sh
EXP=locd-code-s1     bash locd/scripts/eval_code_lcb.sh
EXP=locd-webshop-s1  bash locd/scripts/eval_webshop_ep.sh
EXP=locd-alfworld-s1 bash locd/scripts/eval_alfworld_ep.sh
```

MATH follows the OPSD protocol (temperature 1.0, top_p 0.8, avg@12 on AIME24/25,
HMMT25, HMMT-Nov25, AMO and MATH-500; avg@1 on the in-domain split, Minerva and
OlympiadBench). CODE uses avg@12 at temperature 0.7 on CF-422 and pass@1 on
LiveCodeBench v6 with the vendored runner. The agent domains select the step on
dev and then report the official test split once. Add `EVAL_BASE=1 EXP=` to
evaluate the untuned base model.

# Contact

Questions and feedback are welcome at haozhezheng@outlook.com.

# Acknowledgement

This implementation builds on [verl](https://github.com/volcengine/verl) and on
OPCD's distillation mechanisms ([arXiv:2602.12275](https://arxiv.org/abs/2602.12275)).
The MATH evaluation protocol follows
[OPSD](https://github.com/siyan-zhao/OPSD), the code evaluation uses
[LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench), the ALFWorld
agent setting follows [SERL](https://github.com/OliverLeeXZ/SERL), and WebShop
is scored with the official [WebShop](https://github.com/princeton-nlp/WebShop)
reward.
