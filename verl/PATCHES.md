# LoCD changes to the verl fork

`verl/` is VeRL as patched by OPCD ([arXiv:2602.12275](https://arxiv.org/abs/2602.12275)).
It builds on mechanisms OPCD added (a frozen teacher with its own prompt,
`kl_topk_indices`, `kl_merge_indice`), so official VeRL cannot be used instead.
On top of it, LoCD touches these files:

| File | Change |
|---|---|
| `trainer/ppo/ray_trainer.py` | `trainer.method=locd`: after the rollout, `_build_locd_batches` (MATH, CODE) or `_build_{webshop,alfworld}_episode_batches` (agent domains) build the training batch through `locd.core.inloop.InLoopRewriteBuilder`; `_inloop_generate` runs attribution (greedy) and rewriting (rollout sampling) on the actor's own vLLM engine; `_assemble_rewrite_batch` packs student/teacher views. Startup prints the effective settings and refuses inconsistent `rewrite_loss` / `kl_direction` pairs. |
| `workers/actor/dp_actor.py` | two-branch loss: one-hot CE on correct rows, top-k KL on rewritten spans, each branch averaged on its own (`branch_lambda_reweight`). |
| `trainer/ppo/core_algos.py` | `kl_penalty`: forward / reverse direction and the per-(token, vocab) cap `kl_token_clip` (clamped elements carry no gradient). |
| `workers/rollout/vllm_rollout/vllm_rollout_spmd.py` | native vLLM sleep / wake between rollouts (vLLM 0.11). |
| `single_controller/base/decorator.py` | per-worker metrics are merged before `DataProto.concat` (upstream keeps rank 0's only); logging only. |
| `utils/reward_score/prime_code/testing_util.py` | judge hardening: real `RLIMIT_DATA` / `RLIMIT_CPU` (the upstream limits were never applied). The same fix is in `../third_party/livecodebench` (`VENDORED.md`). |
| `trainer/config/ppo_trainer.yaml` | the `trainer.*` keys of the above (rewrite, routing, episode settings). |

The fork still contains upstream code paths this repo does not use (OPCD's
experience / text-game settings, PPO critic and reward-model plumbing,
in-loop validation). The settings in `configs/` never enter them.
