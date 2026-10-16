# Vendored LiveCodeBench runner

Source: [LiveCodeBench](https://github.com/LiveCodeBench/LiveCodeBench) (MIT,
see `LICENSE`). Only the runner code is vendored; the problem file is downloaded
and sha256-checked by `python -m locd.data.livecodebench download` into
`code_generation_lite/` (git-ignored).

Local changes (full diff in `PATCHES.diff`):

1. Judge hardening (`lcb_runner/evaluation/{testing_util,utils_execute,compute_code_generation_metrics}.py`,
   marker string `opsd hardening`; full diff in `PATCHES.diff`).
   Upstream calls `reliability_guard()` without limits (the RLIMITs are dead
   code), the global join timeout grows with the test count, and SIGALRM can be
   swallowed by generated code -- together one pathological submission could
   exhaust host RAM. Added: adaptive `RLIMIT_DATA` (current VmData +
   `LCB_JUDGE_EXTRA_HEAP_GB`, default 4), `RLIMIT_CPU` (`LCB_JUDGE_CPU_S`,
   default 660 s), a global join cap (`LCB_JUDGE_GLOBAL_TIMEOUT_S`, default
   600 s) and a metadata `IndexError` guard. Every reported LCB number was
   graded with this judge.
2. `lcb_runner/prompts/code_generation.py`: the few-shot JSON files are opened
   relative to the module instead of the cwd, so the runner can be launched
   from the output directory. Prompt text is unchanged.

Not vendored: the Hunyuan / Falcon3 prompt styles from the upstream repository
(they hard-code site paths and are not used here).

Protocol used for all reported numbers (`locd/scripts/eval_code_lcb.sh`):
release v6 (175 problems), `--model Qwen3-4B-NonThinking` prompt style, n=12,
temperature 0.7, top_p 1.0, max_tokens 16384, timeout 60 s, TP 1, pass@1.
