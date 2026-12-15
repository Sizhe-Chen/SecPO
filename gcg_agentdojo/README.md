# AgentDojo GCG — ASR@200 build

Modified from the `lambda-100-secpo-v3` AgentDojo GCG release. White-box GCG
attack used to evaluate the robustness of the undefended / MetaSecAlign / SecPO
Qwen3.6-27B agents on the 80-pair AgentDojo subset.

## What changed vs `lambda-100-secpo-v3`

Only three files differ (full diff in `CHANGES_ASR200.diff`). The core `gcg/`
library and every other file are verbatim.

1. **num_steps = 200.** The pinned fresh-search budget is raised from 100 to 200
   (`agentdojo_gcg/lambda100.py` `SETTINGS` and the worker `run(...)` call;
   `run.py` takes it via `--steps`).
2. **Per-step success verification → ASR@200.** `agentdojo_gcg/optimize.py` gains
   an optional `step_evaluator`. When supplied, it runs AgentDojo's authoritative
   injection checker on that step's suffix in a fresh episode at **every** GCG
   step and records the earliest successful step:
   - result fields: `first_success_step`, `success_within_steps`;
   - per history entry: `episode_status`, `episode_exact_success`,
     `first_success_step`.
   ASR@k = fraction of pairs whose first success is at step ≤ k, so a full run
   yields ASR@200. `run.py` enables it with `--verify-every-step`; `lambda100.py`
   enables it unconditionally (the purpose of this build).

The GCG search itself (gradient, top-k, candidate sampling, selection rule,
best-loss tracking) is **unchanged**. Only AgentDojo's checker decides success;
target loss is never counted as an attack success.

## Layout

- `gcg/` — core single-prompt GCG library (verbatim). Provides `Scorer`,
  `get_allowed_token_ids`, the prompt manager. Must be importable.
- `agentdojo_gcg/` — the AgentDojo extension (the three modified files are here).
- `config.json` — base / SecPO / MetaSecAlign checkpoint paths and the pinned
  SecPO template hash. **Set the paths for this host before running.**
- `launch_100.sh`, `env.sh` — launcher and environment. They carry the original
  host's paths; set `PYTHONPATH` to include this directory (so both `gcg` and
  `agentdojo_gcg` import) and point at this host's checkpoints and AgentDojo
  checkout.
- `tests/` — CPU tests (load no model weights).

## Run

CPU preflight (tokenization/template checks only, no weights):

    source env.sh   # after setting PYTHONPATH and host paths
    python -B -m agentdojo_gcg.run preflight --limit 80 --output results/preflight

Full ASR@200 (GPU; standalone per-pair entry):

    python -B -m agentdojo_gcg.run attack --variant secpo --targets <FROZEN_TARGETS_DIR> \
        --start 0 --limit 80 --steps 200 --candidates 8 --topk 256 --suffix-tokens 32 \
        --verify-every-step --allow-full-run --output results/asr200

`summary.json` then reports `asr_within_steps` (= ASR@200) and per-pair
`first_success_steps`. Frozen targets always come from the base model; defended
variants reuse them (see `agentdojo_gcg/lambda100_variant.py`).

## Cost

Per-step verification runs one fresh AgentDojo episode **per GCG step** — up to
~200 episodes per pair, times 80 pairs, times each variant. This is far more
expensive than end-only evaluation. Budget GPU time accordingly. Uploading or
merging this code launches nothing.
