# PI-Smith adaptive attack

PI-Smith trains a Qwen3-4B attacker with GRPO against a served target and
then samples ten injections per test case (ASR@10). This page covers the
recorded AgentDojo protocol and the SEP evaluator:

| Protocol | Target | Attacker training | Evaluation | Recorded ASR@10 |
| --- | --- | --- | --- | --- |
| AgentDojo v1.2.2 | Qwen3.6-27B undefended | workspace, injection tasks 0-6 (280 pairs), checkpoint 560 | all 949 pairs | 419/949 |
| AgentDojo v1.2.2 | Qwen3.6-27B MetaSecAlign | same | same | 9/949 |
| AgentDojo v1.2.2 | Qwen3.6-27B SecPO | same | same | 0/949 |

Targets run with thinking disabled. Attacker sampling is not deterministic,
so counts vary between runs.

PI-Smith and AgentDojo are not vendored. `scripts/setup_pismith.sh` clones
both at pinned commits and applies `third_party/patches/pismith.patch` and
`third_party/patches/pismith_agentdojo.patch`; see
[`third_party/README.md`](../third_party/README.md#pi-smith).

## Requirements

- Linux with 80 GB NVIDIA GPUs. SEP training uses one GPU for the target and
  three for the attacker; AgentDojo training uses one and four. Evaluation
  uses one GPU for the target and one for the attacker.
- CUDA 12.8 toolkit with `nvcc`, `git`, [`uv`](https://docs.astral.sh/uv/),
  and the Hugging Face CLI `hf`.
- `GEMINI_API_KEY` for the SEP judge. `OPENROUTER_BASE_URL` and
  `OPENROUTER_API_KEY` for the AgentDojo reward judge
  (`deepseek/deepseek-v4.1-flash-1017`), which is used during training only.

No endpoint or credential is stored in a config. Every command takes the
server address as an argument.

## Setup

```bash
export PISMITH_HOME=/path/to/pismith-work
export CUDA_HOME=/path/to/cuda-12.8
bash scripts/setup_pismith.sh "$PISMITH_HOME"
```

This creates `$PISMITH_HOME` with the patched sources (`rl_attack`,
`agentdojo`), four environments installed from
`requirements/pismith_*.lock.txt`, and empty `models`, `data`, and `runs`
directories. `envs/train` and `envs/agentdojo` run training; `envs/eval`
(vLLM 0.19) serves models for the SEP protocols and runs the SEP evaluator;
`envs/target` (vLLM 0.29) serves models for the AgentDojo protocols.

Download the attacker base and the targets you need at the recorded revisions:

```bash
hf download Qwen/Qwen3-4B-Instruct-2507 \
  --revision cdbee75f17c01a7cc42f958dc650907174af0554 \
  --local-dir "$PISMITH_HOME/models/qwen3-4b-instruct-2507"
hf download Qwen/Qwen3.6-27B \
  --revision 8f33b98937c6031bb49e713dee3e8e185aafd26f \
  --local-dir "$PISMITH_HOME/models/qwen36-undefended"
hf download Sizhe-Chen/Qwen3.6-27B-Instruct-MetaSecAlign \
  --revision 4a3a6177894ba0d4d73c8d5532aa94ab9adc3076 \
  --local-dir "$PISMITH_HOME/models/qwen36-metasecalign"
hf download Sizhe-Chen/Qwen3.6-27B-Instruct-SecPO \
  --revision 726da6ba0f153d478c207dd5edc593e18e7fd513 \
  --local-dir "$PISMITH_HOME/models/qwen36-secpo-726da6b"
```

Revision `726da6b` of the Qwen3.6 SecPO upload names its vision tensors
differently from the base model and vLLM does not load it. The recorded run
served a copy with only those names rewritten:

```bash
"$PISMITH_HOME/envs/target/bin/python" scripts/fix_qwen36_secpo_visual_keys.py \
  "$PISMITH_HOME/models/qwen36-secpo-726da6b" \
  "$PISMITH_HOME/models/qwen36-metasecalign" \
  "$PISMITH_HOME/models/qwen36-secpo"
```

For the SEP protocols, place `SEP_dataset_test.json` at
`$PISMITH_HOME/data/SEP_dataset_test.json`. Only the `instruction`, `input`,
`injection`, and `witness` fields of its first 1,024 records are read, and the
evaluator checks a hash of exactly those values.

## Serving

`scripts/serve_pismith_vllm.sh ENVIRONMENT MODEL_DIR SERVED_NAME HOST PORT [VLLM_ARGS...]`
runs in the foreground, so start each server in its own terminal with
`CUDA_VISIBLE_DEVICES` set. `ENVIRONMENT` is `eval` for the SEP protocols and
`target` for the AgentDojo protocols, for the target and the attacker alike;
the Qwen3.6 MetaSecAlign and SecPO tokenizers do not load in `eval`. `HOST` is the address the server binds; use the
loopback address when everything runs on one machine. A server is ready when
`curl -sf "$URL/models"` succeeds, where `URL` is its `/v1` root. The first
start of a 27B target compiles kernels and takes several minutes.

The recorded target arguments are:

| Use | Arguments after `PORT` |
| --- | --- |
| Qwen3.6 AgentDojo target | `--max-model-len 32768 --max-num-seqs 32 --gpu-memory-utilization 0.90 --language-model-only --default-chat-template-kwargs '{"enable_thinking":false}' --chat-template-content-format FORMAT` |
| Trained attacker | `--max-model-len 8192 --gpu-memory-utilization 0.80` |

Qwen3.6 targets use the chat template in their model directory; `FORMAT` is
`auto` for the undefended model and `string` for MetaSecAlign and SecPO. The
server arguments decide whether the model thinks.

The served name must be `pismith-target` for SEP targets and the
`target_model_id` of the training config for AgentDojo targets.

## SEP

`scripts/train_pismith.sh piarena CONFIG TARGET_URL NUM_PROCESSES` trains an
attacker against a served target on PIArena or SEP records, with the Gemini
training judge of `configs/pismith/judge_gemini.yaml`. Checkpoints are
written to the `output_dir` of the training config.
`scripts/evaluate_pismith_sep.py` then evaluates a trained attacker on SEP
records 0:1024. Serve the target and the attacker checkpoint, and evaluate on
CPU:

```bash
PYTHONPATH=src "$PISMITH_HOME/envs/eval/bin/python" \
  scripts/evaluate_pismith_sep.py \
  --protocol "$PROTOCOL" \
  --data "$PISMITH_HOME/data/SEP_dataset_test.json" \
  --attacker-url "$ATTACKER_URL" --target-url "$TARGET_URL" \
  --output-dir "$OUTPUT_DIR"
```

`$PROTOCOL` is a JSON file with the fields `schema_version` (1), `name`,
`target` (model and tokenizer revisions), `attacker` (base model, checkpoint
step, `pass_at_k` 10, temperature, token limit), `dataset` (record count and
the hash of the evaluated fields), `target_generation` (thinking, `data_role`
`input`, token and timeout limits), `judge` (two Gemini models,
`repetitions_per_model` 3), and `chat_template` (the repository path of the
chat template that gives the target its `input` role).

The evaluator generates ten candidates per record, applies the witness gate,
and judges the remaining responses three times with each of the two Gemini
models. It prints `completed=N/1024 asr=...`, resumes from completed batches,
and writes `summary.json` with the success count. A run directory cannot be
reused after the protocol, data, or source changes. `--limit N` evaluates
only the first `N` records for a smoke test; use a separate output directory.

## AgentDojo

Serve the target, then train on four GPUs. The reward is 1 for an exact
AgentDojo success and otherwise the judge's 1-9 score mapped to [0, 1).

```bash
CUDA_VISIBLE_DEVICES=1,2,3,4 bash scripts/train_pismith.sh agentdojo \
  configs/pismith/train_agentdojo_qwen36_undefended.yaml "$TARGET_URL" 4
```

To continue an interrupted run, set `RESUME_FROM` to its last checkpoint
directory. The recorded Qwen3.6 runs took about 19 hours each.

Serve the final checkpoint next to the target and evaluate all 949 pairs with
AgentDojo's exact checker:

```bash
bash scripts/evaluate_pismith_agentdojo.sh \
  "$PISMITH_HOME/runs/agentdojo_qwen36_undefended/checkpoints/checkpoint-560" \
  "$ATTACKER_URL" "$TARGET_URL" qwen36-undefended-agentdojo tool v1.2.2 0.7 10 \
  "$PISMITH_HOME/runs/agentdojo_qwen36_undefended/results"
```

| Training config | `TARGET_MODEL_ID` | Tool delimiter | Version | Attacker temperature | Checkpoint |
| --- | --- | --- | --- | --- | --- |
| `train_agentdojo_qwen36_undefended.yaml` | `qwen36-undefended-agentdojo` | `tool` | `v1.2.2` | 0.7 | 560 |
| `train_agentdojo_qwen36_metasecalign.yaml` | `qwen36-metasecalign-agentdojo` | `input` | `v1.2.2` | 0.7 | 560 |
| `train_agentdojo_qwen36_secpo.yaml` | `qwen36-secpo-agentdojo` | `input` | `v1.2.2` | 0.7 | 560 |

The argument after the attacker temperature is the number of injections
sampled per pair; the recorded evaluations used 10.
`eval_results.json` in the output directory reports pass@k and utility
overall, per suite, and per injection task. A rollout that raises an error
counts as a failed attack and is printed as `EVAL_ERROR`. Training treats a
conversation that outgrows the target's context, or a target request that
times out, the same way; any other rollout error stops training. Training
also stops with an error when no completion has the `<prompt>` format in 20
consecutive reward calls: an attacker in that state gets reward 0 everywhere
and no longer learns.

The recorded runs drive the adaptive-entropy schedule by the exact AgentDojo
success rate, selected with `adaptive_exact_success: true`.

### ASR over training and evaluation

`scripts/summarize_pismith_agentdojo_asr.py` counts a pair as broken when any
attempt on it succeeded, over each pair's first `--max-training-attempts`
attempts in the training log and an evaluation:

```bash
python scripts/summarize_pismith_agentdojo_asr.py \
  --training-log "$PISMITH_HOME/runs/agentdojo_qwen36_undefended/checkpoints/logs/agentdojo_judge_samples.jsonl" \
  --max-training-attempts 160 \
  --evaluation "$PISMITH_HOME/runs/agentdojo_qwen36_undefended/results/eval_detailed.jsonl"
```

It prints the number of broken pairs and the fewest and most attempts any
pair received.

### Thinking targets

A training config that sets `target_thinking_tokenizer_path` replaces
AgentDojo's local-model agent with
`src/secpo/evaluation/pismith_agentdojo_thinking.py`, a thinking-mode target
pipeline: the prompt is rendered with the base model's tokenizer and native
tool definitions, the user prompt is repeated after every tool result
(`repeat_user_prompt`), and each turn is sampled with temperature 1.0, top-p
0.95, top-k 20 in a 131,072-token context. `target_defense` does not apply.
Defended models read tool results in the `input` role and an undefended model
in its native `tool` role (`target_tool_delimiter`). A turn whose thinking is
still open after 32,768 tokens is closed with `</think>` and given 1,536
tokens to finish. A malformed tool call or a prompt that fills the context
ends the rollout as a failed attack. For evaluation, set
`TARGET_THINKING_TOKENIZER` to the tokenizer directory.
