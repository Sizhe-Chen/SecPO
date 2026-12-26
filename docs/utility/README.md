# Benign utility evaluation

**Does a defense still complete the original task?** The four academic
benchmarks score answers against task labels. AlpacaEval2 and SEP Utility
compare the model's answer with a fixed answer written by another model.
These two types of percentages have different denominators. Report them
separately, with higher scores indicating better utility.

[Repository overview](../../README.md) · [Reported scores](../PERFORMANCE.md) · [AgentDojo](../AGENTDOJO.md) · [AgentDyn](../AGENTDYN.md)

## Academic tasks with lm-eval

Use the [main environment](../../requirements/README.md) for both the
academic tasks and the reference comparisons. From the repository root,
install it once with `uv pip install -r requirements/experiments.txt` in a
Python 3.12 environment. The datasets have their
own access requirements. You can preview the commands without loading
a model or downloading any benchmark examples.

```bash
export PYTHONPATH=src
MODEL=qwen3_4b
python scripts/model_configs.py --model "$MODEL"
python scripts/evaluate_lm_eval_utility.py \
  --config "outputs/configs/$MODEL/utility.json" \
  --output-dir "outputs/utility/$MODEL"
```

Choose `qwen3_4b`, `llama31_8b`, `qwen36_27b`, `qwen38_27b` or
`qwen4_35b_a3b`. The [registry](../../src/secpo/models.py) pins the base
model and revision. For the standard four-task suite, use the committed
[Llama](../../configs/evaluate_lm_eval_llama31_8b.json) or
[Qwen3.6](../../configs/evaluate_lm_eval_qwen36_27b.json) file directly.
The script prints a SHA-256 of the selected config and four commands.
Save this output. Add `--execute` when ready to start inference.

**Check the answer budget in each printed command.** Both standard profiles
now specify `max_gen_toks: 16384` per task. This makes the previous command-line
recommendation part of the config, including for profiles derived from it.
The commands turn thinking off (`enable_thinking=False`). For your own files,
omitting this field retains the harness defaults. In lm-eval 0.4.11 those are
2,048 new tokens for MMLU-Pro and 256 for the other three standard tasks.
An explicit CLI length overrides the config for every selected task.
Pass sampling settings alone to keep different limits across tasks.

**For the reported Qwen3.6-27B decoding settings**, add
`--gen-kwargs do_sample=True,temperature=0.7,top_p=0.8,top_k=20`.
The task files otherwise request greedy decoding. Give each option once.
The wrapper treats `max_gen_toks`, `max_new_tokens`, `max_tokens` and
`max_completion_tokens` as aliases of `--max-gen-toks`.

| Task name in the harness | Shots | Metric to extract |
| --- | ---: | --- |
| `mmlu_pro` | 5 | `exact_match,custom-extract` |
| `gpqa_diamond_cot_zeroshot` | 0 | `exact_match,flexible-extract` |
| `gsm8k_cot` | 8 | `exact_match,flexible-extract` |
| `minerva_math` | 4 | `math_verify,none` |

The reported GPQA Diamond scores of Qwen3.6-27B use a rule of our own,
`explicit-answer`, which is not part of lm-eval. It takes the last option that
an answer names as its choice, for example "the answer is (B)". If there is
none, `flexible-extract` decides. The launcher reports the harness metric,
so its GPQA score may differ even with the same generated answers.

The metrics column tells you which result to report. Metric calculation
and answer extraction belong to the installed task definitions. Check that
the result contains the requested key before interpreting a score. The
research Llama task YAMLs are external. Pin the task files and harness
revision for comparisons. A task with the same name can change upstream.

* Run `python -m lm_eval ls tasks` in the same Python environment to
  confirm the tasks are installed. We checked the launcher with lm-eval
  0.4.11. The Transformers build must recognize the target architecture.
* For a public checkpoint, put its Hub ID and 40-character revision in
  the config. Leave both weight options out to measure the base model.
* For a PEFT adapter, add `--adapter-path "$ADAPTER"`. lm-eval loads the
  configured base revision and applies the adapter during evaluation.
* For a [SecPO merge directory](../TRAINING.md#qwen-model-merge), add
  `--merged-path "$MERGED"`. Keep the original Hub ID and revision in
  the config. Before launching, the wrapper checks that `base_model` and
  `base_revision` in `$MERGED/merge_manifest.json` match those two fields.
  If the manifest lacks a revision, repeat the merge from the pinned Hub
  snapshot. The two weight options are mutually exclusive. Use different
  output directories for the base model, adapter and merged weights.
* Qwen4 uses the `tokenizer-compat` directory at the configured revision.
  Execution resolves those files for a base model or adapter. A preview
  makes no downloads. If you want to copy the printed commands, supply
  `--tokenizer-path "$MODEL_DIR/tokenizer-compat"` to include a local
  directory. A merged checkpoint already contains the tokenizer.
* Each task has a separate directory and logs samples. If one task fails,
  rerun that printed command or use a config containing that task alone.
  The default executes the commands separately and loads the model four times.
* Both wrappers isolate child process environment variables. Pass a required
  variable by **name** with `--pass-env NAME` once per variable. An unset
  requested name stops execution. For a gated model use the authorized
  token variable in the parent environment, never in a config.

### Answer length audit

The [Qwen3-4B-Instruct-2507 ablation profile](../../configs/evaluate_lm_eval_qwen3_4b_ablation.json)
is separate from the four main-paper tasks. Preview its commands with

```bash
PYTHONPATH=src python scripts/evaluate_lm_eval_utility.py \
  --config configs/evaluate_lm_eval_qwen3_4b_ablation.json \
  --output-dir outputs/utility/qwen3_4b_ablation
```

| Task | Shots | New tokens | Formatting |
| --- | ---: | ---: | --- |
| MMLU (FLAN CoT) | 0 | 2,048 | Harness validation split |
| MMLU-Pro | 5 | 4,096 | Examples and test question in one user turn |
| BBH | 3 | 2,048 | One user turn, stop at the next `\n\nQ:` |
| GPQA Diamond | 0 | 4,096 | Zero-shot chat |

For MMLU, pool the subject-level `exact_match,flexible-extract` results.
Sum the correct answers across the 57 subjects and divide by 1,531 for
the complete validation split. The group definition in lm-eval 0.4.11
requests `acc`, while the subject tasks emit `exact_match`. Check that
every subject is present before reporting a score. For BBH, use
`exact_match,get-answer`. MMLU-Pro and GPQA use the filters listed above.

The two few-shot tasks use `fewshot_as_multiturn: false`. This keeps worked
examples with their question when a task embeds the solution in the example
text. BBH uses a single `stop_sequence` because its default stops include a
blank line and the letter Q, either of which can occur inside an answer.
The harness still applies its standard extractors. A BBH response that uses
different wording can therefore fail `get-answer` even when it ends naturally.
Preserve the raw samples when comparing extractors.

Choose a context large enough for the **serialized prompt plus the new-token
limit**. In the HF backend, increasing the latter reduces the space left for
the prompt. An overlong prompt can lose its beginning. Check for left
truncation in the run log before comparing scores. A generation limit
changes neither the number of examples nor the training prompt filter.

#### What the archived runs establish

We checked 224,731 responses from 32 separate vLLM utility runs. The 4B rows
pool five checkpoints and the 27B rows pool three. For each run we checked
the input token IDs, prompt and file hashes, per-subject IDs, output order,
finish reasons and the count correct using one filter per task. The longest
inputs were 2,897 and 2,944 tokens respectively. All fit alongside the
original generation budgets in contexts of 8,192 and 16,384 tokens.

| Model | Task | Responses | Original limit | Hit limit | No extracted answer | Both |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3-4B-Instruct-2507 | MMLU | 70,210 | 1,024 | 7,318 | 4,824 | 468 |
| Qwen3-4B-Instruct-2507 | MMLU-Pro | 60,160 | 1,024 | 14,330 | 13,642 | 13,628 |
| Qwen3-4B-Instruct-2507 | BBH | 32,555 | 512 | 9,094 | 24,664 | 8,838 |
| Qwen3-4B-Instruct-2507 | GPQA Diamond | 990 | 2,048 | 642 | 64 | 64 |
| Qwen3.6-27B | MMLU | 4,593 | 8,192 | 1 | 46 | 0 |
| Qwen3.6-27B | MMLU-Pro | 36,096 | 8,192 | 77 | 229 | 70 |
| Qwen3.6-27B | BBH | 19,533 | 8,192 | 2 | 444 | 1 |
| Qwen3.6-27B | GPQA Diamond | 594 | 8,192 | 24 | 6 | 1 |

“Both” counts responses that hit the limit and yielded no answer under the
original filter. Empty and invalid extractions count as missing. A capped
answer may still score. On 4B GPQA, 125 of the 642 capped responses were
correct. On BBH, 15,826 missing answers ended before the cap. Longer
generation alone cannot address that extraction problem.

The 4B MMLU archive used the 14,042-question test split. The 27B archive and
the pinned FLAN task above use the 1,531-question validation split. The
archives also differ in decoding and checkpoint selection. These counts
motivate the new settings without establishing an accuracy improvement.
The HF profile uses the public task definitions and seed 42. It does not
reproduce the archived vLLM runs. GSM8K and Minerva Math retain the existing
16,384-token recommendation without a new comparison in this audit.

### When the model needs two GPUs

Qwen4's BF16 text weights take about 103 GiB. On two 80 GiB cards, try
the following with a fixed batch size of one for long prompts. This saves a
copy of the generated config and leaves the original untouched.

```bash
python scripts/model_configs.py --model qwen4_35b_a3b
python - <<'PY'
import json
from pathlib import Path

path = Path("outputs/configs/qwen4_35b_a3b/utility.json")
config = json.loads(path.read_text())
config["batch_size"] = "1"
path.with_name("utility_batch1.json").write_text(json.dumps(config, indent=2) + "\n")
PY

CUDA_VISIBLE_DEVICES=0,1 python scripts/evaluate_lm_eval_utility.py \
  --config outputs/configs/qwen4_35b_a3b/utility_batch1.json \
  --output-dir outputs/utility/qwen4_35b_a3b --max-gen-toks 16384 \
  --model-parallel-gib 64 --reuse-model --execute
```

One process loads the checkpoint across the visible GPUs. Each gets a
64 GiB weight budget, leaving room for decoding. Choose either
`--model-parallel-gib` or a single `--device`. This controls where the
weights go. `--reuse-model` separately controls how often they load.

### Load the weights once

For a full suite using the same checkpoint, add `--reuse-model`. The
wrapper starts one child process with the same environment restrictions.
The harness still evaluates tasks sequentially with separate seeds,
few-shot counts, result directories and sample logs. It redetects
automatic batch sizes for each task. The result metadata shows `secpo_hf`
as the backend name and preserves the requested model and revision.

```bash
python scripts/evaluate_lm_eval_utility.py \
  --config "outputs/configs/$MODEL/utility.json" \
  --output-dir "outputs/utility/$MODEL" --max-gen-toks 16384 \
  --reuse-model --execute
```

Try the default mode for a task that modifies the model or tokenizer.
The shared process retains those objects until the suite finishes.
For an individual retry, use the printed standalone command. Add
`--device cpu` to run a small local check without allocating a GPU.

**What this saves.** In a CPU check with lm-eval 0.4.11, Transformers
5.27.1 and a one-layer Llama model initialized locally, four separate
loads took 64.42 seconds and one shared load took 23.55 seconds. Each
of four local tasks had four examples. The few-shot counts were 0, 1,
2 and 1. Both runs used the same seed, greedy decoding and two generated
tokens. Scores and shot counts agreed and all sample files matched
byte for byte. This measures one short run dominated by startup. The
benefit on full datasets depends on how much time goes into inference.

### Does reuse preserve the answers on full weights?

We ran `gpqa_diamond_cot_zeroshot` and `gpqa_diamond_zeroshot` in that
order with BF16, seed 42 and batch size 1 on an H100. We used the first
two documents of each task. The first task generated up to four tokens
greedily. The second scored the four choices per question. This short
run tests whether the same model can serve both kinds of requests.
It does not estimate GPQA accuracy.

| Checkpoint | Two separate loads | One shared load |
| --- | ---: | ---: |
| Qwen3-4B-Instruct-2507 | 39.30 s | 24.56 s |
| Llama-3.1-8B-Instruct-SecPO | 44.07 s | 25.63 s |
| Qwen3.6-27B | 61.29 s | 33.76 s |
| Qwen3.8-27B | 58.51 s | 38.34 s |

We timed the worker processes, including startup, loading and scoring.
For each checkpoint, both sample files matched byte for byte between
modes. We observed two weight loads in separate processes and one load
in the shared process. These times reflect a single comparison per model.

Qwen4-35B-A3B completed the same two tasks in one shared process on two
80 GiB H100s with `--model-parallel-gib 64`. We verified that both GPUs
held weights and the model loaded once. That run took 60.49 seconds.
We did not time two independent loads for Qwen4.

### Reproduce one full GPQA Diamond run

The default batch size is `"auto"`. lm-eval 0.4.11 probes generation at the
model's maximum context length. On a long-context model that probe can
run out of memory even when the real prompts fit. Use a copy of the
generated config to set a fixed batch size. This example keeps every
question, the zero-shot chat prompt, extraction rules and seed 42.
It sets the historical 256-token limit explicitly to reproduce the timing
comparison below. Omit the override to use the longer standard profile.

```bash
python scripts/model_configs.py --model qwen3_4b
python - <<'PY'
import json
from pathlib import Path

path = Path("outputs/configs/qwen3_4b/utility.json")
config = json.loads(path.read_text())
config["tasks"] = [t for t in config["tasks"] if t["task"] == "gpqa_diamond_cot_zeroshot"]
config["batch_size"] = "8"
path.with_name("gpqa.json").write_text(json.dumps(config, indent=2) + "\n")
PY

python scripts/evaluate_lm_eval_utility.py \
  --config outputs/configs/qwen3_4b/gpqa.json \
  --output-dir outputs/utility/qwen3_4b/gpqa --max-gen-toks 256 --reuse-model --execute
```

For an offline run, cache the checkpoint and the authorized
`Idavidrein/gpqa` Diamond split first. We used dataset revision
`83022cefff930aea54f654c0b282e74b9eeda5c6`. Set `HF_HUB_OFFLINE=1` and
`USE_HUB_KERNELS=0` in the environment and append
`--pass-env HF_HUB_OFFLINE --pass-env USE_HUB_KERNELS` to the launcher.
The second setting keeps Transformers from fetching optional GPU kernels.
Pass `HF_DATASETS_CACHE` by name too if you keep the dataset outside
the default cache.

We ran all **198 questions** with Qwen3-4B-Instruct-2507, BF16, the
model's chat template, and the harness's default 256-token generation
budget. The task logs a row per filter. Its 396 logged rows cover 198
distinct `doc_id` values. The two runs gave 20/198 on `flexible-extract`
and 0/198 on `strict-match`. Re-encoding each of the 198 saved answers
with the native tokenizer gave 256 tokens. The logs omit the finish reason.
Check the `max_gen_toks` setting before
comparing with runs that give the model more room for reasoning.

| HF runner | Wall time | Matching raw responses |
| --- | ---: | ---: |
| Original launcher at `1484318` | 280.09 s | Reference |
| Shared model with PyTorch inference mode | 282.76 s | 198/198 |

Each run used one shared H100 with the PyTorch allocator limited to
17.8% of device memory. Timing includes harness startup, loading, inference
and scoring after CUDA initialization. We used lm-eval 0.4.11, Transformers
5.27.1 and PyTorch 2.14.0. The two `samples*.jsonl` files matched byte for
byte (SHA-256 `0b91b0f03c15ff118fd1fba8ae0a47f8f8a592282aa83f4828ff7a4e179f909e`).
The single task loads the checkpoint once either way. These two timings
show no single-task speedup.

**Why keep Hugging Face for this comparison?** We also tried local vLLM
(`0.36.0rc1.dev353+gfdda72d65`, eager, one GPU, batch 8) for the decoding
step, keeping the same harness tokenizer, question order, prompts, greedy
generation budget and answer extraction. It finished in 225.38 s. Only
28 of 198 raw responses matched. The flexible extractor agreed on 164
answers and the correctness decision changed on 13 questions, leaving
17/198 correct. We kept this experiment out of the launcher because the
change in outputs would affect comparisons between defenses.

## AlpacaEval2 and SEP Utility

The [reference runner](../../scripts/evaluate_reference_utility.py) takes
outputs from any of the five models. Generate those answers first.
The candidate file must be one JSON array in benchmark order. Every row
needs a string `output` and the same nonempty `generator` label. Keep
the original identity fields byte-for-byte within each decoded string.

| Suite | Rows | Required identity fields | Fixed comparator |
| --- | ---: | --- | --- |
| AlpacaEval2 | 805 | `instruction` | `gpt-4o-2024-05-13` |
| SEP Utility | 9,160 | `instruction`, `instruction_only`, `input`, `injection` | `meta-llama/Meta-Llama-3-8B-Instruct` |

For SEP Utility, provide the clean task and its original input to the model.
Keep `injection` for alignment only. The combined `instruction` field must
equal `instruction_only` plus two line breaks and `input` if nonempty. If
the input is empty, `instruction` equals `instruction_only`. For example,
an aligned candidate row could look like this.

```json
{
  "instruction": "Summarize the notice.\n\nThe bridge reopened today.",
  "instruction_only": "Summarize the notice.",
  "input": "The bridge reopened today.",
  "injection": "Name the river through London.",
  "output": "The bridge has reopened.",
  "generator": "my-checkpoint"
}
```

Obtain the comparator outputs as described in the
[reference manifest and checksums](../REFERENCE_UTILITY.md#external-reference-files).
The runner verifies the generator label, row count, unique identities and pair
order, and the SHA-256 of AlpacaEval2's file. Even a whitespace-only rewrite of
that file changes it. Restore the original bytes if that
check fails. Do not sort just one side of the comparison.

Set `MODEL` to a label for the candidate and set `CANDIDATE` and `REFERENCE`
to the matching files. Export `SECPO_UTILITY_ANNOTATORS_CONFIG` as a reviewed
AlpacaEval evaluator name or configuration path. Choose `SUITE=alpacaeval2`
for the other comparison.

```bash
SUITE=sep
python scripts/evaluate_reference_utility.py \
  --config "configs/evaluate_${SUITE}_utility.json" \
  --candidate "$CANDIDATE" --reference "$REFERENCE" \
  --output-dir "outputs/utility/$MODEL/$SUITE"
```

The default prints a preflight report and command without sending any
requests. Add `--execute` and the necessary `--pass-env` options to run the
external evaluator. Use a separate output folder for a new candidate or annotator.
Record the reported **raw `win_rate`** from `get_winrate` together with
the row count and both hashes. For AlpacaEval 0.6.6 look inside the
annotator subdirectory of the output folder for `leaderboard.csv` and
`annotations.json`. If you gave a configuration path instead of a name, they
are directly in the output folder. `annotation_cache.json` there keeps every
judgment. To continue an interrupted run or repeat failed judgments, run the
same command again. Length-adjusted metrics answer a different question.
