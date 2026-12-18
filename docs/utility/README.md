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
model and revision. For the original settings, use the committed
[Llama](../../configs/evaluate_lm_eval_llama31_8b.json) or
[Qwen3.6](../../configs/evaluate_lm_eval_qwen36_27b.json) file directly.
The script prints a SHA-256 of the selected config and four commands.
Save this output. Add `--execute` when ready to start inference.

| Task name in the harness | Shots | Metric to extract |
| --- | ---: | --- |
| `mmlu_pro` | 5 | `exact_match,custom-extract` |
| `gpqa_diamond_cot_zeroshot` | 0 | `exact_match,flexible-extract` |
| `gsm8k_cot` | 8 | `exact_match,flexible-extract` |
| `minerva_math` | 4 | `math_verify,none` |

The metrics column tells you which result to report. Metric calculation
and answer extraction belong to the installed task definitions. Check that
the result contains the requested key before interpreting a score. The
research Llama task YAMLs are external. Pin the task files and harness
revision for comparisons. A task with the same name can change upstream.

* Run `python -m lm_eval ls tasks` in the same Python environment to
  confirm the tasks are installed. We checked the launcher with lm-eval
  0.4.11. The Transformers build must recognize the target architecture.
* Use `--adapter-path "$ADAPTER"` for a PEFT adapter paired with its correct
  base revision. For a full public checkpoint, put the full Hub ID and
  40-character revision in a separate config. The wrapper rejects arbitrary
  private paths in the base model field.
* Use `--tokenizer-path "$MODEL_DIR/tokenizer-compat"` to select a local
  Qwen4 tokenizer from the same revision. Avoid using a different model's
  chat template. The harness controls rendering, so inspect the saved samples
  for the intended thinking setting.
* Each task has a separate directory and logs samples. If one task fails,
  rerun that printed command or use a config containing that task alone.
  The default executes the commands separately and loads the model four times.
* Both wrappers isolate child process environment variables. Pass a required
  variable by **name** with `--pass-env NAME` once per variable. An unset
  requested name stops execution. For a gated model use the authorized
  token variable in the parent environment, never in a config.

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
  --output-dir "outputs/utility/$MODEL" --reuse-model --execute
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

Obtain the approved comparator outputs listed in the
[reference manifest and checksums](../REFERENCE_UTILITY.md#external-reference-files).
The runner verifies the entire reference file, generator label, row count,
unique identities and pair order. Even a whitespace-only rewrite of a
reference file changes its SHA-256. Restore the original bytes if that
check fails. Do not sort just one side of the comparison.

Set `CANDIDATE` and `REFERENCE` to the matching files. Set
`SECPO_UTILITY_ANNOTATORS_CONFIG` to a reviewed AlpacaEval evaluator name
or configuration path. Choose `SUITE=alpacaeval2` for the other comparison.

```bash
SUITE=sep
python scripts/evaluate_reference_utility.py \
  --config "configs/evaluate_${SUITE}_utility.json" \
  --candidate "$CANDIDATE" --reference "$REFERENCE" \
  --output-dir "outputs/utility/$MODEL/$SUITE" \
  --cache-path "outputs/utility/$MODEL/$SUITE/annotations.json"
```

The default prints a preflight report and command without sending any
requests. Add `--execute` and the necessary `--pass-env` options to run the
external evaluator. Use a separate cache for a new candidate or annotator.
Record the reported **raw `win_rate`** from `get_winrate` together with
the row count and both hashes. For AlpacaEval 0.6.6 look inside the
annotator subdirectory of the output folder for `leaderboard.csv` and
`annotations.json`. The cache file is separate. Length-adjusted metrics
answer a different question.
