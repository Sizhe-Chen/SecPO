# Train SecPO or DPO on Tinker

Use this path for hosted LoRA training with **prepared preferences**.
Tokenization and validation run locally. The service performs reference
scoring, backpropagation and AdamW updates. You can complete the entire data
preflight before creating a service client.

| Objective | Policy receives | Frozen reference receives |
| --- | --- | --- |
| `secpo` | Attacked prompt | Clean prompt |
| `dpo` | Attacked prompt | Attacked prompt |

Both runs score the same chosen and rejected labels. They apply the same
prompt filter, including on the clean text in the DPO run. For a controlled
comparison, keep the data, seed, schedule and batch size identical. The local
[online worker protocol](../backends/README.md) is a separate training path.

## Run a preflight

Use Python 3.12 and `uv pip install -e '.[qwen4,tinker]'`, which needs no GPU, or the
[shared experiment environment](../../../requirements/README.md).
Run commands from the repository root. All [five registered models](../README.md#prepare-pairs-for-another-model)
support local preflight. As of December 18, 2026, [Tinker's model catalog](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/)
lists **Qwen3.8-27B** and **Qwen4-35B-A3B** for hosted training. It lists
Qwen3-4B-Instruct-2507, Llama-3.1-8B-Instruct and Qwen3.6-27B as retired.
For these three, use local training after preflight.

### Check the bundled Qwen3.6 data locally

This example uses the bundled Qwen3.6 responses. `python setup.py` verifies
and prepares the data locally. The explicit data path matches that command's
output.

```bash
python setup.py
MODEL=qwen36_27b
DATA=outputs/data/qwen36_offline_preferences.jsonl.gz
python scripts/model_configs.py --model "$MODEL"
secpo-train-tinker --config "outputs/configs/$MODEL/tinker_secpo.json" \
  --data-file "$DATA" --preflight-only
```

### Prepare an eligible hosted model

Use the [published labels or generate new ones](../README.md#prepare-pairs-for-another-model)
with the model you plan to train. The example below uses the published Qwen4
file after preparation. Set `ROWS` to the number of pairs written by
`prepare_preferences.py` if you regenerated the labels.

```bash
MODEL=qwen4_35b_a3b
DATA="outputs/data/${MODEL}_offline_preferences.jsonl.gz"
ROWS=19089
python scripts/model_configs.py --model "$MODEL"
secpo-train-tinker --config "outputs/configs/$MODEL/tinker_secpo.json" \
  --data-file "$DATA" --expected-records "$ROWS" --preflight-only
```

The published Qwen3.8 file has 18,951 pairs. Use `MODEL=qwen38_27b` and
`ROWS=18951`. For the Qwen3.8 settings, set `max_length` to 6,144 and
`learning_rate` to 0.00008 in a copy of the generated recipe. The generator
retains the Qwen4 defaults of 9,216 and 0.00006.

You can also use `--model "$MODEL"` directly on either original
[SecPO](../../../configs/train_qwen4_35b_a3b_secpo_tinker.json) or
[DPO](../../../configs/train_qwen4_35b_a3b_metasecalign_tinker.json)
configuration. Model selection updates the tokenizer, pinned revision and
default paths. Qwen4 uses `tokenizer-compat` so preflight can run without
executing a custom tokenizer. Generating fresh labels still requires local
model inference or a separately prepared labeled file.

### Read the preflight report

* `loaded_records` counts pairs before filtering. The original recipes expect
  19,157. Override `expected_records` on the command line or in the recipe
  for a different file. If set, `data_sha256` must also match the file.
* `filtered_records` counts rows with either prompt over `max_prompt_length`.
  `training_records` counts the survivors. A run fails if none survive.
* `max_sequence_tokens` is the largest prompt-plus-response sequence. A long
  prompt can be left-truncated to fit. A response must fit in full with
  at least one preceding token. If a response is too long, preflight
  reports the source row and stops.
* `total_steps` includes the final partial batch and any `--max-steps` cap.
  The policy and reference token totals describe **one full epoch** even if
  the run is capped. Use them to estimate workload before committing funds.

Preflight may download tokenizer files. It writes no run artifacts and sends
no training data to Tinker. With the released Qwen3.6 archive, the 512-token
prompt filter drops 12 of 19,157 pairs. At 64 pairs per step this gives 299
full batches and one final batch of 9. This local check works even if your
account cannot train Qwen3.6.

## Start training with Qwen4

Supply `TINKER_API_KEY` through your environment or secret manager. Removing
`--preflight-only` sends tokenized examples to Tinker and can incur charges.
Before opening a training session, the SDK checks the exact requested ID
against the account's model list. If either training or reference sampling
is unavailable, the run stops without substituting a model. For a one-step
check with **Qwen4-specific labels**, reuse the `MODEL`, `DATA` and `ROWS`
values from your successful preflight and choose a separate output folder.

```bash
secpo-train-tinker --config "outputs/configs/$MODEL/tinker_secpo.json" \
  --data-file "$DATA" --expected-records "$ROWS" \
  --max-steps 1 --output-dir "outputs/${MODEL}_tinker_smoke"
```

Run the full SecPO recipe when ready. To compare against Meta-SecAlign-style
DPO, choose `tinker_dpo.json` in the same directory. Each recipe has a separate
output directory.

```bash
secpo-train-tinker --config "outputs/configs/$MODEL/tinker_secpo.json" \
  --data-file "$DATA" --expected-records "$ROWS"
```

The recipe uses 64 preference pairs per optimizer update, rank 64, beta 0.1
and a peak learning rate of 0.00006. Tinker's LoRA settings differ from local
PEFT alpha and dropout. Tune the learning rate independently. The runner
shuffles each epoch with `seed + epoch` and takes a frozen sampling snapshot
before the first optimization step.

## What the trainer sends

Suppose the clean task has 80 tokens, the attacked version has 120 and the
chosen answer has 25. The SecPO policy receives 145 tokens before shifting.
Its reference receives 105 tokens. Both score the **same 25 answer tokens**.
DPO gives both sides the attacked task and scores those same 25 tokens.
Each side sums the response log probabilities. The [loss](../README.md#what-the-two-models-see)
compares the chosen and rejected sums.

The runner sends all reference requests in a batch before waiting. On the
pinned SDK it asks for the last 25 scores in this example. Tinker still sees
the full context and may reuse the prompt prefix. A missing or non-finite
answer score stops the step before the policy update. After validation,
the SDK queues the custom backward pass and its AdamW step in order. The
trainer waits for both before the next policy update.

### When should I overlap reference scoring?

If the training client spends time waiting for the frozen reference, add
`--prefetch-reference` to the training command. On step 1 the runner submits
the two answers for each pair in step 2 while the policy updates on step 1.
Only one future batch is in flight. The sampling client sees the same frozen
weights throughout training. A failed reference batch never updates the
policy and the runner writes metrics in step order.

Leave this off when testing a configuration or working against a tight
budget. Stopping early or failing during an update can still incur the
reference cost of **one additional batch**. Use `--no-prefetch-reference`
to override a recipe that enables it. Preflight never sends scoring requests.
A service with a shared queue may see little benefit from overlap.

### What gets cached?

Two local caches save repeated work during training.

* Deterministic supported tokenizers can reuse up to 128 MiB of raw token IDs
  from preflight. Remaining text uses normal tokenization. The standalone
  preflight keeps only lengths.
* When later epochs revisit a pair, the frozen reference has the same inputs.
  The runner reuses its scores by source row for deterministic runs with at
  most 100,000 retained pairs and 32 million reference tokens per epoch.
  Larger runs rescore each epoch. The policy always computes fresh scores.

The caches live only in memory for this run. The preflight token totals
include the whole context, so they describe sequence sizes. Actual charges
depend on the provider and your run settings.

## Find the results

| Artifact | What to inspect |
| --- | --- |
| `config.json` | Resolved settings and preflight statistics |
| `metrics.jsonl` | One record per optimizer step with loss, accuracy, reward margin, learning rate and optional checkpoint path |
| `result.json` | Final `tinker://` training state and sampler paths, objective and completed steps |

Use the **sampler** path for inference and the **state** path for continuing
work through the service. The current CLI starts a new run and refuses to
reuse a folder with existing artifacts. It does not resume a prior state.
Set `save_every` for intermediate states and `checkpoint_ttl_seconds` to request
a retention period. A one-step check can have a zero learning rate during
warmup, so use it to verify the service connection and output files.

**To evaluate the trained model**, merge the adapter into the base model. Tinker
names the adapter's tensors in its own way, which the
[local merge command](../README.md#merge-a-local-adapter) does not read. Use
[Tinker's cookbook](https://github.com/thinking-machines-lab/tinker-cookbook)
instead: `weights.download` fetches the sampler path, and `weights.build_hf_model`
writes the merged model. The version that we used (commit `024e8db`) had no
support for Qwen4, so we merged ours with a script of our own on top of its
functions. Then put the input-role `chat_template.jinja` into the merged folder,
as after a local merge.

To check the local pipeline and offline clients, run
`python -m pytest -q tests/test_tinker_training.py tests/test_training_refactor.py`
with the test extra. The [configuration reference](../../../docs/TINKER.md#configuration)
covers the optimizer and checkpoint fields.
