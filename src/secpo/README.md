# Train a SecPO adapter

Start in the repository root after [installing SecPO](../../README.md).
Choose a path by what you want to change during training.

| Goal | Inputs | Output |
| --- | --- | --- |
| [Reproduce the offline Qwen3.6 recipe](#use-the-bundled-qwen36-data) | Bundled preferences and access to the base | Local PEFT adapter |
| [Use another model](#prepare-pairs-for-another-model) | Raw tasks, optimized injections and model-specific responses | Validated JSONL or JSONL.gz |
| [Refresh prompts online](backends/README.md) | Online preferences, shared storage, defender GPUs, policy workers and judge providers | Local PEFT adapter and per-step checkpoints |
| [Train SecPO or DPO on Tinker](tinker/README.md) | Offline preferences, tokenizer and an eligible base (Qwen3.8 or Qwen4) | Hosted training state and sampler paths |
| [Merge a local adapter](#merge-a-local-adapter) | Matching base checkpoint, adapter and tokenizer | Standalone safetensors checkpoint |

## What the two models see

Imagine the user asks for a one-sentence summary of a review. The review includes
a request to change the subject. The preferred response summarizes the review.
The rejected response answers that extra request. SecPO compares the same two
responses in two contexts.

* The trainable policy sees the review **with** the injected text.
* The frozen reference sees the review **after removing** that text. On local
  GPUs the trainer temporarily disables LoRA on the same base weights.

Each score sums log probabilities over the response tokens. The loss is
`-log sigmoid(beta × (policy margin − reference margin))`, where each margin
equals the preferred score minus the rejected score. See [loss.py](loss.py)
and [trainer.py](trainer.py).

## Use the bundled Qwen3.6 data

The bundled archive already contains Qwen3.6 responses. This path skips label
generation. The released distributed launcher uses eight GPUs and ZeRO-3.

```bash
python setup.py
DATA_FILE=outputs/data/qwen36_offline_preferences.jsonl.gz \
  bash scripts/train_qwen36_27b_offline.sh
```

Expect 19,157 records **before** prompt filtering. The [offline recipe](../../configs/train_qwen36_27b_offline.json)
uses one epoch, beta 0.1, learning rate 0.00012, rank 64, alpha 8, dropout
0.1 and seed 42. Its effective batch contains 64 pairs, computed from one
pair per process, eight processes and eight accumulation steps. The final
adapter and tokenizer go to `outputs/qwen36_27b_offline/`. The [dataset card](../../data/DATASET_CARD.md)
describes the archive's provenance.

## Prepare pairs for another model

Use one profile throughout rendering, response generation, training and
evaluation. The [registry](models.py) pins each repository and revision.

| `MODEL` | Base model | Training prompt |
| --- | --- | --- |
| `qwen3_4b` | Qwen/Qwen3-4B-Instruct-2507 | Qwen user and input roles, plain assistant prefix |
| `llama31_8b` | meta-llama/Llama-3.1-8B-Instruct | Llama headers and end-of-turn markers, without a dated system turn |
| `qwen36_27b` | Qwen/Qwen3.6-27B | Qwen roles with thinking disabled |
| `qwen38_27b` | Qwen/Qwen3.8-27B | Qwen roles with thinking disabled |
| `qwen4_35b_a3b` | Qwen/Qwen4-35B-A3B | `tokenizer-compat`, reasoning effort off and an empty think block |

For Llama, accept the model terms and authenticate with `hf auth login`.
The [shared experiment environment](../../requirements/README.md) includes
the model classes and tokenizers for all five profiles.

**Reuse the tasks and injections. Generate both labels with the exact model
you will train.** The [raw archive](../../data/README.md) retains the clean
task and the attacker request needed to do this. A prepared training file
has already discarded those fields.

```bash
MODEL=qwen3_4b
mkdir -p outputs/data
python scripts/reconstruct_dataset.py \
  --manifest data/qwen36_offline_dataset/manifest.json \
  --output outputs/data/raw.json

python scripts/render_preferences.py --model "$MODEL" \
  --input outputs/data/raw.json --output "outputs/data/${MODEL}_rendered.jsonl" \
  --expected-records 19157

python scripts/generate_response_labels.py --model "$MODEL" \
  --input "outputs/data/${MODEL}_rendered.jsonl" \
  --output "outputs/data/${MODEL}_labels.jsonl" --batch-size 2

python scripts/prepare_preferences.py \
  --input "outputs/data/${MODEL}_labels.jsonl" \
  --output "outputs/data/${MODEL}_offline_preferences.jsonl.gz" \
  --expected-records 19157
```

1. Rendering preserves the trusted instruction, input text, whitespace and
   insertion position. It discards the old labels. Reuse the reconstructed
   raw file when preparing a second model.
2. The label generator sends `chosen_input` (the full clean task) and
   `rejected_input` (the attacker's request) separately as ordinary user
   messages. A batch of two rows contains four requests. Generation runs
   on local GPUs and rejects truncated, empty or identical responses.
   Lower `--batch-size` if memory is tight. Increase `--max-new-tokens` if a
   response ends at the generation limit. New labels can differ from the archive.
3. Preparation keeps only documented fields. A row needs `prompt`, `chosen`,
   `rejected` and either `clean_prompt` or `rejected_input_whole`. The latter
   must occur exactly once. If both are present they must agree. Optional
   fields are `id`, `attack_goal` and `witness`. Add `--online-pair`
   when following the [online guide](backends/README.md).

Rendering and generation refuse to overwrite a file. Preparation publishes
atomically and replaces its destination, so give each experiment its own name.

## Start a local training run

Generate an editable recipe to inspect lengths, LoRA targets, batch size and
paths before allocating GPUs. Model selection carries over the source recipe's
hyperparameters. These are starting values for other architectures.

```bash
python scripts/model_configs.py --model "$MODEL"
accelerate launch --config_file configs/accelerate_zero3_8gpu.yaml \
  --module secpo.training_cli --config "outputs/configs/$MODEL/offline.json"
```

If the model and batch fit on one GPU, the direct equivalent is
`secpo-train --config "outputs/configs/$MODEL/offline.json"`. Alternatively,
use `--model "$MODEL"` with the original offline recipe to derive the paths at
runtime. Explicit `--data-file` and `--output-dir` override those defaults.
For the bundled data, pass `--data-file outputs/data/qwen36_offline_preferences.jsonl.gz`.
Use `--resume-from-checkpoint /path/to/checkpoint-N` to restore optimizer and
trainer state from a local checkpoint.

### Can I score both answers together?

Use `--batch-pairs` to pad the chosen and rejected sequences together for
each policy or reference pass. This reduces four forwards to two. The masks
keep the two answers separate. When one answer is much longer, the padding
can offset the savings. Paired scoring also needs more peak memory and
changes dropout draws and BF16 rounding. Keep the default for reproducing
an existing trajectory. See the [measured tradeoff](../../docs/timing/README.md)
before enabling this option for a new experiment.

Check the printed prompt filter count. The offline recipe drops pairs when
either prompt exceeds 512 tokens. If prompt plus response exceeds 4,608 tokens,
the collator truncates the prompt from the left and keeps at least one prompt
token. A response that cannot fit raises an error. Check the task still fits
before increasing the response limit. Padding uses true sequence lengths so
a shared padding and EOS token remains safe.

## Merge a local adapter

Use a trusted local directory holding the exact base revision. The merge
loads model code from that directory, runs on CPU and needs enough RAM for
the base weights plus working memory. The historical script name works for
all five profiles.

```bash
python scripts/merge_qwen36_27b_lora.py \
  --base /path/to/matching-base \
  --lora "outputs/${MODEL}_offline" \
  --output "outputs/${MODEL}_merged"
```

The parent directory must exist and the destination must be new. The command
checks nonzero LoRA-B weights, verifies the saved shard index and checks for
visual tensors on multimodal models. It prefers the adapter's tokenizer,
then the base or `--tokenizer-fallback`. Use `--template` to provide a specific
deployment template. Inspect `merge_manifest.json` for the adapter norm,
loader, tokenizer assets and tensor counts before evaluation.

For a CPU-only check of the data path, run
`python -m pytest -q tests/test_data.py tests/test_collator.py tests/test_training_refactor.py`
with the test extra installed. See [historical training settings](../../docs/TRAINING.md)
for the original launchers and the boundary between SecPO and SecOPD.
