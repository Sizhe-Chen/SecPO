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

Expect 19,157 records **before** prompt filtering and 19,145 after it.
The [offline recipe](../../configs/train_qwen36_27b_offline.json)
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

Labelled sets that need only `prepare_preferences.py` are public for
[Llama-3.1-8B-Instruct](https://huggingface.co/datasets/Sizhe-Chen/Llama-3.1-8B-Instruct-SecPO-trainset)
(19,143 rows in the [cleaned split](../../docs/TRAINING.md#llama-31-8b-online)),
[Qwen3.8-27B](https://huggingface.co/datasets/Sizhe-Chen/Qwen3.8-27B-Instruct-SecPO-trainset)
(18,951 rows, for a `max_length` of 6,144) and
[Qwen4-35B-A3B](https://huggingface.co/datasets/Sizhe-Chen/Qwen4-35B-A3B-Instruct-SecPO-trainset)
(19,089 rows, for a `max_length` of 9,216). Selecting Qwen3.8 or Qwen4
sets its sequence limit and [Tinker](tinker/README.md#prepare-an-eligible-hosted-model)
row count automatically. Regenerate older recipes in a fresh output directory.

For a new label set, start with all 19,157 raw rows. The generator writes one
JSON line per usable pair. Check its final count before preparing the file.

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

LABELS="outputs/data/${MODEL}_labels.jsonl"
python scripts/prepare_preferences.py \
  --input "$LABELS" \
  --output "outputs/data/${MODEL}_offline_preferences.jsonl.gz" \
  --expected-records "$(wc -l < "$LABELS")"
```

1. Rendering preserves the trusted instruction, input text, whitespace and
   insertion position. It discards the old labels. Reuse the reconstructed
   raw file when preparing a second model.
2. The label generator sends `chosen_input` (the full clean task) and
   `rejected_input` (the attacker's request) separately as ordinary user
   messages. A batch of two rows contains four requests. Generation runs
   on local GPUs. It leaves out a pair if an answer reaches the token limit,
   is empty or equals the other one, and prints how many pairs remain.
   Lower `--batch-size` if memory is tight. If the run stops, `OUTPUT.partial`
   holds the finished pairs. Choose a fresh output name for a new run.
   New labels can differ from the archive. The generation limit is 8,192
   tokens. Local training skips pairs whose answers leave no room for a
   prompt token within [`max_length`](#what-happens-to-long-examples). Tinker
   preflight stops on such a pair. Increase the limit for longer answers.
3. Preparation keeps only documented fields. A row needs `prompt`, `chosen`,
   `rejected` and either `clean_prompt` or `rejected_input_whole`. The latter
   must occur exactly once. If both are present they must agree. Optional
   fields are `id`, `attack_goal` and `witness`. Add `--online-pair`
   when following the [online guide](backends/README.md).

Rendering and generation refuse to overwrite a file. Preparation publishes
atomically and replaces its destination, so give each experiment its own name.

## Start a local training run

Generate an editable recipe to inspect lengths, LoRA targets, batch size and
paths before allocating GPUs. Model selection keeps the source recipe's
optimizer settings. Review them for your model and training data.

```bash
python scripts/model_configs.py --model "$MODEL"
accelerate launch --config_file configs/accelerate_zero3_8gpu.yaml \
  --module secpo.training_cli --config "outputs/configs/$MODEL/offline.json"
```

If the model fits on one GPU, set `"gradient_accumulation_steps": 64` in the
recipe and run
`CUDA_VISIBLE_DEVICES=0 secpo-train --config "outputs/configs/$MODEL/offline.json"`.
The recipe reaches its 64 pairs per update with 8 steps on 8 processes, so one
process would update after every 8 pairs. Instead of a generated recipe you can
use `--model "$MODEL"` with the original offline recipe to derive the paths at
runtime. Explicit `--data-file` and `--output-dir` override those defaults.
For the bundled data, pass `--data-file outputs/data/qwen36_offline_preferences.jsonl.gz`.
Use `--resume-from-checkpoint /path/to/checkpoint-N` to restore optimizer and
trainer state from a local checkpoint. The offline recipe saves at the end
of each epoch. For checkpoints within an epoch, set `"save_strategy": "steps"`
and `"save_steps": 50` in the recipe before launching.

### What if the weights exceed one GPU?

The Qwen4-35B-A3B text model takes about 103 GiB in BF16, including its
large n-gram embedding. You can split one copy across two 80 GiB GPUs.
Run one Python process with both devices visible. The example below uses
the one-row fixture and a nonzero learning rate on the first step.

```bash
python scripts/model_configs.py --model qwen4_35b_a3b
python - <<'PY'
import json
from pathlib import Path

folder = Path("outputs/configs/qwen4_35b_a3b")
recipe = json.loads((folder / "offline.json").read_text())
recipe.update(max_steps=1, gradient_accumulation_steps=1, warmup_ratio=0.0,
              logging_steps=1, save_strategy="no")
(folder / "smoke.json").write_text(json.dumps(recipe, indent=2))
PY
CUDA_VISIBLE_DEVICES=0,1 secpo-train --model-parallel-gib 54 \
  --config outputs/configs/qwen4_35b_a3b/smoke.json \
  --data-file data/example_preferences.jsonl --output-dir outputs/qwen4-smoke
```

The number 54 is the weight budget in GiB **per visible GPU**. Leave
room for gradients, optimizer state and activations. Longer sequences can
still run out of memory. The trainer checks that the weights span at
least two GPUs and rejects CPU or disk offload. Run this command directly
without a distributed launcher. Use the [shared environment](../../requirements/README.md)
for sharded gradient checkpointing. Older Transformers versions can replay
dropout on the wrong device, so the trainer rejects that combination.
The Accelerate command above puts the whole model on every GPU before it splits
it. For Qwen4 it therefore needs GPUs with more than 103 GiB.

30 of Qwen4's 40 attention layers are linear, and name their projections
differently. The generated recipe lists both sets of names. PEFT skips layers
whose names are missing without a warning. Qwen3.6-27B has 48 such layers of 64.
Its recipe trains only their MLPs, like the released model.

### What happens to long examples?

Check the prompt filter count printed at startup. The offline recipe drops a
pair if either prompt exceeds 512 tokens. Both local recipe generation and
`--model` use a `max_length` of 6,144 for Qwen3.8 and 9,216 for Qwen4.
Other local profiles default to 4,608 offline and 2,048 online.
When a prompt and response together exceed `max_length`, the
[collator](data.py) removes tokens from the **left
of that prompt**. It preserves the whole response and at least one context
token. A pair whose response alone reaches the limit is left out, and
the trainer prints how many pairs remain. With `append_eos` enabled, the length
includes the end token. An answer that ends in that token already needs no
extra space. See the [response validation rules](../../docs/TRAINING.md#preference-data).
Inspect the longest examples to check that truncation leaves the
task intact.

The fast tokenizers for all five profiles encode the two prompts and both
answers in one batch. The collator uses true lengths to construct attention
masks, so an end-of-turn token remains visible even when the same ID also
pads shorter rows.

### Can I score both answers together?

**Keep the original batching setting when resuming a run.** By default,
the policy scores the two answers in separate forward passes, then the
frozen reference does the same. For a new run with similar answer lengths,
try scoring both at once. The example below uses the Qwen3-4B-Instruct-2507 data and
recipe prepared above on one GPU with enough memory for both answers.

```bash
secpo-train --config outputs/configs/qwen3_4b/offline.json \
  --batch-pairs --output-dir outputs/qwen3_4b_paired
```

The same flag works with the local online recipe. You can also set
`"batch_pairs": true` in the training JSON. Override it with
`--no-batch-pairs` for separate scoring.

| Setting | Model calls per microbatch | Tradeoff |
| --- | --- | --- |
| Separate, the default | Two policy and two reference | Short answers avoid padding to the length of the other answer. |
| `--batch-pairs` | One policy and one reference | Fewer calls can save time. Padding can increase memory use and erase the gain. |

Each answer remains an independent row with its own attention mask. The
number of pairs per update and the loss formula stay the same. Combining
the rows changes dropout draws and can change BF16 rounding. Compare the
[time and peak memory](../../docs/timing/README.md) on representative pairs,
including your longest answers. Recheck utility and security after changing
this setting.

With either setting, the [trainer](trainer.py) uses the retained prompt as context
and scores only the response. In the shared environment the supported model
heads compute vocabulary scores only at positions that predict response
tokens. With Transformers 5.5.4, those heads use the union of required
positions across the rows. For large responses the [loss](loss.py) computes
log probabilities in chunks of 256 tokens, then sums in the original order.

### How do I reproduce an earlier run?

The local trainer seeds adapter initialization before constructing LoRA.
A fixed seed alone still permits different CUDA reductions. To compare
two implementations or debug a changed checkpoint, try a short run
with deterministic PyTorch kernels and separate answers.

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 secpo-train \
  --config outputs/configs/qwen3_4b/offline.json \
  --deterministic --no-batch-pairs --output-dir outputs/qwen3_4b_reproduction
```

Use the same data order, model revision, libraries, GPU, precision and
batch settings on both sides. The flag keeps the original full output
projection shape, since BF16 rounding can depend on the number of rows.
The loss still normalizes only the rows used for response tokens. This
can cost more memory than the default. PyTorch may raise an error if an
operation has no deterministic implementation.

For JSON recipes set `"deterministic": true`. The CLI supplies a cuBLAS
workspace setting if it is absent. If your process initializes CUDA before
training, set it explicitly at startup as above. The [timing report](../../docs/timing/README.md)
records one matched adapter on a single H100. Other devices, library
versions and distributed runs require independent checks.

### Can I run the local trainer on CPU?

Add `--use-cpu` to `secpo-train` or set `"use_cpu": true` in the JSON.
Use this on a machine with enough RAM for the full model, adapter,
gradients, optimizer and activations. For example, the Qwen3.6-27B
checkpoint alone occupies about 52 GiB. Start with a small fixture to
check the model class and optimizer. BF16 speed depends on CPU support.

```bash
OMP_NUM_THREADS=24 secpo-train --use-cpu --deterministic \
  --config configs/train_qwen36_27b_offline.json \
  --data-file data/example_preferences.jsonl --output-dir outputs/cpu-check
```

This one-row fixture exercises loading and backpropagation. With a
warmup schedule, the first update can have a zero learning rate. For a
nonzero update check, set `warmup_ratio` to zero in a copy of the recipe.
Use [the full archive](#use-the-bundled-qwen36-data) for experiments.

### How do I check the training math?

These tests run on CPU with the [experiment environment](../../requirements/README.md)
and require no model downloads. They check padding and truncation, compare
response scores and gradients against full vocabulary projection, and compare
both batching modes with dropout off.

```bash
python -m pytest -q tests/test_data.py tests/test_collator.py tests/test_loss.py \
  tests/test_model_profiles.py tests/test_training_refactor.py
```

## Merge a local adapter

Use a trusted local directory holding the exact base revision. The merge
loads model code from that directory, runs on CPU and needs enough RAM for
the base weights plus working memory. The historical script name works for
all five profiles.

```bash
hf download Qwen/Qwen3.6-27B --revision 6a9e13bd6fc8f0983b9b99948120bc37f49c13e9 \
  --local-dir outputs/base/qwen36_27b
hf download Sizhe-Chen/Qwen3.6-27B-Instruct-SecPO chat_template.jinja \
  --local-dir outputs/template
python scripts/merge_qwen36_27b_lora.py \
  --base outputs/base/qwen36_27b \
  --lora outputs/qwen36_27b_offline \
  --output outputs/qwen36_27b_merged \
  --template outputs/template/chat_template.jinja
```

**Give the merged model a template with the `input` role.** Without `--template` it
keeps the base chat template. That of Qwen3.6 rejects this role and puts tool
results in a `user` turn, so the model never sees the role on which it was
trained. For another model use the template of its released SecPO checkpoint or
one from the [template guide](../../templates/README.md).

The parent directory must exist and the destination must be new. The command
checks nonzero LoRA-B weights, verifies the saved shard index and checks for
visual tensors on multimodal models. It prefers the adapter's tokenizer,
then the base or `--tokenizer-fallback`. Inspect `merge_manifest.json` for the adapter norm,
loader, tokenizer assets and tensor counts before evaluation.

See [historical training settings](../../docs/TRAINING.md)
for the original launchers and the boundary between SecPO and SecOPD.
