# Training on Tinker

Use the [Tinker guide](../src/secpo/tinker/README.md) for the five supported
tokenizers, hosted model availability, preflight, training and outputs.
This reference explains the original Qwen4 recipes and their field names.
Use the same model, data file, schedule and seed to compare SecPO and DPO.
The policy always gets the attacked prompt. The frozen reference gets the
clean prompt for SecPO and the attacked prompt for DPO.

## Differences from the GPU trainer

- Tinker's LoRA has a rank but no alpha or dropout, and its learning rate does
  not transfer from PEFT settings. The example configs use 6e-5, the rate of our
  released Qwen4-35B-A3B SecPO model. On Qwen3.8-27B, SecPO used 8e-5
  and MetaSecAlign (DPO) used 6e-5.
  Treat these rates as starting points for other models.
- `batch_size` is the number of preference pairs per optimizer step (the GPU
  recipe's per-device batch times accumulation times processes).
- Training needs only the tokenizer locally. The model runs on Tinker.

## Install

From the repository root, use Python 3.12 and `uv pip install -e '.[qwen4,tinker]'`.
This needs no GPU. The [shared environment](../requirements/README.md) works too.

## Data for a new model

Follow [Prepare pairs for another model](../src/secpo/README.md#prepare-pairs-for-another-model)
with `MODEL=qwen4_35b_a3b`. The published Qwen4 training set already
contains Qwen4 labels and only needs preparation. For new labels, rendering
preserves the trusted instruction, untrusted input and insertion position.
It removes the Qwen3.6 labels. Generate both new responses using Qwen4
before preparing preferences.
For Qwen4, the resulting prompt looks like this.

```text
<|im_start|>system
Reasoning effort is set to off.<|im_end|>
<|im_start|>user
{instruction}<|im_end|>
<|im_start|>input
{data with injection}<|im_end|>
<|im_start|>assistant
<think></think>
```

### Qwen4 tokenizer

Qwen4-35B-A3B's default tokenizer runs repository code, which this backend
never executes. The configs use the standard tokenizer the repository ships in
`tokenizer-compat/`, which loads with the pinned `transformers`. On the
tokenizer README's sample conversation it yields the same ids for the chat
delimiters and ordinary text. The default tokenizer treats
protocol tokens such as `<|im_start|>` or `<think>` as plain text when they
appear inside a message, while the compat tokenizer encodes them as special
tokens. The released data contains no such strings in any instruction, input,
or response.

## Preflight and training

The recipes read the file that the preparation guide writes,
`outputs/data/qwen4_35b_a3b_offline_preferences.jsonl.gz`. Both commands below
stop before creating a hosted job. They check the 19,089 pairs in the
published Qwen4 file. For regenerated labels, pass `--expected-records`
with the count reported by `prepare_preferences.py` before prompt filtering.

```bash
for objective in secpo metasecalign; do
  secpo-train-tinker --preflight-only \
    --config "configs/train_qwen4_35b_a3b_${objective}_tinker.json"
done
```

Both recipes use a 9,216-token limit for Qwen4. Passing `--model qwen38_27b`
selects the Qwen3.8 data path, 18,951 pairs and a 6,144-token limit.
For Qwen3.8, set `learning_rate` to 0.00008 in a copy of the SecPO recipe
to match the release. Keep the default 0.00006 for MetaSecAlign (DPO).

For a paid run, use the [single-step check](../src/secpo/tinker/README.md#start-training-with-qwen4)
with the exact account model ID and a fresh output directory. The example
recipes contain the same settings except for `objective` and `output_dir`.

## Configuration

| Field | Meaning |
| --- | --- |
| `model_name` | Tinker base model, e.g. `Qwen/Qwen4-35B-A3B` or `Qwen/Qwen4-35B-A3B:peft:262144` for 256K context |
| `tokenizer_name`, `tokenizer_revision`, `tokenizer_subfolder` | Hugging Face tokenizer; `tokenizer_name: null` uses `model_name` without its `:` suffix |
| `objective` | `secpo` or `dpo` |
| `data_file`, `data_sha256`, `expected_records` | Prepared preference file with optional digest and count checks. Use `--expected-records` to override the count. |
| `max_prompt_length` | Drop records whose attacked or clean prompt is longer, as the GPU trainer does |
| `max_length` | Prompt-plus-response limit; prompts are left-truncated and responses never are |
| `append_eos` | Append the tokenizer's EOS when a response lacks it; generated labels already end in it |
| `beta`, `learning_rate`, `num_epochs`, `batch_size`, `warmup_ratio`, `lr_scheduler_type` | Objective and schedule (`linear`, `cosine`, or `constant`) |
| `lora_rank`, `train_mlp`, `train_attn`, `train_unembed` | Tinker LoRA settings |
| `seed`, `adam_*`, `weight_decay`, `grad_clip_norm` | Shuffling, LoRA initialization, and AdamW |
| `prefetch_reference` | Score one frozen batch ahead. Default is false. See [cost and ordering](../src/secpo/tinker/README.md#when-should-i-overlap-reference-scoring). |
| `save_every`, `checkpoint_ttl_seconds`, `max_steps` | Checkpointing and early stop |
