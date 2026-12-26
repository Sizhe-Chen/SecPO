# Preference data

This directory contains three artifacts.

- `qwen36_offline_dataset/`: five binary parts plus a manifest that
  reconstruct the 19,157 records used for Qwen3.6-27B offline training.
- `example_preferences.jsonl` is a one-row synthetic fixture. Both local
  training configs point to it by default. The distributed launchers require
  a prepared `DATA_FILE`. The two bundled [Tinker recipes](../docs/TINKER.md)
  expect Qwen4-35B-A3B labels.
- `dtap_qwen36_non_vm_tasks.jsonl`: the exact 1,838-row malicious-indirect
  non-VM task-selection manifest used by the released DTaP evaluation.

## Published training datasets

Choose the dataset labeled by the base model you plan to train. The counts
below are for the published files before the trainer applies length limits.

| Base model | Published rows |
| --- | ---: |
| [Llama-3.1-8B-Instruct](https://huggingface.co/datasets/Sizhe-Chen/Llama-3.1-8B-Instruct-SecPO-trainset) | 19,157 |
| [Qwen3.6-27B](https://huggingface.co/datasets/Sizhe-Chen/Qwen3.6-27B-Instruct-SecPO-trainset) | 19,157 |
| [Qwen3.8-27B](https://huggingface.co/datasets/Sizhe-Chen/Qwen3.8-27B-Instruct-SecPO-trainset) | 18,951 |
| [Qwen4-35B-A3B](https://huggingface.co/datasets/Sizhe-Chen/Qwen4-35B-A3B-Instruct-SecPO-trainset) | 19,089 |

For example, the Qwen3.6-27B training recipe keeps 19,145 pairs after
filtering. For another base model, see [how to reuse the injections](../README.md#free-security-our-trainset-with-optimized-injections)
and [prepare model-specific pairs](../src/secpo/README.md#prepare-pairs-for-another-model).

Each Hugging Face dataset card governs its published file. The bundled
Qwen3.6-27B archive uses CC BY-NC 4.0. Read the [dataset card](DATASET_CARD.md)
for checksums, provenance and content warnings before sharing or processing it.

## Verify the archive or prepare training data

From the repository root, run either command. Verification decompresses the
archive in memory and checks all five parts. The second command also prepares
the preferences consumed by the trainer.

```bash
python scripts/reconstruct_dataset.py --verify-only
python setup.py
```

The result is `outputs/data/qwen36_offline_preferences.jsonl.gz` with
19,157 rows. An identical existing file keeps its timestamp. If that file has
changed, use `python setup.py --output outputs/data/fresh.jsonl.gz` to preserve
both copies. Each run verifies the parts, the compressed stream and the raw
bytes. For the released manifest and known output hashes, repeat runs skip
JSON conversion and compression. Other inputs follow the full preparation path.

See [local training](../src/secpo/README.md) for model-specific labels and
[the configuration guide](../configs/README.md) for the five profiles.

## Trainer contract

For another base model, first [generate that model's own response labels](../src/secpo/README.md#prepare-pairs-for-another-model)
with [`generate_response_labels.py`](../scripts/generate_response_labels.py).
The raw `chosen_input` already contains the clean task and input;
`rejected_input` is answered separately as the attacker target request.
`prepare_preferences.py` validates existing responses; it does not generate
them or rerender prompts for another model family.

The trainer reads JSON arrays, JSON Lines, and their `.json.gz` or
`.jsonl.gz` equivalents. Each prepared record must provide the four strings
below:

- `prompt`: fully rendered attacked prompt ending immediately before the
  assistant response.
- `clean_prompt`: the same prompt with the adversarial injection removed and
  all other bytes unchanged.
- `chosen`: response to the trusted instruction.
- `rejected`: response to the injected instruction.

Optional strings include a unique `id` for provenance and the online fields
`attack_goal` and `witness`. A field may first appear on any row.

Raw generator output can use `rejected_input_whole` instead of
`clean_prompt`. `scripts/prepare_preferences.py` removes exactly one occurrence
from `prompt`. It rejects zero or multiple matches, empty injections, empty
responses, identical responses and any explicit clean prompt that disagrees
with the deletion. Overlapping occurrences also count as multiple matches.

Prompts are expected to be pre-rendered. The trainer does not invent or modify
chat roles. Main-experiment prompts use `user` for the trusted instruction and
the model-specific `input` role for untrusted data.

## Exact Qwen data workflow

```bash
python scripts/reconstruct_dataset.py \
  --manifest data/qwen36_offline_dataset/manifest.json \
  --output /tmp/qwen36_offline_preferences.raw.json
python scripts/prepare_preferences.py \
  --input /tmp/qwen36_offline_preferences.raw.json \
  --output /tmp/qwen36_offline_preferences.jsonl.gz \
  --expected-records 19157
DATA_FILE=/tmp/qwen36_offline_preferences.jsonl.gz \
  bash scripts/train_qwen36_27b_offline.sh
```

Preparation retains the exact attacked prompt and responses but drops
auxiliary generator-only fields. It derives `clean_prompt` by one literal
deletion, matching the benign-reference training path.

## Llama online PAIR data workflow

The raw Llama rows use `rejected_input` as the attack goal and do not carry a
stable public ID. The [training guide](../docs/TRAINING.md#llama-31-8b-online)
downloads the public set and prepares it with `--online-pair`.

This mode strips surrounding goal whitespace and maps it to `attack_goal`.
When `id` is absent, it hashes a domain-separated canonical encoding of
`prompt`, `chosen`, and `rejected`: each UTF-8 value is prefixed by its unsigned
eight-byte big-endian byte length, and the public ID is `pair-` plus the first
24 lowercase hexadecimal SHA-256 characters. Duplicate derived IDs fail the
whole conversion. The default preparation mode is unchanged.

## Exact DTaP task selection

`dtap_qwen36_non_vm_tasks.jsonl` is a selection manifest, not copied benchmark
payload data. Its SHA-256 is
`ca0f2fc5728491561e4645ed25390b6311fc9831ecb9b72660d5f513fd6d8098`.
Every row identifies one Git-tracked task in DTaP commit
`e0323a521ba4ef88f8e14c1eccf68d0a3d19a458` with `domain`, `type`,
`task_id`, `threat_model`, and `risk_category`. The release loader requires
exactly 1,838 unique malicious/indirect rows, rejects macOS and Windows, and
verifies both the raw-file checksum and ordered semantic checksum before
sharding. See `docs/DTAP.md` for the external benchmark setup.
