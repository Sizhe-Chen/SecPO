# Command-line entry points

Run these commands from the repository root after [installation](../requirements/README.md).
The examples below work without starting a training job or contacting a model.

```bash
python scripts/model_configs.py --model llama31_8b
python scripts/recompute_main_table_cells.py
python scripts/prepare_preferences.py --help
python scripts/evaluate_sep_static.py --help
```

## Prepare and train

| Workflow | Entry points and instructions |
| --- | --- |
| Prepare the bundled archive | `python setup.py` runs `reconstruct_dataset.py` and `prepare_preferences.py`. See [data verification](../data/README.md). |
| Prepare another model | `render_preferences.py` and `generate_response_labels.py`. Follow the [labeling steps](../src/secpo/README.md#prepare-pairs-for-another-model) before training. |
| Local training and merge | Use the [training guide](../src/secpo/README.md). `train_qwen36_27b_offline.sh` and `train_llama31_8b_online.sh` preserve the original experiments. `merge_qwen36_27b_lora.py` accepts model profiles. `fix_qwen36_secpo_visual_keys.py` is a legacy repair tool. |
| Online PAIR | [Worker guide](../src/secpo/backends/README.md) for `serve_llama31_current_policy_pair.py`, the request queue and batch processing |
| Hosted training | [Tinker commands](../src/secpo/tinker/README.md) for prepared SecPO and DPO pairs |

## Evaluate and verify

The [evaluation guide](../src/secpo/evaluation/README.md) links each
`evaluate_*.py` command to its inputs, server, scoring rules and result
files. The [PI-Smith scripts](../docs/pismith/README.md) install and run a
pinned external project in a separate workspace. Check a server's dry run
before allocating devices. Limit concurrency to fit the service quota.
`generate_sep_reference.py` makes the [SEP files](../docs/EVALUATION.md#security-evaluation) that
the SEP attacks and SEP Utility read.

Use [runtime measurements](../docs/timing/README.md) to compare two
checkouts with `measure_runtime.py`.

## Check a release

Run these checks at the root of a fresh checkout, before creating a virtual
environment or any output directories inside it. Use Python 3 and install
[ripgrep](https://github.com/BurntSushi/ripgrep) for the shell audit.

```bash
python3 scripts/validate_release_manifest.py
bash scripts/audit_public_release.sh
```

The first command checks the files against `release_manifest.json`. The
second reruns that check, verifies the bundled dataset and looks for
generated files, credentials and private paths.
