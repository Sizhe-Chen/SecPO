# Command-line entry points

Run these commands from the repository root after [installation](../configs/README.md).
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
| Local training and merge | Use the [training guide](../src/secpo/README.md). The two historical `train_*.sh` launchers preserve original experiments. `merge_qwen36_27b_lora.py` accepts model profiles. `fix_qwen36_secpo_visual_keys.py` is a legacy repair tool. |
| Online PAIR | [Worker guide](../src/secpo/backends/README.md) for `serve_llama31_current_policy_pair.py`, the request queue and batch processing |
| Hosted training | [Tinker commands](../src/secpo/tinker/README.md) for prepared SecPO and DPO pairs |

## Evaluate and verify

The [evaluation guide](../src/secpo/evaluation/README.md) links each
`evaluate_*.py` command to its inputs, server, scoring rules and result
files. The [PI-Smith scripts](../docs/pismith/README.md) install and run a
pinned external project in a separate workspace. Check a server's dry run
before allocating devices. Limit concurrency to fit the service quota.

Use [runtime measurements](../docs/timing/README.md) to compare two
checkouts with `measure_runtime.py`. [Release checks](../docs/RELEASE_SCOPE.md)
apply to a clean export containing only allowed files. The manifest,
dataset and public-release checks leave the original checkout intact.
