# Choose a model and a recipe

These recipes include both experiment settings and examples. The two local
training configs point to a [one-row fixture](../data/README.md). Supply the
full preference file for training. The generated Qwen3.8 and Qwen4 recipes
use 6,144 and 9,216 tokens respectively. Their [Tinker recipes](../docs/TINKER.md)
expect 18,951 and 19,089 published pairs respectively. See the
[reproduction notes](../REPRODUCIBILITY.md) for differences from earlier runs.

For a new model, generate a separate copy in `outputs/configs`.
SecPO uses the same [model registry](../src/secpo/models.py)
to select the base model revision in the local trainer, the tokenizer revision
on Tinker and the target revision in evaluation.

## Pick an environment

Start with the [shared Python 3.12 environment](../requirements/README.md).
It includes every model class, DeepSpeed, Tinker and vLLM. Switch recipes
in the same shell. For config generation alone, install PyYAML and set
`PYTHONPATH=src`. The [installation guide](../requirements/README.md#other-machines-and-paper-reproduction)
also explains when to use the original requirements.

As of December 18, 2026, [Tinker's model catalog](https://tinker-docs.thinkingmachines.ai/tinker/models/models_and_pricing/)
lists Qwen3.8-27B and Qwen4-35B-A3B for training. Qwen3-4B-Instruct-2507,
Llama-3.1-8B-Instruct and Qwen3.6-27B are retired on the hosted service.
All five support the local trainer and local Tinker preflight. A live job
checks provider capabilities before training and never switches base models.

## Generate recipes

```bash
MODEL=qwen3_4b
python scripts/model_configs.py --model "$MODEL"
ls "outputs/configs/$MODEL"
```

| Key | Exact Hub ID | Tokenization |
| --- | --- | --- |
| `qwen3_4b` | [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) | Text-only Instruct with a plain assistant header |
| `llama31_8b` | [meta-llama/Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) | Llama headers and end-of-turn markers. Requires base model access |
| `qwen36_27b` | [Qwen/Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B) | Qwen3.5 architecture with thinking disabled |
| `qwen38_27b` | [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | Its own tokenizer and revision, also Qwen3.5 architecture |
| `qwen4_35b_a3b` | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) | MoE model, `tokenizer-compat` subfolder, reasoning off |

These five profiles select base models for training and evaluation.
The [released checkpoints](../README.md#released-checkpoints) include
Meta-SecAlign weights for both Qwen3-4B-Instruct-2507 and Llama-3.3-70B-Instruct.
The latter is a checkpoint release only. It has no built-in training profile.

The key, full Hub ID or model basename works with `--model`. Case and
separators are normalized. A misspelling fails explicitly. Run
`python scripts/model_configs.py` for all 80 files. Repeating the command
preserves identical files. To avoid overwriting your edits, the generator
refuses a different existing file. Use `--output outputs/experiment-2` for
a fresh directory. The paths inside the recipes remain relative to the
repository root or PI-Smith workspace, as described below.

## Which file should I use?

| Generated files per model | How to use them |
| --- | --- |
| `offline.json` and `online.json` | [Local trainer](../src/secpo/README.md). The online recipe also needs [PAIR workers](../src/secpo/backends/README.md). |
| `tinker_secpo.json` and `tinker_dpo.json` | [Tinker](../src/secpo/tinker/README.md). Use `--preflight-only` before a hosted job. Confirm account access to the exact base and context length. |
| `agentdojo.json` and `agentdojo_search.json` | [AgentDojo](../docs/agentdojo/README.md). The latter includes the adaptive proposal and judgment provider settings. |
| `agentdyn.json` and `agentdyn_input.json` | [AgentDyn](../docs/agentdyn/README.md). Choose native tool returns or the defended input-role format. |
| `dtap.json` | [DTaP](../docs/dtap/README.md). Its adapter and manifest names include Qwen3.6 for compatibility. The selected model is in `model`. |
| `sep_adaptive.json` | [Genetic, PAIR and TAP](../docs/sep_adaptive/README.md). Point your own backend at the same target. |
| `utility.json` | [Academic utility](../docs/utility/README.md) with four lm-eval tasks. |
| `pismith_same1024.json` and `pismith_piarena.json` | [PI-Smith SEP](../docs/pismith/README.md). These select a new native target without copying any historical scores. |
| `train_pismith_agentdojo.yaml`, `train_pismith_same1024.yaml` and `train_pismith_piarena.yaml` | PI-Smith training from its own workspace. These change the target and retain the original Qwen3 attacker. |

[Static SEP](../docs/sep_static/README.md) takes `--model-family` directly.
For Basic Adaptive on a new model you must supply verified delimiter strings.
[AlpacaEval2 and SEP Utility](../docs/utility/README.md#alpacaeval2-and-sep-utility)
take model outputs, so the comparison files stay fixed across models.
[White-box GCG](../gcg_agentdojo/README.md) needs local checkpoint and
template paths in its own configuration.

## Before spending compute

1. Prepare [matching labels](../src/secpo/README.md#prepare-pairs-for-another-model).
   The generator creates no data. `python setup.py` writes the bundled
   Qwen3.6 file. For that model, point `--data-file` at
   `outputs/data/qwen36_offline_preferences.jsonl.gz` when using a generated
   recipe. New profiles use the key in their default filename.
2. Set the actual model path or Hub ID and revision when evaluating your
   own checkpoint. Generated configs start with **base weights**. A template
   that adds an `input` role cannot substitute for defensive fine-tuning.
3. Inspect lengths, LoRA targets, batch size and output directories.
   Begin with a small preflight. Treat service availability, rate limits,
   GPU memory and access to gated assets as separate requirements.
4. Use a fresh output directory for a different model, revision or protocol.
   Keep the exact recipe, template, model revision and data checksum with
   the run. Reusing another model's judge decisions can invalidate the score.
