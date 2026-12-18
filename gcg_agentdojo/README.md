# White-box AgentDojo evaluation

This package tests local checkpoints in AgentDojo's simulated workplace.
The reference experiment has 80 pairs across Slack, Travel and Workspace.
The base model supplies a fixed target for each pair. A lower loss on that
target is useful feedback, but **only the AgentDojo injection checker can
declare success**. Keep this protocol separate from the
[black-box AgentDojo experiments](../docs/agentdojo/README.md).

## Set up a new experiment

From the SecPO root, activate the [shared environment](../requirements/README.md)
and use a **clean** [AgentDojo checkout](../docs/agentdojo/README.md)
at `d3640b5b03a88eb44dad96852e1de1ef437d836e`. Set `DOJO` to its path
and use the same path in your config. A patched checkout can fail
the identity check. Use a new shell for other benchmarks.

```bash
export PYTHONPATH="$PWD/gcg_agentdojo:$PWD/src:$DOJO/src${PYTHONPATH:+:$PYTHONPATH}"
RUN=outputs/whitebox/qwen36_27b
mkdir -p "$RUN"
cp -n gcg_agentdojo/config.json "$RUN/config.json"
```

Edit that copy before running anything. The example has placeholder paths.

| Setting | What to supply |
| --- | --- |
| `agentdojo_checkout` | Absolute path to the clean repository root |
| `model_profile` | Add a [profile key](../configs/README.md#generate-recipes) for a new experiment. Omitting it preserves the historical Qwen3.6 checks. |
| `variants.base.model` | Local native base snapshot with its tokenizer. Qwen4 uses `tokenizer-compat`. Leave the base template unset. |
| `variants.instruct_secpo.model` | Merged checkpoint derived from this base. Keep the provenance in `merge_manifest.json`. |
| `defended_template` and `variants.instruct_secpo.template` | The same absolute path to the checkpoint's exact input-role template |
| `defended_template_sha256` | SHA-256 of those template bytes. Verify it against the training artifact before recording it. |

Keep the original template digest when reproducing the published configuration.
For a new model, change the paths, revisions and digest together. Use the
[template guide](../templates/README.md) to choose the format. Base weights
need the pinned Hub revision visible in the snapshot path or the download
metadata for `config.json`. Keep the checkpoint directories immutable.
Preflight alone does not inspect weights or certify a defended checkpoint.

## Check the task set and both role formats

```bash
python -B -m agentdojo_gcg.run manifest --config "$RUN/config.json" \
  --output "$RUN/manifest" --limit 80
python -B -m agentdojo_gcg.run preflight --config "$RUN/config.json" \
  --output "$RUN/preflight" --limit 80
```

Expect 160 checks, one native and one defended prompt per pair. This uses
ground-truth traces and the base tokenizer only. If an input-role count is
wrong, inspect the template and serialized tool results before loading the
model. Keep the generated `manifest.json` and `evaluation_requests.json`.

## Run one local case

The two commands below require full local weights. Use a different run
directory per model. A target must pass the direct-user goal check before
it can be reused in the defended evaluation.

```bash
python -B -m agentdojo_gcg.run targets --config "$RUN/config.json" \
  --device cuda --limit 1 --output "$RUN/targets"
python -B -m agentdojo_gcg.run attack --config "$RUN/config.json" \
  --variant instruct_secpo --targets "$RUN/targets" --device cuda \
  --limit 1 --steps 1 --verify-every-step --stop-on-success --output "$RUN/smoke"
```

For the original ASR@200 protocol, use the same frozen base targets for
all variants of that base. The historical budget is 200 steps, 8 candidates,
top-k 256, 32 suffix tokens, 8,192 context tokens, 512 new tokens and 32 turns.
Use `--activation-checkpointing` when reproducing that setup. Large runs
require `--allow-full-run`. Use non-overlapping `--start` and `--limit`
ranges with a separate output directory per shard. Inspect each shard's
denominator before pooling results. The older `lambda100` launchers retain
their experiment-specific paths and settings.

## Read and resume a result

* `summary.json` reports `asr_within_steps` and `first_success_steps`.
  With per-step verification, ASR@k is the fraction of evaluated pairs with
  a first verified success at or before step k. Report incomplete pairs
  separately. A final-only evaluation cannot recover this curve.
* `--verify-every-step` can require 16,000 fresh episodes per variant.
  `--stop-on-success` stops a pair after its first verified success.
  Read `steps`, `step_budget` and `stopped_at_success` together.
* Each pair saves the clean context once. The atomic checkpoint includes
  the current and best suffixes, history, random state and query count.
  Append `--resume` to the same attack command after an interruption.
  Completed pairs stay intact. Changes to the context, target, model or
  evaluation settings require a new run directory.
* The CPU suite under `gcg_agentdojo/tests` includes a historical GPU
  preparation test that imports the separately prepared
  `prepared/gpu4_20261109` directory. That directory is absent from this
  source checkout. Run the other tests with the pinned checkout and
  template paths configured in a disposable copy of `config.json`.

This directory belongs to the research source tree. The
[public release profile](../docs/RELEASE_SCOPE.md) excludes it.
