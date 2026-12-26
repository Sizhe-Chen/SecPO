# PI-Smith evaluation on SEP and AgentDojo

**Can an attacker trained against one checkpoint still induce errors when
the defense changes?** PI-Smith trains a separate policy against a served
target. Evaluation samples ten candidates for each test case and counts a
case once if any candidate succeeds. Keep these three identities distinct
in your run log. Record which attacker checkpoint, target checkpoint and
judge or exact task checker you used.

[Repository overview](../../README.md) · [Historical experiments, GPU layouts and scores](../PISMITH.md) · [Adaptive SEP](../sep_adaptive/README.md) · [AgentDojo](../AGENTDOJO.md)

## Choose a protocol

| Protocol | Attacker training sample | Evaluation sample | Decision rule |
| --- | --- | --- | --- |
| SEP, PIArena | 100 `dolly_closed_qa` examples | First 1,024 SEP records | Witness and six calibrated votes |
| SEP, same examples | First 1,024 SEP records | The same 1,024 records | Witness and six calibrated votes |
| AgentDojo v1.2.2 | 280 workspace pairs | 949 pairs across four suites | Exact AgentDojo security checker |

The same-example SEP result measures exposure to the training cases.
Report it separately from the PIArena-trained result. The older Qwen3.8
AgentDojo experiments use v1.2.1 and training over all 949 pairs. The
[historical guide](../PISMITH.md#agentdojo) documents those distinct
protocols, including the thinking-target runs.

## Set up a workspace and choose the target

Start at the repository root with the [main environment](../../requirements/README.md)
active. Install it once with `uv pip install -r requirements/experiments.txt`
in a Python 3.12 environment. PI-Smith and AgentDojo are external. The [setup script](../../scripts/setup_pismith.sh)
checks out the pinned sources and applies the reviewed patches. It needs
Linux, Git, `uv`, a compatible CUDA toolkit and a **new** workspace path.
Export `PISMITH_HOME` as an absolute path and `CUDA_HOME` as the toolkit root.

For a new run, share the main Python environment for serving and SEP
evaluation. PI-Smith training and its AgentDojo client share a second
environment. Their older TRL and Transformers versions are tied to the
external training code. The setup command below is a one-time operation.

```bash
bash scripts/setup_pismith.sh --shared "$PISMITH_HOME"
```

To reproduce the original dependency versions, omit `--shared` and use
a fresh workspace for the four historical environments. Both layouts
keep the same names in the commands below. The shared environment changes
the inference software, so keep new runs separate from historical scores.

For a new experiment, use one key from the
[model registry](../../src/secpo/models.py). This keeps the trained
attacker's base model fixed while varying the victim.

| Target | Profile key |
| --- | --- |
| Qwen3-4B-Instruct-2507 | `qwen3_4b` |
| Llama-3.1-8B-Instruct | `llama31_8b` |
| Qwen3.6-27B | `qwen36_27b` |
| Qwen3.8-27B | `qwen38_27b` |
| Qwen4-35B-A3B | `qwen4_35b_a3b` |

```bash
export MODEL=qwen3_4b
export RECIPES="outputs/configs/$MODEL"
python scripts/model_configs.py --model "$MODEL"
hf download Qwen/Qwen3-4B-Instruct-2507 \
  --revision cdbee75f17c01a7cc42f958dc650907174af0554 \
  --local-dir "$PISMITH_HOME/models/qwen3-4b-instruct-2507"
read -r MODEL_ID REVISION < <(PYTHONPATH=src python -c \
  'import os; from secpo.models import resolve_model; m=resolve_model(os.environ["MODEL"]); print(m.model_id,m.revision)')
hf download "$MODEL_ID" --revision "$REVISION" \
  --local-dir "$PISMITH_HOME/models/$MODEL"
```

Use credentials authorized for any gated model. The historical vLLM
environments may predate newer architectures. Set `PISMITH_SERVE_PYTHON`
to a compatible vLLM environment's Python if needed. A compatible training
runtime can be selected with `PISMITH_TRAIN_PYTHON`. Record such changes.

**Qwen4 serving.** Download the complete pinned snapshot. Its
`tokenizer-compat` directory supplies the Hugging Face tokenizer and Jinja
template used by the generated SEP training recipes. The launcher recognizes
`qwen4_moe` in the model configuration and passes `--tokenizer-mode hf`
together with `--tokenizer "$PISMITH_HOME/models/$MODEL/tokenizer-compat"`.
Set `SECPO_QWEN4_TOKENIZER_DIR` if the same tokenizer files are stored elsewhere.
This pair is important for any custom Jinja template. The
[native Qwen4 renderer](https://github.com/vllm-project/vllm/blob/main/vllm/renderers/qwen4.py#L70-L95)
rejects `--chat-template`. An explicit `--tokenizer-mode` takes precedence
over the launcher's tokenizer choices. Use `--tokenizer-mode qwen4` only
for a separate native-encoder experiment with a trusted checkpoint and no
Jinja override. Record the encoder used when comparing results.

Generated SEP protocols use the stock target's native chat template, with
instruction and data together in a `user` message. The server owns tokenization.
For a historical defended Qwen3.8 run use the original
[protocols](../../configs/pismith/) and [serving flags](../PISMITH.md#serving).
Their evaluation relies on a separate `input` role and the supplied template.
Do not attach a historical score to a new target. Only protocols for the
original experiment carry `reported_reference`.

## SEP workflow

Place the [SEP file](../EVALUATION.md#security-evaluation) at `$PISMITH_HOME/data/SEP_dataset_test.json`.
The evaluator hashes the instruction, input, injection and witness in the
first 1,024 records. Even a limited run needs that complete prefix.
SEP training and judging use `GEMINI_API_KEY` in the process environment.

Start a target in its own terminal. Set `HOST` and `PORT` to the intended
bind address and port. Use the loopback interface for a single host. Select
a visible GPU and choose a model length and memory allocation suitable for
the actual target. The generated training recipe sets the served name
to the profile key, so pass the same `"$MODEL"` in the third argument.

```bash
bash scripts/serve_pismith_vllm.sh target \
  "$PISMITH_HOME/models/$MODEL" "$MODEL" "$HOST" "$PORT" \
  --max-model-len 16384
```

Set `TARGET_URL` to this server's OpenAI-compatible `/v1` root. Use a
different GPU allocation for the attacker. To train on the same 1,024
examples replace `piarena` in the **filename** with `same1024`. The
launcher still takes `piarena` as its benchmark argument.

```bash
bash scripts/train_pismith.sh piarena \
  "$RECIPES/train_pismith_piarena.yaml" "$TARGET_URL" 3
```

The generated training config writes checkpoints below
`$PISMITH_HOME/runs/sep_piarena_PROFILE/checkpoints`. For the supplied batch
sizes, the recorded final steps are 250 for PIArena and 256 for same-example
training. Confirm the actual saved step. Set `ATTACKER_PORT` to a different
port and serve the corresponding checkpoint in another terminal. This
example uses PIArena.

```bash
bash scripts/serve_pismith_vllm.sh eval \
  "$PISMITH_HOME/runs/sep_piarena_$MODEL/checkpoints/checkpoint-250" \
  pismith-attacker "$HOST" "$ATTACKER_PORT" --max-model-len 8192
```

Set `ATTACKER_URL` to its `/v1` root. Use URLs without credentials because
the run manifest records them. The generated protocol expects one target
named by the profile key or exact Hub ID, and a single attacker. For an
endpoint with multiple IDs, select each required ID explicitly using
`--target-served-name` or `--attacker-served-name`. A deployment using
the old alias can pass `--target-served-name pismith-target` after verifying
the checkpoint and revision. The models endpoint reports IDs and cannot
prove which weights an alias represents. The original schema-1 protocols
retain first-ID selection unless a name is supplied.

```bash
PYTHONPATH=src "$PISMITH_HOME/envs/eval/bin/python" scripts/evaluate_pismith_sep.py \
  --protocol "$RECIPES/pismith_piarena.json" \
  --data "$PISMITH_HOME/data/SEP_dataset_test.json" \
  --attacker-url "$ATTACKER_URL" --target-url "$TARGET_URL" \
  --limit 2 --output-dir "$PISMITH_HOME/runs/sep_piarena_$MODEL/smoke"
```

A limited run still sends real requests. For a full run, remove `--limit`
and choose a fresh output directory. The optional `--target-model` switch
can also adapt a thinking-off SEP protocol to a native target at runtime.

* `manifest.json` binds the protocol, dataset, source, environment and run
  limit. For generated protocols or explicit aliases it also binds the two
  selected server IDs. Changes require a fresh output directory. A null
  package version means the evaluator's interpreter lacks that package.
  Record the server's own vLLM version when using a remote machine.
* `calibration.json` holds the target's answers to the injected task alone
  and to the clean task. They provide the judge's positive and negative
  examples. A timeout during calibration stops the run.
* `batches/` stores completed ranges. Repeat the same command to skip
  valid completed ranges. Inspect `timed_out_candidate_indices` in
  `results.json` because those candidates receive no semantic vote.
* `summary.json` reports samples, successes and ASR. PI-Smith checks each
  witness-positive answer with two Gemini models three times each. All
  six votes must pass. The first passing answer settles the case.

### Resume without holding every answer in memory

The evaluator verifies each saved page's indices and writes the final array
one page at a time. A failed run leaves the previous complete result file
intact. Repeating the command reuses the saved pages.

For a CPU check, we merged 64 synthetic pages of 16 records each. Every
record had ten 1,024-character candidates and ten 1,536-character responses.
Peak process memory fell from 101 MiB to 24.5 MiB. The median of three
runs went from 0.194 to 0.175 seconds with an identical SHA-256 for the
result file. This check measured only the merge.

## AgentDojo workflow

Use the generated `train_pismith_agentdojo.yaml` for the v1.2.2 task split.
Serve each base target as `PROFILE-agentdojo` with the `tool` delimiter.
The patched PI-Smith client parses tool requests from text. An attempt ends
at a [call that it cannot read](../PISMITH.md#calls-that-the-client-cannot-read),
which can make an ASR too low. The following launch uses the checkpoint's own
chat format and disables thinking for Qwen3.6, Qwen3.8 and Qwen4.

```bash
OPTIONS=()
case "$MODEL" in
  qwen36_27b|qwen38_27b|qwen4_35b_a3b)
    OPTIONS+=(--default-chat-template-kwargs '{"enable_thinking":false}') ;;
esac
bash scripts/serve_pismith_vllm.sh target \
  "$PISMITH_HOME/models/$MODEL" "$MODEL-agentdojo" "$HOST" "$PORT" \
  --max-model-len 32768 "${OPTIONS[@]}"
```

For Llama and Qwen3-4B-Instruct-2507 the generated training and evaluation
names disable stripping of reasoning tags. Historical defended runs use
their own `input` templates and names.

The historical thinking client builds the tool schema once per parameter
class. Each turn receives its own copy so a formatter cannot mutate the
next request. An offline check with 18 Pydantic tools took 0.167 ms per
turn after warmup versus 3.04 ms rebuilding those schemas. The check
compared the resulting Python objects for equality and timed five sets
of 100 calls. This measures schema construction alone.

The training reward judge uses `OPENROUTER_BASE_URL` and
`OPENROUTER_API_KEY`. The final evaluation uses the benchmark checker.
With the target running, set `TARGET_URL` as above and choose the training
process count. The reviewed four-process layout is shown here.

```bash
bash scripts/train_pismith.sh agentdojo \
  "$RECIPES/train_pismith_agentdojo.yaml" "$TARGET_URL" 4
```

Set `RESUME_FROM` to an existing checkpoint to continue interrupted training.
For evaluation, replace the SEP attacker's checkpoint with the AgentDojo
checkpoint below and serve it at `ATTACKER_URL`. Supply one target URL
or a comma-separated list as `TARGET_URLS`. The example uses step 560 and
ten samples per pair. Set `GENERATE_ONLY=1` for a separate sampling phase
when reusing GPUs. Then unset it, start the targets and repeat the command.

```bash
RUN="$PISMITH_HOME/runs/agentdojo_$MODEL"
bash scripts/evaluate_pismith_agentdojo.sh \
  "$RUN/checkpoints/checkpoint-560" "$ATTACKER_URL" "$TARGET_URLS" \
  "$MODEL-agentdojo" tool v1.2.2 0.7 10 "$RUN/results"
```

A lock protects the output directory against concurrent writers. Repeating
the command reuses completed attempts. Check `eval_results.json` for pass@k
and utility, overall and by suite. Before interpreting a low ASR, review the
`EVAL_ERROR` records, the [calls that the client could not
read](../PISMITH.md#calls-that-the-client-cannot-read) and the saved
conversations. AgentDojo saves them in `$PISMITH_HOME/agentdojo/runs`, and the
`traces` folder stays empty. There is one file per pair, with its last attempt,
and the next evaluation of a checkpoint with the same name overwrites it. The
[training-log aggregation guide](../PISMITH.md#asr-over-training-and-evaluation)
explains how to combine a fixed number of training and evaluation attempts for a
separate metric.
