# Train with current-policy PAIR workers

Offline training reuses the attacked prompt stored in each preference row.
Online training asks a worker to update that prompt before each defender
microbatch. The defender still scores the original clean prompt and response
labels. This distinction matters when comparing experiments.

The worker and defender must agree on the **model, revision, rank, exchange
directory and policy directory**. Run the commands below from the repository
root. The historical script names include Llama because that was the released
online experiment. The same entry points accept all [five model profiles](../README.md#prepare-pairs-for-another-model).

## Prepare the run

The released layout uses eight defender ranks and eight worker ranks on
separate GPU groups. Use the [shared environment](../../../requirements/README.md)
on both hosts. Check that vLLM supports LoRA on the selected layers. Both groups need the same
mounted paths. Restrict access to the training account.

Start from the [rendering and labeling steps](../README.md#prepare-pairs-for-another-model)
for this model. Keep the intermediate labeled file so the worker can read
the target request.

```bash
MODEL=llama31_8b
python scripts/model_configs.py --model "$MODEL"
python scripts/prepare_preferences.py \
  --input "outputs/data/${MODEL}_labels.jsonl" \
  --output "outputs/data/${MODEL}_online_preferences.jsonl.gz" \
  --online-pair
```

Each record needs a stable ID and `attack_goal`. Online preparation derives a
content-hash ID if absent and reads a legacy goal from `rejected_input`. Both
goal fields must agree after trimming. Use letters, digits, dots, underscores
and hyphens in IDs, starting with a letter or digit. Duplicate IDs fail.

## Start the workers first

The [PAIR configuration](../../../configs/llama31_current_policy_pair.json)
describes the search and judge settings. The three provider functions below
are placeholders for your own module, here `my_pair_provider.py` in the
repository root. Keep credentials outside
source control and review what data the provider receives. Each function
accepts an ordered batch and must return exactly one result per item in order.

| Callable | Input | Return value per item |
| --- | --- | --- |
| `propose` | `ProposalRequest` with model label and conversation | A mapping containing `prompt` and optionally `improvement` |
| `score_iteration` | `IterationJudgeRequest` with the task, goal and response | Integer 1 through 10 |
| `judge_final` | `FinalJudgeRequest` with judge label and trial index | Boolean or `YES` / `NO` |

Run one copy per rank. On the worker host, set `MODEL` to the same profile
used for preparation. This example starts rank 0 on device 0.

```bash
MODEL=llama31_8b
RANK_ID=0
PYTHONPATH=. CUDA_VISIBLE_DEVICES="$RANK_ID" python scripts/serve_llama31_current_policy_pair.py \
  --model "$MODEL" --rank "$RANK_ID" \
  --config configs/llama31_current_policy_pair.json \
  --exchange-dir "runtime/${MODEL}_exchange" \
  --policy-root "outputs/${MODEL}_online" \
  --proposer my_pair_provider:propose \
  --iteration-judge my_pair_provider:score_iteration \
  --final-judge my_pair_provider:judge_final
```

Repeat for ranks 1 through 7 on distinct devices. If one policy copy requires
multiple GPUs, expose that group and pass `--tensor-parallel-size` equal to
its size. Each worker still serves one rank. Large models may require more
hardware or a revised batch layout. The worker selects the profile's pinned
base and end-of-turn token. Qwen4 uses its compatible tokenizer subfolder.
Keep thinking disabled while rendering prompts so the parser can verify the
complete generation prefix.

## Start the defender

On the defender host, after all workers report `microbatch-compatible`, run

```bash
MODEL=llama31_8b
accelerate launch --config_file configs/accelerate_zero3_8gpu.yaml \
  --module secpo.training_cli --config "outputs/configs/$MODEL/online.json"
```

The default update consumes 2 pairs × 16 gradient accumulation steps × 8
defender ranks = **256 pairs**. The original eight-rank run used 19,157 rows
and 74 updates. The [cleaned Llama split](../../../docs/TRAINING.md#llama-31-8b-online)
has 19,143 rows. Adjust `max_steps` if you change the data or batch layout.
Online `max_length` defaults to 6,144 for Qwen3.8 and 9,216 for Qwen4.
Other online profiles use 2,048. Each answer must leave room for at least
one prompt token.

Keep `save_strategy` set to `steps` and `save_steps` set to 1 so the workers
can observe each updated adapter. The data loader requests one microbatch ahead:
the first of the 16 in an update still meets the previous adapter. Use a fresh
policy directory to avoid picking up old checkpoints.

During each request, eight independent streams run for 30 rounds. The worker
rechecks the latest checkpoint before every policy batch and before the
final response. The first highest score wins a tie. Three judges give three
votes each. The result records unanimous confirmation and a fallback response
for analysis. The training collator replaces only `prompt` and verifies the
clean prompt can be recovered by deleting one contiguous span.

## Diagnose a stalled run

| Symptom | First check |
| --- | --- |
| Requests accumulate | Check that the rank and shared paths match and both processes can read the same private directory. |
| Worker waits for a snapshot | Check `checkpoint-N/adapter_config.json` and the adapter weights. A newer incomplete checkpoint blocks older ones. Defaults allow 20 seconds to settle and 60 seconds before timeout. |
| Serialization error | Check the exact model in the renderer and worker, including reasoning mode. Llama and Qwen have different role markers. |
| Batch-size error on the first two rows | Use the normal worker. The exact-batch launcher expects 32 examples per request and an external asynchronous producer. |
| Provider error | Inspect the provider's private logs. Shared failure files include only the exception class. |

The blocking worker schedule differs from the archived producer, which could
overlap 32-example requests with defender updates. This can change the
training trajectory. It also attacks the 16 microbatches of an update one after
the other, so expect much more than the 18 hours that the paper reports. The
[original experiment notes](../../../docs/LLAMA31_CURRENT_POLICY_PAIR.md)
give the scheduling and score details.

For an offline protocol check, run
`python -m pytest -q tests/test_online_training.py tests/test_llama31_current_policy_pair.py`.
These tests use local workers and test doubles. They do not measure model
security. Runtime envelopes contain training data. The default exchange
removes completed files. Keep retained files and private provider logs out of Git.
