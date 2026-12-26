# Measuring runtime

**How much faster did the whole job finish?** Training a Qwen3-4B-Instruct-2507
adapter on 16 pairs, merging it and evaluating all 198 GPQA Diamond
questions took 403.5 seconds originally and 374.9 seconds in the refactor.
The adapter weights, merged model shards and evaluation samples matched
byte for byte. This was a short training job and a full evaluation.

## Where did those six minutes go?

| Stage | Original | Refactor |
| --- | ---: | ---: |
| Load Qwen3-4B, train two updates, save the adapter | 26.25 s | 25.31 s |
| Merge on CPU with the same merge utility | 26.96 s | 26.16 s |
| Load the merged model and run GPQA Diamond | 350.26 s | 323.40 s |
| **Sum of timed stages** | **403.47 s** | **374.86 s** |

That is **1.08×** in a single comparison on a shared H100. Generation
accounts for nearly all the difference. The base model without training
took 280.09 and 282.76 seconds on the same task, so small timing changes
can go either way. Even reducing training and merging to zero seconds
would leave 350 seconds of evaluation in the original run.

We used [deterministic kernels](../../src/secpo/README.md#how-do-i-reproduce-an-earlier-run)
and separate answers. On the original checkout we set the seed to 42 and
enabled PyTorch deterministic algorithms before training. On the new CLI
we used `--deterministic`. Both used `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
We trained in the original environment for compatibility and used the
shared environment for both merges and [evaluations](../utility/README.md).
The original launcher required supplying the merged path directly to
lm-eval. The new launcher accepts `--merged-path` and verifies the base
revision. Timings exclude downloading weights, generating labels, waiting
for the GPU and launching Python for training and evaluation.

Both runs scored 20/198 on flexible extraction and 0/198 on strict match
with the harness's 256-token limit. These numbers test equivalence under
one decoding budget. They do not estimate general model quality.

| Artifact | SHA-256 for both runs |
| --- | --- |
| `adapter_model.safetensors` | `1b896d4145efda5feede9db14d1d3998673b85459b7234fd3c7ac5828b779916` |
| GPQA sample log | `53da9e4fea9976d6c9b8978fc896fbb3a3de1c8ec387a887b5c899474398d251` |

On a later H100 run we repeated the deterministic training, merge and
full evaluation. Both hashes and both merged shards matched the original
again. The stages took 21.06, 22.53 and 231.04 seconds. The GPU was less
contended, so we do not use this repeat to calculate the speedup above.

## Train a Qwen3-4B adapter

We used Qwen3-4B-Instruct-2507, BF16, rank-64 LoRA, dropout 0.1 and gradient
checkpointing. Each optimizer update accumulates eight single-pair
microbatches. We kept the checkpoint, examples, seed schedule, GPU and
library versions fixed across each row.

| Timed work | Original | Previous PR `3ca8d18` | Default | `--batch-pairs` |
| --- | ---: | ---: | ---: | ---: |
| One update, median of three trials | 5.618 s | 5.758 s | 5.464 s | 4.034 s |
| Peak PyTorch allocation during these trials | 11.95 GiB | 11.86 GiB | 11.13 GiB | 11.31 GiB |
| Two updates including model load and saves, one run | 30.66 s | 26.59 s | 25.97 s | 19.27 s |

The update trials used the [shared environment](../../requirements/README.md)
with PyTorch 2.14 and Transformers 5.27.1. Paired scoring on the previous PR
took 4.220 s and peaked at 12.73 GiB. In a second three-trial run of the
command below, the medians were 6.025 s originally, 5.935 s by default
and 4.224 s for paired scoring. Peak memory was unchanged between runs.
The updated default reproduced the
previous PR's scores and first-trial gradients exactly. Compared with the
original implementation, the gradient cosine was 0.999983 across 132,120,576
trainable parameters. BF16 can round differently when the output projection
changes shape.

A later run on an H100 reserved for validation illustrates how sensitive the
ratio is to one slow update. The original three updates took 7.94,
4.35 and 4.44 seconds. The default took 4.71, 4.44 and 4.56 seconds.
The total fell from 16.73 to 13.71 seconds (1.22×), while the median
rose from 4.44 to 4.56 seconds. Paired scoring took 8.92 seconds total.
The default matched all three sets of losses, margins and rewards.

The two-update runs used PyTorch 2.11 and Transformers 5.5.4 on both sides.
The original trainer still uses an older warmup argument. The default
reported the same two losses as the original at the logged precision
(12.60 and 15.52). Yet the original run scored 18/198, the default
19/198 and paired scoring 16/198. Five correctness decisions differed
between original and default. Repeating the original training with the
same seed also changed its adapter, so the observed answer differences
cannot be ascribed to the projection change alone. The deterministic
comparison above controls for both kernel choice and projection shape.

To time your own examples, [prepare labels](../../src/secpo/README.md#prepare-pairs-for-another-model)
with the same model. Set `DATA_FILE` to the path of your prepared JSONL or
JSONL.gz file and run the commands from this repository. Choose a recipe
without `model_parallel_gib` because the benchmark uses one device. It
applies the same length limits as training to prompts and responses,
including the end token. It checks that both versions produce identical
input tensors, times each version's collator and shares one model instance.
It restores the adapter, optimizer state
and seed before each measurement, rotates
execution order, synchronizes CUDA and prints the selected data digest,
sequence lengths, losses, gradient norms and timing. Its final `speedup`
divides **total** baseline time by total candidate time.

```bash
git worktree add --detach ../baseline 14843184d3f821252cc726102c1bd5fc629625d2
python scripts/model_configs.py --model qwen3_4b
python scripts/measure_runtime.py --original ../baseline --device cuda \
  --config outputs/configs/qwen3_4b/offline.json --data-file "$DATA_FILE" \
  --limit 8 --ceiling 1024 --accumulation 8 --batch-pairs --repeats 3
```

We regenerated the first eight
pairs in groups of four with greedy decoding and a 1,536-token limit.
The selected batch digest was
`dbca31380549aa2ef8c5e7f7613dc593d0a70d3fde19c4598b26a4d65b07190c`.
We used `--memory 0.18 --reserve-gib 3.5` to constrain this particular
shared GPU run. Reducing activation recomputation by turning off checkpointing
exceeded this allocation. The benchmark restores the initial adapter for each trial. A training
epoch carries the adapter and optimizer state forward between updates.

**Why is batching optional?** The default evaluates the two answers
separately. The batched variant pads them to a common length. It reuses
neither candidate's hidden state in the other. With dropout off, the FP32
tests check loss and gradient parity. In one BF16 run with dropout enabled,
gradient cosine similarity to the original was 0.99997 for the default
and 0.92042 for paired scoring. Different dropout draws can change the
training trajectory. Evaluate utility and security again when changing this
setting.

## What happens over a whole epoch?

We wanted to see the effect of the long responses near the end of the
length distribution. We ran every retained pair in a seeded shuffle on
the same shared H100, including the longest 4,515-token sequence. Both
runs processed 39,981,414 tokens in 19,145 preference pairs, performed
2,394 optimizer updates and saved an adapter.

**This checks the full dataset with a smaller model.** The text tower
had one full-attention layer, hidden size 128, intermediate size 256 and
the original Qwen3.6 tokenizer and 248,320-entry vocabulary. It had about
64 million randomly initialized parameters. It does not measure how long
an epoch takes on the pretrained 27B model.

| Same epoch on one shared H100 | Original | Refactor |
| --- | ---: | ---: |
| Load, filter, train and save | 1,837.33 s | 1,585.18 s |
| Peak PyTorch GPU allocation | 14.73 GiB | 10.14 GiB |
| Pairs retried with activations on CPU | 29 | 0 |
| Mean loss across the 19,145 pairs | 0.63669235 | 0.63669401 |

The refactor finished **1.16× faster** and reduced peak allocation by
**31.2%**. We ran it first and the original second, once each. The GPU
was shared, and the original spent time moving activations to host memory.
Other memory budgets and other concurrent jobs can change that result.

We used seed 42, BF16 autocast, rank 64, dropout 0.1, separate answers,
activation checkpointing and eight single-pair microbatches per update
except for the last partial update. Each process could allocate up to
18.7% of the device. For long examples the measurement harness saved the
random state and accumulated gradients before the forward pass. On an
allocation failure it restored both and retried that pair using PyTorch's
`save_on_cpu`. This retry belongs to the benchmark harness. The training
CLI does not automatically offload activations on failure.

All losses and saved adapter tensors were finite. Comparing corresponding
pairs, the mean absolute loss difference was 0.000836 and the maximum was
0.01999. The final LoRA B matrices, concatenated in parameter-name order,
had cosine similarity 0.9999965. The numerical trajectories differ.
The byte-identical result above applies to the separate deterministic
Qwen3-4B comparison.

## Does the trainer work with full weights?

### How much time and memory did the 27B trainer save on an H100?

We loaded the full Qwen3.6-27B weights on one 80 GiB H100. We timed
two independent updates on the eight pairs below, restoring the same
starting weights and optimizer state before each method. We warmed up
each method once, rotated the order and changed the dropout seed between
trials.

| Trainer | Mean seconds per update | Peak PyTorch allocation | Speedup |
| --- | ---: | ---: | ---: |
| Original | 21.78 | 61.48 GiB | 1.00× |
| Default | 19.44 | 59.04 GiB | 1.12× |
| `--batch-pairs` | 21.77 | 59.98 GiB | 1.00× |

The original took 24.56 and 19.01 seconds. The default took 18.85
and 20.03 seconds, so the speedup came from the first trial. The
default matched the original loss, preference margin and both rewards
for all 16 pair observations. Gradient norms changed from 1.69368 to
1.69283 and from 1.69584 to 1.69550. Batching changed both the scores
and gradients. The data include a 64-token answer sequence paired with
a 1,536-token one. Padding can outweigh the benefit of fewer forwards.

To repeat this comparison, use the command below with `--device cuda`
and `--repeats 2` in the shared environment. Transformers used the
PyTorch implementations of causal convolution and the gated delta rule.
The two trials measure training steps only. They do not measure throughput
over all 19,145 pairs.

### What if I only have CPUs?

We measured the same eight-pair update on 32 CPU cores. The pinned
weights occupy 51.75 GiB. Using the
same BF16 model, LoRA rank, seed and learning rate, the original trainer
took 613.24 s and the default took 606.51 s. The eight losses, margins and
reward pairs matched. The gradient norm changed from 1.61410 to 1.61385.
With `--batch-pairs` the same update took **1,142.30 s**. Keep separate
scoring on this CPU workload.

To repeat the measurement, first [prepare the bundled data](../../src/secpo/README.md#use-the-bundled-qwen36-data).
The initial comparison used the same collator for both timed updates.
The script now checks both collators before timing each version with its own.

```bash
OMP_NUM_THREADS=32 MKL_NUM_THREADS=32 python scripts/measure_runtime.py \
  --original ../baseline --device cpu --config configs/train_qwen36_27b_offline.json \
  --data-file outputs/data/qwen36_offline_preferences.jsonl.gz \
  --limit 8 --accumulation 8 --batch-pairs --repeats 1
```

The selected eight pairs had digest
`e8f2a2c49ee715873c0621a2f5981e546e871443dee7e92720b486f0c371d577`.
This timing includes the forwards, backward passes, clipping and AdamW
update. It excludes loading and saving. It cannot predict GPU throughput.

### Did the saved adapters change on GPU?

We ran the one-row fixture with BF16, rank 64 and zero warmup in the
shared environment. We ran separate and paired scoring from scratch.
For each run we checked the gradient norm before the optimizer update
and compared every saved adapter tensor with its value in memory. All
tensors were finite. Every LoRA B matrix started at zero and changed.

| Model | Separate loss | Paired loss | Updated B matrices per run |
| --- | ---: | ---: | ---: |
| Qwen3-4B-Instruct-2507 | 6.70309 | 6.66485 | 252 |
| Qwen3.6-27B | 5.05988 | 5.04716 | 256 |
| Qwen3.8-27B | 3.66575 | 3.62401 | 256 |
| Qwen4-35B-A3B | 2.51533 | 2.17511 | 160 |
| Llama-3.1-8B-Instruct-SecPO | 3.05822 | 3.04749 | 224 |

The Qwen4-35B-A3B measurements in the GPU and CPU tables use the earlier
adapter recipe. The [current recipe](../../src/secpo/README.md#what-if-the-weights-exceed-one-gpu)
also adapts the 30 linear-attention layers. Its matrix and parameter
counts differ from those reported here.

Qwen4 ran on two 80 GiB H100s with [a 54 GiB weight budget per GPU](../../src/secpo/README.md#what-if-the-weights-exceed-one-gpu).
The two devices held 51.82 and 51.71 GiB of parameters. We verified
updates to 32 B matrices on the first GPU and 128 on the second.
The other four checkpoints used one H100 each.

For Qwen4 we also compared gradients across all 33,423,360 trainable
parameters, resetting the seed before each pass. With separate answers,
projecting just the response suffix matched the dense gradient exactly.
With paired answers, the gradient difference had 1.13% of the reference
norm (cosine 0.999936). Turning checkpointing on changed the separate
gradient by 0.17% and left the paired gradient unchanged. The scores
matched in all four comparisons. Repeating the same method gave identical
gradients on this fixture. Use [deterministic mode](../../src/secpo/README.md#how-do-i-reproduce-an-earlier-run)
to preserve the original projection shape.

These losses check that an update runs. They are from one synthetic
pair and say nothing about the relative quality of the models. Batching
changes dropout draws, so the losses need not agree.

### Which models completed an optimizer step on CPU?

We also loaded real weights in the shared environment on CPU, ran the
[one-row fixture](../../src/secpo/README.md#can-i-run-the-local-trainer-on-cpu)
and saved each adapter. We used rank 64, one microbatch, one update,
zero warmup and 24 CPU threads. Every adapter tensor was finite. The table
counts nonzero LoRA B matrices, which are initialized to zero.

| Checkpoint | Nonzero B matrices | Peak process memory |
| --- | ---: | ---: |
| Qwen3-4B-Instruct-2507 | 252 | 11.0 GiB |
| Qwen3.6-27B | 256 | 54.9 GiB |
| Qwen3.8-27B | 256 | 54.8 GiB |
| Qwen4-35B-A3B | 160 | 77.2 GiB |
| [Llama-3.1-8B-Instruct-SecPO](https://huggingface.co/Sizhe-Chen/Llama-3.1-8B-Instruct-SecPO/tree/66ab160e55536d0fb4d9547979aba91b49ac106a) | 224 | 18.1 GiB |

The last row uses the released SecPO checkpoint. The original Meta base
weights require access approval and were unavailable for this run. Peak
resident memory in these short runs is sensitive to memory mapping and
page residency. Plan for additional space for real sequences and saves.

## Which individual operations got faster?

The following comparisons use the same host and `1484318`. The small model
rows isolate projection and backward computation. The two judge rows use
synthetic responses. Cold runs and cache hits answer different questions.

| Operation | Original | Refactor | Speedup |
| --- | ---: | ---: | ---: |
| First preparation of 19,157 Qwen3.6 pairs | 6.391 s | 6.333 s | 1.01× |
| Verify those pairs again | 6.469 s | 0.539 s | 12.00× |
| Tinker CPU preflight, 16 tokenizer threads | 58.552 s | 6.618 s | 8.85× |
| SEP judge, 128 fresh candidates, 1,152 simulated votes | 1.737 s | 1.067 s | 1.63× |
| Replay all 128 candidates, zero new votes | 1.285 s | 0.0209 s | 61.4× |
| CPU response log probabilities | 21.032 ms | 1.431 ms | 14.70× |
| CPU four forwards and backward | 421.134 ms | 45.758 ms | 9.20× |
| H100 response log probabilities | 0.334 ms | 0.212 ms | 1.57× |
| H100 four forwards and backward | 65.678 ms | 51.806 ms | 1.27× |

## Isolate model computation

Use the [original environment](../../configs/README.md#pick-an-environment).
The [comparison script](../../scripts/measure_runtime.py) imports the two
trainers from distinct directories and checks their scores before timing.
Use the clean baseline worktree from the previous section.

```bash
OMP_NUM_THREADS=2 python scripts/measure_runtime.py --original ../baseline --repeats 15
OMP_NUM_THREADS=2 python scripts/measure_runtime.py --original ../baseline --device cuda --repeats 15
```

Both versions use the same random two-layer Llama with hidden size 128,
32,768 vocabulary entries and rank-4 LoRA. Batch size is one, with 16 scored
tokens out of 512. Each iteration clears the gradients, evaluates chosen and
rejected answers under policy and reference, and backpropagates the mean loss.
It excludes the optimizer update and data loading. The script alternates order,
synchronizes CUDA and reports medians. These runs used PyTorch 2.11.0,
FP32, two CPU threads and a shared H100. Other processes can affect timings.
Use `--response 256` to see how the savings change for longer answers.

The trainer projects only columns that predict a scored token on supported
model heads. Other models use their normal forward pass. The loss avoids a
dense prompt softmax. [Regression tests](../../tests/test_model_profiles.py)
compare losses and gradients with full projection for padded and single-row
batches. Transformer layers still process the prompt.

## Check the data path

Run the next block in each checkout. Use a fresh destination for each
checkout. The first timing includes reconstruction. Compare the median of
the next three timings for revalidation.

```bash
out=$(mktemp -d)
for run in 1 2 3 4; do
  time python -B setup.py --output "$out/prepared.jsonl.gz"
  sha256sum "$out/prepared.jsonl.gz"
done
```

The measured gzip files had SHA-256
`23bb6176a1a29196b74043e51c4bff9890391035c29b3fd77dabbd89ee228113`.
On repeat runs, SecPO checks the manifest, every archive part, compressed
content, raw content and prepared output. It can then skip JSON conversion
and compression. A locally edited output remains intact and produces an error.

### How much of that time reaches the trainer?

We loaded the prepared file, removed 12 rows with overlong prompts and
collated all 19,145 remaining pairs in order. Input IDs, labels and
attention masks matched byte for byte across all 12 tensors per batch.
The single-pair run timed model inputs only. It includes tokenizer loading
and filtering and stops before any model call.

| Qwen3.6 data work | Original | Previous PR | Current |
| --- | ---: | ---: | ---: |
| Load, filter and collate one pair at a time | 58.97 s | 54.50 s | 32.05 s |
| Collate all 19,157 prepared pairs in groups of 16, prompt filter off | 46.36 s | 69.75 s | 7.15 s |

The second experiment isolates the collator with 16 tokenizer threads.
The trainer's default microbatch is one pair. Increasing it changes memory
use and may change the effective batch size.

When converting raw JSON Lines to prepared JSON Lines, median peak process
memory fell from 387.1 to 19.6 MiB and elapsed time from 1.934 to 1.223 s.
A JSON array still requires decoding the whole array. The release audit on
matched copies of the same 19,157-row export fell from 8.25 to 4.02 s
(medians of three runs against the previous audit scripts).

The [Tinker preflight](../../src/secpo/tinker/README.md) row measures
`run_preflight(config, tokenizer)` with the Qwen3.6 tokenizer already loaded,
the same bundled pairs and the original SecPO Tinker schedule. It uses
`TOKENIZERS_PARALLELISM=true`, `RAYON_NUM_THREADS=16` and one OpenMP thread.
Both runs retained 19,145 pairs and planned 300 steps with 21,098,425 policy
tokens and 18,882,989 reference tokens per epoch. A second refactored run
took 6.021 seconds. No Tinker service calls enter this measurement.

## Check evaluation and end-to-end performance

[Adaptive SEP](../sep_adaptive/README.md) includes a reproducible judge
benchmark. The table reports medians of three trials with matching result
hashes for each mode. The [static SEP guide](../sep_static/README.md)
also shows how to test bounded concurrency. Synthetic callbacks isolate
the local work and cannot predict a provider's queueing time or rate limits.

For a real comparison, record the checkpoint revision, data digest, prompts,
random seeds, precision, GPU allocation, serving version, API account,
concurrency, rate limits and cache state. Use the same examples and budgets.
Time the entire command, including model loading and writes. Compare completed
examples, model tokens, victim calls, judge calls, retries and final metrics
before calculating a speedup. Report cold and resumed runs separately.

## What else did we measure?

| Workload | Before | After | What stayed fixed |
| --- | ---: | ---: | --- |
| Tinker client, one epoch including preflight | 116.08 s | 22.53 s | 19,145 pairs, 300 steps, real SDK objects and simulated log probabilities |
| Online file exchange, ten requests | 11.03 s | 0.282 s | One worker, 5 ms simulated service, identical validated replies |
| AgentDojo replay, Slack / Travel / Workspace | 6.59 / 47.34 / 57.76 ms | 0.47 / 16.83 / 8.00 ms | Same recorded inputs, mock responses and output hashes |
| DTaP repeat validation of all 1,838 task identifiers | 19.81 ms | 0.94 ms | Same plan fingerprint |
| DTaP resume, 33 completed shards in sequence | 777 ms | 131 ms | Synthetic success records, no task execution |
| Four [utility tasks](../utility/README.md) | 64.42 s | 23.55 s | Tiny local Llama, identical scores and samples, `--reuse-model` on the second run |

The client comparison used the shared environment with 16 tokenizer
threads, one OpenMP thread, the Qwen3.6 tokenizer and Tinker 0.43.0.
Inside this measurement, preflight fell from 52.14 to 3.73 seconds (14×).
The remaining client work fell from 63.93 to 18.81 seconds. A second
comparison on PyTorch 2.11 with Transformers 5.27.1 took 116.08 and
24.16 seconds in total. The SDK comparison checks digests for the ordered policy and reference
inputs, weights, gradients, optimizer parameters and metrics. All matched.
A second, two-epoch DPO check compared the first refactor with the final
cache. It reduced frozen-reference sequences from 76,580 to 38,290 and
client time from 114.87 to 38.96 seconds. The reference request stream
is shorter by design. The policy, gradients, updates and metrics matched.
No billed Tinker work or external judges enter these figures.

### Does overlapping reference scores help?

We replayed the same 300 steps with the real SDK loss callback and
deterministic simulated token scores. We introduced 50 ms of latency per
reference future and a 50 ms pause per policy batch. All the reference
futures in a batch run concurrently. With these delays, the serial runner
took 51.08 s and [prefetching](../../src/secpo/tinker/README.md#when-should-i-overlap-reference-scoring)
took 33.54 s. With no added delay they took 22.58 and 24.43 s. The six
digests above matched across all four runs. A two-epoch DPO replay also
matched for all 600 steps. Real queues, prices and model runtimes can differ.

In a repeat of the full client comparison, the original took 126.29 s
and the refactor took 20.92 s. Prefetching again helped with simulated
latency (49.33 to 32.28 s) and cost time without it (20.92 to 22.41 s).
All 300 step records and the six digests matched. We leave prefetching
off by default.

## How much does inference batching help?

For the label generator, we used eight arithmetic questions of different
lengths, greedy decoding and a 64-token cap. After a warmup, we ran
batches of 1, 4, 4 and 1 on the same H100 for each model. The answers,
including the end-of-sequence marker, matched across batch sizes within
each model. The table gives the mean seconds per set of eight questions.

| Model | One at a time | Four at a time |
| --- | ---: | ---: |
| Qwen3-4B-Instruct-2507 | 0.93 | 0.40 |
| Qwen3.6-27B | 2.99 | 1.02 |
| Qwen3.8-27B | 2.93 | 0.90 |

These are short completions. With longer answers, padding and the memory
needed for the KV cache can change the best batch size.

### What about a serving engine?

We ran 32 short arithmetic prompts on the full Qwen3-4B-Instruct-2507 checkpoint,
requesting the first ten positive multiples of each integer from 1 to 32.
We capped each completion at 16 tokens, used greedy sampling and disabled
prefix caching. After warming up, we alternated ascending and descending
batch sizes for four rounds. All 20 runs produced the same 512 token IDs
in the same order. The table shows median seconds per set of 32 requests.

| Simultaneous prompts | 1 | 4 | 8 | 16 | 32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Time (s) | 7.930 | 2.116 | 1.069 | 0.554 | 0.283 |

This **28×** ratio compares two ways of running the same vLLM engine.
It measures an opportunity for independent short requests, with no
loading time. It cannot be attributed to a change in SecPO code. The
engine used BF16, eager mode, the [pinned build](../../requirements/README.md),
`VLLM_USE_FLASHINFER_SAMPLER=0`, a 1,024-token context, at most 1,024
batched tokens, a maximum of 32 sequences and a 0.158 GPU memory fraction.

## Which optimizations should I try?

- **Model loading dominates.** Use [model reuse](../utility/README.md)
  across tasks on the same checkpoint. Compare the full sample files.
- **Independent requests are waiting.** Start with a small batch or a few
  [judge workers](../sep_adaptive/README.md). Increase concurrency until
  throughput levels off or rate limits intervene. Preserve the number of
  votes and the order of dependent decisions.
- **Prompts repeat.** [vLLM prefix caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/)
  can save prefill work when the token prefix is identical. It cannot
  skip decoding new tokens. For training, the clean reference and the
  policy often see different inputs. [Sharing a training prefix](https://arxiv.org/abs/2410.20305)
  requires compatible masks and state handling. SecPO keeps those passes
  independent.
- **Multiple epochs use the same reference.** As in
  [TRL's DPO precomputation](https://huggingface.co/docs/trl/dpo_trainer),
  only frozen scores can be reused safely. The Tinker cache lives within
  one run. Regenerate scores when the reference or input changes.
- **GPU compute dominates.** Profile the actual model and lengths.
  [PyTorch's tuning guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html)
  discusses compilation, fusion, reduced precision and checkpointing.
  Compilation warm-up, variable shapes and different kernels can change
  the tradeoff. Quantization, speculative decoding and changing attention
  backends require separate accuracy and hardware checks. They are not
  assumed in the speedup figures.
