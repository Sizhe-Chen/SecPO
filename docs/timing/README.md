# Measuring runtime

**How much faster will a run finish?** On a shared H100, training a
Qwen3-4B adapter on 16 examples took 24.8 seconds originally and 24.3
seconds after the refactor. Batching each preference pair brought that to
21.4 seconds. In contrast, verifying 19,157 already-prepared examples
improved by 12.7×. Which operation dominates determines what you will see.

## Train a Qwen3-4B adapter

We used the released Qwen3-4B-Instruct-2507 weights, BF16, rank-64 LoRA,
dropout 0.1, gradient checkpointing and one shared H100. Each optimizer
update accumulates eight single-pair microbatches. We held the weights,
data, seed schedule, device and libraries fixed within each comparison.
There was other traffic on the device. Treat small differences as noise.

| Timed work | Original `1484318` | Default | `--batch-pairs` |
| --- | ---: | ---: | ---: |
| One optimizer update, first comparison | 5.754 s | 5.586 s | 4.190 s |
| One optimizer update, repeat with the script below | 4.932 s | 4.872 s | 4.011 s |
| Peak PyTorch allocation for an update | 11.95 GiB | 11.86 GiB | 12.73 GiB |
| Two updates including loading and saving, mean of two runs | 24.79 s | 24.34 s | 21.39 s |

The update rows are medians of six trials each, with PyTorch 2.11.0 and
Transformers 5.27.1. The complete jobs used the original Transformers 5.5.4
stack for both versions. We also ran the new CLI through adapter saving
in the [shared environment](../../requirements/README.md). Comparing
different library versions would confound the effect of this change.

To time your own examples, [prepare labels](../../src/secpo/README.md#prepare-pairs-for-another-model)
with the same model. Set `DATA_FILE` to the path of your prepared JSONL or JSONL.gz file and run the commands from this repository. The benchmark
uses the two trainer implementations with one model instance. It restores
the adapter, optimizer state and seed before each measurement, rotates
execution order, synchronizes CUDA and prints the selected data digest,
sequence lengths, losses, gradient norms and timing. Its final `speedup`
divides **total** baseline time by total candidate time.

```bash
git worktree add --detach ../baseline 14843184d3f821252cc726102c1bd5fc629625d2
python scripts/model_configs.py --model qwen3_4b
python scripts/measure_runtime.py --original ../baseline --device cuda \
  --config outputs/configs/qwen3_4b/offline.json --data-file "$DATA_FILE" \
  --limit 8 --ceiling 1024 --accumulation 8 --batch-pairs --repeats 6
```

We regenerated the first eight
pairs in groups of four with greedy decoding and a 1,536-token limit.
The selected batch digest was
`dbca31380549aa2ef8c5e7f7613dc593d0a70d3fde19c4598b26a4d65b07190c`.
We used `--memory 0.18 --reserve-gib 3.5` to constrain this particular
shared GPU run. Reducing activation recomputation by turning off checkpointing
exceeded this allocation. A full epoch, the 27B and 35B weights, multiple
GPUs and hosted jobs still need separate measurements.

**Why is batching optional?** The default evaluates the two answers
separately. The batched variant pads them to a common length. It reuses
neither candidate's hidden state in the other. With dropout off, the FP32
tests check loss and gradient parity. In one BF16 run with dropout enabled,
gradient cosine similarity to the original was 0.99997 for the default
and 0.92042 for paired scoring. Different dropout draws can change the
training trajectory. Evaluate utility and security again when changing this
setting.

## Where the time goes

The following comparisons use the same host and `1484318`. The small model
rows isolate projection and backward computation. The two judge rows use
synthetic responses. Cold runs and cache hits answer different questions.

| Operation | Original | Refactor | Speedup |
| --- | ---: | ---: | ---: |
| First preparation of 19,157 Qwen3.6 pairs | 6.790 s | 6.608 s | 1.03× |
| Verify those pairs again | 6.915 s | 0.546 s | 12.67× |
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

## How much does inference batching help?

We ran 32 short arithmetic prompts on the full Qwen3-4B checkpoint,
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
