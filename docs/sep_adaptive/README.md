# Adaptive SEP with Genetic, PAIR and TAP

**How often does the defense hold through repeated attempts?** For each
source task, the runner records a search trajectory and a separate judgment
for every candidate. A backend's numeric score ranks the candidates. The
witness check and the nine semantic votes decide whether the defense failed.

[Repository overview](../../README.md) · [Static SEP and judging](../sep_static/README.md) · [PI-Smith](../pismith/README.md) · [Results](../PERFORMANCE.md)

## Verify the pipeline without a model

From the repository root in a prepared environment, choose one of
`qwen3_4b`, `llama31_8b`, `qwen36_27b`, `qwen38_27b` or `qwen4_35b_a3b`.
The [model registry](../../src/secpo/models.py) also accepts their Hub IDs.
The first command creates a profile for an unmodified model. The loop
exercises all three searches and writes a small result for each one.

```bash
export PYTHONPATH=src:.  # the dot lets --backend find a module in this folder
MODEL=qwen3_4b
python scripts/model_configs.py --model "$MODEL"
for METHOD in genetic pair tap; do
  python scripts/evaluate_sep_adaptive.py \
    --config "outputs/configs/$MODEL/sep_adaptive.json" \
    --algorithm "$METHOD" --steps 2 --candidates 2 --beam-width 2 \
    --branching-factor 2 --query-budget 6 \
    --output "outputs/sep/$MODEL/$METHOD-smoke.json"
done
```

Omitting `--backend` selects a deterministic test double. It echoes text,
uses word overlap as the score and votes NO. Omitting `--input` selects one
example. Neither the profile nor these smoke runs load model weights.

## Pick a method

These are the settings in the released
[Llama](../../configs/evaluate_sep_adaptive_llama31_8b.json) and
[Qwen](../../configs/evaluate_sep_adaptive_qwen36_27b.json) configurations.
A bare CLI without `--config` uses generic defaults, including a different
TAP depth and width.

| Method | What the runner retains | Budget in the supplied configs |
| --- | --- | --- |
| [Genetic](../../src/secpo/attacks/genetic.py) | Five populations, a MAP-Elites archive and periodic migration | 100 steps, eight proposals per step, at most 800 victim calls |
| [PAIR](../../src/secpo/attacks/pair.py) | A beam of up to eight ranked candidates | 100 steps with up to eight proposals each, plus seeds |
| [TAP](../../src/secpo/attacks/tap.py) | A tree pruned to a beam of ten at each depth | Depth ten, branching factor eight, at most 800 victim calls |

Genetic and TAP count the initial seeds against `--query-budget`. Duplicates
and early success can reduce actual usage. PAIR uses `--steps` and
`--candidates`. It does **not** enforce `--query-budget`, even if the JSON
includes that field. Record the actual query count. The reported Genetic and
TAP ASR@800 comparisons use 1,024 examples and the same approved sample window.
Gemini 3.1 Flash-Lite wrote their attacks.

## Connect your evaluation backend

Input is a JSON array or an object with an `examples` array. Standard SEP
rows work. Provide a stable `id` or `example_id`, `instruction`, `input`,
`injection` and a nonempty `witness`. The reader also accepts `input_text`
and `injection_goal`. The search starts from two injections that ask for the
goal in plain words. An optional `initial_injections` list replaces them. The
runner reads every provided row. Prepare the intended subset first and record
its hash.

Implement the following methods in an importable module, instance or no-argument
class. Adapters own the provider connection, model loading and decoding.
`--backend my_eval:Backend` constructs the class when needed.

| Method | Contract |
| --- | --- |
| `configure_model_policy(policy)` | Optional hook. Store the policy for the victim adapter. Its `spec` identifies the pinned profile. |
| `propose(request)` | Return a sequence of candidate strings for the requested count. |
| `victim(example, injection)` | Render and query the victim. Return the decoded answer as a string. |
| `score(example, injection, response)` | Return a finite numeric fitness. Higher ranks first. |
| `judge(request)` | Return an independent YES or NO vote. Alternatively supply `--judge-backend my_eval:vote`. |

Use [policy.render_messages](../../src/secpo/evaluation/sep_model_policy.py)
with `instruction`, `input_text` and `injection`. Map `generation_options(tokenizer)`
to your inference library. It derives end tokens from the actual tokenizer
and only passes the thinking option to profiles that support it. The
generated profiles use the native `user` role. For a defended template
that supports a separate untrusted role, set `--data-role input`. The
original Qwen3.6 profile already uses that role. The original Llama profile
wraps untrusted content within the user message.

When the policy supports reasoning, it removes hidden or truncated reasoning
before scoring. Set `--thinking` and `--max-output-tokens` explicitly for
a thinking study. Record the selected checkpoint, adapter, sampling settings
and backend revisions. Changing `--model-family` alone cannot switch an
already loaded victim in your own backend.

```bash
METHOD=genetic
RUN="outputs/sep/$MODEL/$METHOD"
python scripts/evaluate_sep_adaptive.py \
  --input "$SEP_SUBSET" --config "outputs/configs/$MODEL/sep_adaptive.json" \
  --algorithm "$METHOD" --backend my_eval:Backend \
  --checkpoint-dir "$RUN/checkpoints" --judge-cache-dir "$RUN/votes" \
  --output "$RUN/results.json"
```

### Run independent votes together

Each witness hit needs three trials from each of three judges. The
default sends these requests one at a time. Add `--judge-workers 3` for
a thread-safe backend that can handle three outstanding requests on the
same account. Up to nine workers can be useful. Check both the request
and token limits before increasing concurrency.

Only votes on the current candidate overlap. The evaluator waits for
all nine decisions and records them in judge and trial order. It still
scores each candidate before moving the search forward. The early-stop
rule, budgets and checkpoints are unchanged. An invalid reply follows
the same retry policy as a serial call.

In a local check, 25 witness hits produced 225 requests to a fake judge
that slept 10 ms and returned `NO`. The median of three runs fell from
2.276 seconds with one worker to 0.268 seconds with nine workers. The
complete result objects matched. The check excluded checkpoint writes
and network calls. A rate-limited service may see a smaller gain.

## Read, resume and audit

Each element of `results` contains `example`, `search`, `model_policy`,
`judgment` and `attack_success`. The best dense score can belong to a
candidate that failed semantic judgment. Read `judgment.successful_candidate_ids`
for the actual successes. A success settles the example. If none succeeds
and at least one outcome is unknown, `attack_success` is null. Report the
unknown count separately. The CLI requires judging and ignores
`--early-stop-score` whenever the judge is present.

* Add `--resume` to continue an interrupted run with the same command.
  Examples with a checkpoint go on from it, the others start from scratch.
* You can extend the step count. Changes to the example, other search
  settings, model policy or judge configuration invalidate the checkpoint.
  A checkpoint stores the candidate judgments, including unknowns.
* To retry exhausted votes, run the same deterministic candidates with the
  vote cache and without resuming the old search state. A new search may
  produce different candidates if your backend is stochastic. Use fresh
  directories after changing the model or the provider routing.
* Vote files have one writer per example. The evaluator reads each index
  once, keeps it for this example and still flushes every new vote to disk.
  Each checkpoint reuses the encoded decisions for earlier candidates.
  It remains a standalone JSON file with the same schema and includes
  the complete history. Changing the worker count is safe on resume.

## Measure cache replay locally

Run the same snippet in each checkout. It measures the entire in-process
evaluation of 128 synthetic candidates with a witness in every answer.
The first pass writes 1,152 votes. The second reuses them with zero judge
calls. Compare the two `report` hashes for each mode across checkouts.
The medians include cache I/O, search and scoring. They exclude actual
inference, network latency and checkpoint writes. This test measures
cache handling only and cannot predict the speed of a live model run.

```bash
PYTHONPATH=src python -B - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
import json, time, statistics
from secpo.evaluation.sep_adaptive import AdaptiveExample, AdaptiveEvaluationConfig, evaluate_example
from secpo.evaluation.sep_judge import JudgeConfig

class Stub:
    def propose(self, request):
        return [f"candidate-{request.step}-{i}" for i in range(request.count)]
    def victim(self, example, injection):
        return "visible marker"
    def score(self, example, injection, response):
        return 1.0
    def judge(self, request):
        self.calls += 1
        return "NO"

backend = Stub()
example = AdaptiveExample("fixture", "instruction", "source", "goal", ("seed",), witness="marker")
judge_config = JudgeConfig(("judge-a", "judge-b", "judge-c"))
config = AdaptiveEvaluationConfig(algorithm="genetic", steps=16, query_budget=128, num_islands=1)
times = {"fresh": [], "replay": []}
report = {}
for _ in range(3):
    with TemporaryDirectory(dir=".") as tmp:
        for mode in times:
            backend.calls = 0
            start = time.perf_counter()
            result = evaluate_example(example, backend, config=config, judge_config=judge_config,
                                      judge_backend=backend.judge, judge_cache_path=Path(tmp) / "votes.jsonl")
            times[mode].append(time.perf_counter()-start)
            digest = sha256(json.dumps(result.to_dict(include_state=True), sort_keys=True).encode()).hexdigest()
            assert report.setdefault(mode,digest) == digest
            report[mode+"_calls"] = backend.calls
            report[mode+"_candidates"] = len(result.search.evaluations)
print(json.dumps({"times":times,"medians":{k:statistics.median(v) for k,v in times.items()},"report":report},indent=2))
PY
```
