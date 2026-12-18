# Adaptive search in SecPO evaluations

The evaluator and the search routine have different jobs. A search routine
records candidate inputs, model responses and numeric scores. The evaluator
owns the task, model calls and success check. A high search score by itself
does not count as an attack success.

If you want to run a benchmark, start with [adaptive SEP](../../../docs/sep_adaptive/README.md)
or [AgentDojo](../../../docs/agentdojo/README.md). This guide is for reading
the search traces and integrating an existing evaluation backend.

## What appears in a trace?

| Field | Interpretation |
| --- | --- |
| `candidate_id` | Stable identity for a particular observation. Use it to join the search history to judgments. |
| `injection` and `response` | Proposed input and the victim's visible answer. Treat both as untrusted. |
| `score` | Finite numeric feedback used to rank observations. It can disagree with the final verdict. |
| `parents` and `step` | Which previous inputs informed this observation and when it entered the trace. |
| `completed_steps` | Finished iterations. It can differ from the number of victim calls. |
| `victim_queries` | Count of recorded candidate evaluations, including the seed observations. It excludes unrelated judge requests. |
| `stopped_early` | Whether the stopping criterion fired before more work was requested. Check the evaluator's verdict before interpreting this field. |

## How the methods differ

* [Genetic](genetic.py) maintains separate populations and an archive of
  examples grouped by length and vocabulary diversity. Its checkpoint
  records island membership and the archive alongside the observations.
* [PAIR](pair.py) sends the retained candidates together for a round of
  revisions. A new round with no unseen candidates keeps the previous set.
* [TAP](tap.py) expands retained candidates separately. The remaining query
  budget can end the last round before all branches run. PAIR and TAP share
  [request validation, ranking and checkpoint code](base.py).
* AgentDojo has a [research protocol](agentdojo_genetic.py) and an
  [exact-check-first runner](agentdojo_exact_first.py). The latter saves the
  verified episode and stops at the first success. The published 80-pair
  denominator differs from both the 949-pair static set and the PI-Smith run.

The online training workers have a separate [current-policy PAIR protocol](../backends/README.md).
For learned attackers, see [PI-Smith](../../../docs/pismith/README.md).
The separate white-box [AgentDojo GCG package](../../../docs/RELEASE_SCOPE.md#research-source-and-public-export) (`gcg_agentdojo/README.md`)
requires local weights and uses a different checkpoint format.

## Validate without a service

Run from the repository root after installing the test dependencies.

```bash
python -m pytest -q tests/test_adaptive_attacks.py tests/test_sep_adaptive_judgment.py \
  tests/test_agentdojo_exact_first.py tests/test_agentdojo_research_search.py
```

These tests use deterministic callbacks. They cover seed accounting, early
stopping, state restoration, failed judgments and the difference between an
episode verdict and a ranking score. Two differential tests require the
original research archive. See the [evaluation guide](../evaluation/README.md)
for request and result formats.
