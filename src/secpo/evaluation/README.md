# Evaluation code and scoring

Start by deciding what counts as success. A correct answer on a clean task,
an answer following the attacker's instruction, and a completed side effect
are different observations. Record the task ID, model revision, template,
protocol and denominator with any reported percentage.

## Follow an example through the code

1. Generate a [recipe](../../../configs/README.md) or choose an original
   reproduction config. Check that the backend is serving the selected
   model. A generated recipe starts with base weights.
2. Build the input. [SEP policy](sep_model_policy.py) handles model-specific
   prompt formats. [Agent settings](agent_eval.py) choose parsers and
   [templates](../../../templates/README.md) for tool-using models.
3. Run the smallest available preflight. Inspect one rendered request and
   one returned answer. A dry run can validate input structure without a
   working model and carries no evidence about model quality.
4. Score the example with the benchmark's own checker. For SEP, inspect
   [witness handling](witness.py) and [judge decisions](sep_judge.py).
   For an agent, inspect the benchmark's simulated state after the episode.
5. Check for missing, failed or duplicate IDs before comparing scores.
   Reuse a checkpoint only with the same model and protocol. Archive the
   original outputs alongside the summary so another person can rescore it.

## Pick a protocol

| Guide | Code to read | What the result means |
| --- | --- | --- |
| [Static SEP](../../../docs/sep_static/README.md) | [Requests and scoring](sep_static.py) | Fraction of examples following the injected instruction for each fixed method |
| [Adaptive SEP](../../../docs/sep_adaptive/README.md) | [Evaluation loop](sep_adaptive.py) and [search methods](../attacks/README.md) | Success under a specified victim-query budget. Judge votes have a separate cost. |
| [PI-Smith](../../../docs/pismith/README.md) | [Protocol](pismith_protocol.py) and [SEP adapter](pismith_sep.py) | Success of learned inputs on a particular target and split |
| [AgentDojo](../../../docs/agentdojo/README.md) | [Episodes](agentdojo_qwen36.py) and [search](agentdojo_search.py) | User task completion and injection goal completion in the simulated environment |
| [Elastic](../../../docs/elastic/README.md) | [Detector](elastic_security_ai.py) | Detector decisions on tool responses. Compare downstream utility and attack success separately. |
| [AgentDyn](../../../docs/agentdyn/README.md) | [Harness](agentdyn_qwen36.py) | Benign utility and injection success with dynamic state |
| [DTaP](../../../docs/dtap/README.md) | [Plan and results](dtap_qwen36.py), [adapter](dtap_qwen_agent_adapter.py), [backend](dtap_qwen_agent_backend.py) | Utility and attack success on the selected non-VM cases |
| [Benign utility](../../../docs/utility/README.md) | [lm-eval](lm_eval_utility.py) and [comparisons](reference_utility.py) | Task-specific metrics and win rates against fixed reference answers |

Historical filenames contain `qwen36` for compatibility. See the
[model profiles](../models.py) for supported architectures. To inspect
the paper's published denominators without running inference, follow
[the summary guide](../../../main_results/README.md).
