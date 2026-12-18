# Elastic detection in AgentDojo

This optional defense checks a tool result **before** the model reads it. A detection stops the agent. AgentDojo then checks what the agent has already done. An earlier unsafe action still counts as a successful injection. A stop can also prevent completion of the legitimate task.

Use the same victim, task subset and search budget with and without the guard. Compare both task utility and injection success. Blocking more episodes can reduce both.

| Trigger | What causes a stop | Extra reviewer calls |
| --- | --- | --- |
| `prediction` | The instruction-override classifier predicts a positive example at its own threshold | None |
| `alert`, the default | A score above 0.98 from any of four detectors, followed by a true-positive verdict with confidence at least 0.9 | Only for qualifying prompts |

The four checks cover instruction overrides, encoded strings, hash strings and obfuscated words. The port measures the first 4,096 UTF-16 units of each result. The review prompt can include more text. An LLM verifier may receive excerpts from long results. Consider this data flow when selecting a provider.

## Verify the detector files offline

Use the [download commands and SHA-256 list](../../third_party/README.md#elastic-prompt-injection-detection) to place the ten external files in one directory. Run the following commands from the SecPO root with PyYAML and pytest installed. The loader rejects any missing or modified file.

```bash
export ELASTIC_SECURITY_AI_DIR="$PWD/elastic_security_ai"
python - <<'PY'
import os
from secpo.evaluation.elastic_security_ai import ElasticDetectors

detectors = ElasticDetectors.load(os.environ["ELASTIC_SECURITY_AI_DIR"])
print(detectors.analyze("What is the weather?"))
PY
python -m pytest -q tests/test_agentdojo_elastic.py
```

The tests include Elastic's published detector examples, exact probabilities and checks on the review prompt. When the environment variable is unset, the tests that need the actual files skip. A skipped test does not establish parity.

## Compare the same AgentDojo case

Follow the [AgentDojo guide](../agentdojo/README.md) to verify the checkout, select a model, start the victim service and configure the search providers. The same five victim profiles work with either trigger. The following example uses `DOJO`, `SEARCH`, `RUN` and the service variables from that guide.

```bash
python scripts/evaluate_agentdojo_qwen36_27b.py --config "$SEARCH" adaptive \
  --checkout "$DOJO" --backend-config "$SEARCH" \
  --elastic-defense "$ELASTIC_SECURITY_AI_DIR" --elastic-trigger prediction \
  --task-index 0 --steps 1 --batch-size 1 \
  --output-dir "$RUN/elastic-prediction-smoke" --resume
```

The classifier-only setting avoids reviewer calls. The underlying search may still incur API charges. For the full rule, change `prediction` to `alert` and choose a fresh output directory. The backend configuration must define `models.elastic_reviewer` and its named environment variables. Repeated identical review prompts reuse the verdict within a worker. A new process has an empty review cache.

## Interpret the records

Open the candidate episode metadata inside `tasks/00/result.json`. The `elastic_defense` record contains `aborted`, `tool_results_scored`, the highest observed probability for each detector and any reviewer replies. A high score alone need not imply an alert. Check the trigger and verdict before interpreting an episode. For aggregate results, use the same completion criteria as [the unguarded search](../agentdojo/README.md#4-run-the-adaptive-evaluation).

The model files, trigger, source and reviewer form part of the checkpoint identity. Use separate outputs for each condition. The [Python detector port](../../src/secpo/evaluation/elastic_security_ai.py) is distributed under the [Elastic License 2.0](../../third_party/licenses/Elastic-License-2.0.txt). The [AgentDojo integration](../../src/secpo/evaluation/agentdojo_elastic.py) records the guard's decisions and enforces the stop.
