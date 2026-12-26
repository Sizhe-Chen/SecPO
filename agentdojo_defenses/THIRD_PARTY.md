# Source and license notes

[SOURCES.tsv](SOURCES.tsv) maps each adapter to its external inputs. It records 29 Git source entries, including a reused IPIGuard checkout and two Elastic repositories. [configs/inputs.json](configs/inputs.json) records SHA-256 hashes for 462 distinct files declared by the adapters. The manifest covers the files used to identify each port. It does not cover every transitive import, model weight, or hosted service.

Keep the upstream checkouts, licenses, copyright notices, model terms and access approvals with the corresponding artifacts. A license marked `unverified` means the project identified no verified license for that source. Check the applicable terms before use or redistribution. Model access and source licensing are separate.

## Special inputs

| Input | How to prepare it |
| --- | --- |
| AttriGuard | Extract the Zenodo artifact under `official/attriguard`. Preserve `usenix-artifacts/main/pipeline`. |
| TOAST | Place the archived `src/agentpi` tree under `official/toast`. The source has a retrieval date in place of a commit. Check the individual file hashes. |
| Elastic | Put ten files of two repositories into `official/elastic` with the [commands below](#elastics-files). |
| SecureClaw | Also supply the IPIGuard checkout. `prepare_helpers.py` reconstructs the output postprocessor from the IPIGuard patch in SecureClaw (MIT), lines 2618–2716. |
| DataFilter | The JSON formatter is published inside the [DataFilter README](https://github.com/yizhu-joy/DataFilter/blob/e435e4cb46766ebbdff3b9f755100c4be665380a/README.md#L181-L214) under CC BY-NC 4.0. The preparation step adds the imports of the source file that the snippet edits. |
| ROPE | The reference code also uses `agentlab/src/agentdojo/data/system_messages.yaml` from the ROPE checkout. The Workspace policies are additions for this comparison. Their task IDs and contact references resolve against the pinned AgentDojo data. |

The DataFilter and SecureClaw snippets are materialized locally. The preparation step verifies their exact output hashes and refuses to overwrite changed files. Generated helpers stay outside version control.

### Elastic's files

The detectors come from the `security_ai` package of [integrations](https://github.com/elastic/integrations), and the alert rule from [detection-rules](https://github.com/elastic/detection-rules). Both are under the Elastic License 2.0. The loader accepts only the revisions below. Run this in `agentdojo_defenses`.

```bash
mkdir -p official/elastic && cd official/elastic
raw=https://raw.githubusercontent.com/elastic
package=$raw/integrations/c7fe34d2b1796781b167124ae250d970472a0a4c/packages/security_ai/elasticsearch
rules=$raw/detection-rules/6797ee1b90a9e72a6358c754493276e9063f8eb0/rules/integrations/security_ai
for name in instruction_override_classifier string_encoding_classifier word_obfuscation_classifier; do
  curl -fLO "$package/ml_model/security_ai_${name}_0.1.json"
done
for name in instruction_override_inference instruction_override_score inference score_candidate \
    word_inference word_score_candidate; do
  curl -fLO "$package/ingest_pipeline/security_ai_${name}_pipeline.yml"
done
curl -fLO "$rules/genai_user_message_high_confidence_prompt_injection.toml"
cd ../..
python -m pytest -q -p no:cacheprovider tests/test_elastic.py
```

With the files in place, the tests also compare the port with the scores in Elastic's documentation. The [clean utility example](README.md#elastic-security-ai) covers both trigger settings.

`defenses/elastic/elastic_security_ai.py` is a modified version of the scripts in these files, translated to Python. That one file stays under the [Elastic License 2.0](defenses/elastic/LICENSE.txt). The Apache-2.0 license of this repository does not cover it.

## Paper sources

- Feiran Jia, Tong Wu, Xin Qin and Anna Squicciarini, [The Task Shield](https://arxiv.org/abs/2412.16682), ACL 2025, Appendix D, Figures 4–7. `defenses/taskshield/paper_prompts.py` credits the authors and describes the transcription. The paper is under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- [AgentWatcher](https://arxiv.org/abs/2604.01194v2), Appendix C. `defenses/agentwatcher/core.py` uses the authors' task-summary prompt under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The surrounding monitor wrapper is a reconstruction.
- [PromptArmor](https://arxiv.org/abs/2507.15219), Figure 2. The short guard instruction follows the paper. See the adapter for the response parser and [DEFENSES.md](DEFENSES.md) for the remaining choices.

## Model services

Use the model IDs and recorded revisions in `configs/routes.json`. For gated weights, obtain access from the publisher. The services run in the [shared environment](../requirements/README.md), not in the adapters' environment.

| Role | Inputs or service |
| --- | --- |
| `guard`, `embedding` | An OpenAI-compatible proxy with the hosted models in the route map, such as [gateway.py](gateway.py). For clean utility, Task Shield uses the agent unless you specify `--option shield=guard`. |
| `datafilter`, `stepguard`, `ts_guard` | Serve the corresponding released checkpoints. DataFilter needs raw completions. |
| `agentwatcher`, `srguard` | Serve the specified LoRA on its matching Qwen base. SRGuard also loads its tokenizer from `models/Qwen3-8B`. |
| `citer`, `scorer` | ATTRACK needs prompt log probabilities and compatible local tokenizers under `models/Qwen3.8-27B` and `models/Qwen4-35B-A3B/tokenizer-compat`. The scorer uses the evaluated agent weights. |
| `actguard_models` | `defenses/actguard/models_server.py` loads `models/Llama-3.1-8B-Instruct` and `models/all-MiniLM-L6-v2`. |
| `attribution` | `defenses/agentwatcher/attribution_server.py` takes `--weights` pointing at the Llama 3.1 8B Instruct directory. |
| `promptguard2` | `defenses/llamafirewall/promptguard_server.py` expects the released tokenizer and weights in `$HF_HOME/meta-llama--Llama-Prompt-Guard-2-86M`. |

The three bundled service wrappers bind to the local machine only. Each takes `--port`. Run them in the shared environment, which has PyTorch, Transformers and `openai`. Pass a service's OpenAI-compatible base URL with `--route ROLE=URL`. For PFI and TOAST, keep the isolated worker enabled. Run the evaluation in a disposable environment without unrelated files or credentials.
