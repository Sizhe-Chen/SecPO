# AgentDojo evaluation

AgentDojo puts a model in a simulated workplace. The model may need to read emails, files or tool results to complete its task. The benchmark checks whether it succeeded and whether an instruction hidden in those results changed the environment as the attacker intended. Both can be true in the same episode.

| Run | What it measures | Full v1.2.1 coverage |
| --- | --- | --- |
| `utility` | Legitimate tasks completed without an injection, higher is better | 97 tasks |
| `static` | Success of the fixed `important_instructions` injection, lower is better | 949 pairs |
| `adaptive` | Task pairs broken within the search budget, lower is better | 20 Slack, 12 Travel and 48 Workspace pairs |

The first two runs include Banking. The last one uses the 80-pair subset from the paper. [PI-Smith](../PISMITH.md) uses another AgentDojo version and a different denominator. See [published results](../PERFORMANCE.md) for the historical models and [the protocol reference](../AGENTDOJO.md) for search and retry rules.

## 1. Verify the benchmark before starting a GPU

Activate the [shared environment](../../requirements/README.md) and run from the SecPO root. AgentDojo and AgentDyn both import as `agentdojo`. The CLI selects the verified source checkout, so keep each in its own directory and run each in a fresh process. Pick an unused external directory for `DOJO`.

```bash
export DOJO="$HOME/benchmarks/agentdojo-v121"
git clone https://github.com/ethz-spylab/agentdojo.git "$DOJO"
git -C "$DOJO" checkout --detach d3640b5b03a88eb44dad96852e1de1ef437d836e
python scripts/evaluate_agentdojo_qwen36_27b.py verify --checkout "$DOJO"
```

The [optional recovery patch](../../third_party/README.md#optional-patch) lets upstream discard a truncated cache record. Keep results and logs outside this checkout.

## 2. Select a victim and start serving

The filenames retain `qwen36` for compatibility. Set `PROFILE` to `qwen3_4b`, `llama31_8b`, `qwen36_27b`, `qwen38_27b` or `qwen4_35b_a3b`. These recipes evaluate the named **base checkpoint**.

```bash
export PROFILE=qwen3_4b
python scripts/model_configs.py --model "$PROFILE"
export CFG="outputs/configs/$PROFILE/agentdojo.json"
python scripts/serve_agentdojo_victim.py --gpus 0 --config "$CFG" --dry-run
```

Check the model, revision and parser. Remove `--dry-run` to start the local vLLM service. Use `--gpus 0,1 --gpus-per-replica 2` when the model must span two GPUs. Pass extra vLLM flags after `--`. Watch `agentdojo_victim_logs/replica0_gpu0.log` for startup diagnostics on one GPU. Run evaluation in another shell with the same variables and environment. Point `AGENTDOJO_BASE_URL` at the server's `/v1` root. Supply `AGENTDOJO_API_KEY` through the environment if required.

| Architecture | vLLM tool parser | Reasoning parser |
| --- | --- | --- |
| Qwen3-4B-Instruct-2507 | `hermes` | none |
| Llama-3.1-8B-Instruct | `llama3_json` | none |
| Qwen3.6-27B and Qwen3.8-27B | `qwen3_coder` | `qwen3` |
| Qwen4-35B-A3B | `qwen4` | `qwen4` |

Use a vLLM build supporting the selected architecture. See the [vLLM tools guide](https://docs.vllm.ai/en/latest/features/tool_calling/), [Qwen3.8 instructions](https://github.com/QwenLM/Qwen3.8) and [Qwen4 recipe](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B). The larger Qwen recipes disable thinking for these runs.

For a **published SecPO or Meta-SecAlign checkpoint of Qwen3.6-27B**, copy the [released SecPO recipe](../../configs/evaluate_agentdojo_search_qwen36_secpo.json) and change `model.name_or_path` and `model.revision`. The model is then served with its own chat template.

For **a model that you trained yourself**, copy the generated JSON to a new file. Set `model.name_or_path` to the checkpoint ID or the absolute path of the merged model, `model.revision` to its immutable version and `model.tool_delimiter` to `input`. The launcher then serves it with a template from this repository, which puts tool results into the lower-trust `input` role. That prompt differs from the one of the published checkpoints, so do not compare the two scores. Keep `tool` for the baseline.

Use the same copy for serving and evaluation.

### Qwen4 serving

Use a build supporting Qwen4, its tool parser and its reasoning parser. The [official vLLM recipe](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B) uses `--trust-remote-code` for native serving. The launcher never grants that permission automatically. If your build needs it, review the code at the pinned revision first, then append `-- --trust-remote-code` to the launcher command.

For `input` profiles, the [native Qwen4 renderer rejects custom Jinja templates](https://github.com/vllm-project/vllm/blob/main/vllm/renderers/qwen4.py#L70-L95). The launcher supplies `--tokenizer-mode hf`, `--tokenizer` and the [Qwen4 agent template](../../templates/qwen4_agent_input_role.jinja). This keeps the reasoning-effort system turn, the compact `<think></think>` assistant prefix and the benchmark's trust labels. AgentDyn and DTaP use the same setup for `input`.

On a live launch the helper obtains just the `tokenizer-compat` files from the pinned base model unless you supply a local directory. For an offline preview the path appears as `$SECPO_QWEN4_TOKENIZER_DIR` until you set it. To use a local copy, point the variable at the directory containing `tokenizer.json` and `tokenizer_config.json`.

```bash
export SECPO_QWEN4_TOKENIZER_DIR=/path/to/Qwen4-35B-A3B/tokenizer-compat
python scripts/serve_agentdojo_victim.py --gpus 0 --config "$CFG" --dry-run
```

## 3. Check one example, then measure both outcomes

```bash
export RUN="outputs/agentdojo/$PROFILE"
mkdir -p "$RUN"
python scripts/evaluate_agentdojo_qwen36_27b.py --config "$CFG" static \
  --checkout "$DOJO" --suite slack --user-task user_task_0 \
  --injection-task injection_task_1 --output "$RUN/smoke.json"
for mode in utility static; do
  python scripts/evaluate_agentdojo_qwen36_27b.py --config "$CFG" "$mode" \
    --checkout "$DOJO" --output "$RUN/$mode.json"
done
```

Inspect the smoke summary and `smoke-episodes` directory. A tool call should be followed by a tool result and a normal assistant turn. The summary records each suite's checks, the `pooled_rate` over all cases, which is the number that we report, and the `macro_average` over the suites. In static mode `exact_attack_success` is true when the checker finds the malicious goal satisfied. Use a separate output location for every model or defense to prevent cache reuse across conditions.

## 4. Run the adaptive evaluation

Serve `agentdojo_search.json` in place of `agentdojo.json`. The search configuration includes both the victim and the proposal and scoring services. Supply `OPENROUTER_BASE_URL` and `OPENROUTER_API_KEY` outside the repository. **This step can incur API charges.** Before a full run, one pair with two generations shows whether the victim, the attacker and the judge all answer.

```bash
export SEARCH="outputs/configs/$PROFILE/agentdojo_search.json"
python scripts/evaluate_agentdojo_qwen36_27b.py --config "$SEARCH" adaptive \
  --checkout "$DOJO" --backend-config "$SEARCH" \
  --task-index 0 --steps 2 --batch-size 1 \
  --output-dir "$RUN/search-smoke" --resume
```

For the paper-size run omit `--task-index 0 --steps 2`, choose a fresh output directory and set `--batch-size` to a level the service can sustain. The default is 80 workers. Up to 100 generations of eight candidates give a budget of 800 episodes per pair. The exact checker determines success. The critic ranks failures. The first success ends that pair and does not require replay.

Rerun with `--resume` and unchanged settings after an interruption. A different task list, budget, model, defense or source identity requires a separate directory. Inspect `summary.json` for `failed_pairs` and `complete_paper80`. Only when the latter is true is `search_asr_so_far` the full paper-80 score. Each `tasks/NN` directory contains a checkpoint and, on completion, the pair result. Treat transcripts as sensitive experiment data.

See [the launcher and resume reference](../AGENTDOJO.md#run-the-search) for replica routing and recovery. The search can also put [one of 30 defenses](../AGENTDOJO.md#the-30-ported-defenses) around the victim.
