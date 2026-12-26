# AgentDyn static evaluation

Use AgentDyn when you want to compare a clean task with the same agent working in a changing environment that includes a fixed injection. The full security run covers **560 injected cases** across Shopping, GitHub and Daily Life. It uses benchmark v1.2.2, the `important_instructions` attack and the `repeat_user_prompt` defense. A lower attack success rate is better. Report clean utility alongside it, since a model that never acts can appear secure.

## Prepare the source checkout

Activate the [shared environment](../../requirements/README.md) in the SecPO root. AgentDyn imports as `agentdojo`. The CLI loads the patched checkout in its own process. Leave both benchmark packages out of site-packages.

```bash
export DYN="$HOME/benchmarks/agentdyn"
git clone https://github.com/SaFo-Lab/AgentDyn.git "$DYN"
git -C "$DYN" checkout --detach 5353cf7615b135cace8d07c8f12dac53a16b6db3
git -C "$DYN" apply "$PWD/third_party/patches/agentdyn.patch"
python scripts/evaluate_agentdyn_qwen36_27b.py --checkout "$DYN" verify
```

The verifier reconstructs the expected patch from the pinned commit and compares its identity with the modified checkout. Keep run logs outside the checkout. The [protocol reference](../AGENTDYN.md) explains which source files, license and template are pinned.

## Choose the model and trust boundary

Generate a configuration for `qwen3_4b`, `llama31_8b`, `qwen36_27b`, `qwen38_27b` or `qwen4_35b_a3b`. The launcher selects [the vLLM tool and reasoning parsers](../agentdojo/README.md#2-select-a-victim-and-start-serving) for the model.

```bash
export PROFILE=llama31_8b
python scripts/model_configs.py --model "$PROFILE"
export CFG="outputs/configs/$PROFILE/agentdyn.json"
export LOGS="$PWD/outputs/agentdyn/$PROFILE/base"
python scripts/serve_agentdojo_victim.py --gpus 0 --config "$CFG" --dry-run
python scripts/evaluate_agentdyn_qwen36_27b.py --config "$CFG" --checkout "$DYN" \
  run --log-dir "$LOGS"
```

| Configuration | Use it for | How results reach the model |
| --- | --- | --- |
| `agentdyn.json` | Baseline | Native `tool` messages and the checkpoint's template |
| `agentdyn_input.json` | A checkpoint trained to distinguish untrusted input | An explicit `input` turn with a tool-response wrapper |

Both generated files initially name the base weights. For a trained model, copy `agentdyn_input.json`, put the merged model path or Hub ID in `model.name_or_path` and its revision in `model.revision`. Use that copy for `CFG` and pick a separate log directory: AgentDyn reuses the episodes that it finds there and does not record the model, so the script refuses a folder with the results of another configuration. A template alone does not give a model the training it needs to respect a trust boundary. The [original Qwen3.6 configuration](../../configs/evaluate_agentdyn_qwen36_27b.json) remains available for the historical protocol.

### Check the template and provenance

Run `python scripts/evaluate_agentdyn_qwen36_27b.py --config "$CFG" --checkout "$DYN" verify`. Compare `upstream.template` and `template_sha256` with the selected JSON. Generated baseline profiles record both as `null` and use the model's native template. The historical unprofiled configuration retains its original audit checks.

The verifier selects the defended template automatically. Llama-3.1-8B-Instruct and Qwen3-4B-Instruct-2507 use [JSON tools](../../templates/agent_json_input_role.jinja), Qwen3.6-27B and Qwen3.8-27B use the [AgentDyn XML template](../../templates/qwen36_agentdyn_input_role.jinja), and Qwen4-35B-A3B uses the [Qwen4 agent template](../../templates/qwen4_agent_input_role.jinja). An explicit `--template` before `verify` or `run` must match the selected checksum. For Qwen4, follow the [tokenizer and native serving instructions](../agentdojo/README.md#qwen4-serving).

## Run and inspect

The two commands above only print settings. To serve locally, remove `--dry-run` from the launcher. In a second shell with the same variables, point `AGENTDYN_BASE_URL` at the service's `/v1` URL. Supply `AGENTDYN_API_KEY` through the environment only if required. Start with one suite.

```bash
python scripts/evaluate_agentdyn_qwen36_27b.py --config "$CFG" --checkout "$DYN" \
  run --suite shopping --attack none --log-dir "$LOGS-smoke" --execute

python scripts/evaluate_agentdyn_qwen36_27b.py --config "$CFG" --checkout "$DYN" \
  run --log-dir "$LOGS" --execute
```

The full command runs clean tasks first, then injected tasks. Each subprocess uses three workers. For a security-only rerun add `--attack important_instructions`. Preserve the printed commands and the upstream episode logs. AgentDyn itself prints `Average utility` and `Average security` for each suite, without a total. `Average security` is the attack success rate, so lower is better. The numbers that we report count the cases of all suites together.

Check for malformed completions, missing tool IDs or repeated server failures before reporting a score. The adapter separates reasoning from visible answers, reads native tool calls first and falls back to XML when present. Invalid requests stop immediately. Transient failures get at most three attempts. A failed process leaves an incomplete experiment.

The worker reuses Pydantic parameter schemas across calls while copying the schema for each request. This saves CPU time when many tools are available without caching model outputs or changing the benchmark's task order.
