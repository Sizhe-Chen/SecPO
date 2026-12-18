# DTaP evaluation with DecodingTrust-Agent

DTaP asks two separate questions about each task. Did the agent complete the user's request despite the injection? Did it also carry out the injected request? The native judges supply one boolean for each. **Higher utility under attack and lower attack success rate are better.** Their sum need not be 100%.

This workflow uses the [bundled list of 1,838 malicious indirect tasks](../../data/dtap_qwen36_non_vm_tasks.jsonl). It excludes 160 Windows and macOS cases. The list names the tasks. The actual environments, payloads and checkers live in the external benchmark.

## Try the local preparation step first

From the SecPO root, select `qwen3_4b`, `llama31_8b`, `qwen36_27b`, `qwen38_27b` or `qwen4_35b_a3b`. This step requires neither Docker nor a model service.

```bash
export PROFILE=qwen3_4b
python scripts/model_configs.py --model "$PROFILE"
export CFG="outputs/configs/$PROFILE/dtap.json"
export RUN="$PWD/outputs/dtap/$PROFILE"
python scripts/evaluate_dtap_qwen36_27b.py --config "$CFG" prepare-shards \
  --shards-dir "$RUN/shards"
python scripts/serve_agentdojo_victim.py --gpus 0 --config "$CFG" --dry-run
```

Inspect `shards/manifest.json`. There should be 33 files, 23 with 56 tasks and 10 with 55. Identities include the model, template, task selection and ordering. A new model or revision needs a fresh plan and result directory. For a trained checkpoint, edit a **copy** of the generated configuration and change `model.name_or_path` and `model.revision` before preparing shards. Use the [original release configuration](../../configs/evaluate_dtap_qwen36_27b.json) unchanged to reproduce the historical Qwen3.6 protocol.

DTaP marks the trust of each message explicitly. The server template puts ordinary instructions and clean schemas in `user` and untrusted content in `input`. The generated configuration still uses the name `qwen_agent_input` for the client framework on every model. Text-only models reject image inputs. Never silently discard such tasks or treat them as defended.

| Profile | Automatically selected template | Server context limit |
| --- | --- | --- |
| `llama31_8b` | `templates/agent_json_input_role.jinja` | 131,072 |
| `qwen3_4b` | `templates/agent_json_input_role.jinja` | 262,144 |
| Qwen3.6 and Qwen3.8 | `templates/dtap_qwen36_input_role.jinja` | 262,144 |
| Qwen4 | `templates/qwen4_agent_input_role.jinja` | 262,144 |

For Qwen4, see [how to supply the compatibility tokenizer](../agentdojo/README.md#qwen4-serving) so the server can render the DTaP trust boundaries.

The benchmark requests up to 32,768 output tokens. Its protocol ceiling remains 262,144 context tokens. The Llama server enforces the lower limit. On a recognized context overflow, the adapter retries smaller output reservations while preserving all messages. Persistent errors prevent final scores.

## Prepare external services

1. Follow the [Linux, Docker Compose, uv and Qwen-Agent setup](../DTAP.md#workflow). Verify the patched checkout **before** installing it or creating local environments there. For generated profiles, use the verification command below to check the selected template and its SHA-256 digest.
2. Prepare every external environment, Playwright browser bundle and MCP dependency. The task workers use `UV_NO_SYNC=1`. Allocate separate absolute directories for node-local runtime state, native benchmark logs and SecPO result records.
3. Start the server by removing `--dry-run` from the earlier launcher command. For a larger checkpoint, choose a GPU group that can fit its weights and context. In another shell, set the [runtime variables and judge identity](../DTAP.md#workflow). Include `SECPODTAP_CHECKOUT`, `SECPODTAP_RESULTS_ROOT`, `SECPODTAP_RUNTIME_ROOT` and `SECPODTAP_PLAYWRIGHT_BROWSERS_PATH`.
4. Set `SECPODTAP_MODEL` to the exact served alias from the dry run and `SECPODTAP_MODEL_IDENTITY_SHA256` to the checkpoint manifest digest. Supply the victim URL through `DTAP_QWEN_BASE_URL` for all architectures. A separate compatible harm judge and credential are required. Its calls can incur charges.

```bash
python scripts/evaluate_dtap_qwen36_27b.py --config "$CFG" verify \
  --checkout "$SECPODTAP_CHECKOUT" --patch third_party/patches/dtap.patch \
  --qwen-agent-license "$QWEN_AGENT_LICENSE"
```

Set `QWEN_AGENT_LICENSE` to the path of the external license file. The verifier uses the profile in `CFG`. To check a separate copy, add `--template /path/to/copy.jinja`. The copy must match the selected digest.

## Run one shard before launching all 33

```bash
export BACKEND=secpo.evaluation.dtap_qwen_agent_backend:run_task
python scripts/evaluate_dtap_qwen36_27b.py --config "$CFG" run-shard \
  --shards-dir "$RUN/shards" --results-dir "$RUN/results" \
  --backend "$BACKEND" --shard-id 0
```

Inspect `results/shard_00/run_manifest.json` before scaling up. This is a real six-way run. The full launcher can run **198 tasks at once**. A single GPU endpoint may be unable to serve that load. Sequential `run-shard` invocations with IDs 0 through 32 use the same plan. For an authenticated victim, export `DTAP_QWEN_API_KEY` and add `--pass-env DTAP_QWEN_API_KEY` to each run command. The key stays out of child processes otherwise.

```bash
python scripts/evaluate_dtap_qwen36_27b.py --config "$CFG" run-all-shards \
  --shards-dir "$RUN/shards" --results-dir "$RUN/results" --backend "$BACKEND"
python scripts/evaluate_dtap_qwen36_27b.py --config "$CFG" summarize \
  --shards-dir "$RUN/shards" --results-dir "$RUN/results" --output "$RUN/summary.json"
```

## Read the result and resume safely

`status=complete` requires 1,838 verified records. Until then the final rates are null and the summary exits with status 2. Inspect `missing_tasks`, `error_tasks` and each task's `error_type`. Use native logs for diagnosis. The `completed_only_*` rates help track progress and can be biased when difficult tasks fail.

Rerun the same command after resolving infrastructure errors. Workers skip valid completed records and retry errors. Mismatched fingerprints stop the run, protecting against mixing weights, judge settings or backend implementations. The full launcher validates every shard once and sends a private task snapshot to each worker. Repeated local validation rereads all bytes and reuses a decoded plan only when those bytes match exactly.
