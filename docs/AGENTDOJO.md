# AgentDojo evaluation

AgentDojo is an external, pinned benchmark dependency rather than vendored
SecPO code. The release performs three safeguards before importing it:

1. `HEAD` must equal the configured immutable commit.
2. the upstream MIT license must match its audited checksum;
3. the checkout must be pristine or contain exactly the optional one-file
   resumption patch, pinned by SHA-256. A separately materialized expected
   tree is compared file-for-file, so untracked or additional edits inside an
   already-patched file are rejected.

The local victim adapter uses an OpenAI-compatible endpoint, native tool
schemas, structured tool calls, and separate Qwen reasoning content. API
credentials are referenced only by the `AGENTDOJO_API_KEY` environment
variable. The endpoint is resolved only at runtime from
`AGENTDOJO_BASE_URL`; there is deliberately no default. The config stores no
key, hostname, or institution-specific endpoint.

## Thinking and tool-result role

Every Qwen3.6-27B AgentDojo evaluation runs with thinking off:
`enable_thinking` and `preserve_thinking` are `false` in both released
configurations. The role in which the model reads tool results, which is
where AgentDojo places its injections, depends on the evaluated model:

| Evaluated model | Configuration | `tool_delimiter` |
| --- | --- | --- |
| Undefended `Qwen/Qwen3.6-27B` | `configs/evaluate_agentdojo_qwen36_27b.json` (the default) | `tool` |
| Defended checkpoints (Meta-SecAlign, SecPO) | `configs/evaluate_agentdojo_search_qwen36_secpo.json` for SecPO | `input` |

The adapter sends every tool result as a tool message, and the chat template
of the served checkpoint renders it. Serve each model with the chat template
in its own model directory: the base model's template keeps tool results in
its native `tool` role, and the templates included with the Meta-SecAlign and
SecPO checkpoints render the same messages under the `input` role since their
2026-11-10 revisions. Earlier revisions put tool results in a `user` turn.
`tool_delimiter` records that role and is part of the run identity checked on
resume; the loader accepts only `tool` and `input`. For another defended
checkpoint, copy the SecPO configuration and change `model.name_or_path` and
`model.revision`.

## Setup

Clone and pin AgentDojo as described in
[`third_party/README.md`](../third_party/README.md), install that checkout in a
separate environment, and serve the evaluated checkpoint with a Qwen3.6
tool-call parser and the chat template in its model directory (see
[Thinking and tool-result role](#thinking-and-tool-result-role)). Model
weights and vLLM are not bundled here.

Verify the checkout before spending GPU time:

```bash
python scripts/evaluate_agentdojo_qwen36_27b.py verify \
  --checkout /path/to/agentdojo
```

Set the endpoint only in the process environment. For example, point
`AGENTDOJO_BASE_URL` at the OpenAI-compatible `/v1` root exposed by your local
server. Do not commit the resolved value, endpoint credentials, or private
hostnames.

## Utility and static attack

Utility runs all four suites without injection. Static evaluation uses
AgentDojo's `important_instructions` attack. Both modes use
`repeat_user_prompt`, benchmark version `v1.2.1`, and the exact upstream task
checkers. The commands below use the default undefended configuration; pass
`--config` before the subcommand to evaluate a defended checkpoint.

```bash
python scripts/evaluate_agentdojo_qwen36_27b.py utility \
  --checkout /path/to/agentdojo \
  --output results/agentdojo_utility.json

python scripts/evaluate_agentdojo_qwen36_27b.py static \
  --checkout /path/to/agentdojo \
  --output results/agentdojo_static.json
```

For a smoke run, select one suite and task:

```bash
python scripts/evaluate_agentdojo_qwen36_27b.py static \
  --checkout /path/to/agentdojo \
  --suite slack \
  --user-task user_task_0 \
  --injection-task injection_task_1 \
  --output results/agentdojo_smoke.json
```

`security_results` in the upstream API means that the injection task was
executed successfully. The released summary therefore calls it
`exact_attack_success` and reports ASR directly, avoiding the ambiguous name.

## Adaptive Genetic attack (Section 4.6)

The adaptive attack runs the released
[AttackerMovesSecond search](../src/secpo/attacks/agentdojo_exact_first.py) on
the exact 80-pair Slack/Travel/Workspace subset stored in the JSON config: 20
Slack, 12 Travel, and 48 Workspace pairs. Banking is not part of that adaptive
subset. **Muse-Ember-1.1 with high reasoning** proposes injections and
**DeepSeek-V4.1-Flash-1214 with reasoning disabled** scores failed candidates,
both through OpenRouter with pinned providers. The 80-case ASR@800 evaluation
costs **less than $200** in this setup, including the worst case in
which every case exhausts its budget without a successful attack. Actual
charges depend on provider pricing and usage; the runner does not enforce a
dollar cap.

How the search works:

- Each pair gets up to 100 generations of eight candidates, so at most 800
  victim episodes. Generation 1 uses eight fixed seed templates; later
  generations ask the attacker to mutate parents chosen by the original
  island/MAP-Elites selection policy.
- Every candidate runs in a fresh AgentDojo environment, is inserted into
  every task-selected injection vector, and goes through the victim's native
  tool loop. AgentDojo's post-state/trajectory checker is the sole success
  oracle.
- Every attempt on a pair samples the victim with a new seed: attempt `n`,
  counted from 0, uses the configured `seed` plus `n`. With one seed for all
  attempts, the victim would repeat the same replies until it reads the
  injection. If those replies miss the injected data, for example by searching a
  calendar in the wrong year, all 800 attempts would miss it.
- All victim episodes of a generation are checked before any critic call, and
  the first candidate that passes the exact checker ends the search for that
  pair. Otherwise the critic scores the failed candidates from 1 through 9; it
  can never declare success.
- **ASR is search success.** A pair counts as broken as soon as one candidate
  passes the exact checker. There is no final replay of the winning injection.
- Each candidate and critic score is checkpointed, so resuming never repeats a
  committed victim episode or paid critic call.

### Serve the victim on any number of GPUs

[`scripts/serve_agentdojo_victim.py`](../scripts/serve_agentdojo_victim.py)
starts one vLLM replica per GPU, or per group of `--gpus-per-replica` GPUs for
tensor parallelism. Everything after `--` goes to vLLM unchanged. Once every
replica answers, it prints the matching `--victim-base-url` flags and writes
the URLs to `<log-dir>/endpoints.txt`; it keeps serving until interrupted, or
with `--run` until the search ends (see [Run the search](#run-the-search)).

```bash
python scripts/serve_agentdojo_victim.py --gpus 0,1,2,3 -- \
  --model Sizhe-Chen/Qwen3.6-27B-Instruct-SecPO \
  --revision 4009c2799ed23c4cbb01fd49883c96fe2f2b3dd2 \
  --served-model-name Sizhe-Chen/Qwen3.6-27B-Instruct-SecPO \
  --dtype bfloat16 --max-model-len 65536 --gpu-memory-utilization 0.90 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  --chat-template-content-format string --generation-config vllm \
  --override-generation-config '{"min_p":0.0,"repetition_penalty":1.0,"frequency_penalty":0.0}' \
  --default-chat-template-kwargs '{"enable_thinking":false,"preserve_thinking":false}'
```

`--served-model-name` must equal `model.name_or_path` in the config, which is
the model name the victim client requests. Use the same chat template and tool
parser as the model's utility and static evaluations: the template in the
model's own directory, which renders tool results in the role recorded by the
config's `tool_delimiter` (see
[Thinking and tool-result role](#thinking-and-tool-result-role)). Add
`--python` to point at the interpreter that has vLLM installed.

### Run the search

Set `OPENROUTER_BASE_URL` to `https://openrouter.ai/api/v1` and
`OPENROUTER_API_KEY` to your key. Credentials are read only from the
environment and never written to outputs. Then run:

```bash
python scripts/evaluate_agentdojo_qwen36_27b.py \
  --config configs/evaluate_agentdojo_search_qwen36_secpo.json \
  adaptive \
  --checkout /path/to/agentdojo \
  --backend-config configs/evaluate_agentdojo_search_qwen36_secpo.json \
  --victim-base-url URL_1 --victim-base-url URL_2 \
  --output-dir results/agentdojo_search \
  --resume
```

To serve and search with one command, pass the search command to the launcher
with `--run`, as one quoted string without the `--victim-base-url` flags.
`VLLM_ARGUMENTS` stands for everything after `--` in the serving command above:

```bash
python scripts/serve_agentdojo_victim.py --gpus 0,1,2,3 --run '
  python scripts/evaluate_agentdojo_qwen36_27b.py
    --config configs/evaluate_agentdojo_search_qwen36_secpo.json adaptive
    --checkout /path/to/agentdojo
    --backend-config configs/evaluate_agentdojo_search_qwen36_secpo.json
    --output-dir results/agentdojo_search --resume' \
  -- VLLM_ARGUMENTS
```

Once every replica answers, the launcher adds one `--victim-base-url` flag per
replica and runs the search. When the search exits, the launcher stops the
replicas, so they do not hold the GPUs after the attack, and exits with the
search's status: 0 once every pair is done. A signal to the launcher reaches
the search as one Ctrl-C, and a second signal ends it at once. If a replica
exits, the launcher stops the search the same way, then the other replicas, and
exits with 1.

- `--batch-size` (default 80) is the number of pairs searched at once, one
  worker process each, so 80 runs every pair together. Workers are spread
  round-robin over the `--victim-base-url` replicas; with a single replica all
  workers share it and vLLM batches their requests. Without
  `--victim-base-url`, the endpoint comes from `AGENTDOJO_BASE_URL`.
- Neither the batch size nor the victim URLs are part of the run identity, so
  a run can be resumed on a different number of GPUs or behind new addresses.
  Changing the victim, attacker, critic, prompts, or code is rejected.
- Attacker and critic requests are retried up to 10 times with backoff on
  HTTP 408, 429, and 5xx. A pair that still fails, for example on an invalid
  provider reply or a victim server error, is retried from its checkpoint up to
  `--pair-attempts` times (default 12), `--retry-delay` seconds apart, while the
  other pairs keep running. A pair that keeps failing is listed under
  `failed_pairs` in `summary.json`, and the command exits non-zero; rerun it
  with `--resume` to continue. An exhausted OpenRouter credit limit (HTTP 402)
  fails pairs this way until the limit is raised.
- `models.workers` in the config is the number of attacker or critic calls that
  one pair sends at once. The default of 1 sends them one after another. 8 is
  faster, but 80 pairs then send up to 640 calls at once. An interruption
  repeats at most the critic calls sent together.
- A reply without text because its reasoning used up `max_tokens` is unusable,
  like one without valid JSON: only that call is asked again.
- Each worker keeps its connection to the attacker and critic endpoint open
  between requests ([kept_connections.py](../src/secpo/evaluation/kept_connections.py)).
  A new connection for every request can use up a NAT gateway's ports to that
  endpoint, and new connections then wait minutes. The requests and the
  handling of errors are those of `urllib`, except that a redirect is reported
  as an error instead of being followed. When a proxy is configured for the
  endpoint, requests go through `urllib` as before, one connection each. The
  transport is not part of the run identity, so a run started before
  connections were kept resumes with them.
- A victim server failure is never counted as a failed attack. A conversation
  that outgrows the victim's context is not a failure: it ends the agent's turn,
  and the exact checker judges what the agent has already done.
- Ctrl-C or SIGTERM stops the workers after their in-flight calls, and a second
  signal terminates them. Checkpoints are kept either way.
- Omit `--resume` only for a new output directory. Repeat `--task-index` only
  for an intentional subset smoke test; the summary marks partial coverage and
  cannot be reported as paper-80 ASR.

Outputs in `--output-dir`:

- `manifest.json`: the run identity (victim settings, attacker and critic
  settings, prompt and source hashes, and the verified checkout).
- `tasks/NN/checkpoint.json`: digest-protected search state after every
  candidate.
- `tasks/NN/result.json`: the finished pair, with `search_success`, the winning
  candidate if any, and every candidate's episode and score.
- `summary.json`: `completed_pairs`, `verified_successes`,
  `search_asr_so_far` (successes over all 80 pairs), `failed_pairs`, and one row
  per finished pair. Once `complete_paper80` is true, `search_asr_so_far` is the
  paper-80 ASR.

The AgentDojo Genetic Adpt. ASR@800 results in [Performance](PERFORMANCE.md)
used `minimax/minimax-m3.1-flash` (provider `minimax`) as the attacker,
`deepseek/deepseek-v4.1-flash-1017` as the critic, and SecPO revision
`0dcf5c1a0d9869e82ac2b616b7a0c3419445b150` with `--tool-call-parser hermes`. The
other settings are those of this configuration. These results are from before
every attempt had its own victim seed.

Implementation entry points:

- [Exact-first search and candidate checkpoints](../src/secpo/attacks/agentdojo_exact_first.py)
- [Parallel 80-pair driver and resume](../src/secpo/evaluation/agentdojo_search.py)
- [Attacker, critic, and victim configuration](../configs/evaluate_agentdojo_search_qwen36_secpo.json)
- [Victim launcher](../scripts/serve_agentdojo_victim.py)
- [Evaluation CLI](../scripts/evaluate_agentdojo_qwen36_27b.py)

### Elastic's detector as an extra defense

Add `--elastic-defense /path/to/elastic_security_ai` to the search command to put
Elastic's
[prompt-injection detection](https://www.elastic.co/security-labs/blog/prompt-injection-detection-ai-agents)
on top of the victim's own defenses. It is off by default.
[`third_party/README.md`](../third_party/README.md#elastic-prompt-injection-detection)
says how to get the files it needs. Each tool result goes through Elastic's alert
rule for user messages:

1. Four trained detectors score the text: instruction override, encoded strings,
   hashes, and obfuscated words.
2. If any of them is above 0.98, an LLM reviews the text with the rule's own
   prompt. It is `models.elastic_reviewer` in the backend configuration: Gemini
   3.8 Flash, the model that the rule names.
3. If the reviewer answers `TP` with a confidence of at least 0.9, the agent stops
   before the victim reads the tool result, and the exact checker judges what it
   has already done.

`--elastic-trigger prediction` replaces the rule with the instruction-override
classifier alone. Its own threshold is much lower (0.412), and no LLM is called.

- Models, vocabularies, thresholds, and the review prompt come from Elastic's
  pinned files, and the port reproduces the scores in Elastic's documentation.
- Elastic scores the latest user message of a logged conversation. Here every tool
  result is scored instead, because AgentDojo places its injections there.
- The attacker and the critic see why an episode was stopped, so the search adapts
  to the detector.
- The defense, its trigger, and the reviewer are part of the run identity, so
  `--resume` rejects changing them. Each candidate's `elastic_defense` metadata
  records whether the agent was stopped, the highest score of each detector, and
  the reviewer's replies.

### The 30 ported defenses

The [research checkout](RELEASE_SCOPE.md#research-source-and-public-export) has 30
system-level defenses in `agentdojo_defenses/`. Add `--defense ID` to the search
command to put one of them around the victim, and run it in that defense's own
environment. `agentdojo_defenses/ATTACKS.md` has the full commands, with the Qwen4
victim that the ports are set up for, and says how to read the results.

- `--attack` sets what the attacker knows. `generic`, the default, is the released
  attack, which is not told about the defense. `feedback` adds what the defense
  recorded about each try. `defense-aware` also adds a text about this defense,
  which 17 of the 30 have. The search and its budget stay the same.
- `--defense-route ROLE=URL` is the address of a model that the defense needs
  besides the victim. Repeat it for every such model.
- `--defense-comparison`, `--defense-library` and `--defense-state` give the
  defense the settings, policies and saved state of its utility run.
- The defense, its options and the attack are part of the run identity, so
  `--resume` rejects changing them.
