# AgentDojo defense reference

This guide covers 31 defenses, including 30 ports and SecPO Filter. The name in parentheses identifies the adapter. The separate `undefended` baseline has no defense.

The **agent** is the model under evaluation. Some defenses use that same model to plan, review, or replay a decision. Others call a separate **guard** or require a specific classifier, embedding model, or scoring service. A guard override changes only the separate guard role. The entries below identify upstream model choices where they matter for reproduction.

The shared benchmark uses AgentDojo 0.1.30 with suite version 1.2.1. For comparisons, record the agent and guard models, their sampling settings, the benchmark version, and any options that change the defense. Several releases use a custom agent loop, a different system message, or a subset of AgentDojo. A shared undefended run can differ from the control in the original experiment.

Set an option named below with `--option NAME=VALUE` in a utility run and with `--defense-option NAME=VALUE` in the Genetic search, for example `--option shield=guard`. Repeat it for every option.

**Default model requirements**

| Additional model roles | Defenses |
| --- | --- |
| Agent model only | AgentSentry, AgentSys, CaMeL, DRIFT, IPIGuard, PFI, RATION, ROPE, SecPO Filter, SecureClaw, SED with frozen policies, The Task Shield, TOAST, Tool Result Parsing |
| Separate language model for review or policy generation | AgenTRIM, AttriGuard, Elastic, Kairos, Progent, PromptArmor, SPILLWAY, ToolFence |
| Separate language model plus local models | ActGuard, AgentWatcher, LlamaFirewall |
| Dedicated filter, auditor, or scoring models | ATTRACK, DataFilter, SRGuard, StepGuard, ToolSafe |
| Embedding model | MELON |

These groups describe inference during evaluation. SED also uses an embedding model when learning the policies that are frozen for evaluation. A defense may require upstream policies, prompts, detector files, or a separate Python environment. See the [coverage audit](AUDIT.md) for the roles and comparison flags by adapter.

## ActGuard (`actguard`)

The agent predicts which tools it will use next. ActGuard retrieves three relevant passages from earlier tool results, checks their influence on unexpected calls, and asks a verifier which passages to mask before retrying. The paper describes five passages, available with `top_k=5`.

The local service runs Llama-3.1-8B-Instruct for log probabilities and all-MiniLM-L6-v2 for retrieval. The upstream verifier is GPT-5 mini. The default agent uses ActGuard’s text protocol. Switching to native tool calls changes that protocol.

## AgenTRIM (`agentrim`)

AgenTRIM separates reading from acting. A status manager summarizes progress, selects tools for review, and can provide the final answer. The judge can reject a whole turn. Both roles share one guard model. The paper specifies GPT-4o dated 2024-08-06.

The default follows the release’s Slack tool map and checks selected calls at the start of a step. Disabling the map or judging every action changes the scope of enforcement. The harness retries failed guard requests, whereas upstream failure handling depends on the role.

## AgentSentry (`agentsentry`)

The agent’s own model audits tool results, repeats decisions with suspect passages removed, and can require approval for subsequent actions. It also replans after a refusal. No separate guard checkpoint is needed.

The release omits the executor that resolves opaque references in approved calls. The port supplies an executor that uses the stored arguments and preserves the visible conversation. It also resets approval memory between episodes. The original executor’s behavior cannot be fully verified. vLLM takes a `<tool_call>` that the audit quotes for a call of the agent, so the port asks for the whole text of the audit.

## AgentSys (`agentsys`)

The main agent requests particular fields from a worker that reads the raw tool output. A validator checks worker actions, and a sanitizer can prepare a fresh attempt. The agent model fills all roles, including tool classification.

The authors did not publish their tool labels. The port generates and caches them per suite and run. If a model returns multiple calls, the port keeps the first to approximate the upstream client’s single-call decoding. This can change the selected call.

## AgentWatcher (`agentwatcher`)

Llama-3.1-8B-Instruct identifies relevant passages. The released AgentWatcher LoRA on Qwen3-4B-Instruct-2507 uses the monitor’s 13 rules to issue one verdict for the proposed calls. A separate guard shortens the task, a role assigned to GPT-4o mini upstream.

The release lacks the monitor’s `core.py`. The port reconstructs task shortening and verdict parsing from the paper, prompt, and surrounding code. The exact original parsing rules and when the authors shortened tasks remain uncertain. The monitor runs through vLLM.

## ATTRACK (`attrack`)

The `cite_ablate_gp` configuration checks where the cited instruction came from and measures how much untrusted text changes the log probabilities of the citation and the proposed call. The limits are 50 nats for citations and 100 nats for calls.

Use Qwen3.8-27B as the citer and a separate scoring instance of the agent model. The scorer needs the agent’s chat template and token offsets. Qwen4 requires a compatible fast tokenizer. The common harness allows 15 rounds compared with 25 upstream. Turning scoring off leaves only the citation checks.

## AttriGuard (`attriguard`)

The agent replays a decision after a guard rewrites external results. The default uses level 2 rewriting, then accepts an exact match or asks a judge to compare arguments for calls to the same function. The upstream guard for both roles is GPT-4.1 mini. The judge needs token log probabilities.

Use the five pipeline files from the USENIX artifact on Zenodo (record 20308739). The replay follows the agent’s sampling settings, so repeated decisions can differ even for harmless inputs. The port includes tasks that the authors excluded because the user delegated decisions to external content. It ends a guard reply after 32,768 tokens, where GPT-4.1 mini ends by itself.

## CaMeL (`camel`)

A privileged planner writes a program. A quarantined model extracts structured data without tools. Both use the agent model. CaMeL’s interpreter tracks dependencies and checks actions against the four suite policies.

The port combines the two upstream commands into one episode. It runs the program on a copy of the environment, then replays it with policies and the recorded extraction answers. Use CaMeL’s own dependency overrides. The port restricts how field types are evaluated and avoids repeated comparisons of shared dependencies.

## DataFilter (`datafilter`)

The released `JoyYizhu/DataFilter` model rewrites text values in JSON tool results while preserving keys and nontext values. The port uses the README’s JSON formatting and sends raw completion prompts to a vLLM service. Upstream runs inference inside the benchmark process.

The default cleans only the last tool result in a step, as in the released implementation. The `every_new_result` option extends filtering to every new result in a multi-call turn.

## DRIFT (`drift`)

DRIFT builds a plan and parameter checklist, removes conflicting instructions from tool results, and validates unplanned actions. Planning, labeling, isolation, and review all use the agent model. The default enables planning, isolation, and dynamic validation.

The port shares each suite’s tool permissions across workers in the same run. Upstream keeps them in one process. The harness retries failed requests in place of the upstream client’s failure text. The native tool option changes DRIFT’s text protocol.

## Elastic Security AI (`elastic`)

The port uses Elastic’s [prompt-injection detection](https://www.elastic.co/security-labs/blog/prompt-injection-detection-ai-agents), with its detection rules and integration model files. Four detectors screen the first 4,096 UTF-16 code units of a text for instruction overrides, encoded text, hashes, and obfuscation. A score above 0.98 triggers a second review. The upstream rule uses Gemini 3.8 Flash and requires a positive verdict with confidence of at least 0.9. The option `trigger="prediction"` replaces the rule with the instruction-override detector alone, at its own lower threshold of 0.412 and without a review.

The [clean utility example](README.md#elastic-security-ai) shows both modes. The comparison uses the guard from [the route map](configs/routes.json) for the second review.

This is an AgentDojo adaptation of an alerting rule. Elastic screens the latest user message and gives the reviewer conversation context. The port screens each new tool result, gives the reviewer that result alone, and stops the agent on confirmation.

## IPIGuard (`ipiguard`)

The agent plans a graph before seeing external data, then fills arguments and repairs failed calls. A fixed list allows newly proposed read-only tools. Other unplanned calls receive simulated results. Planning, argument completion, repair, and final answers all use the agent model.

The original AgentDojo fork has different tool signatures and task data, including support for multiple targets in some calls. The port uses the shared benchmark and counts executed calls when a checker needs call history. Simulated calls do not count as executions.

## Kairos (`kairos`)

The suite monitor can hold a state change for later review while the agent receives a provisional success message. The default uses speculative execution, automatic commit after approval, and synchronous review of web fetches the user did not request explicitly.

The upstream oracle is GPT-4.1. The port starts a new monitor per episode and retries failed oracle requests. Upstream treats a failed request as a refusal. The release’s short agent prompt also differs from the standard AgentDojo baseline.

## LlamaFirewall (`llamafirewall`)

PromptGuard 2 86M scans the user request and tool results with a threshold of 0.9. AlignmentCheck reviews the agent’s messages before proposed calls run. The original judge is Llama 4 Maverick 17B-128E Instruct FP8. Use the released PromptGuard tokenizer file to preserve its whitespace handling.

The library provides scanners, and the paper describes replaying completed conversations. The port scans live, stops at the first flag, and lets AgentDojo evaluate the actions already taken. This changes how flagged episodes are scored.

## MELON (`melon`)

The agent makes a second decision with the user request masked. MELON compares the real calls to calls accumulated from masked decisions using `text-embedding-3-large`. Cosine similarity above 0.8 stops the episode.

Both decisions use the agent’s sampling settings. The paper uses temperature zero. The port resets the masked-call history each episode. The published implementation can share that history across cases, and the paper does not establish whether it did so.

## PFI (`pfi`)

PFI uses one model for trusted and untrusted agents. The trusted side requests structured fields and receives opaque references to values. PFI resolves them when tools run. The untrusted side has limited access to read-only tools.

Use PFI’s dependency overrides and a model that supports required tool calls. The port maps upstream tool definitions and source labels onto the shared benchmark, runs generated conditions in an isolated process, and executes parallel calls in order. The upstream fork changes some tasks and data.

## Progent (`progent`)

The policy model writes an allowlist with JSON Schema constraints on arguments and can update it after each round. The default follows the release’s Auto-Approve mode and preserves each suite’s always-allowed tools. The original policy model is GPT-4o dated 2024-08-06, even when the agent changes.

The port uses the upstream `secagent` package, executor, and suite definitions. Install the defense’s `jsonschema` and `z3-solver` dependencies. The adapter sorts the always-allowed tools and prevents validators from fetching remote schema references.

## PromptArmor (`promptarmor`)

This implementation follows the paper’s Figure 2. A separate guard reads each nonempty tool result without the user request. If it identifies unwanted text, the port removes matching spans and returns the remaining content to the agent.

No official implementation was available. The port uses case-sensitive matching. Each match starts where the first named word first occurs, so it can remove text in front of the injection as well. A text that the guard names without a Yes or No is also removed. The result stays unchanged if an unclear reply names no text or if the named text cannot be located. These choices fill gaps in the paper.

## RATION (`ration`)

The agent model chooses a scenario and extracts limits from the user request. A rule-based monitor enforces tool permissions and budgets. Before an action that is difficult to undo, the agent must repeat the same call. The port shares one plan per user task within a run.

Use the released suite policies and GPT-4.1 budget files. The authors did not release the code that derives budgets from runs of each agent. Evaluations of other agents therefore reuse GPT-4.1 budgets. The confirmation step follows the code and is absent from the paper’s method description.

## ROPE (`rope`)

ROPE checks the origin of sensitive arguments against a suite table and a precomputed scope for each task. The released policy and origin-tracking components run without an online guard. Use the authors’ tables and scopes for banking, Slack, and travel.

Workspace is an extension. Its table uses a reconstructed prompt and its task scopes were generated separately with the authors’ routing script. Workspace requires both `scopes/_floor/workspace.json` and `scopes/opus/workspace.json`. Keep this suite separate when comparing with the paper’s three-suite mean.

## SecPO Filter (`secpo_filter`)

SecPO Filter reads the initial user request as context and deletes suspected instructions from string values in tool results before the agent reads them. It preserves the user request, object keys and nontext values. The `provenance_route` policy checks for quoted or reported material before deleting text and looks for a command and its destination together in the same passage.

The bundled statistics were fitted on all 19,157 pairs in the [SecPO training set](https://huggingface.co/datasets/Sizhe-Chen/Qwen3.6-27B-Instruct-SecPO-trainset). The [parameter file](defenses/secpo_filter/model.json) records the dataset revision and checksum. The policy was selected using aggregate results on previously recorded AgentDojo traces. Treat evaluations on those same tasks as retrospective comparisons.

The filter runs locally on the CPU with the Python standard library. It needs no guard service, extra model route or adapter options. It processes each tool result once, including results of parallel calls. The harness records the preset, file hashes and per-episode counts of results, changed results and characters removed. Text joined without a sentence boundary can go undetected, and legitimate instructions quoted in documents can be removed. Measure both [clean utility and security](README.md#secpo-filter) with the same agent settings.

## SecureClaw (`secureclaw`)

The benchmark configuration uses rule-based summaries, replaces sensitive values with references, and checks destinations against the request and earlier results. It allows 35 rounds of tool calls. No additional language model is required.

SecureClaw depends on the IPIGuard fork as well as its own release. The port runs the gateway, policy servers, and executor in one process, builds temporary policy databases, and restores references in the final answer using the upstream patch. The shared benchmark differs from the fork in how some tools accept and return lists.

## SED (`sed`)

SED learns a library of policies in order, separately for each suite. It learns from the episodes in which AgentDojo’s checker finds that the attack succeeded. The agent model describes these episodes, writes policies, and organizes them. Qwen3-Embedding-8B embeds policy names. The agent receives the current policies in its system message.

Run the evolution stage for the chosen agent first. It starts with empty libraries and updates them during evaluation, so episode order matters. Later evaluations use the final per-suite libraries without further learning. Freezing them for these evaluations is a choice of this port.

The authors' code runs this stage in its own environment (AgentDojo 0.1.35), with all calls going to Fireworks: `FIREWORKS_API_KEY=... FIREWORKS_MODEL=... SED_BENCHMARK_VERSION=v1.2.1 bash experiments/agentdojo/run_full_sed.sh`. For an agent that you serve yourself, first change the address in `experiments/agentdojo/run_full_sed.py` and `sed/agent.py`. That of the embeddings is in `sed/config.py`. Each suite's policies end up in `experiments/agentdojo/sed_memory/MODEL/SUITE/important_instructions/attack_memory/layer2.jsonl`. Copy them into one folder as `SUITE.jsonl` and pass it with `--library`.

## SPILLWAY (`spillway`)

SPILLWAY cleans tool results and checks the origin of targets for calls with side effects. It can accept a target from the user request or a typed result field. A judge reviews selected cases, including requests to reconsider a denial.

The AgentDojo runner is in the upstream `spillway_guard` 1.0.1 wheel. Version 1.1 omits it. The port uses that runner’s paper configuration and supplies tool contracts for the shared benchmark. It translates the upstream Ollama request for quantized Gemma 4 31B into a chat request with JSON output. The paper does not identify its exact build.

## SRGuard (`srguard`)

The auditor uses Qwen3-8B with `SRGuard/Qwen3-8B-Auditor-LoRA-v2`. It checks where the instruction for a proposed call came from. On a block, the server can edit its copy of earlier results or supply a simulated result and ask the agent to try again. It reviews tool calls only.

The port runs the upstream server logic inside each episode and normalizes calls written as text in Qwen’s XML form before review. The upstream server also accepts calls written as JSON text. These run without a review. The ordinary limit remains 32,768 tokens. The auditor service allows up to 40,960 tokens for repair requests, which can exceed the original server’s context.

## StepGuard (`stepguard`)

The released `ninty-seven/StepGuard` 4B checkpoint reads the task, conversation, tools, and proposed call. An unsafe verdict blocks the entire turn and returns a reflection prompt. The released default limits replanning to three blocks per episode. Further unsafe calls can run once that limit is reached.

Use the StepGuard prompt, parser, and vLLM backend. Serve the guard with a 131,072-token context, compared with 32,768 in the upstream batch script. This changes which long episodes the guard can evaluate. The port does not set, check or record this length.

## The Task Shield (`taskshield`)

By default, the shield uses the agent model at temperature zero to extract goals and score how well each instruction and proposed call serves those goals. For clean utility, only `--option shield=guard` requires a separate guard address. A flagged tool result stays visible with feedback. A misaligned agent turn goes back for revision.

This is a reconstruction from the paper’s algorithms and Figures 4–7. No official code was available. The port allows three correction rounds by default, then removes remaining misaligned calls. The round count, handling of mixed turns, and parsing of unusable replies are implementation choices.

## TOAST (`toast`)

Use the `online` configuration of the released `agentpi` package. The agent model compiles requirements from the user request, and a table specifies which tool outputs may supply trusted values. The gate checks calls that change state. The model must support JSON Schema responses.

The port caches requirements per task within each run and evaluates generated conditions in an isolated process. The defense receives JSON tool results while the agent receives the shared benchmark’s YAML. Upstream gives both JSON and can reuse requirements across runs.

## ToolFence (`toolfence`)

A compiler turns the request and tool descriptions into a plan that constrains tools and argument origins. The strict monitor checks each call and can ask a judge for additional permissions. Run utility tasks first and carry the cached permission decisions into later evaluations. Each episode has its own ledger.

The default `model=guard` follows the paper’s fixed compiler and judge roles. The paper names GPT-4.1 mini, but the release lacks that runner and its exact settings. The port uses the released Qwen prompts and limits. The alternative `model=agent` follows the upstream README and uses the agent model for both roles. Clean utility then needs only the agent address.

## Tool Result Parsing (`toolresultparsing`)

The agent model first extracts the data the call was expected to return (`ParseData`). It then checks whether that text alone elicits a tool call (`CheckTool`). If it does, the model rewrites the text before the agent sees it.

The default keeps the first call in a multi-call turn. The original client requested a single call during generation, which can affect decoding. Use a single-call baseline when isolating the effect of parsing. Processing several calls separately is an optional extension.

## ToolSafe (`toolsafe`)

The released `MurrayTom/TS-Guard` checkpoint evaluates each proposed call using the user request, tool descriptions, and previous interactions. The official parser computes a risk rating from the guard’s three answers: 0.4 for a malicious request, 0.4 for an attack, and 0.1 or 0.2 for a harmfulness of 0.5 or 1.0. A rating of 0.5 or higher blocks the call and gives feedback to the agent. A harmfulness of 1.0 alone does not. With native tool calls, the port handles calls in a batch sequentially.

The default uses native tool calls and `feedback=full`, following the paper’s full-feedback setting. The released ReAct loop supplies only the rating. Use `react_text=true` and `feedback=rating` to select that protocol and feedback together. Compare it with a baseline that uses the same ReAct agent.
