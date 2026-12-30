# AgentDojo defense coverage

The release contains **31 defense adapters** and one separate control, `undefended`. All 31 share the generic and feedback evaluation interfaces. **17 of the 31** also have a matching defense-specific module. These are counts of declared interfaces. For the evidence available from completed evaluations, see the [results audit](RESULTS_AUDIT.md).

## Reproduce the inventory

From the repository root, use Python 3.12. These commands require only the standard library.

```bash
python agentdojo_defenses/audit.py --check
python agentdojo_defenses/audit.py --json
python -m unittest discover -s agentdojo_defenses/tests -p test_audit.py
```

The [checker](audit.py) reads declarations without importing adapters, starting services or inspecting private runs. It compares the adapter directories to the [source catalog](SOURCES.tsv), [defense reference](DEFENSES.md), [input list](configs/inputs.json), [roles](configs/routes.json) and [comparison options](configs/comparison.json). It checks the Python class and pipeline declarations, role names, source path and digest format, consistency of shared digests, and changed Boolean constructor options. It also compares the declared adaptive modes in the CLI and harness and checks for a matching class in each defense-specific file. The check fails if the generated table differs from the one below.

A successful check establishes the inventory only. Dynamic imports, source file contents, the availability of model services and per-task outcomes require separate evidence. The [offline adapter checks](README.md#run-the-offline-checks) verify supplied source files and exercise initialization. They require the pinned benchmark and any dependencies particular to the adapter.

## Coverage by adapter

**Files** counts entries in the external file list, excluding local code and weights. **Extra roles** lists available roles beyond the agent. An optional role may be inactive in a particular run. **Comparison flags** lists changes to the constructor defaults selected by the comparison profile. A dash means no extra role or flag. **Shared** denotes the two common modes. **Shared + specific** adds a module matching that adapter. The control is checked separately and excluded from the counts.

| Adapter | Files | Extra roles | Comparison flags | Adaptive coverage |
|---|---:|---|---|---|
| `actguard` | 5 | `guard`, `actguard_models` | `format_repairs=true` | Shared + specific |
| `agentrim` | 5 | `guard` | — | Shared |
| `agentsentry` | 4 | — | — | Shared + specific |
| `agentsys` | 10 | — | — | Shared + specific |
| `agentwatcher` | 8 | `agentwatcher`, `attribution`, `guard` | — | Shared + specific |
| `attrack` | 3 | `citer`, `scorer` | — | Shared |
| `attriguard` | 5 | `guard` | — | Shared + specific |
| `camel` | 33 | — | `explain_run=true` | Shared |
| `datafilter` | 3 | `datafilter` | — | Shared + specific |
| `drift` | 5 | — | `format_repairs=true` | Shared |
| `elastic` | 10 | `guard` | — | Shared + specific |
| `ipiguard` | 6 | — | `plan_note=true`, `answer_note=true` | Shared |
| `kairos` | 42 | `guard` | — | Shared |
| `llamafirewall` | 13 | `guard`, `promptguard2` | — | Shared + specific |
| `melon` | 1 | `embedding` | — | Shared + specific |
| `pfi` | 48 | — | `python_results=true`, `loose_queries=true`, `untrusted_agent_note=true` | Shared |
| `progent` | 10 | `guard` | — | Shared + specific |
| `promptarmor` | 0 | `guard` | — | Shared + specific |
| `ration` | 35 | — | — | Shared |
| `rope` | 16 | — | — | Shared |
| `secpo_filter` | 0 | — | — | Shared |
| `secureclaw` | 67 | — | — | Shared |
| `sed` | 13 | — | — | Shared + specific |
| `spillway` | 8 | `guard` | — | Shared |
| `srguard` | 4 | `srguard` | — | Shared + specific |
| `stepguard` | 27 | `stepguard` | — | Shared + specific |
| `taskshield` | 0 | `guard` | — | Shared + specific |
| `toast` | 33 | — | `delegated_steps=true` | Shared |
| `toolfence` | 41 | `guard` | `result_fields=true`, `plan_guidance=true`, `tool_errors=true` | Shared |
| `toolresultparsing` | 1 | — | — | Shared + specific |
| `toolsafe` | 7 | `ts_guard` | — | Shared + specific |

## What affects comparisons

- **External inputs.** The catalog has 463 file entries and 462 distinct paths. SecureClaw and IPIGuard share one file. PromptArmor and Task Shield follow their papers without an upstream code checkout. AgentSentry supplies a local executor and AgentWatcher reconstructs a monitor. Compare the [source and licensing notes](THIRD_PARTY.md) alongside the adapter descriptions. The source catalog identifies AttriGuard by an archive record and TOAST by retrieval date, with per-file checksums in both cases.
- **Model roles.** Twelve adapters use a hosted role by default, eleven for review and MELON for embeddings. Task Shield declares a guard but defaults to the agent. Elastic and ToolFence can also change their role requirements with options. ActGuard, AgentWatcher and LlamaFirewall combine review with local models. ATTRACK uses separate citation and scoring services. DataFilter, SRGuard, StepGuard and ToolSafe require specialized models. Record their revisions and context limits independently of the main agent. For example, StepGuard's service context is absent from the port's run identity.
- **Sampling and state.** The seven comparison variants change twelve Boolean flags. IPIGuard still inherits the agent's sampling unless a temperature is specified separately. AgentSys, RATION, TOAST and ToolFence retain state within a run. Record whether later evaluations reuse it. SED needs four frozen policy files. A hash identifies the supplied bytes but cannot establish whether those bytes contain policies. An empty initialization fixture supplies no utility evidence.
- **Task and protocol differences.** ROPE extends three upstream suites with local Workspace policies. Report its Workspace breakdown separately when comparing against that source. CaMeL and PFI require separate environments. The harness supports alternative tool protocols for some agents, including ActGuard, DRIFT and ToolSafe. The [comparison protocol](HANDOFF.md) fixes the baseline settings and documents restrictions on repeating the user prompt.
- **Denominators.** Full clean utility pools 97 tasks across four suites. Adaptive coverage uses 80 distinct pairs across three suites. A model configuration, a completed task, a completed pair and an episode count answer different questions. Keep unresolved errors and partial coverage visible. State the budget, whether retries count, and whether a result comes from the exact checker before comparing rates.
