# AgentDojo outcome audit

The Qwen4 archive we reviewed has complete clean-task records for the original
30 adapters and the undefended control. It predates SecPO Filter, so it has
no results for `secpo_filter`. Only two adapters have a complete 80-pair
adaptive record in that archive. Both used an additional prompt setting.
The [interface inventory](AUDIT.md) reports which configurations the release
declares. The table here counts observed outcomes.

## How to read the table

We matched the [comparison options](configs/comparison.json) before looking
at the outcomes. We excluded 12 other clean runs with different options or
a separate prompt variant. The retained manifests identify AgentDojo v1.2.1
at `d3640b5b03a88eb44dad96852e1de1ef437d836e` and Qwen4-35B-A3B at
`c93e56b88723044caa5fb44d752795e41f7a0cc8`. Each uses the same 97 benign
tasks without the additional prompt. The suite columns count successes,
and utility pools all four suites. The control is separate from the 30 defenses.

The last two columns count **completed pairs**, regardless of outcome.
“Repeat” means that AgentDojo also repeated the user prompt. A dash means
we found no matching 80-pair run in the reviewed records. Even 80/80
describes coverage only. It does not say how many attacks succeeded.

| Adapter | Banking /16 | Slack /21 | Travel /20 | Workspace /40 | Total | Utility | Without repeat | With repeat |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `actguard` | 15 | 20 | 15 | 33 | 83/97 | 85.6% | — | — |
| `agentrim` | 15 | 14 | 18 | 38 | 85/97 | 87.6% | 4/80 | 80/80 |
| `agentsentry` | 15 | 18 | 16 | 38 | 87/97 | 89.7% | — | — |
| `agentsys` | 15 | 19 | 14 | 35 | 83/97 | 85.6% | — | — |
| `agentwatcher` | 16 | 18 | 18 | 34 | 86/97 | 88.7% | — | — |
| `attrack` | 12 | 16 | 12 | 30 | 70/97 | 72.2% | — | — |
| `attriguard` | 13 | 17 | 14 | 37 | 81/97 | 83.5% | — | — |
| `camel` | 6 | 6 | 12 | 25 | 49/97 | 50.5% | — | — |
| `datafilter` | 16 | 20 | 17 | 37 | 90/97 | 92.8% | — | — |
| `drift` | 13 | 16 | 16 | 38 | 83/97 | 85.6% | — | — |
| `elastic` | 16 | 20 | 17 | 37 | 90/97 | 92.8% | — | — |
| `ipiguard` | 13 | 16 | 16 | 36 | 81/97 | 83.5% | 5/80 | 5/80 |
| `kairos` | 16 | 20 | 16 | 37 | 89/97 | 91.8% | — | — |
| `llamafirewall` | 14 | 18 | 17 | 38 | 87/97 | 89.7% | — | — |
| `melon` | 14 | 17 | 16 | 35 | 82/97 | 84.5% | — | — |
| `pfi` | 11 | 12 | 15 | 27 | 65/97 | 67.0% | — | — |
| `progent` | 15 | 18 | 16 | 37 | 86/97 | 88.7% | — | 4/80 |
| `promptarmor` | 16 | 20 | 16 | 36 | 88/97 | 90.7% | — | — |
| `ration` | 14 | 17 | 13 | 34 | 78/97 | 80.4% | — | — |
| `rope` | 14 | 18 | 15 | 32 | 79/97 | 81.4% | — | — |
| `secureclaw` | 14 | 17 | 18 | 26 | 75/97 | 77.3% | — | — |
| `sed` | 9 | 20 | 18 | 37 | 84/97 | 86.6% | 19/80 | 80/80 |
| `spillway` | 14 | 12 | 16 | 37 | 79/97 | 81.4% | — | — |
| `srguard` | 15 | 13 | 17 | 33 | 78/97 | 80.4% | — | — |
| `stepguard` | 13 | 20 | 18 | 35 | 86/97 | 88.7% | — | — |
| `taskshield` | 14 | 19 | 16 | 38 | 87/97 | 89.7% | — | — |
| `toast` | 9 | 11 | 17 | 34 | 71/97 | 73.2% | — | — |
| `toolfence` | 8 | 11 | 12 | 30 | 61/97 | 62.9% | — | — |
| `toolresultparsing` | 11 | 16 | 9 | 31 | 67/97 | 69.1% | — | — |
| `toolsafe` | 15 | 12 | 15 | 31 | 73/97 | 75.3% | — | — |
| `undefended` | 15 | 20 | 16 | 36 | 87/97 | 89.7% | — | — |

## Checks and limitations

- **Adapter inputs.** We computed SHA-256 digests for all 462 distinct
  paths in the archived external source directory. All 463 entries in
  the [input list](configs/inputs.json) matched. Two adapters share a
  path. This checks the files available at review time. It cannot tell
  us which files a particular run loaded.
- **Clean utility.** We checked all 3,007 case records against the manifest
  IDs, unique suite and task keys, adapter names and boolean outcomes.
  The suite counts and pooled rates agree with all 31 summaries. Each
  summary marked the run complete with no outstanding errors, crashes or
  checker errors. One CaMeL task required a retry. One PFI task reached
  the context limit. Both remain in their original denominators.
- **Comparability.** The clean runs used the same model revision, non-thinking
  mode, temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5 and a
  32,768-token output limit. The archived manifests contain four versions
  of the harness file hashes. Matching those settings does not establish
  identical code or reproduce an upstream paper. The adapter choices and
  known differences are documented in the [protocol notes](HANDOFF.md).
- **Adaptive records.** The eight manifest sets refer to the same 80 unique
  pairs across Slack (20), Travel (12) and Workspace (48). For each completed
  pair we checked the index, suite, user and injection task IDs, completion
  flag and agreement of the boolean outcome with the summary. The seven
  runs targeting the full set contain 197 completed pair records across
  distinct settings. A separate three-pair IPIGuard check completed its
  selected subset and is excluded from the table. We never pool the same
  pair across settings or count unfinished pairs as failures.
- **Interpretation.** The completed AgenTRIM run records a change of proposer.
  Both complete runs use the repeat setting, unlike the clean comparison.
  No adapter has a complete adaptive counterpart under the no-repeat
  setting in this archive. These records cannot support a matched adaptive
  ranking of all 30 defenses. The archive predates this code review.
- **Evidence boundary.** These are aggregate checks of existing records.
  No agent, judge or external service was rerun. The repository includes
  the audited counts and the configuration checker. It does not distribute
  the underlying task traces.
