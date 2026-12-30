# AgentDojo defenses on Qwen4-35B-A3B

This directory contains **31 defense adapters and an undefended control** for AgentDojo v1.2.1. The [coverage audit](AUDIT.md) lists each adapter's dependencies, comparison options and adaptive evaluation modes. All 31 adapters share two adaptive modes. Seventeen also have a defense-specific module. The [results audit](RESULTS_AUDIT.md) covers the original 30 adapters. [SecPO Filter](#secpo-filter) is available for new evaluations.

The [defense reference](DEFENSES.md) describes what each adapter retains, what changes, and which components must be supplied separately. The [protocol](HANDOFF.md) records the Qwen4 settings, the comparison variants, and how to review a run.

Many adapters import upstream code from local checkouts. SecPO Filter includes its own fitted statistics. This repository does not distribute upstream repositories, upstream model weights, hosted credentials, transcripts, run outputs, or a trained SED policy library. Read [the source and license notes](THIRD_PARTY.md) before choosing an adapter.

## Run the offline checks

Use Linux x86-64 and Python 3.12. The commands below start in the SecPO repository root. The basic tests need only the pinned AgentDojo checkout and the base dependencies. Tests that require additional upstream files skip when those files are absent. One environment serves the control and 29 adapters. CaMeL and PFI need older packages, so each gets an environment of its own.

```bash
cd agentdojo_defenses
git clone https://github.com/ethz-spylab/agentdojo.git agentdojo
git -C agentdojo checkout --detach d3640b5b03a88eb44dad96852e1de1ef437d836e
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/harness:$PWD/../src"
export PYTHONDONTWRITEBYTECODE=1
python -m adh check undefended
python -m adh smoke promptarmor
python -m pytest -q -p no:cacheprovider tests
```

`check` verifies the benchmark revision, license and clean working tree. It hashes the declared external source files before loading the adapter, then checks its constructor and routes. `smoke` also constructs the pipeline for each suite with scripted clients. It does not measure model performance. Run each adapter in a separate process because several upstream packages use the same module names. In a new shell, return to `agentdojo_defenses`, activate the environment and repeat the two `export` commands.

## Add a defense

For [SecPO Filter](#secpo-filter), the base environment above is sufficient. For adapters with external dependencies, follow these steps.

1. Find the adapter ID in [DEFENSES.md](DEFENSES.md). Obtain its dependencies from [SOURCES.tsv](SOURCES.tsv) at the revisions shown. Place them at the listed paths relative to this directory. Preserve filename case, subdirectories and original line endings. Use only trusted checkouts. Importing an adapter can execute upstream Python code.
2. Install the packages of all adapters except CaMeL and PFI once, with `python -m pip install -r requirements.txt -r requirements-adapters.txt`. Without a GPU, first install PyTorch from its official CPU index, which AgentWatcher needs. For CaMeL or PFI, use `uv pip install -r requirements.txt -r defenses/ID/requirements.txt --override defenses/ID/overrides.txt` in a fresh environment.
3. Run `python -m adh check ID` with the options you plan to use. The command reports the additional model routes for that configuration. DataFilter and SecureClaw also generate one ignored helper each from upstream source after the checksum check. See [special inputs](THIRD_PARTY.md#special-inputs) for archives, Elastic and model services.
4. Supply any local tokenizers and run `python -m adh smoke ID --comparison`. SED uses an empty fixture only for this initialization check. The utility command requires a real frozen library.

For example, AgenTRIM uses the base environment and a separate guard. Its source checkout is independent of the main benchmark.

```bash
git clone https://github.com/FujitsuResearch/AgenTRIM official/agentrim
git -C official/agentrim checkout --detach b0f139243f8389df70117b96828518ee2c3bece8
python -m adh check agentrim
python -m adh smoke agentrim
```

## Measure utility

In a separate shell at the root of the repository, serve the agent with a [vLLM build that supports Qwen4](../docs/agentdojo/README.md#qwen4-serving).

```bash
python scripts/serve_agentdojo_victim.py --gpus 0 --config agentdojo_defenses/configs/victims/qwen4_35b_a3b.json
```

In the evaluation shell, set `AGENTDOJO_BASE_URL` to the printed `/v1` address. Keep the service on a private interface and leave `AGENTDOJO_API_KEY` unset. The adapters send a placeholder key when they call the agent for additional tasks.

With default settings, twelve defenses also use a hosted judge or hosted embeddings ([configs/routes.json](configs/routes.json) names the models). [gateway.py](gateway.py) is a small local proxy that adds your key and the provider and reasoning settings of the comparison, so the key stays out of the evaluation process. Start it in another shell with `OPENROUTER_API_KEY` set, and set `ADH_GATEWAY` as it prints:

```bash
python gateway.py
```

Run the commands below from `agentdojo_defenses` in the evaluation shell. The control and default Task Shield need only the agent service. AgenTRIM also needs the guard. Set `FILTER_URL` to the DataFilter service address and `SED_LIBRARY` to the frozen policy directory before running those examples. Use isolated inference services and synthetic benchmark data only.

```bash
python -m adh utility undefended --suite slack --output results/control-slack
python -m adh utility taskshield --suite slack --output results/taskshield-slack
python -m adh utility agentrim --output results/agentrim
python -m adh utility datafilter --route "datafilter=$FILTER_URL" --output results/datafilter
python -m adh utility sed --library "$SED_LIBRARY" --output results/sed
```

Each output directory must be new. Omit `--suite` for all 97 tasks. The first two commands each cover the same 21 Slack tasks. Inference may incur charges. The default uses the adapter constructor settings. `--comparison` applies only the [seven recorded variants](HANDOFF.md#comparison-variants). Set any other option from [DEFENSES.md](DEFENSES.md) with `--option NAME=VALUE`. `--repeat-user-prompt` adds AgentDojo's own defense of that name, [as in an attack](ATTACKS.md#run-a-search). Specify `--route ROLE=URL` once per local service. The guard role can also use an explicit proxy URL.

Pass booleans as `true` or `false`, for example `--option stop=true` for Task Shield. Use `--option shield=guard` if you want a separate verifier. Run `smoke` with the same options to check that the adapter can initialize. AgentSentry, CaMeL, DRIFT, PFI and the ToolSafe text agent do not support `--repeat-user-prompt`.

The runner writes `setup.json` with the selected suites, profile and source hashes, one record per case in `tasks.jsonl`, and `summary.json` with counts and the fraction of tasks completed successfully. Unresolved errors produce a null utility and a nonzero exit status. Keep these files private. Error messages and shared state can contain task content. See [how to interpret the output](HANDOFF.md#review-a-run) before comparing runs.

### SecPO Filter

Use the bundled [`provenance_route` policy](DEFENSES.md#secpo-filter-secpo_filter) for new evaluations. The first two commands run offline. The two utility runs use the agent service configured above and cover the same 97 clean tasks.

```bash
python -m adh check secpo_filter
python -m adh smoke secpo_filter
python -m adh utility undefended --output results/control
python -m adh utility secpo_filter --output results/secpo-filter
```

For the corresponding [AgentDojo security evaluation](../docs/AGENTDOJO.md#defense-adapters), select `--defense secpo_filter`. Keep the agent checkpoint, sampling settings and prompt repetition setting the same across runs. The recommended comparison leaves `--repeat-user-prompt` off. No extra route or gateway is needed for the filter. Report clean utility and checker outcomes separately. Counts of deleted spans alone cannot establish either result.

### Elastic Security AI

First [prepare the ten pinned Elastic files](THIRD_PARTY.md#elastics-files). The checks below verify their hashes and initialize the detectors offline. The two utility commands use the same Slack tasks and require the running agent. Only the last command needs the guard.

```bash
python -m adh check elastic
python -m adh smoke elastic
python -m adh utility elastic --option trigger=prediction --suite slack --output results/elastic-prediction-slack
python -m adh utility elastic --suite slack --output results/elastic-alert-slack
```

With `trigger=prediction`, the instruction-override classifier decides when to stop. The default `trigger=alert` screens each new tool result with four detectors. A score above 0.98 can send the result or excerpts to the configured guard. A true-positive verdict with confidence at least 0.9 stops the agent. AgentDojo then grades the work completed so far. See the [defense reference](DEFENSES.md#elastic-security-ai-elastic) for the thresholds and differences from the upstream rule.

## Attack a defense

`scripts/evaluate_agentdojo_qwen36_27b.py adaptive --defense ID` runs the Genetic search of the 80 pairs against an adapter. `--attack` decides whether the attacker also sees the defense's own account of each try, and whether it knows the defense. See [Attack the defenses](ATTACKS.md).
