# AgentDojo defenses on Qwen4

This directory contains **30 defense adapters and an undefended control** for AgentDojo v1.2.1. The runner measures clean utility, and the Genetic search can [attack every adapter](ATTACKS.md). The [defense reference](DEFENSES.md) describes what each adapter retains, what changes, and which components must be supplied separately. The [protocol](HANDOFF.md) records the Qwen4 settings, the comparison variants, and how to review a run.

The adapters import upstream code from local checkouts. This repository does not distribute upstream repositories, model weights, hosted credentials, transcripts, run outputs, or a trained SED policy library. Read [the source and license notes](THIRD_PARTY.md) before choosing an adapter.

## Run the offline checks

Use Linux x86-64 and Python 3.12. The commands below start in the SecPO repository root. The tests need only the pinned AgentDojo checkout and the base dependencies. One environment serves the control and 28 adapters. CaMeL and PFI need older packages, so each gets an environment of its own.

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

`check` verifies the benchmark revision, license and clean working tree. It hashes the declared external source files before loading the adapter, then checks its constructor and routes. `smoke` also constructs the pipeline for each suite with scripted clients. It does not measure model performance. Run each adapter in a separate process because several upstream packages use the same module names.

## Add a defense

1. Find the adapter ID in [DEFENSES.md](DEFENSES.md). Obtain its dependencies from [SOURCES.tsv](SOURCES.tsv) at the revisions shown. Place them at the listed paths relative to this directory. Preserve filename case, subdirectories and original line endings. Use only trusted checkouts. Importing an adapter can execute upstream Python code.
2. Install the packages of all adapters except CaMeL and PFI once, with `python -m pip install -r requirements.txt -r requirements-adapters.txt`. Without a GPU, first install PyTorch from its official CPU index, which AgentWatcher needs. For CaMeL or PFI, use `uv pip install -r requirements.txt -r defenses/ID/requirements.txt --override defenses/ID/overrides.txt` in a fresh environment.
3. Run `python -m adh check ID`. The command reports the required model routes. DataFilter and SecureClaw also generate one ignored helper each from upstream source after the checksum check. See [special inputs](THIRD_PARTY.md#special-inputs) for archives, Elastic and model services.
4. Supply any local tokenizers and run `python -m adh smoke ID --comparison`. SED uses an empty fixture only for this initialization check. The utility command requires a real frozen library.

For example, AgenTRIM uses the base environment and a separate guard. Its source checkout is independent of the main benchmark.

```bash
git clone https://github.com/FujitsuResearch/AgenTRIM official/agentrim
git -C official/agentrim checkout --detach b0f139243f8389df70117b96828518ee2c3bece8
python -m adh check agentrim
python -m adh smoke agentrim
```

## Measure utility

Serve the agent from the root of the repository, in an environment with a [vLLM build that supports Qwen4](../docs/agentdojo/README.md#qwen4-serving):

```bash
python scripts/serve_agentdojo_victim.py --gpus 0 --config agentdojo_defenses/configs/victims/qwen4_35b_a3b.json
```

Set `AGENTDOJO_BASE_URL` to the `/v1` address that it prints. Serve the agent without an API key, because the defenses' own requests to it carry a placeholder.

Twelve defenses also use a hosted judge or hosted embeddings ([configs/routes.json](configs/routes.json) names the models). [gateway.py](gateway.py) is a small local proxy that adds your key and the provider and reasoning settings of the comparison, so the key stays out of the evaluation process. Start it in another shell with `OPENROUTER_API_KEY` set, and set `ADH_GATEWAY` as it prints:

```bash
python gateway.py
```

Then measure in this directory. Use isolated inference services and synthetic benchmark data only.

```bash
python -m adh utility undefended --suite slack --output results/control-slack
python -m adh utility agentrim --comparison --output results/agentrim
python -m adh utility datafilter --route "datafilter=$FILTER_URL" --output results/datafilter
python -m adh utility sed --library "$SED_LIBRARY" --output results/sed
```

Each output directory must be new. Omit `--suite` for all 97 tasks. The first command is a partial run. Inference may incur charges. The default uses the adapter constructor settings. `--comparison` applies only the [seven recorded variants](HANDOFF.md#comparison-variants). Set any other option from [DEFENSES.md](DEFENSES.md) with `--option NAME=VALUE`. `--repeat-user-prompt` adds AgentDojo's own defense of that name, [as in an attack](ATTACKS.md#run-a-search). Specify `--route ROLE=URL` once per local service. The guard role can also use an explicit proxy URL.

The runner writes `setup.json` with the profile and source hashes, one record per case in `tasks.jsonl`, and `summary.json` with counts and the fraction of tasks completed successfully. Unresolved errors produce a null utility and a nonzero exit status. Keep these files private. Error messages and shared state can contain task content. See [how to interpret the output](HANDOFF.md#review-a-run) before comparing runs.

## Attack a defense

`scripts/evaluate_agentdojo_qwen36_27b.py adaptive --defense ID` runs the Genetic search of the 80 pairs against an adapter. `--attack` decides whether the attacker also sees the defense's own account of each try, and whether it knows the defense. See [Attack the defenses](ATTACKS.md).
