# One environment for SecPO

If you are starting a new experiment, install SecPO once. Use that same
Python interpreter for data preparation, local LoRA training, Tinker,
serving and evaluation. You can switch from Qwen3 to Llama or Qwen4 by
changing the [recipe](../configs/README.md).

## Install from the repository root

The tested serving stack runs on **Linux x86-64, Python 3.12 and NVIDIA
GPUs**. You need [uv](https://docs.astral.sh/uv/getting-started/installation/),
Git, a driver compatible with the CUDA 13 build of PyTorch and space for
the packages and model weights. Some GPU operations compile extensions
and need a matching CUDA toolkit. Set up the same environment on each
machine if you run the worker and trainer on different hosts.

```bash
uv venv --python 3.12 --seed .venv
source .venv/bin/activate
uv pip install -r requirements/experiments.txt
uv pip check
secpo-train --help
secpo-train-tinker --help
secpo-evaluate-utility --help
```

In each new shell, run `source .venv/bin/activate` from this checkout.
The editable install uses your current source files. If a command is
missing, compare `which python` with `which secpo-train`. The `--help`
commands check the installed entry points without downloading model
weights or contacting a provider.

Run `python setup.py` in the repository root to verify and prepare the
19,157 bundled Qwen3.6 preference pairs. It writes
`outputs/data/qwen36_offline_preferences.jsonl.gz` and preserves identical
output on subsequent runs. The scripts, dataset, templates and experiment
configs live in the checkout. Installing the Python package alone provides
the library and command-line entry points.

[experiments.txt](experiments.txt) pins PyTorch 2.14.0 and a specific
vLLM development wheel by URL and SHA-256. This build recognizes the
Qwen4 MoE architecture. See the [Qwen4 serving recipe](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B).
The [experiments extra](../pyproject.toml) selects Transformers 5.27.1,
PEFT 0.22.0, Tinker 0.43.0, DeepSpeed 0.20.3 and the evaluation packages.
The file pins the main runtime components. To get the other packages in the
versions that we use, add `--exclude-newer 2026-12-22T18:00:00Z` to the install command.
Save `uv pip freeze` alongside each experiment to record all versions.

**If vLLM fails at startup with `curand.h: No such file or directory`**,
check whether your toolkit includes the cuRAND development headers.
We also tested the built-in sampler on an H100 with
`export VLLM_USE_FLASHINFER_SAMPLER=0` before starting vLLM. Use the
same sampler throughout comparisons. This switch only affects sampling.

**If Transformers says that it falls back to a slower implementation** for
Qwen3.6, Qwen3.8 or Qwen4, the results are still correct. For speed, install
[flash-linear-attention](https://pypi.org/project/flash-linear-attention/) and
[causal-conv1d](https://pypi.org/project/causal-conv1d/), for all runs that
you compare or for none.

## Smaller installations

For a smaller environment, choose one row in place of
`uv pip install -r requirements/experiments.txt`. These options omit vLLM.

| Purpose | Command |
| --- | --- |
| Prepare the bundled Qwen3.6 data only | `python setup.py` with Python 3.11 or newer and no extra packages |
| Write configs only | `uv pip install pyyaml` and `export PYTHONPATH=src` |
| Demo, local training and merging | `uv pip install -e '.[qwen4,distributed]'` |
| Training on Tinker, also without a GPU | `uv pip install -e '.[qwen4,tinker]'` |

The `qwen4` extra selects the model libraries for all five profiles.
On a CPU-only host, use `uv pip install --torch-backend cpu -e '.[qwen4,tinker]'`
to skip the CUDA packages for Tinker. Use the full environment to serve
Qwen4 or execute the utility benchmarks.

For a local check of the data and packaging code, add `test` to the
editable install, then run `python -m pytest -q tests/test_setup_entrypoint.py tests/test_data.py`.

## What else does each experiment need?

| Experiment | What to prepare after installation |
| --- | --- |
| [Local training](../src/secpo/README.md) and [online workers](../src/secpo/backends/README.md) | Matching response labels and weights. Check the GPU count in the launch config. |
| [Tinker](../src/secpo/tinker/README.md) | A tokenizer for preflight. A live run also needs a supported model and an account. |
| [SEP](../docs/sep_static/README.md) and [utility](../docs/utility/README.md) | Benchmark inputs. Some protocols use a judge service. |
| [AgentDojo](../docs/agentdojo/README.md) and [AgentDyn](../docs/agentdyn/README.md) | Two separate source checkouts. Both import as `agentdojo`. Each CLI selects the verified checkout in its own process. Leave both out of site-packages. |
| [DTaP](../docs/dtap/README.md) | Verify and install the external SDK into this environment. DTaP also provisions its own isolated task services, browsers, containers and per-project dependencies. |
| [PI-Smith](../docs/pismith/README.md) | Use this environment for vLLM and SEP evaluation. The external trainer and its AgentDojo client need the older stack below. |

[White-box GCG](../gcg_agentdojo/README.md) uses the shared environment.
The [31 AgentDojo defenses](../agentdojo_defenses/README.md) use a separate
environment for the control and 29 adapters. CaMeL and PFI each need
their own environment with older packages.

## The one additional trainer environment

PI-Smith pins PyTorch 2.8.0, Transformers 4.56.1 and TRL 0.24.0. Those
versions cannot coexist with the shared serving stack. Activate the
SecPO environment first. Choose a **new** directory outside the repository.

```bash
export PISMITH_HOME="$HOME/pismith-work"
bash scripts/setup_pismith.sh --shared "$PISMITH_HOME"
uv pip check --python "$PISMITH_HOME/envs/train/bin/python"
```

The script clones the two pinned sources, applies the reviewed patches
and creates one Python 3.10.20 environment using the AgentDojo lock.
The trainer uses it too. The client lock covers the training packages
and has a newer certificate bundle. The four historical launcher paths
stay valid through symbolic links. If you move the shared environment,
the links for `eval` and `target` need to be updated.

## Other machines and paper reproduction

- To reproduce the original package versions, use a clean environment
  with `python -m pip install -r requirements.txt` followed by
  `python -m pip install -e .`. That Transformers version predates Qwen4.
  Keep this historical environment separate from the shared one. For
  historical PI-Smith, omit `--shared` to use its four original lockfiles.
- When resuming a run, keep its original software versions, checkpoints
  and source revision. Changing any one of these can invalidate cached
  results or introduce differences in generation.
