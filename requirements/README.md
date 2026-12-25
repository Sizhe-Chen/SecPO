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
python -m pytest -q
```

In each new shell, run `source .venv/bin/activate` from this checkout.
The editable install uses your current source files. If a command is
missing, compare `which python` with `which secpo-train`.

[experiments.txt](experiments.txt) pins PyTorch 2.14.0 and a specific
vLLM development wheel by URL and SHA-256. This build recognizes the
Qwen4 MoE architecture. See the [Qwen4 serving recipe](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B).
The [experiments extra](../pyproject.toml) selects Transformers 5.27.1,
PEFT 0.22.0, Tinker 0.43.0, DeepSpeed 0.20.3 and the evaluation packages.
The file pins the main runtime components. Save `uv pip freeze` alongside
each experiment to record the transitive versions as well.

**If vLLM fails at startup with `curand.h: No such file or directory`**,
check whether your toolkit includes the cuRAND development headers.
We also tested the built-in sampler on an H100 with
`export VLLM_USE_FLASHINFER_SAMPLER=0` before starting vLLM. Use the
same sampler throughout comparisons. This switch only affects sampling.

## What else does each experiment need?

| Experiment | What to prepare after installation |
| --- | --- |
| [Local training](../src/secpo/README.md) and [online workers](../src/secpo/backends/README.md) | Matching response labels and weights. Check the GPU count in the launch config. |
| [Tinker](../src/secpo/tinker/README.md) | A tokenizer for preflight. A live run also needs a supported model and an account. |
| [SEP](../docs/sep_static/README.md) and [utility](../docs/utility/README.md) | Benchmark inputs. Some protocols use a judge service. |
| [AgentDojo](../docs/agentdojo/README.md) and [AgentDyn](../docs/agentdyn/README.md) | Two separate source checkouts. Both import as `agentdojo`. Each CLI selects the verified checkout in its own process. Leave both out of site-packages. |
| [Elastic](../docs/elastic/README.md) | The exact external detector files. The loader verifies their digests. |
| [DTaP](../docs/dtap/README.md) | Verify and install the external SDK into this environment. DTaP also provisions its own isolated task services, browsers, containers and per-project dependencies. |
| [PI-Smith](../docs/pismith/README.md) | Use this environment for vLLM and SEP evaluation. The external trainer and its AgentDojo client need the older stack below. |

The [research checkout](../docs/RELEASE_SCOPE.md#research-source-and-public-export)
also contains `gcg_agentdojo/README.md`. Use the shared interpreter and
the clean AgentDojo checkout for that module. `moe_security/README.md` uses
the shared environment too. In `agentdojo_defenses/README.md`, every adapter
with extra dependencies gets an environment of its own.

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

- For config generation alone, install PyYAML and set `PYTHONPATH=src`.
- For preflight or local development without the NVIDIA serving wheel,
  use `uv pip install -e '.[qwen4,tinker,test]'` with a compatible PyTorch
  build. Hardware-specific training and serving still depend on your device.
- To reproduce the original package versions, use a clean environment
  with `python -m pip install -r requirements.txt` followed by
  `python -m pip install -e .`. That Transformers version predates Qwen4.
  Keep this historical environment separate from the shared one. For
  historical PI-Smith, omit `--shared` to use its four original lockfiles.
- When resuming a run, keep its original software versions, checkpoints
  and source revision. Changing any one of these can invalidate cached
  results or introduce differences in generation.
