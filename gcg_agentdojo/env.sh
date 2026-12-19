# Source only; starts no job. Placeholder paths — set them for your host.
# PYTHONPATH must include this directory so `gcg` and `agentdojo_gcg` import.
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$HERE:$HERE/../src:/path/to/agentdojo/src:/path/to/runtime_deps${PYTHONPATH:+:$PYTHONPATH}"
export AGENTDOJO_FUTURE_EVAL_ROOT="$HERE"
export GIT_OPTIONAL_LOCKS=0
export PYTHONDONTWRITEBYTECODE=1
