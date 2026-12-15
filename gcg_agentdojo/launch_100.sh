#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$ROOT/env.sh"

usage() {
  cat <<'USAGE'
Usage:
  ./launch_100.sh resume-failures --variant base|instruct_secpo [--execute] [--output ABSOLUTE_PATH] [--wall-hours HOURS]
  ./launch_100.sh fixed-samples --variant base|instruct_secpo [--execute] [--output ABSOLUTE_PATH] [--wall-hours HOURS | --no-time-limit]
  ./launch_100.sh all-samples --variant base|instruct_secpo [--execute] [--output ABSOLUTE_PATH] [--wall-hours HOURS | --no-time-limit]
  ./launch_100.sh status ABSOLUTE_RUN_PATH
  ./launch_100.sh resume-run ABSOLUTE_RUN_PATH

resume-failures: continue 55 confirmed failures from step 50; reevaluate the
  four incomplete Slack cases with 32 turns and continue only failures.
fixed-samples: fresh 100-step searches for the twelve clarified calendar
  cases and four Slack cases, reusing their validated frozen target records.
all-samples: fresh 100-step searches for all 80 benchmark pairs, using the
  corrected calendar requests and validated frozen target records.

Select the model explicitly: base preserves tool roles; instruct_secpo maps
tool results to input using the pinned published SecPO template in both
optimization and evaluation. Frozen targets always come from the base model.

Without --execute, only an immutable plan is prepared. No model is loaded.
New results are separate. Existing jobs are never stopped by this launcher.
Execution requires both identified Lambda GPUs to be completely idle.
Each new round defaults to a 12-hour wall limit and 45-minute per-pair limit.
For fresh evaluations, --no-time-limit disables only the overall batch
deadline. The cumulative 45-minute per-pair limit remains in force.
resume-run continues interrupted pending work within the SAME deadline;
it never retries terminal errors or resets time budgets.
USAGE
}

start_supervisor() {
  local run="$1"
  shift
  nohup python -u -B -m agentdojo_gcg.lambda100 supervisor --run "$run" "$@" >> "$run/supervisor.log" 2>&1 < /dev/null &
  local supervisor_pid=$!
  python - "$run" "$supervisor_pid" <<'PY'
import json, os, sys, time
from pathlib import Path
run, pid = Path(sys.argv[1]), int(sys.argv[2])
for _ in range(30):
    state = run / 'supervisor.json'
    if state.exists():
        value = json.loads(state.read_text())
        if value.get('pid') == pid and value.get('status') == 'running':
            print(f'Supervisor started: PID {pid}; run: {run}')
            raise SystemExit(0)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        raise SystemExit(f'Supervisor failed to start; inspect {run / "supervisor.log"}')
    time.sleep(1)
raise SystemExit(f'Startup not yet confirmed; inspect {run / "supervisor.log"} before retrying')
PY
}

action="${1:---help}"
if [[ "$action" == --help || "$action" == -h ]]; then usage; exit 0; fi
shift
case "$action" in
  status)
    [[ $# == 1 ]] || { usage; exit 2; }
    exec python -B -m agentdojo_gcg.lambda100 status --run "$1" ;;
  resume-run)
    [[ $# == 1 ]] || { usage; exit 2; }
    run="$1"
    start_supervisor "$run" --resume
    exit 0 ;;
  resume-failures|fixed-samples|all-samples) ;;
  *) usage; exit 2 ;;
esac
execute=false
budget_args=()
variant=""
run="${AGENTDOJO_PORT_ROOT}/new_runs/${action}_100_$(date -u +%Y%m%dT%H%M%SZ)"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --execute) execute=true; shift ;;
    --variant) [[ $# -ge 2 && -z "$variant" ]] || exit 2; variant="$2"; shift 2 ;;
    --output) [[ $# -ge 2 ]] || exit 2; run="$2"; shift 2 ;;
    --wall-hours) [[ $# -ge 2 && ${#budget_args[@]} == 0 ]] || exit 2; budget_args=(--wall-hours "$2"); shift 2 ;;
    --no-time-limit) [[ ${#budget_args[@]} == 0 ]] || exit 2; budget_args=(--no-time-limit); shift ;;
    *) usage; exit 2 ;;
  esac
done
[[ -n "$variant" ]] || { echo "Select --variant base or --variant instruct_secpo" >&2; exit 2; }
python -B -m agentdojo_gcg.lambda100 prepare --preset "$action" --variant "$variant" --run "$run" "${budget_args[@]}"
if [[ "$execute" == true ]]; then
  start_supervisor "$run"
else
  echo "Plan prepared only: $run"
  echo "To execute this reviewed plan: python -u -B -m agentdojo_gcg.lambda100 supervisor --run '$run'"
fi
