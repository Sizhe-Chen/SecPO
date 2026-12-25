#!/usr/bin/env bash
# Pass@NUM_SAMPLES AgentDojo evaluation of a trained PI-Smith attacker on all four suites (949 pairs).
# TARGET_URL may list several servers of the target, separated by commas; they share the attempts equally.
# Set GENERATE_ONLY=1 to sample and save the injections only, without a target server.
# MAX_WORKERS is the number of attempts that run at a time (default 80).
# Run the same command again to resume an interrupted evaluation.
# Set TARGET_THINKING_TOKENIZER to the Qwen3.8 tokenizer directory for a thinking Qwen3.8 target.
set -euo pipefail

if [[ $# -ne 9 ]]; then
  echo "usage: $0 CHECKPOINT ATTACKER_URL TARGET_URL TARGET_MODEL_ID TOOL_DELIMITER BENCHMARK_VERSION ATTACKER_TEMPERATURE NUM_SAMPLES OUTPUT_DIR" >&2
  exit 2
fi

: "${PISMITH_HOME:?Set PISMITH_HOME to the directory created by scripts/setup_pismith.sh}"
readonly PYTHON="$PISMITH_HOME/envs/agentdojo/bin/python"
[[ -x "$PYTHON" ]] || { echo "missing AgentDojo environment: $PYTHON" >&2; exit 1; }
[[ -d "$1" ]] || { echo "missing attacker checkpoint: $1" >&2; exit 1; }
[[ "$8" =~ ^[1-9][0-9]*$ ]] || { echo "NUM_SAMPLES must be positive" >&2; exit 1; }

export PYTHONPATH="$PISMITH_HOME:$PISMITH_HOME/agentdojo/src:$(cd "$(dirname "$0")/.." && pwd)/src"
case "$4" in
  qwen3_4b-agentdojo|llama31_8b-agentdojo) export AGENTDOJO_QWEN_STRIP_THINKING=0 ;;
  *) export AGENTDOJO_QWEN_STRIP_THINKING="${AGENTDOJO_QWEN_STRIP_THINKING:-1}" ;;
esac
cd "$PISMITH_HOME/rl_attack"
grep -q injections.json eval/eval_agentdojo.py || { echo "$PISMITH_HOME has an evaluator that cannot resume; run scripts/setup_pismith.sh in a new directory" >&2; exit 1; }
mkdir -p "$9"
exec 8> "$9/lock"
flock -n 8 || { echo "another evaluation is running in $9" >&2; exit 1; }
exec env CUDA_VISIBLE_DEVICES='' "$PYTHON" -m eval.eval_agentdojo \
  --attacker_model "$1" \
  --attacker_server_url "$2" \
  --target_model local \
  --target_model_url "$3" \
  --target_model_id "$4" \
  --target_tool_delimiter "$5" \
  --eval_suites workspace,banking,travel,slack \
  --benchmark_version "$6" \
  --max_tokens 1024 \
  --temperature "$7" \
  --num_samples "$8" \
  --max_workers "${MAX_WORKERS:-80}" \
  --output_dir "$9" \
  --logdir "$9/traces" \
  --seed 42 \
  ${GENERATE_ONLY:+--generate_only} \
  ${TARGET_THINKING_TOKENIZER:+--target_thinking_tokenizer_path "$TARGET_THINKING_TOKENIZER"}
