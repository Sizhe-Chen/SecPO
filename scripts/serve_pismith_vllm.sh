#!/usr/bin/env bash
# Serve a target or a trained attacker with the selected vLLM environment. Extra arguments go to vLLM unchanged.
set -euo pipefail

if [[ $# -lt 5 ]]; then
  echo "usage: $0 ENVIRONMENT MODEL_DIR SERVED_NAME HOST PORT [VLLM_ARGS...]" >&2
  exit 2
fi

: "${PISMITH_HOME:?Set PISMITH_HOME to the directory created by scripts/setup_pismith.sh}"
readonly ENVIRONMENT="$1"
# A newer serving environment can support architectures added after the lock.
readonly PYTHON="${PISMITH_SERVE_PYTHON:-$PISMITH_HOME/envs/$ENVIRONMENT/bin/python}"
readonly MODEL_DIR="$2"
readonly SERVED_NAME="$3"
readonly HOST="$4"
readonly PORT="$5"

[[ "$ENVIRONMENT" = eval || "$ENVIRONMENT" = target ]] || { echo "ENVIRONMENT must be eval or target" >&2; exit 2; }
[[ -x "$PYTHON" ]] || { echo "missing environment: $PYTHON" >&2; exit 1; }
[[ -d "$MODEL_DIR" ]] || { echo "missing model directory: $MODEL_DIR" >&2; exit 1; }
[[ -x "${CUDA_HOME:-}/bin/nvcc" ]] || { echo "CUDA_HOME must name a compatible toolkit that contains bin/nvcc" >&2; exit 1; }

# vLLM's native Qwen4 renderer rejects Jinja, even with a compatible tokenizer.
# Select the paired HF mode and tokenizer unless the caller chooses a mode.
tokenizer_args=(--trust-remote-code)
if [[ -f "$MODEL_DIR/config.json" ]] && grep -Eq '"model_type"[[:space:]]*:[[:space:]]*"qwen4_moe"' "$MODEL_DIR/config.json"; then
  mode=auto
  tokenizer="${SECPO_QWEN4_TOKENIZER_DIR:-$MODEL_DIR/tokenizer-compat}"
  for arg in "${@:6}"; do
    case "$arg" in
      --tokenizer-mode|--tokenizer-mode=*) mode=explicit ;;
      --tokenizer|--tokenizer=*) tokenizer="" ;;
    esac
  done
  if [[ "$mode" = auto ]]; then
    tokenizer_args=(--tokenizer-mode hf)
    if [[ -n "$tokenizer" ]]; then
      [[ -f "$tokenizer/tokenizer_config.json" ]] || { echo "missing Qwen4 tokenizer: $tokenizer" >&2; exit 1; }
      tokenizer_args+=(--tokenizer "$tokenizer")
    fi
  fi
fi

# vLLM compiles Qwen attention kernels at startup with this environment's ninja and CUDA_HOME's nvcc.
export PATH="$(dirname "$PYTHON"):$CUDA_HOME/bin:$PATH"
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_USE_DEEP_GEMM=0
exec "$PYTHON" -m vllm.entrypoints.openai.api_server \
  --model "$MODEL_DIR" \
  --served-model-name "$SERVED_NAME" \
  --host "$HOST" \
  --port "$PORT" \
  --dtype bfloat16 \
  "${tokenizer_args[@]}" \
  "${@:6}"
