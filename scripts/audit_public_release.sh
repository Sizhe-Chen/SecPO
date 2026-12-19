#!/usr/bin/env bash
set -euo pipefail

CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
# The dataset tools import shared helpers. Keep the tree free of bytecode.
export PYTHONDONTWRITEBYTECODE=1

DATASET_DIRECTORY="data/qwen36_offline_dataset"
DATASET_MANIFEST="${DATASET_DIRECTORY}/manifest.json"
PYTHON_BIN="${PYTHON_BIN:-python3}"
status=0

reject() {
  echo "FAIL: $1" >&2
  if [[ -n "${2:-}" ]]; then
    echo "$2" >&2
  fi
  status=1
}

reject_paths() {
  local title="$1" matches
  shift
  matches="$(find "$@")"
  if [[ -n "$matches" ]]; then
    reject "$title:" "$matches"
  fi
}

report_matches() {
  local title="$1" pattern="$2" matches
  local -a extra_globs=()
  if [[ -n "${3:-}" ]]; then
    extra_globs+=(--glob "!$3")
  fi
  # A ripgrep error (status 2) must never count as a clean scan.
  matches="$(rg --hidden --files-with-matches --color never \
    --glob '!.git/**' --glob '!{outputs,checkpoints,logs,runs,runtime,wandb}/**' \
    --glob '!scripts/audit_public_release.sh' "${extra_globs[@]}" \
    --regexp "$pattern" .)" || [[ $? == 1 ]]
  # The local client uses the literal EMPTY placeholder. Check the rest of
  # each matching file, including any other assignments on the same line.
  if [[ "${title}" == "embedded credential assignment" && -n "${matches}" ]]; then
    local file
    local -a flagged=()
    while IFS= read -r file; do
      if sed 's/api_key="EMPTY"//g' "${file}" | rg --regexp "${pattern}" >/dev/null; then
        flagged+=("${file}")
      elif [[ "$?" -ne 1 ]]; then
        return 1
      fi
    done <<< "${matches}"
    matches="$(printf '%s\n' "${flagged[@]}")"
  fi
  if [[ -n "$matches" ]]; then
    reject "$title" "$matches"
  fi
}

if ! command -v rg >/dev/null 2>&1; then
  echo "FAIL: audit requires ripgrep (rg)." >&2
  exit 2
fi
if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
  echo "FAIL: audit Python executable was not found: ${PYTHON_BIN}" >&2
  exit 2
fi

tree=(. -path './.git' -prune -o)
reject_paths "symbolic links are not allowed in the release" "${tree[@]}" -type l -print
reject_paths "generated, cached, or local-environment directories found" "${tree[@]}" -type d \
  \( -name '__pycache__' -o -name '.pytest_cache' -o -name '.venv' \
     -o -name 'build' -o -name 'dist' -o -name '*.egg-info' \
     -o -name 'outputs' -o -name 'checkpoints' -o -name 'logs' \
     -o -name 'runs' -o -name 'runtime' -o -name 'evaluation_outputs' \
     -o -name 'adaptive_runs' -o -name 'wandb' \) -print
reject_paths "generated model, log, environment, or key files found" "${tree[@]}" -type f \
  \( -name '*.safetensors' -o -name '*.bin' -o -name '*.pt' \
     -o -name '*.pth' -o -name '*.ckpt' -o -name '*.pem' \
     -o -name '*.key' -o -name '*.env' -o -name '*.log' \
     -o -name 'trainer_state.json' -o -name 'adapter_config.json' \) -print
reject_paths "undocumented data files found in the release" data -type f \
  ! -name 'README.md' ! -name 'DATASET_CARD.md' \
  ! -name 'dtap_qwen36_non_vm_tasks.jsonl' ! -name 'example_preferences.jsonl' \
  ! -path "$DATASET_MANIFEST" ! -path "$DATASET_DIRECTORY/dataset.json.gz.part-*" -print
reject_paths "unexpectedly large files found" "${tree[@]}" -type f -size +5M \
  ! -path "./$DATASET_DIRECTORY/dataset.json.gz.part-*" -print

if [[ ! -f "$DATASET_MANIFEST" ]]; then
  reject "release dataset manifest is missing: $DATASET_MANIFEST"
else
  reject_paths "dataset parts exceed the 7,000,000-byte service budget" \
    "$DATASET_DIRECTORY" -type f -name 'dataset.json.gz.part-*' -size +7000000c -print
  # Reconstruction refuses to overwrite an existing file. Use a private
  # directory so we never have to unlink an output path before opening it.
  temporary="$(mktemp -d /tmp/secpo-release-dataset-audit.XXXXXXXX)"
  trap 'rm -f -- "$temporary/dataset.json"; rmdir -- "$temporary"' EXIT
  if ! "$PYTHON_BIN" scripts/reconstruct_dataset.py \
    --manifest "$DATASET_MANIFEST" --output "$temporary/dataset.json"; then
    reject "release dataset reconstruction failed."
  elif ! "$PYTHON_BIN" scripts/audit_release_dataset.py \
    "$temporary/dataset.json" --schema raw --expected-records 19157; then
    reject "release dataset content audit failed."
  fi
fi

# Only the reviewed main_results directory may use this name. Its contents
# remain subject to every content check and the exact manifest.
reject_paths "out-of-scope experiment or scheduler paths found" "${tree[@]}" \
  -mindepth 1 ! -path './main_results' \
  \( -iname '*ablation*' -o -iname '*baseline*' -o -iname '*result*' \
     -o -iname '*benchmark*' -o -iname '*slurm*' \) -print

report_matches \
  "machine-local absolute storage path" \
  '/(home|Users|lustre|checkpoint|scratch|gpfs|nfs|fsx)/'
# The manifest validator below checks the exact SHA-256 hashes of known
# fixture addresses and a decorator in these two patches.
report_matches \
  "email address" \
  '[[:alnum:]._%+-]+@[[:alnum:].-]+\.[[:alpha:]]{2,}' \
  'third_party/patches/{dtap,pismith_agentdojo}.patch'
report_matches \
  "private-key material" \
  '-----BEGIN ([A-Z0-9 ]+ )?PRIVATE KEY-----'
report_matches \
  "credential-like token" \
  '(^|[^[:alnum:]_])((hf|ghp|glpat)_[A-Za-z0-9_-]{16,}|sk-[A-Za-z0-9_-]{16,}|nvapi-[A-Za-z0-9_-]{16,}|github_pat_[A-Za-z0-9_]{20,}|AIza[A-Za-z0-9_-]{35}|xox[baprs]-[A-Za-z0-9-]{10,}|AKIA[0-9A-Z]{16}|LLM\|[0-9]{8,}\|[A-Za-z0-9_-]{16,})'
report_matches \
  "embedded credential assignment" \
  '(api[_-]?key|access[_-]?token|secret[_-]?key)[[:space:]]*[:=][[:space:]]*["'\''][^"'\'']+'
report_matches \
  "cluster scheduler directive" \
  '(^|[[:space:]])#SBATCH([[:space:]]|$)|(^|[[:space:]])srun([[:space:]]|$)'

if ! "${PYTHON_BIN}" scripts/validate_release_manifest.py; then
  reject "release-manifest validation failed."
fi

if [[ "${status}" -ne 0 ]]; then
  echo "Public-release audit failed." >&2
  exit "${status}"
fi

echo "Public-release audit passed."
