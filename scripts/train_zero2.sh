#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${REPO_ROOT}/.cache/triton/train_zero2}"
ACCELERATE_CONFIG_FILE="${ACCELERATE_CONFIG_FILE:-scripts/accelerate_configs/accelerate_zero2_ds.yaml}"
[[ -f "${ACCELERATE_CONFIG_FILE}" ]] || {
  echo "Error: Accelerate config does not exist: ${ACCELERATE_CONFIG_FILE}" >&2
  exit 1
}

NPROC_PER_NODE="${1:?Usage: bash scripts/train_zero2.sh <nproc_per_node> [hydra_overrides...]}"
shift

EXTRA_ARGS=("$@")
MAIN_PROCESS_PORT="${MASTER_PORT:-29500}"

is_integer() {
  [[ "${1}" =~ ^[0-9]+$ ]]
}

if ! [[ $NPROC_PER_NODE =~ ^[1-9][0-9]*$ ]]; then
  echo 'Expected a positive GPU count.' >&2
  exit 2
fi

if [[ ${NNODES:-1} != 1 || ${NODE_RANK:-0} != 0 ]]; then
  echo 'This launcher supports single-node training. Use one process per GPU on one host.' >&2
  exit 2
fi

if [[ "${ACCELERATE_CONFIG_FILE}" == *cpu_offload* && -z "${OMP_NUM_THREADS:-}" ]]; then
  CPU_BUDGET="${SLURM_CPUS_PER_TASK:-$(nproc)}"
  if is_integer "${CPU_BUDGET}" && ((CPU_BUDGET > 0)); then
    THREADS_PER_PROCESS=$((CPU_BUDGET / NPROC_PER_NODE))
    ((THREADS_PER_PROCESS > 0)) || THREADS_PER_PROCESS=1
    export OMP_NUM_THREADS="${THREADS_PER_PROCESS}"
    export MKL_NUM_THREADS="${MKL_NUM_THREADS:-${THREADS_PER_PROCESS}}"
  fi
fi

extract_task_basename() {
  local cfg="$1"
  if [[ "${cfg}" == task/* ]]; then
    local name="${cfg#task/}"
    name="${name%.yaml}"
    echo "${name}"
    return 0
  fi
  return 1
}

TASK_BASENAME="train"
for ((i = 0; i < ${#EXTRA_ARGS[@]}; i++)); do
  arg="${EXTRA_ARGS[$i]}"
  case "${arg}" in
    --config-name)
      if ((i + 1 < ${#EXTRA_ARGS[@]})); then
        next="${EXTRA_ARGS[$((i + 1))]}"
        if parsed="$(extract_task_basename "${next}")"; then
          TASK_BASENAME="${parsed}"
        fi
      fi
      ;;
    --config-name=*)
      cfg="${arg#--config-name=}"
      if parsed="$(extract_task_basename "${cfg}")"; then
        TASK_BASENAME="${parsed}"
      fi
      ;;
    task=*)
      cfg="${arg#task=}"
      cfg="${cfg%.yaml}"
      TASK_BASENAME="${cfg}"
      ;;
  esac
done

RUN_ID="${RUN_ID:-$(date +%Y-%m-%d_%H-%M-%S)}"
echo "[launch] nproc_per_node=${NPROC_PER_NODE} master_process_port=${MAIN_PROCESS_PORT} run_id=${RUN_ID} accelerate_config=${ACCELERATE_CONFIG_FILE} omp_num_threads=${OMP_NUM_THREADS:-unset}"

output_dir=${STAGE_OUTPUT:-./runs/${TASK_BASENAME}/${RUN_ID}}
accelerate launch \
  --config_file "${ACCELERATE_CONFIG_FILE}" \
  --num_processes "${NPROC_PER_NODE}" \
  --main_process_port "${MAIN_PROCESS_PORT}" \
  scripts/train.py \
  "output_dir=\"${output_dir//\"/\\\"}\"" \
  "wandb.name=${TASK_BASENAME}" \
  "${EXTRA_ARGS[@]}"
