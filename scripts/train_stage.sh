#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
stage=${1:?Usage: bash scripts/train_stage.sh teacher|video|adapter|action [GPU-count] [Hydra overrides...]}
shift
gpus=
if [[ ${1:-} =~ ^[0-9]+$ ]]; then gpus=$1; shift; fi
for arg in "$@"; do
  case "$arg" in
    task=*|output_dir=*) echo 'Choose the stage by name and set STAGE_OUTPUT for a custom output directory.' >&2; exit 2 ;;
  esac
done
base=checkpoints/fastwam_release
teacher=${TRAJWAM_TEACHER:-runs/teacher/checkpoints/weights/step_004906.pt}
video=${TRAJWAM_VIDEO:-runs/video/checkpoints/weights/step_005000.pt}
adapter=${TRAJWAM_ADAPTER:-runs/adapter/checkpoints/weights/step_001000.pt}
required=("$base/robotwin_uncond_3cam_384_dataset_stats.json" datasets/domino/meta/info.json)
task=domino_$stage
strategy=zero2
case "$stage" in
  teacher) task=domino_trajwam; gpus=${gpus:-2} ;;
  video) strategy=zero2_cpu_offload ;;
  adapter) required+=("$teacher" "$video" "$base/robotwin_uncond_3cam_384.pt") ;;
  action) strategy=zero1; required+=("$teacher" "$video" "$adapter") ;;
  *) echo 'Expected teacher, video, adapter or action' >&2; exit 2 ;;
esac
if [[ $stage != adapter ]]; then required+=("$base/robotwin_uncond_3cam_384_joint.pt"); fi
if [[ $stage != video ]]; then required+=(datasets/domino/mask/chunk-000/observation.images.cam_high/episode_000000.mp4 datasets/domino/interaction_phase_review/interaction_phase_gates.jsonl); fi
if [[ $stage == teacher ]]; then required+=(datasets/domino/meta/joint_train_val_split_seed42_5per_task.json); fi
for path in "${required[@]}"; do
  [[ -f $path && -s $path ]] || { echo "Missing $stage input: $path" >&2; exit 1; }
done
compgen -G 'datasets/domino/text_embeds_cache/*.pt' >/dev/null || { echo 'Missing text embeddings. See Data preparation in README.md.' >&2; exit 1; }
out=${STAGE_OUTPUT:-./runs/$stage}
if [[ -e $out/config.yaml ]]; then
  echo "Existing run: $out. Choose a new STAGE_OUTPUT to avoid overwriting it." >&2; exit 1
fi
export ACCELERATE_CONFIG_FILE="scripts/accelerate_configs/accelerate_${strategy}_ds.yaml"
export DIFFSYNTH_DOWNLOAD_SOURCE=${DIFFSYNTH_DOWNLOAD_SOURCE:-huggingface}
export STAGE_OUTPUT="$out"
exec bash scripts/train_zero2.sh "${gpus:-4}" "task=$task" "$@"
