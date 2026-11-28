#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/common.sh"
export TORCH_HOME="${TORCH_HOME:-$R1_WORKSPACE/.torch-cache}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
TASK7_OUTPUT_ROOT="${TASK7_OUTPUT_ROOT:-$R1_WORKSPACE/outputs/r1-handover/phase7-left-mount90}"
if [[ ! -f "$UV_PROJECT_ENVIRONMENT/.r1-shared-environment" ]]; then
  echo "请先准备已有的共享环境。"; exit 1
fi
task7_command="${1:-}"
if [[ $# -gt 0 ]]; then shift; fi
cd "$R1_REPO"
case "$task7_command" in
  mount-preview) exec "$UV_PROJECT_ENVIRONMENT/bin/python" scripts/preview_left_mount_alignment.py --config configs/task7_scene.yaml --output "$TASK7_OUTPUT_ROOT/mount-preview" "$@" ;;
  center) exec "$UV_PROJECT_ENVIRONMENT/bin/python" -m r1_handover.task7 --output "$TASK7_OUTPUT_ROOT/center" "$@" ;;
  preflight) exec "$UV_PROJECT_ENVIRONMENT/bin/python" -m r1_handover.pipeline_checks --config configs/task7_collect.yaml --output "$TASK7_OUTPUT_ROOT/preflight" "$@" ;;
  collect) exec "$UV_PROJECT_ENVIRONMENT/bin/python" -m r1_handover.collect --config configs/task7_collect.yaml --output "$TASK7_OUTPUT_ROOT/data" "$@" ;;
  approve) exec "$UV_PROJECT_ENVIRONMENT/bin/python" -m r1_handover.act_data --authorized-new-leftward-pipeline "$@" ;;
  train) exec "$UV_PROJECT_ENVIRONMENT/bin/python" -m r1_handover.act_train --config configs/task7_act.yaml --output "$TASK7_OUTPUT_ROOT/training" "$@" ;;
  rollout) exec "$UV_PROJECT_ENVIRONMENT/bin/python" -m r1_handover.act_rollout --expected-task-profile leftward_12cm_left_mount_rx_minus90_v2 --output "$TASK7_OUTPUT_ROOT/rollouts" "$@" ;;
  *) echo "Usage: bash scripts/task7.sh {mount-preview|center|preflight|collect|approve|train|rollout} [arguments]"; exit 2 ;;
esac
