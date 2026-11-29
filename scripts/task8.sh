#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/common.sh"
export TORCH_HOME="${TORCH_HOME:-$R1_WORKSPACE/.torch-cache}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
TASK8_PROFILE="leftward_12cm_left_mount_rx_minus90_black_table_v1"
TASK8_OUTPUT_ROOT="${TASK8_OUTPUT_ROOT:-$R1_WORKSPACE/outputs/r1-handover/phase8-black-table-dual}"
if [[ ! -f "$UV_PROJECT_ENVIRONMENT/.r1-shared-environment" ]]; then
  echo "请先准备已有的共享环境。"; exit 1
fi
task8_command="${1:-}"
if [[ $# -gt 0 ]]; then shift; fi
cd "$R1_REPO"
case "$task8_command" in
  preview) exec "$UV_PROJECT_ENVIRONMENT/bin/python" scripts/preview_task8_scene.py --config configs/task8_collect.yaml --output "$TASK8_OUTPUT_ROOT/preview" "$@" ;;
  center) exec "$UV_PROJECT_ENVIRONMENT/bin/python" -m r1_handover.task8 --output "$TASK8_OUTPUT_ROOT/center" "$@" ;;
  preflight) exec "$UV_PROJECT_ENVIRONMENT/bin/python" -m r1_handover.pipeline_checks --config configs/task8_collect.yaml --output "$TASK8_OUTPUT_ROOT/preflight" "$@" ;;
  collect) exec "$UV_PROJECT_ENVIRONMENT/bin/python" -m r1_handover.collect --config configs/task8_collect.yaml --output "$TASK8_OUTPUT_ROOT/data" "$@" ;;
  approve) exec "$UV_PROJECT_ENVIRONMENT/bin/python" -m r1_handover.act_data --authorized-new-leftward-pipeline "$@" ;;
  train) exec "$UV_PROJECT_ENVIRONMENT/bin/python" -m r1_handover.act_train --config configs/task8_act.yaml --output "$TASK8_OUTPUT_ROOT/training" "$@" ;;
  rollout) exec "$UV_PROJECT_ENVIRONMENT/bin/python" -m r1_handover.act_rollout --expected-task-profile "$TASK8_PROFILE" --output "$TASK8_OUTPUT_ROOT/rollouts" "$@" ;;
  *) echo "Usage: bash scripts/task8.sh {preview|center|preflight|collect|approve|train|rollout} [arguments]"; exit 2 ;;
esac
