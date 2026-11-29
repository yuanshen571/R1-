#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/common.sh"
export TORCH_HOME="${TORCH_HOME:-$R1_WORKSPACE/.torch-cache}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
TASK9_PROFILE="leftward_12cm_left_mount_rx_minus90_black_table_head_only_v1"
TASK9_OUTPUT_ROOT="${TASK9_OUTPUT_ROOT:-$R1_WORKSPACE/outputs/r1-handover/phase9-black-table-head-only}"
if [[ ! -f "$UV_PROJECT_ENVIRONMENT/.r1-shared-environment" ]]; then
  echo "请先准备已有的共享环境。"; exit 1
fi
task9_command="${1:-}"
if [[ $# -gt 0 ]]; then shift; fi
cd "$R1_REPO"
case "$task9_command" in
  preview) exec "$UV_PROJECT_ENVIRONMENT/bin/python" scripts/preview_task9_scene.py --config configs/task9_collect.yaml --output "$TASK9_OUTPUT_ROOT/preview" "$@" ;;
  center) exec "$UV_PROJECT_ENVIRONMENT/bin/python" -m r1_handover.task9 --output "$TASK9_OUTPUT_ROOT/center" "$@" ;;
  preflight) exec "$UV_PROJECT_ENVIRONMENT/bin/python" -m r1_handover.pipeline_checks --config configs/task9_collect.yaml --output "$TASK9_OUTPUT_ROOT/preflight" "$@" ;;
  collect) exec "$UV_PROJECT_ENVIRONMENT/bin/python" -m r1_handover.collect --config configs/task9_collect.yaml --output "$TASK9_OUTPUT_ROOT/data" "$@" ;;
  approve) exec "$UV_PROJECT_ENVIRONMENT/bin/python" -m r1_handover.act_data --authorized-new-leftward-pipeline "$@" ;;
  train) exec "$UV_PROJECT_ENVIRONMENT/bin/python" -m r1_handover.act_train --config configs/task9_act.yaml --output "$TASK9_OUTPUT_ROOT/training" "$@" ;;
  rollout) exec "$UV_PROJECT_ENVIRONMENT/bin/python" -m r1_handover.act_rollout --expected-task-profile "$TASK9_PROFILE" --output "$TASK9_OUTPUT_ROOT/rollouts" "$@" ;;
  *) echo "Usage: bash scripts/task9.sh {preview|center|preflight|collect|approve|train|rollout} [arguments]"; exit 2 ;;
esac
