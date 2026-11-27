#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/common.sh"
export TORCH_HOME="${TORCH_HOME:-$R1_WORKSPACE/.torch-cache}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
TASK5_OUTPUT_ROOT="${TASK5_OUTPUT_ROOT:-$R1_WORKSPACE/outputs/r1-handover/phase5-leftward}"
if [[ ! -f "$UV_PROJECT_ENVIRONMENT/.r1-shared-environment" ]]; then
  echo "请先准备已有的共享环境。"; exit 1
fi
task5_command="${1:-}"
if [[ $# -gt 0 ]]; then shift; fi
cd "$R1_REPO"
case "$task5_command" in
  preflight) exec "$UV_PROJECT_ENVIRONMENT/bin/python" -m r1_handover.pipeline_checks "$@" ;;
  collect) exec "$UV_PROJECT_ENVIRONMENT/bin/python" -m r1_handover.collect --config configs/task5_collect.yaml --output "$TASK5_OUTPUT_ROOT/data" "$@" ;;
  approve) exec "$UV_PROJECT_ENVIRONMENT/bin/python" -m r1_handover.act_data --authorized-new-leftward-pipeline "$@" ;;
  train) exec "$UV_PROJECT_ENVIRONMENT/bin/python" -m r1_handover.act_train --config configs/task5_act.yaml --output "$TASK5_OUTPUT_ROOT/training" "$@" ;;
  rollout) exec "$UV_PROJECT_ENVIRONMENT/bin/python" -m r1_handover.act_rollout --output "$TASK5_OUTPUT_ROOT/rollouts" "$@" ;;
  *) echo "Usage: bash scripts/task5.sh {preflight|collect|approve|train|rollout} [arguments]"; exit 2 ;;
esac
