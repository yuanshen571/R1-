#!/usr/bin/env bash
set -euo pipefail
export R1_OUTPUT_DIR="${R1_OUTPUT_DIR:-${R1_WORKSPACE:-/home/yang/ACT}/outputs/r1-handover/phase4-act}"
source "$(dirname -- "$0")/common.sh"
export TORCH_HOME="${TORCH_HOME:-$R1_WORKSPACE/.torch-cache}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
if [[ ! -f "$UV_PROJECT_ENVIRONMENT/.r1-shared-environment" ]]; then
  echo "请先准备同一个共享环境。"; exit 1
fi
command="${1:-}"
if [[ $# -gt 0 ]]; then shift; fi
case "$command" in
  approve) module=r1_handover.act_data ;;
  train) module=r1_handover.act_train ;;
  rollout) module=r1_handover.act_rollout ;;
  *) echo "Usage: bash scripts/task4.sh {approve|train|rollout} [arguments]"; exit 2 ;;
esac
cd "$R1_REPO"
exec "$UV_PROJECT_ENVIRONMENT/bin/python" -m "$module" "$@"
