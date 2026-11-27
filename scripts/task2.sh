#!/usr/bin/env bash
set -euo pipefail
export R1_OUTPUT_DIR="${R1_OUTPUT_DIR:-${R1_WORKSPACE:-/home/yang/ACT}/outputs/r1-handover/phase2-left-five-finger}"
source "$(dirname -- "$0")/common.sh"
if [[ ! -f "$UV_PROJECT_ENVIRONMENT/.r1-shared-environment" ]]; then
  echo "尚未准备共享环境，请先运行 bash scripts/setup.sh。"; exit 1
fi
cd "$R1_REPO"
exec "$UV_PROJECT_ENVIRONMENT/bin/python" -m r1_handover.pick_place "$@"
