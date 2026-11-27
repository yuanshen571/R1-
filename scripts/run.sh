#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/common.sh"
if [[ ! -f "$UV_PROJECT_ENVIRONMENT/.r1-shared-environment" ]]; then
  echo "尚未准备共享环境，请先运行 bash scripts/setup.sh。"; exit 1
fi
cd "$R1_REPO"
exec "$UV_PROJECT_ENVIRONMENT/bin/python" -m r1_handover.cli "$@"
