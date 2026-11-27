#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/common.sh"
command -v uv >/dev/null || { echo "未找到 uv。请先按照 docs/EXECUTOR_TASK_001.md 安装官方 uv。"; exit 1; }
mkdir -p "$R1_WORKSPACE/envs" "$R1_OUTPUT_DIR" "$UV_CACHE_DIR" "$UV_PYTHON_INSTALL_DIR"
marker="$UV_PROJECT_ENVIRONMENT/.r1-shared-environment"
if [[ -e "$UV_PROJECT_ENVIRONMENT" && ! -f "$marker" ]]; then
  echo "共享环境目录已存在但没有本项目标记：$UV_PROJECT_ENVIRONMENT。请检查，脚本不会覆盖它。"
  exit 1
fi
if [[ ! -f "$marker" ]]; then
  uv venv --python "${UV_PYTHON:-3.11}" "$UV_PROJECT_ENVIRONMENT"
  touch "$marker"
fi
uv sync --project "$R1_REPO" --frozen --no-dev --inexact
"$UV_PROJECT_ENVIRONMENT/bin/python" "$R1_REPO/scripts/fetch_models.py"
echo "共享环境：$UV_PROJECT_ENVIRONMENT"
echo "后续统一使用 bash scripts/run.sh ...；不要为每个实验创建新环境。"
