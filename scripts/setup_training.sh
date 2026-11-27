#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/common.sh"
mode="${1:-cuda}"
if [[ "$mode" != cuda && "$mode" != cpu ]]; then
  echo "Usage: bash scripts/setup_training.sh [cuda|cpu]"; exit 2
fi
if [[ ! -f "$UV_PROJECT_ENVIRONMENT/.r1-shared-environment" ]]; then
  echo "请先运行 bash scripts/setup.sh，复用带项目标记的共享环境。"; exit 1
fi
if [[ "$mode" == cuda ]]; then
  command -v nvidia-smi >/dev/null || { echo "没有找到 NVIDIA 驱动工具，请先报告服务器状态。"; exit 1; }
  nvidia-smi
fi
# Same environment and frozen lock, never remove unrelated experimental packages.
uv sync --project "$R1_REPO" --frozen --inexact --extra "train-$mode" --group dev
export TORCH_HOME="${TORCH_HOME:-$R1_WORKSPACE/.torch-cache}"
"$UV_PROJECT_ENVIRONMENT/bin/python" - "$mode" <<'PY'
import sys
import torch
import torchvision
print('torch:', torch.__version__, 'torchvision:', torchvision.__version__, 'CUDA runtime:', torch.version.cuda)
if sys.argv[1] == 'cuda':
    if not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable. Preserve environment and report driver/runtime details; do not silently switch to CPU or upgrade the driver.')
    a = torch.randn(32, 32, device='cuda')
    print('GPU:', torch.cuda.get_device_name(), 'compute capability:', torch.cuda.get_device_capability())
    print('CUDA matmul:', (a @ a).isfinite().all().item())
    torch.cuda.synchronize()
PY
