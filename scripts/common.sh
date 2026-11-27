#!/usr/bin/env bash
set -euo pipefail
R1_REPO="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export R1_WORKSPACE="${R1_WORKSPACE:-/home/yang/ACT}"
export UV_PROJECT_ENVIRONMENT="${UV_PROJECT_ENVIRONMENT:-$R1_WORKSPACE/envs/r1-shared}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$R1_WORKSPACE/.uv-cache}"
export UV_PYTHON_INSTALL_DIR="${UV_PYTHON_INSTALL_DIR:-$R1_WORKSPACE/.uv-python}"
export R1_OUTPUT_DIR="${R1_OUTPUT_DIR:-$R1_WORKSPACE/outputs/r1-handover/phase1}"
