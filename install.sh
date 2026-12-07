#!/bin/bash
# Local install for Apple Silicon macOS. Requires: uv (https://docs.astral.sh/uv/), Node >= 20, ~12 GB free disk (more for datasets).
set -e; cd "$(dirname "$0")"
[ -d vendor/ml-depth-pro-2 ] || git clone --depth 1 https://github.com/apple-aiml-research/ml-depth-pro-2 vendor/ml-depth-pro-2
[ -d vendor/UniDepth ] || git clone --depth 1 https://github.com/lpiccinelli-eth/UniDepth vendor/UniDepth      # optional baseline (CC BY-NC 4.0)
uv sync && uv pip install -e . einops tables tabulate termcolor pandas wandb
# Open3D wheels link /opt/homebrew/opt/libusb; if Homebrew libusb is absent, run: uv run python scripts/fix_open3d_libusb.py
uv run python scripts/fix_open3d_libusb.py || true
(cd frontend && npm install && npm run build)
echo "Installed. Next: uv run python scripts/download_models.py   then   ./run.sh"
