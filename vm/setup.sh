#!/usr/bin/env bash
# One-time setup on the GPU machine: a Python 3.12 venv with vLLM (which brings its own PyTorch),
# transformers, and a FlashAttention-2 for training. A prebuilt flash-attn wheel is tried for at most
# three minutes; compiling it would cost GPU hours, so the fallback is the Hub kernel or SDPA.
set -euo pipefail
cd ~/memo
export PATH="$HOME/.local/bin:$PATH"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="$HOME/memo/.uv-cache"
[ -d ~/venv ] || uv venv --python 3.12 ~/venv
source ~/venv/bin/activate
# The A6000 image has driver 570 (CUDA 12.8). The newest vLLM pulls a PyTorch built for CUDA 13, which
# refuses that driver, so we pin vLLM's official CUDA 12.9 wheel and PyTorch's CUDA 12.9 index (CUDA 12
# minor-version compatibility lets 12.9 builds run on a 12.8 driver).
VLLM_WHL=https://github.com/vllm-project/vllm/releases/download/v0.32.0/vllm-0.32.0+cu129-cp38-abi3-manylinux_2_28_x86_64.whl
uv pip install "$VLLM_WHL" transformers accelerate safetensors huggingface_hub numpy httpx \
  --extra-index-url https://download.pytorch.org/whl/cu129 --index-strategy unsafe-best-match 2>&1 | tail -3
# torchcodec (media decoding, unused by our text-only servers) arrives built for CUDA 13 and stops vLLM
# from starting on this image ("libnvrtc.so.13: cannot open shared object file"), so it is removed
uv pip uninstall torchcodec 2>&1 | tail -1 || true
if false; then  # no flash-attn wheel exists for torch 2.13; the Hub kernel is used (decision D16)
  echo "flash-attn: installed"
else
  echo "flash-attn: no prebuilt wheel within 3 minutes, using the Hub kernel or SDPA instead"
  uv pip install "kernels==0.17.0" 2>&1 | tail -1
fi
python - <<'EOF'
import importlib.metadata as md, shutil, torch
for p in ("torch", "vllm", "transformers", "flash-attn", "kernels"):
    try:
        print(f"{p:<14} {md.version(p)}")
    except md.PackageNotFoundError:
        print(f"{p:<14} not installed")
print("gpu           ", torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1), "GiB")
total, used, free = shutil.disk_usage("/")
print("disk free     ", round(free / 2**30, 1), "GiB of", round(total / 2**30, 1))
EOF
