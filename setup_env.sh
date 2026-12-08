#!/usr/bin/env bash
# Sourced by every GPU job: builds a venv in /tmp (never on CephFS, per NRP policy)
# and prints the GPU it landed on.  No sleeps, no long-lived idle processes.
set -euo pipefail
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' .')
# Recent cu128 wheels no longer ship Volta (sm_70) kernels; cu126 still does.
if [ "$CAP" -lt 75 ]; then TORCH_INDEX=https://download.pytorch.org/whl/cu126; else TORCH_INDEX=https://download.pytorch.org/whl/cu128; fi
echo "compute_cap=$CAP torch_index=$TORCH_INDEX"
python -m venv /tmp/santa-venv
source /tmp/santa-venv/bin/activate
python -m pip install -q --upgrade pip
python -m pip install -q torch --index-url "$TORCH_INDEX"
python -m pip install -q -r /repo/requirements.txt
# Fail fast if this torch build has no kernels for the GPU.
python -c "import torch, transformers; x = torch.randn(64, 64, device='cuda'); (x @ x).sum().item(); print('torch', torch.__version__, 'transformers', transformers.__version__, 'gpu', torch.cuda.get_device_name(), 'capability', torch.cuda.get_device_capability(), 'archs', torch.cuda.get_arch_list())"
python /repo/tests/test_backend.py
