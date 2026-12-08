#!/usr/bin/env bash
# Sourced by every GPU job: builds a venv in /tmp (never on CephFS, per NRP policy)
# and prints the GPU it landed on.  No sleeps, no long-lived idle processes.
set -euo pipefail
# Match CPU threads to the pod's CPU limit.  Without this torch starts one
# thread per host core (e.g. 55 on a 2-CPU pod) and gets throttled to a crawl.
if [ -r /sys/fs/cgroup/cpu.max ] && read -r QUOTA PERIOD < /sys/fs/cgroup/cpu.max && [ "$QUOTA" != "max" ]; then
  NCPU=$(( (QUOTA + PERIOD - 1) / PERIOD ))
else
  NCPU=$(nproc)
fi
export OMP_NUM_THREADS=$NCPU MKL_NUM_THREADS=$NCPU OPENBLAS_NUM_THREADS=$NCPU
export PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' .')
# Recent cu128 wheels no longer ship Volta (sm_70) kernels; cu126 still does.
if [ "$CAP" -lt 75 ]; then TORCH_INDEX=https://download.pytorch.org/whl/cu126; else TORCH_INDEX=https://download.pytorch.org/whl/cu128; fi
echo "compute_cap=$CAP torch_index=$TORCH_INDEX cpu_threads=$NCPU"
python -m venv /tmp/santa-venv
source /tmp/santa-venv/bin/activate
python -m pip install -q --upgrade pip
python -m pip install -q torch --index-url "$TORCH_INDEX"
python -m pip install -q -r /repo/requirements.txt
# Fail fast if this torch build has no kernels for the GPU.
python -c "import torch, transformers; x = torch.randn(64, 64, device='cuda'); (x @ x).sum().item(); print('torch', torch.__version__, 'transformers', transformers.__version__, 'gpu', torch.cuda.get_device_name(), 'capability', torch.cuda.get_device_capability(), 'archs', torch.cuda.get_arch_list())"
# The CPU unit tests take a few minutes on 2 CPUs; only the validate Job runs them.
if [ "${RUN_CPU_TESTS:-0}" = "1" ]; then python /repo/tests/test_backend.py; fi
