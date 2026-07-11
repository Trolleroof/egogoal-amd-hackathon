#!/usr/bin/env bash
set -euo pipefail

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
PYTHON=.venv/bin/python
"$PYTHON" -c 'import torch; assert torch.cuda.is_available(), "CUDA PyTorch is required"; print(torch.cuda.get_device_name(0))'
"$PYTHON" src/gpu_score_tune.py
"$PYTHON" src/retarget_penalty.py --scoring
