#!/usr/bin/env bash
set -euo pipefail

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
PYTHON=.venv/bin/python
"$PYTHON" -c 'import torch; assert torch.cuda.is_available(), "CUDA PyTorch is required"; print(torch.cuda.get_device_name(0))'
mkdir -p outputs
# Keep both independent batched PyTorch passes on the pod at once; the score
# candidate is the source of truth, while refinement is an optional parallel
# diagnostic and must not overwrite it.
"$PYTHON" src/gpu_score_tune.py > outputs/gpu_score_tune.log 2>&1 & score_pid=$!
"$PYTHON" src/gpu_refine_trajectory.py > outputs/gpu_refine_trajectory.log 2>&1 & refine_pid=$!
wait "$score_pid"
wait "$refine_pid"
cat outputs/gpu_score_tune.log
cat outputs/gpu_refine_trajectory.log
"$PYTHON" src/retarget_penalty.py --scoring
