"""GPU-accelerated refinement of the retargeted G1 penalty-kick trajectory.

`retarget_penalty.py` produces a rough, per-frame G1 joint trajectory by
converting each SoccerKicks frame independently (a closed-form limb-vector
decomposition, no temporal information). That leaves two things a
per-frame method can't fix on its own:
  - frame-to-frame jitter, since each frame's angles come from a noisy,
    independent 3D pose estimate
  - no guarantee the start/end pose settles cleanly back to a neutral stand

This script optimizes the *whole trajectory at once* -- all frames as one
tensor, jointly -- against a smoothness + anchor objective using gradient
descent (Adam) on the GPU. That's the actual reason this is a GPU job
rather than a CPU loop: the loss couples every frame to its neighbors, so
it's naturally a single batched tensor computation rather than 85
independent per-frame updates.

Run this on a CUDA-enabled PyTorch pod (including ROCm builds, which also use
the `cuda` device namespace):

    python src/gpu_refine_trajectory.py

Outputs:
    outputs/refined_penalty_ctrl.npy   (T, 29) refined ctrl trajectory
    outputs/refined_penalty_times.npy  (T,) keyframe times

Then replay it with:
    python src/retarget_penalty.py --refined --video
"""

import time
from pathlib import Path

import numpy as np
import torch

from retarget_penalty import ACT, CLAMP, STAND, compute_keyframes, OUTPUT_DIR

N_STEPS = 2000
LR = 5e-3
SMOOTHNESS_WEIGHT = 8.0
DATA_FIT_WEIGHT = 1.0
ANCHOR_WEIGHT = 4.0

# Smooth every actuator the retargeter actually animates, not a fixed subset.
# We auto-detect the animated joints as those whose value moves across the
# trajectory (anything left pinned at its STAND value has zero variation and
# doesn't need smoothing). This stays correct automatically as retarget_frame
# grows to drive more of the body (hips, knees, shoulders, elbows, hip_roll,
# shoulder_roll, waist_yaw, ...) instead of silently skipping the new joints.
IDX_TO_NAME = {i: name for name, i in ACT.items()}


def active_indices(raw_ctrl: np.ndarray, tol: float = 1e-6) -> list[int]:
    moving = np.where(raw_ctrl.std(axis=0) > tol)[0]
    return sorted(int(i) for i in moving)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        print(f"GPU device: {name}")
        return torch.device("cuda")
    print("no GPU backend found, falling back to CPU")
    return torch.device("cpu")


def refine(raw_ctrl: np.ndarray, device: torch.device, active_idx: list[int]) -> np.ndarray:
    active_names = [IDX_TO_NAME[i] for i in active_idx]
    raw = torch.tensor(raw_ctrl[:, active_idx], dtype=torch.float32, device=device)
    stand = torch.tensor(STAND[active_idx], dtype=torch.float32, device=device)

    param = raw.clone().requires_grad_(True)
    opt = torch.optim.Adam([param], lr=LR)

    lo = torch.tensor([CLAMP.get(n, (-2.5, 2.5))[0] for n in active_names], device=device)
    hi = torch.tensor([CLAMP.get(n, (-2.5, 2.5))[1] for n in active_names], device=device)

    for step in range(N_STEPS):
        opt.zero_grad()

        data_fit = ((param - raw) ** 2).mean()

        # jerk: second finite difference across the time axis, penalized
        # jointly across all T frames in one batched tensor op.
        accel = param[2:] - 2 * param[1:-1] + param[:-2]
        smoothness = (accel ** 2).mean()

        anchor = ((param[0] - stand) ** 2).mean() + ((param[-1] - stand) ** 2).mean()

        loss = DATA_FIT_WEIGHT * data_fit + SMOOTHNESS_WEIGHT * smoothness + ANCHOR_WEIGHT * anchor
        loss.backward()
        opt.step()

        with torch.no_grad():
            param.clamp_(lo, hi)

        if step % 400 == 0 or step == N_STEPS - 1:
            print(f"step {step:4d}  loss={loss.item():.5f}  "
                  f"data_fit={data_fit.item():.5f}  smoothness={smoothness.item():.5f}  anchor={anchor.item():.5f}")

    refined = raw_ctrl.copy()
    refined[:, active_idx] = param.detach().cpu().numpy()
    return refined


def main() -> None:
    keyframe_times, keyframe_ctrl = compute_keyframes()
    device = pick_device()

    active_idx = active_indices(keyframe_ctrl)
    active_names = [IDX_TO_NAME[i] for i in active_idx]
    print(f"smoothing {len(active_idx)} animated joints: {', '.join(active_names)}")

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    refined = refine(keyframe_ctrl, device, active_idx)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    print(f"refinement wall time on {device}: {elapsed:.3f}s for {keyframe_ctrl.shape[0]} frames "
          f"x {len(active_idx)} joints, {N_STEPS} Adam steps")

    OUTPUT_DIR.mkdir(exist_ok=True)
    np.save(OUTPUT_DIR / "refined_penalty_ctrl.npy", refined)
    np.save(OUTPUT_DIR / "refined_penalty_times.npy", keyframe_times)
    print(f"saved {OUTPUT_DIR / 'refined_penalty_ctrl.npy'}")


if __name__ == "__main__":
    main()
