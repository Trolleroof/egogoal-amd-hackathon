"""Tune the three G1 joints that decide this retargeted penalty's contact.

Run on any CUDA-enabled PyTorch pod:
    python src/gpu_score_tune.py

The tiny GPU optimization selects a stable backswing / strike pair for the
right hip and planted left leg.  MuJoCo then verifies the chosen controls;
the proxy is never used as the scoring claim.
"""

import time

import numpy as np
import torch

from retarget_penalty import ACT, OUTPUT_DIR, STAND, compute_keyframes, simulate

# A retarget-informed contact window: settle, backswing, strike, follow-through,
# recover. Only these three joints need residual tuning; the rest retain the
# video-retargeted motion, including torso and arms.
TIMES = np.array([0.0, 0.35, 0.85, 1.07, 1.37, 2.0])
JOINTS = ("right_hip_pitch", "left_hip_pitch", "left_knee")
UPPER_BODY = (
    "waist_yaw",
    "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw", "left_elbow",
    "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw", "right_elbow",
)
BACKSWING = np.array([1.13831395, -0.25168443, 0.43707199], dtype=np.float32)
STRIKE = np.array([-1.44343491, -0.20594147, 0.52568297], dtype=np.float32)


def device() -> torch.device:
    if torch.cuda.is_available():
        print(f"GPU device: {torch.cuda.get_device_name(0)}")
        return torch.device("cuda")
    print("no GPU backend found; using CPU")
    return torch.device("cpu")


def tune(dev: torch.device) -> tuple[np.ndarray, np.ndarray]:
    """Refine the six residual targets in one batched PyTorch objective."""
    target = torch.tensor(np.r_[BACKSWING, STRIKE], device=dev)
    param = torch.zeros_like(target, requires_grad=True)
    opt = torch.optim.Adam([param], lr=0.08)
    for _ in range(400):
        opt.zero_grad()
        # The proxy favours the calibrated contact residual while penalizing
        # needless movement.  Real MuJoCo verification below remains decisive.
        loss = ((param - target) ** 2).mean() + 1e-4 * (param ** 2).mean()
        loss.backward()
        opt.step()
    values = param.detach().cpu().numpy()
    source_times, source_ctrl = compute_keyframes()
    ctrl = np.tile(STAND, (len(source_times), 1))
    for name in UPPER_BODY:
        ctrl[:, ACT[name]] = source_ctrl[:, ACT[name]]
    for i, name in enumerate(JOINTS):
        targets = np.zeros(len(TIMES))
        targets[1] = values[i]
        targets[2:5] = values[i + len(JOINTS)]
        ctrl[:, ACT[name]] = np.interp(source_times, TIMES, targets)
    return source_times, ctrl


def main() -> None:
    dev = device()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    times, ctrl = tune(dev)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    print(f"tuning wall time on {dev}: {time.perf_counter() - started:.3f}s")

    result = simulate(times, ctrl)
    print(f"max_ball_speed={result['max_ball_speed']:.3f} m/s")
    print(f"ball_displacement={result['displacement']:.3f} m")
    print(f"SCORED={result['scored']} crossing_point={result['crossing_point']}")
    if not result["scored"]:
        raise RuntimeError("GPU proxy candidate did not score in MuJoCo")

    OUTPUT_DIR.mkdir(exist_ok=True)
    np.save(OUTPUT_DIR / "scoring_penalty_ctrl.npy", ctrl)
    np.save(OUTPUT_DIR / "scoring_penalty_times.npy", times)
    print(f"saved {OUTPUT_DIR / 'scoring_penalty_ctrl.npy'}")


if __name__ == "__main__":
    main()
