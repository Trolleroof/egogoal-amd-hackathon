"""Replay a retargeted kick trajectory in the interactive MuJoCo viewer.

Loads a (times, ctrl) .npy pair from outputs/ -- no dataset needed locally --
and replays it on loop in the same pinned-root setup used by
retarget_penalty.simulate(), so what you see matches the rendered videos.

Usage:
    python src/view_kick.py             # smoothed retargeted kick (untuned)
    python src/view_kick.py --scoring   # GPU-tuned scoring kick
    python src/view_kick.py --refined   # GPU-refined trajectory
"""

import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCENE_PATH = ROOT / "scenes" / "soccer_goal.xml"
OUTPUT_DIR = ROOT / "outputs"

PELVIS_POS = np.array([0.0, -3.0, 0.79])
PELVIS_QUAT = np.array([0.70710678, 0.0, 0.0, 0.70710678])
BALL_POS = np.array([0.12, -2.60, 0.117])
ROLL_TIME = 4.0  # seconds to keep simulating after the motion ends


def pick_trajectory() -> tuple[np.ndarray, np.ndarray, str, np.ndarray, np.ndarray]:
    """Returns (times, ctrl, stem, pelvis_pos, pelvis_quat)."""
    pos, quat = PELVIS_POS, PELVIS_QUAT
    if "--aim" in sys.argv:  # --aim left|center|right
        which = sys.argv[sys.argv.index("--aim") + 1]
        stem = f"aim_{which}"
        root = np.load(OUTPUT_DIR / f"{stem}_root.npy")
        pos, quat = root[:3], root[3:]
    elif "--scoring" in sys.argv:
        stem = "scoring_penalty"
    elif "--refined" in sys.argv:
        stem = "refined_penalty"
    else:
        stem = "retargeted_penalty"
    times = np.load(OUTPUT_DIR / f"{stem}_times.npy")
    ctrl = np.load(OUTPUT_DIR / f"{stem}_ctrl.npy")
    return times, ctrl, stem, pos, quat


def reset(model: mujoco.MjModel, data: mujoco.MjData, pos, quat) -> None:
    mujoco.mj_resetDataKeyframe(model, data, 0)
    data.qpos[:3] = pos
    data.qpos[3:7] = quat
    ball_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "ball_free")
    qpos = model.jnt_qposadr[ball_joint]
    qvel = model.jnt_dofadr[ball_joint]
    data.qpos[qpos:qpos + 3] = BALL_POS
    data.qpos[qpos + 3:qpos + 7] = np.array([1.0, 0.0, 0.0, 0.0])
    data.qvel[qvel:qvel + 6] = 0.0
    mujoco.mj_forward(model, data)


def main() -> None:
    times, ctrl, stem, pos, quat = pick_trajectory()
    print(f"replaying {stem}: {len(times)} keyframes, {times[-1]:.2f}s (loops; Esc quits)")

    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)
    reset(model, data, pos, quat)

    duration = float(times[-1])
    dt = model.opt.timestep

    with mujoco.viewer.launch_passive(model, data) as viewer:
        sim_t = 0.0
        while viewer.is_running():
            step_start = time.time()
            t = min(sim_t, duration)
            data.ctrl[:] = np.array(
                [np.interp(t, times, ctrl[:, i]) for i in range(ctrl.shape[1])]
            )
            # Pinned root, matching retarget_penalty.simulate()
            data.qpos[:3] = pos
            data.qpos[3:7] = quat
            data.qvel[:6] = 0.0
            mujoco.mj_step(model, data)
            viewer.sync()
            sim_t += dt
            if sim_t > duration + ROLL_TIME:
                sim_t = 0.0
                reset(model, data, pos, quat)
            leftover = dt - (time.time() - step_start)
            if leftover > 0:
                time.sleep(leftover)


if __name__ == "__main__":
    main()
