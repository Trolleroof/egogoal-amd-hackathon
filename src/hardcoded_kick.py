"""Scripted (hand-authored) G1 kick used as a placeholder for the real
SoccerKicks-retargeted motion.

This is NOT retargeting -- it's a hand-tuned sequence of joint targets
(backswing -> forward swing -> follow-through -> recover) fed to the G1's
position actuators so we have a scene where the robot visibly strikes a
stationary ball. Once the SoccerKicks retargeting pipeline produces a real
G1 joint trajectory, this script's `PHASES` table is what gets replaced --
the simulation/ball/render plumbing around it stays the same.

Usage:
    python src/hardcoded_kick.py            # headless, prints diagnostics
    python src/hardcoded_kick.py --video     # also renders outputs/hardcoded_kick.mp4
"""

import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCENE_PATH = ROOT / "scenes" / "soccer_goal.xml"
OUTPUT_DIR = ROOT / "outputs"

# Actuator order (matches models/unitree_g1/g1.xml <actuator> block, 29 dof).
ACT = {
    name: i
    for i, name in enumerate(
        [
            "left_hip_pitch", "left_hip_roll", "left_hip_yaw", "left_knee",
            "left_ankle_pitch", "left_ankle_roll",
            "right_hip_pitch", "right_hip_roll", "right_hip_yaw", "right_knee",
            "right_ankle_pitch", "right_ankle_roll",
            "waist_yaw", "waist_roll", "waist_pitch",
            "left_shoulder_pitch", "left_shoulder_roll", "left_shoulder_yaw",
            "left_elbow", "left_wrist_roll", "left_wrist_pitch", "left_wrist_yaw",
            "right_shoulder_pitch", "right_shoulder_roll", "right_shoulder_yaw",
            "right_elbow", "right_wrist_roll", "right_wrist_pitch", "right_wrist_yaw",
        ]
    )
}

STAND = np.array(
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
     0.2, 0.2, 0, 1.28, 0, 0, 0,
     0.2, -0.2, 0, 1.28, 0, 0, 0],
    dtype=float,
)


def pose(overrides: dict[str, float]) -> np.ndarray:
    ctrl = STAND.copy()
    for name, val in overrides.items():
        ctrl[ACT[name]] = val
    return ctrl


# Right leg kicks; left leg is the planted/stance leg. Values are hand-tuned
# joint targets (radians, found by trial simulation of the foot trajectory),
# not derived from any dataset. The pelvis is kinematically pinned (see
# main()) since these targets alone don't include a balance controller --
# real retargeted motion will carry its own root trajectory.
PHASES = [
    # (duration_s, ctrl_pose)
    (0.35, pose({})),  # settle to stand
    (0.5, pose({  # backswing: cock the right leg back and up
        "right_hip_pitch": 0.75, "right_hip_roll": 0.10, "right_knee": 1.1,
        "right_ankle_pitch": -0.25,
        "left_hip_pitch": -0.12, "left_knee": 0.2, "left_ankle_pitch": 0.1,
        "waist_pitch": -0.15, "waist_roll": 0.08,
        "left_shoulder_pitch": -0.3, "right_shoulder_pitch": 0.5,
    })),
    (0.22, pose({  # forward swing through contact (foot passes through ball
                   # height ~0.12-0.15m around y=-2.65..-2.6 at t~0.18-0.19s
                   # into this phase, per measured trajectory)
        "right_hip_pitch": -1.3, "right_hip_roll": 0.0, "right_knee": 0.0,
        "right_ankle_pitch": 0.0,
        "left_hip_pitch": -0.12, "left_knee": 0.25, "left_ankle_pitch": 0.1,
        "waist_pitch": 0.05, "waist_roll": 0.04,
        "left_shoulder_pitch": 0.4, "right_shoulder_pitch": -0.2,
    })),
    (0.3, pose({  # follow-through / hold
        "right_hip_pitch": -1.3, "right_hip_roll": 0.0, "right_knee": 0.0,
        "right_ankle_pitch": 0.0,
        "left_hip_pitch": -0.1, "left_knee": 0.25, "left_ankle_pitch": 0.1,
        "waist_pitch": 0.05, "waist_roll": 0.02,
        "left_shoulder_pitch": 0.4, "right_shoulder_pitch": -0.2,
    })),
    (0.6, pose({})),  # recover to stand
]

# G1 rotated 90deg about +z so its local +x ("forward") points along world +y,
# toward the goal at y=10.5.
PELVIS_POS = np.array([0.0, -3.0, 0.79])
PELVIS_QUAT = np.array([0.70710678, 0.0, 0.0, 0.70710678])
BALL_POS = np.array([0.12, -2.60, 0.117])


def build_ctrl_schedule(dt: float) -> list[np.ndarray]:
    schedule = []
    for i in range(len(PHASES) - 1):
        dur_a, ctrl_a = PHASES[i]
        _, ctrl_b = PHASES[i + 1]
        n = max(1, int(dur_a / dt))
        for k in range(n):
            t = k / n
            smooth = t * t * (3 - 2 * t)  # smoothstep, avoids jerky PD targets
            schedule.append(ctrl_a + smooth * (ctrl_b - ctrl_a))
    schedule.append(PHASES[-1][1])
    return schedule


def main() -> None:
    want_video = "--video" in sys.argv

    model = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    data = mujoco.MjData(model)

    mujoco.mj_resetDataKeyframe(model, data, 0)
    data.qpos[:3] = PELVIS_POS
    data.qpos[3:7] = PELVIS_QUAT
    data.ctrl[:] = STAND

    ball_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "ball_free")
    ball_qpos = model.jnt_qposadr[ball_joint]
    ball_qvel = model.jnt_dofadr[ball_joint]
    data.qpos[ball_qpos:ball_qpos + 3] = BALL_POS
    data.qpos[ball_qpos + 3:ball_qpos + 7] = np.array([1.0, 0.0, 0.0, 0.0])
    data.qvel[ball_qvel:ball_qvel + 6] = 0.0

    right_foot_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
    ball_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ball")

    mujoco.mj_forward(model, data)

    dt = model.opt.timestep
    schedule = build_ctrl_schedule(dt)

    renderer = None
    frames = []
    if want_video:
        renderer = mujoco.Renderer(model, height=720, width=1280)
        render_every = max(1, int((1.0 / 30.0) / dt))

    max_ball_speed = 0.0
    min_foot_ball_dist = float("inf")
    ball_start_xy = data.xpos[ball_body][:2].copy()

    for step, ctrl in enumerate(schedule):
        data.ctrl[:] = ctrl
        # The hand-authored PHASES table has no balance controller behind it,
        # so pin the floating base kinematically -- otherwise a one-legged
        # kick topples the robot instead of striking the ball. Real
        # retargeted motion will supply its own root trajectory here.
        data.qpos[:3] = PELVIS_POS
        data.qpos[3:7] = PELVIS_QUAT
        data.qvel[:6] = 0.0
        mujoco.mj_step(model, data)

        foot_ball_dist = float(np.linalg.norm(data.xpos[right_foot_body] - data.xpos[ball_body]))
        min_foot_ball_dist = min(min_foot_ball_dist, foot_ball_dist)
        max_ball_speed = max(max_ball_speed, float(np.linalg.norm(data.qvel[ball_qvel:ball_qvel + 3])))

        if renderer is not None and step % render_every == 0:
            renderer.update_scene(data, camera="kick_cam")
            frames.append(renderer.render().copy())

    # let the ball roll a bit after the kick so displacement is visible
    for _ in range(int(1.0 / dt)):
        data.qpos[:3] = PELVIS_POS
        data.qpos[3:7] = PELVIS_QUAT
        data.qvel[:6] = 0.0
        mujoco.mj_step(model, data)
        if renderer is not None and len(frames) and _ % render_every == 0:
            renderer.update_scene(data, camera="kick_cam")
            frames.append(renderer.render().copy())

    ball_end_xy = data.xpos[ball_body][:2].copy()
    displacement = float(np.linalg.norm(ball_end_xy - ball_start_xy))

    print(f"min_foot_ball_dist={min_foot_ball_dist:.3f} m")
    print(f"max_ball_speed={max_ball_speed:.3f} m/s")
    print(f"ball_displacement={displacement:.3f} m  ({ball_start_xy} -> {ball_end_xy})")
    contacted = max_ball_speed > 0.3 and displacement > 0.15
    print(f"CONTACT_DETECTED={contacted}")

    if renderer is not None and frames:
        import cv2

        OUTPUT_DIR.mkdir(exist_ok=True)
        out_path = OUTPUT_DIR / "hardcoded_kick.mp4"
        h, w = frames[0].shape[:2]
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
        for frame in frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        writer.release()
        print(f"video={out_path}")


if __name__ == "__main__":
    main()
