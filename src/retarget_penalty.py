"""Retarget the SoccerKicks `12_penalty` clip's 3D joint annotations onto the
Unitree G1 humanoid and replay it in MuJoCo.

This is the real (non-scripted) counterpart to `hardcoded_kick.py`. It reads
the per-frame HMMR 3D joint estimates shipped with SoccerKicks
(`data/soccerkicks/12_penalty/annotations/alphapose_hmmr_annotations/`),
converts them to G1 joint angles via a lightweight per-frame limb-vector
decomposition (no full IK solver), and drives the same G1 + stationary-ball
scene used by the scripted demo.

Retargeting approach (rough, Day-1-milestone quality per plan.md):
  - Build a per-frame pelvis-local frame (down/left/forward) from the hip
    line and the neck->hip vector, so joint angles are computed relative to
    the person's own orientation rather than a fixed camera axis.
  - Hip pitch/roll: signed angle of the thigh vector (hip->knee) against the
    pelvis frame, expressed as a *delta* from frame 0 (assumed near-neutral
    standing) since the dataset's and G1's zero-pose conventions don't
    otherwise line up.
  - Knee flexion: unsigned angle between thigh (hip->knee) and shank
    (knee->ankle) vectors, used directly since 0 = straight leg on G1 too.
  - Shoulder pitch: same delta-from-frame-0 approach as hip pitch. Elbow
    flexion: same unsigned-angle approach as the knee.
  - Root translation and ankle/foot orientation are NOT retargeted here
    (pelvis stays kinematically pinned like the scripted shim, ankle_pitch
    stays at the stand value) -- that cleanup is explicit Day-2 scope in
    plan.md ("Fix root motion, support foot behavior").

Usage:
    python src/retarget_penalty.py            # headless, prints diagnostics
    python src/retarget_penalty.py --video     # also renders outputs/retargeted_penalty.mp4
"""

import ast
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCENE_PATH = ROOT / "scenes" / "soccer_goal.xml"
OUTPUT_DIR = ROOT / "outputs"
CLIP_NAME = "12_penalty"
ANNOTATIONS_DIR = ROOT / "data" / "soccerkicks" / CLIP_NAME / "annotations" / "alphapose_hmmr_annotations"
CLIP_FPS = 30000 / 1001  # SoccerKicks source video frame rate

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

# Loose actuator range clamps so a noisy per-frame estimate can't drive a
# joint past its physical limit and blow up the simulation.
CLAMP = {
    "left_hip_pitch": (-1.6, 1.2), "right_hip_pitch": (-1.6, 1.2),
    "left_hip_roll": (-0.3, 0.3), "right_hip_roll": (-0.3, 0.3),
    "left_knee": (0.0, 2.2), "right_knee": (0.0, 2.2),
    "left_shoulder_pitch": (-1.2, 1.2), "right_shoulder_pitch": (-1.2, 1.2),
    "left_elbow": (0.2, 2.2), "right_elbow": (0.2, 2.2),
}


def normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def load_frame(path: Path) -> dict[str, np.ndarray]:
    raw = json.loads(path.read_text())
    parsed = ast.literal_eval(raw)
    return {
        name: np.array([j["3D_joints"]["x"], j["3D_joints"]["y"], j["3D_joints"]["z"]])
        for name, j in parsed["joints"].items()
    }


def load_clip() -> list[dict[str, np.ndarray]]:
    files = sorted(ANNOTATIONS_DIR.glob("frame_*_joints.json"))
    if not files:
        raise FileNotFoundError(f"No annotation frames found under {ANNOTATIONS_DIR}")
    return [load_frame(f) for f in files]


def pelvis_frame(j: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-frame (down, left, forward) unit axes from hip line + neck->hip."""
    hip_mid = (j["Right_hip"] + j["Left_hip"]) / 2
    down = normalize(hip_mid - j["Neck"])
    left_raw = j["Left_hip"] - j["Right_hip"]
    left = normalize(left_raw - np.dot(left_raw, down) * down)
    forward = normalize(np.cross(down, left))
    return down, left, forward


def signed_pitch(v: np.ndarray, down: np.ndarray, forward: np.ndarray) -> float:
    """Angle of v away from 'down', measured toward 'forward' (radians)."""
    v_down = np.dot(v, down)
    v_fwd = np.dot(v, forward)
    return float(np.arctan2(v_fwd, v_down))


def hinge_angle(v1: np.ndarray, v2: np.ndarray) -> float:
    """Unsigned angle between two segment vectors; 0 when collinear (straight)."""
    cos_a = np.clip(np.dot(normalize(v1), normalize(v2)), -1.0, 1.0)
    return float(np.arccos(cos_a))


def clamp(name: str, value: float) -> float:
    lo, hi = CLAMP.get(name, (-2.5, 2.5))
    return float(np.clip(value, lo, hi))


def retarget_frame(j: dict[str, np.ndarray], j0: dict[str, np.ndarray]) -> np.ndarray:
    down, left, forward = pelvis_frame(j)
    down0, left0, forward0 = pelvis_frame(j0)

    ctrl = STAND.copy()

    for side, sign in (("Right", -1.0), ("Left", 1.0)):
        # G1 convention (calibrated against hardcoded_kick.py's hand-tuned
        # PHASES): positive hip_pitch = leg swings back, negative = forward.
        # Our signed_pitch is positive when the thigh swings toward
        # 'forward', so flip sign; sign flips again for the mirrored leg.
        thigh = j[f"{side}_knee"] - j[f"{side}_hip"]
        thigh0 = j0[f"{side}_knee"] - j0[f"{side}_hip"]
        pitch_delta = signed_pitch(thigh, down, forward) - signed_pitch(thigh0, down0, forward0)
        hip_pitch = -pitch_delta

        shank = j[f"{side}_ankle"] - j[f"{side}_knee"]
        knee_flex = hinge_angle(thigh, shank)

        key = f"{side.lower()}_hip_pitch"
        ctrl[ACT[key]] = clamp(key, hip_pitch)
        ctrl[ACT[f"{side.lower()}_knee"]] = clamp(f"{side.lower()}_knee", knee_flex)

    for side in ("Right", "Left"):
        upper_arm = j[f"{side}_elbow"] - j[f"{side}_shoulder"]
        upper_arm0 = j0[f"{side}_elbow"] - j0[f"{side}_shoulder"]
        pitch_delta = signed_pitch(upper_arm, down, forward) - signed_pitch(upper_arm0, down0, forward0)
        base = STAND[ACT[f"{side.lower()}_shoulder_pitch"]]
        shoulder_pitch = base - pitch_delta

        forearm = j[f"{side}_wrist"] - j[f"{side}_elbow"]
        elbow_flex = hinge_angle(upper_arm, forearm)

        key = f"{side.lower()}_shoulder_pitch"
        ctrl[ACT[key]] = clamp(key, shoulder_pitch)
        ctrl[ACT[f"{side.lower()}_elbow"]] = clamp(f"{side.lower()}_elbow", elbow_flex)

    return ctrl


def build_ctrl_schedule(dt: float) -> list[np.ndarray]:
    frames = load_clip()
    j0 = frames[0]
    keyframe_ctrl = [retarget_frame(j, j0) for j in frames]
    keyframe_times = [i / CLIP_FPS for i in range(len(frames))]

    duration = keyframe_times[-1]
    n_steps = max(1, int(duration / dt))
    schedule = []
    for step in range(n_steps + 1):
        t = min(step * dt, duration)
        schedule.append(_interp(keyframe_times, keyframe_ctrl, t))
    return schedule


def _interp(times: list[float], ctrls: list[np.ndarray], t: float) -> np.ndarray:
    if t <= times[0]:
        return ctrls[0]
    if t >= times[-1]:
        return ctrls[-1]
    hi = next(i for i, tt in enumerate(times) if tt >= t)
    lo = hi - 1
    span = times[hi] - times[lo]
    frac = 0.0 if span <= 0 else (t - times[lo]) / span
    return ctrls[lo] + frac * (ctrls[hi] - ctrls[lo])


# Same fixed root pose as hardcoded_kick.py -- retargeting the pelvis
# trajectory is explicit Day-2 scope (plan.md: "Fix root motion").
PELVIS_POS = np.array([0.0, -3.0, 0.79])
PELVIS_QUAT = np.array([0.70710678, 0.0, 0.0, 0.70710678])
BALL_POS = np.array([0.12, -2.60, 0.117])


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
    print(f"retargeted {len(schedule)} sim steps from {CLIP_NAME} "
          f"({len(list(ANNOTATIONS_DIR.glob('frame_*_joints.json')))} source frames)")

    renderer = None
    frames_out = []
    if want_video:
        renderer = mujoco.Renderer(model, height=720, width=1280)
        render_every = max(1, int((1.0 / 30.0) / dt))

    max_ball_speed = 0.0
    min_foot_ball_dist = float("inf")
    ball_start_xy = data.xpos[ball_body][:2].copy()

    for step, ctrl in enumerate(schedule):
        data.ctrl[:] = ctrl
        data.qpos[:3] = PELVIS_POS
        data.qpos[3:7] = PELVIS_QUAT
        data.qvel[:6] = 0.0
        mujoco.mj_step(model, data)

        foot_ball_dist = float(np.linalg.norm(data.xpos[right_foot_body] - data.xpos[ball_body]))
        min_foot_ball_dist = min(min_foot_ball_dist, foot_ball_dist)
        max_ball_speed = max(max_ball_speed, float(np.linalg.norm(data.qvel[ball_qvel:ball_qvel + 3])))

        if renderer is not None and step % render_every == 0:
            renderer.update_scene(data, camera="kick_cam")
            frames_out.append(renderer.render().copy())

    for _ in range(int(1.0 / dt)):
        data.qpos[:3] = PELVIS_POS
        data.qpos[3:7] = PELVIS_QUAT
        data.qvel[:6] = 0.0
        mujoco.mj_step(model, data)
        if renderer is not None and len(frames_out) and _ % render_every == 0:
            renderer.update_scene(data, camera="kick_cam")
            frames_out.append(renderer.render().copy())

    ball_end_xy = data.xpos[ball_body][:2].copy()
    displacement = float(np.linalg.norm(ball_end_xy - ball_start_xy))

    print(f"min_foot_ball_dist={min_foot_ball_dist:.3f} m")
    print(f"max_ball_speed={max_ball_speed:.3f} m/s")
    print(f"ball_displacement={displacement:.3f} m  ({ball_start_xy} -> {ball_end_xy})")
    contacted = max_ball_speed > 0.3 and displacement > 0.15
    print(f"CONTACT_DETECTED={contacted}")

    if renderer is not None and frames_out:
        import cv2

        OUTPUT_DIR.mkdir(exist_ok=True)
        out_path = OUTPUT_DIR / "retargeted_penalty.mp4"
        h, w = frames_out[0].shape[:2]
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
        for frame in frames_out:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        writer.release()
        print(f"video={out_path}")


if __name__ == "__main__":
    main()
