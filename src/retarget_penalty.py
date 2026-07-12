"""Retarget the SoccerKicks `12_penalty` clip's 3D joint annotations onto the
Unitree G1 humanoid and replay it in MuJoCo.

It reads the per-frame HMMR 3D joint estimates shipped with SoccerKicks
(`data/soccerkicks/12_penalty/annotations/alphapose_hmmr_annotations/`),
converts them to G1 joint angles via a lightweight per-frame limb-vector
decomposition (no full IK solver), and drives the G1 + stationary-ball scene.

Retargeting approach (rough, Day-1-milestone quality per plan.md):
  - Build a per-frame pelvis-local frame (down/left/forward) from the hip
    line and the neck->hip vector, so joint angles are computed relative to
    the person's own orientation rather than a fixed camera axis.
  - Hip pitch/roll: signed angle of the thigh vector (hip->knee) against the
    pelvis frame (pitch in the sagittal plane, roll in the frontal plane),
    expressed as a *delta* from frame 0 (assumed near-neutral standing)
    since the dataset's and G1's zero-pose conventions don't otherwise line
    up.
  - Knee flexion: unsigned angle between thigh (hip->knee) and shank
    (knee->ankle) vectors, used directly since 0 = straight leg on G1 too.
  - Shoulder pitch/roll: same delta-from-frame-0 approach as hip pitch/roll.
    Elbow flexion: same unsigned-angle approach as the knee.
  - Waist yaw (trunk twist): shoulder-line-vs-hip-line azimuth difference
    around the pelvis "down" axis, delta from frame 0. This is what makes
    the torso visibly counter-rotate during the swing instead of staying
    rigid -- previously *every* waist/torso joint was left frozen, which is
    why the motion looked like only the hips-and-below were animated.
  - Waist pitch/roll use the observed neck-to-hip axis against the initial
    body frame, and ``root_trajectory`` exposes the observed pelvis motion.
    The latter is opt-in during replay because moving the free root changes
    the scoring calibration.

Usage:
    python src/retarget_penalty.py            # headless, prints diagnostics
    python src/retarget_penalty.py --video     # also renders outputs/retargeted_penalty.mp4
"""

import ast
import json
import pickle
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCENE_PATH = ROOT / "scenes" / "soccer_goal.xml"
OUTPUT_DIR = ROOT / "outputs"
CLIP_NAME = "12_penalty"
CLIP_FPS = 30000 / 1001  # SoccerKicks source video frame rate

# SoccerKicks stores these 25 HMMR joints in this order. Keeping the mapping
# here lets every downloaded ``hmmr_output.pkl`` be retargeted directly.
HMMR_JOINTS = (
    "Right_heel", "Right_knee", "Right_hip", "Left_hip", "Left_knee",
    "Left_heel", "Right_wrist", "Right_elbow", "Right_shoulder",
    "Left_shoulder", "Left_elbow", "Left_wrist", "Neck", "Head_top",
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_big toe", "right_big toe", "Left_small toe", "Right_small toe",
    "Left_ankle", "Right_ankle",
)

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
    "left_shoulder_roll": (-0.3, 0.9), "right_shoulder_roll": (-0.9, 0.3),
    "left_elbow": (0.2, 2.2), "right_elbow": (0.2, 2.2),
    "left_ankle_pitch": (-0.87, 0.52), "right_ankle_pitch": (-0.87, 0.52),
    "left_ankle_roll": (-0.26, 0.26), "right_ankle_roll": (-0.26, 0.26),
    "left_wrist_pitch": (-1.61, 1.61), "right_wrist_pitch": (-1.61, 1.61),
    "left_wrist_yaw": (-1.61, 1.61), "right_wrist_yaw": (-1.61, 1.61),
    "waist_yaw": (-0.5, 0.5),
    "waist_roll": (-0.35, 0.35), "waist_pitch": (-0.45, 0.45),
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


def load_clip(clip_name: str = CLIP_NAME) -> list[dict[str, np.ndarray]]:
    """Load named 3D joints directly from a SoccerKicks HMMR artifact."""
    path = ROOT / "data" / "soccerkicks" / clip_name / "hmmr_output.pkl"
    if not path.exists():
        raise FileNotFoundError(f"No HMMR output found at {path}")
    with path.open("rb") as handle:
        joints = pickle.load(handle)["joints"]
    return [dict(zip(HMMR_JOINTS, frame, strict=True)) for frame in joints]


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


def signed_roll(v: np.ndarray, down: np.ndarray, left: np.ndarray) -> float:
    """Angle of v away from 'down', measured toward 'left' (radians) --
    same idea as signed_pitch but in the frontal (ab/adduction) plane."""
    v_down = np.dot(v, down)
    v_left = np.dot(v, left)
    return float(np.arctan2(v_left, v_down))


def signed_yaw(v: np.ndarray, forward: np.ndarray, left: np.ndarray) -> float:
    """Azimuth of a limb around the pelvis down axis."""
    return float(np.arctan2(np.dot(v, left), np.dot(v, forward)))


def trunk_yaw(j: dict[str, np.ndarray], down: np.ndarray) -> float:
    """Axial twist of the shoulder line relative to the hip line, projected
    onto the plane perpendicular to 'down'. This is the standard proxy for
    trunk/waist rotation used when there's no marker independent of the hip
    and shoulder lines themselves (we don't have a separate chest/pelvis
    marker in the SoccerKicks keypoint set)."""
    hip_axis = j["Left_hip"] - j["Right_hip"]
    hip_axis = normalize(hip_axis - np.dot(hip_axis, down) * down)
    shoulder_axis = j["Left_shoulder"] - j["Right_shoulder"]
    shoulder_axis = normalize(shoulder_axis - np.dot(shoulder_axis, down) * down)
    cos_a = np.clip(np.dot(hip_axis, shoulder_axis), -1.0, 1.0)
    sin_a = np.dot(np.cross(hip_axis, shoulder_axis), down)
    return float(np.arctan2(sin_a, cos_a))


def hinge_angle(v1: np.ndarray, v2: np.ndarray) -> float:
    """Unsigned angle between two segment vectors; 0 when collinear (straight)."""
    cos_a = np.clip(np.dot(normalize(v1), normalize(v2)), -1.0, 1.0)
    return float(np.arccos(cos_a))


def foot_vector(j: dict[str, np.ndarray], side: str) -> np.ndarray:
    """Toe direction from the SoccerKicks heel/toe markers."""
    heel = j[f"{side}_heel"]
    toe = (j[f"{side}_small toe"] + j[f"{side.lower()}_big toe"]) / 2
    return toe - heel


def clamp(name: str, value: float) -> float:
    lo, hi = CLAMP.get(name, (-2.5, 2.5))
    return float(np.clip(value, lo, hi))


def retarget_frame(j: dict[str, np.ndarray], j0: dict[str, np.ndarray]) -> np.ndarray:
    down, left, forward = pelvis_frame(j)
    down0, left0, forward0 = pelvis_frame(j0)

    ctrl = STAND.copy()

    for side, sign in (("Right", -1.0), ("Left", 1.0)):
        # G1 convention: positive hip_pitch = leg swings back, negative =
        # forward.
        # Our signed_pitch is positive when the thigh swings toward
        # 'forward', so flip sign; sign flips again for the mirrored leg.
        thigh = j[f"{side}_knee"] - j[f"{side}_hip"]
        thigh0 = j0[f"{side}_knee"] - j0[f"{side}_hip"]
        pitch_delta = signed_pitch(thigh, down, forward) - signed_pitch(thigh0, down0, forward0)
        hip_pitch = -pitch_delta

        # Hip roll (ab/adduction): same delta-from-frame-0 idea, in the
        # frontal plane instead of the sagittal one. `sign` mirrors the
        # convention between legs the same way it would for pitch.
        roll_delta = signed_roll(thigh, down, left) - signed_roll(thigh0, down0, left0)
        hip_roll = sign * roll_delta

        shank = j[f"{side}_ankle"] - j[f"{side}_knee"]
        knee_flex = hinge_angle(thigh, shank)
        foot = foot_vector(j, side)
        foot0 = foot_vector(j0, side)
        ankle_pitch = -(signed_pitch(foot, down, forward)
                        - signed_pitch(foot0, down0, forward0))
        ankle_roll = sign * (signed_roll(foot, down, left)
                             - signed_roll(foot0, down0, left0))

        key = f"{side.lower()}_hip_pitch"
        ctrl[ACT[key]] = clamp(key, hip_pitch)
        ctrl[ACT[f"{side.lower()}_hip_roll"]] = clamp(f"{side.lower()}_hip_roll", hip_roll)
        ctrl[ACT[f"{side.lower()}_knee"]] = clamp(f"{side.lower()}_knee", knee_flex)
        ctrl[ACT[f"{side.lower()}_ankle_pitch"]] = clamp(
            f"{side.lower()}_ankle_pitch", ankle_pitch)
        ctrl[ACT[f"{side.lower()}_ankle_roll"]] = clamp(
            f"{side.lower()}_ankle_roll", ankle_roll)

    for side, sign in (("Right", -1.0), ("Left", 1.0)):
        upper_arm = j[f"{side}_elbow"] - j[f"{side}_shoulder"]
        upper_arm0 = j0[f"{side}_elbow"] - j0[f"{side}_shoulder"]
        pitch_delta = signed_pitch(upper_arm, down, forward) - signed_pitch(upper_arm0, down0, forward0)
        base_pitch = STAND[ACT[f"{side.lower()}_shoulder_pitch"]]
        shoulder_pitch = base_pitch - pitch_delta

        roll_delta = signed_roll(upper_arm, down, left) - signed_roll(upper_arm0, down0, left0)
        base_roll = STAND[ACT[f"{side.lower()}_shoulder_roll"]]
        shoulder_roll = base_roll + sign * roll_delta

        yaw_delta = signed_yaw(upper_arm, forward, left) - signed_yaw(upper_arm0, forward0, left0)
        shoulder_yaw = sign * yaw_delta

        forearm = j[f"{side}_wrist"] - j[f"{side}_elbow"]
        forearm0 = j0[f"{side}_wrist"] - j0[f"{side}_elbow"]
        elbow_flex = hinge_angle(upper_arm, forearm)
        # No hand markers are supplied: follow the observed forearm in the
        # measurable wrist pitch/yaw axes and leave wrist roll neutral.
        wrist_pitch = -(signed_pitch(forearm, down, forward)
                        - signed_pitch(forearm0, down0, forward0))
        wrist_yaw = sign * (signed_yaw(forearm, forward, left)
                            - signed_yaw(forearm0, forward0, left0))

        key = f"{side.lower()}_shoulder_pitch"
        ctrl[ACT[key]] = clamp(key, shoulder_pitch)
        ctrl[ACT[f"{side.lower()}_shoulder_roll"]] = clamp(f"{side.lower()}_shoulder_roll", shoulder_roll)
        ctrl[ACT[f"{side.lower()}_shoulder_yaw"]] = clamp(f"{side.lower()}_shoulder_yaw", shoulder_yaw)
        ctrl[ACT[f"{side.lower()}_elbow"]] = clamp(f"{side.lower()}_elbow", elbow_flex)
        ctrl[ACT[f"{side.lower()}_wrist_pitch"]] = clamp(
            f"{side.lower()}_wrist_pitch", wrist_pitch)
        ctrl[ACT[f"{side.lower()}_wrist_yaw"]] = clamp(
            f"{side.lower()}_wrist_yaw", wrist_yaw)

    # Torso orientation is measured against the initial body frame.  Using the
    # per-frame pelvis frame here would cancel the lean by construction.
    torso = j["Neck"] - (j["Right_hip"] + j["Left_hip"]) / 2
    torso0 = j0["Neck"] - (j0["Right_hip"] + j0["Left_hip"]) / 2
    torso_pitch = signed_pitch(torso, down0, forward0) - signed_pitch(torso0, down0, forward0)
    torso_roll = signed_roll(torso, down0, left0) - signed_roll(torso0, down0, left0)
    ctrl[ACT["waist_pitch"]] = clamp("waist_pitch", torso_pitch)
    ctrl[ACT["waist_roll"]] = clamp("waist_roll", torso_roll)

    # Trunk twist (waist_yaw): the shoulder line rotating relative to the hip
    # line during the swing, which is what makes a kick look like a whole-body
    # motion instead of an isolated leg swing.
    yaw_delta = trunk_yaw(j, down) - trunk_yaw(j0, down0)
    ctrl[ACT["waist_yaw"]] = clamp("waist_yaw", yaw_delta)

    return ctrl


REFINED_TRAJ_PATH = OUTPUT_DIR / "refined_penalty_ctrl.npy"
REFINED_TIMES_PATH = OUTPUT_DIR / "refined_penalty_times.npy"
SCORING_TRAJ_PATH = OUTPUT_DIR / "scoring_penalty_ctrl.npy"
SCORING_TIMES_PATH = OUTPUT_DIR / "scoring_penalty_times.npy"


def smooth_ctrl(ctrl: np.ndarray, median_k: int = 5, avg_k: int = 9) -> np.ndarray:
    """Temporal cleanup of per-frame retargeted angles.

    Monocular HMMR estimates jitter 20-40 deg frame-to-frame on some joints;
    played back raw, the position actuators chase that noise and the motion
    reads as glitchy. A short median filter kills single-frame spikes, then a
    moving average removes the residual high-frequency chatter while keeping
    the ~0.5 s swing itself intact.
    """
    T = len(ctrl)
    half = median_k // 2
    med = np.empty_like(ctrl)
    for t in range(T):
        med[t] = np.median(ctrl[max(0, t - half):min(T, t + half + 1)], axis=0)
    pad = avg_k // 2
    padded = np.pad(med, ((pad, pad), (0, 0)), mode="edge")
    kernel = np.ones(avg_k) / avg_k
    out = np.empty_like(ctrl)
    for c in range(ctrl.shape[1]):
        out[:, c] = np.convolve(padded[:, c], kernel, mode="valid")
    return out


def compute_keyframes(clip_name: str = CLIP_NAME, smooth: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame retargeted G1 ctrl vectors from the dataset joints, with
    temporal smoothing by default. Shape: times (T,), ctrl (T, 29)."""
    frames = load_clip(clip_name)
    # Reference pose: median joint positions over the first 8 frames rather
    # than the single (noisy) frame 0, so the delta-from-reference angles do
    # not inherit one frame's estimation error as a constant bias.
    j0 = {
        name: np.median([f[name] for f in frames[:8]], axis=0)
        for name in frames[0]
    }
    keyframe_ctrl = np.stack([retarget_frame(j, j0) for j in frames])
    if smooth:
        keyframe_ctrl = smooth_ctrl(keyframe_ctrl)
    keyframe_times = np.array([i / CLIP_FPS for i in range(len(frames))])
    return keyframe_times, keyframe_ctrl


def compute_root_trajectory(clip_name: str = CLIP_NAME) -> tuple[np.ndarray, np.ndarray]:
    """Return source pelvis motion in the simulator's local (x, y, z) frame."""
    frames = load_clip(clip_name)
    j0 = frames[0]
    hip0 = (j0["Right_hip"] + j0["Left_hip"]) / 2
    _, left0, forward0 = pelvis_frame(j0)
    offsets = []
    for j in frames:
        delta = (j["Right_hip"] + j["Left_hip"]) / 2 - hip0
        offsets.append([np.dot(delta, left0), np.dot(delta, forward0), -np.dot(delta, pelvis_frame(j0)[0])])
    return np.array([i / CLIP_FPS for i in range(len(frames))]), np.asarray(offsets, dtype=float)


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


# The root pose remains fixed by default; source pelvis motion is opt-in
# because it changes the scoring calibration.
PELVIS_POS = np.array([0.0, 0.93, 0.79])
PELVIS_QUAT = np.array([0.70710678, 0.0, 0.0, 0.70710678])
BALL_POS = np.array([0.12, 1.33, 0.117])

# Goal geometry, from scenes/soccer_goal.xml: body "goal" at world (0, 10.5, 0),
# posts at local x=+-1.83, crossbar at local z=1.22.
GOAL_Y = 10.5
GOAL_X_HALF_WIDTH = 1.83
GOAL_HEIGHT = 1.22
BALL_RADIUS = 0.117
GOALIE_X_LIMIT = GOAL_X_HALF_WIDTH - 0.25

# The scene XML never changes within a process, so load the model once and
# reuse it across simulate() calls (MjData carries all mutable state).
_MODEL_CACHE = None


def simulate(
    keyframe_times: np.ndarray,
    keyframe_ctrl: np.ndarray,
    pelvis_pos: np.ndarray = PELVIS_POS,
    pelvis_quat: np.ndarray = PELVIS_QUAT,
    ball_pos: np.ndarray = BALL_POS,
    roll_time: float = 6.0,
    want_video: bool = False,
    camera: str = "kick_cam",
    root_trajectory: tuple[np.ndarray, np.ndarray] | None = None,
    record_foot: bool = False,
    record_pose: bool = False,
    goalie_x: float | None = None,
) -> dict:
    """Replay a keyframe ctrl trajectory in the real MuJoCo scene and report
    what actually happened to the ball -- this is the single source of truth
    used both for final verification and, indirectly (via one calibration
    call), for the GPU scoring-tune proxy in gpu_score_tune.py.

    `roll_time` needs to be generous: the ball starts ~13m from the goal
    line, so a soft kick needs several seconds of simulated flight/roll to
    either reach the goal or clearly fall short.
    """
    global _MODEL_CACHE
    if _MODEL_CACHE is None:
        _MODEL_CACHE = mujoco.MjModel.from_xml_path(str(SCENE_PATH))
    model = _MODEL_CACHE
    data = mujoco.MjData(model)

    goalie_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "goalie")
    # The model is cached between rollouts, so always restore the keeper's
    # default before applying an interactive placement.
    model.body_pos[goalie_body, 0] = 0.0 if goalie_x is None else float(
        np.clip(goalie_x, -GOALIE_X_LIMIT, GOALIE_X_LIMIT)
    )

    mujoco.mj_resetDataKeyframe(model, data, 0)
    data.qpos[:3] = pelvis_pos
    data.qpos[3:7] = pelvis_quat
    data.ctrl[:] = STAND

    ball_joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "ball_free")
    ball_qpos = model.jnt_qposadr[ball_joint]
    ball_qvel = model.jnt_dofadr[ball_joint]
    data.qpos[ball_qpos:ball_qpos + 3] = ball_pos
    data.qpos[ball_qpos + 3:ball_qpos + 7] = np.array([1.0, 0.0, 0.0, 0.0])
    data.qvel[ball_qvel:ball_qvel + 6] = 0.0

    right_foot_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
    ball_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ball")

    mujoco.mj_forward(model, data)

    dt = model.opt.timestep
    duration = float(keyframe_times[-1])
    n_steps = max(1, int(duration / dt))

    renderer = None
    # A single camera name keeps the historical list-of-frames contract; a
    # list of names renders every angle in the same rollout and returns a
    # {camera: frames} dict instead.
    multi_camera = not isinstance(camera, str)
    cameras = list(camera) if multi_camera else [camera]
    frames_by_camera = {name: [] for name in cameras}
    frames_out = frames_by_camera[cameras[0]]
    if want_video:
        renderer = mujoco.Renderer(model, height=720, width=1280)
        render_every = max(1, int((1.0 / 30.0) / dt))

    pose_bodies = None
    pose_track = None
    if record_pose:
        # Every body except the world root; the client draws each body's link
        # to its parent, so the browser skeleton follows the model, not a
        # hand-maintained bone list.
        pose_bodies = list(range(1, model.nbody))
        pose_track = []
        pose_every = max(1, int((1.0 / 30.0) / model.opt.timestep))

    max_ball_speed = 0.0
    min_foot_ball_dist = float("inf")
    foot_track = [] if record_foot else None
    ball_start_xyz = data.xpos[ball_body].copy()
    prev_ball_y = ball_start_xyz[1]
    crossed_goal_line = False
    crossing_point = None
    max_ball_y = ball_start_xyz[1]

    total_steps = n_steps + 1 + int(roll_time / dt)
    for step in range(total_steps):
        t = min(step * dt, duration)
        ctrl = _interp(list(keyframe_times), list(keyframe_ctrl), t)
        data.ctrl[:] = ctrl
        if root_trajectory is None:
            data.qpos[:3] = pelvis_pos
        else:
            rt, rp = root_trajectory
            offset = _interp(list(rt), list(rp), t)
            data.qpos[:3] = pelvis_pos + offset
        data.qpos[3:7] = pelvis_quat
        data.qvel[:6] = 0.0
        mujoco.mj_step(model, data)

        if foot_track is not None:
            foot_track.append((t, *data.xpos[right_foot_body]))
        foot_ball_dist = float(np.linalg.norm(data.xpos[right_foot_body] - data.xpos[ball_body]))
        min_foot_ball_dist = min(min_foot_ball_dist, foot_ball_dist)
        max_ball_speed = max(max_ball_speed, float(np.linalg.norm(data.qvel[ball_qvel:ball_qvel + 3])))

        ball_xyz = data.xpos[ball_body]
        max_ball_y = max(max_ball_y, float(ball_xyz[1]))
        if not crossed_goal_line and prev_ball_y < GOAL_Y <= ball_xyz[1]:
            frac = (GOAL_Y - prev_ball_y) / max(ball_xyz[1] - prev_ball_y, 1e-9)
            crossing_x = prev_ball_xyz[0] + frac * (ball_xyz[0] - prev_ball_xyz[0]) if step > 0 else ball_xyz[0]
            crossing_z = prev_ball_xyz[2] + frac * (ball_xyz[2] - prev_ball_xyz[2]) if step > 0 else ball_xyz[2]
            crossing_point = (float(crossing_x), float(crossing_z))
            in_width = abs(crossing_x) <= GOAL_X_HALF_WIDTH - BALL_RADIUS
            in_height = 0.0 <= crossing_z <= GOAL_HEIGHT + BALL_RADIUS
            crossed_goal_line = bool(in_width and in_height)
        prev_ball_y = float(ball_xyz[1])
        prev_ball_xyz = ball_xyz.copy()

        if pose_track is not None and step % pose_every == 0:
            pose_track.append(data.xpos[pose_bodies].copy())

        if renderer is not None and step % render_every == 0:
            for camera_name in cameras:
                renderer.update_scene(data, camera=camera_name)
                frames_by_camera[camera_name].append(renderer.render().copy())

    ball_end_xyz = data.xpos[ball_body].copy()
    displacement = float(np.linalg.norm(ball_end_xyz[:2] - ball_start_xyz[:2]))
    contacted = max_ball_speed > 0.3 and displacement > 0.15

    return {
        "min_foot_ball_dist": min_foot_ball_dist,
        "max_ball_speed": max_ball_speed,
        "displacement": displacement,
        "contacted": contacted,
        "ball_start": ball_start_xyz,
        "ball_end": ball_end_xyz,
        "max_ball_y": max_ball_y,
        "scored": crossed_goal_line,
        "crossing_point": crossing_point,
        "frames": frames_by_camera if multi_camera else frames_out,
        "foot_track": np.array(foot_track) if foot_track else None,
        "pose": None if pose_track is None else {
            "names": [
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or f"body_{b}"
                for b in pose_bodies
            ],
            # Parent expressed as an index into the trimmed body list (-1 = world).
            "parents": [int(model.body_parentid[b]) - 1 for b in pose_bodies],
            "frames": np.array(pose_track),
            "fps": 30.0,
        },
    }


def write_video(frames_out: list[np.ndarray], out_path: Path) -> None:
    import subprocess
    import tempfile

    import cv2

    OUTPUT_DIR.mkdir(exist_ok=True)
    h, w = frames_out[0].shape[:2]
    with tempfile.TemporaryDirectory() as directory:
        intermediate = Path(directory) / "replay.mp4"
        writer = cv2.VideoWriter(str(intermediate), cv2.VideoWriter_fourcc(*"mp4v"), 30, (w, h))
        for frame in frames_out:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        writer.release()
        subprocess.run([
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(intermediate),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_path),
        ], check=True)
    print(f"video={out_path}")


def main() -> None:
    want_video = "--video" in sys.argv
    use_refined = "--refined" in sys.argv
    use_scoring = "--scoring" in sys.argv
    use_fullbody = "--fullbody" in sys.argv
    camera = "overview" if "--overview" in sys.argv else "kick_cam"

    if use_scoring and SCORING_TRAJ_PATH.exists():
        keyframe_times = np.load(SCORING_TIMES_PATH)
        keyframe_ctrl = np.load(SCORING_TRAJ_PATH)
        print(f"using GPU-tuned scoring trajectory: {SCORING_TRAJ_PATH}")
    elif use_refined and REFINED_TRAJ_PATH.exists():
        keyframe_times = np.load(REFINED_TIMES_PATH)
        keyframe_ctrl = np.load(REFINED_TRAJ_PATH)
        print(f"using GPU-refined trajectory: {REFINED_TRAJ_PATH}")
    else:
        keyframe_times, keyframe_ctrl = compute_keyframes()

    print(f"retargeted {len(keyframe_times)} keyframes from {CLIP_NAME} "
          f"({len(list(ANNOTATIONS_DIR.glob('frame_*_joints.json')))} source frames)")

    result = simulate(
        keyframe_times,
        keyframe_ctrl,
        want_video=want_video,
        camera=camera,
        root_trajectory=compute_root_trajectory() if use_fullbody else None,
    )

    print(f"min_foot_ball_dist={result['min_foot_ball_dist']:.3f} m")
    print(f"max_ball_speed={result['max_ball_speed']:.3f} m/s")
    print(f"ball_displacement={result['displacement']:.3f} m  "
          f"({result['ball_start'][:2]} -> {result['ball_end'][:2]})")
    print(f"max_ball_y={result['max_ball_y']:.3f} m  (goal line at y={GOAL_Y})")
    print(f"CONTACT_DETECTED={result['contacted']}")
    print(f"SCORED={result['scored']}  crossing_point={result['crossing_point']}")

    if want_video and result["frames"]:
        out_name = (
            "retargeted_penalty_scoring.mp4" if use_scoring
            else "retargeted_penalty_refined.mp4" if use_refined
            else "retargeted_penalty_fullbody.mp4" if use_fullbody
            else "retargeted_penalty.mp4"
        )
        write_video(result["frames"], OUTPUT_DIR / out_name)


if __name__ == "__main__":
    main()
