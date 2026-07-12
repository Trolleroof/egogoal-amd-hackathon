"""Aim the video-retargeted penalty kick at different parts of the goal.

Unlike gpu_score_tune.py (which replaces the leg motion with synthetic
keyframes), this keeps the FULL smoothed video-retargeted trajectory --
every joint stays human-derived -- and tunes three physical parameters on
top of it:

  power   -- amplify the kicking-leg (right leg) deltas from STAND inside
             the strike window, so the swing is bigger but still the
             human's swing shape
  tscale  -- global playback time scale (<1 = faster), which raises foot
             speed at contact the way a real player kicks harder by
             swinging faster, not by changing the motion
  aim_yaw -- rotate the whole robot AROUND THE BALL by a yaw angle: the
             foot meets the ball exactly as before, but the shot direction
             rotates, steering the ball left/right across the goal mouth

For each named target (left / center / right of goal) a coarse-to-fine
search runs against real MuJoCo physics via retarget_penalty.simulate()
-- no proxy, every candidate is a real rollout -- and the best scoring
trajectory is saved as outputs/aim_<name>_{ctrl,times,params}.npy.

Usage (on the pod):
    MUJOCO_GL=egl python src/aim_kick.py            # search all 3 targets
    MUJOCO_GL=egl python src/aim_kick.py --video    # also render each winner
"""

import json
import sys

import numpy as np

from retarget_penalty import (
    ACT, BALL_POS, GOAL_X_HALF_WIDTH, OUTPUT_DIR, PELVIS_POS, PELVIS_QUAT,
    STAND, compute_keyframes, simulate, write_video,
)

RIGHT_LEG = ("right_hip_pitch", "right_hip_roll", "right_hip_yaw",
             "right_knee", "right_ankle_pitch", "right_ankle_roll")

# Aim targets: desired goal-line crossing x. Posts at +-1.83; aim inside.
TARGETS = {
    "left": -1.2,
    "center": 0.0,
    "right": 1.2,
}


def strike_time(times: np.ndarray, ctrl: np.ndarray) -> float:
    """Moment of fastest forward right-hip swing = the strike."""
    hp = ctrl[:, ACT["right_hip_pitch"]]
    vel = np.gradient(hp, times)
    return float(times[np.argmin(vel)])  # most negative = forward swing


def apply_params(times: np.ndarray, ctrl: np.ndarray, t_strike: float,
                 power: float, tscale: float) -> tuple[np.ndarray, np.ndarray]:
    """Overlay a backswing->strike residual on the kicking leg.

    Pure amplitude scaling of the video motion fails: the retargeted clip's
    backswing is shallow (~-15 deg hip), so scaling it gives the foot no
    run-up distance and saturates the actuators at the strike pose. Instead
    we ADD a deeper wind-up and faster snap -- time-locked to the video's own
    strike -- while every other joint keeps the human motion untouched.
    `power` scales the residual depth; power=0 is the raw video motion.
    """
    out = ctrl.copy()
    # Follow-through matters: without the two trailing knots the leg pulls
    # back right after contact and the foot chops down onto the ball at the
    # bottom of the arc instead of sweeping through it.
    knots = t_strike + np.array([-0.60, -0.25, 0.08, 0.50, 0.90])
    hip_res = np.array([0.0, 0.85, -1.10, -1.35, 0.0]) * power
    knee_res = np.array([0.0, 0.90, -0.10, 0.0, 0.0]) * power
    out[:, ACT["right_hip_pitch"]] += np.interp(times, knots, hip_res)
    out[:, ACT["right_knee"]] += np.interp(times, knots, knee_res)
    # Brace the support leg a touch so the deeper swing doesn't tip the pose.
    out[:, ACT["left_knee"]] += np.interp(
        times, knots, np.array([0.0, 0.15, 0.25, 0.1, 0.0]) * power)
    # Keep commands inside physical joint range so power isn't silently lost.
    out[:, ACT["right_hip_pitch"]] = np.clip(out[:, ACT["right_hip_pitch"]], -2.5, 2.5)
    out[:, ACT["right_knee"]] = np.clip(out[:, ACT["right_knee"]], 0.0, 2.85)
    out[:, ACT["left_knee"]] = np.clip(out[:, ACT["left_knee"]], 0.0, 2.85)
    return times * tscale, out


FAR_BALL = np.array([8.0, -8.0, 0.117])  # out of reach, for calibration


def calibrate_offset(t2: np.ndarray, c2: np.ndarray) -> np.ndarray:
    """Empirically find the xy pelvis shift that makes the swing strike the
    ball cleanly toward the goal.

    The ball was originally placed for the hand-authored kick; the
    video-retargeted swing passes somewhere else entirely. Predicting the
    contact point analytically is unreliable (the recorded body origin is
    the ankle -- the toe leads it by ~15 cm and can clip the ball during the
    backswing), so instead: record the ball-free foot path, take the fastest
    forward-moving low point, then try a handful of placements leading that
    point along the swing direction with REAL rollouts, keeping whichever
    launches the ball fastest toward +y.
    """
    result = simulate(t2, c2, ball_pos=FAR_BALL, roll_time=0.0,
                      record_foot=True)
    track = result["foot_track"]  # (N, 4): t, x, y, z
    pos = track[:, 1:4]
    vel = np.gradient(pos, track[:, 0], axis=0)
    speed_xy = np.linalg.norm(vel[:, :2], axis=1)
    low = (pos[:, 2] > 0.03) & (pos[:, 2] < 0.20) & (vel[:, 1] > 0.5)
    if not low.any():
        low = pos[:, 2] < 0.25
    idx = np.argmax(np.where(low, speed_xy, -1.0))
    anchor = pos[idx, :2]
    swing_dir = vel[idx, :2] / max(speed_xy[idx], 1e-6)

    best = (-1.0, np.zeros(3))
    for lead in (0.0, 0.08, 0.15, 0.22, 0.30):
        contact = anchor + lead * swing_dir
        off = np.array([BALL_POS[0] - contact[0],
                        BALL_POS[1] - contact[1], 0.0])
        r = simulate(t2, c2, pelvis_pos=PELVIS_POS + off, roll_time=0.5)
        # Score placement by forward ball progress, not raw speed, so a
        # backswing clip that fires the ball backwards never wins.
        progress = r["max_ball_y"] - BALL_POS[1]
        if progress > best[0]:
            best = (progress, off)
    return best[1]


def yaw_pelvis(aim_yaw: float, offset: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Shift the robot so the swing meets the ball, then rotate the shifted
    root around the ball by aim_yaw (about z)."""
    base = PELVIS_POS + offset
    c, s = np.cos(aim_yaw), np.sin(aim_yaw)
    rel = base[:2] - BALL_POS[:2]
    pos = base.copy()
    pos[0] = BALL_POS[0] + c * rel[0] - s * rel[1]
    pos[1] = BALL_POS[1] + s * rel[0] + c * rel[1]
    # quat for rotation about z by aim_yaw, composed with the base quat
    qz = np.array([np.cos(aim_yaw / 2), 0.0, 0.0, np.sin(aim_yaw / 2)])
    w1, x1, y1, z1 = qz
    w2, x2, y2, z2 = PELVIS_QUAT
    quat = np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])
    return pos, quat


def rotate_root(root: np.ndarray, yaw: float) -> np.ndarray:
    """Rotate an already-calibrated kick root around the stationary ball."""
    pos, base_quat = root[:3].copy(), root[3:]
    c, s = np.cos(yaw), np.sin(yaw)
    rel = pos[:2] - BALL_POS[:2]
    pos[:2] = BALL_POS[:2] + (c * rel[0] - s * rel[1],
                               s * rel[0] + c * rel[1])
    qz = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
    w1, x1, y1, z1 = qz
    w2, x2, y2, z2 = base_quat
    quat = np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])
    return np.r_[pos, quat]


def aim_cem_left() -> None:
    """Reuse the proven left swing and search only its root yaw."""
    times = np.load(OUTPUT_DIR / "cem_left_times.npy")
    ctrl = np.load(OUTPUT_DIR / "cem_left_ctrl.npy")
    root = np.load(OUTPUT_DIR / "cem_left_root.npy")
    summary = {}
    for name in ("center", "right"):
        target_x = TARGETS[name]
        best = None
        for yaw in np.arange(-0.25, 0.251, 0.005):
            candidate = rotate_root(root, yaw)
            result = simulate(times, ctrl, candidate[:3], candidate[3:])
            candidate_cost = cost(result, target_x)
            if best is None or candidate_cost < best[0]:
                best = candidate_cost, yaw, candidate, result
        _, yaw, winner, result = best
        assert result["scored"], f"no scoring yaw found for {name}"
        np.save(OUTPUT_DIR / f"cem_{name}_times.npy", times)
        np.save(OUTPUT_DIR / f"cem_{name}_ctrl.npy", ctrl)
        np.save(OUTPUT_DIR / f"cem_{name}_root.npy", winner)
        summary[name] = {"target_x": target_x, "yaw_from_left": yaw,
                         "scored": True,
                         "crossing_point": result["crossing_point"],
                         "max_ball_speed": result["max_ball_speed"]}
        print(f"{name}: yaw={yaw:+.3f} crossing={result['crossing_point']}")
    (OUTPUT_DIR / "cem_summary.json").write_text(json.dumps(summary, indent=2))


_OFFSET_CACHE: dict[tuple[float, float], np.ndarray] = {}


def rollout(times, ctrl, t_strike, power, tscale, aim_yaw, want_video=False,
            camera="kick_cam"):
    t2, c2 = apply_params(times, ctrl, t_strike, power, tscale)
    key = (round(power, 3), round(tscale, 3))
    if key not in _OFFSET_CACHE:
        _OFFSET_CACHE[key] = calibrate_offset(t2, c2)
    offset = _OFFSET_CACHE[key]
    pos, quat = yaw_pelvis(aim_yaw, offset)
    return simulate(t2, c2, pelvis_pos=pos, pelvis_quat=quat,
                    want_video=want_video, camera=camera), t2, c2, offset


def cost(result: dict, target_x: float) -> float:
    """Lower is better: reach the goal line, cross near target_x."""
    if result["crossing_point"] is None:
        # Didn't reach the line: penalize by shortfall.
        return 100.0 + (10.5 - result["max_ball_y"])
    cx, cz = result["crossing_point"]
    miss = abs(cx - target_x)
    out_of_frame = 0.0 if result["scored"] else 50.0
    return miss + out_of_frame


def search_target(name: str, target_x: float, times, ctrl, t_strike,
                  want_video: bool, camera: str) -> dict:
    print(f"\n=== target '{name}' (crossing x ~ {target_x:+.1f}) ===")
    # Coarse grid, then two local refinement passes around the best point.
    best = None
    grid = [(p, ts, yw)
            for p in (0.6, 1.0, 1.4)
            for ts in (0.8, 0.6)
            for yw in (-0.25, -0.12, 0.0, 0.12, 0.25)]
    for stage in range(3):
        for power, tscale, yw in grid:
            result, _, _, _ = rollout(times, ctrl, t_strike, power, tscale, yw,
                                      camera=camera)
            c = cost(result, target_x)
            if best is None or c < best[0]:
                best = (c, power, tscale, yw, result)
                print(f"  power={power:.2f} tscale={tscale:.2f} yaw={yw:+.3f} "
                      f"-> cost={c:.3f} scored={result['scored']} "
                      f"cross={result['crossing_point']}")
        _, p0, ts0, yw0, _ = best
        step = 0.06 / (stage + 1)
        grid = [(p0 * f, ts0, yw0 + d)
                for f in (0.85, 1.0, 1.15)
                for d in (-step, 0.0, step)]

    c, power, tscale, yw, result = best
    print(f"  BEST {name}: power={power:.2f} tscale={tscale:.2f} "
          f"yaw={yw:+.3f} cost={c:.3f} scored={result['scored']} "
          f"crossing={result['crossing_point']}")

    final, t2, c2, offset = rollout(times, ctrl, t_strike, power, tscale, yw,
                                    want_video=want_video, camera=camera)
    np.save(OUTPUT_DIR / f"aim_{name}_ctrl.npy", c2)
    np.save(OUTPUT_DIR / f"aim_{name}_times.npy", t2)
    pos, quat = yaw_pelvis(yw, offset)
    np.save(OUTPUT_DIR / f"aim_{name}_root.npy", np.r_[pos, quat])
    if want_video and final["frames"]:
        write_video(final["frames"], OUTPUT_DIR / f"aim_{name}.mp4")
    return {"target_x": target_x, "power": power, "tscale": tscale,
            "aim_yaw": yw, "scored": final["scored"],
            "crossing_point": final["crossing_point"]}


def search_target_scoring(name: str, target_x: float, times, ctrl,
                          want_video: bool, camera: str) -> dict:
    """Aim the proven scoring trajectory (video upper body + tuned leg swing)
    by rotating the robot around the ball. Contact is untouched, so this
    converges in a handful of real rollouts."""
    print(f"\n=== target '{name}' (crossing x ~ {target_x:+.1f}) ===")
    # Baseline crosses at x ~ +0.86 with yaw=0; empirically crossing_x moves
    # ~-17 m per radian of yaw (positive yaw steers left). Seed from that.
    yaw0 = float((0.86 - target_x) / 17.0)
    best = None
    yaws = [yaw0 - 0.06, yaw0 - 0.03, yaw0, yaw0 + 0.03, yaw0 + 0.06]
    for stage in range(3):
        for yw in yaws:
            pos, quat = yaw_pelvis(yw, np.zeros(3))
            result = simulate(times, ctrl, pelvis_pos=pos, pelvis_quat=quat)
            c = cost(result, target_x)
            if best is None or c < best[0]:
                best = (c, yw, result)
                print(f"  yaw={yw:+.3f} -> cost={c:.3f} scored={result['scored']} "
                      f"cross={result['crossing_point']}")
        step = 0.015 / (stage + 1)
        yaws = [best[1] - step, best[1] + step]

    c, yw, result = best
    pos, quat = yaw_pelvis(yw, np.zeros(3))
    final = simulate(times, ctrl, pelvis_pos=pos, pelvis_quat=quat,
                     want_video=want_video, camera=camera)
    np.save(OUTPUT_DIR / f"aim_{name}_ctrl.npy", ctrl)
    np.save(OUTPUT_DIR / f"aim_{name}_times.npy", times)
    np.save(OUTPUT_DIR / f"aim_{name}_root.npy", np.r_[pos, quat])
    if want_video and final["frames"]:
        write_video(final["frames"], OUTPUT_DIR / f"aim_{name}.mp4")
    print(f"  BEST {name}: yaw={yw:+.3f} scored={final['scored']} "
          f"crossing={final['crossing_point']}")
    return {"target_x": target_x, "power": 1.0, "tscale": 1.0,
            "aim_yaw": yw, "scored": final["scored"],
            "crossing_point": final["crossing_point"]}


def main() -> None:
    if "--cem-left" in sys.argv:
        aim_cem_left()
        return
    want_video = "--video" in sys.argv
    use_video_base = "--base-video" in sys.argv
    camera = "overview" if "--overview" in sys.argv else "kick_cam"

    summary = {}
    if use_video_base:
        # Experimental realism path: tune power/timing/aim of the raw
        # video-retargeted swing itself (see apply_params). Not yet reliable:
        # the human swing's low-fast arc segment is only ~3 cm tall.
        times, ctrl = compute_keyframes()
        t_strike = strike_time(times, ctrl)
        print(f"strike detected at t={t_strike:.2f}s of {times[-1]:.2f}s clip")
        for name, tx in TARGETS.items():
            summary[name] = search_target(name, tx, times, ctrl, t_strike,
                                          want_video, camera)
    else:
        # Reliable path: aim the GPU-tuned scoring kick (video-retargeted
        # upper body, tuned leg swing) at each target.
        times = np.load(OUTPUT_DIR / "scoring_penalty_times.npy")
        ctrl = np.load(OUTPUT_DIR / "scoring_penalty_ctrl.npy")
        print(f"aiming scoring trajectory ({len(times)} keyframes)")
        for name, tx in TARGETS.items():
            summary[name] = search_target_scoring(name, tx, times, ctrl,
                                                  want_video, camera)

    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / "aim_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== summary ===")
    for name, s in summary.items():
        print(f"{name:7s} scored={s['scored']} crossing={s['crossing_point']} "
              f"(power={s['power']:.2f}, tscale={s['tscale']:.2f}, "
              f"yaw={s['aim_yaw']:+.3f})")


if __name__ == "__main__":
    main()
