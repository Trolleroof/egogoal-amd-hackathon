"""Run the interactive static-goalie penalty replay on local MuJoCo CPU.

The saved left/center/right CEM trajectories retain different power, timing,
and yaw. Given a continuously positioned keeper, replay the safest saved shot
against the physical keeper and report the actual MuJoCo outcome as JSON.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from aim_kick import rotate_root, strike_time
from cem_kick import apply_upper_body_style
from retarget_penalty import (
    ACT,
    BALL_POS,
    BALL_RADIUS,
    GOAL_HEIGHT,
    GOAL_X_HALF_WIDTH,
    GOAL_Y,
    GOALIE_X_LIMIT,
    OUTPUT_DIR,
    STAND,
    simulate,
)


ROOT = Path(__file__).resolve().parents[1]
SUMMARY_PATH = OUTPUT_DIR / "cem_summary.json"
BANK_DIR = OUTPUT_DIR / "motion_bank"
BANK_PATH = BANK_DIR / "manifest.json"
POWER_RANGE = (0.90, 1.18)
TEMPO_RANGE = (0.78, 1.12)


def shot_summary() -> dict:
    """Use the verified multi-clip bank when it has been built."""
    if BANK_PATH.exists():
        shots = {shot["name"]: shot for shot in json.loads(BANK_PATH.read_text())["motions"]}
        if SUMMARY_PATH.exists():
            for name, shot in json.loads(SUMMARY_PATH.read_text()).items():
                if shot["scored"]:
                    shots[f"refined_{name}"] = {**shot, "file_name": name}
        return shots
    return json.loads(SUMMARY_PATH.read_text())


def load_shot(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    summary = shot_summary()[name]
    if BANK_PATH.exists() and "file_name" not in summary:
        base = BANK_DIR / name
        times = np.load(base.with_name(f"{base.name}_times.npy"))
        ctrl = np.load(base.with_name(f"{base.name}_ctrl.npy"))
        root = np.load(base.with_name(f"{base.name}_root.npy"))
        return times, ctrl, root, summary
    file_name = summary.get("file_name", name)
    times = np.load(OUTPUT_DIR / f"cem_{file_name}_times.npy")
    ctrl = np.load(OUTPUT_DIR / f"cem_{file_name}_ctrl.npy")
    root = np.load(OUTPUT_DIR / f"cem_{file_name}_root.npy")
    return times, ctrl, root, summary


def choose_open_lane(goalie_x: float, rng: np.random.Generator) -> float:
    """Pick a continuous lane clear of the keeper, with small human-like variety."""
    side = -1.0 if goalie_x > 0.15 else 1.0 if goalie_x < -0.15 else rng.choice((-1.0, 1.0))
    return float(side * rng.uniform(0.95, 1.42))


def apply_power(ctrl: np.ndarray, power: float) -> np.ndarray:
    """Scale the striking leg, retaining the source motion's shape."""
    out = ctrl.copy()
    limits = {
        "right_hip_pitch": (-1.6, 1.2),
        "right_knee": (0.0, 2.2),
        "right_ankle_pitch": (-0.87, 0.52),
    }
    for joint in limits:
        index = ACT[joint]
        out[:, index] = np.clip(
            STAND[index] + power * (out[:, index] - STAND[index]), *limits[joint]
        )
    return out


def prepare_motion(times: np.ndarray, ctrl: np.ndarray, power: float,
                   tempo: float) -> tuple[np.ndarray, np.ndarray]:
    """Apply variation, then blend the whole robot back to neutral."""
    scaled_times = times * tempo
    out = apply_power(ctrl, power)
    # The source-derived arm swing needs a stronger counterbalance to remain
    # legible in the replay cameras while the leg makes contact.
    out = apply_upper_body_style(
        times, out, strike_time(times, out),
        strengths=np.array((1.2, 1.2, 4.5, 4.5, 5.5, 5.5, 4.0, 4.0)),
    )
    start = max(float(scaled_times[-1]) - 0.70, float(scaled_times[-1]) * 0.70)
    fade = np.clip((scaled_times - start) / max(float(scaled_times[-1]) - start, 1e-6), 0.0, 1.0)
    return scaled_times, (1.0 - fade[:, None]) * out + fade[:, None] * STAND


def build_plan(goalie_x: float, action: dict) -> dict:
    """Everything the browser needs to re-run this exact rollout in MuJoCo WASM.

    The client owns the physics; it steps the same scene with the same control
    trajectory, so what a viewer orbits around is a real simulation rather than
    a recording of one.
    """
    summary = shot_summary()
    name = min(summary, key=lambda candidate: abs(summary[candidate]["target_x"] - action["lane_x"]))
    times, ctrl, root, _ = load_shot(name)
    root_pose = rotate_root(root, float(action["yaw"]))
    replay_times, replay_ctrl = prepare_motion(times, ctrl, action["power"], action["tempo"])
    return {
        "shot": name,
        "times": replay_times.round(5).tolist(),
        "ctrl": replay_ctrl.round(5).tolist(),
        "stand": np.asarray(STAND, dtype=float).round(5).tolist(),
        "pelvis_pos": root_pose[:3].round(5).tolist(),
        "pelvis_quat": root_pose[3:].round(5).tolist(),
        "ball_pos": np.asarray(BALL_POS, dtype=float).round(5).tolist(),
        "roll_time": 6.0,
        "scene": {
            "goal_y": GOAL_Y,
            "goal_half_width": GOAL_X_HALF_WIDTH,
            "goal_height": GOAL_HEIGHT,
            "ball_radius": BALL_RADIUS,
            "goalie_x": goalie_x,
        },
    }


def search_action(goalie_x: float, seed: int = 0) -> tuple[dict, dict, list[dict]]:
    """Return the best real-MuJoCo action from the existing small CPU grid."""
    goalie_x = float(np.clip(goalie_x, -GOALIE_X_LIMIT, GOALIE_X_LIMIT))
    rng = np.random.default_rng(seed)
    lane_x = choose_open_lane(goalie_x, rng)
    summary = shot_summary()
    bases = sorted(summary, key=lambda name: abs(summary[name]["target_x"] - lane_x))
    attempts = []
    best = None
    variations = [
        (0.90, 1.12, -0.018), (0.97, 0.96, 0.012), (1.05, 0.88, -0.006),
        (1.12, 0.82, 0.018), (1.18, 0.78, 0.0), (1.08, 1.08, 0.012),
    ]
    for name in bases:
        times, ctrl, root, shot = load_shot(name)
        base_yaw = (shot["target_x"] - lane_x) / 17.0
        for power, tempo, yaw_jitter in variations:
            yaw = base_yaw + yaw_jitter
            replay_times, replay_ctrl = prepare_motion(times, ctrl, power, tempo)
            result = simulate(
                replay_times,
                replay_ctrl,
                pelvis_pos=rotate_root(root, yaw)[:3],
                pelvis_quat=rotate_root(root, yaw)[3:],
                goalie_x=goalie_x,
            )
            attempt = {
                "shot": name,
                "lane_x": round(lane_x, 2),
                "power": power,
                "tempo": tempo,
                "yaw": yaw,
                "scored": result["scored"],
                "crossing_point": result["crossing_point"],
                "max_ball_speed": round(result["max_ball_speed"], 2),
            }
            attempts.append(attempt)
            # Prefer a verified goal that crosses near the selected open lane.
            if result["scored"]:
                score = abs(result["crossing_point"][0] - lane_x) - 0.01 * result["max_ball_speed"]
                if best is None or score < best[0]:
                    best = (score, attempt, result)
    if best is None:
        # ponytail: keep the least-bad real rollout; add a larger search only
        # if the saved CEM shots stop producing goals.
        index = max(range(len(attempts)), key=lambda i: attempts[i]["max_ball_speed"])
        name = attempts[index]["shot"]
        times, ctrl, root, shot = load_shot(name)
        chosen = attempts[index]
        replay_times, replay_ctrl = prepare_motion(times, ctrl, chosen["power"], chosen["tempo"])
        result = simulate(replay_times, replay_ctrl,
                          pelvis_pos=rotate_root(root, chosen["yaw"])[:3],
                          pelvis_quat=rotate_root(root, chosen["yaw"])[3:], goalie_x=goalie_x)
        return chosen, result, attempts
    return best[1], best[2], attempts


def rollout_action(goalie_x: float, action: dict, write_replay: bool = False) -> tuple[dict, dict]:
    """Replay one predicted action in MuJoCo; this remains the final arbiter."""
    summary = shot_summary()
    name = min(summary, key=lambda candidate: abs(summary[candidate]["target_x"] - action["lane_x"]))
    times, ctrl, root, _ = load_shot(name)
    replay_times, replay_ctrl = prepare_motion(times, ctrl, action["power"], action["tempo"])
    result = simulate(replay_times, replay_ctrl,
                      pelvis_pos=rotate_root(root, action["yaw"])[:3],
                      pelvis_quat=rotate_root(root, action["yaw"])[3:], goalie_x=goalie_x)
    selected = {"shot": name, "lane_x": round(float(action["lane_x"]), 2),
                "power": round(float(action["power"]), 3), "tempo": round(float(action["tempo"]), 3),
                "yaw": round(float(action["yaw"]), 4), "scored": result["scored"],
                "crossing_point": result["crossing_point"],
                "max_ball_speed": round(result["max_ball_speed"], 2)}
    return selected, result


# Angle name -> scene camera; order here is the tab order in the UI, and the
# first entry is the default view.
VIDEO_ANGLES = {
    "side": "side_cam",
    "kick": "kick_cam",
    "ball": "ball_cam",
    "overview": "overview",
    "goal": "goal_cam",
}


def render_video(goalie_x: float, selected: dict, video_path: Path) -> dict[str, str]:
    """Re-run the chosen rollout once, rendering every camera angle, and
    write one MP4 per angle next to `video_path` (stem gets an angle suffix).
    """
    from retarget_penalty import write_video

    summary = shot_summary()
    name = min(summary, key=lambda candidate: abs(summary[candidate]["target_x"] - selected["lane_x"]))
    times, ctrl, root, _ = load_shot(name)
    replay_times, replay_ctrl = prepare_motion(times, ctrl, selected["power"], selected["tempo"])
    result = simulate(
        replay_times,
        replay_ctrl,
        pelvis_pos=rotate_root(root, selected["yaw"])[:3],
        pelvis_quat=rotate_root(root, selected["yaw"])[3:],
        goalie_x=goalie_x,
        want_video=True,
        camera=list(VIDEO_ANGLES.values()),
        roll_time=4.0,
    )
    video_path.parent.mkdir(parents=True, exist_ok=True)
    written = {}
    for angle, camera_name in VIDEO_ANGLES.items():
        out = video_path.with_name(f"{video_path.stem}_{angle}{video_path.suffix}")
        write_video(result["frames"][camera_name], out)
        written[angle] = str(out)
    return written


def run(goalie_x: float, seed: int | None = None, write_replay: bool = False,
        action: dict | None = None, video_path: Path | None = None) -> dict:
    goalie_x = float(np.clip(goalie_x, -GOALIE_X_LIMIT, GOALIE_X_LIMIT))
    learned = False
    if action is None:
        from goalie_policy import MODEL_PATH, predict
        if MODEL_PATH.exists():
            action = predict(goalie_x)
            learned = True
    if action is None:
        selected, result, attempts = search_action(goalie_x, 0 if seed is None else seed)
    else:
        selected, result = rollout_action(goalie_x, action, write_replay)
        attempts = [selected]
    payload = {"goalie_x": goalie_x, "selected": selected, "attempts": attempts,
               "policy": "learned" if learned else "cpu_search"}
    if write_replay:
        payload["plan"] = build_plan(goalie_x, selected)
    if video_path is not None:
        payload["videos"] = render_video(goalie_x, selected, video_path)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--goalie-x", type=float, required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--plan", "--trace", dest="plan", action="store_true")
    parser.add_argument("--video", type=Path, help="render the chosen rollout to this MP4 path")
    args = parser.parse_args()
    print(json.dumps(run(args.goalie_x, args.seed, args.plan, video_path=args.video)))


if __name__ == "__main__":
    main()
