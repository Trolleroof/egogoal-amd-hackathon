"""Run the interactive static-goalie penalty replay on local MuJoCo CPU.

The saved left/center/right CEM trajectories retain different power, timing,
and yaw. Given a continuously positioned keeper, replay the safest saved shot
against the physical keeper and report the actual MuJoCo outcome as JSON.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from aim_kick import rotate_root
from retarget_penalty import (
    ACT,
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


def load_shot(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    summary = json.loads(SUMMARY_PATH.read_text())[name]
    times = np.load(OUTPUT_DIR / f"cem_{name}_times.npy")
    ctrl = np.load(OUTPUT_DIR / f"cem_{name}_ctrl.npy")
    root = np.load(OUTPUT_DIR / f"cem_{name}_root.npy")
    return times, ctrl, root, summary


def choose_open_lane(goalie_x: float, rng: np.random.Generator) -> float:
    """Pick a continuous lane clear of the keeper, with small human-like variety."""
    side = -1.0 if goalie_x > 0.15 else 1.0 if goalie_x < -0.15 else rng.choice((-1.0, 1.0))
    return float(side * rng.uniform(0.95, 1.42))


def apply_power(ctrl: np.ndarray, power: float) -> np.ndarray:
    """Slightly amplify the striking-leg swing without changing its style."""
    out = ctrl.copy()
    for joint in ("right_hip_pitch", "right_knee", "right_ankle_pitch"):
        index = ACT[joint]
        out[:, index] = STAND[index] + power * (out[:, index] - STAND[index])
    return out


def build_trace(result: dict, goalie_x: float) -> dict:
    """Package a rollout as the geometry the browser needs to replay it live."""
    pose = result["pose"]
    return {
        "fps": pose["fps"],
        "names": pose["names"],
        "parents": pose["parents"],
        # frames[t][body] = [x, y, z]; 3 decimals is well under a millimetre.
        "frames": np.round(pose["frames"], 3).tolist(),
        "scene": {
            "goal_y": GOAL_Y,
            "goal_half_width": GOAL_X_HALF_WIDTH,
            "goal_height": GOAL_HEIGHT,
            "ball_radius": BALL_RADIUS,
            "goalie_x": goalie_x,
        },
    }


def run(goalie_x: float, seed: int | None = None, write_replay: bool = False) -> dict:
    goalie_x = float(np.clip(goalie_x, -GOALIE_X_LIMIT, GOALIE_X_LIMIT))
    rng = np.random.default_rng(seed)
    lane_x = choose_open_lane(goalie_x, rng)
    summary = json.loads(SUMMARY_PATH.read_text())
    bases = sorted(summary, key=lambda name: abs(summary[name]["target_x"] - lane_x))
    attempts = []
    # Start with the closest saved human-derived kick, then perturb power,
    # tempo, and yaw. The keeper location and lane are continuous inputs.
    variations = [(1.00, 1.00, 0.0), (0.97, 0.95, -0.012), (1.03, 0.91, 0.012), (0.99, 1.04, 0.006)]
    rng.shuffle(variations)
    first_result = None
    for name in bases:
        times, ctrl, root, shot = load_shot(name)
        base_yaw = (shot["target_x"] - lane_x) / 17.0
        for power, tempo, yaw_jitter in variations:
            # ponytail: four CPU candidates keep interactions quick; expand
            # to a true CEM search only when live optimization is needed.
            result = simulate(
                times * tempo,
                apply_power(ctrl, power),
                pelvis_pos=rotate_root(root, base_yaw + yaw_jitter)[:3],
                pelvis_quat=rotate_root(root, base_yaw + yaw_jitter)[3:],
                goalie_x=goalie_x,
                record_pose=write_replay,
            )
            attempt = {
                "shot": name,
                "lane_x": round(lane_x, 2),
                "power": power,
                "tempo": tempo,
                "scored": result["scored"],
                "crossing_point": result["crossing_point"],
                "max_ball_speed": round(result["max_ball_speed"], 2),
            }
            attempts.append(attempt)
            if first_result is None:
                first_result = result
            if result["scored"]:
                payload = {"goalie_x": goalie_x, "selected": attempt, "attempts": attempts}
                if write_replay:
                    payload["trace"] = build_trace(result, goalie_x)
                return payload
    payload = {"goalie_x": goalie_x, "selected": attempts[0], "attempts": attempts}
    if write_replay and first_result is not None:
        payload["trace"] = build_trace(first_result, goalie_x)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--goalie-x", type=float, required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--trace", "--video", dest="trace", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.goalie_x, args.seed, args.trace)))


if __name__ == "__main__":
    main()
