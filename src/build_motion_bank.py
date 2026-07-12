"""Turn every local SoccerKicks penalty clip into physics-verified shots."""

import argparse
import json
from pathlib import Path

import numpy as np

from aim_kick import apply_params, calibrate_offset, strike_time, yaw_pelvis
from retarget_penalty import OUTPUT_DIR, compute_keyframes, simulate


DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "soccerkicks"
BANK_DIR = OUTPUT_DIR / "motion_bank"
MANIFEST_PATH = BANK_DIR / "manifest.json"
TARGETS = {"left": -1.15, "center": 0.0, "right": 1.15}


def score(result: dict, target_x: float) -> float:
    if result["scored"]:
        return 100.0 + result["max_ball_speed"] - abs(result["crossing_point"][0] - target_x)
    return result["max_ball_y"]


def build(top: int) -> list[dict]:
    candidates = []
    for source in sorted(DATA_DIR.glob("*/hmmr_output.pkl")):
        clip = source.parent.name
        times, human_ctrl = compute_keyframes(clip)
        # The source supplies the full-body style. The tiny contact residual
        # is shared with the existing policy and is only used to make its
        # physics labels comparable across clips.
        t2, ctrl = apply_params(times, human_ctrl, strike_time(times, human_ctrl), 1.0, 0.8)
        offset = calibrate_offset(t2, ctrl)
        for lane, target_x in TARGETS.items():
            best = None
            for yaw in np.linspace(-0.24, 0.24, 13):
                pos, quat = yaw_pelvis(float(yaw), offset)
                result = simulate(t2, ctrl, pelvis_pos=pos, pelvis_quat=quat)
                value = score(result, target_x)
                if best is None or value > best[0]:
                    best = value, float(yaw), pos, quat, result
            value, yaw, pos, quat, result = best
            candidates.append({
                "name": f"{clip}_{lane}", "clip": clip, "lane": lane,
                "target_x": target_x, "score": round(float(value), 4), "yaw": yaw,
                "root": np.r_[pos, quat], "times": t2, "ctrl": ctrl,
                "scored": bool(result["scored"]), "crossing_point": result["crossing_point"],
                "max_ball_speed": float(result["max_ball_speed"]),
                "max_ball_y": float(result["max_ball_y"]),
            })
            print(f"{clip:12} {lane:6} scored={result['scored']} cross={result['crossing_point']}")

    # Keep one winning motion per source clip: a bank of six yaw variants of
    # one player is not the human-motion variety this policy needs.
    winners = []
    seen_clips = set()
    for item in sorted(candidates, key=lambda item: item["score"], reverse=True):
        if item["scored"] and item["clip"] not in seen_clips:
            winners.append(item)
            seen_clips.add(item["clip"])
        if len(winners) == top:
            break
    BANK_DIR.mkdir(parents=True, exist_ok=True)
    manifest = []
    for item in winners:
        stem = BANK_DIR / item["name"]
        np.save(stem.with_name(f"{stem.name}_times.npy"), item.pop("times"))
        np.save(stem.with_name(f"{stem.name}_ctrl.npy"), item.pop("ctrl"))
        np.save(stem.with_name(f"{stem.name}_root.npy"), item.pop("root"))
        item["scored"] = bool(item["scored"])
        manifest.append(item)
    MANIFEST_PATH.write_text(json.dumps({"motions": manifest}, indent=2))
    assert manifest and all(item["scored"] for item in manifest), "no verified scoring motions"
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--top", type=int, default=6)
    args = parser.parse_args()
    print(json.dumps(build(args.top), indent=2))
