"""CEM residual tuner: reinforcement-learn the penalty kick from the video.

Where aim_kick.py tunes 3 scalars (power/tscale/yaw) on top of a HAND-AUTHORED
residual swing, this learns the residual itself. The parameter vector is:

  hip_res[3]    -- right hip pitch residual at the inner knots (backswing,
                   strike, follow-through), endpoints pinned to 0 so the
                   motion blends smoothly back into the human trajectory
  knee_res[3]   -- right knee residual at the same knots
  ankle_res[3]  -- right ankle pitch residual at the same knots
  brace         -- peak left-knee brace so the deeper swing doesn't tip over
  tscale        -- global playback speed (<1 = faster swing)
  aim_yaw       -- rotate the robot around the ball to steer the shot

Optimization is the cross-entropy method (CEM), a population-based
reinforcement-learning algorithm: sample candidates from a Gaussian, evaluate
each with a REAL MuJoCo rollout (reward = ball crosses the goal line near the
target x), refit the Gaussian to the elite fraction, repeat. Every candidate
also pays a small penalty proportional to its residual magnitude, so the
optimizer prefers kicks that stay close to the human's motion (imitation +
residual RL). Rollouts within a generation run in parallel worker processes.

Usage (on the pod):
    python src/cem_kick.py                    # tune all 3 targets
    python src/cem_kick.py --video            # also render each winner
    python src/cem_kick.py --gens 8 --pop 32  # smaller budget
    python src/cem_kick.py --smoke            # 1 gen / tiny pop sanity check

Outputs: outputs/cem_<name>_{ctrl,times,root}.npy + outputs/cem_summary.json,
same format the viewer already consumes for aim_* trajectories.
"""

import argparse
import json
import multiprocessing as mp
import os

import numpy as np

from retarget_penalty import (
    ACT, BALL_POS, OUTPUT_DIR, PELVIS_POS, STAND, compute_keyframes, simulate,
    write_video,
)
from aim_kick import TARGETS, cost, strike_time, yaw_pelvis

# Knot times relative to the detected strike (same shape as aim_kick's
# hand-authored residual: wind-up start, backswing, strike, follow-through,
# recovery). Residuals at the first and last knot are pinned to 0.
KNOT_OFFSETS = np.array([-0.60, -0.25, 0.08, 0.50, 0.90])

# Parameter vector layout: [leg residuals(9), brace, tscale, aim_yaw,
# upper-body phase amplitudes(8)]
N_RES = 9
UPPER_NAMES = (
    "waist_yaw", "waist_pitch", "right_shoulder_pitch",
    "left_shoulder_pitch", "right_shoulder_roll", "left_shoulder_roll",
    "right_elbow", "left_elbow",
)
DIM = N_RES + 3 + len(UPPER_NAMES)

# Seed mean = aim_kick's hand-authored residual at power=1, tscale=0.7.
INIT_MEAN = np.array([
    0.85, -1.10, -1.35,   # hip pitch knots
    0.90, -0.10, 0.00,    # knee knots
    0.00, 0.00, 0.00,     # ankle pitch knots
    0.25,                 # left-knee brace peak
    0.70,                 # tscale
    0.00,                 # aim_yaw (overridden per target)
    1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00, 1.00,
])
INIT_STD = np.array([
    0.75, 0.75, 0.75,
    0.75, 0.75, 0.75,
    0.35, 0.35, 0.35,
    0.25,
    0.15,
    0.30,
    0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30, 0.30,
])
STD_FLOOR = np.full(DIM, 0.02)
EXPLORATION_FRAC = 0.25

LO = np.array([-0.5, -2.5, -2.5, -0.5, -1.5, -1.0, -0.8, -0.8, -0.8,
               0.0, 0.45, -1.0,
               -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5, -0.5])
HI = np.array([2.0, 1.0, 0.5, 2.0, 1.5, 1.0, 0.8, 0.8, 0.8,
               0.8, 1.0, 1.0,
               1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5, 1.5])

REG_WEIGHT = 0.02  # stay-close-to-the-human penalty on residual magnitude
LEG_SPEED_SCALE = 1.10
VELOCITY_BONUS = 0.02
UPPER_PRIOR_WEIGHT = 0.03

# Small phase-locked counterbalance; CEM still searches only the leg residual.
UPPER_STYLE = {
    "waist_yaw": np.array([0.0, -0.06, 0.14, 0.09, 0.0]),
    "waist_pitch": np.array([0.0, -0.06, -0.10, -0.04, 0.0]),
    "right_shoulder_pitch": np.array([0.0, -0.10, -0.16, -0.08, 0.0]),
    "left_shoulder_pitch": np.array([0.0, 0.12, 0.20, 0.10, 0.0]),
    "right_shoulder_roll": np.array([0.0, 0.06, 0.10, 0.04, 0.0]),
    "left_shoulder_roll": np.array([0.0, -0.06, -0.10, -0.04, 0.0]),
    "right_elbow": np.array([0.0, 0.06, 0.12, 0.05, 0.0]),
    "left_elbow": np.array([0.0, 0.05, 0.10, 0.04, 0.0]),
}


def apply_upper_body_style(times: np.ndarray, ctrl: np.ndarray,
                           t_strike: float,
                           strengths: np.ndarray | None = None) -> np.ndarray:
    """Add a modest soccer-kick counterbalance to the replayed upper body."""
    knots = t_strike + KNOT_OFFSETS
    out = ctrl.copy()
    if strengths is None:
        strengths = np.ones(len(UPPER_NAMES))
    for i, name in enumerate(UPPER_NAMES):
        out[:, ACT[name]] += strengths[i] * np.interp(
            times, knots, UPPER_STYLE[name])
    # Return the upper body to the neutral pose after follow-through instead
    # of leaving the last noisy video frame as the final stance.
    fade = np.clip((times - (t_strike + 0.50)) / 0.40, 0.0, 1.0)
    for name in UPPER_STYLE:
        idx = ACT[name]
        out[:, idx] = (1.0 - fade) * out[:, idx] + fade * STAND[idx]
    return out


def apply_final_recovery(times: np.ndarray, ctrl: np.ndarray,
                         t_strike: float) -> np.ndarray:
    """Blend the whole robot back to a neutral standing pose after contact."""
    fade = np.clip((times - (t_strike + 0.55)) / 0.45, 0.0, 1.0)
    return (1.0 - fade[:, None]) * ctrl + fade[:, None] * STAND


def apply_theta(times: np.ndarray, ctrl: np.ndarray, t_strike: float,
                theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Overlay the learned residual on the video motion (cf. aim_kick's
    apply_params, but every knot value comes from theta)."""
    # 5 knots, endpoints pinned to zero, 3 free inner values per joint.
    knots = t_strike + KNOT_OFFSETS
    hip_res = np.r_[0.0, theta[0:3], 0.0]
    knee_res = np.r_[0.0, theta[3:6], 0.0]
    ankle_res = np.r_[0.0, theta[6:9], 0.0]
    brace = theta[9]
    tscale = theta[10]

    out = ctrl.copy()
    out[:, ACT["right_hip_pitch"]] += LEG_SPEED_SCALE * np.interp(times, knots, hip_res)
    out[:, ACT["right_knee"]] += LEG_SPEED_SCALE * np.interp(times, knots, knee_res)
    out[:, ACT["right_ankle_pitch"]] += LEG_SPEED_SCALE * np.interp(times, knots, ankle_res)
    out[:, ACT["left_knee"]] += np.interp(
        times, knots, np.array([0.0, 0.6, 1.0, 0.4, 0.0]) * brace)
    # Keep commands inside physical joint range so amplitude isn't silently
    # lost at the actuator.
    out[:, ACT["right_hip_pitch"]] = np.clip(out[:, ACT["right_hip_pitch"]], -2.5, 2.5)
    out[:, ACT["right_knee"]] = np.clip(out[:, ACT["right_knee"]], 0.0, 2.85)
    out[:, ACT["right_ankle_pitch"]] = np.clip(out[:, ACT["right_ankle_pitch"]], -0.87, 0.52)
    out[:, ACT["left_knee"]] = np.clip(out[:, ACT["left_knee"]], 0.0, 2.85)
    out = apply_upper_body_style(times, out, t_strike,
                                 theta[N_RES + 3:])
    return times * tscale, apply_final_recovery(times, out, t_strike)


FAR_BALL = np.array([8.0, -8.0, 0.117])  # out of reach, for calibration


def fast_calibrate_offset(t2: np.ndarray, c2: np.ndarray) -> np.ndarray:
    """Cheaper version of aim_kick.calibrate_offset: 1 ball-free foot-track
    rollout + 3 (not 5) lead placements, since CEM evaluates thousands of
    candidates and small placement error is just noise the optimizer absorbs."""
    result = simulate(t2, c2, ball_pos=FAR_BALL, roll_time=0.0,
                      record_foot=True)
    track = result["foot_track"]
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
    for lead in (0.0, 0.15, 0.30):
        contact = anchor + lead * swing_dir
        off = np.array([BALL_POS[0] - contact[0],
                        BALL_POS[1] - contact[1], 0.0])
        r = simulate(t2, c2, pelvis_pos=PELVIS_POS + off, roll_time=0.5)
        progress = r["max_ball_y"] - BALL_POS[1]
        if progress > best[0]:
            best = (progress, off)
    return best[1]


# Worker globals, set once per process by _init_worker so each candidate
# evaluation only ships a small theta vector across the process boundary.
_BASE: dict = {}


def _init_worker(times, ctrl, t_strike, target_x):
    _BASE.update(times=times, ctrl=ctrl, t_strike=t_strike, target_x=target_x)


def evaluate(theta: np.ndarray) -> dict:
    theta = np.clip(theta, LO, HI)
    t2, c2 = apply_theta(_BASE["times"], _BASE["ctrl"], _BASE["t_strike"], theta)
    offset = fast_calibrate_offset(t2, c2)
    pos, quat = yaw_pelvis(theta[11], offset)
    # 4s of ball roll is enough to know whether a kick with goal-line pace
    # reaches y=10.5; slower kicks are hopeless anyway.
    result = simulate(t2, c2, pelvis_pos=pos, pelvis_quat=quat, roll_time=4.0)
    reg = (REG_WEIGHT * float(np.sum(theta[:N_RES] ** 2))
           + UPPER_PRIOR_WEIGHT * float(np.sum((theta[N_RES + 3:] - 1.0) ** 2)))
    return {
        "cost": (cost(result, _BASE["target_x"])
                  - VELOCITY_BONUS * result["max_ball_speed"] + reg),
        "scored": result["scored"],
        "crossing_point": result["crossing_point"],
        "max_ball_speed": result["max_ball_speed"],
        "offset": offset,
    }


def cem_search(name: str, target_x: float, times, ctrl, t_strike,
               pop: int, gens: int, elite_frac: float, workers: int,
               rng: np.random.Generator) -> tuple[np.ndarray, dict]:
    mean = INIT_MEAN.copy()
    # Seed yaw from aim_kick's empirical crossing-vs-yaw slope (~-17 m/rad
    # around x=+0.86 at yaw=0).
    mean[11] = (0.86 - target_x) / 17.0
    std = INIT_STD.copy()
    n_elite = max(2, int(pop * elite_frac))
    best_theta, best_eval = None, {"cost": np.inf}

    with mp.Pool(workers, initializer=_init_worker,
                 initargs=(times, ctrl, t_strike, target_x)) as pool:
        for gen in range(gens):
            thetas = rng.normal(mean, std, size=(pop, DIM))
            # Keep a quarter of each generation globally exploratory.  The
            # old narrow Gaussian collapsed after one no-goal generation;
            # uniform samples keep the real scoring basin discoverable.
            n_explore = max(1, int(pop * EXPLORATION_FRAC))
            thetas[-n_explore:] = rng.uniform(LO, HI,
                                               size=(n_explore, DIM))
            thetas[-n_explore:, 11] = rng.normal(mean[11], INIT_STD[11],
                                                 size=n_explore)
            thetas[0] = mean  # always evaluate the current mean
            thetas = np.clip(thetas, LO, HI)
            evals = pool.map(evaluate, thetas)
            costs = np.array([e["cost"] for e in evals])
            order = np.argsort(costs)
            scored_order = np.array([i for i in order if evals[i]["scored"]])
            if scored_order.size:
                # No-score rollouts have a discontinuous ~108 penalty. Once
                # a scorer appears, mixing those into the elites pulls the
                # distribution back out of the scoring basin.
                chosen = scored_order[:n_elite]
                if chosen.size < n_elite:
                    chosen = np.resize(chosen, n_elite)
            else:
                chosen = order[:n_elite]
            elites = thetas[chosen]
            mean = elites.mean(axis=0)
            std = np.maximum(elites.std(axis=0), STD_FLOOR)
            if costs[order[0]] < best_eval["cost"]:
                best_theta = thetas[order[0]].copy()
                best_eval = evals[order[0]]
            n_scored = sum(e["scored"] for e in evals)
            print(f"  [{name}] gen {gen + 1}/{gens}: best={costs[order[0]]:.3f} "
                  f"mean_elite={costs[order[:n_elite]].mean():.3f} "
                  f"scored {n_scored}/{pop} "
                  f"cross={evals[order[0]]['crossing_point']}", flush=True)
    return best_theta, best_eval


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", type=int, default=48)
    ap.add_argument("--gens", type=int, default=12)
    ap.add_argument("--elite", type=float, default=0.2)
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 1))
    ap.add_argument("--targets", nargs="*", default=list(TARGETS))
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true",
                    help="1 generation, pop 4: fast pipeline sanity check")
    args = ap.parse_args()
    if args.smoke:
        args.pop, args.gens = 4, 1

    times, ctrl = compute_keyframes()
    t_strike = strike_time(times, ctrl)
    print(f"strike at t={t_strike:.2f}s of {times[-1]:.2f}s clip; "
          f"{args.workers} workers, pop={args.pop}, gens={args.gens}")

    rng = np.random.default_rng(args.seed)
    summary = {}
    OUTPUT_DIR.mkdir(exist_ok=True)
    for name in args.targets:
        target_x = TARGETS[name]
        print(f"\n=== CEM target '{name}' (crossing x ~ {target_x:+.1f}) ===")
        theta, ev = cem_search(name, target_x, times, ctrl, t_strike,
                               args.pop, args.gens, args.elite, args.workers,
                               rng)
        t2, c2 = apply_theta(times, ctrl, t_strike, theta)
        pos, quat = yaw_pelvis(theta[11], ev["offset"])
        final = simulate(t2, c2, pelvis_pos=pos, pelvis_quat=quat,
                         want_video=args.video)
        np.save(OUTPUT_DIR / f"cem_{name}_ctrl.npy", c2)
        np.save(OUTPUT_DIR / f"cem_{name}_times.npy", t2)
        np.save(OUTPUT_DIR / f"cem_{name}_root.npy", np.r_[pos, quat])
        if args.video and final["frames"]:
            write_video(final["frames"], OUTPUT_DIR / f"cem_{name}.mp4")
        summary[name] = {
            "target_x": target_x,
            "theta": theta.tolist(),
            "cost": ev["cost"],
            "scored": final["scored"],
            "crossing_point": final["crossing_point"],
            "max_ball_speed": final["max_ball_speed"],
        }
        print(f"  BEST {name}: scored={final['scored']} "
              f"crossing={final['crossing_point']} "
              f"speed={final['max_ball_speed']:.2f} m/s")

    (OUTPUT_DIR / "cem_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== summary ===")
    for name, s in summary.items():
        print(f"{name:7s} scored={s['scored']} crossing={s['crossing_point']}")


if __name__ == "__main__":
    main()
