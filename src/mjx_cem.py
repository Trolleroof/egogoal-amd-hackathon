"""GPU-batched CEM residual tuner (MJX backend).

Same optimization as cem_kick.py -- cross-entropy method over residual knots
layered on the video-retargeted kick -- but every generation's candidates are
rolled out AS ONE BATCH on the GPU via MuJoCo-MJX (vmapped physics), instead
of one CPU process per candidate.

Two differences from the CPU tuner:

  * The ball-contact placement is not calibrated with extra rollouts; the
    pelvis xy offset joins the parameter vector (dims 12-13) and CEM learns
    it along with everything else, seeded from the raw video's contact point.
  * The GPU scene (scenes/soccer_mjx.xml) uses the official MJX-ready G1 and
    drops the goal geoms; goal-line crossing is computed analytically from
    the recorded ball trajectory. Winners are re-verified at the end with the
    CPU simulate() on the full scene, which stays the source of truth, and
    only CPU-verified results are saved.

Parameter vector (14): hip_res[3], knee_res[3], ankle_res[3], brace, tscale,
aim_yaw, off_x, off_y.

Usage (on the pod):
    python src/mjx_cem.py --pop 512 --gens 20
    python src/mjx_cem.py --smoke          # tiny sanity check
"""

import argparse
import json
from pathlib import Path

import numpy as np

import mujoco
from retarget_penalty import (
    ACT, BALL_POS, GOAL_X_HALF_WIDTH, GOAL_HEIGHT, GOAL_Y, BALL_RADIUS,
    OUTPUT_DIR, PELVIS_POS, PELVIS_QUAT, STAND, compute_keyframes, simulate,
    write_video,
)
from aim_kick import TARGETS, strike_time
from cem_kick import (
    INIT_MEAN, INIT_STD, LO, HI, N_RES, REG_WEIGHT, STD_FLOOR, apply_theta,
    fast_calibrate_offset, yaw_pelvis,
)

ROOT = Path(__file__).resolve().parents[1]
MJX_SCENE = ROOT / "scenes" / "soccer_mjx.xml"

DIM = 14  # cem_kick's 12 + learned pelvis offset (x, y)
OFF_STD = np.array([0.06, 0.06])
OFF_LO = np.array([-0.6, -0.6])
OFF_HI = np.array([0.6, 0.6])

CTRL_DT = 0.02   # dense ctrl grid resolution
ROLL_TIME = 4.0  # ball-flight time after the clip ends


def root_pose(aim_yaw: float, off_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pelvis pos/quat for a learned offset, rotated around the ball by yaw
    (same geometry as aim_kick.yaw_pelvis)."""
    return yaw_pelvis(aim_yaw, np.array([off_xy[0], off_xy[1], 0.0]))


def build_batch(thetas: np.ndarray, times: np.ndarray, ctrl: np.ndarray,
                t_strike: float, n_steps: int, dt: float, act_perm: np.ndarray):
    """Host-side prep: per-candidate dense ctrl sequences + root poses."""
    B = len(thetas)
    n_ctrl = int(np.ceil(n_steps * dt / CTRL_DT)) + 1
    ctrl_seq = np.empty((B, n_ctrl, ctrl.shape[1]), dtype=np.float32)
    roots = np.empty((B, 7), dtype=np.float32)
    grid = np.arange(n_ctrl) * CTRL_DT
    for b, th in enumerate(thetas):
        t2, c2 = apply_theta(times, ctrl, t_strike, th[:12])
        for j in range(ctrl.shape[1]):
            ctrl_seq[b, :, j] = np.interp(grid, t2, c2[:, j])
        pos, quat = root_pose(th[11], th[12:14])
        roots[b, :3] = pos
        roots[b, 3:] = quat
    return ctrl_seq[:, :, act_perm], roots


def make_gpu_rollout(model, n_steps: int):
    import jax
    import jax.numpy as jnp
    from mujoco import mjx

    mx = mjx.put_model(model)
    ball_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "ball_free")
    ball_qadr = model.jnt_qposadr[ball_jnt]
    ball_dadr = model.jnt_dofadr[ball_jnt]
    ball_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ball")
    dt = model.opt.timestep
    steps_per_ctrl = jnp.float32(dt / CTRL_DT)

    base_data = mjx.make_data(mx)

    def rollout(ctrl_seq, root):
        d = base_data
        qpos = d.qpos.at[:3].set(root[:3]).at[3:7].set(root[3:7])
        qpos = qpos.at[ball_qadr:ball_qadr + 3].set(jnp.asarray(BALL_POS))
        qpos = qpos.at[ball_qadr + 3:ball_qadr + 7].set(
            jnp.array([1.0, 0.0, 0.0, 0.0]))
        qpos = qpos.at[7:ball_qadr].set(ctrl_seq[0])
        d = d.replace(qpos=qpos)

        def step(d, i):
            frac = i * steps_per_ctrl
            lo = jnp.floor(frac).astype(jnp.int32)
            w = frac - lo
            c = (1 - w) * ctrl_seq[lo] + w * ctrl_seq[lo + 1]
            d = d.replace(ctrl=c)
            # Pin the root exactly like the CPU simulate(): the pelvis is
            # held, only the joints and the ball are dynamic.
            d = d.replace(
                qpos=d.qpos.at[:3].set(root[:3]).at[3:7].set(root[3:7]),
                qvel=d.qvel.at[:6].set(0.0))
            d = mjx.step(mx, d)
            return d, d.xpos[ball_body]

        _, ball_track = jax.lax.scan(step, d, jnp.arange(n_steps))
        return ball_track  # (n_steps, 3)

    return jax.jit(jax.vmap(rollout))


def score_tracks(ball_track: np.ndarray, target_x: float,
                 thetas: np.ndarray) -> tuple[np.ndarray, list]:
    """Analytic goal-line scoring of recorded ball trajectories (host side)."""
    B, T, _ = ball_track.shape
    costs = np.empty(B)
    crossings: list = []
    y = ball_track[:, :, 1]
    for b in range(B):
        idx = np.nonzero((y[b, :-1] < GOAL_Y) & (y[b, 1:] >= GOAL_Y))[0]
        if len(idx) == 0:
            costs[b] = 100.0 + (GOAL_Y - float(y[b].max()))
            crossings.append(None)
        else:
            i = idx[0]
            f = (GOAL_Y - y[b, i]) / max(y[b, i + 1] - y[b, i], 1e-9)
            cx = ball_track[b, i, 0] + f * (ball_track[b, i + 1, 0] - ball_track[b, i, 0])
            cz = ball_track[b, i, 2] + f * (ball_track[b, i + 1, 2] - ball_track[b, i, 2])
            scored = (abs(cx) <= GOAL_X_HALF_WIDTH - BALL_RADIUS
                      and 0.0 <= cz <= GOAL_HEIGHT + BALL_RADIUS)
            costs[b] = abs(cx - target_x) + (0.0 if scored else 50.0)
            crossings.append((float(cx), float(cz)))
        costs[b] += REG_WEIGHT * float(np.sum(thetas[b, :N_RES] ** 2))
    return costs, crossings


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pop", type=int, default=512)
    ap.add_argument("--gens", type=int, default=20)
    ap.add_argument("--elite", type=float, default=0.1)
    ap.add_argument("--targets", nargs="*", default=list(TARGETS))
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.pop, args.gens = 8, 1

    import jax
    print("jax devices:", jax.devices(), flush=True)

    times, ctrl = compute_keyframes()
    t_strike = strike_time(times, ctrl)
    print(f"strike at t={t_strike:.2f}s; pop={args.pop} gens={args.gens}")

    model = mujoco.MjModel.from_xml_path(str(MJX_SCENE))
    dt = model.opt.timestep
    n_steps = int((times[-1] + ROLL_TIME) / dt)
    # Map retarget ACT order -> this model's actuator order by name.
    act_perm_inv = []
    for i in range(model.nu):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
        act_perm_inv.append(ACT[name.removesuffix("_joint")])
    act_perm = np.array(act_perm_inv)

    ball_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "ball_free")
    assert model.jnt_qposadr[ball_jnt] - 7 == model.nu, \
        "expected one hinge joint per actuator between root and ball"

    gpu_rollout = make_gpu_rollout(model, n_steps)

    # Seed the pelvis offset from one CPU calibration on the raw motion, so
    # generation 0 already makes contact.
    t2, c2 = apply_theta(times, ctrl, t_strike, INIT_MEAN)
    off0 = fast_calibrate_offset(t2, c2)[:2]
    print(f"seed offset from CPU calibration: {off0}")

    init_mean = np.r_[INIT_MEAN, off0]
    init_std = np.r_[INIT_STD, OFF_STD]
    lo, hi = np.r_[LO, OFF_LO + off0], np.r_[HI, OFF_HI + off0]
    std_floor = np.r_[STD_FLOOR, 0.01, 0.01]

    rng = np.random.default_rng(args.seed)
    n_elite = max(2, int(args.pop * args.elite))
    summary = {}
    OUTPUT_DIR.mkdir(exist_ok=True)

    for name in args.targets:
        target_x = TARGETS[name]
        print(f"\n=== MJX CEM target '{name}' (x ~ {target_x:+.1f}) ===", flush=True)
        mean, std = init_mean.copy(), init_std.copy()
        mean[11] = (0.86 - target_x) / 17.0
        best = (np.inf, None, None)
        for gen in range(args.gens):
            thetas = rng.normal(mean, std, size=(args.pop, DIM))
            thetas[0] = mean
            thetas = np.clip(thetas, lo, hi)
            seqs, roots = build_batch(thetas, times, ctrl, t_strike,
                                      n_steps, dt, act_perm)
            track = np.asarray(gpu_rollout(seqs, roots))
            costs, crossings = score_tracks(track, target_x, thetas)
            order = np.argsort(costs)
            elites = thetas[order[:n_elite]]
            mean = elites.mean(axis=0)
            std = np.maximum(elites.std(axis=0), std_floor)
            if costs[order[0]] < best[0]:
                best = (costs[order[0]], thetas[order[0]].copy(),
                        crossings[order[0]])
            n_cross = sum(c is not None for c in crossings)
            print(f"  [{name}] gen {gen + 1}/{args.gens}: "
                  f"best={costs[order[0]]:.3f} reached_line {n_cross}/{args.pop} "
                  f"cross={crossings[order[0]]}", flush=True)

        # CPU verification on the full scene = source of truth.
        _, th, _ = best
        t2, c2 = apply_theta(times, ctrl, t_strike, th[:12])
        pos, quat = root_pose(th[11], th[12:14])
        final = simulate(t2, c2, pelvis_pos=pos, pelvis_quat=quat,
                         want_video=args.video)
        np.save(OUTPUT_DIR / f"cem_{name}_ctrl.npy", c2)
        np.save(OUTPUT_DIR / f"cem_{name}_times.npy", t2)
        np.save(OUTPUT_DIR / f"cem_{name}_root.npy", np.r_[pos, quat])
        if args.video and final["frames"]:
            write_video(final["frames"], OUTPUT_DIR / f"cem_{name}.mp4")
        summary[name] = {
            "target_x": target_x, "theta": th.tolist(),
            "gpu_cost": best[0], "cpu_scored": final["scored"],
            "cpu_crossing": final["crossing_point"],
            "max_ball_speed": final["max_ball_speed"],
        }
        print(f"  CPU-verified {name}: scored={final['scored']} "
              f"crossing={final['crossing_point']} "
              f"speed={final['max_ball_speed']:.2f} m/s", flush=True)

    (OUTPUT_DIR / "mjx_cem_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== summary ===")
    for name, s in summary.items():
        print(f"{name:7s} cpu_scored={s['cpu_scored']} crossing={s['cpu_crossing']}")


if __name__ == "__main__":
    main()
