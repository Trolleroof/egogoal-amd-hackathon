# Handoff — Next Coding Agent

## The one-line goal

Make the Unitree G1 **score a penalty kick** by tuning the video-retargeted
kick on the AMD MI300X, and capture the GPU evidence for the hackathon
submission. This is the core deliverable in `plan.md` — everything in that
file's "Reach Goals" section is out of scope until this works.

## Where things stand (already done — do not redo)

- **Retargeting works.** `src/retarget_penalty.py` converts the SoccerKicks
  `12_penalty` clip's 3D joint annotations
  (`data/soccerkicks/12_penalty/annotations/alphapose_hmmr_annotations/*.json`)
  into a G1 joint trajectory via closed-form per-frame limb-vector math. It
  now drives the **whole body it honestly can**: hip pitch/roll, knee,
  shoulder pitch/roll, elbow, and waist yaw (trunk twist). Waist pitch/roll,
  hip yaw, shoulder yaw, wrists, and root motion are intentionally pinned —
  see the module docstring for why (no independent chest marker in the
  keypoint set; pinned root is a documented simplification).
- **Simulation + scoring check works.** `retarget_penalty.simulate()` replays
  a trajectory in `scenes/soccer_goal.xml`, runs a long post-kick roll window,
  and reports `scored` (did the ball cross the goal line between the posts),
  `max_ball_speed`, `displacement`, contact, etc. Run:
  `python src/retarget_penalty.py --video`.
- **Pitch friction is realistic now.** `scenes/soccer_goal.xml` pitch geom has
  `friction="1 0.05 0.02"` so a weak kick no longer coasts to the goal
  (GitHub #12, fixed). This is what makes "does it score" an honest metric.
- **GPU smoothing works.** `src/gpu_refine_trajectory.py` (PyTorch/ROCm) does a
  jitter-smoothing pass over **all animated joints** (auto-detected, currently
  13). It's a small workload — it is NOT the load-bearing GPU use.
- **Jupyter MCP → MI300X pod is connected.** User-scoped server `jupyter`
  points at `https://radeon-global.anruicloud.com/instances/hf-626-8f867862/`
  (token in `~/.claude.json`, not the repo). Verified reachable (API 200).
  Load its tools with ToolSearch when you need them.

## The actual problem to solve (GitHub #13 + #14)

With realistic friction, the retargeted kick only reaches ~3.7 m before
stopping. The ball must travel ~13 m (from `BALL_POS` y=-2.60 to the goal
line at y=10.5) to score. **That gap is the whole task.**

## What to build: `src/gpu_score_tune.py` (GitHub #14)

A PyTorch/ROCm optimization that runs **on the MI300X pod** and tunes a small
set of kick parameters until the ball reliably scores. Suggested design (adapt
as needed):

1. **Parameters to optimize** (keep it small): e.g. `power_scale` on the
   kicking-leg joint amplitude, `aim_yaw` (pelvis/waist yaw offset), and
   possibly a contact-timing shift. Do NOT re-optimize all 29 joints.
2. **Fast differentiable proxy** for the optimization loop: a closed-form
   ballistic/rolling model of the ball, calibrated from ONE real
   `retarget_penalty.simulate()` rollout at baseline params (fit initial ball
   speed vs. power_scale, launch direction vs. aim_yaw). Optimize the batch of
   candidate params against this proxy with Adam on GPU — this is the real,
   parallel, load-bearing MI300X workload.
3. **Verify in real physics, not the proxy.** Apply the best params to the
   real retargeted trajectory and confirm `simulate()["scored"] == True`. The
   proxy only guides the search; MuJoCo is the source of truth.
4. Save the tuned trajectory to `outputs/` (mirror `gpu_refine_trajectory.py`'s
   `.npy` outputs) and make `retarget_penalty.py` able to replay it, like the
   existing `--refined` flag.
5. Stay PyTorch/ROCm only — **no JAX/MJX** (dependency risk, see plan.md).

## End state / acceptance criteria (this is "done")

- [ ] `src/gpu_score_tune.py` exists and runs on the MI300X pod via the Jupyter
      MCP.
- [ ] Running it produces a tuned trajectory that, replayed through the REAL
      MuJoCo scene (`retarget_penalty.simulate()`), returns `scored=True` —
      the ball crosses the goal line between the posts.
- [ ] A clear **before/after**: untuned retargeted kick (`scored=False`, ~3.7 m)
      vs. GPU-tuned kick (`scored=True`). Both as rendered MP4s in `outputs/`.
- [ ] **MI300X evidence captured** for the README/submission: `rocm-smi`
      output showing the GPU, the printed torch device name, and the tuning
      wall-clock time. (The scripts already print device + timing; run them on
      the pod, not locally, and screenshot `rocm-smi` during the run.)
- [ ] GitHub #13 and #14 closed with a note pointing at the tuned result.
- [ ] `plan.md` Day-2 "Known issues" log updated to mark the gap resolved.

## Guardrails

- Keep the scope to scoring. Goalkeeper, multi-target aiming, and any learned
  RL policy are Reach Goals — do not start them until the above is green.
- The token/URL for the pod is a secret; keep it out of the repo (it's in
  user-scoped `~/.claude.json`, leave it there).
- Verify by actually driving the sim and watching the ball, not just by tests
  passing — `scored` in real MuJoCo is the only thing that counts.
