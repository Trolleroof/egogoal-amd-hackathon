# MESSI: Motion Estimation for Soccer Skill Imitation (SoccerKicks-to-G1 Penalty Kick Retargeting in MuJoCo on AMD MI300X)

**A 3-day hackathon project for AMD Developer Hackathon: ACT II (Unicorn Track)**

We use the SoccerKicks dataset as the human motion source, retarget a penalty-kick motion to the Unitree G1 humanoid, and replay it in MuJoCo with a stationary soccer ball. The focal task is narrow and concrete: **teach G1 to score** -- take the human's kick, and use GPU-based optimization on AMD MI300X to tune it (power, aim, timing) until the ball reliably crosses the goal line, verified in real MuJoCo physics. The deliverable is a clean demo showing source clip -> retargeted reference -> GPU-tuned scoring kick. Everything more ambitious (goal-conditioning, goalkeeper avoidance, a full learned policy) is an explicit reach goal, not the core deliverable.

---

## Project Overview

**Goal**: Teach G1 to score a penalty kick, learned from one real SoccerKicks video, using AMD MI300X to tune the kick until it reliably scores.

**What We Are Building (core deliverable)**
- A curated subset of penalty kick clips from SoccerKicks, one selected as the primary reference
- A retargeting pipeline from dataset 3D joints / pose outputs to Unitree G1 joint trajectories
- A GPU (MI300X, PyTorch/ROCm) optimization pass that tunes the retargeted kick's power/aim/timing against one concrete objective: does the ball cross the goal line between the posts
- MuJoCo playback + verification of the GPU-tuned kick against real physics (not just the GPU-side proxy)
- A stationary-ball kick scene for visual validation
- Side-by-side demo videos: source clip -> retargeted reference -> GPU-tuned scoring kick

**Current Implementation Path**
- The repo currently uses a hand-authored G1 kick as the demo shim (`src/hardcoded_kick.py`) purely to have proven the MuJoCo scene, ball contact, and rendering path early on
- `src/retarget_penalty.py` replaces that shim with a real SoccerKicks-derived penalty kick trajectory (done)
- `src/gpu_refine_trajectory.py` smooths that trajectory via a small GPU-batched optimization (done); next step upgrades this from pure smoothness to an explicit "does it score" objective
- Reach goals (goal-conditioning, goalkeeper avoidance, a full learned policy -- see Reach Goals section) build on top of this core deliverable but are not required for it to be complete

**What We Are Not Building (core deliverable)**
- No free kicks or other non-penalty dead-ball kicks
- No goalkeeper, moving or otherwise, in the core deliverable -- reach goal only
- No aiming at multiple targets in the core deliverable -- reach goal only
- No JAX/MJX dependency -- everything GPU-side stays in PyTorch/ROCm, which we've already confirmed works, to avoid burning hackathon time on a shaky dependency
- No claim of sim-to-real deployment in this sprint

**Why This Scope**
- One task, one clear success metric ("does the ball go in the net") is easy to demo, easy to judge, and easy to explain
- SoccerKicks already provides penalty kick motion data and pose outputs
- Penalty kicks are the simplest, most stable dead-ball kick to retarget (short run-up, stationary ball, minimal lateral motion)
- A working, narrowly-scoped scoring demo is stronger than a sprawling multi-feature pitch that risks not converging in time

---

## Dataset Decision

**Primary Dataset**: SoccerKicks  
Repo: [https://github.com/nayariml/SoccerKicks](https://github.com/nayariml/SoccerKicks)

**Why SoccerKicks**
- Purpose-built for soccer kick motion rather than generic sports analytics
- Includes `penalty` clips, which we use exclusively
- Includes rendered pose outputs and 3D reconstruction artifacts
- Publicly accessible and usable in a public hackathon repo

**Task Selection**
- Retarget penalty kicks only
- Start with one stationary-ball penalty kick
- Expand to additional penalty kick clips only after the first one replays cleanly

---

## Technical Pipeline

SoccerKicks clips + 3D pose outputs
-> clip selection and cleanup
-> human-to-G1 joint mapping (closed-form, per-frame)
-> retargeted G1 trajectory
-> GPU-tuned scoring optimization (MI300X, PyTorch/ROCm): adjust power/aim/timing against a "does it score" objective
-> MuJoCo motion playback + real-physics verification that the GPU-tuned kick actually scores
-> side-by-side demo video

**Key Technologies**
- Dataset: SoccerKicks
- Retargeting: joint mapping + kinematic cleanup + timing scaling
- GPU tuning: PyTorch (ROCm) batched optimization over kick power/aim/timing against a scoring objective
- Simulation: MuJoCo + Unitree G1 model (used both for the scoring proxy that drives GPU optimization and for final real-physics verification)
- Compute: AMD MI300X for the scoring-optimization pass -- this is the real, load-bearing use of the GPU, not just preprocessing
- Output: MP4/GIF comparison demos

See **Reach Goals** below for the MJX/PPO learned-policy pipeline, which is a separate, optional extension on top of this core pipeline.

---

## 3-Day Plan

### Day 1: Dataset Selection + First Retarget (done)
- Download and inspect SoccerKicks penalty kick clips and metadata
- Select `1` easiest penalty kick and `2-4` backup penalty clips
- Parse provided pose / 3D outputs
- Define G1 joint mapping and first-pass retargeting
- Keep the scripted kick only as the fallback demo path until the retargeted clip works

**Milestone**: One SoccerKicks penalty kick clip converted into a rough G1 trajectory -- **done** (`src/retarget_penalty.py`)

### Day 2: MuJoCo Playback + Cleanup, then GPU Scoring Tune
- Replay the first retargeted penalty kick on G1 without ball contact
- Fix root motion, support foot behavior, timing, and obvious self-collisions
- Add stationary ball and tune contact timing
- GPU-smooth the retargeted trajectory on MI300X (`src/gpu_refine_trajectory.py`) -- **done**
- Extend the GPU optimization objective from pure smoothness to "does the ball cross the goal line between the posts"
- Verify the GPU-tuned kick against real MuJoCo physics (not just the GPU-side proxy)

**Milestone**: A GPU-tuned kick (MI300X, PyTorch/ROCm) that reliably scores in real MuJoCo physics, with before/after evidence versus the untuned retargeted kick.

**Known issues found while implementing this milestone:**
- **[Fixed] Pitch had near-zero rolling friction.** `scenes/soccer_goal.xml`'s pitch geom used MuJoCo's default friction (rolling coefficient 0.0001), so a weak kick would coast almost indefinitely and eventually cross the goal line given enough simulated time -- making "does it score" trivially true regardless of kick quality. Fixed by setting `friction="1 0.05 0.02"` on the pitch geom so a rolling ball loses real speed to grass-like resistance, the way a real pitch would.
- **[Open] Untuned kick falls well short of the goal.** With realistic friction, the current retargeted `12_penalty` kick (max ball speed ~3.6 m/s) only travels ~3.7m before stopping, against a required ~13m to reach the goal line. This is now an honest, unsolved gap -- exactly what `src/gpu_score_tune.py` (not yet built) needs to close by tuning kick power/aim on MI300X.
- **[Open] `src/gpu_score_tune.py` not yet built.** Next implementation task: batched PyTorch/ROCm optimization over kick power + aim parameters, calibrated against one real MuJoCo rollout, verified by replaying the tuned trajectory through real physics (see Technical Pipeline).
- **[Note] `src/retarget_penalty.py` was refactored** to expose a reusable `simulate()` function (used for both the default CLI run and, going forward, repeated verification calls from the tuning script) and now runs a much longer post-kick roll window (~6s) so a real shot has time to reach the goal line.

### Day 3: Demo + Packaging
- Render side-by-side source / retargeted / GPU-tuned scoring-kick comparison videos
- Clean repo structure and write run instructions
- Add Dockerfile / setup script if needed
- Prepare hackathon submission assets, including MI300X evidence (device name, `rocm-smi`, tuning wall-clock time)
- If time remains after the core deliverable is solid: pick up one Reach Goal (see below), starting with static goalkeeper avoidance since it's the cheapest extension

**Milestone**: Working public repo with a retargeted-and-GPU-tuned penalty kick that reliably scores -- the complete, guaranteed core deliverable

---

## Execution Rules

- Validate one penalty kick completely before scaling to several clips
- Test retargeted motion without the ball before touching contact dynamics
- Prefer stable, short-run-up penalties for the cleanest retargeting result
- Keep arm motion simple if it helps balance and playback stability
- Keep the GPU objective to one metric ("does it score") -- don't let it grow extra terms until that one metric works reliably
- Never let Reach Goal work put the core deliverable at risk -- reach goals are strictly additive and only attempted once the core is solid
- Be explicit in submission materials about which parts are the core deliverable vs. a reach goal

---

## Success Criteria

**Core deliverable (this is what we're committing to):**
- `3-5` SoccerKicks penalty kick source clips selected and documented, one used as the primary reference
- A retargeted G1 trajectory generated from that reference clip
- A GPU-tuned (MI300X, PyTorch/ROCm) version of that kick that reliably scores in real MuJoCo physics
- Before/after comparison (untuned retargeted kick vs. GPU-tuned kick) showing the tuning actually helped
- MI300X evidence: device name, `rocm-smi` output, and tuning wall-clock time in the README
- A polished comparison demo suitable for submission

This is the real deal path. The scripted kick was only an interim proof that the scene, ball, and rendering stack were working.

See **Reach Goals** below for everything beyond this.

---

## Reach Goals

Everything in this section is optional and additive. None of it is required for the project to be complete, and none of it should be attempted until the core deliverable (a GPU-tuned penalty kick that reliably scores) is working and demoable.

**In rough order of increasing effort/risk:**

1. **Additional retargeted penalty clips** -- run the same retargeting + GPU-tuning pipeline on the other SoccerKicks penalty clips as alternate reference motions.
2. **Static goalkeeper avoidance** -- add a stationary goalkeeper body to the scene; since we'll already have a GPU-tuned aim, this can be as simple as picking whichever goal corner is farther from the keeper before tuning. Cheapest reach goal, natural next step.
3. **Goal-conditioning (multiple aim targets)** -- extend the GPU scoring objective so kicks can be tuned toward different target points in the goal (left/center/right) on command, rather than always aiming at the same spot.
4. **DeepMimic-style residual policy (MJX + PPO)** -- train a small neural net on top of the reference motion via GPU-parallel physics rollouts (PPO), rewarding reference tracking + scoring, per Peng et al. 2018 ("DeepMimic: Example-Guided Deep Reinforcement Learning of Physics-Based Character Skills"). This is a real dependency risk: it requires JAX + `mujoco.mjx`, and JAX's ROCm support is much less mature than PyTorch's -- confirm `import jax; import mujoco.mjx` works on the MI300X pod before committing engineering time to this.
5. **Style-conditioned kicks** -- if multiple reference clips are available, blend styles via an adversarial motion prior (AMP, Peng et al. 2021) instead of pose-matching.
6. **Moving (reactive) goalkeeper** -- the most ambitious and highest-risk item. Turns this into a real two-agent dynamic task; reward shaping for "beat a moving opponent" is a well-known hard RL problem. Only attempt this if 1-4 are done with time to spare.

---

## Submission Assets

- Public GitHub repo
- Clear README and run instructions
- Demo video or GIFs
- Cover image
- Short explanation of dataset, retargeting, and MuJoCo execution

---

## Positioning

This project does not try to solve full humanoid soccer, and it does not claim a learned policy, goalkeeper avoidance, or multi-target aiming unless we actually ship them. Its core, guaranteed contribution is narrow and concrete: take one real human penalty-kick video, retarget it to a Unitree G1 humanoid, and use AMD MI300X to tune that kick until it reliably scores in MuJoCo -- a complete, demoable "teach a robot to score from video" story. Everything in Reach Goals (goalkeeper avoidance, multi-target aiming, a full learned policy) is an explicit, clearly-labeled extension attempted only after the core story is solid.
