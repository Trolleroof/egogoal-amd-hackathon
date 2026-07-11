# MESSI: Motion Estimation for Soccer Skill Imitation (SoccerKicks-to-G1 Penalty Kick Retargeting in MuJoCo on AMD MI300X)

**A 3-day hackathon project for AMD Developer Hackathon: ACT II (Unicorn Track)**

We use the SoccerKicks dataset as the human motion source, retarget penalty-kick motions to the Unitree G1 humanoid, and replay them in MuJoCo with a stationary soccer ball. The deliverable is a clean side-by-side demo showing source penalty kick clips, retargeted motion, and G1 execution.

---

## Project Overview

**Goal**: Demonstrate a credible video/pose-to-humanoid skill pipeline by transferring penalty kick motions from SoccerKicks to Unitree G1 in MuJoCo.

**What We Are Building**
- A curated subset of penalty kick clips from SoccerKicks
- A retargeting pipeline from dataset 3D joints / pose outputs to Unitree G1 joint trajectories
- MuJoCo playback of those kick trajectories
- A stationary-ball kick scene for visual validation
- Side-by-side demo videos for submission

**Current Implementation Path**
- The repo currently uses a hand-authored G1 kick as the demo shim
- That shim proves the MuJoCo scene, ball contact, and rendering path
- The real deliverable replaces that shim with SoccerKicks-derived penalty kick trajectories

**What We Are Not Building**
- No free kicks or other non-penalty dead-ball kicks
- No goalkeeper defense policy
- No end-to-end RL-heavy soccer agent
- No claim of sim-to-real deployment in this sprint

**Why This Scope**
- SoccerKicks already provides penalty kick motion data and pose outputs
- Penalty kicks are the simplest, most stable dead-ball kick to retarget (short run-up, stationary ball, minimal lateral motion)
- A few stable, honest penalty kick demos are stronger than a half-working full policy pitch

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
-> human-to-G1 joint mapping  
-> retargeted G1 trajectory  
-> MuJoCo motion playback  
-> stationary-ball contact validation  
-> side-by-side demo video

**Key Technologies**
- Dataset: SoccerKicks
- Retargeting: joint mapping + kinematic cleanup + timing scaling
- Simulation: MuJoCo + Unitree G1 model
- Compute: AMD MI300X notebooks for heavy preprocessing or batch optimization if needed
- Output: MP4/GIF comparison demos

---

## 3-Day Plan

### Day 1: Dataset Selection + First Retarget
- Download and inspect SoccerKicks penalty kick clips and metadata
- Select `1` easiest penalty kick and `2-4` backup penalty clips
- Parse provided pose / 3D outputs
- Define G1 joint mapping and first-pass retargeting
- Keep the scripted kick only as the fallback demo path until the retargeted clip works

**Milestone**: One SoccerKicks penalty kick clip converted into a rough G1 trajectory

### Day 2: MuJoCo Playback + Cleanup
- Replay the first retargeted penalty kick on G1 without ball contact
- Fix root motion, support foot behavior, timing, and obvious self-collisions
- Add stationary ball and tune contact timing
- Retarget `2-4` more penalty kicks using the same pipeline

**Milestone**: G1 can replay multiple penalty kick motions in MuJoCo, with at least one visible ball strike

### Day 3: Demo + Packaging
- Render side-by-side source / retargeted / MuJoCo comparison videos
- Clean repo structure and write run instructions
- Add Dockerfile / setup script if needed
- Prepare hackathon submission assets

**Milestone**: Working public repo with a small set of kick demos

---

## Execution Rules

- Validate one penalty kick completely before scaling to several clips
- Test retargeted motion without the ball before touching contact dynamics
- Prefer stable, short-run-up penalties for the cleanest retargeting result
- Keep arm motion simple if it helps balance and playback stability
- Be explicit that this sprint proves retargeting and simulation playback, not full robot deployment

---

## Success Criteria

The project is successful if we can show:
- `3-5` SoccerKicks penalty kick source clips selected and documented
- Retargeted G1 trajectories generated for those penalty clips
- At least `1` penalty kick that visibly contacts the ball in MuJoCo
- A polished comparison demo suitable for submission

This is the real deal path. The scripted kick is only an interim proof that the scene, ball, and rendering stack are working.

Stretch goals:
- Cleaner contact timing across several penalty kick clips
- Lightweight tracking optimization on MI300X
- Automatic batch retargeting for additional penalty kicks

---

## Submission Assets

- Public GitHub repo
- Clear README and run instructions
- Demo video or GIFs
- Cover image
- Short explanation of dataset, retargeting, and MuJoCo execution

---

## Positioning

This project does not try to solve full humanoid soccer. It contributes the missing bridge from an open soccer motion dataset to a Unitree G1 penalty kick execution demo in MuJoCo. That is a narrower claim, but it is also the version most likely to work in a hackathon window.
