# EgoGoal: Video-to-Policy Imitation Learning for Unitree G1 Soccer Goal Defense on AMD MI300X

**A 3-day hackathon project for AMD Developer Hackathon: ACT II (Unicorn Track)**

We lift real-world penalty kick goalkeeper videos from YouTube, extract full-body motion, retarget it to a Unitree G1 humanoid, and train a lightweight imitation + policy in MuJoCo simulation — all accelerated on AMD Instinct MI300X GPUs.

---

## Project Overview

**Goal**: Demonstrate a scalable pipeline from internet videos to learned robot skills for dynamic physical tasks (soccer goal defense).

**Core Approach**:
- **Imitation Learning** from retargeted human motion
- **Light Policy Fine-tuning** (behavior cloning + optional small RL) on AMD MI300X
- Physics-based simulation in MuJoCo showing the G1 defending penalty kicks

**Why Unicorn Track?**
- High creativity (web video → embodied policy)
- Clear product vision (scalable robot skill acquisition)
- Strong, meaningful use of AMD MI300X for heavy compute
- Fully functional demo in 3 days

---

## Background

- **EgoInfinity** (Rice RobotΠ Lab): Web-scale 4D video lifting for robot retargeting.
- **AMD Hackathon**: Access to MI300X GPUs via Jupyter notebooks with ROCm.
- This project extends EgoInfinity ideas to full-body sports motion and adds learning on real AMD hardware.

---

## 3-Day Plan (Imitation + Light Policy)

### Day 1: Data Pipeline
- Download 4–6 high-quality PK goalkeeper videos
- Run pose estimation / motion extraction on MI300X (YOLO-pose or similar)
- Retarget motion to Unitree G1
- Save imitation dataset

**Milestone**: Pose sequences + retargeted trajectories

### Day 2: MuJoCo Environment + Imitation Training
- Set up soccer scene (goal, ball physics)
- Implement behavior cloning (supervised learning on joint trajectories)
- Train initial imitation policy on MI300X

**Milestone**: G1 can replay retargeted dives in simulation

### Day 3: Light Policy + Polish + Submission
- Add small RL fine-tuning or heuristic improvements (optional but recommended)
- Generate demo videos (side-by-side original vs learned G1)
- Containerize project + create submission materials

**Milestone**: Working demo + full GitHub repo

---

## Technical Pipeline
YouTube PK Videos 
→ MI300X-accelerated Pose Estimation 
→ Motion Retargeting to G1 
→ Imitation Dataset 
→ Behavior Cloning + Light Policy Training (on MI300X) 
→ MuJoCo Simulation with Ball Physics 
→ Demo Videos


**Key Technologies**:
- Pose extraction: Ultralytics YOLO-pose (accelerated on MI300X)
- Retargeting: Kinematic mapping + root frame estimation
- Learning: Behavior cloning + optional lightweight PPO / fine-tuning
- Simulation: MuJoCo + Unitree G1 model
- Hardware: AMD Instinct MI300X via hackathon Jupyter notebooks

---

## Setup Instructions (AMD Hackathon Environment)

1. Log into the provided Jupyter Notebook: [notebooks.amd.com/hackathon](https://notebooks.amd.com/hackathon)
2. Use the built-in Terminal for installation and training
3. Install core packages:
   ```bash
   pip install ultralytics mujoco numpy torch torchvision torchaudio

How This Project Maps to Unicorn Track CriteriaCreativity & Originality: Novel extension of video lifting to full-body sports skills + learned policy
Product/Market Potential: Scalable foundation for video-to-robot skill learning in sports, training simulators, and embodied AI
Completeness: End-to-end working pipeline with visual demos
Use of AMD Platforms: Heavy workloads (pose estimation + policy training) accelerated on MI300X with ROCm

Submission Requirements (Important!)Containerized (include a Dockerfile)
Public GitHub repo with clear README
Demo video / GIFs
Application URL (if hosted) or clear run instructions
Cover image + presentation (video or slides)

Future ExtensionsFull RL with better reward shaping
Sim-to-real transfer on physical Unitree G1
Agentic routing between models for different stages
Multi-skill library from web videos

ResourcesEgoInfinity Paper & Repo
MuJoCo + Unitree G1 models
AMD MI300X + ROCm in hackathon notebooks
Ultralytics YOLO-pose

Built in 3 days using AMD MI300X during the AMD Developer Hackathon: ACT II

