# MESSI: Motion Estimation for Soccer Skill Imitation on Humanoid Robots

MESSI (Motion Estimation for Soccer Skill Imitation) is a framework designed to bridge the gap between human athletic video demonstrations and physical humanoid execution. By processing 3D joint annotations from video, retargeting them to the Unitree G1 humanoid robot, and optimizing joint trajectories through a hybrid optimization pipeline, MESSI achieves highly dynamic and stable athletic performance. Under realistic physical constraints, including turf rolling friction, the system transforms a weak, unoptimized baseline kick (resulting in a 3.7m ball displacement) into high-velocity, target-accurate scoring trajectories (with 13.0m+ displacement and ball speeds up to 9.9 m/s).

The trajectory optimization and parallel search algorithms are accelerated by AMD ROCm™ on high-performance AMD Instinct™ MI300X GPUs.

---

## 1. Background: Humanoid Skill Acquisition Bottlenecks

Humanoid robot skill acquisition has traditionally focused on steady-state locomotion (e.g., walking, climbing, and standing). However, transferring highly dynamic, contact-rich athletic maneuvers—such as kicking, jumping, or striking—to humanoids remains a significant bottleneck:

*   **Locomotion vs. Dynamic Tasks**: Steady-state locomotion can often be addressed using quasi-static assumptions, classical Model Predictive Control (MPC), or model-free reinforcement learning. In contrast, athletic maneuvers require high joint velocities, precise whole-body coordination, transient multi-body contacts, and rapid momentum transfer.
*   **Complexity of Athletic Maneuvers**: Dynamic tasks cannot be modeled with simplified linear approximations. They demand high torque, rapid joint acceleration, and precise timing during the contact phase to maximize force transfer while maintaining balance.
*   **Learning from Demonstration (LfD)**: Imitating human video demonstrations provides a scalable way to acquire diverse skills. However, direct mapping of raw human motion trajectories fails due to differences in physical morphology, mass distribution, and actuator limits.

---

## 2. Problem Formulation: The Dynamics Gap

Directly retargeting keypoints from human video to a physical robot introduces a severe *dynamics gap* caused by two main challenges:

1.  **Kinematic and Morphological Mismatch**: Humans have different skeletal proportions, joint limits, and degrees of freedom than humanoids like the Unitree G1. Directly mapping joint angles causes self-collisions, joint speed/torque saturation, or immediate loss of balance.
2.  **Turf Rolling Friction**: Standard physics environments often model rolling friction as negligible, allowing weak, unrealistic kicks to glide infinitely. To reflect real-world conditions, we configured the soccer pitch in MuJoCo with realistic rolling friction parameters (`friction="1 0.05 0.02"`). 

Under realistic friction, an unoptimized kinematic trajectory cannot transfer sufficient momentum to the ball. The ball stops after traveling only **3.7 meters**, failing to reach the goal line located **10.5 meters** from the penalty spot (requiring a total travel distance of ~13.0 meters).

```
Untuned: Kicked ball stops at ~3.7m due to realistic turf rolling friction.
[Robot] ---> (Ball) ----- 3.7m ----- [X] (Goal Line is at 10.5m, ~13m total travel)

Optimized: Ball speed reaches up to 9.9 m/s, traveling 13.0m+ to score.
[Robot] ---> (Ball) ========================================================> [Goal Crossed!]
```

---

## 3. Solution: Kinematic Retargeting & Trajectory Optimization

To bridge the dynamics gap, MESSI implements a two-stage framework:

### Pelvis-Local Kinematic Retargeting
We decompose 3D joint keypoints from human video (using the SoccerKicks dataset) into the joint space of the Unitree G1. Rather than mapping joints relative to a global camera frame, we construct a pelvis-local coordinate frame (sagittal, frontal, and axial planes) based on the human hip-neck line. 

Joint trajectories—including hip pitch/roll, knee flexion, shoulder pitch/roll, elbow flexion, and trunk twist (waist yaw)—are computed as relative deltas from the initial standing posture. This preserves the unique kinematic signature of the human demonstration while adapting it to the robot's physical dimensions.

### Differentiable Trajectory Optimization
Because contact physics in rigid-body simulators are non-differentiable, we utilize a hybrid optimization strategy:
*   **Local Gradient-Based Tuning (Adam)**: We pre-tune joint trajectories in the backswing and strike phases on a fast, differentiable trajectory proxy implemented in PyTorch.
*   **Cross-Entropy Method (CEM) Residual Learning**: A population-based optimization algorithm samples trajectory residuals, executes parallel rollouts in MuJoCo, and refits a Gaussian distribution to the elite candidates. The optimization space includes:
    *   Kicking-leg residuals (hip pitch, knee, and ankle pitch) at key temporal knots.
    *   Support-leg bracing coefficients (left knee) to stabilize the robot during contact.
    *   Global playback speed scaling to maximize foot speed at impact.
    *   Pelvis aiming yaw to steer the shot.

---

## 4. Methodology: End-to-End Processing Pipeline

The end-to-end processing pipeline translates video demonstrations into stable, physics-verified humanoid motions:

```
+------------------------------+
|  Human Video Demonstration   |
+--------------+---------------+
               |
               v
+------------------------------+
|    3D Keypoint Extraction    |  (AlphaPose / HMMR annotations)
+--------------+---------------+
               |
               v
+------------------------------+
| Pelvis-Local Joint Mapping   |  (Limb-vector relative decomposition)
+--------------+---------------+
               |
               v
+------------------------------+
|  Temporal Knot Segmentation  |  (Backswing, strike, follow-through, recovery)
+--------------+---------------+
               |
               v
+------------------------------+
| ROCm-Accelerated Optimization|  (Batched PyTorch proxy + parallel MuJoCo rollouts)
+--------------+---------------+
               |
               v
+------------------------------+
| Whole-Body Recovery Blending |  (Smooth interpolation back to neutral STAND)
+--------------+---------------+
               |
               v
+------------------------------+
|  Physical Trajectory Output  |  (Npy files deployed to humanoid controller)
+------------------------------+
```

1.  **Temporal Alignment**: The system automatically detects the strike moment by locating the frame of maximum forward kicking-hip angular velocity. It defines five temporal knots relative to the strike: wind-up start (`-0.60s`), backswing (`-0.25s`), contact (`+0.08s`), follow-through (`+0.50s`), and recovery (`+0.90s`).
2.  **Whole-Body Recovery Pose Blending**: To ensure post-kick stability and prevent the robot from falling, the controller smoothly blends all 29 actuated joints back to a stable standing configuration (`STAND`) starting `0.55s` after contact.

---

## 5. Hardware Acceleration: AMD ROCm on AMD Instinct™ MI300X

The high-dimensional search space and large population sizes required for trajectory optimization make local CPU search slow. We accelerate the pipeline using the **AMD Instinct™ MI300X GPU** and the **ROCm** stack:

*   **Batched Gradient Steps**: The differentiable trajectory proxy operates on batched parameter tensors in GPU memory, allowing 400 steps of Adam optimization to complete in under a second.
*   **Parallelized MuJoCo Rollouts**: We parallelize candidate evaluations across multiple CPU worker processes, allowing the CEM optimizer to evaluate 48 candidates per generation over 12 generations.
*   **Throughput Acceleration**: Accelerating parameter calibration and candidate evaluation enables the system to discover high-velocity, stable kicking trajectories in under two minutes, bypasses the sample inefficiency of training model-free RL from scratch, and ensures that the physical limits of the robot are respected.

---

## 6. Experimental Results & Verification

We evaluated the optimized controller against three goal targets: Left Corner ($x = -1.2\text{ m}$), Center ($x = 0.0\text{ m}$), and Right Corner ($x = 1.2\text{ m}$). The posts are situated at $\pm 1.83\text{ m}$.

| Configuration | Target X (m) | Actual Crossing X (m) | Targeting Error (m) | Max Ball Speed (m/s) | Goal Scored | Total Ball Displacement (m) |
|---|---|---|---|---|---|---|
| **Untuned Baseline** | N/A | N/A | N/A | ~2.10 | No | 3.70 |
| **Left Corner Tuned** | -1.20 | -1.21 | 0.01 | 7.32 | **Yes** | 13.0m+ |
| **Center Tuned** | 0.00 | -0.00 | 0.00 | 9.94 | **Yes** | 13.0m+ |
| **Right Corner Tuned** | 1.20 | 1.21 | 0.01 | 5.92 | **Yes** | 13.0m+ |

All metrics are verified using real-physics rollouts in MuJoCo, rather than proxy estimates. The optimized trajectories achieve high-speed shots that easily clear the goal line.

---

## 7. Interactive Replay & Control Policy

To demonstrate the real-time capability of the learned skills, we train an interactive control policy that dynamically responds to defender placement:

1.  **Policy Architecture**: A PyTorch MLP ($1 \to 16 \to 4$, Tanh activation) is trained to map a goalkeeper's coordinate $x_{goalie}$ to the optimal shot parameters: target lane $x_{lane}$, kick power, tempo, and pelvis yaw.
2.  **Interactive Interface**: The web interface (Goalie Lab) allows users to place the goalkeeper along the goal line. The Next.js backend triggers the control policy, executes a real-physics rollout in MuJoCo, renders multi-angle video views (overview, kick cam, goal view), and streams the resulting verification video to the user in real-time.
