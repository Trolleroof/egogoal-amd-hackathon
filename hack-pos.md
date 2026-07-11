# Hackathon Optimization Strategy – Unicorn Track (AMD Developer Hackathon: ACT II)

This document explains how we are deliberately framing **MESSI (Motion Estimation for Soccer Skill Imitation)** to perform strongly in the Unicorn Track.

---

## Unicorn Track Judging Criteria (Official)

Judges evaluate on these four pillars:

- **Creativity and Originality** — Uniqueness of the solution and novel approaches
- **Product / Market Potential** — Compelling startup or product vision
- **Completeness** — How fully realized and functional the project is
- **Use of AMD Platforms** — Meaningful incorporation of AMD infrastructure (MI300X doing real work)

---

## How Our Project Maps to Each Criterion

### 1. Creativity & Originality (High Impact)
**Our Angle**:
- Taking an open soccer-specific motion dataset (SoccerKicks) and creating a clean bridge to humanoid execution in MuJoCo.
- Focused on penalty kicks — a practical, under-explored application compared to generic locomotion, and the most stable dead-ball kick to retarget.
- One narrow, concrete task: teach G1 to score, learned from one real video, tuned on AMD MI300X against a single clear objective (does the ball cross the goal line).

**How to Emphasize**:
- In README: Dedicated “What’s Novel” section
- In demo video: Highlight the dataset → retarget → GPU-tune → scores flow
- Phrase: “From one recorded penalty kick to a humanoid that reliably scores — tuned on AMD MI300X”

### 2. Product / Market Potential (High Impact)
**Our Angle**:
- Scalable foundation for turning sports motion data into robot skills.
- Applications: Sports training simulators, embodied AI for robotics, video-to-skill pipelines, entertainment, research.
- Future vision (explicit reach goals, not core claims): more reference clips, multi-target aiming, goalkeeper avoidance, a full learned policy, sim-to-real transfer.

**How to Emphasize**:
- Short “Product Vision” paragraph in README
- Mention real-world value (sports tech, humanoid robotics growth)
- List the reach goals plainly as future work — it signals ambition without overclaiming what's done

### 3. Completeness (Critical)
**Our Angle**:
- One tight core deliverable that's fully done end-to-end: retarget -> GPU-tune -> verify it scores in real MuJoCo physics. No half-finished features in the core scope.
- End-to-end working pipeline with visual side-by-side comparisons.
- Polished submission assets (Dockerfile, clear run instructions, demo videos).

**How to Ensure It**:
- Prioritize getting **one excellent GPU-tuned scoring kick** working perfectly before touching any reach goal.
- Never let reach-goal work risk breaking the core demo — reach goals are strictly additive and attempted only once the core is solid.
- Strong visuals are more important than quantity.
- Clean repo and reproducible setup.

### 4. Use of AMD Platforms (Very High Impact)
**Our Angle**:
- The real GPU workload is the scoring-tune optimization: PyTorch/ROCm batched optimization on MI300X that adjusts the kick's power/aim/timing until it reliably scores, verified against real MuJoCo physics.
- ROCm usage in the hackathon Jupyter environment.
- Clear evidence (screenshots of `rocm-smi`, device name printouts, tuning wall-clock time, before/after scoring comparison).

**How to Maximize**:
- Run the scoring-tune optimization on the provided MI300X pod.
- Include GPU utilization screenshots/logs and before/after timing + scoring-rate numbers.
- Explicitly call out AMD hardware in README and demo, and be specific about *what* ran on it (do not claim pose estimation was GPU-accelerated — SoccerKicks ships pre-computed pose annotations that we only parse, we never run pose estimation ourselves).

---

## Overall Positioning & Storytelling

**Core Narrative**:
> “We built a credible bridge from one recorded soccer motion clip to a humanoid that reliably scores a penalty kick — tuned via GPU optimization on AMD MI300X.”

**Tone**:
- Honest about what's guaranteed vs. reach (“retargeting + GPU-tuned scoring kick is the complete core deliverable; goalkeeper avoidance, multi-target aiming, and a full learned policy are explicit reach goals”)
- Confident about novelty and AMD usage
- Forward-looking on product potential via the reach-goals list, not baked into the core claim

**Avoid**:
- Overclaiming beyond what actually ran: only claim reach-goal features (goalkeeper avoidance, multi-target aiming, learned policy) if they're actually shipped and demoed
- No sim-to-real claim
- Vague or inaccurate AMD mentions — be specific about what ran on MI300X (the PyTorch/ROCm scoring-tune optimization), never claim pose estimation ran on GPU since we only parse SoccerKicks' pre-computed pose annotations

---

## Submission Optimization Checklist

- [ ] Catchy title that includes “AMD MI300X” or “on AMD”
- [ ] Strong demo video/GIFs at the top of README
- [ ] README explicitly addresses all 4 criteria
- [ ] GPU usage evidence (screenshots/logs)
- [ ] Dockerfile + clear run instructions
- [ ] Public GitHub with good structure
- [ ] Cover image + short presentation (if required)

**Stretch Assets** (if time):
- Short “Future Work” section
- Performance numbers on MI300X
- Simple agentic routing example (bonus creativity)

---

## Final Submission Tips

- Submit early if possible.
- Make the demo video the hero of your entry — judges watch these first.
- Use the hackathon Discord/AMD channels if you hit any compute or submission questions.

This framing keeps the project honest, achievable, and strongly aligned with what Unicorn Track judges reward: creativity, completeness, product vision, and real AMD usage.

We are optimizing for a **polished, visual, AMD-forward demo** rather than an overly ambitious full policy.

