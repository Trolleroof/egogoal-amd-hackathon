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
- Combining dataset-driven imitation with simulation playback in a short sprint.

**How to Emphasize**:
- In README: Dedicated “What’s Novel” section
- In demo video: Highlight the dataset → retarget → simulation flow
- Phrase: “From open soccer motion data to executable penalty kicks on a real humanoid platform in simulation”

### 2. Product / Market Potential (High Impact)
**Our Angle**:
- Scalable foundation for turning sports motion data into robot skills.
- Applications: Sports training simulators, embodied AI for robotics, video-to-skill pipelines, entertainment, research.
- Future vision: Expandable library of soccer skills, sim-to-real transfer, agentic routing for different kick styles.

**How to Emphasize**:
- Short “Product Vision” paragraph in README
- Mention real-world value (sports tech, humanoid robotics growth)
- Show one or two stretch goals (e.g., more skills, better contact physics)

### 3. Completeness (Critical)
**Our Angle**:
- Narrow, achievable scope: 3–5 clean penalty kick demos instead of ambitious goalkeeper defense.
- End-to-end working pipeline with visual side-by-side comparisons.
- Polished submission assets (Dockerfile, clear run instructions, demo videos).

**How to Ensure It**:
- Prioritize getting **one excellent penalty kick** working perfectly before scaling.
- Strong visuals are more important than quantity.
- Clean repo and reproducible setup.

### 4. Use of AMD Platforms (Very High Impact)
**Our Angle**:
- Heavy preprocessing, pose extraction, or batch retargeting runs on MI300X.
- ROCm usage in the hackathon Jupyter environment.
- Clear evidence (screenshots of `rocm-smi`, timing comparisons).

**How to Maximize**:
- Run any compute-intensive steps on the provided MI300X pods.
- Include GPU utilization screenshots/logs.
- Explicitly call out AMD hardware in README and demo.

---

## Overall Positioning & Storytelling

**Core Narrative**:
> “We built a credible bridge from open soccer motion data to humanoid robot execution in simulation using AMD MI300X — proving a practical path for video/dataset-driven skill acquisition in robotics.”

**Tone**:
- Honest about scope (“3-day hackathon sprint focused on imitation + simulation playback”)
- Confident about novelty and AMD usage
- Forward-looking on product potential

**Avoid**:
- Overclaiming (no full RL policy, no sim-to-real)
- Vague AMD mentions (“we used MI300X” instead of “MI300X accelerated pose processing”)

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

