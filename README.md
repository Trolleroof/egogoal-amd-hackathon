# MESSI: Video-to-Humanoid Soccer Skills

MESSI retargets a SoccerKicks penalty motion to a Unitree G1, learns leg and upper-body phase residuals with CEM, and verifies the result in full MuJoCo physics.

## Verified results

Runs below use the 30%-shorter kick distance, learned upper-body amplitudes, velocity-aware CEM, and whole-body recovery pose.

| Target | Desired crossing x | Actual crossing x | Error | Ball speed | Scored |
|---|---:|---:|---:|---:|---|
| Left | -1.20 | -1.197 | 0.003 m | 5.09 m/s | Yes |
| Center | 0.00 | -0.001 | 0.001 m | 5.60 m/s | Yes |
| Right | 1.20 | 1.201 | 0.001 m | 8.39 m/s | Yes |

All scores are goal-line crossings measured by the real MuJoCo rollout, not optimizer-only estimates.

## Videos

- [Left overview](outputs/cem_left_overview.mp4)
- [Center overview](outputs/cem_center_overview.mp4)
- [Right overview](outputs/cem_right_overview.mp4)
