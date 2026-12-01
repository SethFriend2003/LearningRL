# seth/sim2real — PACE actuator model for the RPO thigh (DM-J10010L)

Goal: replace RoboParty's hand-tuned thigh actuator model (armature 0.01 placeholder, no
friction, 0–2 step random delay) with one identified from a real bench chirp, using
[PACE](https://github.com/leggedrobotics/pace-sim2real) (ETH RSL, Apache-2.0). How-to:
`LearningRLlab/scripts/pace/README.md`.

## Changes

| Commit | Repo | What |
|---|---|---|
| `dca6ee5` | LearningRL | PACE ported to Isaac Lab 3.0 / Newton: `PaceDelayedPDActuator`, thigh bench rig + `LearningRL-RPO-ThighBench-PACE-v0`, CMA-ES fit, CSV converter, plot, export; `RPO_PACE_CFG` + `LearningRL-RPO-Walk-PACE-v0` |
| `d7567fe` | LearningRL | Bench load is the bare thigh bracket (no knee motor) |
| `fb0e2e0` | LearningRL | Bracket inertia from CAD: 8469.549 kg·mm² about the motor axis (was URDF thigh link placeholder, 0.0216 kg·m² at CoM + offset) |
| `5df0e8c` | LearningRL | 2026-12-01 handoff: bench at the chirp gains (Kp 50 / Kd 2), load Izz 0.024 kg·m² about the shaft (0.00847 was the CoM value), `convert_handoff.py`, multi-chirp fit with held-out validation |
| `1c5efff` | hcrl-isaaclab-docker | `cmaes` in `Dockerfile.hcrl` (needs `hcrl.sh rebuild`) |

Concept: CMA-ES runs one bench-rig candidate per env, replays the real chirp's position
targets, and minimises squared position error. Fitted: armature, Coulomb friction, viscous
damping, delay; applied to all six thigh joints.

Port deviations from upstream PACE:
- Newton has one Coulomb `frictionloss` (N·m) — no separate static/dynamic friction.
- Viscous friction lives in the actuator (Newton has no per-joint viscous term).
- Encoder bias pinned to 0 by default: unobservable on a vertical-axis rig.
- Fit at the walk's `dt = 0.005`, so the delay is in the walk's physics steps.

## Verification

- ruff + `pytest -m static` (LearningRLlab 9 passed; robot_description 18 passed, 1 skipped;
  `test_sensor_groups` needs Isaac Sim and errors identically on the base commit).
- Actuator groups of `RPO_PACE_CFG` partition all 23 joints (checked by hand).
- Synthetic recovery (torch toy of the same actuator law, 1 mrad noise, ms/degree CSV through
  `convert_log.py`): true armature 0.08 / friction 1.2 / viscous 0.6 / delay 3 →
  fit 0.0800 / 1.189 / 0.605 / 3 in 17 generations (pop 256). Bias not recovered → pinned.
- **Not yet run in Isaac Lab** — no image built on this machine. First container run:
  `fit.py --num_envs 64 --max_iterations 3` on a converted chirp.

## Open

- Isaac Lab fit of the handoff not run yet (no image on this machine); the host preview below is a
  torch stand-in of the same actuator law, not Newton.
- Data pins friction only: armature 0.05–0.1 and viscous 0–0.1 are within 2% of the best cost.
  A larger/faster chirp (if the rig's 2 rad/s limit allows) would constrain them.

## Runs

| Run | Task | Data | Result |
|---|---|---|---|
| host preview (torch, not Newton) | 5 train chirps, 2026-12-01 | handoff, Kp 50 / Kd 2 | armature 0.076, friction 0.684 N·m, viscous 0.001 (at bound), delay 0 (at bound), 26 gens; validation rms 4.3 mrad vs 10.7 for `RPO_CFG`'s model |
