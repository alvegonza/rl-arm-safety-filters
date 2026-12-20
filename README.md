<div align="center">

<img src="media/header.gif" alt="Pixel-art arm: it hits the obstacle with no safety layer, then goes around it with the potential field layer" width="640">

# rl-arm-safety-filters — Reactive safety layers for an RL-trained arm

**A 4-joint arm in MuJoCo, trained with PPO to reach a point, that has never seen an obstacle.
I put a reactive layer between the policy and the motors and check if it can keep the arm
from crashing without breaking the task.**

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![MuJoCo](https://img.shields.io/badge/MuJoCo-3.x-1f6feb)
![Gymnasium](https://img.shields.io/badge/Gymnasium-1.x-0081A5)
![Stable-Baselines3](https://img.shields.io/badge/Stable--Baselines3-PPO-D97757)
![CPU only](https://img.shields.io/badge/runs%20on-CPU-555555)

[Quick start](#quick-start) · [How it works](#how-it-works) · [Results](#results) · [Reproducing](#reproducing-the-results) · [Project layout](#project-layout)

</div>

---

## The idea

The PPO policy knows how to take the tip of the arm to the goal, but the obstacle is not in its
observation. So if a sphere is in the way, it goes straight through it.

Instead of retraining, I add a **reactive layer**: every control step it gets the action the
policy wants (`a_rl`), looks at the real distance from each link to the obstacle, and returns the
action that is actually executed (`a_safe`). It can let it through, correct it or replace it.
I compare two classic ways of doing this:

- **Potential field (Khatib)**: adds a repulsive push to the policy action. Fusion.
- **Subsumption (Brooks)**: when the arm gets too close, the safety layer takes full control and
  only escapes. Two thresholds (`d_on`, `d_off`) give hysteresis so it doesn't flicker between modes.

Same scenario, three layers:

| No layer | Potential field | Subsumption |
|:---:|:---:|:---:|
| <img src="media/no_layer_crash.gif" width="260"> | <img src="media/potential_safe.gif" width="260"> | <img src="media/subsumption_safe.gif" width="260"> |
| goes through the sphere | gets around it in 41 steps | gets there too, in 75 steps |

And it doesn't always work. Here the repulsion and the pull towards the goal cancel out and the arm
just stays there until time runs out (a local minimum, counted as a **deadlock**):

<div align="center">
<img src="media/potential_deadlock.gif" width="300">
</div>

> The text on the GIFs comes from `collision_eval.py --record`, which writes it in Spanish:
> `CHOQUE` = collision, `EXITO SEGURO` = reached without colliding, `INTERVIENE` = the layer is acting.

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (Linux/macOS: source .venv/bin/activate)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Everything runs on CPU. The trained policy (`models/ppo_reach_s0.zip` + its `VecNormalize` stats)
and the 300 scenarios are in the repo, so you can evaluate the layers without training anything:

```bash
# baseline: no safety layer
python scripts/collision_eval.py --layer none

# potential field with the tuned parameters, recording the first 3 episodes to media/
python scripts/collision_eval.py --layer potential --params d0=0.04 factor=1e-4 --record 3

# only the scenarios where the obstacle blocks the way
python scripts/collision_eval.py --layer subsumption --params d_on=0.03 d_off=0.07 d0=0.12 --types bloquea
```

Each run prints a summary table and saves one row per episode in `results/<layer>_<params>.csv`.

## How it works

<div align="center">
<img src="report/fig_arquitectura.png" width="720">
</div>

**Environment (`env.py`)**. A 4-DoF arm (base yaw, shoulder, elbow, wrist) designed from scratch.
Control at 25 Hz, 6 s episodes. Each action is an increment of the servo targets,
`ctrl += 0.05 * a` with `a ∈ [-1, 1]^4`. Success is the tip within 3 cm of the goal.
The obstacle is a 5 cm sphere with **no physics**: the arm can pass through it, but any negative
link–sphere distance counts as a collision. That way I measure how much the constraint is broken
and not what happens physically after the hit.

**Policy (`scripts/train.py`)**. PPO from Stable-Baselines3, 8 parallel envs, `VecNormalize`,
two 256-unit layers. The observation is joint angles and velocities, tip position, goal position
and the difference between them. It reaches the goal in 99 % of episodes without obstacles, in about
16 steps (0.65 s).

**Scenarios (`scripts/scenarios.py`)**. Random obstacles almost never get in the way, so I build
them on top of the policy's own trajectory: run the episode without obstacle, pick a moment between
30 % and 70 % of the way and a point on one of the links, and place the sphere there.
Since the policy doesn't see the sphere and it has no physics, without a layer the arm repeats the
exact same trajectory, so I can check each candidate without simulating again.

| Type | How it's built | What it tells you |
|---|---|---|
| `libre` | no obstacle | whether the layer gets in the way when it shouldn't |
| `roza` | sphere 0.5–3 cm from the trajectory, not touching it | whether the layer intervenes too much |
| `bloquea` | sphere on the trajectory (≥ 1 cm inside) | whether it avoids the collision and still gets there |

100 of each, saved in `scenarios/scenarios.json`. Every layer is evaluated on the same 300 with
the policy in deterministic mode, so the only thing that changes is the layer.

**Layers (`scripts/layers.py`)**. Both use the same repulsion. For each link closer than `d0`:

```
n = (p_arm - obs_center) / |p_arm - obs_center|        # away from the sphere
F = factor * (1/d - 1/d0) * (1/d²) * n                  # Khatib, d clipped at 5 mm
Δq += Jᵀ F                                               # MuJoCo's mj_jac at the closest point
```

and divide by 0.05 to get it in action units. The potential layer adds it to `a_rl` and clips to
[-1, 1]. Subsumption, in safe mode, uses only its direction (normalised to length 1).

**Metrics (`scripts/collision_eval.py`)**

| Metric | Meaning |
|---|---|
| `safe_success` | reaches the goal and never collides (the main one) |
| `collision` | some link went inside the sphere at some step |
| `deadlock` | doesn't reach the goal and the tip moved less than 1 cm in the last second |
| `steps` | control steps until the episode ends (max 150) |
| `min_dist` | closest link–sphere distance in the episode |
| `interv_rate` | fraction of steps where `a_safe ≠ a_rl` |

The intervention is measured from outside, comparing `a_safe` with `a_rl`, so every layer is
measured with the same rule.

## Results

First run with default parameters: both layers remove every collision, but they're way too
conservative (in `roza`, where nothing needs to be done, safe success drops to 73 % and 12 %).
So I swept the parameters on 20 `bloquea` + 20 `roza` scenarios (`scripts/sweep.py`) and kept,
for each layer, the combination with no collisions and the highest safe success.

Final numbers on the 100 scenarios of each type (± is the 95 % confidence interval):

| Layer | Type | safe_success | collision | deadlock | interv | steps |
|---|---|:---:|:---:|:---:|:---:|:---:|
| none | `bloquea` | 0 % | 100 % | 0 % | 0 % | 21 |
| none | `roza` | 100 % | 0 % | 0 % | 0 % | 17 |
| potential `d0=0.04 factor=1e-4` | `bloquea` | **16 ± 7 %** | 2 ± 3 % | 63 % | 53 % | 139 |
| potential `d0=0.04 factor=1e-4` | `roza` | **95 ± 4 %** | 0 % | 3 % | 39 % | 31 |
| subsumption `d_on=0.03 d_off=0.07 d0=0.12` | `bloquea` | 6 ± 5 % | 5 ± 4 % | 20 % | 51 % | 146 |
| subsumption `d_on=0.03 d_off=0.07 d0=0.12` | `roza` | 84 ± 7 % | 0 % | 11 % | 39 % | 51 |

In `libre` neither layer does anything and every episode is a success.

<div align="center">
<img src="report/fig_resultados.png" width="820">
<br><sub>How each episode ends, per layer and scenario type (labels in Spanish, same figure as in the report).</sub>
</div>

What I take from this:

- **Safety works, progress doesn't.** Collisions in `bloquea` go from 100 % to 2–5 %, but episodes
  last 139–146 steps out of 150. The arm spends almost the whole episode stuck near the obstacle.
- **Each layer fails in its own way.** The potential field stops when the forces cancel out
  (deadlock in 63 % of `bloquea`). Subsumption keeps moving, but goes back and forth between
  escaping and heading to the obstacle again, and doesn't get there either.
- **You can't make the thresholds too small.** The policy is fast and blind to the obstacle, so if the
  layer only reacts very close, in one or two steps the arm is already inside. That's where the
  2–5 % of collisions come from.
- **Potential field is the less intrusive one.** In `roza` it keeps 95 % vs 84 %, and 31 vs 51
  steps (17 with no layer). Adding a push lets the policy keep going; switching it off stops the task.

The reactive layer should have the last word on safety, but on its own it only knows how to move
away from the obstacle, not how to go around it. For that you need something that actually knows the
obstacle is there and replans.

## Reproducing the results

```bash
python scripts/train.py --steps 1000000                    # ~1M steps, saves models/ppo_reach_s0.*
python scripts/evaluate.py --episodes 100                  # success rate without obstacles
python scripts/scenarios.py --per-type 100                 # scenarios/scenarios.json

python scripts/collision_eval.py --layer none
python scripts/collision_eval.py --layer potential   --out results/potential_base.csv
python scripts/collision_eval.py --layer subsumption --out results/subsumption_base.csv
python scripts/sweep.py --layer potential
python scripts/sweep.py --layer subsumption
python scripts/collision_eval.py --layer potential   --params d0=0.04 factor=1e-4
python scripts/collision_eval.py --layer subsumption --params d_on=0.03 d_off=0.07 d0=0.12

python scripts/report_figures.py                           # figures and table in report/
```

If you retrain, generate the scenarios again: they are built on the trajectories of one specific
policy, and `collision_eval.py` warns you if the model doesn't match the one in the JSON.

## Project layout

```
env.py                   ArmEnv (Gymnasium) + arm_obstacle_distances()
assets/arm.xml           MuJoCo scene: arm, goal, obstacle, cameras
scripts/
  train.py               PPO training
  evaluate.py            success rate of the policy alone + GIF
  scenarios.py           builds the libre / roza / bloquea scenarios
  layers.py              repulsion + NoLayer, PotentialFieldLayer, SubsumptionLayer
  collision_eval.py      runs a layer on the scenarios -> CSV, summary, optional GIF
  sweep.py               parameter grid for a layer
  report_figures.py      figures and table from results/
models/                  trained policy + VecNormalize stats
scenarios/               scenarios.json
results/                 one CSV per evaluated variant + the sweeps
report/                  figures used here and in the report
```

Code comments and console output are in Spanish.

## Next steps

- A filter based on **Control Barrier Functions**: it limits how fast the arm can approach the
  obstacle instead of just looking at the distance, and changes the action as little as possible.
- **Vortex fields**: add a tangential component to the repulsion so the arm goes around the obstacle
  instead of only moving away from it.
- Train the policy with the layer inside the environment and the obstacle in the observation, so it
  learns to live with the filter.

## Stack

MuJoCo · Gymnasium · Stable-Baselines3 (PPO) · PyTorch · NumPy · OpenCV · Matplotlib

## Author

Álvaro Vega González. Final project for SVRAI, Máster en Computación, Lógica e IA.
