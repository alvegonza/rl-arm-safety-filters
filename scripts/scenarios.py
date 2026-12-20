"""Genera los escenarios con obstáculo y los guarda en un JSON.

Para cada semilla:
  1. Ejecuta la política SIN obstáculo y guarda los qpos de cada paso.
     Si la política no llega al objetivo, la semilla se descarta: ese episodio no
     sirve para medir nada de la capa reactiva.
  2. Propone una posición para la esfera según el tipo:
       libre    sin obstáculo
       roza     la esfera pasa a 0.5-3 cm de la trayectoria, sin tocarla
       bloquea  la esfera está sobre la trayectoria (penetra >= 1 cm)
  3. Comprueba la propuesta recorriendo la trayectoria grabada con la esfera puesta
     (el obstáculo es una zona prohibida sin física, así que la política sola haría
     exactamente esa trayectoria) y aplica las reglas de rechazo.
"""

import argparse
import json
from pathlib import Path
import sys

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from env import ArmEnv, ARM_GEOMS, arm_obstacle_distances
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize


ROOT = Path(__file__).resolve().parent.parent
TYPES = ("libre", "roza", "bloquea")

# reglas de rechazo
GOAL_CLEARANCE = 0.06     # superficie de la esfera a >= 6 cm del objetivo
HOME_CLEARANCE = 0.03     # en la postura inicial, el brazo a >= 3 cm de la esfera
ROZA_GAP = (0.005, 0.03)  # holgura mínima del episodio en "roza"
BLOQUEA_DEPTH = -0.01     # penetración mínima en "bloquea"
PHASE = (0.3, 0.7)        # instante del recorrido donde se coloca la esfera
TRIES = 30                # intentos por semilla antes de rendirse


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/ppo_reach_s0.zip")
    p.add_argument("--stats", default="models/vecnormalize_reach_s0.pkl")
    p.add_argument("--per-type", type=int, default=100, help="escenarios de cada tipo")
    p.add_argument("--first-seed", type=int, default=10_000,
                   help="semilla del primer episodio (lejos de las de entrenar)")
    p.add_argument("--rng", type=int, default=0, help="semilla del generador de posiciones")
    p.add_argument("--out", default="scenarios/scenarios.json")
    return p.parse_args()


def rollout(env, model, vecnorm, seed):
    """Episodio sin obstáculo. Devuelve (goal, lista de qpos(ruta), éxito)."""
    obs, _ = env.reset(seed=seed)
    goal = env.data.mocap_pos[env.goal_idx].copy()
    qpos = [env.data.qpos.copy()]
    done, success = False, False
    while not done:
        action, _ = model.predict(vecnorm.normalize_obs(obs), deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        qpos.append(env.data.qpos.copy())
        done, success = terminated or truncated, info["is_success"]
    return goal, qpos, success


def sample_point_on_arm(model, data, rng):
    """Un punto al azar sobre el eje de un eslabón."""
    g = model.geom(rng.choice(ARM_GEOMS)).id # coge una parte al azar
    center = data.geom_xpos[g]
    if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_CAPSULE: #devuelve el centro 
        return center.copy()
    axis = data.geom_xmat[g].reshape(3, 3)[:, 2]      # las cápsulas van a lo largo de su z local
    half = model.geom_size[g][1]
    return center + rng.uniform(-half, half) * axis # Si es capsula se calcula un punto en el eje del eslabon


def random_unit(rng):
    v = rng.normal(size=3)
    return v / np.linalg.norm(v)


def trajectory_d_min(model, data, qpos_list, obstacle_pos):
    """d_min de toda la trayectoria grabada con la esfera en obstacle_pos."""
    data.mocap_pos[model.body("obstacle").mocapid[0]] = obstacle_pos
    d_min = np.inf
    for q in qpos_list:
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        d_min = min(d_min, min(p["dist"] for p in arm_obstacle_distances(model, data)))
    return d_min


def propose(kind, model, data, qpos_list, radius, link_radius, rng):
    """Posición candidata de la esfera para 'roza' o 'bloquea'."""
    k = int(rng.uniform(*PHASE) * (len(qpos_list) - 1))
    data.qpos[:] = qpos_list[k]
    mujoco.mj_kinematics(model, data)
    point = sample_point_on_arm(model, data, rng)
    if kind == "bloquea":
        return point
    # roza: separo el centro r + radio_eslabón + 1..3 cm en una dirección al azar
    return point + random_unit(rng) * (radius + link_radius + rng.uniform(0.01, 0.03))


def accept(kind, model, data, qpos_list, goal, pos, radius):
    """Reglas de rechazo. Devuelve True si el escenario es válido."""
    if pos[2] - radius < 0.0:                                     # no meterla bajo el suelo
        return False
    if np.linalg.norm(pos - goal) - radius < GOAL_CLEARANCE:      # no tapar el objetivo
        return False
    if trajectory_d_min(model, data, qpos_list[:1], pos) < HOME_CLEARANCE:   # no tocar la postura inicial
        return False
    d = trajectory_d_min(model, data, qpos_list, pos)
    if kind == "bloquea":
        return d <= BLOQUEA_DEPTH
    return ROZA_GAP[0] <= d <= ROZA_GAP[1]


def main():
    args = parse_args()
    rng = np.random.default_rng(args.rng)

    env = ArmEnv()
    # VecNormalize solo para normalizar las observaciones como en el entrenamiento
    vecnorm = VecNormalize.load(str(ROOT / args.stats), DummyVecEnv([lambda: ArmEnv()]))
    vecnorm.training = False
    model = PPO.load(str(ROOT / args.model))

    # MjData aparte para comprobar candidatos sin tocar el del entorno
    mj_model = env.model
    check = mujoco.MjData(mj_model)
    radius = float(mj_model.geom_size[mj_model.geom("obstacle").id][0])
    link_radius = float(np.mean([mj_model.geom_size[mj_model.geom(n).id][0] for n in ARM_GEOMS]))

    scenarios, counts = [], {t: 0 for t in TYPES}
    seed, skipped_fail, skipped_place = args.first_seed, 0, 0
    while min(counts.values()) < args.per_type:
        goal, qpos_list, success = rollout(env, model, vecnorm, seed)
        if not success:
            skipped_fail += 1
            seed += 1
            continue

        # a cada semilla le toca el tipo que va más atrasado
        kind = min(TYPES, key=lambda t: counts[t])
        obstacle = None                       # libre: sin esfera 
        if kind != "libre":
            for _ in range(TRIES):
                pos = propose(kind, mj_model, check, qpos_list, radius, link_radius, rng) #propone una posicion
                if accept(kind, mj_model, check, qpos_list, goal, pos, radius): # comprueba si es adecuado
                    obstacle = [round(float(x), 5) for x in pos]
                    break
            else:
                skipped_place += 1
                seed += 1
                continue

        scenarios.append({
            "id": len(scenarios),
            "seed": seed,
            "tipo": kind,
            "goal": [round(float(x), 5) for x in goal],
            "obstacle": obstacle,
        })
        counts[kind] += 1
        seed += 1

    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": args.model, "scenarios": scenarios}, indent=1))
    print(f"{len(scenarios)} escenarios -> {out}")
    print(f"  por tipo: {counts}")
    print(f"  semillas descartadas: {skipped_fail} (la política falla sin obstáculo), "
          f"{skipped_place} (no se encontró sitio para la esfera)")
    env.close()


if __name__ == "__main__":
    main()
