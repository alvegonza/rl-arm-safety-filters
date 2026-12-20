"""Banco de pruebas: evalúa una capa reactiva sobre los escenarios del JSON.

Todas las capas ven los MISMOS escenarios (scenarios/scenarios.json) y la misma
política determinista: lo único que cambia entre variantes es la capa.
Guarda un CSV por capa en results/ y escribe un resumen.
"""

import argparse
import csv
import json
from pathlib import Path
import sys

import imageio.v2 as imageio
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from env import ArmEnv
from evaluate import annotate
from layers import LAYERS
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize


ROOT = Path(__file__).resolve().parent.parent

DEADLOCK_WINDOW = 25      # pasos = 1 s a 25 Hz
DEADLOCK_MOVE = 0.01      # la punta se ha movido menos de 1 cm en esa ventana
INTERV_EPS = 1e-6         # |a_safe - a_rl| por debajo de esto = no ha intervenido

COLUMNS = ["layer", "params", "id", "seed", "tipo", "safe_success", "collision", "deadlock",
           "steps", "min_dist", "interv_rate"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--layer", default="none", choices=sorted(LAYERS))
    p.add_argument("--scenarios", default="scenarios/scenarios.json")
    p.add_argument("--model", default="models/ppo_reach_s0.zip")
    p.add_argument("--stats", default="models/vecnormalize_reach_s0.pkl")
    p.add_argument("--types", nargs="+", default=None, help="solo estos tipos (libre roza bloquea)")
    p.add_argument("--limit", type=int, default=None, help="como mucho N escenarios")
    p.add_argument("--record", type=int, default=0, help="grabar los N primeros episodios en un GIF")
    p.add_argument("--camera", default="showcase", choices=["showcase", "front", "overhead", "both"])
    p.add_argument("--params", nargs="*", default=[], metavar="NOMBRE=VALOR",
                   help="parámetros de la capa, p. ej. --params d0=0.04 factor=1e-4")
    p.add_argument("--out", default="results/{name}.csv",
                   help="{name} = capa y parámetros, p. ej. potential_d0=0.04_factor=1e-4")
    return p.parse_args()


def is_deadlock(tip_path, success):
    """Sin éxito y la punta casi quieta durante el último segundo."""
    if success or len(tip_path) <= DEADLOCK_WINDOW:
        return False
    window = np.array(tip_path[-DEADLOCK_WINDOW:]) #Recorta el tramo reciente
    return np.linalg.norm(window[-1] - window[0]) < DEADLOCK_MOVE #Compara la distancia entre el inicio y final del tramo


def run_episode(env, model, vecnorm, layer, scenario, frames=None, label="", camera="showcase"):
    """Un episodio con la capa entre la política y el entorno. Devuelve la fila del CSV."""
    obs, info = env.reset(seed=scenario["seed"],
                          options={"goal": scenario["goal"], "obstacle": scenario["obstacle"]})
    layer.reset()

    min_dist = info["d_min"]
    collision = info["collision"]
    tip_path = [env.data.site_xpos[env.tip_site_id].copy()]
    diffs = []
    done, success, steps = False, False, 0

    while not done:
        a_rl, _ = model.predict(vecnorm.normalize_obs(obs), deterministic=True) #normalizamos

        a_safe = layer(env.model, env.data, a_rl.copy())   # se pasa por copia para que la capa no toque a_rl

        a_safe = np.clip(np.asarray(a_safe, dtype=float), -1.0, 1.0)   # misma escala que la política
        diffs.append(np.linalg.norm(a_safe - a_rl))

        if frames is not None: #Solo para grabaciones, no influye en nada
            intervened = diffs[-1] > INTERV_EPS
            frames.append(annotate(env.render(camera).copy(), [
                label,
                f"paso {steps}  d_min {100 * min(min_dist, 1.0):.1f} cm",
                "INTERVIENE" if intervened else "",
            ], color=(255, 180, 0) if intervened else (255, 255, 255)))

        obs, _, terminated, truncated, info = env.step(a_safe) # Hacemos step
        steps += 1
        min_dist = min(min_dist, info["d_min"])
        collision = collision or info["collision"]
        tip_path.append(env.data.site_xpos[env.tip_site_id].copy())
        done, success = terminated or truncated, info["is_success"]

    if frames is not None:   # pausa final con el resultado, estético también
        ok = success and not collision
        end = annotate(env.render(camera).copy(), [
            label,
            "EXITO SEGURO" if ok else ("CHOQUE" if collision else "NO LLEGA"),
        ], color=(0, 220, 0) if ok else (255, 60, 60))
        frames.extend([end] * 12)

    diffs = np.array(diffs) 
    return {
        "id": scenario["id"],
        "seed": scenario["seed"],
        "tipo": scenario["tipo"],
        "safe_success": int(success and not collision),
        "collision": int(collision),
        "deadlock": int(is_deadlock(tip_path, success)),
        "steps": steps,
        "min_dist": round(float(min_dist), 5),
        "interv_rate": round(float(np.mean(diffs > INTERV_EPS)), 4),
    }


def ci95(values):
    """Proporción e intervalo del 95 % (aproximación normal)."""
    v = np.asarray(values, dtype=float)
    p = v.mean()
    return p, 1.96 * np.sqrt(p * (1 - p) / len(v))


def summarize(rows, layer_name):
    print(f"\ncapa '{layer_name}' | {len(rows)} escenarios")
    print(f"  {'tipo':8s} {'n':>4s}  {'safe_success':>14s}  {'collision':>14s}  "
          f"{'deadlock':>8s}  {'interv':>6s}  {'min_dist':>8s}")
    groups = sorted({r["tipo"] for r in rows}) + ["TOTAL"]
    for tipo in groups:
        g = rows if tipo == "TOTAL" else [r for r in rows if r["tipo"] == tipo]
        ss, ss_e = ci95([r["safe_success"] for r in g])
        co, co_e = ci95([r["collision"] for r in g])
        print(f"  {tipo:8s} {len(g):4d}  {100 * ss:6.1f} ± {100 * ss_e:4.1f}%  "
              f"{100 * co:6.1f} ± {100 * co_e:4.1f}%  "
              f"{100 * np.mean([r['deadlock'] for r in g]):7.1f}%  "
              f"{100 * np.mean([r['interv_rate'] for r in g]):5.1f}%  "
              f"{100 * np.mean([r['min_dist'] for r in g]):6.1f}cm")


def parse_params(items):
    """['d0=0.04', 'factor=1e-4'] -> {'d0': 0.04, 'factor': 0.0001}"""
    params = {}
    for item in items:
        key, value = item.split("=", 1)
        params[key] = float(value)
    return params


def main():
    args = parse_args()
    params = parse_params(args.params)
    params_str = " ".join(args.params)                       
    name = "_".join([args.layer, *args.params])              # nombre de los archivos de salida

    data = json.loads((ROOT / args.scenarios).read_text())
    scenarios = data["scenarios"]
    if data.get("model") != args.model:
        print(f"AVISO: los escenarios se generaron con {data.get('model')}, evalúas {args.model}")
    if args.types:
        scenarios = [s for s in scenarios if s["tipo"] in args.types]
    if args.limit:
        scenarios = scenarios[:args.limit]

    env = ArmEnv(render_mode="rgb_array", render_size=(240, 320))
    vecnorm = VecNormalize.load(str(ROOT / args.stats), DummyVecEnv([lambda: ArmEnv()]))
    vecnorm.training = False
    model = PPO.load(str(ROOT / args.model))
    layer = LAYERS[args.layer](**params)   

    rows, frames = [], []
    for i, scenario in enumerate(scenarios):
        recording = i < args.record
        label = f"{name} | {scenario['tipo']} | escenario {scenario['id']}"
        row = run_episode(env, model, vecnorm, layer, scenario,
                          frames if recording else None, label, args.camera)
        rows.append({"layer": args.layer, "params": params_str, **row})

    out = ROOT / args.out.format(name=name, layer=args.layer)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    summarize(rows, name)
    print(f"  CSV: {out}")
    if frames:
        gif = ROOT / "media" / f"eval_{name}.gif"
        imageio.mimsave(gif, frames, fps=25, loop=0)
        print(f"  GIF: {len(frames)} fotogramas -> {gif}")
    env.close()


if __name__ == "__main__":
    main()
