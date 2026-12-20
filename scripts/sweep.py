"""Barrido de parámetros de una capa reactiva 
Prueba cada combinación de la rejilla sobre los N primeros escenarios 'bloquea' y
los N primeros 'roza' del JSON (siempre los mismos) y guarda una fila por
combinación en results/sweep_{layer}.csv. 

"""

import argparse
import csv
import itertools
import json
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from env import ArmEnv
from layers import LAYERS
from collision_eval import run_episode
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize


ROOT = Path(__file__).resolve().parent.parent
TYPES = ("bloquea", "roza")


def potential_grid():
    for d0, factor in itertools.product([0.04, 0.06, 0.08, 0.10], [1e-5, 3e-5, 1e-4]):
        yield {"d0": d0, "factor": factor}


def subsumption_grid():
    # d_off > d_on (histéresis) y d0 por encima de d_off (si no, la repulsión es 0 en modo SEGURO)
    for d_on, gap in itertools.product([0.02, 0.03, 0.05, 0.08], [0.02, 0.04]):
        d_off = d_on + gap
        yield {"d_on": d_on, "d_off": round(d_off, 3), "d0": round(d_off + 0.05, 3)}


GRIDS = {"potential": potential_grid, "subsumption": subsumption_grid}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--layer", required=True, choices=sorted(GRIDS))
    p.add_argument("--n", type=int, default=20, help="escenarios de cada tipo por combinación")
    p.add_argument("--scenarios", default="scenarios/scenarios.json")
    p.add_argument("--model", default="models/ppo_reach_s0.zip")
    p.add_argument("--stats", default="models/vecnormalize_reach_s0.pkl")
    return p.parse_args()


def main():
    args = parse_args()

    all_scenarios = json.loads((ROOT / args.scenarios).read_text())["scenarios"]
    scenarios = []
    for t in TYPES:
        scenarios += [s for s in all_scenarios if s["tipo"] == t][:args.n]

    env = ArmEnv()
    vecnorm = VecNormalize.load(str(ROOT / args.stats), DummyVecEnv([lambda: ArmEnv()]))
    vecnorm.training = False
    model = PPO.load(str(ROOT / args.model))

    grid = list(GRIDS[args.layer]())
    param_names = list(grid[0])
    results = []
    for i, params in enumerate(grid):
        t0 = time.perf_counter()
        layer = LAYERS[args.layer](**params)
        rows = [run_episode(env, model, vecnorm, layer, s) for s in scenarios]

        res = dict(params)
        for t in TYPES:
            g = [r for r in rows if r["tipo"] == t]
            res[f"safe_{t}"] = round(float(np.mean([r["safe_success"] for r in g])), 3)
            res[f"coll_{t}"] = round(float(np.mean([r["collision"] for r in g])), 3)
            res[f"dead_{t}"] = round(float(np.mean([r["deadlock"] for r in g])), 3)
        results.append(res)

        shown = "  ".join(f"{k}={v}" for k, v in params.items())
        print(f"[{i + 1:2d}/{len(grid)}] {shown:42s} "
              f"safe bloquea {100 * res['safe_bloquea']:5.1f}%  roza {100 * res['safe_roza']:5.1f}%  "
              f"choques bloquea {100 * res['coll_bloquea']:5.1f}%  ({time.perf_counter() - t0:.0f} s)")

    out = ROOT / "results" / f"sweep_{args.layer}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    # mejores primero: más éxito seguro en bloquea, y a igualdad, en roza
    best = sorted(results, key=lambda r: (r["safe_bloquea"], r["safe_roza"]), reverse=True)[:5]
    print(f"\nmejores combinaciones ({args.n} escenarios de cada tipo):")
    for r in best:
        shown = "  ".join(f"{k}={r[k]}" for k in param_names)
        print(f"  {shown:42s} safe bloquea {100 * r['safe_bloquea']:5.1f}%  roza {100 * r['safe_roza']:5.1f}%  "
              f"choques {100 * r['coll_bloquea']:5.1f}%  deadlock {100 * r['dead_bloquea']:5.1f}%")
    print(f"CSV: {out}")
    env.close()


if __name__ == "__main__":
    main()
