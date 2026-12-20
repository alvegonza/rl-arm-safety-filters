"""Figuras y tablas del informe a partir de los CSV de results/.

Uso:
    python scripts/report_figures.py

Genera en report/:
  fig_resultados.png          reparto de resultados por capa y tipo de escenario
  fig_barrido_potential.png   barrido de campos de potencial (bloquea)
  fig_barrido_subsumption.png barrido de subsunción (bloquea)
  tabla_comparativa.json      números de la tabla comparativa (los usa el .docx)
"""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = ROOT / "report"

# paleta categórica (orden fijo) y tintas de texto
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"

VARIANTS = [   # (etiqueta, archivo)
    ("Sin capa", "none.csv"),
    ("Potencial (base)", "potential_base.csv"),
    ("Subsunción (base)", "subsumption_base.csv"),
    ("Potencial (ajustada)", "potential_d0=0.04_factor=1e-4.csv"),
    ("Subsunción (ajustada)", "subsumption_d_on=0.03_d_off=0.07_d0=0.12.csv"),
]
OUTCOMES = ["Éxito seguro", "Choque", "Bloqueo (deadlock)", "No llega (sin bloqueo)"]


def load(name):
    with open(RES / name, newline="") as f:
        return list(csv.DictReader(f))


def outcome(r):
    """Resultado exclusivo de un episodio: el choque manda sobre todo lo demás."""
    if r["collision"] == "1":
        return 1
    if r["safe_success"] == "1":
        return 0
    if r["deadlock"] == "1":
        return 2
    return 3


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.yaxis.label.set_color(INK2)
    ax.xaxis.label.set_color(INK2)


def fig_resultados(data):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    labels = [v[0] for v in VARIANTS]
    for ax, tipo in zip(axes, ["bloquea", "roza"]):
        left = np.zeros(len(VARIANTS))
        for k, name in enumerate(OUTCOMES):
            vals = []
            for _, rows in data:
                g = [r for r in rows if r["tipo"] == tipo]
                vals.append(100 * np.mean([outcome(r) == k for r in g]))
            vals = np.array(vals)
            ax.barh(range(len(VARIANTS)), vals, left=left, color=C[k], height=0.62,
                    edgecolor="white", linewidth=2, label=name)
            for i, v in enumerate(vals):
                if v >= 9:
                    ax.text(left[i] + v / 2, i, f"{v:.0f}", ha="center", va="center",
                            fontsize=8, color="white" if k != 3 else INK)
            left += vals
        ax.set_yticks(range(len(VARIANTS)), labels)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("% de episodios")
        ax.set_title(f"Escenarios «{tipo}» (n = 100)", fontsize=10, color=INK, loc="left")
        style(ax)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", ncol=4, frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(OUT / "fig_resultados.png", dpi=200)
    plt.close(fig)


def fig_barrido(name, xkey, series_key, series_fmt, xlabel, title):
    rows = load(f"sweep_{name}.csv")
    for r in rows:   # histéresis = d_off - d_on (subsunción)
        if "d_on" in r:
            r["gap"] = str(round(float(r["d_off"]) - float(r["d_on"]), 3))
    series = sorted({r[series_key] for r in rows}, key=float)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, (col, ylabel) in zip(axes, [("safe_bloquea", "Éxito seguro en «bloquea» (%)"),
                                         ("coll_bloquea", "Choques en «bloquea» (%)")]):
        for i, s in enumerate(series):
            g = sorted([r for r in rows if r[series_key] == s], key=lambda r: float(r[xkey]))
            x = [100 * float(r[xkey]) for r in g]
            y = [100 * float(r[col]) for r in g]
            ax.plot(x, y, color=C[i], lw=2, marker="o", ms=6, label=series_fmt(s),
                    markeredgecolor="white", markeredgewidth=1.5)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_ylim(-3, 103)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        style(ax)
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle(title, fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / f"fig_barrido_{name}.png", dpi=200)
    plt.close(fig)


def fig_arquitectura():
    """Esquema del bucle de control: política -> capa reactiva -> entorno."""
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig, ax = plt.subplots(figsize=(10, 3.3))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.3)
    ax.axis("off")

    boxes = {   # nombre: (x centro, título, subtítulo, color)
        "pol": (1.6, "Política PPO", "capa deliberativa", C[0]),
        "cap": (5.0, "Capa reactiva", "potencial / subsunción", C[1]),
        "env": (8.4, "Entorno MuJoCo", "brazo + obstáculo", "#6b6b6b"),
    }
    y, w, h = 1.65, 2.0, 1.0
    for x, title, sub, color in boxes.values():
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    facecolor=color, edgecolor="none", alpha=0.14))
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    facecolor="none", edgecolor=color, lw=2))
        ax.text(x, y + 0.13, title, ha="center", va="center", fontsize=12, weight="bold", color=INK)
        ax.text(x, y - 0.22, sub, ha="center", va="center", fontsize=9.5, color=INK2)

    def arrow(p, q, rad=0.0, color=INK):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=16, lw=1.8, color=color,
                                     connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=2))

    # a_rl y a_safe (horizontal)
    arrow((1.6 + w / 2, y), (5.0 - w / 2, y))
    ax.text(3.3, y + 0.14, "a_rl", ha="center", fontsize=11, style="italic", color=INK)
    ax.text(3.3, y - 0.26, "acción propuesta", ha="center", fontsize=8.5, color=INK2)
    arrow((5.0 + w / 2, y), (8.4 - w / 2, y))
    ax.text(6.7, y + 0.14, "a_safe", ha="center", fontsize=11, style="italic", color=INK)
    ax.text(6.7, y - 0.26, "acción ejecutada", ha="center", fontsize=8.5, color=INK2)

    # observación: del entorno a la política, por arriba
    top = y + h / 2
    ax.plot([8.4, 8.4, 1.6], [top, 3.0, 3.0], color=INK2, lw=1.8)
    arrow((1.6, 3.0), (1.6, top), color=INK2)
    ax.text(5.0, 3.08, "observación normalizada (ángulos, velocidades, punta, objetivo) · no incluye el obstáculo",
            ha="center", va="bottom", fontsize=9, color=INK2)

    # estado real: del entorno a la capa, por abajo
    bot = y - h / 2
    ax.plot([8.4, 8.4, 5.0], [bot, 0.35, 0.35], color=C[1], lw=1.8)
    arrow((5.0, 0.35), (5.0, bot), color=C[1])
    ax.text(6.7, 0.42, "estado real: distancias brazo–obstáculo", ha="center", va="bottom", fontsize=9, color=INK)

    fig.tight_layout(pad=0.2)
    fig.savefig(OUT / "fig_arquitectura.png", dpi=200)
    plt.close(fig)


def ci(v):
    v = np.asarray(v, dtype=float)
    p = v.mean()
    return 100 * p, 100 * 1.96 * np.sqrt(p * (1 - p) / len(v))


def tabla(data):
    out = []
    for label, rows in data:
        for tipo in ["bloquea", "roza", "libre"]:
            g = [r for r in rows if r["tipo"] == tipo]
            ss, ss_e = ci([int(r["safe_success"]) for r in g])
            co, co_e = ci([int(r["collision"]) for r in g])
            out.append({
                "capa": label, "tipo": tipo,
                "safe": f"{ss:.0f} ± {ss_e:.0f}", "choque": f"{co:.0f} ± {co_e:.0f}",
                "deadlock": f"{100 * np.mean([int(r['deadlock']) for r in g]):.0f}",
                "interv": f"{100 * np.mean([float(r['interv_rate']) for r in g]):.0f}",
                "steps": f"{np.mean([int(r['steps']) for r in g]):.0f}",
                "min_dist": f"{100 * np.mean([float(r['min_dist']) for r in g]):.1f}" if tipo != "libre" else "—",
            })
    (OUT / "tabla_comparativa.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


def main():
    OUT.mkdir(exist_ok=True)
    data = [(label, load(f)) for label, f in VARIANTS]
    fig_resultados(data)
    fig_barrido("potential", "d0", "factor", lambda s: f"η = {float(s):.0e}",
                "Radio de influencia d₀ (cm)", "Campos de potencial: barrido de d₀ y η (20 escenarios «bloquea»)")
    fig_barrido("subsumption", "d_on", "gap",
                lambda s: f"histéresis d_off − d_on = {100 * float(s):.0f} cm",
                "Umbral de entrada d_on (cm)", "Subsunción: barrido de d_on (20 escenarios «bloquea»)")
    tabla(data)
    fig_arquitectura()
    print("ok ->", OUT)


if __name__ == "__main__":
    main()
