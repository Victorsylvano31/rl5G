"""Courbes de recompense, lues dans les fichiers de resultats (aucune valeur saisie a la main)."""
import csv
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).resolve().parent
RES = OUT.parent
COL = ["#257de0", "#f47230", "#00b894"]
STY = ["-", "--", "-."]
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": .8, "axes.axisbelow": True})

# 1. Recompense d'entrainement, graines 3001-3003
W = 4000
seeds = (3001, 3002, 3003)
raw = [np.load(RES / "ppo_checkpoints" / f"rewards_seed{s}.npy") for s in seeds]
sm = np.array([np.convolve(r, np.ones(W) / W, "valid") for r in raw])
x = np.arange(W, raw[0].size + 1) / 1000
fig, ax = plt.subplots(figsize=(9, 5))
ax.fill_between(x[::100], sm.min(0)[::100], sm.max(0)[::100], color="#d9d9d9", lw=0, label="Bande min/max entre graines")
for s, y, c, l in zip(seeds, sm, COL, STY):
    ax.plot(x[::100], y[::100], color=c, ls=l, lw=2, label=f"Graine {s}")
ax.set(xlabel="Pas d'entraînement (milliers)", ylabel="Récompense par pas", xlim=(0, 300))
ax.set_title(f"PPO, affectation fixe : récompense d'entraînement\n(moyenne glissante sur {W} pas)", loc="left", fontsize=12)
ax.legend(frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(OUT / "reward_seeds_3001-3003.png", dpi=200)

# 2. Recompense d'evaluation, graines 5001-5003
def ref(name, configs):
    rows = {r["two_flow_ues"]: float(r["mean_reward"]) for r in csv.DictReader(open(RES / f"randomized_{name}.csv"))}
    return np.mean([rows[c] for c in configs])
fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), sharey=True)
for ax, s, c in zip(axes, (5001, 5002, 5003), COL):
    d = defaultdict(dict)
    for r in csv.DictReader(open(RES / f"ppo_randomized_5ue_seed{s}_eval.csv")):
        d[int(r["timesteps"])][r["two_flow_ues"]] = float(r["mean_reward"])
    t = sorted(d); v = np.array([list(d[k].values()) for k in t]); xs = np.array(t) / 1000
    print(s, [(k, round(float(m), 6)) for k, m in zip(t, v.mean(1))])
    ax.fill_between(xs, v.min(1), v.max(1), color=c, alpha=.2, lw=0, label="Min/max des 3 affectations")
    ax.plot(xs, v.mean(1), color=c, lw=2, marker="o", ms=5, label="Moyenne des 3 affectations")
    cf = list(d[t[0]])
    ax.axhline(ref("priority", cf), color=INK, lw=1.2, ls="--", label="Référence « priority »")
    ax.axhline(ref("equal", cf), color=INK2, lw=1.2, ls=":", label="Référence « equal »")
    ax.set_title(f"Graine {s}" + ("" if t[-1] == 300000 else f" (interrompue, dernier point {t[-1]//1000}k)"), loc="left", fontsize=11)
    ax.set(xlabel="Pas d'entraînement (milliers)", xlim=(0, 305))
axes[0].set_ylabel("Récompense moyenne d'évaluation")
h, l = axes[0].get_legend_handles_labels()
for i in (0, 1):
    h[i] = plt.Rectangle((0, 0), 1, 1, color="#cccccc") if i == 0 else plt.Line2D([], [], color=INK2, lw=2, marker="o", ms=5)
fig.legend(h, l, loc="lower center", ncol=4, frameon=False)
fig.suptitle("PPO, affectation aléatoire (5 UE) : récompense d'évaluation", x=.01, ha="left", fontsize=13)
fig.tight_layout(rect=(0, .07, 1, 1)); fig.savefig(OUT / "reward_seeds_5001-5003.png", dpi=200)

for s, r in zip(seeds, raw):
    print(s, r.shape, "moyennes par tranche de 50k:", r.reshape(6, -1).mean(1).round(4))
