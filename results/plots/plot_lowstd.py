"""Resume et courbes des essais a bruit reduit (6001, 7001-7003). Valeurs lues dans les fichiers de resultats."""
import csv, re
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
OUT = Path(__file__).resolve().parent; RES = OUT.parent; LOGS = RES.parent.parent / "logs"
RUNS = [("6001", "ppo_lowstd_5ue_seed6001"), ("7001 (n_steps 8000)", "ppo_lowstd600k_ns8000_5ue_seed7001"),
        ("7002 (n_steps 8000)", "ppo_lowstd600k_ns8000_5ue_seed7002"), ("7003 (n_steps 20000)", "ppo_lowstd600k_ns20000_5ue_seed7003")]
COL = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]; STY = ["-", "--", "-.", ":"]
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True})
def rows(p): return list(csv.DictReader(open(p)))
ref = {k: {r["two_flow_ues"]: r for r in rows(RES / f"randomized_{k}.csv")} for k in ("equal", "priority")}
print("FINAL (10 affectations, ligne mean)")
for k in ("equal", "priority"): print(" ", k, {c: round(float(v), 4) for c, v in ref[k]["mean"].items() if c != "two_flow_ues"})
for lab, n in RUNS:
    f = {r["two_flow_ues"]: r for r in rows(RES / f"randomized_{n}_model.csv")}
    print(" ", lab, {c: round(float(v), 4) for c, v in f["mean"].items() if c != "two_flow_ues"})
    print("    par affectation:", {u: round(float(r["mean_reward"]), 4) for u, r in f.items() if u != "mean"})
print("EVAL tous les 20k (1-2 / 1-4 / 3-5, puis favours)")
ev = {}
for lab, n in RUNS:
    d = defaultdict(dict)
    for r in rows(RES / f"{n}_eval.csv"): d[int(r["timesteps"])][r["two_flow_ues"]] = (float(r["mean_reward"]), float(r["favours_one_flow_ues"]))
    ev[lab] = d
    for t in sorted(d):
        if t % 100000 == 0 or t == 20000 or t == max(d): print(f"  {lab} {t}: " + " / ".join(f"{d[t][u][0]:.6f}" for u in ("1-2", "1-4", "3-5")) + "   favours " + " / ".join(f"{d[t][u][1]:.3f}" for u in ("1-2", "1-4", "3-5")))
print("TRAIN recompense moyenne par tranche de 100k (20k pour 6001)")
tr = {}
for lab, n in RUNS:
    r = np.load(RES / "ppo_checkpoints" / f"rewards_{n}.npy"); tr[lab] = r; k = 20000 if len(r) <= 100000 else 100000
    print(f"  {lab} n={len(r)} nan={int(np.isnan(r).sum())}:", r[: len(r) // k * k].reshape(-1, k).mean(1).round(4).tolist())
print("STD / entropy_loss (min, max, premier, dernier)")
std = {}
for lab, n in RUNS:
    txt = open(LOGS / f"{n}.log").read()
    s = [float(x) for x in re.findall(r"\|\s+std\s+\|\s+([\d.]+)", txt)]; e = [float(x) for x in re.findall(r"\|\s+entropy_loss\s+\|\s+(-?[\d.]+)", txt)]
    t = [int(x) for x in re.findall(r"\|\s+total_timesteps\s+\|\s+(\d+)", txt)]; std[lab] = (t[-len(s):], s)
    print(f"  {lab} std n={len(s)} first={s[0]} min={min(s)} max={max(s)} last={s[-1]} | entropy_loss first={e[0]} min={min(e)} max={max(e)} last={e[-1]}")
# Figure 1 : evaluation
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [3, 2]})
ax = axes[0]
for (lab, _), c, l in zip(RUNS, COL, STY):
    d = ev[lab]; t = sorted(d); v = np.array([[d[k][u][0] for u in ("1-2", "1-4", "3-5")] for k in t])
    ax.plot(np.array(t) / 1000, v.mean(1), color=c, ls=l, lw=2, marker="o", ms=4, label=f"Graine {lab}")
pr = np.mean([float(ref["priority"][u]["mean_reward"]) for u in ("1-2", "1-4", "3-5")]); eq = np.mean([float(ref["equal"][u]["mean_reward"]) for u in ("1-2", "1-4", "3-5")])
ax.axhline(pr, color=INK, ls="--", lw=1.2, label="Référence « priority »"); ax.axhline(eq, color=INK2, ls=":", lw=1.2, label="Référence « equal »")
ax.set(xlabel="Pas d'entraînement (milliers)", ylabel="Récompense moyenne d'évaluation\n(moyenne des affectations 1-2, 1-4, 3-5)", xlim=(0, 610))
ax.set_title("Évaluation tous les 20 000 pas", loc="left", fontsize=11); ax.legend(frameon=False, fontsize=9, loc="center right")
ax = axes[1]
for (lab, _), c, l in zip(RUNS, COL, STY):
    t, s = std[lab]; ax.plot(np.array(t) / 1000, s, color=c, ls=l, lw=2, label=f"Graine {lab}")
ax.axhline(1.0, color=INK2, ls=":", lw=1.2, label="Bruit par défaut (1,0)")
ax.set(xlabel="Pas d'entraînement (milliers)", ylabel="Écart-type du bruit (std)", ylim=(0, 1.1), xlim=(0, 610))
ax.set_title("Bruit d'exploration", loc="left", fontsize=11); ax.legend(frameon=False, fontsize=9)
fig.suptitle("PPO, affectation aléatoire, bruit initial réduit (log_std_init = -1)", x=.01, ha="left", fontsize=13)
fig.tight_layout(); fig.savefig(OUT / "reward_lowstd_eval_std.png", dpi=200)
# Figure 2 : recompense d'entrainement, moyenne par bloc de 20 000 pas
fig, ax = plt.subplots(figsize=(9, 4.8)); B = 20000
for (lab, _), c, l in zip(RUNS, COL, STY):
    r = tr[lab]; y = r[: len(r) // B * B].reshape(-1, B).mean(1); x = (np.arange(len(y)) + 1) * B / 1000
    ax.plot(x, y, color=c, ls=l, lw=2, marker="o", ms=4, label=f"Graine {lab}")
ax.set(xlabel="Pas d'entraînement (milliers)", ylabel="Récompense par pas", xlim=(0, 610))
ax.set_title("Récompense d'entraînement (moyenne par bloc de 20 000 pas)", loc="left", fontsize=12); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(OUT / "reward_lowstd_train.png", dpi=200)
print("PNG", sorted(p.name for p in OUT.glob("reward_lowstd*.png")))
