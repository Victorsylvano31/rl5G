"""Etape 1 : regle priority + bruit gaussien (scale x std x amplitude), et version fort/faible avec basculements. Aucun entrainement."""
import sys
from pathlib import Path
import numpy as np
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[2] / "python"))
import evaluate_randomized as ev
_make = ev.make_ns3_env
ev.make_ns3_env = lambda **k: _make(output_dir=str(OUT), **k)
def run(lab, pol, scale):
    ev.ACTION_SCALE = scale
    for sim in (27, 51):  # UE a 2 flux : 1-2, puis 3-5
        r, g = ev.play(pol, sim, 7991, "step1")
        print(f"STEP1 {lab} scale={scale} assign={'-'.join(map(str, ev.ASSIGNMENTS[sim]))} mean_reward={r:.6f} favours={g:.3f}", flush=True)
rng = np.random.default_rng(0)
run("equal", lambda o, raw: np.zeros(5, np.float32), 2.3)
for scale in (2.3, 5.0):
    for std in (0.14, 0.37):
        for a in (0.5, 1.0):
            run(f"gauss std={std} a={a}", lambda o, raw, a=a, std=std: np.clip(np.where(raw[:, 1] > 50, a, -a) + std * rng.standard_normal(5), -1, 1).astype(np.float32), scale)
# Fort/faible : action +-1 avec scale 2.3, rapport exp(4.6) ~ 100 ; chaque UE bascule avec la probabilite p a chaque pas
for p in (0.02, 0.05):
    run(f"fort/faible flip={p}", lambda o, raw, p=p: np.where((raw[:, 1] > 50) ^ (rng.random(5) < p), 1.0, -1.0).astype(np.float32), 2.3)
print("STEP1 DONE")
