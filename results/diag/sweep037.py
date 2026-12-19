"""Diagnostic : recompense de la regle "priority" selon son amplitude a, sans et avec bruit gaussien. Aucun entrainement."""
import sys
from pathlib import Path
import numpy as np
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent.parent / "python"))
from evaluate_randomized import play
import evaluate_randomized as ev
_make = ev.make_ns3_env
ev.make_ns3_env = lambda **k: _make(output_dir=str(OUT), **k)
for seed in (0, 1, 2):
    std = 0.37
    for a in (0.0, 0.1, 0.25, 0.5, 0.75, 1.0):
        rng = np.random.default_rng(seed)
        pol = lambda obs, raw: np.clip(np.where(raw[:, 1] > 50, a, -a) + std * rng.standard_normal(5), -1, 1).astype(np.float32)
        r, g = play(pol, 27, 7990, "diag_sweep037")
        print(f"SWEEP noise_seed={seed} std={std} a={a} mean_reward={r:.6f} favours={g:.3f}", flush=True)
print("SWEEP DONE")
