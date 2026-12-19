"""Diagnostic : regle priority + bruit selon ACTION_SCALE. Aucun entrainement ; sorties dans ce dossier."""
import sys
from pathlib import Path
import numpy as np
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[2] / "python"))
import evaluate_randomized as ev
_make = ev.make_ns3_env
ev.make_ns3_env = lambda **k: _make(output_dir=str(OUT), **k)
for scale in (2.3, 5.0, 8.0):
    ev.ACTION_SCALE = scale  # lu par play() a chaque appel
    for std, seeds in ((0.0, (0,)), (0.37, (0, 1))):
        for a in (0.0, 0.25, 0.5, 1.0):
            if std == 0.0 and a not in (0.0, 0.5):
                continue
            for seed in seeds:
                rng = np.random.default_rng(seed)
                pol = lambda obs, raw: np.clip(np.where(raw[:, 1] > 50, a, -a) + std * rng.standard_normal(5), -1, 1).astype(np.float32)
                r, g = ev.play(pol, 27, 7990, "scale_test")
                print(f"SCALE scale={scale} std={std} a={a} noise_seed={seed} mean_reward={r:.6f} favours={g:.3f}", flush=True)
print("SCALE DONE")
