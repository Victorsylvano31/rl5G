"""Diagnostic : chemin de equal vers priority, un UE a la fois, action fort/faible (+-1, ACTION_SCALE 2.3). Aucun entrainement."""
import sys
from pathlib import Path
import numpy as np
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[2] / "python"))
import evaluate_randomized as ev
_make = ev.make_ns3_env
ev.make_ns3_env = lambda **k: _make(output_dir=str(OUT), **k)
for sim in (27, 51):
    two = ev.ASSIGNMENTS[sim]; one = [k for k in range(1, 6) if k not in two]
    cases = [("A", 0, [-1] * 5)]
    for n in (1, 2, 3):  # A : depart tous faibles, n UE a 1 flux passent en fort
        a = [-1] * 5
        for k in one[:n]: a[k - 1] = 1
        cases.append(("A", n, a))
    for n in (1, 2):  # B : depart tous forts, n UE a 2 flux passent en faible
        a = [1] * 5
        for k in two[:n]: a[k - 1] = -1
        cases.append(("B", n, a))
    for path, n, a in cases:
        act = np.array(a, np.float32)
        r, g = ev.play(lambda o, raw: act, sim, 7990, "local_optimum")
        print(f"LO assign={'-'.join(map(str, two))} chemin={path} bascules={n} action={a} mean_reward={r:.6f}", flush=True)
print("LO DONE")
