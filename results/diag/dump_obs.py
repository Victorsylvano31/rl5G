"""Diagnostic : observations reelles pour deux affectations. Aucun entrainement ; ecrit seulement dans results/diag."""
import sys
from pathlib import Path
import numpy as np
import torch
OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent.parent / "python"))
from stable_baselines3 import PPO
from evaluate_randomized import ASSIGNMENTS
from ns3_gymnasium_wrapper import Ns3GymnasiumWrapper, make_ns3_env
from train_ppo_saturation import ACTION_SCALE, OBS_HIGH, RESULTS

torch.set_num_threads(1)
np.set_printoptions(precision=4, suppress=True, linewidth=150)
models = {s: PPO.load(RESULTS / f"ppo_randomized_5ue_seed{s}_model.zip", device="cpu") for s in (5002, 5003)}
policies = {"equal": lambda o: np.zeros(5, np.float32)}
policies.update({f"ppo{s}": (lambda o, m=m: m.predict(o, deterministic=True)[0]) for s, m in models.items()})
COLS = ("rnti", "priority", "holDelay", "avgTput")

def det(m, o):
    with torch.no_grad():
        return m.policy.get_distribution(torch.as_tensor(o)).distribution.mean.numpy()

print("policy net:", models[5002].policy)
for pname, pol in policies.items():
    for seed in (27, 51):
        env = Ns3GymnasiumWrapper(
            lambda: make_ns3_env(scenario=0, seed=seed, tag=f"diag_{pname}_{seed}", output_dir=str(OUT), port=7990, shuffle_flows=True),
            obs_high=OBS_HIGH, action_scale=ACTION_SCALE)
        R, N, A, W = [], [], [], []
        try:
            o, info = env.reset(); done = False
            while not done:
                a = pol(o); R.append(info["raw_obs"].copy()); N.append(o.copy()); A.append(a)
                o, r, _, done, info = env.step(a); W.append(r)
        finally:
            env.close()
        R, N, A, W = map(np.array, (R, N, A, W))
        np.savez_compressed(OUT / f"obs_{pname}_{seed}.npz", raw=R, norm=N, action=A, reward=W)
        print(f"\nDIAG {pname} seed={seed} two_flow_ues={ASSIGNMENTS[seed]} steps={len(R)} mean_reward={W.mean():.6f}")
        act = (R[:, :, 1] > 0).all(1); print("steps with all 5 UEs active:", int(act.sum()), "first:", int(np.argmax(act)))
        for u in range(5):
            print(f" row{u} priority values/counts:", dict(zip(*[x.tolist() for x in np.unique(R[:, u, 1], return_counts=True)])))
        print(" raw at step 500:\n", R[500], "\n normalized at step 500:\n", N[500])
        for c in range(4):
            x = N[act][:, :, c]; print(f" norm {COLS[c]:9s} mean per row {x.mean(0)}  std per row {x.std(0)}  clipped>=1: {(x >= 1).mean():.3f}")
        print(" mean action per row", A[act].mean(0))
        # Contrefactuel : seule la colonne priorite est changee, pour les 10 affectations
        for s, m in models.items():
            X = N[act][::10]; res = []
            for ues in ASSIGNMENTS.values():
                Y = X.copy(); Y[:, :, 1] = 0.68
                for k in ues: Y[:, k - 1, 1] = 0.25
                res.append(det(m, Y).mean(0))
            res = np.array(res); is2 = np.array([[k + 1 in u for k in range(5)] for u in ASSIGNMENTS.values()])
            print(f" counterfactual ppo{s}: mean action | 1 flow {[round(float(res[~is2[:, k], k].mean()), 3) for k in range(5)]} | 2 flows {[round(float(res[is2[:, k], k].mean()), 3) for k in range(5)]}")
        sys.stdout.flush()
for n in ("seed3001", "seed3002", "seed3003", "ppo_randomized_5ue_seed5001", "ppo_randomized_5ue_seed5002", "ppo_randomized_5ue_seed5003"):
    r = np.load(RESULTS / "ppo_checkpoints" / f"rewards_{n}.npy"); k = len(r) // 20000
    print("TRAIN", n, r.shape, "mean per 20k:", r[:k * 20000].reshape(k, -1).mean(1))
print("DIAG DONE")
