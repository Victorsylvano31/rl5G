#!/usr/bin/env python3
"""PPO high/low (MultiBinary) warm-started by imitation of the "priority" rule, then fine-tuned with PPO.

1. Supervised pre-training: label = 1 (high) for a UE whose priority column is > 50 (1-flow UE), else 0,
   exactly the "priority" baseline of evaluate_randomized.py. Observations come from results/diag/obs_*.npz;
   each one is also replayed with the priority column of the 10 assignments, so the rule cannot rely on position.
   The value head is fitted to 1.7426, the measured mean reward of "priority".
2. Evaluation at timestep 0 (the imitated policy alone), then PPO fine-tuning with the given gamma.
  --seed N --port P --gamma G [--steps 100000] [--n-steps 2000] [--lr 1e-4]
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from evaluate_randomized import ASSIGNMENTS
from ns3_gymnasium_wrapper import make_ns3_env
from train_ppo_binary import EvalLogger, make_train_env
from train_ppo_saturation import EVAL_PORT_OFFSET, RESULTS, SAVE_EVERY, RewardLogger, save_curve

PRIORITY_REWARD = 1.7426  # mean reward of "priority" on the 10 assignments (results already measured)


def imitation_data(diag):
    xs, ys = [], []
    for f in sorted(glob.glob(str(diag / "obs_*.npz"))):
        d = np.load(f)
        norm, raw = d["norm"].astype(np.float32), d["raw"]
        known = raw[:, :, 1] > 0
        xs.append(norm)
        ys.append((raw[:, :, 1] > 50).astype(np.float32))
        for two in ASSIGNMENTS.values():  # same observations, priority column of another assignment
            x = norm.copy()
            prio = np.array([0.25 if k + 1 in two else 0.68 for k in range(5)], np.float32)
            x[:, :, 1] = np.where(known, prio, 0.0)
            xs.append(x)
            ys.append(np.where(known, (prio > 0.5)[None, :], False).astype(np.float32))
    return np.concatenate(xs), np.concatenate(ys)


def pretrain(model, x, y, epochs, seed):
    policy = model.policy
    gen = torch.Generator().manual_seed(seed)
    X, Y = torch.as_tensor(x), torch.as_tensor(y)
    opt = torch.optim.Adam(policy.parameters(), lr=1e-3)
    for epoch in range(epochs):
        for idx in torch.randperm(len(X), generator=gen).split(256):
            dist = policy.get_distribution(X[idx])
            loss = -dist.log_prob(Y[idx]).mean() + 0.5 * ((policy.predict_values(X[idx]).squeeze(-1) - PRIORITY_REWARD) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        pred = (policy.get_distribution(X).distribution.probs > 0.5).float()
        value = policy.predict_values(X).mean().item()
    print(f"BC loss={loss.item():.4f} ue_accuracy={(pred == Y).float().mean().item():.4f} "
          f"all5_accuracy={(pred == Y).all(1).float().mean().item():.4f} value_mean={value:.4f} n={len(X)}", flush=True)


def main(results=RESULTS, make=make_ns3_env, stop_after=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--port", type=int, required=True, help="Gym port; port + 100 is used for the evaluations")
    parser.add_argument("--gamma", type=float, required=True)
    parser.add_argument("--tag", default="ppo_binary_bc_5ue")
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--n-steps", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--bc-epochs", type=int, default=20)
    parser.add_argument("--diag", default=str(RESULTS / "diag"))
    args = parser.parse_args()
    name = f"{args.tag}_seed{args.seed}"
    checkpoints = results / "ppo_checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    eval_path = results / f"{name}_eval.csv"
    for p in (eval_path, results / f"{name}_model.zip", results / f"{name}_bc_model.zip", checkpoints / f"rewards_{name}.npy"):
        if p.exists():
            parser.error(f"{p} exists")
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    env = Monitor(make_train_env(args.seed, args.port, name, make))
    model = PPO("MlpPolicy", env, n_steps=args.n_steps, batch_size=100, gamma=args.gamma,
                learning_rate=args.lr, seed=args.seed, device="cpu", verbose=1)
    pretrain(model, *imitation_data(Path(args.diag)), args.bc_epochs, args.seed)
    model.save(results / f"{name}_bc_model.zip")
    evaluator = EvalLogger(eval_path, args.port + EVAL_PORT_OFFSET, f"{name}_eval")
    evaluator.init_callback(model)
    evaluator.num_timesteps = 0
    evaluator._on_step()  # timestep 0 = imitated policy before any PPO update
    logger = RewardLogger(checkpoints / f"rewards_{name}.npy")
    callbacks = [logger, CheckpointCallback(SAVE_EVERY, str(checkpoints), name_prefix=name), evaluator]
    if stop_after:
        callbacks.append(stop_after)
    try:
        model.learn(total_timesteps=args.steps, callback=callbacks)
        model.save(results / f"{name}_model.zip")
        save_curve(logger.rewards, results / f"{name}.png", args.seed)
    finally:
        env.close()


if __name__ == "__main__":
    main()
