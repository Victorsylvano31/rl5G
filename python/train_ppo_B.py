#!/usr/bin/env python3
"""Scenario B: PPO high/low (MultiBinary) warm-started by imitation of a teacher rule, then PPO
(copy of train_ppo_binary_bc.py, adapted; the original stays unchanged).

1. Imitation data: the teacher plays --bc-episodes episodes of scenario B (training seeds, not the
   evaluation seeds); each observation is labelled with the teacher's high/low choice. The value head
   is fitted to the teacher's mean reward B on these episodes.
2. Evaluation at timestep 0 (imitated policy alone) on 3 evaluation episodes (flowSeeds 27, 1, 51,
   simSeed 101), then every 20,000 steps, then PPO with gamma 0.5, lr 1e-4, n_steps 2000, batch 100,
   ent_coef 0.01 (defaults below).
  --seed N --port P --teacher {priority,equal,priority_inv} [--steps 50000]
"""
import argparse
import csv
import itertools
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from evaluate_B import BASELINES, RESULTS, play_b
from ns3_gymnasium_wrapper_B import NUM_UES, Ns3GymnasiumWrapperB, SimB

SAVE_EVERY = 20_000
EVAL_PORT_OFFSET = 100
EVAL_EPISODES = ((27, 101), (1, 101), (51, 101))  # (flowSeed, simSeed)
BC_SEED_BASE = 777_000  # imitation episodes: simSeed = flowSeed = 777000 + k


def to_continuous(action):
    return np.where(np.asarray(action).reshape(NUM_UES) > 0, 1.0, -1.0).astype(np.float32)


class HighLow(gym.ActionWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.action_space = gym.spaces.MultiBinary(NUM_UES)

    def action(self, action):
        return to_continuous(action)


def make_train_env(seed, port, tag):
    episodes = itertools.count()

    def start():
        sim_seed = seed * 1000 + next(episodes)
        print(f"EPISODE sim_seed={sim_seed}", flush=True)
        return SimB(sim_seed, sim_seed, port, tag)

    return HighLow(Ns3GymnasiumWrapperB(start))


def teacher_label(teacher, raw):
    """High (1) / low (0) choice of the teacher; equal = all high (same weights)."""
    return (BASELINES[teacher](None, raw) >= 0).astype(np.float32)


def collect(teacher, episodes, port, tag):
    xs, ys, rewards = [], [], []
    for k in range(episodes):
        s = BC_SEED_BASE + k
        env = Ns3GymnasiumWrapperB(lambda: SimB(s, s, port, f"{tag}_bc{k}"))
        try:
            obs, info = env.reset()
            done = False
            while not done:
                y = teacher_label(teacher, info["raw_obs"])
                xs.append(obs)
                ys.append(y)
                obs, r, term, trunc, info = env.step(to_continuous(y))
                rewards.append(r)
                done = term or trunc
        finally:
            env.close()
    print(f"BC data teacher={teacher} n={len(xs)} teacher_mean_reward={np.mean(rewards):.6f}", flush=True)
    return np.array(xs, np.float32), np.array(ys, np.float32), float(np.mean(rewards))


def pretrain(model, x, y, value_target, epochs, seed):
    policy = model.policy
    gen = torch.Generator().manual_seed(seed)
    X, Y = torch.as_tensor(x), torch.as_tensor(y)
    opt = torch.optim.Adam(policy.parameters(), lr=1e-3)
    for _ in range(epochs):
        for idx in torch.randperm(len(X), generator=gen).split(256):
            dist = policy.get_distribution(X[idx])
            loss = -dist.log_prob(Y[idx]).mean() + 0.5 * ((policy.predict_values(X[idx]).squeeze(-1) - value_target) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        pred = (policy.get_distribution(X).distribution.probs > 0.5).float()
        value = policy.predict_values(X).mean().item()
    acc, acc5 = (pred == Y).float().mean().item(), (pred == Y).all(1).float().mean().item()
    print(f"BC loss={loss.item():.4f} ue_accuracy={acc:.4f} all5_accuracy={acc5:.4f} value_mean={value:.4f} n={len(X)}",
          flush=True)
    return acc5


class RewardLogger(BaseCallback):
    def __init__(self, path):
        super().__init__()
        self.path, self.rewards = path, []

    def _on_step(self):
        self.rewards.extend(float(r) for r in self.locals["rewards"])
        if self.num_timesteps % SAVE_EVERY == 0:
            np.save(self.path, np.array(self.rewards, np.float32))
        return True


class EvalLogger(BaseCallback):
    def __init__(self, path, port, tag):
        super().__init__()
        self.path, self.port, self.tag = path, port, tag

    def _on_step(self):
        if self.num_timesteps % SAVE_EVERY == 0:
            policy = lambda obs, raw: to_continuous(self.model.predict(obs, deterministic=True)[0])
            for flow_seed, sim_seed in EVAL_EPISODES:
                res = play_b(policy, flow_seed, sim_seed, self.port, f"{self.tag}_t{self.num_timesteps}_f{flow_seed}_s{sim_seed}")
                new_file = not self.path.exists()
                with self.path.open("a", newline="") as f:
                    w = csv.writer(f)
                    if new_file:
                        w.writerow(["timesteps", "flow_seed", "sim_seed", "mean_reward", "mean_D", "mean_Jl", "mean_V", "mean_Vc"])
                    w.writerow([self.num_timesteps, flow_seed, sim_seed] + [f"{res[k]:.6f}" for k in
                                                                            ("mean_reward", "mean_D", "mean_Jl", "mean_V", "mean_Vc")])
                print(f"EVAL timesteps={self.num_timesteps} flow_seed={flow_seed} sim_seed={sim_seed} "
                      + " ".join(f"{k}={res[k]:.6f}" for k in ("mean_reward", "mean_D", "mean_Jl", "mean_V", "mean_Vc")),
                      flush=True)
        return True


def save_curve(rewards, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    r = np.asarray(rewards)
    if len(r) == 0:
        return
    w = min(2000, len(r))
    smooth = np.convolve(r, np.ones(w) / w, mode="valid")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(np.arange(w, len(r) + 1), smooth)
    ax.set_xlabel("pas")
    ax.set_ylabel(f"récompense B (moyenne glissante {w})")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--port", type=int, required=True, help="Gym port; port + 100 is used for the evaluations")
    parser.add_argument("--teacher", required=True, choices=["priority", "equal", "priority_inv"])
    parser.add_argument("--tag", default="ppo_B")
    parser.add_argument("--steps", type=int, default=50_000)
    parser.add_argument("--n-steps", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--ent-coef", type=float, default=0.01)
    parser.add_argument("--bc-epochs", type=int, default=20)
    parser.add_argument("--bc-episodes", type=int, default=2)
    args = parser.parse_args()
    name = f"{args.tag}_seed{args.seed}"
    RESULTS.mkdir(parents=True, exist_ok=True)
    checkpoints = RESULTS / "ppo_checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    eval_path = RESULTS / f"{name}_eval.csv"
    for p in (eval_path, RESULTS / f"{name}_model.zip", RESULTS / f"{name}_bc_model.zip", checkpoints / f"rewards_{name}.npy"):
        if p.exists():
            parser.error(f"{p} exists")
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    x, y, teacher_reward = collect(args.teacher, args.bc_episodes, args.port + EVAL_PORT_OFFSET, name)
    env = Monitor(make_train_env(args.seed, args.port, name))
    model = PPO("MlpPolicy", env, n_steps=args.n_steps, batch_size=100, gamma=args.gamma, learning_rate=args.lr,
                ent_coef=args.ent_coef, seed=args.seed, device="cpu", verbose=1)
    pretrain(model, x, y, teacher_reward / (1.0 - args.gamma), args.bc_epochs, args.seed)  # discounted return of a constant reward
    model.save(RESULTS / f"{name}_bc_model.zip")
    evaluator = EvalLogger(eval_path, args.port + EVAL_PORT_OFFSET, f"{name}_eval")
    evaluator.init_callback(model)
    evaluator.num_timesteps = 0
    evaluator._on_step()
    logger = RewardLogger(checkpoints / f"rewards_{name}.npy")
    try:
        model.learn(total_timesteps=args.steps,
                    callback=[logger, CheckpointCallback(SAVE_EVERY, str(checkpoints), name_prefix=name), evaluator])
        model.save(RESULTS / f"{name}_model.zip")
        np.save(checkpoints / f"rewards_{name}.npy", np.array(logger.rewards, np.float32))
        save_curve(logger.rewards, RESULTS / f"{name}.png", name)
    finally:
        env.close()


if __name__ == "__main__":
    main()
