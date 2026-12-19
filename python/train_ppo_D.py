#!/usr/bin/env python3
"""Scenario D: copy of train_ppo_C.py (unchanged) with a longer horizon, a stronger recall towards TdmaPF
and best-model keeping. Changes vs C: gamma 0.95 (C: 0.3), gae_lambda 0.95 (C: 0.9), beta 0.2 (C: 0.05),
default tag ppo_D; at every evaluation (t = 0, every 20k steps, end), if the mean reward B of the 3 tracking
episodes exceeds the best value seen so far (strictly), the model is saved to results/B/<tag>_seed<N>_best.zip
(at t = 0 this is the initial model, i.e. TdmaPF). Everything else as in C.

Scenario C description (kept):

Sort score of UE i = PF metric_i x exp(s * a_i) (DlSortMode 3), a in [-1, 1]^5, s = ln 2. The policy mean
starts at exactly 0 (zero-initialised output layer), i.e. at TdmaPF; log_std_init -1.5 (std ~0.22).
Training reward = reward B - beta * mean(a_i^2) (regularisation towards TdmaPF, beta 0.05 by default).
The evaluations report the reward B alone. No imitation.

PPO: gamma 0.3, gae_lambda 0.9, ent_coef 0, lr 1e-4, n_steps 2000, batch 100, n_epochs 10, clip_range 0.1,
network 64x64. Evaluation at timestep 0, every 20,000 steps and at the end, on 3 episodes
(flowSeeds 27, 1, 51; simSeed 101).
  --seed N --port P [--steps 30000] [--lr 1e-4] [--beta 0.05]
"""
import argparse
import csv
import itertools

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from evaluate_B import RESULTS
from evaluate_C import Ns3GymnasiumWrapperC, play_c, sim_c

SAVE_EVERY = 20_000
EVAL_PORT_OFFSET = 100
EVAL_EPISODES = ((27, 101), (1, 101), (51, 101))  # (flowSeed, simSeed)


class ActionPenalty(gym.Wrapper):
    """Adds -beta * mean(a^2) to the reward; info['reward_b'] keeps the reward B."""

    def __init__(self, env, beta):
        super().__init__(env)
        self.beta = beta

    def step(self, action):
        a = np.clip(np.asarray(action, np.float64), -1.0, 1.0)
        obs, reward, term, trunc, info = self.env.step(a)
        info["reward_b"] = reward
        info["a2"] = float(np.mean(a ** 2))
        return obs, reward - self.beta * info["a2"], term, trunc, info


def make_train_env(seed, port, tag, beta):
    episodes = itertools.count()

    def start():
        sim_seed = seed * 1000 + next(episodes)
        print(f"EPISODE sim_seed={sim_seed}", flush=True)
        return sim_c(sim_seed, sim_seed, port, tag)

    return ActionPenalty(Ns3GymnasiumWrapperC(start), beta)


class RewardLogger(BaseCallback):
    """Saves the reward B and mean(a^2) of every training step (array of shape (2, steps))."""

    def __init__(self, path):
        super().__init__()
        self.path, self.rewards, self.a2 = path, [], []

    def _on_step(self):
        for info in self.locals["infos"]:
            self.rewards.append(float(info.get("reward_b", np.nan)))
            self.a2.append(float(info.get("a2", np.nan)))
        if self.num_timesteps % SAVE_EVERY == 0:
            self.save()
        return True

    def save(self):
        np.save(self.path, np.array([self.rewards, self.a2], np.float32))


class EvalLogger(BaseCallback):
    def __init__(self, path, port, tag, best_path):
        super().__init__()
        self.path, self.port, self.tag = path, port, tag
        self.best_path, self.best = best_path, -np.inf

    def _on_step(self):
        if self.num_timesteps % SAVE_EVERY == 0:
            self.run_eval()
        return True

    def run_eval(self):
        policy = lambda obs, raw: self.model.predict(obs, deterministic=True)[0]
        rewards = []
        keys = ("mean_reward", "mean_D", "mean_Jl", "mean_V", "mean_Vc", "mean_a2")
        for flow_seed, sim_seed in EVAL_EPISODES:
            res = play_c(policy, flow_seed, sim_seed, self.port,
                         f"{self.tag}_t{self.num_timesteps}_f{flow_seed}_s{sim_seed}")
            rewards.append(res["mean_reward"])
            new_file = not self.path.exists()
            with self.path.open("a", newline="") as f:
                w = csv.writer(f)
                if new_file:
                    w.writerow(["timesteps", "flow_seed", "sim_seed", *keys])
                w.writerow([self.num_timesteps, flow_seed, sim_seed] + [f"{res[k]:.6f}" for k in keys])
            print(f"EVAL timesteps={self.num_timesteps} flow_seed={flow_seed} sim_seed={sim_seed} "
                  + " ".join(f"{k}={res[k]:.6f}" for k in keys), flush=True)
        mean = float(np.mean(rewards))
        print(f"EVALMEAN timesteps={self.num_timesteps} mean_reward={mean:.6f}", flush=True)
        if mean > self.best:
            self.best = mean
            self.model.save(self.best_path)
            print(f"BEST timesteps={self.num_timesteps} mean_reward={mean:.6f} saved={self.best_path}", flush=True)


def zero_init_mean(model):
    """Policy mean exactly 0 at start: zero output layer of the actor."""
    with torch.no_grad():
        model.policy.action_net.weight.zero_()
        model.policy.action_net.bias.zero_()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--port", type=int, required=True, help="Gym port; port + 100 is used for the evaluations")
    parser.add_argument("--tag", default="ppo_D")
    parser.add_argument("--steps", type=int, default=30_000)
    parser.add_argument("--n-steps", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-range", type=float, default=0.1)
    parser.add_argument("--n-epochs", type=int, default=10)
    parser.add_argument("--ent-coef", type=float, default=0.0)
    parser.add_argument("--beta", type=float, default=0.2)
    parser.add_argument("--log-std-init", type=float, default=-1.5)
    args = parser.parse_args()
    name = f"{args.tag}_seed{args.seed}"
    checkpoints = RESULTS / "ppo_checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    eval_path = RESULTS / f"{name}_eval.csv"
    rewards_path = checkpoints / f"rewards_{name}.npy"
    best_path = RESULTS / f"{name}_best.zip"
    for p in (eval_path, best_path, RESULTS / f"{name}_model.zip", RESULTS / f"{name}_init_model.zip", rewards_path):
        if p.exists():
            parser.error(f"{p} exists")
    print("ARGS", vars(args), flush=True)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    env = Monitor(make_train_env(args.seed, args.port, name, args.beta))
    model = PPO("MlpPolicy", env, n_steps=args.n_steps, batch_size=100, n_epochs=args.n_epochs, gamma=args.gamma,
                gae_lambda=args.gae_lambda, clip_range=args.clip_range, learning_rate=args.lr,
                ent_coef=args.ent_coef, seed=args.seed, device="cpu", verbose=1,
                policy_kwargs={"net_arch": {"pi": [64, 64], "vf": [64, 64]}, "log_std_init": args.log_std_init})
    zero_init_mean(model)
    model.save(RESULTS / f"{name}_init_model.zip")
    evaluator = EvalLogger(eval_path, args.port + EVAL_PORT_OFFSET, f"{name}_eval", best_path)
    evaluator.init_callback(model)
    evaluator.num_timesteps = 0
    evaluator.run_eval()
    logger = RewardLogger(rewards_path)
    try:
        model.learn(total_timesteps=args.steps,
                    callback=[logger, CheckpointCallback(SAVE_EVERY, str(checkpoints), name_prefix=name), evaluator])
        model.save(RESULTS / f"{name}_model.zip")
        logger.save()
        if args.steps % SAVE_EVERY:  # final evaluation when the run does not end on a multiple of SAVE_EVERY
            evaluator.num_timesteps = args.steps
            evaluator.run_eval()
    finally:
        env.close()


if __name__ == "__main__":
    main()
