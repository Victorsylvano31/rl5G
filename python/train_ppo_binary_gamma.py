#!/usr/bin/env python3
"""PPO with a high/low choice per UE (MultiBinary), saturation, 5 UEs, two-flow UEs drawn at each episode.

Choice 1 maps to action +1 and choice 0 to -1, so with ACTION_SCALE 2.3 the weight ratio is exp(4.6), about 100.
  --seed N [--steps 100000] [--n-steps 2000]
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

from evaluate_randomized import ASSIGNMENTS, play
from ns3_gymnasium_wrapper import NUM_UES, Ns3GymnasiumWrapper, make_ns3_env
from train_ppo_saturation import ACTION_SCALE, EVAL_PORT_OFFSET, OBS_HIGH, RESULTS, SAVE_EVERY, RewardLogger, save_curve

EVAL_SEEDS = (27, 1, 51)  # two flows on UEs 1-2, 1-4 and 3-5


class HighLow(gym.ActionWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.action_space = gym.spaces.MultiBinary(NUM_UES)

    def action(self, action):
        return to_continuous(action)


def to_continuous(action):
    return np.where(np.asarray(action).reshape(NUM_UES) > 0, 1.0, -1.0).astype(np.float32)


def make_train_env(seed, port, tag, make=make_ns3_env):
    episodes = itertools.count()

    def start():
        sim_seed = seed * 1000 + next(episodes)
        print(f"EPISODE sim_seed={sim_seed}", flush=True)
        return make(scenario=0, seed=sim_seed, tag=tag, port=port, shuffle_flows=True)

    return HighLow(Ns3GymnasiumWrapper(start, obs_high=OBS_HIGH, action_scale=ACTION_SCALE))


class EvalLogger(BaseCallback):
    def __init__(self, path, port, tag):
        super().__init__()
        self.path, self.port, self.tag = path, port, tag

    def _on_step(self):
        if self.num_timesteps % SAVE_EVERY == 0:
            for sim_seed in EVAL_SEEDS:
                reward, good = play(lambda obs, raw: to_continuous(self.model.predict(obs, deterministic=True)[0]),
                                    sim_seed, self.port, self.tag)
                ues = "-".join(map(str, ASSIGNMENTS[sim_seed]))
                new_file = not self.path.exists()
                with self.path.open("a", newline="") as f:
                    writer = csv.writer(f)
                    if new_file:
                        writer.writerow(["timesteps", "two_flow_ues", "mean_reward", "favours_one_flow_ues"])
                    writer.writerow([self.num_timesteps, ues, f"{reward:.6f}", f"{good:.3f}"])
                print(f"EVAL timesteps={self.num_timesteps} two_flow_ues={ues} mean_reward={reward:.6f} favours_one_flow_ues={good:.3f}", flush=True)
        return True


def main(results=RESULTS, make=make_ns3_env, stop_after=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--port", type=int, required=True, help="Gym port; port + 100 is used for the evaluations")
    parser.add_argument("--tag", default="ppo_binary_5ue")
    parser.add_argument("--steps", type=int, default=100_000)
    parser.add_argument("--n-steps", type=int, default=2000)
    parser.add_argument("--gamma", type=float, required=True)
    args = parser.parse_args()
    name = f"{args.tag}_seed{args.seed}"
    checkpoints = results / "ppo_checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    eval_path = results / f"{name}_eval.csv"
    for p in (eval_path, results / f"{name}_model.zip", checkpoints / f"rewards_{name}.npy"):
        if p.exists():
            parser.error(f"{p} exists")
    torch.set_num_threads(1)
    env = Monitor(make_train_env(args.seed, args.port, name, make))
    model = PPO("MlpPolicy", env, n_steps=args.n_steps, batch_size=100, gamma=args.gamma, seed=args.seed, device="cpu", verbose=1)
    logger = RewardLogger(checkpoints / f"rewards_{name}.npy")
    callbacks = [logger, CheckpointCallback(SAVE_EVERY, str(checkpoints), name_prefix=name),
                 EvalLogger(eval_path, args.port + EVAL_PORT_OFFSET, f"{name}_eval")]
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
