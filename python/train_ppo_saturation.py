#!/usr/bin/env python3
"""PPO training on the TDMA-AI scheduler: saturation, 5 UEs.

Several seeds can run at the same time. To resume, pass the same seed and a checkpoint:
  --seed N --resume results/ppo_checkpoints/ppo_saturation_seed<N>_<steps>_steps.zip
"""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from ns3_gymnasium_wrapper import Ns3GymnasiumWrapper, make_ns3_env

TOTAL_STEPS = 300_000
SAVE_EVERY = 20_000
EVAL_PORT_OFFSET = 100  # the evaluation runs while the training simulation is paused
SMOOTHING = 2000
ACTION_SCALE = 2.3  # weight ratio up to exp(4.6), about 100
OBS_HIGH = (5.0, 100.0, 10_000.0, 60.0)  # RNTI, priority, head-of-line delay (ms), Mbit/s
RESULTS = Path(__file__).resolve().parent.parent / "results"


def make_env(seed, port, tag):
    return Ns3GymnasiumWrapper(
        lambda: make_ns3_env(scenario=0, seed=seed, tag=tag, port=port),
        obs_high=OBS_HIGH,
        action_scale=ACTION_SCALE,
    )


class RewardLogger(BaseCallback):
    """Keep the reward of every step, and save them with each checkpoint."""

    def __init__(self, path, rewards=()):
        super().__init__()
        self.path = path
        self.rewards = list(rewards)

    def _on_step(self):
        self.rewards.append(float(self.locals["rewards"][0]))
        if self.num_timesteps % SAVE_EVERY == 0:
            np.save(self.path, self.rewards)
        return True


class EvalLogger(BaseCallback):
    """Play one deterministic episode, in its own simulation, and log its mean reward."""

    def __init__(self, path, env_fn):
        super().__init__()
        self.path = path
        self.env_fn = env_fn

    def _on_step(self):
        if self.num_timesteps % SAVE_EVERY == 0:
            mean_reward = self._play()
            new_file = not self.path.exists()
            with self.path.open("a", newline="") as f:
                writer = csv.writer(f)
                if new_file:
                    writer.writerow(["timesteps", "mean_reward"])
                writer.writerow([self.num_timesteps, f"{mean_reward:.6f}"])
            print(f"EVAL timesteps={self.num_timesteps} mean_reward={mean_reward:.6f}", flush=True)
        return True

    def _play(self):
        env = self.env_fn()
        try:
            obs, _ = env.reset()
            rewards = []
            done = False
            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, _ = env.step(action)
                rewards.append(reward)
                done = terminated or truncated
            return np.mean(rewards)
        finally:
            env.close()


def save_curve(rewards, path, seed):
    smooth = np.convolve(rewards, np.ones(SMOOTHING) / SMOOTHING, mode="valid")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(rewards, color="0.8", linewidth=0.5, label="par pas")
    ax.plot(np.arange(SMOOTHING - 1, len(rewards)), smooth, label=f"moyenne sur {SMOOTHING} pas")
    ax.set(xlabel="Pas (5 slots)", ylabel="Récompense", title=f"PPO, saturation, 5 UE, seed {seed}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--seed", type=int, default=3002, help="seed of PPO and of the simulation")
    parser.add_argument("--port", type=int, help="Gym port, 7500 + seed %% 100 by default; port + 100 is used too")
    parser.add_argument("--resume", type=Path, help="checkpoint to continue from")
    args = parser.parse_args()
    seed = args.seed
    port = args.port or 7500 + seed % 100
    name = f"ppo_saturation_seed{seed}"

    checkpoints = RESULTS / "ppo_checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    rewards_path = checkpoints / f"rewards_seed{seed}.npy"
    eval_path = RESULTS / f"ppo_eval_log_seed{seed}.csv"
    if not args.resume and eval_path.exists():
        parser.error(f"{eval_path} exists: use --resume, or move the previous results away")

    torch.set_num_threads(1)  # 3 times faster than 8 threads for such a small network
    env = Monitor(make_env(seed, port, name))
    if args.resume:
        model = PPO.load(args.resume, env=env, device="cpu")
        if model.seed != seed:
            parser.error(f"{args.resume} was trained with seed {model.seed}, not {seed}")
        rewards = np.load(rewards_path)[: model.num_timesteps]
    else:
        model = PPO(
            "MlpPolicy", env, n_steps=2000, batch_size=100, seed=seed, device="cpu", verbose=1
        )
        rewards = ()
    logger = RewardLogger(rewards_path, rewards)
    # The checkpoint comes before the evaluation, so that a failed evaluation loses nothing
    callbacks = [
        logger,
        CheckpointCallback(SAVE_EVERY, str(checkpoints), name_prefix=name),
        EvalLogger(eval_path, lambda: make_env(seed, port + EVAL_PORT_OFFSET, f"{name}_eval")),
    ]
    try:
        model.learn(
            total_timesteps=TOTAL_STEPS - model.num_timesteps,
            callback=callbacks,
            reset_num_timesteps=not args.resume,
        )
        model.save(RESULTS / f"{name}_model.zip")
        save_curve(logger.rewards, RESULTS / f"{name}.png", seed)
    finally:
        env.close()


if __name__ == "__main__":
    main()
