#!/usr/bin/env python3
"""PPO smoke test on the TDMA-AI scheduler: medium load, 5 UEs, seed 3002."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from ns3_gymnasium_wrapper import Ns3GymnasiumWrapper, make_ns3_env

SEED = 3002
TOTAL_STEPS = 20_000
SMOOTHING = 200
RESULTS = Path(__file__).resolve().parent.parent / "results"


class RewardLogger(BaseCallback):
    """Keep the reward of every step."""

    def __init__(self):
        super().__init__()
        self.rewards = []

    def _on_step(self):
        self.rewards.append(float(self.locals["rewards"][0]))
        return True


def save_curve(rewards, path):
    smooth = np.convolve(rewards, np.ones(SMOOTHING) / SMOOTHING, mode="valid")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(rewards, color="0.8", linewidth=0.5, label="par pas")
    ax.plot(np.arange(SMOOTHING - 1, len(rewards)), smooth, label=f"moyenne sur {SMOOTHING} pas")
    ax.set(xlabel="Pas (5 slots)", ylabel="Récompense", title="PPO, charge moyenne, 5 UE, seed 3002")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    RESULTS.mkdir(exist_ok=True)
    env = Monitor(Ns3GymnasiumWrapper(lambda: make_ns3_env(scenario=1, seed=SEED)))
    # 10 rollouts of 2000 steps, each about one 10 s simulation
    model = PPO("MlpPolicy", env, n_steps=2000, batch_size=100, seed=SEED, device="cpu", verbose=1)
    logger = RewardLogger()
    try:
        model.learn(total_timesteps=TOTAL_STEPS, callback=logger)
        model.save(RESULTS / "ppo_smoke_model.zip")
        save_curve(logger.rewards, RESULTS / "ppo_smoke_test.png")
    finally:
        env.close()


if __name__ == "__main__":
    main()
