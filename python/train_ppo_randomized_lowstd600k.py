#!/usr/bin/env python3
"""PPO training on the TDMA-AI scheduler: saturation, 5 UEs, two-flow UEs drawn at each episode.

Several seeds can run at the same time. To resume, pass the same seed and a checkpoint:
  --seed N --resume results/ppo_checkpoints/ppo_randomized_5ue_seed<N>_<steps>_steps.zip
"""
import argparse
import csv
import itertools
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from evaluate_randomized import ASSIGNMENTS, play, two_flow_ues
from ns3_gymnasium_wrapper import Ns3GymnasiumWrapper, make_ns3_env
from train_ppo_saturation import (
    ACTION_SCALE, EVAL_PORT_OFFSET, OBS_HIGH, RESULTS, SAVE_EVERY, TOTAL_STEPS, RewardLogger, save_curve,
)

TOTAL_STEPS = 600_000  # replaces the imported value
EPISODE_STEPS = 1997
EVAL_SEEDS = (27, 1, 51)  # two flows on UEs 1-2, 1-4 and 3-5


def make_train_env(seed, port, tag, first_episode=0):
    """Each reset uses a new simulation seed, which draws a new assignment."""
    episodes = itertools.count(first_episode)

    def start():
        sim_seed = seed * 1000 + next(episodes)
        print(f"EPISODE sim_seed={sim_seed}", flush=True)
        return make_ns3_env(scenario=0, seed=sim_seed, tag=tag, port=port, shuffle_flows=True)

    return Ns3GymnasiumWrapper(start, obs_high=OBS_HIGH, action_scale=ACTION_SCALE)


class EvalLogger(BaseCallback):
    """Play one deterministic episode per evaluation seed."""

    def __init__(self, path, port, tag):
        super().__init__()
        self.path, self.port, self.tag = path, port, tag

    def _on_step(self):
        if self.num_timesteps % SAVE_EVERY == 0:
            for sim_seed in EVAL_SEEDS:
                reward, good = play(
                    lambda obs, raw: self.model.predict(obs, deterministic=True)[0],
                    sim_seed, self.port, self.tag,
                )
                ues = "-".join(map(str, ASSIGNMENTS[sim_seed]))
                new_file = not self.path.exists()
                with self.path.open("a", newline="") as f:
                    writer = csv.writer(f)
                    if new_file:
                        writer.writerow(["timesteps", "two_flow_ues", "mean_reward", "favours_one_flow_ues"])
                    writer.writerow([self.num_timesteps, ues, f"{reward:.6f}", f"{good:.3f}"])
                print(f"EVAL timesteps={self.num_timesteps} two_flow_ues={ues} "
                      f"mean_reward={reward:.6f} favours_one_flow_ues={good:.3f}", flush=True)
        return True


def dry_run(env):
    """Three episodes, stopped once all the UEs have traffic."""
    for _ in range(3):
        _, info = env.reset()
        while not (info["raw_obs"][:, 1] > 0).all():
            *_, info = env.step(env.action_space.sample())
        print(f"DRYRUN two_flow_ues={two_flow_ues(info['raw_obs'])}", flush=True)
        done = False
        while not done:
            _, _, _, done, _ = env.step(env.action_space.sample())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--seed", type=int, default=5001, help="seed of PPO, and base of the simulation seeds")
    parser.add_argument("--port", type=int, help="Gym port, 7500 + seed %% 100 by default; port + 100 is used too")
    parser.add_argument("--tag", default="ppo_randomized_5ue", help="prefix of the output names")
    parser.add_argument("--n-steps", type=int, required=True, help="steps between two updates")
    parser.add_argument("--resume", type=Path, help="checkpoint to continue from")
    parser.add_argument("--dry-run", action="store_true", help="play 3 episodes without training")
    args = parser.parse_args()
    seed = args.seed
    port = args.port or 7500 + seed % 100
    name = f"{args.tag}_seed{seed}"

    if args.dry_run:
        env = make_train_env(seed, port, f"{name}_dryrun")
        try:
            dry_run(env)
        finally:
            env.close()
        return

    checkpoints = RESULTS / "ppo_checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    rewards_path = checkpoints / f"rewards_{name}.npy"
    eval_path = RESULTS / f"{name}_eval.csv"
    if not args.resume and eval_path.exists():
        parser.error(f"{eval_path} exists: use --resume, or move the previous results away")

    torch.set_num_threads(1)
    done_steps = 0
    rewards = ()
    if args.resume:
        done_steps = PPO.load(args.resume, device="cpu").num_timesteps
        rewards = np.load(rewards_path)[:done_steps]
    env = Monitor(make_train_env(seed, port, name, first_episode=-(-done_steps // EPISODE_STEPS)))
    if args.resume:
        model = PPO.load(args.resume, env=env, device="cpu")
        if model.seed != seed:
            parser.error(f"{args.resume} was trained with seed {model.seed}, not {seed}")
    else:
        # 8000 steps are 4 episodes, so that an update sees several assignments
        model = PPO("MlpPolicy", env, n_steps=args.n_steps, batch_size=100, seed=seed, device="cpu", verbose=1,
                    policy_kwargs=dict(log_std_init=-1.0))
    logger = RewardLogger(rewards_path, rewards)
    callbacks = [
        logger,
        CheckpointCallback(SAVE_EVERY, str(checkpoints), name_prefix=name),
        EvalLogger(eval_path, port + EVAL_PORT_OFFSET, f"{name}_eval"),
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
