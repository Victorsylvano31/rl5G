#!/usr/bin/env python3
"""Play a policy on the 10 ways to give two flows to 2 of the 5 UEs (saturation).

  evaluate_randomized.py {qos,equal,fixed,priority}
  evaluate_randomized.py results/ppo_randomized_5ue_seed<N>_model.zip
"""
import argparse
import csv
import subprocess
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from ns3_gymnasium_wrapper import ROOT, Ns3GymnasiumWrapper, make_ns3_env
from parse_flowmon import parse
from train_ppo_saturation import ACTION_SCALE, OBS_HIGH, RESULTS

# Simulation seed -> UEs with two flows. Training seeds start at 1,000,000.
ASSIGNMENTS = {
    27: (1, 2), 7: (1, 3), 1: (1, 4), 2: (1, 5), 10: (2, 3),
    20: (2, 4), 4: (2, 5), 21: (3, 4), 51: (3, 5), 13: (4, 5),
}
FIXED_ACTION = np.array([1, -1, 1, -1, 1], dtype=np.float32)  # learned without the shuffle
BASELINES = {
    "equal": lambda obs, raw: np.zeros(5, dtype=np.float32),
    "fixed": lambda obs, raw: FIXED_ACTION,
    # A UE whose flows are all non-GBR shows priority 68, the others 25
    "priority": lambda obs, raw: np.where(raw[:, 1] > 50, 1, -1).astype(np.float32),
}


def two_flow_ues(raw):
    return tuple(int(r) for r in raw[(raw[:, 1] > 0) & (raw[:, 1] < 50), 0])


def play(policy, sim_seed, port, tag):
    """Return the mean reward of one episode and the share of steps that favour the 1-flow UEs."""
    env = Ns3GymnasiumWrapper(
        lambda: make_ns3_env(scenario=0, seed=sim_seed, tag=tag, port=port, shuffle_flows=True),
        obs_high=OBS_HIGH,
        action_scale=ACTION_SCALE,
    )
    try:
        obs, info = env.reset()
        rewards, good = [], []
        done = False
        while not done:
            raw = info["raw_obs"]
            action = policy(obs, raw)
            if (raw[:, 1] > 0).all():
                if two_flow_ues(raw) != ASSIGNMENTS[sim_seed]:
                    raise RuntimeError(f"seed {sim_seed}: two flows on UEs {two_flow_ues(raw)}")
                good.append(action[raw[:, 1] > 50].min() > action[raw[:, 1] < 50].max())
            obs, reward, terminated, truncated, info = env.step(action)
            rewards.append(reward)
            done = terminated or truncated
        return float(np.mean(rewards)), float(np.mean(good))
    finally:
        env.close()


def run_qos(sim_seed, tag):
    subprocess.run(
        [f"{ROOT}/ns3", "run", "--no-build",
         "gsoc-nr-rl-based-sched --ueNum=5 --logging=False --priorityTrafficScenario=0 --simTime=10.0"
         " --numerology=0 --centralFrequency=4e9 --bandwidth=10e6 --totalTxPower=43"
         f" --simTag={tag} --outputDir={ROOT}/logs --enableOfdma=False --enableLcLevelQos=False"
         f" --ueLevelSchedulerType=Qos --enablePdcpDiscarding=False --simSeed={sim_seed} --shuffleFlows=True"],
        check=True, cwd=ROOT,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("policy")
    parser.add_argument("--port", type=int, default=7800)
    args = parser.parse_args()
    torch.set_num_threads(1)
    name = Path(args.policy).stem
    if args.policy in BASELINES:
        policy = BASELINES[args.policy]
    elif args.policy != "qos":
        model = PPO.load(args.policy, device="cpu")
        policy = lambda obs, raw: model.predict(obs, deterministic=True)[0]

    rows = []
    for sim_seed, ues in ASSIGNMENTS.items():
        tag = f"randomized_{name}_{sim_seed}"
        report = Path(ROOT, "logs", tag)
        report.unlink(missing_ok=True)
        if args.policy == "qos":
            run_qos(sim_seed, tag)
            reward = good = float("nan")
        else:
            reward, good = play(policy, sim_seed, args.port, tag)
        flows, by_ue, jain = parse(report)
        dc_gbr = [f["delay_ms"] for f in flows if f["port"] == 1236]
        total = sum(x["throughput_mbps"] for x in by_ue.values())
        rows.append([f"{ues[0]}-{ues[1]}", reward, good, jain, total, np.mean(dc_gbr)])
        print("RESULT", name, *rows[-1], flush=True)
    rows.append(["mean", *np.mean([r[1:] for r in rows], axis=0)])
    print("RESULT", name, *rows[-1], flush=True)
    with (RESULTS / f"randomized_{name}.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["two_flow_ues", "mean_reward", "favours_one_flow_ues", "jain", "total_mbps", "dc_gbr_delay_ms"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
