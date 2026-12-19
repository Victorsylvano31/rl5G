#!/usr/bin/env python3
"""Evaluate a high/low PPO model (train_ppo_binary.py) on the 10 assignments, like evaluate_randomized.py.

  evaluate_binary.py results/ppo_binary_5ue_seed<N>_model.zip [--port 7850]
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from evaluate_randomized import ASSIGNMENTS, ROOT, play
from parse_flowmon import parse
from train_ppo_binary import to_continuous
from train_ppo_saturation import RESULTS


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("model", type=Path)
    parser.add_argument("--port", type=int, default=7850)
    args = parser.parse_args()
    torch.set_num_threads(1)
    name = args.model.stem
    out = RESULTS / f"randomized_{name}.csv"
    if out.exists():
        parser.error(f"{out} exists")
    model = PPO.load(args.model, device="cpu")
    policy = lambda obs, raw: to_continuous(model.predict(obs, deterministic=True)[0])
    rows = []
    for sim_seed, ues in ASSIGNMENTS.items():
        tag = f"randomized_{name}_{sim_seed}"
        report = Path(ROOT, "logs", tag)
        if report.exists():
            parser.error(f"{report} exists")
        reward, good = play(policy, sim_seed, args.port, tag)
        flows, by_ue, jain = parse(report)
        dc_gbr = [f["delay_ms"] for f in flows if f["port"] == 1236]
        total = sum(x["throughput_mbps"] for x in by_ue.values())
        rows.append([f"{ues[0]}-{ues[1]}", reward, good, jain, total, np.mean(dc_gbr)])
        print("RESULT", name, *rows[-1], flush=True)
    rows.append(["mean", *np.mean([r[1:] for r in rows], axis=0)])
    print("RESULT", name, *rows[-1], flush=True)
    with out.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["two_flow_ues", "mean_reward", "favours_one_flow_ues", "jain", "total_mbps", "dc_gbr_delay_ms"])
        writer.writerows(rows)


if __name__ == "__main__":
    main()
