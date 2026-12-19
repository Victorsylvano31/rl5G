#!/usr/bin/env python3
"""Scenario B: play a reference or a PPO model on the evaluation set and write one CSV row per episode.

  evaluate_B.py {qos,pf,equal,priority,priority_inv} --port P [--out NAME]
  evaluate_B.py results/<model>.zip --port P            (MultiBinary high/low model of train_ppo_B.py)

References (all run with the AI scheduler and the same reward-B code):
  qos      DlSortMode 1: QoS metric of NrMacSchedulerTdmaQos ("ordonnanceur QoS natif (TdmaQos)")
  pf       DlSortMode 2: PF metric of NrMacSchedulerTdmaPF ("ordonnanceur a equite proportionnelle (TdmaPF)")
  equal    AI weights all equal (AI weight x QoS weight with alpha 0, as in the previous scenarios)
  priority high weight for the UEs whose observed priority is > 50, as evaluate_randomized.py
  priority_inv  the opposite: high weight for the UEs whose observed priority is in (0, 50)
"""
import argparse
import csv
import re
from pathlib import Path

import numpy as np
import torch

from ns3_gymnasium_wrapper_B import NUM_UES, ROOT, Ns3GymnasiumWrapperB, SimB

RESULTS = Path(ROOT) / "results" / "B"
# flowSeed -> UEs with a delay-critical flow is printed by the simulation; the evaluation set crosses
# 3 role assignments with 3 simulation (traffic/channel) seeds.
EVAL_FLOW_SEEDS = (27, 1, 51)
EVAL_SIM_SEEDS = (101, 102, 103)
SORT_MODE = {"qos": 1, "pf": 2}
BASELINES = {
    "qos": lambda obs, raw: np.zeros(NUM_UES, np.float32),
    "pf": lambda obs, raw: np.zeros(NUM_UES, np.float32),
    "equal": lambda obs, raw: np.zeros(NUM_UES, np.float32),
    "priority": lambda obs, raw: np.where(raw[:, 1] > 50, 1, -1).astype(np.float32),
    "priority_inv": lambda obs, raw: np.where((raw[:, 1] > 0) & (raw[:, 1] < 50), 1, -1).astype(np.float32),
}


def parse_report_b(path):
    """Flow monitor report of gsoc-nr-rl-sched-b -> (ues, flows)."""
    ues, flows, cur = {}, [], None
    for line in Path(path).read_text().splitlines():
        m = re.match(r"UE (\d+) rnti (\d+) distance ([\d.]+) flows (\d+)", line)
        if m:
            ues[int(m[1])] = {"rnti": int(m[2]), "distance": float(m[3]), "flows": int(m[4])}
            continue
        if line.startswith("Flow "):
            cur = {"port": int(re.search(r":(\d+)\) proto", line)[1])}
            flows.append(cur)
            continue
        m = re.match(r"\s+Flow Type: UE (\d+) (BE|DC)", line)
        if m:
            cur["ue"], cur["kind"] = int(m[1]), m[2]
            continue
        for key, pat in (("offered", r"TxOffered:\s+([\d.]+)"), ("tput", r"Throughput:\s+([\d.]+)"),
                         ("mean_delay", r"Mean delay:\s+([\d.]+)"), ("p95_delay", r"P95 delay:\s+([\d.]+)"),
                         ("budget", r"Delay budget:\s+([\d.]+)"), ("late_share", r"Share above budget:\s+([\d.]+)"),
                         ("rx", r"Rx Packets:\s+(\d+)")):
            m = re.search(pat, line)
            if m and cur is not None:
                cur[key] = float(m[1])
    return ues, flows


def episode_metrics(report):
    ues, flows = parse_report_b(report)
    tput = np.zeros(NUM_UES)
    for f in flows:
        tput[f["ue"] - 1] += f["tput"]
    dc = [f for f in flows if f["kind"] == "DC"]
    be = [f for f in flows if f["kind"] == "BE"]
    jain = tput.sum() ** 2 / (NUM_UES * (tput ** 2).sum()) if (tput ** 2).sum() > 0 else 1.0
    row = {
        "total_mbps": tput.sum(), "offered_mbps": sum(f["offered"] for f in flows), "jain_episode": jain,
        "dc_mean_delay_ms": np.mean([f["mean_delay"] for f in dc]), "dc_p95_delay_ms": np.mean([f["p95_delay"] for f in dc]),
        "dc_late_share": np.mean([f["late_share"] for f in dc]),
        "be_mean_delay_ms": np.mean([f["mean_delay"] for f in be]), "be_p95_delay_ms": np.mean([f["p95_delay"] for f in be]),
        "be_late_share": np.mean([f["late_share"] for f in be]),
        "flows_late_share": np.mean([f["late_share"] for f in flows]),
        "dc_ues": "-".join(str(u) for u, x in sorted(ues.items()) if x["flows"] == 2),
    }
    for k in range(NUM_UES):
        row[f"tput_ue{k + 1}"] = tput[k]
    return row


def play_b(policy, flow_seed, sim_seed, port, tag, extra_args=None, log_path=None):
    """One episode; returns the mean of the reward and of its components."""
    env = Ns3GymnasiumWrapperB(lambda: SimB(sim_seed, flow_seed, port, tag, extra_args=extra_args, log_path=log_path))
    try:
        obs, info = env.reset()
        rewards, comps = [], []
        done = False
        while not done:
            action = policy(obs, info["raw_obs"])
            obs, reward, terminated, truncated, info = env.step(action)
            rewards.append(reward)
            if info["reward_info"]:
                comps.append(info["reward_info"])
            done = terminated or truncated
    finally:
        env.close()
    out = {"mean_reward": float(np.mean(rewards)), "steps": len(rewards)}
    for k in ("D", "Jw", "Jl", "V", "Vc"):
        out[f"mean_{k}"] = float(np.mean([c[k] for c in comps])) if comps else float("nan")
    return out


def evaluate(name, policy, port, extra_args=None, flow_seeds=EVAL_FLOW_SEEDS, sim_seeds=EVAL_SIM_SEEDS, out=None):
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = out or RESULTS / f"evalB_{name}.csv"
    if Path(out).exists():
        raise SystemExit(f"{out} exists")
    rows = []
    for flow_seed in flow_seeds:
        for sim_seed in sim_seeds:
            tag = f"B_{name}_f{flow_seed}_s{sim_seed}"
            report = Path(ROOT, "logs", tag)
            if report.exists():
                raise SystemExit(f"{report} exists")
            res = play_b(policy, flow_seed, sim_seed, port, tag, extra_args)
            row = {"policy": name, "flow_seed": flow_seed, "sim_seed": sim_seed, **res, **episode_metrics(report)}
            rows.append(row)
            print("RESULT", " ".join(f"{k}={v:.6g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()),
                  flush=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    keys = [k for k in rows[0] if isinstance(rows[0][k], float)]
    print("MEAN", name, " ".join(f"{k}={np.mean([r[k] for r in rows]):.6g}" for k in keys), flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("policy")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--name", default=None, help="name of the output CSV (default: the policy)")
    parser.add_argument("--extra", default="", help="extra simulation arguments, e.g. '--beRateMbps=5'")
    parser.add_argument("--flow-seeds", default=",".join(map(str, EVAL_FLOW_SEEDS)))
    parser.add_argument("--sim-seeds", default=",".join(map(str, EVAL_SIM_SEEDS)))
    args = parser.parse_args()
    torch.set_num_threads(1)
    extra = dict(a.split("=", 1) for a in args.extra.split()) if args.extra else {}
    if args.policy in BASELINES:
        policy = BASELINES[args.policy]
        if args.policy in SORT_MODE:
            extra["--dlSortMode"] = SORT_MODE[args.policy]
        name = args.name or args.policy
    else:
        from stable_baselines3 import PPO
        model = PPO.load(args.policy, device="cpu")
        policy = lambda obs, raw: np.where(np.asarray(model.predict(obs, deterministic=True)[0]).reshape(NUM_UES) > 0,
                                           1.0, -1.0).astype(np.float32)
        name = args.name or Path(args.policy).stem
    evaluate(name, policy, args.port, extra,
             tuple(int(x) for x in args.flow_seeds.split(",")), tuple(int(x) for x in args.sim_seeds.split(",")))


if __name__ == "__main__":
    main()
