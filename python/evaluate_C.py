#!/usr/bin/env python3
"""Scenario C: residual correction of TdmaPF (DlSortMode 3, sort score = PF metric x AI weight).

The AI weight of UE i is exp(s * a_i), a_i in [-1, 1], s = ln 2 (factor between x0.5 and x2), sent as is
(no softmax). a = 0 gives weights exactly 1.0, hence the TdmaPF order.

  evaluate_C.py zero --port P                      a = 0 for every UE (must give TdmaPF)
  evaluate_C.py rule:T1,T2,T3 --port P             a_i = tanh(T1*urgency_i + T2*(1 - tput_i/mean tput) + T3)
  evaluate_C.py results/B/<model>.zip --port P     continuous PPO model of train_ppo_C.py (deterministic)

Same evaluation set as evaluate_B.py (flowSeeds 27, 1, 51 x simSeeds 101, 102, 103); one CSV row per episode
in results/B/evalC_<name>.csv; flowmon reports in logs/C_<name>_f<flow>_s<sim>.
"""
import argparse
import csv
import math
from pathlib import Path

import numpy as np
import torch

from evaluate_B import EVAL_FLOW_SEEDS, EVAL_SIM_SEEDS, RESULTS, episode_metrics
from ns3_gymnasium_wrapper_B import NUM_UES, ROOT, Ns3GymnasiumWrapperB, SimB

SCALE = math.log(2.0)
SORT_MODE_C = {"--dlSortMode": 3}


class Ns3GymnasiumWrapperC(Ns3GymnasiumWrapperB):
    """Scenario B environment with DlSortMode 3 and weights exp(scale * a)."""

    def __init__(self, sim_fn, scale=SCALE):
        super().__init__(sim_fn)
        self._scale = scale

    def weights(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64).reshape(NUM_UES), -1.0, 1.0)
        return np.exp(self._scale * action).astype(np.float32)


def sim_c(sim_seed, flow_seed, port, tag, extra_args=None, log_path=None):
    return SimB(sim_seed, flow_seed, port, tag, extra_args={**SORT_MODE_C, **(extra_args or {})}, log_path=log_path)


def rule_policy(theta):
    t1, t2, t3 = theta

    def policy(obs, raw):
        tput = raw[:, 3].astype(np.float64)
        rel = 1.0 - tput / max(1e-9, tput.mean())
        return np.tanh(t1 * raw[:, 7] + t2 * rel + t3).astype(np.float32)

    return policy


def play_c(policy, flow_seed, sim_seed, port, tag, extra_args=None):
    """One episode; returns the mean reward B and the mean of its components and of a^2."""
    env = Ns3GymnasiumWrapperC(lambda: sim_c(sim_seed, flow_seed, port, tag, extra_args))
    try:
        obs, info = env.reset()
        rewards, comps, a2 = [], [], []
        done = False
        while not done:
            action = np.clip(np.asarray(policy(obs, info["raw_obs"]), np.float64).reshape(NUM_UES), -1, 1)
            a2.append(float(np.mean(action ** 2)))
            obs, reward, terminated, truncated, info = env.step(action)
            rewards.append(reward)
            if info["reward_info"]:
                comps.append(info["reward_info"])
            done = terminated or truncated
    finally:
        env.close()
    out = {"mean_reward": float(np.mean(rewards)), "steps": len(rewards), "mean_a2": float(np.mean(a2))}
    for k in ("D", "Jw", "Jl", "V", "Vc"):
        out[f"mean_{k}"] = float(np.mean([c[k] for c in comps])) if comps else float("nan")
    return out


def evaluate_c(name, policy, port, extra_args=None, flow_seeds=EVAL_FLOW_SEEDS, sim_seeds=EVAL_SIM_SEEDS,
               out=None, write=True):
    out = Path(out or RESULTS / f"evalC_{name}.csv")
    if write and out.exists():
        raise SystemExit(f"{out} exists")
    rows = []
    for flow_seed in flow_seeds:
        for sim_seed in sim_seeds:
            tag = f"C_{name}_f{flow_seed}_s{sim_seed}"
            report = Path(ROOT, "logs", tag)
            if report.exists():
                raise SystemExit(f"{report} exists")
            res = play_c(policy, flow_seed, sim_seed, port, tag, extra_args)
            row = {"policy": name, "flow_seed": flow_seed, "sim_seed": sim_seed, **res, **episode_metrics(report)}
            rows.append(row)
            print("RESULT", " ".join(f"{k}={v:.6g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()),
                  flush=True)
    if write:
        RESULTS.mkdir(parents=True, exist_ok=True)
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
    parser.add_argument("--name", default=None)
    parser.add_argument("--flow-seeds", default=",".join(map(str, EVAL_FLOW_SEEDS)))
    parser.add_argument("--sim-seeds", default=",".join(map(str, EVAL_SIM_SEEDS)))
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.policy == "zero":
        policy, name = (lambda obs, raw: np.zeros(NUM_UES, np.float32)), "zero"
    elif args.policy.startswith("rule:"):
        theta = [float(x) for x in args.policy[5:].split(",")]
        policy, name = rule_policy(theta), "rule"
    else:
        from stable_baselines3 import PPO
        model = PPO.load(args.policy, device="cpu")
        policy = lambda obs, raw: model.predict(obs, deterministic=True)[0]
        name = Path(args.policy).stem
    evaluate_c(args.name or name, policy, args.port, None,
               tuple(int(x) for x in args.flow_seeds.split(",")), tuple(int(x) for x in args.sim_seeds.split(",")))


if __name__ == "__main__":
    main()
