#!/usr/bin/env python3
"""Run one ns3-gym episode using a fixed action (legacy Gym API)."""
import argparse
import os
import time

import numpy as np
from ns3gym import ns3env

# ns3gym runs the program named after the current directory.
EXAMPLE_DIR = "/home/sylva/rl5g-project/ns3-opt/contrib/nr/examples/gsoc-nr-rl-based-sched"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--seed", type=int, default=3002)
    p.add_argument("--scenario", type=int, choices=(0, 1), required=True)
    p.add_argument("--tag", required=True)
    p.add_argument("--weights", default="1,1,1,1,1", help="poids par RNTI croissant")
    args = p.parse_args()
    action = np.asarray([float(x) for x in args.weights.split(",")], dtype=np.float32)
    if action.shape != (5,) or not np.isfinite(action).all():
        p.error("--weights doit contenir exactement cinq valeurs finies")
    sim_args = {
        "--ueNum": 5, "--logging": False, "--priorityTrafficScenario": args.scenario,
        "--simTime": 10.0, "--numerology": 0, "--centralFrequency": 4e9,
        "--bandwidth": 10e6, "--totalTxPower": 43, "--simTag": args.tag,
        "--outputDir": "/home/sylva/rl5g-project/ns3-opt/logs",
        "--enableOfdma": False, "--enableLcLevelQos": False,
        "--ueLevelSchedulerType": "Ai", "--enablePdcpDiscarding": False,
    }
    os.chdir(EXAMPLE_DIR)
    start = time.perf_counter()
    env = ns3env.Ns3Env(port=args.port, simSeed=args.seed, simArgs=sim_args)
    steps = 0
    rewards = []
    try:
        obs = env.reset()
        rnti_order = np.asarray(obs).reshape(5, 4)[:, 0].astype(int).tolist()
        if rnti_order[0] < 1 or rnti_order != sorted(set(rnti_order)):
            raise RuntimeError(f"ordre RNTI invalide : {rnti_order}")
        print(f"RNTI_WEIGHTS={dict(zip(rnti_order, action.tolist()))}", flush=True)
        print(f"OBS_SHAPE={np.shape(obs)} ACTION_SHAPE={env.action_space.shape}", flush=True)
        while True:
            obs, reward, done, info = env.step(action)
            steps += 1
            rewards.append(reward)
            rows = np.asarray(obs).reshape(5, 4)[:, 0].astype(int).tolist()
            if rows != rnti_order:
                raise RuntimeError(f"ordre RNTI modifie au pas {steps} : {rows}")
            if done:
                break
        print(f"DECISIONS={steps} DONE={done} ELAPSED_SECONDS={time.perf_counter()-start:.6f}", flush=True)
        r = np.asarray(rewards)
        print(f"REWARD_MEAN={r.mean():.6f} REWARD_STD={r.std():.6f} MIN={r.min():.6f} MAX={r.max():.6f} "
              f"NON_FINITE={(~np.isfinite(r)).sum()} ZERO={(r == 0).sum()}", flush=True)
        print(f"FINAL_INFO={info}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
