#!/usr/bin/env python3
"""C5: CMA-ES on the 3-parameter rule a_i = tanh(T1*urgency_i + T2*(1 - tput_i/mean tput) + T3), applied
as a residual correction of TdmaPF (DlSortMode 3, weight exp(ln2 * a)).

urgency_i = max over the active LCs of HOL/budget (observation column 7); tput_i = average throughput
(column 3). Fitness = mean reward B over 3 optimisation episodes (flowSeed = simSeed in 555001..555003,
disjoint from the evaluation set), common to all candidates. One candidate per worker and port.
  cmaes_C.py --port-base 7700 --popsize 8 --generations 15
Writes results/B/cmaes_C_history.csv (one row per candidate) and prints the best theta.
"""
import argparse
import csv
import multiprocessing as mp

import numpy as np

OPT_SEEDS = (555001, 555002, 555003)


def fitness(job):
    theta, port, tag = job
    from evaluate_C import play_c, rule_policy
    rewards = [play_c(rule_policy(theta), s, s, port, f"{tag}_s{s}")["mean_reward"] for s in OPT_SEEDS]
    return float(np.mean(rewards))


def main():
    import cma

    from evaluate_B import RESULTS

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--port-base", type=int, required=True)
    parser.add_argument("--popsize", type=int, default=8)
    parser.add_argument("--generations", type=int, default=15)
    parser.add_argument("--sigma0", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    out = RESULTS / "cmaes_C_history.csv"
    if out.exists():
        parser.error(f"{out} exists")
    es = cma.CMAEvolutionStrategy([0.0, 0.0, 0.0], args.sigma0,
                                  {"popsize": args.popsize, "seed": args.seed, "bounds": [-3, 3]})
    best = (-np.inf, None)
    with mp.get_context("spawn").Pool(args.popsize) as pool, open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["generation", "candidate", "t1", "t2", "t3", "mean_reward"])
        # Generation 0: theta = 0 (a = 0, i.e. TdmaPF) as the reference on the same episodes
        ref = fitness(([0.0, 0.0, 0.0], args.port_base, "C_cma_ref"))
        w.writerow([0, -1, 0, 0, 0, f"{ref:.6f}"])
        print(f"REF theta=0 mean_reward={ref:.6f}", flush=True)
        for g in range(1, args.generations + 1):
            xs = es.ask()
            jobs = [(list(map(float, x)), args.port_base + i, f"C_cma_g{g}_i{i}") for i, x in enumerate(xs)]
            ys = pool.map(fitness, jobs)
            es.tell(xs, [-y for y in ys])
            for i, (x, y) in enumerate(zip(xs, ys)):
                w.writerow([g, i, *[f"{v:.6f}" for v in x], f"{y:.6f}"])
                if y > best[0]:
                    best = (y, list(map(float, x)))
            f.flush()
            print(f"GEN {g} best_gen={max(ys):.6f} mean_gen={np.mean(ys):.6f} best_all={best[0]:.6f} "
                  f"theta_best={np.round(best[1], 4).tolist()} mean_es={np.round(es.mean, 4).tolist()}", flush=True)
    print(f"BEST theta={best[1]} mean_reward={best[0]:.6f} (ref theta=0: {ref:.6f})", flush=True)


if __name__ == "__main__":
    main()
