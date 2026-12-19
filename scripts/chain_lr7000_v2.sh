#!/bin/bash
# Attend la fin de lowstd6001, la controle, puis lance 7001 et 7002 (n_steps=8000) et 7003 (n_steps=20000), 600k pas.
cd ~/rl5g-project/ns3-opt || exit 1
L=~/rl5g-project/logs; P=~/rl5g-project/venv-rl/bin/python
echo "$(date) CHAIN attente de lowstd6001"
while tmux has-session -t =lowstd6001 2>/dev/null; do sleep 60; done
echo "$(date) CHAIN lowstd6001 terminee, controle"
if grep -E "Traceback|interrupted by the user" $L/ppo_lowstd_5ue_seed6001.log $L/ppo_lowstd_5ue_seed6001_final_eval.log; then
    echo "$(date) CHAIN ANNULEE : erreur dans les logs de 6001"; exit 1
fi
if ! $P -B - <<'PY'
import csv, sys
import numpy as np
from stable_baselines3 import PPO
R = "results/"
r = np.load(R + "ppo_checkpoints/rewards_ppo_lowstd_5ue_seed6001.npy")
m = PPO.load(R + "ppo_lowstd_5ue_seed6001_model.zip", device="cpu")
ev = [float(x["mean_reward"]) for x in csv.DictReader(open(R + "randomized_ppo_lowstd_5ue_seed6001_model.csv"))]
std = m.policy.log_std.exp().detach().numpy()
ok = len(r) >= 100_000 and np.isfinite(r).all() and len(ev) == 11 and np.isfinite(ev).all() \
    and all(np.isfinite(p.detach().numpy()).all() for p in m.policy.parameters()) and std.max() < 10
print("CHECK steps", len(r), "std", std, "eval mean", ev[-1], "ok", ok)
sys.exit(not ok)
PY
then
    echo "$(date) CHAIN ANNULEE : 6001 plantee ou divergente"; exit 1
fi
for i in 1 2 3; do
    s=700$i; ns=8000; [ $i = 3 ] && ns=20000; t=ppo_lowstd600k_ns${ns}_5ue; n=${t}_seed$s
    tmux new-session -d -s lr$s -c "$PWD" "$P -u python/train_ppo_randomized_lowstd600k.py --seed $s --port 791$i --n-steps $ns --tag $t > $L/$n.log 2>&1 && $P -u python/evaluate_randomized.py results/${n}_model.zip --port 796$i > $L/${n}_final_eval.log 2>&1"
    echo "$(date) CHAIN lr$s lancee, n_steps=$ns"
    sleep 10
done
tmux ls
