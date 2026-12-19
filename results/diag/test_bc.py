"""Test a blanc de train_ppo_binary_bc.py : imitation + evaluation t=0 + 300 pas PPO, sorties dans results/diag/test_bc."""
import sys
from pathlib import Path
OUT = Path(__file__).resolve().parent / "test_bc"
OUT.mkdir()
sys.path.insert(0, str(OUT.parents[2] / "python"))
from stable_baselines3.common.callbacks import BaseCallback
import train_ppo_binary_bc as t
t.save_curve = lambda *a, **k: None  # courbe lissee sur 2000 pas : sans objet pour 300 pas
class Stop(BaseCallback):
    def _on_step(self):
        return self.num_timesteps < 300
sys.argv = ["test", "--seed", "8998", "--port", "7976", "--gamma", "0", "--diag", str(OUT.parent)]
t.main(results=OUT, make=lambda **k: t.make_ns3_env(output_dir=str(OUT), **k), stop_after=Stop())
print("TEST OK", flush=True)
