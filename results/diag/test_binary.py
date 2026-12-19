"""Test a blanc de train_ppo_binary.py : 300 pas, sorties dans results/diag/test_binary."""
import sys
from pathlib import Path
OUT = Path(__file__).resolve().parent / "test_binary"
OUT.mkdir()
sys.path.insert(0, str(OUT.parents[2] / "python"))
from stable_baselines3.common.callbacks import BaseCallback
import train_ppo_binary as t
class Stop(BaseCallback):
    def _on_step(self):
        if self.num_timesteps == 1:
            print("TEST action_space", self.model.action_space, "n_steps", self.model.n_steps, "sample", self.model.predict(self.locals["new_obs"])[0], flush=True)
        return self.num_timesteps < 300
sys.argv = ["test", "--seed", "8999", "--port", "7975"]
t.main(results=OUT, make=lambda **k: t.make_ns3_env(output_dir=str(OUT), **k), stop_after=Stop())
print("TEST OK", flush=True)
