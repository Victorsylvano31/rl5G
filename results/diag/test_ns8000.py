"""Test a blanc de train_ppo_randomized_lowstd600k.py : 300 pas, sorties dans results/diag/test_ns8000."""
import sys
from pathlib import Path
OUT = Path(__file__).resolve().parent / "test_ns8000"
OUT.mkdir()
sys.path.insert(0, str(OUT.parents[2] / "python"))
import train_ppo_randomized_lowstd600k as t
make, log = t.make_ns3_env, t.RewardLogger
t.make_ns3_env = lambda **k: make(output_dir=str(OUT), **k)
t.RESULTS = OUT
class Stop(log):
    def _on_step(self):
        if self.num_timesteps == 1:
            m = self.model
            print("TEST n_steps", m.n_steps, "batch", m.batch_size, "n_envs", m.n_envs, "std", m.policy.log_std.exp().tolist(), "total", t.TOTAL_STEPS, flush=True)
        return super()._on_step() is not False and self.num_timesteps < 300
t.RewardLogger = Stop
t.save_curve = lambda *a: None
sys.argv = ["test", "--seed", "7999", "--port", "7970", "--n-steps", "8000", "--tag", "test_ns8000"]
t.main()
print("TEST OK", flush=True)
