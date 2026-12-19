"""Gymnasium adapter (SB3 compatible) for the legacy-Gym ns3-gym TDMA-AI scheduler."""
import contextlib
import subprocess
import time

import gymnasium as gym
import numpy as np

ROOT = "/home/sylva/rl5g-project/ns3-opt"
# ns3gym runs the program named after the current directory.
EXAMPLE_DIR = f"{ROOT}/contrib/nr/examples/gsoc-nr-rl-based-sched"
NUM_UES = 5
# Columns of an observation row: RNTI, priority, head-of-line delay (ms), average throughput (Mbit/s)
OBS_LOW = (0.0, 0.0, 0.0, 0.0)
OBS_HIGH = (5.0, 100.0, 1000.0, 60.0)


def wait_for_old_simulation(port, timeout=30.0):
    """A simulation left on this port would send its messages to the new environment."""
    deadline = time.monotonic() + timeout
    while subprocess.run(["pgrep", "-f", "--", f"--openGymPort={port} "], capture_output=True).stdout:
        if time.monotonic() > deadline:
            raise RuntimeError(f"another simulation still uses port {port}")
        time.sleep(0.1)


def make_ns3_env(
    scenario=1, seed=3002, sim_time=10.0, tag="ppo", output_dir=f"{ROOT}/logs", port=0,
    shuffle_flows=False,
):
    """Start one simulation (scenario 0: saturation, 1: medium load). Port 0 is any free port.

    shuffle_flows: draw from the seed which 2 UEs receive two flows, instead of UEs 2 and 4.
    """
    from ns3gym import ns3env

    if port:
        wait_for_old_simulation(port)
    sim_args = {
        "--ueNum": NUM_UES, "--logging": False, "--priorityTrafficScenario": scenario,
        "--simTime": sim_time, "--numerology": 0, "--centralFrequency": 4e9,
        "--bandwidth": 10e6, "--totalTxPower": 43, "--simTag": tag,
        "--outputDir": output_dir, "--enableOfdma": False, "--enableLcLevelQos": False,
        "--ueLevelSchedulerType": "Ai", "--enablePdcpDiscarding": False,
        "--shuffleFlows": shuffle_flows,
    }
    with contextlib.chdir(EXAMPLE_DIR):
        try:
            return ns3env.Ns3Env(port=port, simSeed=seed, simArgs=sim_args)
        except SystemExit as e:  # ns3gym exits with code 0 if the port is busy
            raise RuntimeError(f"ns3gym could not bind port {port}") from e


def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()


class Ns3GymnasiumWrapper(gym.Env):
    """One episode is one simulation; row i and weight i belong to the i-th lowest RNTI."""

    metadata = {"render_modes": []}

    def __init__(self, env_fn=make_ns3_env, obs_low=OBS_LOW, obs_high=OBS_HIGH, action_scale=1.0):
        """
        env_fn: creates the legacy environment, called at each reset.
        obs_low, obs_high: per-column bounds mapped to 0 and 1; values outside are clipped.
        action_scale: multiplies the action before the softmax. The largest ratio between two
            weights is exp(2 * action_scale), i.e. 7.4 by default.
        """
        self._env_fn = env_fn
        self._env = None
        self._low = np.asarray(obs_low, dtype=np.float32)
        self._high = np.asarray(obs_high, dtype=np.float32)
        if self._low.shape != (4,) or self._high.shape != (4,) or not (self._high > self._low).all():
            raise ValueError("obs_low and obs_high need 4 values each, with obs_low < obs_high")
        self._action_scale = action_scale
        self.observation_space = gym.spaces.Box(0.0, 1.0, (NUM_UES, 4), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (NUM_UES,), np.float32)

    def _normalize(self, obs):
        raw = np.asarray(obs, dtype=np.float32).reshape(NUM_UES, 4)
        return np.clip((raw - self._low) / (self._high - self._low), 0.0, 1.0), {"raw_obs": raw}

    def weights(self, action):
        """Map an action in [-1, 1] to positive weights whose sum is 1."""
        action = np.clip(np.asarray(action, dtype=np.float64).reshape(NUM_UES), -1.0, 1.0)
        return softmax(self._action_scale * action).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        """Start a new simulation. Its seed is set by env_fn, not by the seed argument."""
        super().reset(seed=seed)
        self.close()
        self._env = self._env_fn()
        return self._normalize(self._env.reset())

    def step(self, action):
        weights = self.weights(action)
        obs, reward, done, _ = self._env.step(weights)
        obs, info = self._normalize(obs)
        info["weights"] = weights
        # The simulation only stops at its time limit, which is a truncation
        return obs, float(reward), False, bool(done), info

    def close(self):
        if self._env is not None:
            bridge = getattr(self._env, "ns3ZmqBridge", None)
            self._env.close()
            self._env = None
            if bridge is not None:
                # ns3gym leaves its socket open, which would keep the port busy
                context = bridge.socket.context
                bridge.socket.close(linger=5000)
                context.term()
