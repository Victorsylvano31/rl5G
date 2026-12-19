"""Scenario B "real QoS": Gymnasium adapter for gsoc-nr-rl-sched-b (copy of ns3_gymnasium_wrapper.py).

Differences with ns3_gymnasium_wrapper.py (which stays unchanged):
  - the simulation is the program gsoc-nr-rl-sched-b, started directly from its executable (no
    "./ns3 run", hence no rebuild check at each reset), then ns3gym connects to it;
  - the observation has 9 values per UE (attribute ObservationFields = 9), normalized to [0, 1];
  - info["reward_info"] holds the components of the reward B sent by the scheduler (D, Jw, Jl, V, Vc, r).
"""
import contextlib
import os
import subprocess
import time

import gymnasium as gym
import numpy as np

ROOT = "/home/sylva/rl5g-project/ns3-opt"
PROGRAM = f"{ROOT}/build/contrib/nr/examples/ns3.49-gsoc-nr-rl-sched-b-optimized"
NUM_UES = 5
OBS_FIELDS = 9
# Columns: RNTI, priority of the main LC, HOL delay of the main LC (ms), average throughput (Mbit/s),
# MCS, delay budget of the main LC (ms), DL buffer (bytes), max HOL/budget over the active LCs, has a critical LC
COLUMNS = ("rnti", "priority", "hol_ms", "avg_tput", "mcs", "budget_ms", "buffer_bytes", "urgency", "critical")

# Defaults of scenario B, see rapport-B/DESIGN_B.md and REFERENCES_B.md
SCENARIO_B = {
    "--ueDistances": "20,60,120,200,300",
    "--beRateMbps": 7.0, "--beOnMs": 100.0, "--beOffMs": 100.0, "--bePacketSize": 1200, "--be5qi": 9,
    "--dcRateMbps": 1.0, "--dcPacketSize": 200, "--dc5qi": 82,
    "--rewardMode": 1, "--fairnessWindowSlots": 200, "--rewardJainPenalty": 1.0, "--rewardDelayPenalty": 1.0,
    "--obsFields": OBS_FIELDS,
}


def normalize_b(raw):
    """Map a (NUM_UES, 9) raw observation to [0, 1]."""
    raw = np.asarray(raw, dtype=np.float64).reshape(NUM_UES, OBS_FIELDS)
    out = np.empty_like(raw)
    out[:, 0] = raw[:, 0] / 5.0
    out[:, 1] = raw[:, 1] / 100.0
    out[:, 2] = raw[:, 2] / 1000.0
    out[:, 3] = raw[:, 3] / 30.0
    out[:, 4] = raw[:, 4] / 28.0
    out[:, 5] = raw[:, 5] / 300.0
    out[:, 6] = np.log1p(np.maximum(raw[:, 6], 0.0)) / np.log1p(1e7)
    out[:, 7] = raw[:, 7] / 2.0
    out[:, 8] = raw[:, 8]
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def parse_reward_info(text):
    """'D=..;Jw=..;Jl=..;V=..;Vc=..;r=..' -> dict of floats (empty dict if there is none)."""
    if not text or not isinstance(text, str):
        return {}
    out = {}
    for item in text.split(";"):
        if "=" in item:
            k, v = item.split("=", 1)
            out[k] = float(v)
    return out


def wait_for_old_simulation(port, timeout=30.0):
    """A simulation left on this port would send its messages to the new environment."""
    deadline = time.monotonic() + timeout
    while subprocess.run(["pgrep", "-f", "--", f"--openGymPort={port} "], capture_output=True).stdout:
        if time.monotonic() > deadline:
            raise RuntimeError(f"another simulation still uses port {port}")
        time.sleep(0.1)


class SimB:
    """One gsoc-nr-rl-sched-b process and its ns3gym connection."""

    def __init__(self, seed, flow_seed, port, tag, output_dir=f"{ROOT}/logs", sim_time=10.0, extra_args=None,
                 log_path=None):
        from ns3gym import ns3env

        if not port:
            raise ValueError("scenario B needs an explicit port")
        wait_for_old_simulation(port)
        args = dict(SCENARIO_B)
        args.update({"--simTime": f"{sim_time}s", "--simTag": tag, "--outputDir": output_dir,
                     "--ueLevelSchedulerType": "Ai", "--flowSeed": flow_seed})
        args.update(extra_args or {})
        # The trailing space of the port argument is matched by wait_for_old_simulation
        cmd = [PROGRAM, f"--openGymPort={port} ".strip(), f"--simSeed={seed}"] + [f"{k}={v}" for k, v in args.items()]
        self.cmd = cmd
        out = open(log_path, "a") if log_path else subprocess.DEVNULL
        self.proc = subprocess.Popen(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT if log_path else None)
        if log_path:
            out.close()
        try:
            self.env = ns3env.Ns3Env(port=port, startSim=False, simSeed=seed, simArgs={})
        except SystemExit as e:  # ns3gym exits with code 0 if the port is busy
            self.proc.kill()
            raise RuntimeError(f"ns3gym could not bind port {port}") from e

    def close(self):
        bridge = getattr(self.env, "ns3ZmqBridge", None)
        with contextlib.suppress(Exception):
            self.env.close()
        if bridge is not None:
            with contextlib.suppress(Exception):
                context = bridge.socket.context
                bridge.socket.close(linger=5000)
                context.term()
        try:
            self.proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()


def softmax(x):
    e = np.exp(x - np.max(x))
    return e / e.sum()


class Ns3GymnasiumWrapperB(gym.Env):
    """One episode is one simulation; row i and weight i belong to the i-th lowest RNTI."""

    metadata = {"render_modes": []}

    def __init__(self, sim_fn, action_scale=2.3):
        """sim_fn: returns a new SimB, called at each reset. action_scale: as ns3_gymnasium_wrapper.py."""
        self._sim_fn = sim_fn
        self._sim = None
        self._action_scale = action_scale
        self.observation_space = gym.spaces.Box(0.0, 1.0, (NUM_UES, OBS_FIELDS), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (NUM_UES,), np.float32)

    def _obs(self, obs):
        raw = np.asarray(obs, dtype=np.float32).reshape(NUM_UES, OBS_FIELDS)
        return normalize_b(raw), {"raw_obs": raw}

    def weights(self, action):
        action = np.clip(np.asarray(action, dtype=np.float64).reshape(NUM_UES), -1.0, 1.0)
        return softmax(self._action_scale * action).astype(np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.close()
        self._sim = self._sim_fn()
        return self._obs(self._sim.env.reset())

    def step(self, action):
        weights = self.weights(action)
        obs, reward, done, extra = self._sim.env.step(weights)
        if not np.isfinite(reward):
            raise RuntimeError(f"non-finite reward {reward}")
        obs, info = self._obs(obs)
        info["weights"] = weights
        info["reward_info"] = parse_reward_info(extra)
        return obs, float(reward), False, bool(done), info

    def close(self):
        if self._sim is not None:
            self._sim.close()
            self._sim = None
