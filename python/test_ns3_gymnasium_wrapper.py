"""Tests of the Gymnasium adapter with a fake legacy environment (no simulation)."""
import gymnasium as gym
import numpy as np
import pytest
from stable_baselines3.common.env_checker import check_env

from ns3_gymnasium_wrapper import Ns3GymnasiumWrapper


class FakeNs3Env:
    """Legacy Gym API: reset() -> obs, step() -> (obs, reward, done, info)."""

    def __init__(self, episode_length=3, hol=500.0):
        self.episode_length = episode_length
        self.hol = hol
        self.actions = []
        self.closed = False

    def _obs(self):
        return [[rnti, 50.0, self.hol, 30.0] for rnti in range(1, 6)]

    def reset(self):
        return self._obs()

    def step(self, action):
        self.actions.append(action)
        return self._obs(), np.float32(1.5), len(self.actions) >= self.episode_length, {}

    def close(self):
        self.closed = True


def test_sb3_check_env():
    check_env(Ns3GymnasiumWrapper(FakeNs3Env), warn=True)


def test_spaces():
    env = Ns3GymnasiumWrapper(FakeNs3Env)
    for space, shape, low in ((env.observation_space, (5, 4), 0.0), (env.action_space, (5,), -1.0)):
        assert isinstance(space, gym.spaces.Box)
        assert space.shape == shape and space.dtype == np.float32
        assert (space.low == low).all() and (space.high == 1.0).all()


def test_reset_and_step_api():
    env = Ns3GymnasiumWrapper(FakeNs3Env)
    obs, info = env.reset(seed=1)
    assert env.observation_space.contains(obs) and isinstance(info, dict)
    for expected_end in (False, False, True):
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        assert env.observation_space.contains(obs) and isinstance(info, dict)
        assert type(reward) is float and reward == 1.5
        assert terminated is False and truncated is expected_end


def test_observation_normalization():
    obs, info = Ns3GymnasiumWrapper(FakeNs3Env).reset()
    np.testing.assert_allclose(obs[0], [0.2, 0.5, 0.5, 0.5])
    np.testing.assert_allclose(info["raw_obs"][0], [1, 50, 500, 30])


def test_observation_bounds_are_configurable_and_clipped():
    env = Ns3GymnasiumWrapper(
        lambda: FakeNs3Env(hol=65535.0), obs_low=(0, 60, 0, 0), obs_high=(10, 100, 100, 120)
    )
    obs, _ = env.reset()
    np.testing.assert_allclose(obs[4], [0.5, 0.0, 1.0, 0.25])
    assert env.observation_space.contains(obs)


def test_invalid_bounds():
    with pytest.raises(ValueError):
        Ns3GymnasiumWrapper(FakeNs3Env, obs_low=(0, 0, 0, 0), obs_high=(5, 0, 1, 1))


@pytest.mark.parametrize("action", [[0] * 5, [1, -1, -1, -1, -1], [-1] * 5, [9, -9, 0, 0, 0]])
def test_action_softmax(action):
    fake = FakeNs3Env()
    env = Ns3GymnasiumWrapper(lambda: fake)
    env.reset()
    env.step(np.asarray(action, dtype=np.float32))
    sent = fake.actions[0]
    assert sent.shape == (5,) and sent.dtype == np.float32
    assert (sent > 0).all() and (sent <= 1).all()
    assert sent.sum() == pytest.approx(1.0, abs=1e-6)
    assert sent.max() / sent.min() <= np.exp(2) * (1 + 1e-5)
    assert sent.argmax() == np.argmax(action)


def test_each_reset_starts_a_new_simulation():
    created = []

    def env_fn():
        created.append(FakeNs3Env())
        return created[-1]

    env = Ns3GymnasiumWrapper(env_fn)
    env.reset()
    env.reset()
    assert len(created) == 2 and created[0].closed and not created[1].closed
