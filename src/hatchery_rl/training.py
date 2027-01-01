"""Training loop for the Double Q-learning controller."""
from __future__ import annotations

import numpy as np

from .agents import DoubleQLearningAgent
from .config import TRAIN_REGIMES
from .discretization import discretize
from .environment import HatcheryEnv


def train_agent(episodes: int = 2500, seed: int = 42,
                train_regimes: tuple[str, ...] = TRAIN_REGIMES,
                agent: DoubleQLearningAgent | None = None) -> tuple[DoubleQLearningAgent, dict]:
    """Train across a mixture of regimes (heatwave regime stays held out).

    Returns the agent and a history dict of per-episode reward, survival,
    hatch proxy, energy, and epsilon.
    """
    if episodes <= 0:
        raise ValueError("episodes must be positive")
    agent = agent or DoubleQLearningAgent(seed=seed)
    rng = np.random.default_rng(seed)
    history: dict[str, list[float]] = {
        "episode_reward": [], "survival": [], "hatch_proxy": [],
        "energy_kwh": [], "epsilon": [], "regime_index": [],
    }
    for ep in range(episodes):
        agent.decay_epsilon(ep, episodes)
        regime = train_regimes[int(rng.integers(len(train_regimes)))]
        env = HatcheryEnv(regime, seed=int(rng.integers(0, 1_000_000)))
        obs = env.reset()
        state = discretize(obs)
        total_reward, done, info = 0.0, False, {}
        while not done:
            action = agent.behaviour_action(state)
            obs, reward, done, info = env.step(action)
            next_state = discretize(obs)
            agent.update(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward
        history["episode_reward"].append(total_reward)
        history["survival"].append(info["survival"])
        history["hatch_proxy"].append(info["hatch_proxy"])
        history["energy_kwh"].append(info["energy_kwh"])
        history["epsilon"].append(agent.epsilon)
        history["regime_index"].append(float(train_regimes.index(regime)))
    return agent, history


def moving_average(values: list[float] | np.ndarray, window: int = 50) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return arr
    window = max(1, min(window, len(arr)))
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode="valid")
