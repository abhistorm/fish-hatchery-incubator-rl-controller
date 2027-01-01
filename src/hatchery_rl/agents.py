"""Controllers: Double Q-learning (from scratch, NumPy) plus baselines.

Every policy exposes ``act(obs, env=None) -> action_index`` so evaluation can
treat learned and hand-written controllers identically. The greedy lookahead
is a privileged model-based baseline: it uses the true simulator dynamics
(deterministically) to score each action, which the RL agent never sees.
"""
from __future__ import annotations

import numpy as np

from .discretization import STATE_SHAPE, discretize
from .environment import (N_ACTIONS, HatcheryEnv, decode_action,
                          encode_action, stress_deviations)


class FixedSchedulePolicy:
    """Clock-only schedule: heat at night, aerate, exchange twice a day."""

    name = "Fixed schedule"

    def act(self, obs: dict, env: HatcheryEnv | None = None) -> int:
        hour = int(obs["hour"]) % 24
        heater = 1 if hour < 6 or hour >= 20 else 0
        aerator = 2 if hour < 6 else 1
        exchange = 1 if hour in (8, 20) else 0
        return encode_action(heater, aerator, exchange)


class ThresholdPolicy:
    """Hand-tuned thermostat / aerator / exchange rule."""

    name = "Threshold rule"

    def __init__(self, temp_on: float = 26.8, temp_off: float = 28.0,
                 do_low: float = 6.0, do_critical: float = 5.0,
                 ammonia_exchange: float = 0.45):
        self.temp_on, self.temp_off = temp_on, temp_off
        self.do_low, self.do_critical = do_low, do_critical
        self.ammonia_exchange = ammonia_exchange

    def act(self, obs: dict, env: HatcheryEnv | None = None) -> int:
        heater = 1 if obs["temp_c"] < self.temp_on else 0
        if obs["do_mg_l"] < self.do_critical:
            aerator = 2
        elif obs["do_mg_l"] < self.do_low:
            aerator = 1
        else:
            aerator = 0
        exchange = 1 if (obs["ammonia_mg_l"] > self.ammonia_exchange
                         or obs["temp_c"] > self.temp_off) else 0
        return encode_action(heater, aerator, exchange)


def _heuristic_value(obs: dict) -> float:
    """Shaped value of a state: penalise band excursions and near-misses."""
    dev = stress_deviations(obs["temp_c"], obs["do_mg_l"], obs["ammonia_mg_l"], obs["ph"])
    value = -(6.0 * dev["temp"] + 5.0 * dev["do"] + 7.0 * dev["ammonia"] + 3.0 * dev["ph"])
    value -= 3.0 * max(0.0, 26.2 - obs["temp_c"])      # approaching cold edge
    value -= 3.0 * max(0.0, obs["temp_c"] - 27.8)      # approaching hot edge
    value -= 1.2 * max(0.0, 6.0 - obs["do_mg_l"])      # approaching low DO
    value -= 4.0 * max(0.0, obs["ammonia_mg_l"] - 0.35)
    return value


class GreedyLookaheadPolicy:
    """Privileged one-step model-based lookahead (oracle-style baseline)."""

    name = "Greedy lookahead (privileged)"

    def act(self, obs: dict, env: HatcheryEnv | None = None) -> int:
        if env is None:
            return ThresholdPolicy().act(obs)
        best_action, best_score = 0, -float("inf")
        for action in range(N_ACTIONS):
            clone = env.clone()
            next_obs, reward, _, _ = clone.step(action)
            score = reward + _heuristic_value(next_obs)
            if score > best_score:
                best_action, best_score = action, score
        return best_action


class DoubleQLearningAgent:
    """Tabular Double Q-learning, implemented from scratch with NumPy."""

    name = "Double Q-learning (RL)"

    def __init__(self, alpha: float = 0.20, gamma: float = 0.98,
                 epsilon_start: float = 1.0, epsilon_end: float = 0.05,
                 seed: int = 0):
        self.alpha, self.gamma = alpha, gamma
        self.alpha_start, self.alpha_end = alpha, 0.04
        self.epsilon_start, self.epsilon_end = epsilon_start, epsilon_end
        self.epsilon = epsilon_start
        self.rng = np.random.default_rng(seed)
        shape = STATE_SHAPE + (N_ACTIONS,)
        self.q1 = np.zeros(shape, dtype=np.float64)
        self.q2 = np.zeros(shape, dtype=np.float64)
        self.updates = 0

    @property
    def q_mean(self) -> np.ndarray:
        return 0.5 * (self.q1 + self.q2)

    def greedy_action(self, state: tuple) -> int:
        return int(np.argmax(self.q1[state] + self.q2[state]))

    def act(self, obs: dict, env: HatcheryEnv | None = None) -> int:
        """Greedy action (used for evaluation)."""
        return self.greedy_action(discretize(obs))

    def behaviour_action(self, state: tuple) -> int:
        """Epsilon-greedy action (used while training)."""
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(N_ACTIONS))
        return self.greedy_action(state)

    def update(self, state: tuple, action: int, reward: float,
               next_state: tuple, done: bool) -> float:
        """One Double Q update; returns the TD error."""
        if self.rng.random() < 0.5:
            qa, qb = self.q1, self.q2
        else:
            qa, qb = self.q2, self.q1
        best_next = int(np.argmax(qa[next_state]))
        target = reward if done else reward + self.gamma * qb[next_state][best_next]
        td_error = target - qa[state + (action,)]
        qa[state + (action,)] += self.alpha * td_error
        self.updates += 1
        return float(td_error)

    def decay_epsilon(self, episode: int, total_episodes: int) -> float:
        # Epsilon reaches its floor at 70% of training so the final phase
        # consolidates a near-greedy policy; alpha decays alongside it.
        frac = min(1.0, episode / max(1, total_episodes))
        eps_frac = min(1.0, episode / max(1.0, 0.7 * total_episodes))
        self.epsilon = self.epsilon_start + eps_frac * (self.epsilon_end - self.epsilon_start)
        self.alpha = self.alpha_start + frac * (self.alpha_end - self.alpha_start)
        return self.epsilon

    def visited_fraction(self) -> float:
        visited = np.any((self.q1 != 0) | (self.q2 != 0), axis=-1)
        return float(visited.mean())


class GuardedPolicy:
    """Wrap any policy with hard safety guardrails.

    Pure tabular RL has no opinion in states it never visited (all Q-values
    tie at zero), which is exactly what happens in the untrained heatwave
    regime. These overrides are the standard engineering mitigation: never
    heat an overheating tank, always aerate critically low oxygen, always
    exchange on extreme ammonia, always heat a dangerously cold tank.
    """

    name = "Double Q-learning + safety guardrails"

    def __init__(self, base_policy):
        self.base = base_policy
        self.overrides = 0

    def act(self, obs: dict, env: HatcheryEnv | None = None) -> int:
        heater, aerator, exchange = decode_action(self.base.act(obs, env))
        original = (heater, aerator, exchange)
        if obs["temp_c"] >= 29.0:
            heater, exchange = 0, 1
            aerator = max(aerator, 2 if obs["do_mg_l"] < 6.0 else 1)
        if obs["do_mg_l"] <= 4.5:
            aerator = 2
        if obs["temp_c"] <= 24.5:
            heater = 1
        if obs["ammonia_mg_l"] >= 0.8:
            exchange = 1
        if (heater, aerator, exchange) != original:
            self.overrides += 1
        return encode_action(heater, aerator, exchange)
