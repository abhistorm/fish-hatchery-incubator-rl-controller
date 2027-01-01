import numpy as np
import pytest

from hatchery_rl.agents import (
    DoubleQLearningAgent, FixedSchedulePolicy, GreedyLookaheadPolicy,
    ThresholdPolicy,
)
from hatchery_rl.discretization import STATE_SHAPE, discretize, n_states
from hatchery_rl.environment import HatcheryEnv, decode_action

BASE_OBS = {"hour": 12.0, "temp_c": 27.0, "do_mg_l": 7.0,
            "ammonia_mg_l": 0.2, "ph": 7.4, "development": 0.5, "ambient_c": 25.0}


def test_discretize_within_shape():
    state = discretize(BASE_OBS)
    assert len(state) == len(STATE_SHAPE)
    assert all(0 <= s < size for s, size in zip(state, STATE_SHAPE))


@pytest.mark.parametrize("temp", [15.0, 22.0, 26.0, 28.5, 31.0, 36.0])
def test_discretize_temp_extremes_in_range(temp):
    state = discretize({**BASE_OBS, "temp_c": temp})
    assert 0 <= state[0] < STATE_SHAPE[0]


def test_discretize_is_monotone_in_temperature():
    bins = [discretize({**BASE_OBS, "temp_c": t})[0] for t in (23, 25, 27, 29, 31)]
    assert bins == sorted(bins) and len(set(bins)) > 2


def test_n_states_matches_shape_product():
    assert n_states() == int(np.prod(STATE_SHAPE))


def test_fixed_schedule_heats_at_night_not_midday():
    policy = FixedSchedulePolicy()
    night = decode_action(policy.act({**BASE_OBS, "hour": 2.0}))
    midday = decode_action(policy.act({**BASE_OBS, "hour": 12.0}))
    assert night[0] == 1 and midday[0] == 0


def test_fixed_schedule_exchanges_twice_daily():
    policy = FixedSchedulePolicy()
    hours = [h for h in range(24)
             if decode_action(policy.act({**BASE_OBS, "hour": float(h)}))[2] == 1]
    assert hours == [8, 20]


def test_threshold_heats_when_cold_only():
    p = ThresholdPolicy()
    assert decode_action(p.act({**BASE_OBS, "temp_c": 24.0}))[0] == 1
    assert decode_action(p.act({**BASE_OBS, "temp_c": 27.0}))[0] == 0


def test_threshold_aerator_levels_follow_do():
    p = ThresholdPolicy()
    assert decode_action(p.act({**BASE_OBS, "do_mg_l": 4.0}))[1] == 2
    assert decode_action(p.act({**BASE_OBS, "do_mg_l": 5.5}))[1] == 1
    assert decode_action(p.act({**BASE_OBS, "do_mg_l": 8.0}))[1] == 0


def test_threshold_exchanges_on_high_ammonia():
    p = ThresholdPolicy()
    assert decode_action(p.act({**BASE_OBS, "ammonia_mg_l": 0.8}))[2] == 1
    assert decode_action(p.act(BASE_OBS))[2] == 0


def test_greedy_lookahead_returns_valid_action_and_heats_when_cold():
    env = HatcheryEnv("cold_snap", seed=0); obs = env.reset()
    env.temp = 23.0; obs = env.observation()
    action = GreedyLookaheadPolicy().act(obs, env)
    assert 0 <= action < 12
    assert decode_action(action)[0] == 1


def test_greedy_without_env_falls_back_to_threshold():
    action = GreedyLookaheadPolicy().act({**BASE_OBS, "temp_c": 24.0})
    assert decode_action(action)[0] == 1


def test_double_q_tables_shape():
    agent = DoubleQLearningAgent()
    assert agent.q1.shape == STATE_SHAPE + (12,)
    assert agent.q2.shape == agent.q1.shape


def test_double_q_update_moves_value_toward_reward():
    agent = DoubleQLearningAgent(alpha=0.5, seed=0)
    state, next_state = discretize(BASE_OBS), discretize({**BASE_OBS, "hour": 13.0})
    before = agent.q_mean[state][3]
    agent.update(state, 3, reward=10.0, next_state=next_state, done=True)
    assert agent.q_mean[state][3] > before
    assert agent.updates == 1


def test_double_q_learns_preferred_action():
    agent = DoubleQLearningAgent(alpha=0.5, seed=1)
    state = discretize(BASE_OBS)
    for _ in range(200):
        agent.update(state, 5, reward=5.0, next_state=state, done=True)
        agent.update(state, 2, reward=-5.0, next_state=state, done=True)
    assert agent.greedy_action(state) == 5


def test_epsilon_decay_endpoints():
    agent = DoubleQLearningAgent(epsilon_start=1.0, epsilon_end=0.05)
    assert agent.decay_epsilon(0, 100) == pytest.approx(1.0)
    assert agent.decay_epsilon(100, 100) == pytest.approx(0.05)
    assert 0.05 < agent.decay_epsilon(50, 100) < 1.0


def test_behaviour_action_valid_and_explores():
    agent = DoubleQLearningAgent(seed=2)
    agent.epsilon = 1.0
    actions = {agent.behaviour_action(discretize(BASE_OBS)) for _ in range(200)}
    assert all(0 <= a < 12 for a in actions)
    assert len(actions) > 6  # exploring, not stuck on one action


def test_greedy_act_is_deterministic():
    agent = DoubleQLearningAgent(seed=0)
    assert agent.act(BASE_OBS) == agent.act(BASE_OBS)


def test_visited_fraction_grows_with_updates():
    agent = DoubleQLearningAgent(seed=0)
    assert agent.visited_fraction() == 0.0
    state = discretize(BASE_OBS)
    agent.update(state, 0, 1.0, state, done=False)
    assert agent.visited_fraction() > 0.0


def test_guardrail_rescues_overheating_tank():
    from hatchery_rl.agents import GuardedPolicy
    class DoNothing:
        def act(self, obs, env=None):
            return 0
    guarded = GuardedPolicy(DoNothing())
    heater, aerator, exchange = decode_action(
        guarded.act({**BASE_OBS, "temp_c": 31.0, "do_mg_l": 4.0}))
    assert heater == 0 and aerator == 2 and exchange == 1
    assert guarded.overrides == 1


def test_guardrail_heats_cold_and_exchanges_on_ammonia():
    from hatchery_rl.agents import GuardedPolicy
    class DoNothing:
        def act(self, obs, env=None):
            return 0
    guarded = GuardedPolicy(DoNothing())
    assert decode_action(guarded.act({**BASE_OBS, "temp_c": 23.0}))[0] == 1
    assert decode_action(guarded.act({**BASE_OBS, "ammonia_mg_l": 1.2}))[2] == 1


def test_guardrail_passes_through_in_band_state():
    from hatchery_rl.agents import GuardedPolicy
    class Fixed:
        def act(self, obs, env=None):
            return 6
    guarded = GuardedPolicy(Fixed())
    assert guarded.act(BASE_OBS) == 6
    assert guarded.overrides == 0
