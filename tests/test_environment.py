import pytest

from hatchery_rl.config import REGIMES, TRAIN_REGIMES, get_regime
from hatchery_rl.environment import (
    HatcheryEnv, decode_action, do_saturation, encode_action, in_band,
    stress_deviations,
)


def test_all_regimes_exist():
    assert set(REGIMES) == {"normal", "cold_snap", "high_stocking", "heatwave_low_oxygen"}


def test_heatwave_is_held_out_of_training():
    assert "heatwave_low_oxygen" not in TRAIN_REGIMES


def test_unknown_regime_raises():
    with pytest.raises(ValueError):
        get_regime("moon")


def test_action_round_trip_all_12():
    for a in range(12):
        assert encode_action(*decode_action(a)) == a


@pytest.mark.parametrize("bad", [-1, 12, 100])
def test_decode_rejects_out_of_range(bad):
    with pytest.raises(ValueError):
        decode_action(bad)


@pytest.mark.parametrize("bad", [(2, 0, 0), (0, 3, 0), (0, 0, 2)])
def test_encode_rejects_invalid(bad):
    with pytest.raises(ValueError):
        encode_action(*bad)


def test_reset_is_deterministic_for_same_seed():
    a, b = HatcheryEnv("normal", seed=7), HatcheryEnv("normal", seed=7)
    assert a.reset() == b.reset()
    for _ in range(10):
        assert a.step(6)[:3] == b.step(6)[:3]


def test_different_seeds_diverge():
    a, b = HatcheryEnv("normal", seed=1), HatcheryEnv("normal", seed=2)
    a.reset(); b.reset()
    rewards_a = [a.step(0)[1] for _ in range(20)]
    rewards_b = [b.step(0)[1] for _ in range(20)]
    assert rewards_a != rewards_b


def test_observation_keys():
    obs = HatcheryEnv().reset()
    assert {"hour", "temp_c", "do_mg_l", "ammonia_mg_l", "ph",
            "development", "ambient_c"} <= set(obs)


def test_heater_warms_relative_to_no_heater():
    warm, cold = HatcheryEnv("cold_snap", seed=3), HatcheryEnv("cold_snap", seed=3)
    warm.reset(); cold.reset()
    for _ in range(24):
        warm.step(encode_action(1, 0, 0)); cold.step(encode_action(0, 0, 0))
    assert warm.temp > cold.temp + 1.0


def test_aerator_raises_do():
    aer, still = HatcheryEnv("normal", seed=3), HatcheryEnv("normal", seed=3)
    aer.reset(); still.reset()
    for _ in range(12):
        aer.step(encode_action(0, 2, 0)); still.step(encode_action(0, 0, 0))
    assert aer.do > still.do


def test_exchange_reduces_ammonia():
    flushed, kept = HatcheryEnv("high_stocking", seed=3), HatcheryEnv("high_stocking", seed=3)
    flushed.reset(); kept.reset()
    for _ in range(24):
        flushed.step(encode_action(0, 1, 1)); kept.step(encode_action(0, 1, 0))
    assert flushed.ammonia < kept.ammonia


def test_energy_accounting():
    env = HatcheryEnv("normal", seed=0); env.reset()
    _, _, _, info = env.step(encode_action(1, 2, 1))
    assert info["step_energy_kwh"] == pytest.approx(1.2 + 0.7 + 0.4)
    assert info["energy_kwh"] == pytest.approx(2.3)
    assert info["exchange_hours"] == 1


def test_state_bounds_hold_under_extreme_actions():
    env = HatcheryEnv("heatwave_low_oxygen", seed=5); env.reset()
    done = False
    while not done:
        obs, _, done, _ = env.step(encode_action(1, 2, 1))
        assert 15.0 <= obs["temp_c"] <= 36.0
        assert 0.5 <= obs["do_mg_l"] <= 12.0
        assert 0.0 <= obs["ammonia_mg_l"] <= 3.0
        assert 6.2 <= obs["ph"] <= 8.6


def test_episode_ends_after_episode_hours():
    env = HatcheryEnv("normal", seed=0, episode_hours=10); env.reset()
    dones = [env.step(0)[2] for _ in range(10)]
    assert dones == [False] * 9 + [True]


def test_step_after_done_raises():
    env = HatcheryEnv("normal", seed=0, episode_hours=2); env.reset()
    env.step(0); env.step(0)
    with pytest.raises(RuntimeError):
        env.step(0)


def test_survival_and_hatch_are_probabilities():
    env = HatcheryEnv("heatwave_low_oxygen", seed=9); env.reset()
    done = False
    while not done:
        _, _, done, info = env.step(0)
    assert 0.0 < info["survival"] <= 1.0
    assert 0.0 <= info["hatch_proxy"] <= 1.0


def test_neglect_hurts_survival_vs_threshold_care():
    from hatchery_rl.agents import ThresholdPolicy
    neglected = HatcheryEnv("cold_snap", seed=4); obs = neglected.reset()
    done = False
    while not done:
        obs, _, done, info_bad = neglected.step(0)
    cared = HatcheryEnv("cold_snap", seed=4); obs = cared.reset()
    policy, done = ThresholdPolicy(), False
    while not done:
        obs, _, done, info_good = cared.step(policy.act(obs, cared))
    assert info_good["survival"] > info_bad["survival"]


def test_do_saturation_falls_with_temperature():
    assert do_saturation(20) > do_saturation(30)


def test_stress_deviations_zero_inside_band():
    assert all(v == 0 for v in stress_deviations(27, 7, 0.2, 7.4).values())
    assert in_band(27, 7, 0.2, 7.4)


@pytest.mark.parametrize("args,key", [
    ((24, 7, 0.2, 7.4), "temp"), ((30, 7, 0.2, 7.4), "temp"),
    ((27, 4, 0.2, 7.4), "do"), ((27, 7, 0.9, 7.4), "ammonia"),
    ((27, 7, 0.2, 6.0), "ph"),
])
def test_stress_deviations_detect_each_excursion(args, key):
    assert stress_deviations(*args)[key] > 0
    assert not in_band(*args)


def test_heatwave_ambient_hotter_during_window():
    env = HatcheryEnv("heatwave_low_oxygen", seed=0)
    assert env.ambient_temp(150, noisy=False) > env.ambient_temp(30, noisy=False) + 2.0


def test_clone_is_independent_and_noiseless():
    env = HatcheryEnv("normal", seed=1); env.reset(); env.step(0)
    clone = env.clone()
    hour_before, temp_before = env.hour, env.temp
    clone.step(encode_action(1, 2, 1))
    assert env.hour == hour_before and env.temp == temp_before
    assert clone.noise_scale == 0.0


def test_development_progresses():
    from hatchery_rl.agents import ThresholdPolicy
    env = HatcheryEnv("normal", seed=0); obs = env.reset()
    policy = ThresholdPolicy()
    for _ in range(48):
        obs, _, _, _ = env.step(policy.act(obs, env))
    assert env.development > 0.1
