import numpy as np
import pytest

from hatchery_rl.agents import ThresholdPolicy
from hatchery_rl.cli import build_parser, main
from hatchery_rl.evaluation import (
    METRIC_KEYS, evaluate_policy, format_results_table, run_episode,
)
from hatchery_rl.plotting import (
    plot_regime_comparison, plot_training_curve, plot_trajectories,
)
from hatchery_rl.training import moving_average, train_agent


def test_short_training_history_lengths():
    agent, history = train_agent(episodes=5, seed=0)
    assert len(history["episode_reward"]) == 5
    assert agent.updates == 5 * 336


def test_training_rejects_nonpositive_episodes():
    with pytest.raises(ValueError):
        train_agent(episodes=0)


def test_training_is_reproducible_with_seed():
    _, h1 = train_agent(episodes=4, seed=11)
    _, h2 = train_agent(episodes=4, seed=11)
    assert h1["episode_reward"] == h2["episode_reward"]


def test_moving_average_values():
    assert list(moving_average([1, 2, 3, 4], window=2)) == [1.5, 2.5, 3.5]
    assert len(moving_average([], window=5)) == 0
    assert list(moving_average([2, 4], window=50)) == [3.0]


def test_run_episode_metric_keys_and_ranges():
    metrics, traj = run_episode(ThresholdPolicy(), "normal", seed=1000,
                                record_trajectory=True)
    assert set(METRIC_KEYS) <= set(metrics)
    assert 0.0 <= metrics["in_band_pct"] <= 100.0
    assert metrics["energy_kwh"] >= 0
    assert len(traj) == 336


def test_evaluate_policy_aggregates_seeds():
    results = evaluate_policy(ThresholdPolicy(), regimes=("normal", "cold_snap"),
                              seeds=[1000, 1001, 1002])
    assert set(results) == {"normal", "cold_snap"}
    assert results["normal"]["n_episodes"] == 3
    assert all(np.isfinite(v) for v in results["normal"].values())


def test_threshold_beats_neglect_on_reward():
    class DoNothing:
        name = "do nothing"
        def act(self, obs, env=None):
            return 0
    good = evaluate_policy(ThresholdPolicy(), regimes=("cold_snap",), seeds=[1000, 1001])
    bad = evaluate_policy(DoNothing(), regimes=("cold_snap",), seeds=[1000, 1001])
    assert good["cold_snap"]["total_reward"] > bad["cold_snap"]["total_reward"]


def test_format_results_table_markdown():
    results = {"P": {"normal": {k: 1.0 for k in METRIC_KEYS}}}
    table = format_results_table(results)
    assert table.startswith("| Policy |")
    assert "| P | normal |" in table


def test_plots_are_created(tmp_path):
    _, history = train_agent(episodes=3, seed=0)
    p1 = plot_training_curve(history, tmp_path / "train.png")
    results = {"P": {"normal": {k: 1.0 for k in METRIC_KEYS}}}
    p2 = plot_regime_comparison(results, tmp_path / "regimes.png")
    _, traj = run_episode(ThresholdPolicy(), "normal", seed=0, record_trajectory=True)
    p3 = plot_trajectories({"Threshold": traj}, tmp_path / "traj.png")
    for p in (p1, p2, p3):
        assert p.exists() and p.stat().st_size > 1000


def test_cli_parser_defaults():
    args = build_parser().parse_args([])
    assert args.episodes == 2500 and args.seed == 42 and not args.quick


def test_cli_quick_run_writes_outputs(tmp_path):
    rc = main(["--quick", "--output-dir", str(tmp_path)])
    assert rc == 0
    assert (tmp_path / "results.json").exists()
    assert len(list((tmp_path / "images").glob("*.png"))) == 3
