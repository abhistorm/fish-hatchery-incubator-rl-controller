"""Command-line demo: train, evaluate, plot, and write results.json."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .agents import (DoubleQLearningAgent, FixedSchedulePolicy,
                     GreedyLookaheadPolicy, GuardedPolicy, ThresholdPolicy)
from .evaluation import evaluate_all, format_results_table, run_episode
from .plotting import plot_regime_comparison, plot_training_curve, plot_trajectories
from .training import train_agent


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="hatchery-rl",
        description="Fish hatchery incubator RL controller (synthetic simulation).")
    p.add_argument("--episodes", type=int, default=2500, help="training episodes")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-seeds", type=int, default=20, help="held-out seeds per regime")
    p.add_argument("--output-dir", default="docs", help="where images/results go")
    p.add_argument("--quick", action="store_true", help="tiny run for a smoke test")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    episodes = 60 if args.quick else args.episodes
    n_eval = 3 if args.quick else args.eval_seeds
    out = Path(args.output_dir)
    images = out / "images"
    images.mkdir(parents=True, exist_ok=True)

    agent, history = train_agent(episodes=episodes, seed=args.seed)
    policies = {
        DoubleQLearningAgent.name: agent,
        GuardedPolicy.name: GuardedPolicy(agent),
        FixedSchedulePolicy.name: FixedSchedulePolicy(),
        ThresholdPolicy.name: ThresholdPolicy(),
        GreedyLookaheadPolicy.name: GreedyLookaheadPolicy(),
    }
    seeds = list(range(1000, 1000 + n_eval))
    results = evaluate_all(policies, seeds=seeds)

    plot_training_curve(history, images / "training_curve.png")
    plot_regime_comparison(results, images / "regime_comparison.png")
    trajectories = {}
    for name in (DoubleQLearningAgent.name, GuardedPolicy.name, ThresholdPolicy.name):
        _, traj = run_episode(policies[name], "heatwave_low_oxygen", seed=1000,
                              record_trajectory=True)
        trajectories[name] = traj
    plot_trajectories(trajectories, images / "heatwave_trajectories.png")

    payload = {
        "synthetic_simulation": True,
        "training_episodes": episodes,
        "seed": args.seed,
        "eval_seeds_per_regime": n_eval,
        "agent_updates": agent.updates,
        "visited_state_fraction": agent.visited_fraction(),
        "final_50_episode_mean_reward": float(
            sum(history["episode_reward"][-50:]) / min(50, episodes)),
        "results": results,
    }
    (out / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(format_results_table(results))
    print(f"\nWrote {out / 'results.json'} and 3 figures to {images}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
