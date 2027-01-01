"""Held-out-seed evaluation of any policy across regimes."""
from __future__ import annotations

import numpy as np

from .config import EVAL_REGIMES
from .environment import HatcheryEnv

METRIC_KEYS = (
    "total_reward", "energy_kwh", "exchange_hours", "survival", "hatch_proxy",
    "in_band_pct", "stress_hours", "mean_temp_c", "mean_do_mg_l", "mean_ammonia_mg_l",
)


def run_episode(policy, regime: str, seed: int,
                record_trajectory: bool = False) -> tuple[dict, list[dict]]:
    env = HatcheryEnv(regime, seed=seed)
    obs = env.reset()
    total_reward, done, info = 0.0, False, {}
    temps, dos, ammonias, trajectory = [], [], [], []
    while not done:
        action = policy.act(obs, env)
        obs, reward, done, info = env.step(action)
        total_reward += reward
        temps.append(obs["temp_c"]); dos.append(obs["do_mg_l"]); ammonias.append(obs["ammonia_mg_l"])
        if record_trajectory:
            trajectory.append({**obs, "reward": reward, "action": action,
                               "heater": info["heater"], "aerator": info["aerator"],
                               "exchange": info["exchange"]})
    metrics = {
        "total_reward": total_reward,
        "energy_kwh": info["energy_kwh"],
        "exchange_hours": float(info["exchange_hours"]),
        "survival": info["survival"],
        "hatch_proxy": info["hatch_proxy"],
        "in_band_pct": 100.0 * env.in_band_hours / env.episode_hours,
        "stress_hours": float(env.stress_hours),
        "mean_temp_c": float(np.mean(temps)),
        "mean_do_mg_l": float(np.mean(dos)),
        "mean_ammonia_mg_l": float(np.mean(ammonias)),
    }
    return metrics, trajectory


def evaluate_policy(policy, regimes: tuple[str, ...] = EVAL_REGIMES,
                    seeds: range | list[int] = range(1000, 1020)) -> dict[str, dict[str, float]]:
    """Mean metrics per regime over held-out evaluation seeds."""
    results: dict[str, dict[str, float]] = {}
    for regime in regimes:
        rows = [run_episode(policy, regime, seed)[0] for seed in seeds]
        results[regime] = {k: float(np.mean([r[k] for r in rows])) for k in METRIC_KEYS}
        results[regime]["n_episodes"] = float(len(rows))
    return results


def evaluate_all(policies: dict, regimes: tuple[str, ...] = EVAL_REGIMES,
                 seeds: range | list[int] = range(1000, 1020)) -> dict:
    return {name: evaluate_policy(p, regimes, seeds) for name, p in policies.items()}


def format_results_table(results: dict) -> str:
    """Markdown table: one row per policy x regime."""
    lines = [
        "| Policy | Regime | Reward | Energy (kWh) | Exchange h | Survival | "
        "Hatch proxy | In-band % | Stress h |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for policy, per_regime in results.items():
        for regime, m in per_regime.items():
            lines.append(
                f"| {policy} | {regime} | {m['total_reward']:.1f} | {m['energy_kwh']:.1f} | "
                f"{m['exchange_hours']:.1f} | {m['survival']:.3f} | {m['hatch_proxy']:.3f} | "
                f"{m['in_band_pct']:.1f} | {m['stress_hours']:.1f} |")
    return "\n".join(lines)
