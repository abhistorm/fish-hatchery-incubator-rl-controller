"""Figures generated from actual training / evaluation run data."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .training import moving_average


def plot_training_curve(history: dict, out_path: str | Path) -> Path:
    out = Path(out_path); out.parent.mkdir(parents=True, exist_ok=True)
    rewards = np.asarray(history["episode_reward"], dtype=float)
    smooth = moving_average(rewards, 50)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(rewards, alpha=0.25, linewidth=0.7, label="Episode reward")
    ax.plot(np.arange(len(smooth)) + 49, smooth, linewidth=2,
            label="50-episode moving average")
    ax.set_xlabel("Training episode"); ax.set_ylabel("Total reward")
    ax.set_title("Double Q-learning training (synthetic simulation)")
    ax.grid(alpha=0.3); ax.legend(loc="best")
    ax2 = ax.twinx()
    ax2.plot(history["epsilon"], color="tab:red", linestyle="--", linewidth=1)
    ax2.set_ylabel("Epsilon", color="tab:red")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
    return out


def plot_regime_comparison(results: dict, out_path: str | Path) -> Path:
    out = Path(out_path); out.parent.mkdir(parents=True, exist_ok=True)
    policies = list(results)
    regimes = list(next(iter(results.values())))
    x = np.arange(len(regimes)); width = 0.8 / max(1, len(policies))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for i, policy in enumerate(policies):
        offset = (i - (len(policies) - 1) / 2) * width
        axes[0].bar(x + offset, [results[policy][r]["hatch_proxy"] for r in regimes],
                    width, label=policy)
        axes[1].bar(x + offset, [results[policy][r]["energy_kwh"] for r in regimes],
                    width, label=policy)
    labels = [r.replace("_", "\n") for r in regimes]
    axes[0].set_ylabel("Hatch proxy (synthetic)"); axes[0].set_title("Hatch proxy by regime")
    axes[1].set_ylabel("Energy per episode (kWh)"); axes[1].set_title("Energy use by regime")
    for ax in axes:
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Held-out-seed evaluation (heatwave_low_oxygen was not trained on)")
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
    return out


def plot_trajectories(trajectories: dict[str, list[dict]], out_path: str | Path,
                      regime: str = "heatwave_low_oxygen") -> Path:
    out = Path(out_path); out.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)
    for name, traj in trajectories.items():
        hours = np.arange(len(traj))
        axes[0].plot(hours, [t["temp_c"] for t in traj], linewidth=1.2, label=name)
        axes[1].plot(hours, [t["do_mg_l"] for t in traj], linewidth=1.2, label=name)
        axes[2].plot(hours, [t["ammonia_mg_l"] for t in traj], linewidth=1.2, label=name)
    axes[0].axhspan(25.5, 28.5, color="green", alpha=0.12)
    axes[0].set_ylabel("Temp (C)"); axes[0].legend(fontsize=8)
    axes[0].set_title(f"Episode trajectories in untrained regime: {regime} (synthetic)")
    axes[1].axhline(5.5, color="red", linestyle="--", linewidth=1)
    axes[1].set_ylabel("DO (mg/L)")
    axes[2].axhline(0.5, color="red", linestyle="--", linewidth=1)
    axes[2].set_ylabel("Ammonia (mg/L)"); axes[2].set_xlabel("Hour")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
    return out
