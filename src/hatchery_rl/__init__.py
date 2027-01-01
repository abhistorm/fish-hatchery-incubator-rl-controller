"""Fish hatchery incubator RL controller (synthetic simulation)."""
from .agents import (DoubleQLearningAgent, FixedSchedulePolicy,
                     GreedyLookaheadPolicy, GuardedPolicy, ThresholdPolicy)
from .config import EVAL_REGIMES, REGIMES, TRAIN_REGIMES
from .environment import HatcheryEnv, decode_action, encode_action
from .evaluation import evaluate_all, evaluate_policy, run_episode
from .training import train_agent

__all__ = [
    "DoubleQLearningAgent", "FixedSchedulePolicy", "GreedyLookaheadPolicy",
    "ThresholdPolicy", "GuardedPolicy", "HatcheryEnv", "decode_action", "encode_action",
    "evaluate_all", "evaluate_policy", "run_episode", "train_agent",
    "REGIMES", "TRAIN_REGIMES", "EVAL_REGIMES",
]
__version__ = "1.0.0"
