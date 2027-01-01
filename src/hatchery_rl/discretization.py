"""State discretisation for tabular reinforcement learning.

Bins are deliberately coarse (840 states): with hourly control over 336-step
episodes, a finer grid leaves most state-action pairs unvisited and the
tabular agent cannot generalise to an untrained regime. Ambient temperature
is intentionally *not* a state feature, so a hot, low-oxygen tank in the
held-out heatwave regime maps to states the agent met while exploring.
"""
from __future__ import annotations

from bisect import bisect_right

TEMP_EDGES = (24.0, 25.5, 26.5, 27.5, 28.5, 30.0)
DO_EDGES = (4.5, 5.5, 6.5, 7.5)
AMMONIA_EDGES = (0.3, 0.5, 0.8)
# Bins: temp 7 x DO 5 x ammonia 4 x day/night 2 x development-stage 3.
STATE_SHAPE = (len(TEMP_EDGES) + 1, len(DO_EDGES) + 1, len(AMMONIA_EDGES) + 1, 2, 3)


def discretize(obs: dict[str, float]) -> tuple[int, ...]:
    """Map a continuous observation to a tabular state index tuple."""
    phase = 0 if int(obs["hour"]) % 24 < 12 else 1
    stage = min(2, int(obs["development"] * 3))
    return (
        bisect_right(TEMP_EDGES, obs["temp_c"]),
        bisect_right(DO_EDGES, obs["do_mg_l"]),
        bisect_right(AMMONIA_EDGES, obs["ammonia_mg_l"]),
        phase,
        stage,
    )


def n_states() -> int:
    n = 1
    for size in STATE_SHAPE:
        n *= size
    return n
