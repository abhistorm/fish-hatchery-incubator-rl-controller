"""Configuration and environmental regimes for the hatchery simulator.

All values are illustrative simulation parameters chosen to create coupled,
plausible control trade-offs. They are not calibrated to any real hatchery,
species, or sensor dataset.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Regime:
    """One ambient / inflow / stocking scenario."""

    name: str
    ambient_mean_c: float
    ambient_amplitude_c: float
    inflow_temp_c: float
    inflow_do_mg_l: float
    inflow_ph: float
    stocking_density: float  # relative units; 1.0 = nominal
    heatwave_offset_c: float = 0.0
    heatwave_start_hour: int = 96
    heatwave_end_hour: int = 240
    description: str = ""


REGIMES: dict[str, Regime] = {
    "normal": Regime(
        name="normal", ambient_mean_c=24.5, ambient_amplitude_c=2.0,
        inflow_temp_c=24.0, inflow_do_mg_l=7.5, inflow_ph=7.2,
        stocking_density=1.0, description="Nominal ambient and stocking.",
    ),
    "cold_snap": Regime(
        name="cold_snap", ambient_mean_c=19.5, ambient_amplitude_c=2.5,
        inflow_temp_c=20.0, inflow_do_mg_l=8.0, inflow_ph=7.2,
        stocking_density=1.0, description="Cold ambient; heating demand is high.",
    ),
    "high_stocking": Regime(
        name="high_stocking", ambient_mean_c=25.0, ambient_amplitude_c=2.0,
        inflow_temp_c=24.5, inflow_do_mg_l=7.0, inflow_ph=7.2,
        stocking_density=1.8,
        description="Dense stocking; oxygen demand and ammonia production rise.",
    ),
    # Held out from training on purpose: an untrained stress regime.
    "heatwave_low_oxygen": Regime(
        name="heatwave_low_oxygen", ambient_mean_c=28.0, ambient_amplitude_c=2.5,
        inflow_temp_c=28.0, inflow_do_mg_l=4.0, inflow_ph=7.0,
        stocking_density=1.4, heatwave_offset_c=4.0,
        description="UNTRAINED stress regime: heatwave plus low-oxygen inflow.",
    ),
}

TRAIN_REGIMES = ("normal", "cold_snap", "high_stocking")
EVAL_REGIMES = ("normal", "cold_snap", "high_stocking", "heatwave_low_oxygen")

# Ideal bands used for stress, reward, and the in-band metric.
TEMP_BAND = (25.5, 28.5)
DO_MIN = 5.5
AMMONIA_MAX = 0.5
PH_BAND = (6.8, 8.0)

# Actuator power draw (kW) while on for one simulated hour.
HEATER_KW = 1.2
AERATOR_KW = (0.0, 0.3, 0.7)  # off / low / high
EXCHANGE_PUMP_KW = 0.4

EPISODE_HOURS = 336  # 14 days of hourly control


def get_regime(name: str) -> Regime:
    try:
        return REGIMES[name]
    except KeyError:
        raise ValueError(f"unknown regime {name!r}; choose from {sorted(REGIMES)}") from None
