"""Coupled fish-hatchery incubator / larval-tank simulator.

Hourly discrete-time dynamics coupling water temperature, dissolved oxygen
(DO), total ammonia, and pH. Actions switch a heater, a two-speed aerator,
and a water-exchange pump. Egg/larval survival is a hazard integral over
stress excursions; the hatch figure is a clearly-labelled proxy, not a
biological prediction. Everything here is synthetic simulation.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .config import (
    AERATOR_KW, AMMONIA_MAX, DO_MIN, EPISODE_HOURS, EXCHANGE_PUMP_KW,
    HEATER_KW, PH_BAND, TEMP_BAND, Regime, get_regime,
)

# Action = heater(2) x aerator(3) x exchange(2) = 12 combinations.
N_ACTIONS = 12


def decode_action(action: int) -> tuple[int, int, int]:
    """Decode an action index into (heater, aerator_level, exchange)."""
    if not isinstance(action, (int, np.integer)) or not 0 <= int(action) < N_ACTIONS:
        raise ValueError(f"action must be an int in [0, {N_ACTIONS}), got {action!r}")
    a = int(action)
    exchange = a % 2
    aerator = (a // 2) % 3
    heater = a // 6
    return heater, aerator, exchange


def encode_action(heater: int, aerator: int, exchange: int) -> int:
    if heater not in (0, 1) or aerator not in (0, 1, 2) or exchange not in (0, 1):
        raise ValueError(f"invalid actuator tuple {(heater, aerator, exchange)}")
    return heater * 6 + aerator * 2 + exchange


def stress_deviations(temp: float, do: float, ammonia: float, ph: float) -> dict[str, float]:
    """Distance outside each ideal band (0 when inside)."""
    return {
        "temp": max(0.0, TEMP_BAND[0] - temp, temp - TEMP_BAND[1]),
        "do": max(0.0, DO_MIN - do),
        "ammonia": max(0.0, ammonia - AMMONIA_MAX),
        "ph": max(0.0, PH_BAND[0] - ph, ph - PH_BAND[1]),
    }


def in_band(temp: float, do: float, ammonia: float, ph: float) -> bool:
    return all(v == 0.0 for v in stress_deviations(temp, do, ammonia, ph).values())


def do_saturation(temp: float) -> float:
    """Approximate DO saturation (mg/L); falls as water warms."""
    return 9.5 - 0.17 * (temp - 20.0)


class HatcheryEnv:
    """One 14-day incubation episode with hourly control."""

    def __init__(self, regime: str | Regime = "normal", seed: int = 0,
                 episode_hours: int = EPISODE_HOURS, noise_scale: float = 1.0):
        self.regime = get_regime(regime) if isinstance(regime, str) else regime
        self.episode_hours = int(episode_hours)
        if self.episode_hours <= 0:
            raise ValueError("episode_hours must be positive")
        self.noise_scale = float(noise_scale)
        self._seed = int(seed)
        self.rng = np.random.default_rng(self._seed)
        self._initialise_state()

    # -- state ---------------------------------------------------------
    def _initialise_state(self) -> None:
        self.hour = 0
        self.temp = 26.5
        self.do = 7.0
        self.ammonia = 0.15
        self.ph = 7.4
        self.development = 0.0       # 0..~1 embryonic development progress
        self.cumulative_hazard = 0.0
        self.energy_kwh = 0.0
        self.exchange_hours = 0
        self.in_band_hours = 0
        self.stress_hours = 0
        self.done = False
        self._noise = np.zeros((self.episode_hours, 4))

    def reset(self, seed: int | None = None) -> dict[str, float]:
        if seed is not None:
            self._seed = int(seed)
        self.rng = np.random.default_rng(self._seed)
        self._initialise_state()
        n = self.noise_scale
        self.temp += float(self.rng.normal(0, 0.3)) * n
        self.do += float(self.rng.normal(0, 0.2)) * n
        self.ammonia = max(0.0, self.ammonia + float(self.rng.normal(0, 0.03)) * n)
        self._noise = (self.rng.standard_normal((self.episode_hours, 4))
                       if n else np.zeros((self.episode_hours, 4)))
        return self.observation()

    def observation(self) -> dict[str, float]:
        return {
            "hour": float(self.hour),
            "temp_c": float(self.temp),
            "do_mg_l": float(self.do),
            "ammonia_mg_l": float(self.ammonia),
            "ph": float(self.ph),
            "development": float(self.development),
            "ambient_c": float(self.ambient_temp(self.hour, noisy=False)),
        }

    def ambient_temp(self, hour: int, noisy: bool = True) -> float:
        r = self.regime
        t = r.ambient_mean_c + r.ambient_amplitude_c * math.sin(
            2 * math.pi * (hour % 24 - 9) / 24.0)
        if r.heatwave_start_hour <= hour < r.heatwave_end_hour:
            t += r.heatwave_offset_c
        if noisy and self.noise_scale:
            t += 0.3 * float(self._noise[min(hour, self.episode_hours - 1), 0]) * self.noise_scale
        return t

    @property
    def survival(self) -> float:
        return float(math.exp(-self.cumulative_hazard))

    @property
    def hatch_proxy(self) -> float:
        """Synthetic proxy: survival scaled by completed development."""
        return min(1.0, max(0.0, 0.96 * self.survival * (0.75 + 0.25 * min(self.development, 1.0))))

    def clone(self) -> "HatcheryEnv":
        """Lightweight copy for lookahead policies (noise disabled)."""
        other = HatcheryEnv.__new__(HatcheryEnv)
        other.regime = self.regime
        other.episode_hours = self.episode_hours
        other.noise_scale = 0.0
        other._seed = self._seed
        other.rng = self.rng  # noise disabled in clones
        for attr in ("hour", "temp", "do", "ammonia", "ph", "development",
                     "cumulative_hazard", "energy_kwh", "exchange_hours",
                     "in_band_hours", "stress_hours", "done", "_noise"):
            setattr(other, attr, getattr(self, attr))
        return other

    # -- dynamics ------------------------------------------------------
    def step(self, action: int) -> tuple[dict[str, float], float, bool, dict[str, Any]]:
        if self.done:
            raise RuntimeError("episode is done; call reset() before stepping again")
        heater, aerator, exchange = decode_action(action)
        r = self.regime
        n = self.noise_scale
        ambient = self.ambient_temp(self.hour, noisy=True)

        # Temperature: relaxation to ambient, heater input, exchange mixing.
        self.temp += 0.05 * (ambient - self.temp)
        self.temp += heater * 0.55
        if exchange:
            self.temp += 0.20 * (r.inflow_temp_c - self.temp)
        self.temp += 0.05 * float(self._noise[self.hour, 1]) * n
        self.temp = min(36.0, max(15.0, self.temp))

        # Dissolved oxygen: aeration toward saturation, respiration that
        # grows with development, exchange mixing with inflow.
        sat = do_saturation(self.temp)
        k_aer = (0.02, 0.25, 0.55)[aerator]
        respiration = r.stocking_density * (0.10 + 0.08 * min(self.development, 1.0))
        self.do += k_aer * (sat - self.do) - respiration
        if exchange:
            self.do += 0.30 * (r.inflow_do_mg_l - self.do)
        self.do += 0.05 * float(self._noise[self.hour, 2]) * n
        self.do = min(12.0, max(0.5, self.do))

        # Ammonia: production from stocking/feeding, biofilter removal that
        # weakens at low DO, dilution by exchange.
        production = 0.016 * r.stocking_density * (1.0 + 0.5 * min(self.development, 1.0))
        biofilter = 0.03 * self.ammonia if self.do >= 5.0 else 0.01 * self.ammonia
        self.ammonia += production - biofilter
        if exchange:
            self.ammonia *= 0.65
        self.ammonia = min(3.0, max(0.0, self.ammonia))

        # pH: slow drift down with ammonia load, CO2 stripping by aeration,
        # exchange pulls toward inflow pH.
        self.ph += 0.05 * (7.35 - self.ph) - 0.03 * self.ammonia + 0.01 * aerator
        if exchange:
            self.ph += 0.25 * (r.inflow_ph - self.ph)
        self.ph = min(8.6, max(6.2, self.ph))

        # Development progresses fastest near 27 C.
        dev_rate = min(1.1, max(0.3, 1.0 - 0.12 * abs(self.temp - 27.0)))
        self.development += dev_rate / self.episode_hours

        # Stress, survival hazard, costs, reward.
        dev = stress_deviations(self.temp, self.do, self.ammonia, self.ph)
        stressed = any(v > 0 for v in dev.values())
        hazard = (0.00015 + 0.004 * dev["temp"] ** 2 + 0.010 * dev["do"] ** 2
                  + 0.020 * dev["ammonia"] ** 2 + 0.010 * dev["ph"] ** 2)
        self.cumulative_hazard += hazard

        step_energy = heater * HEATER_KW + AERATOR_KW[aerator] + exchange * EXCHANGE_PUMP_KW
        self.energy_kwh += step_energy
        self.exchange_hours += exchange
        self.in_band_hours += 0 if stressed else 1
        self.stress_hours += 1 if stressed else 0

        reward = (0.0 if stressed else 1.0)
        reward -= 2.5 * dev["temp"] + 2.0 * dev["do"] + 3.0 * dev["ammonia"] + 1.5 * dev["ph"]
        # Dense shaping: small penalties for drifting toward a band edge.
        reward -= 0.15 * abs(self.temp - 27.0)
        reward -= 0.50 * max(0.0, 6.5 - self.do)
        reward -= 0.50 * self.ammonia
        reward -= 0.35 * step_energy          # electricity cost
        reward -= 0.30 * exchange             # water cost

        self.hour += 1
        self.done = self.hour >= self.episode_hours
        info = {
            "heater": heater, "aerator": aerator, "exchange": exchange,
            "ambient_c": ambient, "step_energy_kwh": step_energy,
            "energy_kwh": self.energy_kwh, "exchange_hours": self.exchange_hours,
            "in_band": not stressed, "stress": dev,
            "survival": self.survival, "hatch_proxy": self.hatch_proxy,
            "development": self.development,
        }
        return self.observation(), float(reward), self.done, info
