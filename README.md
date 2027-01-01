# Fish Hatchery Incubator RL Controller

A fish-hatchery egg-incubator / larval-tank **control simulation** with
**tabular Double Q-learning implemented from scratch** (NumPy only, no RL
libraries), benchmarked against a fixed schedule, a hand-tuned threshold
rule, and a privileged greedy lookahead that uses the true simulator
dynamics.

> **Synthetic-data disclosure.** Every number in this repository comes from
> the simulator in `src/hatchery_rl/environment.py`. The dynamics, actuator
> powers, stress bands, survival hazard, and "hatch proxy" are illustrative
> parameters chosen to create coupled control trade-offs. They are **not**
> calibrated to any real hatchery, species, or sensor dataset, and the hatch
> proxy is not a biological prediction. Do not use this to run a real tank.

## The control problem

Each episode is 14 days (336 hourly steps) of incubator control. The tank
state couples four quantities:

- **Water temperature** relaxes toward ambient weather, rises with the
  heater, and mixes toward inflow temperature during water exchange.
- **Dissolved oxygen (DO)** moves toward a temperature-dependent saturation
  level at a rate set by the aerator, is consumed by respiration that grows
  with stocking density and larval development, and mixes with inflow DO.
- **Ammonia** is produced in proportion to stocking density, removed by a
  biofilter that weakens at low DO, and diluted by exchange.
- **pH** drifts with ammonia load, CO2 stripping from aeration, and exchange.

Actions are 12 combinations of heater (off/on) x aerator (off/low/high) x
water exchange (off/on), each with an electricity cost; exchange also has a
water cost. Survival is `exp(-cumulative hazard)`, where the hourly hazard
grows with squared excursions outside the ideal bands (temperature
25.5-28.5 C, DO >= 5.5 mg/L, ammonia <= 0.5 mg/L, pH 6.8-8.0). The hatch
proxy scales survival by completed embryonic development, which progresses
fastest near 27 C.

Reward combines an in-band bonus, excursion penalties, dense shaping for
drifting toward a band edge, and energy/water costs. That shaping choice
matters, and it shows up honestly in the results below: the RL agent learns
to over-actuate.

## Regimes

| Regime | Description | Trained on? |
|---|---|---|
| `normal` | Nominal ambient and stocking | Yes |
| `cold_snap` | Cold ambient, high heating demand | Yes |
| `high_stocking` | 1.8x stocking: more respiration and ammonia | Yes |
| `heatwave_low_oxygen` | Heatwave (+4 C for days 4-10), warm low-oxygen inflow (DO 4.0 mg/L) | **No - held out** |

## Controllers

- **Double Q-learning (RL)** - tabular, from scratch. Coarse state bins
  (temperature x DO x ammonia x day/night x development stage = 840 states)
  x 12 actions, two Q-tables, epsilon-greedy behaviour, alpha and epsilon
  decay. Ambient temperature is deliberately not a state feature.
- **Double Q-learning + safety guardrails** - the same agent wrapped in hard
  overrides (never heat an overheating tank, always aerate critically low
  DO, always exchange on extreme ammonia, always heat a dangerously cold
  tank). Included because of what happens to pure RL in the untrained
  regime - see below.
- **Fixed schedule** - clock only: heat at night, aerate, exchange twice a day.
- **Threshold rule** - hand-tuned thermostat / aerator / exchange thresholds.
- **Greedy lookahead (privileged)** - one-step model-based search using the
  true deterministic dynamics. The RL agent never sees the model; this is an
  oracle-flavoured baseline, and it is still myopic (see cold snap).

## Results (measured, synthetic simulation)

Training: 2,500 episodes across the three training regimes, seed 42,
840,000 Double Q updates, 28.0% of tabular states visited, final-50-episode
mean training reward 126.2. Evaluation: greedy policy on 20 held-out seeds
per regime (seeds 1000-1019). Full machine-readable output in
[`docs/results.json`](docs/results.json).

| Policy | Regime | Reward | Energy (kWh) | Exchange h | Survival | Hatch proxy | In-band % | Stress h |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Double Q-learning (RL) | normal | 164.7 | 266.9 | 54.2 | 0.951 | 0.899 | 100.0 | 0.0 |
| Double Q-learning (RL) | cold_snap | 98.1 | 408.8 | 26.4 | 0.950 | 0.899 | 97.5 | 8.3 |
| Double Q-learning (RL) | high_stocking | 128.1 | 305.4 | 80.5 | 0.951 | 0.900 | 98.8 | 4.1 |
| Double Q-learning (RL) | heatwave_low_oxygen | -6682.9 | 15.1 | 5.3 | 0.000 | 0.000 | 4.9 | 319.7 |
| Double Q-learning + safety guardrails | normal | 164.7 | 266.9 | 54.2 | 0.951 | 0.899 | 100.0 | 0.0 |
| Double Q-learning + safety guardrails | cold_snap | 98.1 | 408.8 | 26.4 | 0.950 | 0.899 | 97.5 | 8.3 |
| Double Q-learning + safety guardrails | high_stocking | 128.1 | 305.4 | 80.5 | 0.951 | 0.900 | 98.8 | 4.1 |
| Double Q-learning + safety guardrails | heatwave_low_oxygen | -682.0 | 200.3 | 157.8 | 0.499 | 0.455 | 18.0 | 275.6 |
| Fixed schedule | normal | -49.3 | 313.6 | 28.0 | 0.858 | 0.804 | 76.2 | 79.9 |
| Fixed schedule | cold_snap | -2328.1 | 313.6 | 28.0 | 0.000 | 0.000 | 2.4 | 328.0 |
| Fixed schedule | high_stocking | -401.5 | 313.6 | 28.0 | 0.647 | 0.599 | 36.9 | 212.1 |
| Fixed schedule | heatwave_low_oxygen | -3764.8 | 313.6 | 28.0 | 0.000 | 0.000 | 1.3 | 331.5 |
| Threshold rule | normal | 165.8 | 131.9 | 16.9 | 0.951 | 0.908 | 100.0 | 0.0 |
| Threshold rule | cold_snap | 59.1 | 321.5 | 16.1 | 0.948 | 0.895 | 94.2 | 19.6 |
| Threshold rule | high_stocking | 123.5 | 169.7 | 47.0 | 0.951 | 0.907 | 100.0 | 0.0 |
| Threshold rule | heatwave_low_oxygen | -413.1 | 161.0 | 211.2 | 0.770 | 0.714 | 38.5 | 206.8 |
| Greedy lookahead (privileged) | normal | 185.7 | 106.6 | 12.8 | 0.951 | 0.895 | 100.0 | 0.0 |
| Greedy lookahead (privileged) | cold_snap | -172.3 | 285.0 | 4.2 | 0.915 | 0.861 | 33.3 | 224.1 |
| Greedy lookahead (privileged) | high_stocking | 162.3 | 148.4 | 43.9 | 0.951 | 0.895 | 100.0 | 0.0 |
| Greedy lookahead (privileged) | heatwave_low_oxygen | -96.7 | 188.4 | 148.5 | 0.908 | 0.840 | 67.5 | 109.3 |

### Honest reading of these numbers

- **In trained regimes, RL works but is wasteful.** It matches or beats the
  threshold rule on reward in cold snap (98.1 vs 59.1) and high stocking
  (128.1 vs 123.5), with survival ~0.95 and in-band time 97.5-100%. But it
  uses roughly **twice the energy** of the threshold rule in normal
  (266.9 vs 131.9 kWh) and high stocking (305.4 vs 169.7 kWh) and far more
  exchange hours, for a hatch proxy that is no better (0.899-0.900 vs
  0.895-0.908). The dense shaping rewards staying near band centre with high
  DO and low ammonia more than the energy cost penalises actuation, so the
  learned policy over-controls. A higher energy price in the reward would
  trade some of that margin back.
- **In the untrained heatwave regime, pure tabular RL fails catastrophically.**
  Hatch proxy 0.000, in-band 4.9%, and only 15.1 kWh used: the agent mostly
  does nothing. Hot, low-oxygen, high-ammonia state combinations were never
  visited in training, all Q-values there tie at zero, and argmax falls back
  to action 0 (everything off). This is the classic tabular generalisation
  failure, measured rather than hidden.
- **Safety guardrails rescue the failure only partly.** Guarded RL reaches a
  0.455 hatch proxy in the heatwave instead of 0.000, with identical results
  in trained regimes (guardrails never trigger there), but it still loses to
  the threshold rule (0.714) and greedy lookahead (0.840) because the
  overrides trigger late (29 C) and the underlying policy contributes
  nothing between overrides.
- **The privileged greedy lookahead is strong but myopic.** Best reward and
  lowest energy in normal and high stocking, best heatwave result, yet in
  the cold snap it lets ammonia creep (in-band only 33.3%, reward -172.3):
  exchanging with 20 C inflow looks bad one step ahead because it chills the
  tank, even though exchanging and reheating is right over several hours.
  The threshold rule, which exchanges regardless, beats it there.
- **The fixed schedule is not viable** outside mild conditions: hatch proxy
  0.000 in both cold snap and heatwave.

![Training curve](docs/images/training_curve.png)

![Regime comparison](docs/images/regime_comparison.png)

![Heatwave trajectories](docs/images/heatwave_trajectories.png)

## How to run

```bash
pip install -r requirements.txt

# Full recorded run: train 2,500 episodes, evaluate 20 held-out seeds per
# regime, regenerate docs/results.json and the three figures (~1-2 minutes)
PYTHONPATH=src python -m hatchery_rl.cli --episodes 2500 --seed 42 --eval-seeds 20 --output-dir docs

# Quick smoke run
PYTHONPATH=src python -m hatchery_rl.cli --quick --output-dir /tmp/hatchery-demo

# Tests (69 tests)
python -m pytest -q
```

Or use it as a library:

```python
from hatchery_rl import train_agent, evaluate_policy, ThresholdPolicy

agent, history = train_agent(episodes=2500, seed=42)
print(evaluate_policy(agent))            # per-regime held-out metrics
print(evaluate_policy(ThresholdPolicy()))
```

## Project structure

```
src/hatchery_rl/
  config.py          regimes, ideal bands, actuator powers
  environment.py     coupled temperature/DO/ammonia/pH simulator
  discretization.py  coarse tabular state bins (840 states)
  agents.py          Double Q-learning, guardrails, fixed/threshold/greedy baselines
  training.py        multi-regime training loop
  evaluation.py      held-out-seed evaluation and results table
  plotting.py        training curve, regime comparison, trajectory figures
  cli.py             end-to-end demo: train, evaluate, plot, write results.json
tests/               69 pytest tests (environment, agents, training/evaluation, CLI)
docs/
  results.json       machine-readable measured results
  images/            figures generated from the recorded run
```

## Limitations

- Synthetic, uncalibrated dynamics; no species, sensor noise model beyond
  Gaussian perturbations, actuator lag, or failure modes.
- Tabular RL cannot generalise to unvisited states, as the heatwave result
  demonstrates; function approximation or training-regime randomisation over
  hotter conditions would be the next step, plus a tighter guardrail layer.
- Reward shaping favours over-actuation; energy/water prices are arbitrary
  reward units, not real tariffs.
- One tank, hourly control, no feeding schedule, disease, or growth model
  beyond the development/survival proxies.
- Evaluation is 20 seeds per regime from the same simulator family; no
  confidence intervals are reported.

## License

MIT - see [LICENSE](LICENSE).
