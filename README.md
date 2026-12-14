# ics-attack-detection

[![tests](https://github.com/saqibmsn/ics-attack-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/saqibmsn/ics-attack-detection/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-blue)

Detecting cyber attacks on an **industrial control loop** with control theory and machine learning, and showing where each approach breaks.

A PI controller holds the level of a water tank. An attacker can spoof the level sensor or override the pump. The defender sees only what a SCADA historian records: the sensor value the PLC received and the command it sent. Two detectors watch that data:

- **Residual CUSUM** (model-based): a nonlinear observer predicts each sensor reading from the plant physics and the sent command, and a two-sided CUSUM flags persistent prediction errors.
- **Local Outlier Factor** (data-driven): a novelty detector on sliding-window statistics, trained only on attack-free operation.

The hardest case is a **replay attack** of the kind used by Stuxnet: the attacker records normal sensor data, replays it to the PLC and drives the pump to a damaging setting. To the PLC and the operator everything looks normal. The repository shows that both detectors miss it, and that adding a small private **physical watermark** to the pump command (Mo and Sinopoli, 2009) exposes it within seconds.

![Replay attack](results/replay_attack.png)

*The true level falls from 1.0 m to 0.36 m while the operator's screen shows 1.0 m. Without a watermark the residual statistic stays flat. With the watermark it crosses the alarm threshold 2.7 s after the attack starts.*

## Results

20 independent runs per scenario, with detectors fitted on separate attack-free runs. Each cell gives the detection rate and the median time to the first alarm after the attack starts. From `results/metrics.json`:

| Detector | Watermark | Sensor bias | Stealthy ramp | Actuator override | Replay + override | False alarms (clean runs) |
|---|---|---|---|---|---|---:|
| Residual CUSUM | no | 100%, 0.2 s | 100%, 12.7 s | 100%, 0.4 s | 5% | 0/20 |
| Local Outlier Factor | no | 100%, 2.9 s | 100%, 24.9 s | 100%, 3.9 s | 0% | 0/20 |
| Residual CUSUM | yes | 100%, 0.2 s | 100%, 13.7 s | 100%, 0.4 s | **100%, 2.7 s** | 0/20 |
| Local Outlier Factor | yes | 100%, 2.9 s | 100%, 63.9 s | 100%, 3.9 s | 35% | 0/20 |

What the numbers say:

- **Physics wins on speed.** The model-based detector raises the alarm within half a second for abrupt attacks, faster than any window-based learner can.
- **Replay is invisible to both detectors without a watermark.** The replayed data is real data, so it agrees with the plant model and with every learned notion of "normal".
- **A watermark makes replay detectable at a small cost.** Its standard deviation is 0.03 of pump range, and it raises the steady-state variation of the level from 0.33 cm to 0.58 cm. In exchange, replay detection goes from 5% to 100%.
- **Watermarking helps the model-based detector more than the data-driven one.** The extra excitation widens the learned normal region, which slows the outlier detector on the stealthy ramp (24.9 s to 63.9 s). Defenses interact, and they should be evaluated together.

## Attack models

| Attack | Channel | Effect |
|---|---|---|
| Sensor bias | sensor | +8 cm offset; the PLC drains the tank while the display shows the set point |
| Stealthy ramp | sensor | offset growing by 1 mm/s, designed to stay under fixed alarm limits |
| Actuator override | actuator | pump forced to 30% regardless of the PLC command |
| Replay + override | both | 150 s of recorded normal readings replayed while the pump is forced to 30% |

All attacks run from t = 400 s to 550 s of a 700 s simulation that also includes a set-point step, so the detectors must tell attacks apart from legitimate operating changes.

## Quick start

```bash
git clone https://github.com/saqibmsn/ics-attack-detection
cd ics-attack-detection
pip install -r requirements.txt

python -m icsdetect.experiment        # regenerates results/ (about 20 s)
pytest -q                             # 11 tests
```

```python
from icsdetect import Replay, ResidualCUSUM, simulate

normal = [simulate(seed=s, watermark_std=0.03) for s in range(100, 110)]
detector = ResidualCUSUM().fit(normal)

trace = simulate(seed=1, attack=Replay(), watermark_std=0.03)
alarm_times = trace.t[detector.alarms(trace)]
```

## Model

```
A dh/dt = q_max u - k sqrt(h)        A = 1 m^2, k = 0.5, q_max = 1 m^3/s
u = clip(Kp e + Ki integral(e) + w)  Kp = 2, Ki = 0.4, w ~ N(0, sigma_w^2) watermark
y = h + v                            v ~ N(0, 0.01^2) sensor noise, dt = 0.1 s
```

The observer is the discretized plant with a fixed correction gain of 0.02, chosen so that slow sensor drifts show up in the innovation and are not absorbed into the state estimate.

## Project layout

```
icsdetect/
  plant.py        tank, PI controller, watermark, simulation
  attacks.py      sensor bias, ramp, actuator override, replay
  detectors.py    observer residual CUSUM and LOF novelty detector
  experiment.py   reproduces the table and figure
results/          metrics.json and replay_attack.png
tests/
```

## References

- Y. Mo and B. Sinopoli. Secure Control Against Replay Attacks. Allerton Conference, 2009.
- A. Cardenas et al. Attacks Against Process Control Systems: Risk Assessment, Detection, and Response. ACM ASIACCS, 2011.
- E. S. Page. Continuous Inspection Schemes. Biometrika, 1954.
- M. Breunig, H.-P. Kriegel, R. Ng, J. Sander. LOF: Identifying Density-Based Local Outliers. ACM SIGMOD, 2000.

## License

MIT
