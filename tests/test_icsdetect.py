import json

import numpy as np
import pytest

from icsdetect import (
    ActuatorOverride,
    NoveltyDetector,
    Replay,
    ResidualCUSUM,
    SensorBias,
    SensorRamp,
    simulate,
)
from icsdetect.experiment import main as experiment_main


def test_closed_loop_tracks_setpoint_without_attack():
    tr = simulate(seed=0)
    steady = (tr.t > 50) & (tr.t < 100)
    assert abs(tr.h_true[steady].mean() - 1.0) < 0.01
    step = (tr.t > 150) & (tr.t < 200)
    assert abs(tr.h_true[step].mean() - 1.2) < 0.01


def test_simulation_is_reproducible():
    a, b = simulate(seed=5), simulate(seed=5)
    assert np.array_equal(a.y, b.y) and np.array_equal(a.u, b.u)


def test_sensor_bias_drains_tank_while_display_looks_normal():
    tr = simulate(seed=0, attack=SensorBias(bias=0.1))
    late = (tr.t > 500) & (tr.t < 550)
    assert abs(tr.y[late].mean() - 1.0) < 0.01
    assert abs(tr.h_true[late].mean() - 0.9) < 0.01


def test_replay_hides_large_level_drop():
    tr = simulate(seed=0, attack=Replay())
    during = (tr.t > 450) & (tr.t < 550)
    assert tr.h_true[during].min() < 0.4
    assert abs(tr.y[during].mean() - 1.0) < 0.01


def test_actuator_override_changes_applied_but_not_sent_command():
    tr = simulate(seed=0, attack=ActuatorOverride(forced=0.2))
    during = (tr.t >= 400) & (tr.t < 550)
    assert np.allclose(tr.u_applied[during], 0.2)
    assert tr.u[during].mean() > 0.9


@pytest.fixture(scope="module")
def fitted():
    out = {}
    for wm in (0.0, 0.03):
        fit = [simulate(seed=s, watermark_std=wm) for s in range(100, 106)]
        hold = [simulate(seed=s, watermark_std=wm) for s in range(200, 203)]
        out[wm] = (ResidualCUSUM().fit(fit + hold), NoveltyDetector().fit(fit, hold))
    return out


@pytest.mark.parametrize("attack", [SensorBias(), SensorRamp(), ActuatorOverride()])
def test_both_detectors_catch_direct_attacks_without_early_alarms(fitted, attack):
    tr = simulate(seed=1, attack=attack)
    for det in fitted[0.0]:
        alarms = det.alarms(tr)
        assert not alarms[tr.t < attack.start].any(), det.name
        assert alarms[(tr.t >= attack.start) & (tr.t < attack.end)].any(), det.name


def test_no_false_alarms_on_clean_runs(fitted):
    for wm, dets in fitted.items():
        for det in dets:
            assert not any(det.alarms(simulate(seed=s, watermark_std=wm)).any() for s in range(3)), det.name


def test_watermark_exposes_replay(fitted):
    window = lambda tr: (tr.t >= 400) & (tr.t < 550)
    plain = simulate(seed=1, attack=Replay())
    marked = simulate(seed=1, attack=Replay(), watermark_std=0.03)
    assert not fitted[0.0][0].alarms(plain)[window(plain)].any()
    assert fitted[0.03][0].alarms(marked)[window(marked)].any()


def test_quick_experiment_writes_outputs(tmp_path):
    assert experiment_main(["--runs", "2", "--out", str(tmp_path)]) == 0
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert len(metrics["configs"]) == 2
    assert (tmp_path / "replay_attack.png").stat().st_size > 10_000
