from dataclasses import replace

import numpy as np
import pytest

from robotorchan_twin import (
    Experiment,
    OperatingCondition,
    Sensor,
    UnbalanceFault,
    create_equipment,
    harmonic_force,
)
from robotorchan_twin.monitoring import compare_detectors


@pytest.fixture(scope="module")
def monitoring_runs():
    pytest.importorskip("robotorchan_anomaly")
    pytest.importorskip("sklearn")
    rotor = create_equipment()
    condition = OperatingCondition(1800, 2000)
    duration = 1.0
    time_s = condition.time_grid(duration)
    sensors = (Sensor("disk", 2, noise_std=0.001),)

    def simulate(name, seed, amplitude, faults=()):
        force = harmonic_force(
            rotor, time_s, node=1, direction="x", frequency_hz=43, amplitude_n=amplitude
        )
        return Experiment(rotor, sensors, condition, faults).run(
            duration, force=force, seed=seed, scenario_id=name
        )

    train = [simulate(f"train-{i}", i, amplitude) for i, amplitude in enumerate((0.9, 1, 1.1))]
    cal = [simulate(f"cal-{i}", 10 + i, 0.91 + i * 0.02) for i in range(10)]
    normal = simulate("normal", 31, 1.05)
    fault = simulate("fault", 32, 1.05, (UnbalanceFault(2, 0.001, 0.384, 0.896),))
    return train, cal, normal, fault


def test_monitoring_scores_held_out_runs_and_times_at_last_acquired_sample(monitoring_runs):
    train, calibration, normal, fault = monitoring_runs
    reports = compare_detectors(
        train, calibration, [normal, fault], sensor_id="disk", warmup_seconds=0.128
    )
    assert {r.detector for r in reports} == {"mad", "isolation_forest", "pca", "gp"}
    assert len(reports) == 8
    expected_time = normal.response.time_s[np.arange(511, 2000, 256)]
    for report in reports:
        np.testing.assert_array_equal(report.decision_time_s, expected_time)
        assert np.isfinite(report.score).all()
        assert report.coverage.abstention_rate == 0
        if report.scenario_id == "normal":
            assert report.events.recall is None
        else:
            assert len(report.events.matches) + len(report.events.missed_faults) == 1
    detected = [
        match
        for report in reports
        if report.scenario_id == "fault"
        for match in report.events.matches
    ]
    assert detected
    assert all(0 <= match.delay_seconds < 0.896 - 0.384 for match in detected)


def test_split_guards_reject_group_overlap_and_labels_in_reference(monitoring_runs):
    train, calibration, normal, fault = monitoring_runs
    with pytest.raises(ValueError, match="scenario_id must be unique"):
        compare_detectors(train, calibration, [train[0]], sensor_id="disk")
    with pytest.raises(ValueError, match="same waveform"):
        compare_detectors(
            train, calibration, [replace(train[0], scenario_id="different-name")], sensor_id="disk"
        )
    with pytest.raises(ValueError, match="whole normal experiments"):
        compare_detectors(train, [fault], [normal], sensor_id="disk")


def test_delay_guard_rejects_offline_resampled_measurements(monitoring_runs):
    train, calibration, normal, _ = monitoring_runs
    reading = normal.measurements["disk"]
    resampled = replace(normal, measurements={"disk": replace(reading, sampling_rate_hz=1000)})
    with pytest.raises(ValueError, match="solver sampling rate"):
        compare_detectors(train, calibration, [resampled], sensor_id="disk")
