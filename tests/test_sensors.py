import csv

import numpy as np
import pytest

from robotorchan_twin import (
    Sensor,
    TimeResponse,
    create_equipment,
    harmonic_force,
    measure,
    shaft_dof,
    shaft_node_at,
    shaft_node_position,
    time_response,
    write_measurements_csv,
)


@pytest.fixture(scope="module")
def rotor():
    return create_equipment()


def test_measure_transient_state_by_position_quantity_and_axis(rotor):
    time_s = np.arange(501) / 5000
    force = harmonic_force(rotor, time_s, node=1, direction="x", frequency_hz=43)
    force[:, shaft_dof(rotor, 0, "z")] = 0.1
    response = time_response(rotor, 1800, time_s, force)
    center = shaft_node_at(rotor, (0, 0, 0.4))
    sensors = [
        Sensor("center", center, ("z", "x", "y")),
        Sensor("end-velocity", 0, "x", "velocity"),
        Sensor("end-position", 4, "x", "displacement"),
    ]
    readings = measure(rotor, response, sensors)
    assert readings["center"].position_m == shaft_node_position(rotor, center)
    assert readings["center"].position_m == pytest.approx((0, 0, 0.4))
    assert readings["center"].sampling_rate_hz == pytest.approx(5000)
    np.testing.assert_array_equal(readings["center"].time_s, time_s)
    for sensor, unit in zip(sensors, ("m/s^2", "m/s", "m"), strict=True):
        reading = readings[sensor.sensor_id]
        indices = [shaft_dof(rotor, sensor.node, axis) for axis in sensor.axes]
        expected = getattr(response, sensor.quantity)[:, indices]
        np.testing.assert_array_equal(reading.ideal, expected)
        np.testing.assert_array_equal(reading.values, expected)
        assert reading.unit == unit
    assert np.linalg.norm(readings["center"].values[:, 0]) > 0
    assert not np.allclose(
        readings["center"].values[:, 1], response.acceleration[:, shaft_dof(rotor, 0, "x")]
    )


def test_downsampling_filters_alias_and_uses_only_acquired_time_span(rotor):
    # At 500 Hz the 350 Hz term would appear at 150 Hz without filtering.
    time_s = np.arange(3997) / 2000
    state = np.zeros((time_s.size, rotor.ndof))
    state[:, shaft_dof(rotor, 2, "x")] = np.sin(2 * np.pi * 50 * time_s) + np.sin(
        2 * np.pi * 350 * time_s
    )
    response = TimeResponse(time_s, state, state, state)
    readings = measure(
        rotor,
        response,
        [Sensor("quarter", 2, sampling_rate_hz=500), Sensor("rational", 2, sampling_rate_hz=800)],
    )
    sampled = readings["quarter"]
    assert sampled.time_s.size == 1000
    assert sampled.time_s[-1] <= time_s[-1]
    cropped = sampled.time_s[30:-30]
    expected = np.sin(2 * np.pi * 50 * cropped)
    residual = sampled.values[30:-30, 0] - expected
    assert np.linalg.norm(residual) / np.linalg.norm(expected) < 0.005
    rational = readings["rational"]
    assert rational.time_s.size == 1599
    assert rational.time_s[-1] <= time_s[-1]
    np.testing.assert_allclose(np.diff(rational.time_s), 1 / 800)


def test_noise_is_reproducible_and_csv_contains_observations(rotor, tmp_path):
    time_s = np.arange(10) / 100
    state = np.zeros((time_s.size, rotor.ndof))
    response = TimeResponse(time_s, state, state, state)
    sensors = [
        Sensor("first", 1, ("x", "y"), noise_std=0.1),
        Sensor("second", 2, sampling_rate_hz=50, noise_std=0.1),
    ]
    a = measure(rotor, response, sensors, seed=12)
    b = measure(rotor, response, sensors, seed=12)
    c = measure(rotor, response, sensors, seed=13)
    for key, reading in a.items():
        np.testing.assert_array_equal(reading.values, b[key].values)
        np.testing.assert_array_equal(reading.ideal, 0.0)
        assert not np.array_equal(reading.values, c[key].values)

    output = tmp_path / "measurements.csv"
    write_measurements_csv(a, output)
    with output.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 25
    assert rows[0] == {
        "time_s": "0.0",
        "sensor_id": "first",
        "axis": "x",
        "value": str(a["first"].values[0, 0]),
        "unit": "m/s^2",
        "sampling_rate_hz": "100.0",
        "node": "1",
        "quantity": "acceleration",
    }
    assert rows[-1]["sensor_id"] == "second"
    assert float(rows[-1]["time_s"]) == pytest.approx(0.08)
    assert float(rows[-1]["sampling_rate_hz"]) == 50


def test_rejects_unsupported_positions_and_ambiguous_coordinates(rotor):
    with pytest.raises(ValueError, match="exactly one"):
        shaft_node_at(rotor, (0.01, 0, 0.4))
    with pytest.raises(ValueError, match="exactly one"):
        shaft_node_at(rotor, (0, 0, 0.3), tolerance_m=0.101)
    with pytest.raises(ValueError, match="unknown shaft node"):
        shaft_node_position(rotor, -1)


def test_rejects_duplicate_ids_and_upsampling(rotor):
    time_s = np.arange(10) / 100
    state = np.zeros((time_s.size, rotor.ndof))
    response = TimeResponse(time_s, state, state, state)
    with pytest.raises(ValueError, match="duplicate sensor_id"):
        measure(rotor, response, [Sensor("a", 0), Sensor("a", 2)])
    with pytest.raises(ValueError, match="exceeds"):
        measure(rotor, response, [Sensor("a", 0, sampling_rate_hz=200)])
    with pytest.raises(ValueError, match="unique"):
        Sensor("a", 0, ("x", "x"))
