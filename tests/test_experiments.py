import csv
import json

import numpy as np
import pytest
import ross
from scipy.linalg import solve

from robotorchan_twin import (
    Experiment,
    MisalignmentFault,
    OperatingCondition,
    Sensor,
    SupportChangeFault,
    UnbalanceFault,
    create_equipment,
    harmonic_force,
    run_batch,
    shaft_dof,
)


@pytest.fixture(scope="module")
def rotor():
    return create_equipment()


def test_unbalance_force_at_onset_follows_m_e_omega_squared(rotor):
    condition = OperatingCondition(1800, 2000)
    sensors = (Sensor("probe", 2, ("x", "y")),)
    fault = UnbalanceFault(2, 1e-4, start_time=0.01, end_time=0.05, phase_rad=0.25)
    result = Experiment(rotor, sensors, condition, [fault]).run(0.1)
    index = 20
    omega = condition.rpm * np.pi / 30
    phase = omega * fault.start_time + fault.phase_rad
    force = np.zeros(rotor.ndof)
    force[shaft_dof(rotor, 2, "x")] = fault.magnitude * omega**2 * np.cos(phase)
    force[shaft_dof(rotor, 2, "y")] = fault.magnitude * omega**2 * np.sin(phase)
    np.testing.assert_array_equal(result.response.acceleration[:index], 0)
    np.testing.assert_array_equal(result.response.displacement[index], 0)
    np.testing.assert_allclose(
        result.response.acceleration[index], solve(rotor.M(omega), force), atol=1e-12
    )


def test_misalignment_matches_native_ross_parallel_model(rotor):
    condition = OperatingCondition(1800, 2000)
    fault = MisalignmentFault(1, offset_m=2e-4, radial_stiffness_n_m=4e4)
    result = Experiment(rotor, (Sensor("probe", 1),), condition, [fault]).run(0.1)
    omega = condition.rpm * np.pi / 30
    native = ross.MisalignmentFlex(rotor, 1, "parallel", 0, fault.offset_m, 0, 4e4, 0)
    reference = native.run([1], [0.0], [0.0], omega, result.response.time_s)
    assert np.max(np.abs(reference.yout)) > 0
    np.testing.assert_allclose(result.response.displacement, reference.yout, atol=1e-14)
    x_left, x_right = (shaft_dof(rotor, node, "x") for node in (1, 2))
    np.testing.assert_array_equal(native.forces[x_left], -native.forces[x_right])


def test_support_change_preserves_state_and_changes_acceleration(rotor):
    condition = OperatingCondition(1800, 2000)
    sensor = Sensor("probe", 0)
    duration = 0.12
    time_s = condition.time_grid(duration)
    baseline_force = harmonic_force(rotor, time_s, node=1, direction="x", frequency_hz=45)
    healthy = Experiment(rotor, (sensor,), condition).run(duration, force=baseline_force).response
    fault = SupportChangeFault(0, 0.4, 0.7, 0.05, 0.08)
    changed = Experiment(rotor, (sensor,), condition, [fault]).run(duration, force=baseline_force)
    response = changed.response
    onset = 100
    np.testing.assert_allclose(
        response.displacement[: onset + 1], healthy.displacement[: onset + 1]
    )
    np.testing.assert_allclose(response.velocity[: onset + 1], healthy.velocity[: onset + 1])
    np.testing.assert_allclose(response.acceleration[:onset], healthy.acceleration[:onset])
    indices = [shaft_dof(rotor, 0, axis) for axis in ("x", "y", "z")]
    omega = condition.rpm * np.pi / 30
    bearing = rotor.bearing_elements[0]
    delta = np.zeros(rotor.ndof)
    delta[indices] = (1 - fault.stiffness_scale) * bearing.K(omega) @ healthy.displacement[
        onset, indices
    ] + (1 - fault.damping_scale) * bearing.C(omega) @ healthy.velocity[onset, indices]
    np.testing.assert_allclose(
        response.acceleration[onset],
        healthy.acceleration[onset] + solve(rotor.M(omega), delta),
        atol=1e-11,
    )
    assert np.max(np.abs(response.acceleration[160:] - healthy.acceleration[160:])) > 1e-5
    assert bearing.K(omega)[0, 0] == pytest.approx(1e6)


def test_batch_replays_noise_and_exports_separate_labels(rotor, tmp_path):
    condition = OperatingCondition(1800, 2000)
    sensor = Sensor("s1", 2, sampling_rate_hz=1000, noise_std=0.01)
    # Combined force faults coexist. The zero-magnitude experiment stays normal.
    normal = Experiment(rotor, [sensor], condition, [UnbalanceFault(2, 0)])
    failed = Experiment(
        rotor,
        [sensor],
        condition,
        [UnbalanceFault(2, 1e-4, 0.01, 0.03), MisalignmentFault(1, 1e-4, 4e4, 0.02, 0.04)],
    )
    scenarios = {"healthy": normal, "fault": failed}
    first = run_batch(scenarios, 0.05, seed=123)
    second = run_batch(scenarios, 0.05, seed=123)
    np.testing.assert_array_equal(first["healthy"].measurements["s1"].ideal, 0)
    assert first["healthy"].seed != first["fault"].seed
    np.testing.assert_array_equal(
        first["fault"].measurements["s1"].values, second["fault"].measurements["s1"].values
    )
    destination = tmp_path / "dataset"
    first["fault"].save(destination)
    with (destination / "labels.csv").open(newline="") as stream:
        labels = list(csv.DictReader(stream))
    assert len(labels) == 50
    assert [labels[i]["fault_types"] for i in (9, 10, 20, 30, 40)] == [
        "",
        "UnbalanceFault",
        "MisalignmentFault|UnbalanceFault",
        "MisalignmentFault",
        "",
    ]
    with (destination / "measurements.csv").open(newline="") as stream:
        measured = list(csv.DictReader(stream))
    assert "is_fault" not in measured[0]
    assert [row["time_s"] for row in measured] == [row["time_s"] for row in labels]
    metadata = json.loads((destination / "metadata.json").read_text())
    assert metadata["seed"] == first["fault"].seed
    reconstructed = ross.Rotor.load(destination / "rotor.json")
    np.testing.assert_allclose(reconstructed.M(0), rotor.M(0))
    np.testing.assert_array_equal(np.load(destination / "background_force.npy"), 0)
    with pytest.raises(FileExistsError):
        first["fault"].save(destination)


def test_fault_can_start_at_last_sample_and_invalid_boundaries_fail(rotor):
    condition = OperatingCondition(1800, 2000)
    sensors = (Sensor("probe", 2),)
    last = Experiment(rotor, sensors, condition, [UnbalanceFault(2, 1e-4, 0.0095)])
    result = last.run(0.01)
    np.testing.assert_array_equal(result.response.acceleration[:-1], 0)
    assert np.any(result.response.acceleration[-1])
    off_grid = Experiment(rotor, sensors, condition, [UnbalanceFault(2, 1e-4, 0.0093)])
    with pytest.raises(ValueError, match="solver grid"):
        off_grid.run(0.01)
    overlapping = Experiment(
        rotor, sensors, condition, [SupportChangeFault(0, 0.7), SupportChangeFault(0, 0.8)]
    )
    with pytest.raises(ValueError, match="cannot overlap"):
        overlapping.run(0.01)
