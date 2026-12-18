import numpy as np
import pytest
from scipy.linalg import solve

from robotorchan_twin.prototype import acceleration, example_rotor, shaft_dof


@pytest.fixture(scope="module")
def rotor():
    return example_rotor()


def test_zero_force_and_initial_force_balance(rotor):
    time_s = np.arange(20) / 5000
    force = np.zeros((time_s.size, rotor.ndof))
    node, direction = 2, "x"
    dof = shaft_dof(rotor, node, direction)
    np.testing.assert_array_equal(
        acceleration(rotor, 0, time_s, force, node=node, direction=direction), 0.0
    )

    force[:, dof] = 1.0
    values = acceleration(rotor, 0, time_s, force, node=node, direction=direction)
    assert values[0] == pytest.approx(solve(rotor.M(0), force[0])[dof])


@pytest.mark.parametrize(("node", "direction"), [(0, "x"), (2, "x"), (2, "y")])
def test_synchronous_acceleration_matches_frequency_response(rotor, node, direction):
    frequency_hz = 30
    omega = 2 * np.pi * frequency_hz
    time_s = np.arange(8000) / 4000
    x_dof = shaft_dof(rotor, 2, "x")
    y_dof = shaft_dof(rotor, 2, "y")
    amplitude = np.zeros(rotor.ndof, dtype=complex)
    amplitude[x_dof] = 1
    amplitude[y_dof] = -1j
    phase = np.exp(1j * omega * time_s)
    force = (phase[:, None] * amplitude).real
    result = acceleration(rotor, 1800, time_s, force, node=node, direction=direction)

    dof = shaft_dof(rotor, node, direction)
    harmonic_displacement = rotor.transfer_matrix(speed=omega, frequency=omega) @ amplitude
    expected = (-(omega**2) * harmonic_displacement[dof] * phase).real
    late = time_s >= 1.5
    relative_error = np.linalg.norm((result - expected)[late]) / np.linalg.norm(expected[late])
    assert relative_error < 0.002


@pytest.mark.parametrize(("node", "direction"), [(-1, "x"), (99, "x"), (2, "alpha")])
def test_unsupported_location_or_direction(rotor, node, direction):
    with pytest.raises(ValueError):
        shaft_dof(rotor, node, direction)


def test_rejects_nonuniform_grid(rotor):
    with pytest.raises(ValueError, match="uniform"):
        acceleration(rotor, 0, [0, 0.1, 0.3], np.zeros((3, rotor.ndof)), node=2, direction="x")
