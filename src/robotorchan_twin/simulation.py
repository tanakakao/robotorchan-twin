"""Constant-speed linear rotor response with ROSS and SI units."""

import warnings
from dataclasses import dataclass
from operator import index

import numpy as np
import ross
from scipy.linalg import LinAlgWarning, solve


@dataclass(frozen=True)
class TimeResponse:
    """Generalized response in ROSS DOF order, with one row per time sample.

    Translational coordinates are in m and rotational coordinates in rad.
    Velocity and acceleration are their time derivatives in SI.
    """

    time_s: np.ndarray
    displacement: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray


@dataclass(frozen=True)
class FrequencyResponse:
    """Complex response to unit sinusoidal force between two transverse DOFs."""

    frequency_hz: np.ndarray
    displacement_per_n: np.ndarray

    @property
    def velocity_per_n(self) -> np.ndarray:
        return (2j * np.pi * self.frequency_hz) * self.displacement_per_n

    @property
    def acceleration_per_n(self) -> np.ndarray:
        return -((2 * np.pi * self.frequency_hz) ** 2) * self.displacement_per_n


def shaft_dof(rotor: ross.Rotor, node: int, direction: str) -> int:
    """Resolve a ROSS shaft node's translation to a system index."""
    node = index(node)
    if direction not in ("x", "y", "z"):
        raise ValueError("direction must be x, y or z")
    key = f"{direction}_{node}"
    for element in rotor.shaft_elements:
        if key in element.dof_global_index:
            return element.dof_global_index[key]
    if node in rotor.nodes:
        raise ValueError(f"shaft node {node} has no {direction!r} translation DOF")
    raise ValueError(f"unknown shaft node {node}")


def _time_grid(time_s: np.ndarray) -> np.ndarray:
    time_s = np.asarray(time_s, dtype=float)
    if time_s.ndim != 1 or time_s.size < 2 or not np.isfinite(time_s).all() or time_s[0] != 0:
        raise ValueError("time_s must be a finite 1-D grid starting at zero")
    steps = np.diff(time_s)
    if steps[0] <= 0 or not np.allclose(steps, steps[0], rtol=1e-8, atol=0):
        raise ValueError("time_s must have a positive uniform step")
    return time_s


def _angular_speed(rpm: float) -> float:
    rpm = float(rpm)
    if not np.isfinite(rpm):
        raise ValueError("rpm must be finite")
    return rpm * (np.pi / 30)


def harmonic_force(
    rotor: ross.Rotor,
    time_s: np.ndarray,
    *,
    node: int,
    direction: str,
    frequency_hz: float,
    amplitude_n: float = 1.0,
    phase_rad: float = 0.0,
) -> np.ndarray:
    """Sample a transverse cosine force in N into a ROSS generalized force array."""
    if direction not in ("x", "y"):
        raise ValueError("force direction must be x or y")
    dof = shaft_dof(rotor, node, direction)
    time_s = _time_grid(time_s)
    if not np.isfinite((frequency_hz, amplitude_n, phase_rad)).all() or amplitude_n < 0:
        raise ValueError("frequency, nonnegative amplitude and phase must be finite")
    nyquist = 0.5 / (time_s[1] - time_s[0])
    if not 0 <= frequency_hz < nyquist:
        raise ValueError("excitation frequency must be nonnegative and below Nyquist")
    force = np.zeros((time_s.size, rotor.ndof))
    force[:, dof] = amplitude_n * np.cos(2 * np.pi * frequency_hz * time_s + phase_rad)
    return force


def time_response(
    rotor: ross.Rotor,
    rpm: float,
    time_s: np.ndarray,
    force: np.ndarray,
) -> TimeResponse:
    """Compute transient response from rest for a passive linear ROSS rotor.

    Speed is constant and signed in rpm. Force input uses ROSS generalized
    DOF order (N or N·m) on a uniform grid starting at zero. Bearing
    coefficients in the time-domain model are frozen at the operating speed.
    """
    omega = _angular_speed(rpm)
    time_s = _time_grid(time_s)
    force = _force_history(rotor, time_s, force)
    return _linear_response(rotor, omega, time_s, force)


def _force_history(rotor: ross.Rotor, time_s: np.ndarray, force: np.ndarray) -> np.ndarray:
    if np.iscomplexobj(force):
        raise ValueError("time-domain forces must be real")
    force = np.asarray(force, dtype=float)
    if force.shape != (time_s.size, rotor.ndof) or not np.isfinite(force).all():
        raise ValueError("force must be finite and shaped (samples, rotor.ndof)")
    return force


def _linear_response(
    rotor: ross.Rotor,
    omega: float,
    time_s: np.ndarray,
    force: np.ndarray,
    initial_state: np.ndarray | None = None,
) -> TimeResponse:
    if time_s.size == 1:
        # A fault can switch at the last sample, leaving only the boundary state.
        displacement, velocity = np.split(np.atleast_2d(initial_state), 2, axis=1)
    else:
        _, displacement, state = rotor.time_response(omega, force, time_s, ic=initial_state)
        velocity = state[:, rotor.ndof :]
    mass = rotor.M(omega)
    stiffness = rotor.K(omega)
    damping = rotor.C(omega) + omega * rotor.G()
    residual = force - displacement @ stiffness.T - velocity @ damping.T
    acceleration = solve(mass, residual.T).T
    return TimeResponse(time_s.copy(), displacement, velocity, acceleration)


def frequency_response(
    rotor: ross.Rotor,
    rpm: float,
    frequency_hz: np.ndarray,
    *,
    force_node: int,
    force_direction: str,
    response_node: int,
    response_direction: str,
) -> FrequencyResponse:
    """Sweep positive excitation frequencies in Hz at fixed signed shaft rpm.

    The force phasor is 1 N. The response uses the exp(+i 2π f t) convention.
    ROSS 2.3 evaluates the bearing coefficients at shaft speed, as in the
    time-domain model.
    """
    omega = _angular_speed(rpm)
    frequencies = np.asarray(frequency_hz, dtype=float)
    if (
        frequencies.ndim != 1
        or not frequencies.size
        or not np.isfinite(frequencies).all()
        or np.any(frequencies <= 0)
    ):
        raise ValueError("frequency_hz must be a nonempty 1-D array of positive frequencies")
    if force_direction not in ("x", "y") or response_direction not in ("x", "y"):
        raise ValueError("force and response directions must be x or y")
    drive = shaft_dof(rotor, force_node, force_direction)
    output = shaft_dof(rotor, response_node, response_direction)
    with warnings.catch_warnings():
        # ROSS can replace the undefined result of a singular LU solve with zeros.
        warnings.simplefilter("error", LinAlgWarning)
        receptance = np.array(
            [
                rotor.transfer_matrix(speed=omega, frequency=2 * np.pi * frequency)[output, drive]
                for frequency in frequencies
            ]
        )
    return FrequencyResponse(frequencies.copy(), receptance)
