"""Phase 1 probe for constant-speed linear rotors and ideal transverse sensors."""

from operator import index

import numpy as np
import ross
from scipy.linalg import solve


def example_rotor() -> ross.Rotor:
    """Construct a steel shaft, one disk and two grounded damped bearings."""
    shaft = [ross.ShaftElement(0.2, 0.0, 0.045, material=ross.steel) for _ in range(4)]
    disk = ross.DiskElement.from_geometry(2, ross.steel, 0.04, 0.045, 0.22)
    bearings = [
        ross.BearingElement(node, kxx=1.0e6, kyy=0.8e6, cxx=1200.0, cyy=900.0) for node in (0, 4)
    ]
    return ross.Rotor(shaft, [disk], bearings)


def shaft_dof(rotor: ross.Rotor, node: int, direction: str) -> int:
    """Resolve a ROSS shaft node's transverse translation to a system index."""
    node = index(node)
    if direction not in ("x", "y"):
        raise ValueError("direction must be x or y")
    key = f"{direction}_{node}"
    for element in rotor.shaft_elements:
        if key in element.dof_global_index:
            return element.dof_global_index[key]
    raise ValueError(f"unknown shaft node {node}")


def acceleration(
    rotor: ross.Rotor,
    rpm: float,
    time_s: np.ndarray,
    force: np.ndarray,
    *,
    node: int,
    direction: str,
) -> np.ndarray:
    """Compute ideal nodal acceleration in m/s² from a zero initial state.

    Pass a constant signed RPM and a uniform time grid starting at zero.
    Force columns follow the rotor's generalized DOFs (N or N·m in SI).
    The passive rotor is evaluated at constant operating coefficients.
    """
    dof = shaft_dof(rotor, node, direction)
    time_s = np.asarray(time_s, dtype=float)
    force = np.asarray(force, dtype=float)
    rpm = float(rpm)
    if not np.isfinite(rpm):
        raise ValueError("rpm must be finite")
    if time_s.ndim != 1 or time_s.size < 2 or not np.isfinite(time_s).all() or time_s[0] != 0:
        raise ValueError("time_s must be a finite 1-D grid starting at zero")
    steps = np.diff(time_s)
    if steps[0] <= 0 or not np.allclose(steps, steps[0], rtol=1e-8, atol=0):
        raise ValueError("time_s must have a positive uniform step")
    if force.shape != (time_s.size, rotor.ndof) or not np.isfinite(force).all():
        raise ValueError("force must be finite and shaped (samples, rotor.ndof)")

    omega = rpm * np.pi / 30
    response = rotor.run_time_response(omega, force, time_s)
    displacement = response.yout
    velocity = response.xout[:, rotor.ndof :]
    mass = rotor.M(omega)
    stiffness = rotor.K(omega)
    damping = rotor.C(omega) + omega * rotor.G()
    residual = force - displacement @ stiffness.T - velocity @ damping.T
    return solve(mass, residual.T)[dof]
