"""Phase 1 entry points for the original equipment and acceleration example."""

import numpy as np
import ross

from .equipment import create_equipment
from .simulation import shaft_dof, time_response


def example_rotor() -> ross.Rotor:
    """Construct the default steel shaft, disk and two damped bearings."""
    return create_equipment()


def acceleration(
    rotor: ross.Rotor,
    rpm: float,
    time_s: np.ndarray,
    force: np.ndarray,
    *,
    node: int,
    direction: str,
) -> np.ndarray:
    """Compute ideal acceleration in m/s² at a transverse shaft DOF."""
    if direction not in ("x", "y"):
        raise ValueError("direction must be x or y")
    dof = shaft_dof(rotor, node, direction)
    return time_response(rotor, rpm, time_s, force).acceleration[:, dof]
