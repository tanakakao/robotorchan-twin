"""Physical faults for passive single-shaft ROSS experiments."""

from copy import copy
from dataclasses import dataclass

import numpy as np
import ross

from .simulation import shaft_dof


@dataclass(frozen=True)
class UnbalanceFault:
    """Rotating unbalance at a shaft node, with magnitude in kg·m."""

    node: int
    magnitude: float
    start_time: float = 0.0
    end_time: float | None = None
    phase_rad: float = 0.0


@dataclass(frozen=True)
class MisalignmentFault:
    """Parallel y-offset of a flexible coupling spanning one shaft element."""

    shaft_element: int
    offset_m: float
    radial_stiffness_n_m: float
    start_time: float = 0.0
    end_time: float | None = None


@dataclass(frozen=True)
class SupportChangeFault:
    """Scale a grounded bearing's stiffness and damping at the operating speed."""

    node: int
    stiffness_scale: float = 1.0
    damping_scale: float = 1.0
    start_time: float = 0.0
    end_time: float | None = None


Fault = UnbalanceFault | MisalignmentFault | SupportChangeFault


def _nonnegative(*values: float) -> None:
    if not np.isfinite(values).all() or any(value < 0 for value in values):
        raise ValueError("fault magnitudes and scales must be finite and nonnegative")


def _bearing_at(rotor: ross.Rotor, node: int) -> ross.BearingElement:
    bearings = [bearing for bearing in rotor.bearing_elements if bearing.n == node]
    if len(bearings) != 1 or type(bearings[0]) is not ross.BearingElement:
        raise ValueError("support change requires one plain BearingElement at the specified node")
    bearing = bearings[0]
    if bearing.n_link is not None:
        raise ValueError("support change requires a grounded bearing")
    return bearing


def _enabled(rotor: ross.Rotor, fault: Fault) -> bool:
    if isinstance(fault, UnbalanceFault):
        shaft_dof(rotor, fault.node, "x")
        _nonnegative(fault.magnitude)
        if not np.isfinite(fault.phase_rad):
            raise ValueError("unbalance phase must be finite")
        return fault.magnitude > 0
    if isinstance(fault, MisalignmentFault):
        if rotor.number_dof != 6 or all(e.n != fault.shaft_element for e in rotor.shaft_elements):
            raise ValueError("misalignment requires a valid six-DOF shaft element")
        _nonnegative(fault.offset_m, fault.radial_stiffness_n_m)
        return fault.offset_m > 0 and fault.radial_stiffness_n_m > 0
    if isinstance(fault, SupportChangeFault):
        _bearing_at(rotor, fault.node)
        _nonnegative(fault.stiffness_scale, fault.damping_scale)
        return (fault.stiffness_scale, fault.damping_scale) != (1, 1)
    raise TypeError(f"unsupported fault: {type(fault).__name__}")


def _force_at(
    rotor: ross.Rotor,
    fault: UnbalanceFault | MisalignmentFault,
    omega: float,
    time_s: np.ndarray,
) -> np.ndarray:
    if isinstance(fault, UnbalanceFault):
        return rotor.unbalance_force_over_time(
            [fault.node], [fault.magnitude], [fault.phase_rad], omega, time_s
        ).T

    coupling = ross.MisalignmentFlex(
        rotor,
        fault.shaft_element,
        "parallel",
        mis_distance_x=0.0,
        mis_distance_y=fault.offset_m,
        mis_angle=0.0,
        radial_stiffness=fault.radial_stiffness_n_m,
        bending_stiffness=0.0,
    )
    return coupling.compute_reaction_force(omega * time_s).T


def _changed_supports(
    rotor: ross.Rotor, changes: list[SupportChangeFault], omega: float
) -> ross.Rotor:
    replacements = {}
    for fault in changes:
        bearing = _bearing_at(rotor, fault.node)
        k = fault.stiffness_scale * bearing.K(omega)
        c = fault.damping_scale * bearing.C(omega)
        m = bearing.M(omega)
        replacements[fault.node] = ross.BearingElement(
            bearing.n,
            kxx=k[0, 0],
            kxy=k[0, 1],
            kyx=k[1, 0],
            kyy=k[1, 1],
            kzz=k[2, 2],
            cxx=c[0, 0],
            cxy=c[0, 1],
            cyx=c[1, 0],
            cyy=c[1, 1],
            czz=c[2, 2],
            mxx=m[0, 0],
            mxy=m[0, 1],
            myx=m[1, 0],
            myy=m[1, 1],
            mzz=m[2, 2],
            tag=bearing.tag,
        )
    bearings = [
        replacements[b.n] if b.n in replacements else copy(b) for b in rotor.bearing_elements
    ]
    return ross.Rotor(
        rotor.shaft_elements,
        [copy(disk) for disk in rotor.disk_elements],
        bearings,
        [copy(point_mass) for point_mass in rotor.point_mass_elements],
    )
