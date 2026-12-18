"""Equipment templates built with native ROSS elements and SI units."""

from collections.abc import Sequence
from copy import copy
from operator import index

import numpy as np
import ross


def create_equipment(
    template: str = "rotor",
    *,
    shaft_length_m: float = 0.8,
    shaft_outer_diameter_m: float = 0.045,
    shaft_inner_diameter_m: float = 0.0,
    shaft_elements: int = 4,
    material: ross.Material | None = None,
    disks: Sequence[ross.DiskElement] | None = None,
    bearings: Sequence[ross.BearingElement] | None = None,
) -> ross.Rotor:
    """Build a uniform shaft with a disk and grounded bearings by default.

    Shaft nodes are numbered from 0 through `shaft_elements`. The default disk
    is placed at the middle node (rounded toward node 0 for an odd count).
    Pass native ROSS disks and bearings to set their positions and parameters.
    An empty sequence omits the corresponding elements. A model without
    bearings may have free rigid-body modes.
    """
    if template != "rotor":
        raise ValueError(f"unknown equipment template: {template!r}")
    count = index(shaft_elements)
    if count < 1:
        raise ValueError("shaft_elements must be positive")
    dimensions = (shaft_length_m, shaft_outer_diameter_m, shaft_inner_diameter_m)
    if (
        not np.isfinite(dimensions).all()
        or shaft_length_m <= 0
        or not 0 <= shaft_inner_diameter_m < shaft_outer_diameter_m
    ):
        raise ValueError(
            "shaft length must be positive and diameters must satisfy 0 <= inner < outer"
        )

    material = ross.steel if material is None else material
    shaft = [
        ross.ShaftElement(
            shaft_length_m / count,
            shaft_inner_diameter_m,
            shaft_outer_diameter_m,
            material=material,
        )
        for _ in range(count)
    ]
    if disks is None:
        disks = [
            ross.DiskElement.from_geometry(
                count // 2,
                material,
                0.04,
                shaft_outer_diameter_m,
                0.22 * (shaft_outer_diameter_m / 0.045),
            )
        ]
    if bearings is None:
        bearings = [
            ross.BearingElement(node, kxx=1.0e6, kyy=0.8e6, cxx=1200.0, cyy=900.0)
            for node in (0, count)
        ]
    for element in (*disks, *bearings):
        if element.n not in range(count + 1):
            raise ValueError(f"equipment element refers to unknown shaft node {element.n}")
    for bearing in bearings:
        if bearing.n_link is not None and bearing.n_link not in range(count + 1):
            raise ValueError(f"bearing links to unknown shaft node {bearing.n_link}")

    # Rotor assembly assigns tags and global DOFs to its disk and bearing elements.
    return ross.Rotor(
        shaft, [copy(disk) for disk in disks], [copy(bearing) for bearing in bearings]
    )
