"""Optional 3D visualization of selectable shaft nodes."""

from collections.abc import Callable

import numpy as np
import pyvista as pv
import ross
from vtkmodules.vtkRenderingCore import vtkPointPicker


def rotor_view(
    rotor: ross.Rotor,
    on_node: Callable[[int], None],
    *,
    off_screen: bool = False,
) -> pv.Plotter:
    """Build a scene. Right-click a marked shaft node to report its ROSS ID."""
    plotter = pv.Plotter(off_screen=off_screen)
    _show_rotor(plotter, rotor, on_node)
    return plotter


def _show_rotor(plotter, rotor: ross.Rotor, on_node: Callable[[int], None]) -> pv.PolyData:
    positions = dict(zip(rotor.nodes, rotor.nodes_pos, strict=True))

    for element in rotor.shaft_elements:
        start, end = positions[element.n_l], positions[element.n_r]
        shaft = pv.Cylinder(
            center=(0, 0, (start + end) / 2),
            direction=(0, 0, 1),
            radius=element.odl / 2,
            height=end - start,
        )
        plotter.add_mesh(shaft, color="slategray", pickable=False)

    shaft_radius = max(element.odl for element in rotor.shaft_elements) / 2
    for disk in rotor.disk_elements:
        # ROSS DiskElement stores mass and inertias. These glyphs are schematic.
        mesh = pv.Cylinder(
            center=(0, 0, positions[disk.n]),
            direction=(0, 0, 1),
            radius=3 * shaft_radius,
            height=shaft_radius,
        )
        plotter.add_mesh(mesh, color="steelblue", pickable=False)

    for bearing in rotor.bearing_elements:
        if bearing.n in positions:
            ring = pv.Disc(
                center=(0, 0, positions[bearing.n]),
                normal=(0, 0, 1),
                inner=shaft_radius * 0.95,
                outer=shaft_radius * 1.8,
                c_res=48,
            )
            plotter.add_mesh(ring, color="dimgray", pickable=False)

    # Display offsets are for visibility. Each marker carries its ROSS node ID.
    marker_height = 4 * shaft_radius
    nodes = pv.PolyData(np.array([(0, marker_height, z) for z in positions.values()]))
    nodes.point_data["ross_node"] = np.array(list(positions))
    plotter.add_mesh(nodes, style="points", color="orange", point_size=15)
    plotter.add_axes()
    plotter.camera_position = "iso"

    def picked(_point: np.ndarray, picker: vtkPointPicker) -> None:
        point_id = picker.GetPointId()
        if picker.GetDataSet() is nodes and 0 <= point_id < nodes.n_points:
            on_node(int(nodes.point_data["ross_node"][point_id]))

    plotter.enable_point_picking(
        picked, picker="point", use_picker=True, show_point=False, show_message=False
    )
    return nodes
