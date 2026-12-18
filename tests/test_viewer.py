import pytest

from robotorchan_twin.prototype import example_rotor


def test_render_and_pick_shaft_node():
    pytest.importorskip("pyvista")
    from robotorchan_twin.viewer import rotor_view

    selected = []
    rotor = example_rotor()
    plotter = rotor_view(rotor, selected.append, off_screen=True)
    try:
        plotter.show(window_size=(500, 400), auto_close=False, interactive=False)
        renderer = plotter.renderer
        marker_height = 2 * max(element.odl for element in rotor.shaft_elements)
        renderer.SetWorldPoint(0, marker_height, rotor.nodes_pos[2], 1)
        renderer.WorldToDisplay()
        display_x, display_y, _ = renderer.GetDisplayPoint()
        picker = plotter.iren.picker
        assert picker.Pick(display_x, display_y, 0, renderer) == 1
        assert selected == [2]
    finally:
        plotter.close()
