import json

import pytest

from robotorchan_twin import create_equipment, search_sensor_layouts


def test_bayesian_search_uses_same_initial_draws_and_keeps_budget():
    pytest.importorskip("robotorchan")
    rotor = create_equipment()
    layouts = [((int(node), axis),) for node in rotor.nodes for axis in "xy"]
    seen = []

    def objective(layout):
        seen.append(layout)
        node, axis = layout[0]
        return 1 - abs(node - 3) / 5 + 0.1 * (axis == "y")

    bo = search_sensor_layouts(rotor, layouts, objective, budget=4, seed=7)
    assert tuple(t.layout for t in bo) == tuple(seen)
    assert len(set(seen)) == 4
    random = search_sensor_layouts(rotor, layouts, objective, budget=4, seed=7, method="random")
    assert bo[:2] == random[:2]
    assert {t.layout for t in bo}.issubset(layouts)


def test_layout_validation_rejects_permutations_of_one_layout():
    rotor = create_equipment()
    left = ((0, "x"), (2, "y"))
    right = tuple(reversed(left))
    with pytest.raises(ValueError, match="unique"):
        search_sensor_layouts(rotor, [left, right], lambda _: 0, budget=1, method="random")


def test_sensor_placement_notebook_executes():
    pytest.importorskip("robotorchan")
    pytest.importorskip("robotorchan_anomaly")
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    from pathlib import Path

    examples = Path(__file__).resolve().parents[1] / "examples"
    notebook = nbformat.read(examples / "sensor_placement.ipynb", as_version=4)
    # The CI smoke run takes one seed with one BO step. The published
    # benchmark uses all three seeds and three BO steps per search.
    setup = next(cell for cell in notebook.cells if cell.metadata.get("tags") == ["parameters"])
    setup.source = "budget = 3\nseeds = (7,)"
    executed = nbclient.NotebookClient(
        notebook,
        timeout=160,
        kernel_name="python3",
        resources={"metadata": {"path": str(examples)}},
    ).execute()
    output = next(
        out.text
        for cell in executed.cells
        if cell.cell_type == "code"
        for out in cell.outputs
        if out.output_type == "stream" and out.text.startswith("{")
    )
    assert json.loads(output) == {"comparisons": 6, "holdout_faults_per_comparison": 12}
