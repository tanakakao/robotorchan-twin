"""Finite sensor placement search using an optional robotorchan surrogate."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from operator import index
from typing import Literal

import numpy as np
import ross

from .simulation import shaft_dof

Layout = tuple[tuple[int, str], ...]


@dataclass(frozen=True)
class LayoutTrial:
    """An evaluated sensor layout and its objective (larger is better)."""

    layout: Layout
    score: float


def _select_bayesian(encoded, observed, scores, remaining) -> int:
    import torch
    from botorch.acquisition.analytic import LogExpectedImprovement
    from botorch.optim import optimize_acqf_discrete
    from robotorchan.models import SingleTaskGP

    features = torch.as_tensor(encoded, dtype=torch.double)
    train_y = torch.tensor(scores, dtype=torch.double).unsqueeze(-1)
    model = SingleTaskGP(features[observed], train_y)
    model.fit(optimizer_kwargs={"options": {"maxiter": 60}})
    acquisition = LogExpectedImprovement(model, best_f=train_y.max())
    choices = features[remaining]
    candidate, _ = optimize_acqf_discrete(acquisition, q=1, choices=choices)
    selected = torch.nonzero((choices == candidate).all(dim=1), as_tuple=True)[0].item()
    return remaining[selected]


def search_sensor_layouts(
    equipment: ross.Rotor,
    layouts: Sequence[Layout],
    objective: Callable[[Layout], float],
    *,
    budget: int,
    seed: int = 0,
    method: Literal["bayesian", "random"] = "bayesian",
) -> tuple[LayoutTrial, ...]:
    """Search a finite set of fixed-size layouts without replacing candidates.

    Each layout consists of (node, direction) pairs, with one sensor per node.
    The GP uses the normalized axial coordinate and one-hot direction of each
    sensor, ordered by node. Both methods start with the same seeded draws
    when given the same layouts and seed. Only selected layouts call objective.
    """
    count = index(budget)
    if not 1 <= count <= len(layouts):
        raise ValueError("budget must be between one and the number of layouts")
    if method not in ("bayesian", "random"):
        raise ValueError("method must be bayesian or random")
    candidates = [tuple(sorted(layout)) for layout in layouts]
    sizes = {len(layout) for layout in candidates}
    if len(sizes) != 1 or 0 in sizes or len(set(candidates)) != len(candidates):
        raise ValueError("layouts must be unique and have a common nonzero size")

    positions = dict(zip(equipment.nodes, equipment.nodes_pos, strict=True))
    left, right = min(positions.values()), max(positions.values())
    encoded = []
    for layout in candidates:
        if len({node for node, _ in layout}) != len(layout):
            raise ValueError("a layout may use each shaft node at most once")
        row = []
        for node, direction in layout:
            shaft_dof(equipment, node, direction)
            row.extend(
                [(positions[node] - left) / (right - left), *(float(direction == a) for a in "xyz")]
            )
        encoded.append(row)
    encoded = np.asarray(encoded)
    if len(np.unique(encoded, axis=0)) != len(candidates):
        raise ValueError("candidate layouts must have distinct physical encodings")

    rng = np.random.default_rng(seed)
    remaining = list(rng.permutation(len(candidates)))
    observed = []
    trials = []
    for step in range(count):
        if method == "random" or step < 2 or len(remaining) == 1:
            selected = remaining[0]
        else:
            selected = _select_bayesian(encoded, observed, [t.score for t in trials], remaining)
        score = float(objective(candidates[selected]))
        if not np.isfinite(score):
            raise ValueError("layout objective must return a finite score")
        trials.append(LayoutTrial(candidates[selected], score))
        observed.append(selected)
        remaining.remove(selected)
    return tuple(trials)
