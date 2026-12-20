"""Select single and paired shaft sensors, then evaluate on unseen fault runs."""

import argparse
import json
from itertools import combinations
from pathlib import Path
from statistics import median

import numpy as np
from anomaly_monitoring import build_runs, evaluation_cases, make_simulator
from robotorchan_anomaly import RankCalibrator
from sklearn.preprocessing import StandardScaler

from robotorchan_twin import Sensor, create_equipment
from robotorchan_twin.monitoring import _fit_pca_score, _replay, _split_windows, _Windows, _windows
from robotorchan_twin.placement import Layout, LayoutTrial, search_sensor_layouts

_WINDOW = 256
_SEGMENT = 128
_BANDS = ((15, 38), (38, 55), (55, 90), (90, 180))
_WARMUP = 0.25


def _joined(windows):
    return _Windows(
        windows[0].time_s, np.column_stack([w.features for w in windows]), windows[0].rpm
    )


class _Design:
    """Keep the design features and calibration references separate from holdout data."""

    def __init__(self, training, calibration, design, channels):
        self.design = design
        self.models = {}
        self.data = {
            (node, axis): _split_windows(
                (training, calibration, design),
                f"node-{node}",
                axis,
                _WINDOW,
                _SEGMENT,
                _BANDS,
                _WARMUP,
            )
            for node, axis in channels
        }

    def fit(self, layout: Layout):
        if layout not in self.models:
            train, cal, design = [
                [
                    _joined(run)
                    for run in zip(*(self.data[channel][split] for channel in layout), strict=True)
                ]
                for split in range(3)
            ]
            reference = np.stack([run.features[-1] for run in train])
            scaler = StandardScaler().fit(reference)
            scorer = _fit_pca_score(scaler.transform(reference), scaler)
            scores = scorer(
                np.stack([run.features[-1] for run in cal]), np.asarray([run.rpm for run in cal])
            )
            calibration = RankCalibrator(alpha=0.1, score_id="pca", profile_id=str(layout)).fit(
                scores
            )
            assessment = _evaluate(self.design, design, scorer, calibration, len(layout))
            self.models[layout] = (scorer, calibration, assessment)
        return self.models[layout]

    def objective(self, layout):
        return self.fit(layout)[2]["utility"]


def _evaluate(runs, windows, scorer, calibration, sensor_count):
    reports = [
        _replay(run, "pca", features, scorer, calibration)
        for run, features in zip(runs, windows, strict=True)
    ]
    delays = [match.delay_seconds for r in reports for match in r.events.matches]
    total_faults = len(delays) + sum(len(r.events.missed_faults) for r in reports)
    false_alarms = sum(len(r.events.false_alarm_ids) for r in reports)
    duplicates = sum(len(r.events.duplicate_alarm_ids) for r in reports)
    normal_seconds = sum(r.events.normal_seconds for r in reports)
    utility = (
        (len(delays) - 0.25 * sum(delays)) / total_faults
        - 0.5 * false_alarms / len(runs)
        - 0.03 * (sensor_count - 1)
    )
    return {
        "utility": utility,
        "detected": len(delays),
        "faults": total_faults,
        "false_alarms": false_alarms,
        "duplicate_alarms": duplicates,
        "normal_seconds": normal_seconds,
        "median_delay_s": median(delays) if delays else None,
    }


def benchmark(*, budget=5, seeds=(7, 19, 41)):
    rotor = create_equipment()
    sensors = tuple(
        Sensor(f"node-{node}", int(node), ("x", "y"), noise_std=0.002) for node in rotor.nodes
    )
    channels = tuple((sensor.node, axis) for sensor in sensors for axis in sensor.axes)
    train, cal, design_cases = build_runs(2026, rotor, sensors)
    design = _Design(train, cal, [run for run, _, _ in design_cases], channels)
    choices = {
        count: [
            layout
            for layout in combinations(channels, count)
            if len({node for node, _ in layout}) == count
        ]
        for count in (1, 2)
    }
    fixed = {1: ((2, "x"),), 2: ((0, "x"), (4, "x"))}
    selected = []
    for count, layouts in choices.items():
        for seed in seeds:
            for method in ("bayesian", "random"):
                trials = search_sensor_layouts(
                    rotor, layouts, design.objective, budget=budget, seed=seed, method=method
                )
                selected.append((method, count, seed, trials))
        layout = fixed[count]
        selected.append(("fixed", count, None, (LayoutTrial(layout, design.objective(layout)),)))

    # Generate independent, differently conditioned runs only after selection.
    simulate = make_simulator(2226, rotor, sensors)
    holdout_cases = evaluation_cases(
        simulate, (1725, 2025), (("low", 0.35), ("high", 0.8)), prefix="holdout"
    )
    holdout = [run for run, _, _ in holdout_cases]
    cached = {}
    rows = []
    for method, count, seed, trials in selected:
        best = max(trials, key=lambda t: t.score)
        scorer, calibration, design_report = design.fit(best.layout)
        if best.layout not in cached:
            features = [
                _joined(
                    [
                        _windows(
                            run.measurements[f"node-{node}"],
                            run.measurements[f"node-{node}"].sensor.axes.index(axis),
                            run.experiment.condition.rpm,
                            _WINDOW,
                            _SEGMENT,
                            _BANDS,
                            _WARMUP,
                        )
                        for node, axis in best.layout
                    ]
                )
                for run in holdout
            ]
            cached[best.layout] = _evaluate(holdout, features, scorer, calibration, count)
        rows.append(
            {
                "method": method,
                "sensor_count": count,
                "seed": seed,
                "layout": best.layout,
                "design": design_report,
                "holdout": cached[best.layout],
                "trials": [{"layout": t.layout, "utility": t.score} for t in trials],
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("sensor-placement.json"))
    parser.add_argument("--budget", type=int, default=5)
    args = parser.parse_args()
    rows = benchmark(budget=args.budget)
    args.output.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    for row in rows:
        holdout = row["holdout"]
        print(
            f"{row['method']:8s} {row['sensor_count']} sensor(s), seed={row['seed']}: "
            f"{row['layout']}, held-out detection {holdout['detected']}/{holdout['faults']}, "
            f"false alarms {holdout['false_alarms']}"
        )


if __name__ == "__main__":
    main()
