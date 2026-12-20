"""Compare calibrated anomaly monitors on held-out virtual rotor experiments."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from robotorchan_twin import (
    Experiment,
    MisalignmentFault,
    OperatingCondition,
    Sensor,
    SupportChangeFault,
    UnbalanceFault,
    create_equipment,
    harmonic_force,
)
from robotorchan_twin.monitoring import compare_detectors


def make_simulator(seed, rotor, sensors):
    rng = np.random.default_rng(seed)
    duration = 1.6

    def simulate(name, rpm, fault=None):
        condition = OperatingCondition(rpm, sampling_rate_hz=2000)
        time_s = condition.time_grid(duration)
        force = harmonic_force(
            rotor,
            time_s,
            node=1,
            direction="x",
            frequency_hz=43,
            amplitude_n=float(rng.uniform(0.8, 1.2)),
            phase_rad=float(rng.uniform(0, 2 * np.pi)),
        )
        run = Experiment(rotor, sensors, condition, () if fault is None else (fault,))
        return run.run(duration, force=force, scenario_id=name, seed=int(rng.integers(2**32)))

    return simulate


def evaluation_cases(simulate, speeds, severity_scales, *, prefix="test"):
    evaluation = []
    for rpm in speeds:
        evaluation.append((simulate(f"{prefix}-{rpm}-normal", rpm), "normal", "none"))
        for severity, scale in severity_scales:
            faults = {
                "unbalance": UnbalanceFault(2, 2e-4 * scale, 0.64, 1.28),
                "misalignment": MisalignmentFault(1, 4e-4 * scale, 4e4, 0.64, 1.28),
                "support": SupportChangeFault(0, 1 - 0.7 * scale, 1 - 0.5 * scale, 0.64, 1.28),
            }
            for name, fault in faults.items():
                scenario_id = f"{prefix}-{rpm}-{name}-{severity}"
                evaluation.append((simulate(scenario_id, rpm, fault), name, severity))
    return evaluation


def build_runs(seed: int, rotor=None, sensors=None):
    rotor = create_equipment() if rotor is None else rotor
    if sensors is None:
        sensors = (
            Sensor("support", 0, noise_std=0.002),
            Sensor("disk", 2, noise_std=0.002),
        )
    simulate = make_simulator(seed, rotor, sensors)
    train = [simulate(f"train-{i:02}", rpm) for i, rpm in enumerate(np.linspace(1500, 2200, 16))]
    calibration = [
        simulate(f"cal-{i:02}", rpm) for i, rpm in enumerate(np.linspace(1520, 2180, 24))
    ]
    evaluation = evaluation_cases(simulate, (1650, 2100), (("low", 0.2), ("high", 1.0)))
    return train, calibration, evaluation


def benchmark(seed: int) -> list[dict]:
    train, calibration, evaluation = build_runs(seed)
    runs = [run for run, _, _ in evaluation]
    labels = {
        run.scenario_id: (run.experiment.condition.rpm, fault, level)
        for run, fault, level in evaluation
    }
    rows = []
    for sensor in ("support", "disk"):
        reports = compare_detectors(train, calibration, runs, sensor_id=sensor, alpha=0.1)
        for result in reports:
            rpm, fault, severity = labels[result.scenario_id]
            events = result.events
            rows.append(
                {
                    "seed": seed,
                    "scenario_id": result.scenario_id,
                    "sensor": sensor,
                    "rpm": rpm,
                    "fault": fault,
                    "severity": severity,
                    "detector": result.detector,
                    "matched": len(events.matches),
                    "missed": len(events.missed_faults),
                    "false_alarms": len(events.false_alarm_ids),
                    "duplicate_alarms": len(events.duplicate_alarm_ids),
                    "post_fault_or_unlabeled_alarms": len(events.unlabeled_alarm_ids),
                    "normal_seconds": events.normal_seconds,
                    "false_alarms_per_normal_hour": events.false_alarms_per_hour,
                    "precision": events.precision,
                    "recall": events.recall,
                    "delay_seconds": events.matches[0].delay_seconds if events.matches else None,
                    "abstention_rate": result.coverage.abstention_rate,
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("anomaly-comparison.csv"))
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    rows = benchmark(args.seed)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = defaultdict(lambda: [0, 0, 0, 0.0])
    for row in rows:
        counts = summary[row["sensor"], row["detector"]]
        counts[0] += row["matched"]
        counts[1] += row["missed"]
        counts[2] += row["false_alarms"]
        counts[3] += row["normal_seconds"]
    for (sensor, detector), (matched, missed, false_alarms, exposure) in summary.items():
        print(
            f"{sensor}/{detector}: detected={matched}/{matched + missed}, "
            f"false alarms={false_alarms} over {exposure:.2f} normal s"
        )
    print(f"Saved {len(rows)} comparisons to {args.output}")


if __name__ == "__main__":
    main()
