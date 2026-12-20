"""Generate four labelled vibration scenarios with one passive rotor model."""

import argparse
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
    run_batch,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new dataset directory")
    args = parser.parse_args()

    rotor = create_equipment()
    condition = OperatingCondition(1800, sampling_rate_hz=5000)
    sensors = (Sensor("shaft-end", 0, ("x", "y")), Sensor("disk", 2, ("x", "y")))
    duration = 0.6
    force = harmonic_force(
        rotor, condition.time_grid(duration), node=1, direction="x", frequency_hz=43
    )
    scenarios = {
        "healthy": (),
        "unbalance": (UnbalanceFault(2, 1e-4, 0.2, 0.4),),
        "misalignment": (MisalignmentFault(1, 2e-4, 4e4, 0.2, 0.4),),
        "support-change": (SupportChangeFault(0, 0.4, 0.7, 0.2, 0.4),),
    }
    experiments = {
        name: Experiment(rotor, sensors, condition, faults) for name, faults in scenarios.items()
    }
    results = run_batch(experiments, duration, forces=dict.fromkeys(experiments, force), seed=42)
    args.output.mkdir()
    for name, result in results.items():
        result.save(args.output / name)
        measurement = result.measurements["shaft-end"]
        active_window = (measurement.time_s >= 0.2) & (measurement.time_s < 0.4)
        rms = np.sqrt(np.mean(measurement.values[active_window, 0] ** 2))
        print(f"{name}: shaft-end x RMS over [0.2, 0.4) s = {rms:.6g} m/s²")


if __name__ == "__main__":
    main()
