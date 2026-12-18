"""Measure vibration with two virtual sensors on a single ROSS run."""

import argparse

import numpy as np

from robotorchan_twin import (
    Sensor,
    create_equipment,
    harmonic_force,
    measure,
    shaft_node_at,
    time_response,
    write_measurements_csv,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default="measurements.csv")
    args = parser.parse_args()

    rotor = create_equipment()
    time_s = np.arange(10_000) / 5_000
    force = harmonic_force(rotor, time_s, node=2, direction="x", frequency_hz=43, amplitude_n=2)
    response = time_response(rotor, 1800, time_s, force)
    sensors = [
        Sensor("shaft-center", shaft_node_at(rotor, (0, 0, 0.4)), ("x", "y", "z"), noise_std=0.001),
        Sensor("shaft-end", 0, "x", "velocity", sampling_rate_hz=2000),
    ]
    measurements = measure(rotor, response, sensors, seed=42)
    write_measurements_csv(measurements, args.csv)
    for sensor_id, reading in measurements.items():
        print(f"{sensor_id}: {reading.values.shape[0]} samples at {reading.sampling_rate_hz:g} Hz")


if __name__ == "__main__":
    main()
