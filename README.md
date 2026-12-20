# robotorchan-twin

A physics-based virtual vibration laboratory for rotating machinery.
Configure a ROSS rotor, run time and frequency response analyses at a fixed
shaft speed, and measure ideal transverse acceleration at a selected shaft node.

## Run a virtual vibration measurement

Use Python 3.11 or later. From the repository root:

```bash
python -m pip install .
python examples/vibration.py --node 2 --direction x
```

The example writes time in seconds and acceleration in m/s² to `vibration.csv`.
It models a steel shaft, a disk and two damped supports at a prescribed
1,800 rpm with a known 30 Hz, 1 N transverse force.

```bash
python -m pip install ".[viewer]"
python examples/vibration.py --pick --direction x
```

Rotate or zoom the scene with the mouse. Right-click an orange marker to
simulate that node and write its waveform to the selected CSV path. Picking
another node replaces the same CSV. The markers select shaft-center node IDs.
The blue disk glyph shows its station schematically.

Use `--rpm`, `--force-hz` and `--force-n` to vary rotation and excitation independently.
For example, `python examples/vibration.py --rpm 2400 --force-hz 43 --force-n 2`
runs the same equipment with a 43 Hz, 2 N force at 2,400 rpm.

## Configure a rotor and calculate its response

```python
import numpy as np

from robotorchan_twin import (
    create_equipment,
    frequency_response,
    harmonic_force,
    shaft_dof,
    time_response,
)

rotor = create_equipment(shaft_length_m=1.0, shaft_outer_diameter_m=0.05)
time_s = np.arange(10_000) / 5_000
force = harmonic_force(rotor, time_s, node=2, direction="x", frequency_hz=43, amplitude_n=2)
run = time_response(rotor, 1800, time_s, force)
acceleration_m_s2 = run.acceleration[:, shaft_dof(rotor, 0, "x")]

frf = frequency_response(
    rotor,
    1800,
    np.linspace(10, 90, 81),
    force_node=2,
    force_direction="x",
    response_node=0,
    response_direction="x",
)
acceleration_gain = np.abs(frf.acceleration_per_n)
```

The template returns a native `ross.Rotor`. Pass ROSS materials, disks or bearings
to customize equipment, or pass your own rotor directly to the response functions.
The [Phase 2 notes](docs/phase-2.md) describe units, settings, supported conditions
and the reference comparisons.

## Measure with multiple virtual sensors

```python
from robotorchan_twin import Sensor, measure, write_measurements_csv

sensors = [
    Sensor("disk", 2, ("x", "y", "z"), noise_std=0.001),
    Sensor("support-end", 0, "x", "velocity", sampling_rate_hz=2000),
]
measurements = measure(rotor, run, sensors, seed=42)
write_measurements_csv(measurements, "measurements.csv")
```

Run the complete example with `python examples/virtual_sensors.py`.
The [Phase 3 notes](docs/phase-3.md) describe coordinate mapping, sampling and
measurement units.

## Generate labeled fault scenarios

```bash
python examples/fault_experiments.py fault-dataset
```

The example uses one rotor and a common excitation to generate healthy,
unbalanced, misaligned, and changed-support vibration measurements.
The [Phase 4 notes](docs/phase-4.md) describe the fault models and the
measurement, label, and replay files.

## Open the 3D laboratory

```bash
python -m pip install ".[lab]"
python -m robotorchan_twin.lab
```

Use the desktop window to configure equipment, place sensors at shaft nodes,
run a fault scenario, inspect waveforms and FFTs, and save the experiment.
See the [Phase 5 guide](docs/phase-5.md) for the controls and desktop requirements.

## Evaluate anomaly detection

```bash
python -m pip install -r examples/requirements-monitoring.txt
python examples/anomaly_monitoring.py --output anomaly-comparison.csv
```

Compare calibrated MAD, Isolation Forest, PCA and GP-based monitoring on
held-out simulated vibration runs. See the [Phase 6 guide](docs/phase-6.md)
for the split, event metrics and measured example results.

## Compare sensor placements

Use the [Phase 7 guide](docs/phase-7.md) to install the pinned CPU dependencies
and run the script or the [sensor placement notebook](examples/sensor_placement.ipynb).
The example compares single and paired sensors under a common search budget,
then assesses the selected layouts on held-out fault runs.

See the [API reference](docs/api-reference.md) for the public Python interfaces
and the [release notes](docs/release-0.1.0.md) for package scope.

## Development

```bash
python -m pip install ".[test,viewer]"
python -m pytest
python -m ruff check .
```

The [Phase 1 notes](docs/phase-1.md) describe the model, verification, platform
choices and planned interfaces with the related robotorchan projects.
