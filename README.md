# robotorchan-twin

A physics-based virtual vibration laboratory for rotating machinery.
The Phase 1 prototype simulates the response of a ROSS rotor to a known force
and measures ideal transverse acceleration at a selected shaft node.

## Run the prototype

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

## Development

```bash
python -m pip install ".[test,viewer]"
python -m pytest
python -m ruff check .
```

The [Phase 1 notes](docs/phase-1.md) describe the model, verification, platform
choices and planned interfaces with the related robotorchan projects.
