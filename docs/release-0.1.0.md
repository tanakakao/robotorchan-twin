# robotorchan-twin v0.1.0

Initial public release of the Virtual Vibration Lab for passive rotating
machinery. The base Python package runs on CPU and supports Linux and Windows.

- Build a ROSS shaft and obtain time and frequency response.
- Place virtual sensors at shaft nodes, with independent sampling and noise.
- Schedule unbalance, parallel misalignment and support coefficient changes.
- Inspect simulations in the optional desktop 3D lab.
- Save measured data, fault labels and replay inputs.
- Run optional anomaly comparisons and finite sensor layout experiments.

Use the wheel attached to this GitHub release, or install from the source
tree using `python -m pip install .`. Install `.[lab]` from the source tree
for the desktop interface. The pinned optional research dependencies and
experimental procedure are documented in the guides.

The rotor model describes passive linear responses at prescribed shaft speed.
The dataset and monitor comparisons are synthetic and do not establish
accuracy, fault coverage or alarm rates for real equipment.
