"""Run a constant-speed rotor with known transverse excitation."""

import argparse

import numpy as np

from robotorchan_twin import Sensor, create_equipment, harmonic_force, measure, time_response


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--node", type=int, default=2)
    parser.add_argument("--direction", choices=("x", "y"), default="x")
    parser.add_argument("--csv", default="vibration.csv")
    parser.add_argument("--rpm", type=float, default=1800)
    parser.add_argument("--force-hz", type=float, default=30)
    parser.add_argument("--force-n", type=float, default=1)
    parser.add_argument("--pick", action="store_true", help="right-click a node in the 3D view")
    args = parser.parse_args()

    rotor = create_equipment()
    time_s = np.arange(10_000) / 5_000
    force = harmonic_force(
        rotor, time_s, node=2, direction="x", frequency_hz=args.force_hz, amplitude_n=args.force_n
    )
    response = time_response(rotor, args.rpm, time_s, force)

    def export_node(node: int) -> None:
        sensor = Sensor("vibration", node, args.direction)
        values = measure(rotor, response, [sensor])["vibration"].values[:, 0]
        print(f"Node {node}, {args.direction}: RMS {np.sqrt(np.mean(values**2)):.6g} m/s²")
        np.savetxt(
            args.csv,
            np.column_stack((time_s, values)),
            delimiter=",",
            header=f"time_s,node_{node}_{args.direction}_acceleration_m_s2",
            comments="",
        )

    if args.pick:
        from robotorchan_twin.viewer import rotor_view

        rotor_view(rotor, export_node).show()
    else:
        export_node(args.node)


if __name__ == "__main__":
    main()
