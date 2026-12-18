"""Run a constant-speed rotor with known transverse excitation."""

import argparse

import numpy as np

from robotorchan_twin.prototype import acceleration, example_rotor, shaft_dof


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--node", type=int, default=2)
    parser.add_argument("--direction", choices=("x", "y"), default="x")
    parser.add_argument("--csv", default="vibration.csv")
    parser.add_argument("--pick", action="store_true", help="right-click a node in the 3D view")
    args = parser.parse_args()

    rotor = example_rotor()
    time_s = np.arange(10_000) / 5_000
    force = np.zeros((time_s.size, rotor.ndof))
    force[:, shaft_dof(rotor, 2, "x")] = np.cos(2 * np.pi * 30 * time_s)

    def measure(node: int) -> None:
        values = acceleration(rotor, 1800, time_s, force, node=node, direction=args.direction)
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

        rotor_view(rotor, measure).show()
    else:
        measure(args.node)


if __name__ == "__main__":
    main()
