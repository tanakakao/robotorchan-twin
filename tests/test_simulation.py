import numpy as np
import pytest
import ross

from robotorchan_twin import (
    create_equipment,
    frequency_response,
    harmonic_force,
    shaft_dof,
    time_response,
)


def test_configurable_equipment_builds_independent_rotors():
    disk = ross.DiskElement.from_geometry(1, ross.steel, 0.03, 0.05, 0.16)
    bearings = [
        ross.BearingElement(0, kxx=6e5, cxx=800),
        ross.BearingElement(3, kxx=7e5, cxx=900),
    ]
    rotor = create_equipment(
        shaft_length_m=1.2,
        shaft_outer_diameter_m=0.05,
        shaft_inner_diameter_m=0.025,
        shaft_elements=3,
        disks=[disk],
        bearings=bearings,
    )
    np.testing.assert_allclose(rotor.nodes_pos, [0.0, 0.4, 0.8, 1.2])
    assert rotor.shaft_elements[0].idl == pytest.approx(0.025)
    assert rotor.disk_elements[0].m == disk.m
    assert rotor.disk_elements[0] is not disk
    assert rotor.bearing_elements[0] is not bearings[0]
    assert rotor.bearing_elements[1].K(0)[0, 0] == pytest.approx(7e5)


def test_invalid_template_bearing_location_is_rejected():
    bearing = ross.BearingElement(4, kxx=1e6, cxx=1200)
    with pytest.raises(ValueError, match="unknown shaft node 4"):
        create_equipment(shaft_elements=3, bearings=[bearing])


def test_near_static_receptance_matches_supported_beam_solution():
    length, diameter, stiffness = 0.8, 0.045, 1e6
    shaft = [
        ross.ShaftElement(length / 2, 0, diameter, material=ross.steel, shear_effects=False)
        for _ in range(2)
    ]
    bearings = [ross.BearingElement(node, kxx=stiffness, cxx=0) for node in (0, 2)]
    rotor = ross.Rotor(shaft, bearing_elements=bearings)
    result = frequency_response(
        rotor,
        0,
        np.array([0.05]),
        force_node=1,
        force_direction="x",
        response_node=1,
        response_direction="x",
    )
    inertia = np.pi * diameter**4 / 64
    beam_deflection = length**3 / (48 * ross.steel.E * inertia)
    support_deflection = 1 / (2 * stiffness)
    np.testing.assert_allclose(
        result.displacement_per_n, beam_deflection + support_deflection, rtol=1e-5
    )


def test_nonsynchronous_time_response_matches_frequency_response():
    rotor = create_equipment()
    time_s = np.arange(10000) / 5000
    frequency_hz, phase_rad, amplitude_n, rpm = 43.0, 0.4, 2.0, 1800
    force = harmonic_force(
        rotor,
        time_s,
        node=2,
        direction="x",
        frequency_hz=frequency_hz,
        amplitude_n=amplitude_n,
        phase_rad=phase_rad,
    )
    time = time_response(rotor, rpm, time_s, force)
    frequency = frequency_response(
        rotor,
        rpm,
        np.array([frequency_hz]),
        force_node=2,
        force_direction="x",
        response_node=0,
        response_direction="x",
    )
    dof = shaft_dof(rotor, 0, "x")
    late = time_s >= 1.5
    phasor = amplitude_n * np.exp(1j * (2 * np.pi * frequency_hz * time_s[late] + phase_rad))
    for actual, gain in (
        (time.displacement, frequency.displacement_per_n),
        (time.velocity, frequency.velocity_per_n),
        (time.acceleration, frequency.acceleration_per_n),
    ):
        expected = (phasor * gain[0]).real
        assert np.linalg.norm(actual[late, dof] - expected) / np.linalg.norm(expected) < 0.002


def test_support_stiffness_and_signed_speed_change_transfer_response():
    baseline = create_equipment()
    stiff = create_equipment(
        bearings=[ross.BearingElement(n, kxx=4e6, kyy=3.2e6, cxx=1200, cyy=900) for n in (0, 4)]
    )

    def gain(rotor, rpm, direction):
        return frequency_response(
            rotor,
            rpm,
            np.array([12.0, 43.0, 70.0]),
            force_node=1,
            force_direction="x",
            response_node=2,
            response_direction=direction,
        ).displacement_per_n

    baseline_x = gain(baseline, 1800, "x")
    assert np.linalg.norm(gain(stiff, 1800, "x") - baseline_x) > 0.1 * np.linalg.norm(baseline_x)
    forward = gain(baseline, 1800, "y")
    assert np.linalg.norm(forward) > 1e-12
    np.testing.assert_allclose(gain(baseline, -1800, "y"), -forward, rtol=1e-8, atol=1e-17)
    np.testing.assert_allclose(gain(baseline, 0, "y"), 0.0, atol=1e-17)


def test_nonpositive_frequency_sweep_and_aliased_excitation_are_rejected():
    rotor = create_equipment()
    with pytest.raises(ValueError, match="positive frequencies"):
        frequency_response(
            rotor,
            0,
            np.array([0.0]),
            force_node=0,
            force_direction="x",
            response_node=1,
            response_direction="x",
        )
    with pytest.raises(ValueError, match="Nyquist"):
        harmonic_force(rotor, np.array([0.0, 0.1]), node=1, direction="x", frequency_hz=5.0)
