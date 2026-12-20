# API Reference

The units are SI except rotational speed, supplied in signed rpm. The
equipment frame places shaft stations along z and transverse motion along x
and y. ROSS generalized arrays retain the native rotational and translational
DOF order.

| Public API | Role |
|---|---|
| `create_equipment` | Assemble the single-shaft template or use supplied native ROSS disks and bearings. |
| `OperatingCondition`, `harmonic_force` | Define a uniform solver grid and sample a known transverse force. |
| `TimeResponse`, `time_response` | Get displacement, velocity and acceleration for a passive rotor. |
| `FrequencyResponse`, `frequency_response` | Get complex displacement, velocity and acceleration per unit transverse force. |
| `shaft_dof`, `shaft_node_at`, `shaft_node_position` | Resolve native translational DOFs and centerline coordinates. |
| `Sensor`, `Measurement`, `measure`, `write_measurements_csv` | Define acquisition and extract/export observed responses. |
| `UnbalanceFault`, `MisalignmentFault`, `SupportChangeFault` | Declare the supported physical faults on half-open time intervals. |
| `Experiment`, `ExperimentResult`, `run_batch` | Run scenarios and save measurements, labels and replay parameters. |
| `robotorchan_twin.monitoring.compare_detectors` | Fit, calibrate and compare four optional anomaly monitoring methods on disjoint acquisitions. |
| `search_sensor_layouts`, `LayoutTrial` | Query a scalar objective over finite fixed-size layouts, with a robotorchan GP or a random baseline. |

The [equipment](phase-2.md), [sensors](phase-3.md), [faults](phase-4.md),
[desktop lab](phase-5.md), [monitoring](phase-6.md), and
[layout search](phase-7.md) guides give examples and supported model bounds.
