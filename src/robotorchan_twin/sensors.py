"""Virtual measurements of translational motion at ROSS shaft nodes."""

import csv
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from fractions import Fraction
from operator import index
from pathlib import Path
from typing import Literal

import numpy as np
import ross
from scipy.signal import resample_poly

from .simulation import TimeResponse, _time_grid, shaft_dof

_UNITS = {"displacement": "m", "velocity": "m/s", "acceleration": "m/s^2"}


@dataclass(frozen=True)
class Sensor:
    """An ideal nodal sensor with optional additive Gaussian measurement noise.

    Axes are in the stationary equipment frame. Specify one axis or an ordered
    tuple of axes. Noise standard deviation uses the same SI unit as the
    measured quantity. A missing sampling rate preserves the solver grid.
    """

    sensor_id: str
    node: int
    axes: str | tuple[str, ...] = "x"
    quantity: Literal["displacement", "velocity", "acceleration"] = "acceleration"
    sampling_rate_hz: float | None = None
    noise_std: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.sensor_id, str) or not self.sensor_id.strip():
            raise ValueError("sensor_id must be a nonempty string")
        object.__setattr__(self, "node", index(self.node))
        axes = (self.axes,) if isinstance(self.axes, str) else tuple(self.axes)
        if not axes or any(axis not in ("x", "y", "z") for axis in axes):
            raise ValueError("axes must contain one or more of x, y and z")
        if len(set(axes)) != len(axes):
            raise ValueError("axes must be unique")
        object.__setattr__(self, "axes", axes)
        if self.quantity not in _UNITS:
            raise ValueError("quantity must be displacement, velocity or acceleration")
        rate = self.sampling_rate_hz
        if rate is not None and (not np.isfinite(rate) or rate <= 0):
            raise ValueError("sampling_rate_hz must be finite and positive")
        if not np.isfinite(self.noise_std) or self.noise_std < 0:
            raise ValueError("noise_std must be finite and nonnegative")


@dataclass(frozen=True)
class Measurement:
    """An aligned measurement and its noise-free counterpart on the same grid.

    Each column of ideal and values follows the order of the configured axes.
    """

    sensor: Sensor
    position_m: tuple[float, float, float]
    sampling_rate_hz: float
    time_s: np.ndarray
    ideal: np.ndarray
    values: np.ndarray

    @property
    def unit(self) -> str:
        return _UNITS[self.sensor.quantity]


def shaft_node_position(rotor: ross.Rotor, node: int) -> tuple[float, float, float]:
    """Return the physical centerline position (x, y, z) of a shaft node in metres."""
    node = index(node)
    for candidate, position in zip(rotor.nodes, rotor.nodes_pos, strict=True):
        if node == candidate:
            return (0.0, 0.0, float(position))
    raise ValueError(f"unknown shaft node {node}")


def shaft_node_at(
    rotor: ross.Rotor, position_m: tuple[float, float, float], *, tolerance_m: float = 1e-9
) -> int:
    """Resolve a 3-D position to one shaft node within a distance tolerance."""
    point = np.asarray(position_m, dtype=float)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("position_m must be a finite 3-D coordinate")
    if not np.isfinite(tolerance_m) or tolerance_m < 0:
        raise ValueError("tolerance_m must be finite and nonnegative")
    points = np.column_stack(
        (np.zeros(len(rotor.nodes)), np.zeros(len(rotor.nodes)), rotor.nodes_pos)
    )
    matches = np.flatnonzero(np.linalg.norm(points - point, axis=1) <= tolerance_m)
    if matches.size != 1:
        raise ValueError("position must match exactly one shaft node within tolerance_m")
    return int(rotor.nodes[matches[0]])


def _sample(
    time_s: np.ndarray, projected: np.ndarray, source_rate: float, rate: float
) -> tuple[np.ndarray, np.ndarray, float]:
    if np.isclose(rate, source_rate, rtol=1e-12, atol=0):
        return time_s.copy(), projected, source_rate
    if rate > source_rate:
        raise ValueError("sensor sampling rate exceeds the simulation sampling rate")
    ratio = rate / source_rate
    factors = Fraction(ratio).limit_denominator(10_000)
    if factors.numerator == 0 or not np.isclose(float(factors), ratio, rtol=1e-9, atol=0):
        raise ValueError(
            "sampling-rate ratio requires a rational approximation with denominator <= 10000"
        )
    up, down = factors.numerator, factors.denominator
    count = (len(time_s) - 1) * up // down + 1
    filtered = resample_poly(projected, up, down, axis=0, padtype="line")
    effective_rate = source_rate * (up / down)
    return np.arange(count) / effective_rate, filtered[:count].copy(), effective_rate


def measure(
    rotor: ross.Rotor,
    response: TimeResponse,
    sensors: Iterable[Sensor],
    *,
    seed: int | None = None,
) -> dict[str, Measurement]:
    """Observe independent sensors from one response of the supplied rotor.

    Downsampling uses an offline FIR low-pass filter. A seed reproduces the
    noise for the same ordered sensor configuration. The model response must
    use the supplied rotor's global DOF order.
    """
    time_s = _time_grid(response.time_s)
    source_rate = 1.0 / (time_s[1] - time_s[0])
    rng = np.random.default_rng(seed)
    measurements = {}
    for sensor in sensors:
        if sensor.sensor_id in measurements:
            raise ValueError(f"duplicate sensor_id: {sensor.sensor_id!r}")
        field = np.asarray(getattr(response, sensor.quantity))
        if field.shape != (time_s.size, rotor.ndof):
            raise ValueError("response must be shaped (samples, rotor.ndof)")
        columns = [shaft_dof(rotor, sensor.node, axis) for axis in sensor.axes]
        projected = field[:, columns]
        if np.iscomplexobj(projected) or not np.isfinite(projected).all():
            raise ValueError("projected response must be real and finite")
        rate = source_rate if sensor.sampling_rate_hz is None else sensor.sampling_rate_hz
        sample_times, ideal, effective_rate = _sample(
            time_s, projected.astype(float, copy=False), source_rate, rate
        )
        values = ideal.copy()
        if sensor.noise_std:
            values += rng.normal(0.0, sensor.noise_std, size=ideal.shape)
        measurements[sensor.sensor_id] = Measurement(
            sensor,
            shaft_node_position(rotor, sensor.node),
            effective_rate,
            sample_times,
            ideal,
            values,
        )
    return measurements


def write_measurements_csv(measurements: Mapping[str, Measurement], path: str | Path) -> None:
    """Write observed values in long format for sensors with different sample grids."""
    with open(path, "w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ("time_s", "sensor_id", "axis", "value", "unit", "sampling_rate_hz", "node", "quantity")
        )
        for measurement in measurements.values():
            sensor = measurement.sensor
            for time_s, values in zip(measurement.time_s, measurement.values, strict=True):
                for axis, value in zip(sensor.axes, values, strict=True):
                    writer.writerow(
                        (
                            time_s,
                            sensor.sensor_id,
                            axis,
                            value,
                            measurement.unit,
                            measurement.sampling_rate_hz,
                            sensor.node,
                            sensor.quantity,
                        )
                    )
