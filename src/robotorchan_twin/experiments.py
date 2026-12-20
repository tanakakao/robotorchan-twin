"""Repeatable rotor experiments and separate waveform and fault labels."""

import csv
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from importlib.metadata import version
from itertools import pairwise
from operator import index
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import ross

from .faults import Fault, SupportChangeFault, _changed_supports, _enabled, _force_at
from .sensors import Measurement, Sensor, measure, write_measurements_csv
from .simulation import TimeResponse, _angular_speed, _force_history, _linear_response


def _sample_index(time: float, rate: float) -> int:
    sample = time * rate
    if not np.isfinite(sample) or sample < 0 or abs(sample - round(sample)) > 1e-7:
        raise ValueError("duration and fault boundaries must be nonnegative and on the solver grid")
    return round(sample)


@dataclass(frozen=True)
class OperatingCondition:
    """Prescribed signed speed and solver time grid."""

    rpm: float
    sampling_rate_hz: float = 5000.0

    def time_grid(self, duration: float) -> np.ndarray:
        rate = self.sampling_rate_hz
        if not np.isfinite(rate) or rate <= 0:
            raise ValueError("solver sampling_rate_hz must be finite and positive")
        count = _sample_index(duration, rate)
        if count < 2:
            raise ValueError("duration must contain at least two solver samples")
        return np.arange(count) / rate


@dataclass(frozen=True)
class Experiment:
    """A rotor, its sensor configuration and scheduled physical faults."""

    equipment: ross.Rotor
    sensors: tuple[Sensor, ...]
    condition: OperatingCondition
    faults: tuple[Fault, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "sensors", tuple(self.sensors))
        object.__setattr__(self, "faults", tuple(self.faults))
        if not self.sensors:
            raise ValueError("an experiment requires at least one sensor")

    def run(
        self,
        duration: float,
        *,
        force: np.ndarray | None = None,
        seed: int | None = None,
        scenario_id: str = "experiment",
    ) -> "ExperimentResult":
        """Run one scenario on [0, duration) with optional background force."""
        if not isinstance(scenario_id, str) or not scenario_id.strip():
            raise ValueError("scenario_id must be a nonempty string")
        if type(self.equipment) is not ross.Rotor:
            raise ValueError("experiments require a single native ross.Rotor")
        time_s = self.condition.time_grid(duration)
        rate = self.condition.sampling_rate_hz
        omega = _angular_speed(self.condition.rpm)
        rotor = self.equipment
        baseline = (
            np.zeros((time_s.size, rotor.ndof))
            if force is None
            else _force_history(rotor, time_s, force).copy()
        )
        schedule = []
        for fault in self.faults:
            start = _sample_index(fault.start_time, rate)
            end = time_s.size if fault.end_time is None else _sample_index(fault.end_time, rate)
            if not 0 <= start < end <= time_s.size:
                raise ValueError("fault interval must be nonempty and inside the experiment")
            if _enabled(rotor, fault):
                injected = (
                    None
                    if isinstance(fault, SupportChangeFault)
                    else _force_at(rotor, fault, omega, time_s)
                )
                schedule.append((start, end, fault, injected))

        response = _simulate(rotor, omega, time_s, baseline, schedule)
        actual_seed = np.random.SeedSequence().entropy if seed is None else index(seed)
        readings = measure(rotor, response, self.sensors, seed=actual_seed)
        return ExperimentResult(
            scenario_id,
            float(duration),
            actual_seed,
            self,
            response,
            readings,
            baseline,
            tuple(fault for _, _, fault, _ in schedule),
        )


def _simulate(rotor, omega, time_s, baseline, schedule) -> TimeResponse:
    if not schedule:
        return _linear_response(rotor, omega, time_s, baseline)

    count = time_s.size
    boundaries = sorted({0, count, *(i for start, end, _, _ in schedule for i in (start, end))})
    arrays = [np.empty_like(baseline) for _ in range(3)]
    state = None
    for start, stop in pairwise(boundaries):
        # Integrate to the next boundary with the old regime. The next segment
        # reuses q and q-dot there and evaluates acceleration with the new regime.
        end = min(stop + 1, count)
        local_force = baseline[start:end].copy()
        supports = []
        for onset, offset, fault, injected in schedule:
            if onset <= start < offset:
                if injected is None:
                    supports.append(fault)
                else:
                    local_force += injected[start:end]
        if len({fault.node for fault in supports}) != len(supports):
            raise ValueError("support changes cannot overlap at the same bearing")
        active_rotor = _changed_supports(rotor, supports, omega) if supports else rotor
        result = _linear_response(
            active_rotor, omega, time_s[start:end] - time_s[start], local_force, state
        )
        for out, segment in zip(
            arrays, (result.displacement, result.velocity, result.acceleration), strict=True
        ):
            out[start:stop] = segment[: stop - start]
        state = np.concatenate((result.displacement[-1], result.velocity[-1]))
    return TimeResponse(time_s.copy(), *arrays)


@dataclass(frozen=True)
class ExperimentResult:
    """A simulated response, observed measurements and fault annotations."""

    scenario_id: str
    duration: float
    seed: int
    experiment: Experiment
    response: TimeResponse
    measurements: dict[str, Measurement]
    background_force: np.ndarray
    active_faults: tuple[Fault, ...]

    def save(self, directory: str | Path) -> None:
        """Create a directory with data, labels and inputs needed for replay."""
        destination = Path(directory)
        if destination.exists():
            raise FileExistsError(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        condition = self.experiment.condition
        metadata = {
            "schema_version": 1,
            "scenario_id": self.scenario_id,
            "duration_s": self.duration,
            "seed": self.seed,
            "engine": {"name": "ROSS", "version": version("ross-rotordynamics")},
            "solver": "ROSS default LTI with continuous state at fault boundaries",
            "condition": asdict(condition),
            "sensors": [asdict(sensor) for sensor in self.experiment.sensors],
            "faults": [
                {"type": type(fault).__name__, **asdict(fault)} for fault in self.experiment.faults
            ],
        }
        with TemporaryDirectory(dir=destination.parent) as temporary:
            staging = Path(temporary) / "scenario"
            staging.mkdir()
            write_measurements_csv(self.measurements, staging / "measurements.csv")
            self._write_labels(staging / "labels.csv")
            self.experiment.equipment.save(staging / "rotor.json")
            np.save(staging / "background_force.npy", self.background_force, allow_pickle=False)
            (staging / "metadata.json").write_text(
                json.dumps(metadata, indent=2, default=_numpy_scalar) + "\n", encoding="utf-8"
            )
            staging.rename(destination)

    def _write_labels(self, path: Path) -> None:
        # Subtract a small grid-relative tolerance to handle float timestamps at
        # exact half-open interval endpoints across sensor sample rates.
        tol = 1e-7 / self.experiment.condition.sampling_rate_hz
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("time_s", "sensor_id", "is_fault", "fault_types"))
            for sensor_id, reading in self.measurements.items():
                times = reading.time_s + tol
                masks = [
                    (times >= fault.start_time)
                    & (times < (self.duration if fault.end_time is None else fault.end_time))
                    for fault in self.active_faults
                ]
                names = [type(fault).__name__ for fault in self.active_faults]
                for i, time_s in enumerate(reading.time_s):
                    active = sorted(
                        {name for name, mask in zip(names, masks, strict=True) if mask[i]}
                    )
                    writer.writerow((time_s, sensor_id, int(bool(active)), "|".join(active)))


def _numpy_scalar(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"cannot serialize {type(value).__name__}")


def run_batch(
    experiments: Mapping[str, Experiment],
    duration: float,
    *,
    forces: Mapping[str, np.ndarray] | None = None,
    seed: int | None = None,
) -> dict[str, ExperimentResult]:
    """Run named scenarios using reproducible independent sensor-noise seeds."""
    forces = {} if forces is None else forces
    if forces.keys() - experiments.keys():
        raise ValueError("forces include unknown scenario IDs")
    seeds = np.random.SeedSequence(seed).spawn(len(experiments))
    return {
        name: experiment.run(
            duration,
            force=forces.get(name),
            seed=int(child.generate_state(1, dtype=np.uint64)[0]),
            scenario_id=name,
        )
        for (name, experiment), child in zip(experiments.items(), seeds, strict=True)
    }
