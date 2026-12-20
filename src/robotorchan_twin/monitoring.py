"""Optional integration with robotorchan-anomaly for simulated vibration."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from hashlib import sha256
from math import ceil
from operator import index
from typing import TYPE_CHECKING

import numpy as np

from .experiments import ExperimentResult

if TYPE_CHECKING:
    from robotorchan_anomaly import DecisionCoverage, EventEvaluation


@dataclass(frozen=True)
class MonitoringResult:
    """Alarm evaluation and decisions for an individual experiment."""

    scenario_id: str
    detector: str
    decision_time_s: np.ndarray
    score: np.ndarray
    decisions: np.ndarray
    events: EventEvaluation
    coverage: DecisionCoverage


@dataclass(frozen=True)
class _Windows:
    time_s: np.ndarray
    features: np.ndarray
    rpm: float


def _windows(
    reading,
    column,
    rpm,
    window_samples,
    segment_length,
    bands,
    warmup_seconds,
) -> _Windows:
    from robotorchan_anomaly import welch_features

    start = ceil(warmup_seconds * reading.sampling_rate_hz)
    edges = np.arange(start + window_samples, len(reading.time_s) + 1, window_samples)
    if not edges.size:
        raise ValueError("each experiment must contain a full window after warmup")
    rows = [
        welch_features(
            reading.values[end - window_samples : end, column],
            sample_rate=reading.sampling_rate_hz,
            bands=bands,
            segment_length=segment_length,
        )
        for end in edges
    ]
    # Power and RMS span orders of magnitude. The common floor keeps exact
    # zero-power features finite while preserving NaNs for abstention.
    return _Windows(reading.time_s[edges - 1], np.log(np.maximum(rows, np.finfo(float).tiny)), rpm)


def _split_windows(splits, sensor_id, axis, window_samples, segment_length, bands, warmup_seconds):
    seen_ids = set()
    waveforms = {}
    channel = None
    split_data = []
    for split, runs in enumerate(splits):
        data = []
        for run in runs:
            if run.scenario_id in seen_ids:
                raise ValueError(
                    f"scenario_id must be unique across all splits: {run.scenario_id!r}"
                )
            seen_ids.add(run.scenario_id)
            if split < 2 and run.active_faults:
                raise ValueError("training and calibration require whole normal experiments")
            reading = run.measurements.get(sensor_id)
            if reading is None or axis not in reading.sensor.axes:
                raise ValueError(f"channel {sensor_id!r}/{axis} is missing in {run.scenario_id!r}")
            condition = run.experiment.condition
            if not np.isclose(
                reading.sampling_rate_hz, condition.sampling_rate_hz, rtol=1e-12, atol=0
            ):
                raise ValueError(
                    "delay evaluation requires measurements at the solver sampling rate"
                )
            identity = (
                reading.sensor.node,
                reading.position_m,
                reading.sensor.quantity,
                reading.sampling_rate_hz,
            )
            if channel is not None and channel != identity:
                raise ValueError(
                    "channel position, quantity and sample rate must match across runs"
                )
            channel = identity
            column = reading.sensor.axes.index(axis)
            waveform = np.ascontiguousarray(reading.values[:, column], dtype=np.float64)
            digest = sha256(waveform.tobytes()).digest()
            if waveforms.setdefault(digest, split) != split:
                raise ValueError("the same waveform appears in multiple data splits")
            data.append(
                _windows(
                    reading,
                    column,
                    condition.rpm,
                    window_samples,
                    segment_length,
                    bands,
                    warmup_seconds,
                )
            )
        split_data.append(data)
    return split_data


def _fit_pca_score(normalized, scaler):
    from robotorchan_anomaly import pca_scores
    from sklearn.decomposition import PCA

    pca = PCA(n_components=min(2, len(normalized) - 1, normalized.shape[1] - 1)).fit(normalized)

    def pca_score(values, _rpm):
        return pca_scores(pca, scaler.transform(values))[1]

    return pca_score


def _fit_scorers(reference, rpm):
    from robotorchan_anomaly import MADDetector, gaussian_observation_score
    from sklearn.ensemble import IsolationForest
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, WhiteKernel
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(reference)
    normalized = scaler.transform(reference)
    mad = MADDetector(scale_floor=1e-8).fit(normalized)
    isolation = IsolationForest(n_estimators=64, random_state=0, n_jobs=1).fit(normalized)
    pca_score = _fit_pca_score(normalized, scaler)
    gp = GaussianProcessRegressor(
        kernel=RBF(0.4) + WhiteKernel(0.05), optimizer=None, normalize_y=True
    ).fit(np.asarray(rpm)[:, None] / 1000, reference[:, 0])

    def mad_score(values, _rpm):
        return mad.score_samples(scaler.transform(values))

    def isolation_score(values, _rpm):
        return -isolation.score_samples(scaler.transform(values))

    def gp_score(values, operating_rpm):
        mean, std = gp.predict(np.asarray(operating_rpm)[:, None] / 1000, return_std=True)
        return gaussian_observation_score(values[:, 0], mean=mean, variance=std**2)

    return {
        "mad": mad_score,
        "isolation_forest": isolation_score,
        "pca": pca_score,
        "gp": gp_score,
    }


def _score(scorer, features, rpm):
    valid = np.isfinite(features).all(axis=1)
    scores = np.full(len(features), np.nan)
    if valid.any():
        scores[valid] = scorer(features[valid], np.asarray(rpm)[valid])
    return scores


def _episodes(run):
    intervals = sorted(
        (f.start_time, run.duration if f.end_time is None else f.end_time)
        for f in run.active_faults
    )
    episodes = []
    for start, end in intervals:
        if episodes and start <= episodes[-1][1]:
            episodes[-1] = (episodes[-1][0], max(end, episodes[-1][1]))
        else:
            episodes.append((start, end))
    return episodes


def _replay(run, name, windows, scorer, calibrator) -> MonitoringResult:
    from robotorchan_anomaly import EventTracker, TimeInterval, decision_coverage, evaluate_events

    scores = _score(scorer, windows.features, np.full(len(windows.time_s), windows.rpm))
    detection = calibrator.detect(scores)
    tracker = EventTracker()
    opened = []
    for i, (time_s, decision) in enumerate(zip(windows.time_s, detection.decision, strict=True)):
        update = tracker.step(str(i), decision, timestamp=float(time_s))
        if update.transition == "opened":
            opened.append(update.event)

    episodes = _episodes(run)
    # Residual vibration after a fault can persist. Count normal exposure only
    # up to the first onset, or across the monitored portion of a healthy run.
    onset = episodes[0][0] if episodes else run.duration
    start = float(windows.time_s[0])
    end = min(onset, float(windows.time_s[-1]) + 1 / run.experiment.condition.sampling_rate_hz)
    normal = [TimeInterval(start, end)] if end > start else []
    evaluated = evaluate_events(
        opened,
        normal_intervals=normal,
        fault_intervals=[TimeInterval(start, stop) for start, stop in episodes],
    )
    return MonitoringResult(
        run.scenario_id,
        name,
        windows.time_s,
        scores,
        detection.decision,
        evaluated,
        decision_coverage(detection.decision),
    )


def compare_detectors(
    training: Sequence[ExperimentResult],
    calibration: Sequence[ExperimentResult],
    evaluation: Sequence[ExperimentResult],
    *,
    sensor_id: str,
    axis: str = "x",
    window_samples: int = 256,
    segment_length: int = 128,
    bands: Sequence[tuple[float, float]] = ((15, 38), (38, 55), (55, 90), (90, 180)),
    warmup_seconds: float = 0.25,
    alpha: float = 0.1,
) -> tuple[MonitoringResult, ...]:
    """Compare four calibrated scorers on independent, whole held-out experiments.

    Fit and calibrate from the last complete window of each normal acquisition.
    Score every nonoverlapping evaluation window at its last acquired sample.
    The selected channel must have been acquired at the solver's sampling rate.
    """
    from robotorchan_anomaly import RankCalibrator

    window_samples = index(window_samples)
    segment_length = index(segment_length)
    if not 2 <= segment_length <= window_samples or not bands:
        raise ValueError(
            "require at least one frequency band and 2 <= segment_length <= window_samples"
        )
    if not np.isfinite(warmup_seconds) or warmup_seconds < 0:
        raise ValueError("warmup_seconds must be finite and nonnegative")
    if len(training) < 2 or not calibration or not evaluation:
        raise ValueError("require at least two training runs, and calibration and evaluation runs")
    train, cal, test = _split_windows(
        (training, calibration, evaluation),
        sensor_id,
        axis,
        window_samples,
        segment_length,
        bands,
        warmup_seconds,
    )
    reference = np.stack([w.features[-1] for w in train])
    cal_features = np.stack([w.features[-1] for w in cal])
    if not np.isfinite(reference).all() or not np.isfinite(cal_features).all():
        raise ValueError("the reference windows must contain finite features")
    train_rpm = np.array([w.rpm for w in train])
    cal_rpm = np.array([w.rpm for w in cal])
    results = []
    for name, scorer in _fit_scorers(reference, train_rpm).items():
        calibrator = RankCalibrator(alpha=alpha, score_id=name, profile_id=f"{sensor_id}/{axis}")
        calibrator.fit(_score(scorer, cal_features, cal_rpm))
        results.extend(
            _replay(run, name, windows, scorer, calibrator)
            for run, windows in zip(evaluation, test, strict=True)
        )
    return tuple(results)
