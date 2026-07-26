"""Build the frozen Subject 3 personalized speed deployment package.

This is a deployment export, not an independent benchmark. The estimator is
trained on every approved Subject 3 steady-state window identified by the
authoritative Subject 3 audit. Diagnostic values are recorded with explicit
limitations and are never presented as externally validated live accuracy.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
from typing import Any
import warnings

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "lenz-speed-matplotlib"),
)

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPOSITORY_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from lenz_speed.data import (  # noqa: E402
    CANONICAL_SIGNAL_COLUMNS,
    DataQualityWarning,
    load_manifest,
    load_recording,
)
from lenz_speed.dataset import _selected_trim_values  # noqa: E402
from lenz_speed.features import extract_window_features  # noqa: E402
from lenz_speed.windowing import apply_trim, make_windows  # noqa: E402


MODEL_VERSION = "subject3_speed_deployment_v1"
MODEL_ROLE = "deployment"
MODEL_IDENTITY = "Subject 3 calibrated deployment model"
SUBJECT_SCOPE = "Subject 3 only"
SUBJECT_ID = "subject_3"
SESSION = "day2"
CONDITION = "normal"
FS_HZ = 200.0
WINDOW_SEC = 5.0
STEP_SEC = 2.5

FEATURES: tuple[str, ...] = (
    "Cadence_spm",
    "RMS_Z",
    "PeakToPeak_Z",
    "Gyro_RMS_X",
    "Gyro_RMS_Y",
    "Gyro_RMS_Z",
    "Accel_Mag_RMS",
    "Dynamic_Accel_Mag_RMS",
    "Accel_Mag_P95_P05",
    "Accel_Mag_Jerk_RMS",
    "Accel_HighFreq_Energy_Ratio",
    "Gyro_Mag_RMS",
    "GyroY_PeakToPeak",
    "Accel_Anisotropy",
    "Vertical_Peak_Sharpness",
    "Impact_Impulse",
    "Peak_Symmetry",
    "Impact_Crest_Factor",
    "Impact_Local_Kurtosis",
)
ESTIMATOR_PARAMS = {
    "n_estimators": 200,
    "max_depth": 5,
    "random_state": 42,
}
FIXTURES = {
    "low_speed": ("s3_day2_2mph", 31),
    "mid_speed": ("s3_day2_5mph", 60),
    "high_speed": ("s3_day2_8mph", 62),
}

SUBJECT1_RUNTIME_DIR = (
    REPOSITORY_ROOT / "exported_models/subject1_speed_deployment_v1"
)
EXPORT_DIR = REPOSITORY_ROOT / "exported_models" / MODEL_VERSION
FIXTURE_DIR = EXPORT_DIR / "fixtures"
DIAGNOSTICS_PATH = (
    REPOSITORY_ROOT / "outputs/tables/subject3_speed_deployment_v1_diagnostics.csv"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit_hash() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=REPOSITORY_ROOT,
        text=True,
    ).strip()


def _copy_runtime_files() -> None:
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    for filename in ("feature_extractor.py", "inference.py", "requirements-lock.txt"):
        shutil.copyfile(SUBJECT1_RUNTIME_DIR / filename, EXPORT_DIR / filename)
        if _sha256(SUBJECT1_RUNTIME_DIR / filename) != _sha256(EXPORT_DIR / filename):
            raise RuntimeError(f"Runtime copy mismatch for {filename}.")


def _load_runtime_feature_extractor() -> Any:
    path = EXPORT_DIR / "feature_extractor.py"
    spec = importlib.util.spec_from_file_location(
        "subject3_deployment_feature_extractor",
        path,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load runtime feature extractor: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if tuple(module.FEATURE_NAMES) != FEATURES:
        raise RuntimeError("Runtime feature order does not match the frozen order.")
    if tuple(module.CANONICAL_INPUT_COLUMNS) != tuple(CANONICAL_SIGNAL_COLUMNS):
        raise RuntimeError("Runtime canonical input columns do not match the loader.")
    return module


def _eligible_subject3_manifest() -> pd.DataFrame:
    manifest = load_manifest(include_excluded=True)
    subject3 = manifest.loc[manifest["subject_id"] == SUBJECT_ID].copy()
    if len(subject3) != 13:
        raise RuntimeError(
            f"Expected 13 Subject 3 manifest rows; found {len(subject3)}."
        )
    if subject3["recording_id"].duplicated().any():
        raise RuntimeError("Duplicate Subject 3 recording ID.")
    if subject3["relative_path"].duplicated().any():
        raise RuntimeError("Duplicate Subject 3 raw path.")

    problems: list[str] = []
    for row in subject3.itertuples(index=False):
        row_problems: list[str] = []
        if not bool(row.include):
            row_problems.append("include=false")
        if str(row.session) != SESSION:
            row_problems.append(f"session={row.session!r}")
        if str(row.condition).lower() != CONDITION:
            row_problems.append(f"condition={row.condition!r}")
        if str(row.file_type).lower() != "csv":
            row_problems.append(f"file_type={row.file_type!r}")
        if str(row.trim_review_status).lower() != "approved":
            row_problems.append("trim not approved")
        if str(row.trim_method) != "manual_review_of_auto_proposal":
            row_problems.append(f"trim_method={row.trim_method!r}")
        if pd.isna(row.approved_trim_start_sec) or pd.isna(
            row.approved_trim_end_sec
        ):
            row_problems.append("missing approved trim")
        if not Path(row.resolved_path).is_file():
            row_problems.append("raw path missing")
        if row_problems:
            problems.append(f"{row.recording_id}: {', '.join(row_problems)}")
    if problems:
        raise RuntimeError(
            "Subject 3 deployment eligibility failed:\n" + "\n".join(problems)
        )

    expected_speeds = np.arange(2.0, 8.0 + 0.5, 0.5)
    observed_speeds = np.sort(subject3["speed_mph"].astype(float).unique())
    if not np.array_equal(observed_speeds, expected_speeds):
        raise RuntimeError(
            f"Subject 3 speed coverage mismatch: {observed_speeds.tolist()}"
        )
    return subject3.sort_values(["speed_mph", "recording_id"]).reset_index(
        drop=True
    )


def _approved_window(
    manifest_row: pd.Series,
    *,
    window_index: int,
) -> Any:
    recording_id = str(manifest_row["recording_id"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DataQualityWarning)
        recording = load_recording(recording_id, include_excluded=True)
    trim_start, trim_end = _selected_trim_values(manifest_row.to_dict())
    if trim_start != float(manifest_row["approved_trim_start_sec"]):
        raise RuntimeError(f"{recording_id} did not use its approved start trim.")
    if trim_end != float(manifest_row["approved_trim_end_sec"]):
        raise RuntimeError(f"{recording_id} did not use its approved end trim.")
    trimmed = apply_trim(recording, trim_start, trim_end, fs=FS_HZ)
    windows = make_windows(
        trimmed,
        recording_id=recording_id,
        window_sec=WINDOW_SEC,
        step_sec=STEP_SEC,
        fs=FS_HZ,
    )
    if window_index >= len(windows):
        raise RuntimeError(
            f"{recording_id} has {len(windows)} windows; requested {window_index}."
        )
    return windows[window_index]


def _build_training_frame(
    manifest: pd.DataFrame,
    runtime_extractor: Any,
) -> tuple[pd.DataFrame, dict[str, int], float]:
    rows: list[dict[str, Any]] = []
    windows_by_recording: dict[str, int] = {}
    max_feature_diff = 0.0

    for _, manifest_row in manifest.iterrows():
        recording_id = str(manifest_row["recording_id"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DataQualityWarning)
            recording = load_recording(recording_id, include_excluded=True)
        trim_start, trim_end = _selected_trim_values(manifest_row.to_dict())
        if trim_start != float(manifest_row["approved_trim_start_sec"]):
            raise RuntimeError(f"{recording_id} did not use approved start trim.")
        if trim_end != float(manifest_row["approved_trim_end_sec"]):
            raise RuntimeError(f"{recording_id} did not use approved end trim.")
        trimmed = apply_trim(recording, trim_start, trim_end, fs=FS_HZ)
        windows = make_windows(
            trimmed,
            recording_id=recording_id,
            window_sec=WINDOW_SEC,
            step_sec=STEP_SEC,
            fs=FS_HZ,
        )
        windows_by_recording[recording_id] = len(windows)
        for window in windows:
            research = extract_window_features(window, fs=FS_HZ)
            runtime = runtime_extractor.extract_feature_dict(
                {
                    column: window.signal[column].to_numpy(dtype=float)
                    for column in CANONICAL_SIGNAL_COLUMNS
                },
                fs=FS_HZ,
            )
            difference = max(
                abs(float(research[name]) - float(runtime[name]))
                for name in FEATURES
            )
            max_feature_diff = max(max_feature_diff, difference)
            rows.append(
                {
                    "recording_id": recording_id,
                    "speed_mph": float(manifest_row["speed_mph"]),
                    "window_index": int(window.window_index),
                    **{name: float(research[name]) for name in FEATURES},
                }
            )

    training = pd.DataFrame(rows)
    if len(training) != 1185:
        raise RuntimeError(
            f"Expected 1,185 approved Subject 3 windows; built {len(training)}."
        )
    if training["recording_id"].nunique() != 13:
        raise RuntimeError("Training frame does not contain exactly 13 recordings.")
    if max_feature_diff != 0.0:
        raise RuntimeError(
            "Research/runtime feature parity must be exact; observed "
            f"{max_feature_diff:.3e}."
        )
    numeric = training.loc[:, [*FEATURES, "speed_mph"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise RuntimeError("Training frame contains non-finite feature values.")
    return training, windows_by_recording, max_feature_diff


def _fit_model(training: pd.DataFrame) -> RandomForestRegressor:
    model = RandomForestRegressor(**ESTIMATOR_PARAMS)
    model.fit(training.loc[:, FEATURES], training["speed_mph"])
    return model


def _training_fit_metrics(
    model: RandomForestRegressor,
    training: pd.DataFrame,
) -> dict[str, float]:
    actual = training["speed_mph"].to_numpy(dtype=float)
    predicted = model.predict(training.loc[:, FEATURES])
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted)),
        "bias_mph": float(np.mean(predicted - actual)),
    }


def _authoritative_diagnostics() -> dict[str, dict[str, float]]:
    table = pd.read_csv(DIAGNOSTICS_PATH)
    overall = table.loc[table["scope"] == "overall"]
    expected = {
        "training_fit": "training fit",
        "grouped_by_recording_internal_diagnostic": (
            "internal grouped diagnostic (5-fold by recording)"
        ),
        "leave_one_speed_out_internal_diagnostic": (
            "internal grouped diagnostic (leave-one-speed-out)"
        ),
    }
    results: dict[str, dict[str, float]] = {}
    for key, label in expected.items():
        matches = overall.loc[overall["evaluation"] == label]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one diagnostic row for {label!r}.")
        row = matches.iloc[0]
        results[key] = {
            metric: float(row[metric])
            for metric in ("MAE", "RMSE", "R2", "bias_mph")
        }
        results[key]["independent_validation"] = False
    return results


def _write_window_csv(path: Path, signal: pd.DataFrame) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(CANONICAL_SIGNAL_COLUMNS),
        )
        writer.writeheader()
        for record in signal.to_dict(orient="records"):
            writer.writerow(
                {
                    column: float(record[column])
                    for column in CANONICAL_SIGNAL_COLUMNS
                }
            )


def _write_fixtures(
    *,
    manifest: pd.DataFrame,
    model_before_serialization: RandomForestRegressor,
    model_after_serialization: RandomForestRegressor,
    runtime_extractor: Any,
) -> dict[str, dict[str, Any]]:
    manifest_by_id = manifest.set_index("recording_id", drop=False)
    summary: dict[str, dict[str, Any]] = {}

    for fixture_name, (recording_id, window_index) in FIXTURES.items():
        if recording_id not in manifest_by_id.index:
            raise RuntimeError(f"Fixture recording not approved: {recording_id}")
        manifest_row = manifest_by_id.loc[recording_id]
        window = _approved_window(manifest_row, window_index=window_index)
        signal = window.signal.loc[:, list(CANONICAL_SIGNAL_COLUMNS)].copy()
        research = extract_window_features(window, fs=FS_HZ)
        research_features = {
            name: float(research[name])
            for name in FEATURES
        }
        runtime_features = runtime_extractor.extract_feature_dict(
            {
                column: signal[column].to_numpy(dtype=float)
                for column in CANONICAL_SIGNAL_COLUMNS
            },
            fs=FS_HZ,
        )
        feature_diff = max(
            abs(runtime_features[name] - research_features[name])
            for name in FEATURES
        )
        if feature_diff != 0.0:
            raise RuntimeError(
                f"{fixture_name} feature parity is not exact: {feature_diff:.3e}"
            )

        vector = pd.DataFrame([research_features]).loc[:, FEATURES]
        prediction_before = float(model_before_serialization.predict(vector)[0])
        prediction_after = float(model_after_serialization.predict(vector)[0])
        prediction_diff = abs(prediction_after - prediction_before)
        if prediction_diff > 1e-6:
            raise RuntimeError(
                f"{fixture_name} serialization prediction difference "
                f"{prediction_diff:.3e} exceeds 1e-6."
            )

        note = (
            "Training-data parity fixture; validates feature extraction and "
            "serialization, not independent accuracy."
        )
        _write_window_csv(FIXTURE_DIR / f"{fixture_name}_window.csv", signal)
        (FIXTURE_DIR / f"{fixture_name}_features.json").write_text(
            json.dumps(
                {
                    "feature_names": list(FEATURES),
                    "feature_vector": [
                        research_features[name]
                        for name in FEATURES
                    ],
                    "features": research_features,
                    "source_recording_id": recording_id,
                    "window_index": window_index,
                    "actual_speed_mph": float(manifest_row["speed_mph"]),
                    "max_research_vs_runtime_feature_abs_diff": feature_diff,
                    "note": note,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        (FIXTURE_DIR / f"{fixture_name}_prediction.json").write_text(
            json.dumps(
                {
                    "prediction_mph": prediction_after,
                    "prediction_before_serialization_mph": prediction_before,
                    "prediction_after_serialization_mph": prediction_after,
                    "serialization_prediction_abs_diff": prediction_diff,
                    "source_recording_id": recording_id,
                    "window_index": window_index,
                    "actual_speed_mph": float(manifest_row["speed_mph"]),
                    "note": note,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )
        summary[fixture_name] = {
            "recording_id": recording_id,
            "window_index": window_index,
            "actual_speed_mph": float(manifest_row["speed_mph"]),
            "prediction_mph": prediction_after,
            "feature_max_abs_diff": feature_diff,
            "serialization_prediction_abs_diff": prediction_diff,
        }
    return summary


def _speed_distribution(training: pd.DataFrame) -> dict[str, dict[str, int]]:
    summary = (
        training.groupby("speed_mph", sort=True)
        .agg(
            recordings=("recording_id", "nunique"),
            windows=("recording_id", "size"),
        )
        .reset_index()
    )
    return {
        f"{float(row.speed_mph):g}": {
            "recordings": int(row.recordings),
            "windows": int(row.windows),
        }
        for row in summary.itertuples(index=False)
    }


def _training_recordings(
    manifest: pd.DataFrame,
    windows_by_recording: dict[str, int],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in manifest.itertuples(index=False):
        rows.append(
            {
                "recording_id": str(row.recording_id),
                "relative_path": str(row.relative_path),
                "session": str(row.session),
                "speed_mph": float(row.speed_mph),
                "condition": str(row.condition),
                "approved_trim_start_sec": float(row.approved_trim_start_sec),
                "approved_trim_end_sec": float(row.approved_trim_end_sec),
                "trim_method": str(row.trim_method),
                "trim_review_status": str(row.trim_review_status),
                "windows": int(windows_by_recording[str(row.recording_id)]),
            }
        )
    return rows


def _versions() -> dict[str, str]:
    return {
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "scikit_learn_version": sklearn.__version__,
        "joblib_version": joblib.__version__,
    }


def _write_metadata(
    *,
    model_path: Path,
    manifest: pd.DataFrame,
    training: pd.DataFrame,
    windows_by_recording: dict[str, int],
    diagnostics: dict[str, dict[str, float]],
    fixture_summary: dict[str, dict[str, Any]],
    max_feature_diff: float,
) -> dict[str, Any]:
    model_checksum = _sha256(model_path)
    limitations = [
        "No independent Subject 3 validation dataset exists.",
        "Training-fit metrics are optimistic.",
        "Grouped and leave-one-speed-out results are internal diagnostics.",
        "Live treadmill testing after export is the first external deployment check.",
        "Fixture windows come from training data and validate parity, not accuracy.",
    ]
    metadata = {
        "model_version": MODEL_VERSION,
        "model_role": MODEL_ROLE,
        "model_identity": MODEL_IDENTITY,
        "subject_scope": SUBJECT_SCOPE,
        "output_unit": "mph",
        "estimator_type": "RandomForestRegressor",
        "estimator_params": ESTIMATOR_PARAMS,
        "feature_names": list(FEATURES),
        "canonical_input_columns": list(CANONICAL_SIGNAL_COLUMNS),
        "window_sec": WINDOW_SEC,
        "step_sec": STEP_SEC,
        "fs_hz": FS_HZ,
        "nominal_fs_hz": FS_HZ,
        "accepted_fs_range_hz": [190.0, 210.0],
        "maximum_internal_gap_sec": 0.05,
        "axis_mapping": {
            "x": "left/right across the face",
            "y": "forward/backward, direction of travel",
            "z": "up/down vertical",
            "gyro_x": "pitch/nodding rate, rotation about left/right axis",
            "gyro_y": "roll/side-tilt rate, rotation about forward axis",
            "gyro_z": "yaw/turning rate, rotation about vertical axis",
        },
        "input_units": {
            "ax_g": "g",
            "ay_g": "g",
            "az_g": "g",
            "gx_dps": "degrees_per_second",
            "gy_dps": "degrees_per_second",
            "gz_dps": "degrees_per_second",
        },
        "training_recording_ids": manifest["recording_id"].astype(str).tolist(),
        "training_recordings": _training_recordings(
            manifest,
            windows_by_recording,
        ),
        "training_recording_count": int(manifest["recording_id"].nunique()),
        "training_window_count": int(len(training)),
        "training_speed_range_mph": [2.0, 8.0],
        "training_speed_distribution": _speed_distribution(training),
        "training_conditions": ["normal"],
        "approved_trim_policy": (
            "Only manually approved steady-state boundaries with "
            "trim_method=manual_review_of_auto_proposal and "
            "trim_review_status=approved."
        ),
        "overlapping_windows_are_independent": False,
        "random_window_split_used": False,
        "research_runtime_feature_max_abs_diff": max_feature_diff,
        "diagnostic_metrics": diagnostics,
        "validation_limitations": limitations,
        "golden_fixtures": fixture_summary,
        "ml_commit_hash": _git_commit_hash(),
        "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "model_sha256": model_checksum,
        "model_file_sha256": model_checksum,
        **_versions(),
    }
    (EXPORT_DIR / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return metadata


def _write_model_card(
    metadata: dict[str, Any],
    fixture_summary: dict[str, dict[str, Any]],
) -> None:
    diagnostics = metadata["diagnostic_metrics"]
    training_lines = "\n".join(
        f"- `{row['recording_id']}`: {row['speed_mph']:g} mph, "
        f"{row['windows']} windows, approved trims "
        f"{row['approved_trim_start_sec']:g} s start / "
        f"{row['approved_trim_end_sec']:g} s from end."
        for row in metadata["training_recordings"]
    )
    fixture_lines = "\n".join(
        f"- `{name}`: `{info['recording_id']}` window {info['window_index']} "
        f"({info['actual_speed_mph']:g} mph), expected prediction "
        f"{info['prediction_mph']:.6f} mph."
        for name, info in fixture_summary.items()
    )
    card = f"""# Subject 3 speed deployment v1 model card

## Artifact identity

- Model version: `{MODEL_VERSION}`
- Model role: deployment
- Identity: Subject 3 calibrated deployment model
- Estimator: `RandomForestRegressor(n_estimators=200, max_depth=5, random_state=42)`
- Output: treadmill speed in mph
- Runtime feature contract: frozen 19-feature order from the Subject 1 deployment package

## Intended use

Personalized live treadmill testing for Subject 3 through the LENZ UI runtime.

## Not intended use

- Universal or cross-subject speed estimation
- Independent benchmark reporting
- Medical, safety-critical, or uncertainty-calibrated decisions
- Reliable extrapolation outside 2.0--8.0 mph

## Training data

- 13 approved Subject 3 Day 2 natural-cadence recordings
- Speeds from 2.0 to 8.0 mph at 0.5 mph increments
- 1,185 overlapping 5-second windows with a 2.5-second step
- Manually approved steady-state intervals only
- No excluded, transition, ramp-up, ramp-down, dismount, or stationary windows

{training_lines}

## Diagnostic metrics

These values are not independent validation results:

- Training fit: MAE {diagnostics['training_fit']['MAE']:.6f} mph, RMSE {diagnostics['training_fit']['RMSE']:.6f} mph, R2 {diagnostics['training_fit']['R2']:.6f}
- Internal grouped diagnostic by recording: MAE {diagnostics['grouped_by_recording_internal_diagnostic']['MAE']:.6f} mph, RMSE {diagnostics['grouped_by_recording_internal_diagnostic']['RMSE']:.6f} mph, R2 {diagnostics['grouped_by_recording_internal_diagnostic']['R2']:.6f}
- Internal leave-one-speed-out diagnostic: MAE {diagnostics['leave_one_speed_out_internal_diagnostic']['MAE']:.6f} mph, RMSE {diagnostics['leave_one_speed_out_internal_diagnostic']['RMSE']:.6f} mph, R2 {diagnostics['leave_one_speed_out_internal_diagnostic']['R2']:.6f}

## Runtime contract

- Required per-sample columns: `ax_g`, `ay_g`, `az_g`, `gx_dps`, `gy_dps`, `gz_dps`
- Accelerometer units: g
- Gyroscope units: degrees per second
- Nominal rate: 200 Hz
- First prediction after 1,000 accepted samples
- Subsequent prediction readiness every 500 accepted samples
- `timestamp_sec` and `t_sec` are supported
- Timestamp reversal or a gap above 0.05 seconds resets the buffer
- No scaler, imputer, normalization, or runtime research-module dependency

## Golden parity fixtures

{fixture_lines}

Fixtures come from training data. They verify feature extraction,
serialization, and integration parity—not predictive accuracy.

## Limitations

- Only one Subject 3 collection day is available.
- Data were collected in a controlled treadmill environment.
- No independent Subject 3 test session exists.
- Overlapping windows are not independent samples.
- Training-fit metrics are optimistic.
- Grouped and leave-one-speed-out values are internal diagnostics.
- External live performance remains unknown.

## Live-test policy

Today's new live treadmill recordings are the first external deployment check.
Evaluate and preserve those results before considering any addition to the
training dataset. Do not tune this frozen package using that first live run.
"""
    (EXPORT_DIR / "MODEL_CARD.md").write_text(card, encoding="utf-8")


def build_export() -> dict[str, Any]:
    _copy_runtime_files()
    runtime_extractor = _load_runtime_feature_extractor()
    manifest = _eligible_subject3_manifest()
    training, windows_by_recording, max_feature_diff = _build_training_frame(
        manifest,
        runtime_extractor,
    )
    model = _fit_model(training)
    training_fit = _training_fit_metrics(model, training)
    diagnostics = _authoritative_diagnostics()
    for metric in ("MAE", "RMSE", "R2", "bias_mph"):
        difference = abs(training_fit[metric] - diagnostics["training_fit"][metric])
        if difference > 1e-10:
            raise RuntimeError(
                f"Training-fit {metric} differs from audit by {difference:.3e}."
            )

    model_path = EXPORT_DIR / "model.joblib"
    joblib.dump(model, model_path)
    reloaded_model = joblib.load(model_path)
    fixture_summary = _write_fixtures(
        manifest=manifest,
        model_before_serialization=model,
        model_after_serialization=reloaded_model,
        runtime_extractor=runtime_extractor,
    )
    metadata = _write_metadata(
        model_path=model_path,
        manifest=manifest,
        training=training,
        windows_by_recording=windows_by_recording,
        diagnostics=diagnostics,
        fixture_summary=fixture_summary,
        max_feature_diff=max_feature_diff,
    )
    _write_model_card(metadata, fixture_summary)
    return {
        "model_version": MODEL_VERSION,
        "model_sha256": metadata["model_sha256"],
        "training_recording_count": metadata["training_recording_count"],
        "training_window_count": metadata["training_window_count"],
        "training_speed_distribution": metadata["training_speed_distribution"],
        "diagnostic_metrics": diagnostics,
        "fixture_summary": fixture_summary,
        "runtime_files_match_subject1": {
            filename: _sha256(EXPORT_DIR / filename)
            == _sha256(SUBJECT1_RUNTIME_DIR / filename)
            for filename in (
                "feature_extractor.py",
                "inference.py",
                "requirements-lock.txt",
            )
        },
    }


def main() -> None:
    print(json.dumps(build_export(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
