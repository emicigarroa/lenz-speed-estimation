"""Audit the proposed Subject 3 personalized speed deployment dataset.

This script is deliberately limited to dataset qualification, runtime-feature
compatibility checks, and internal diagnostic evaluation. It does not create
or serialize a deployment model artifact.

Subject 3 has no independent held-out session. Consequently, every metric
written by this script is labelled either ``training fit`` or
``internal grouped diagnostic`` and must not be presented as independent
validation performance.
"""

from __future__ import annotations

import hashlib
import importlib.util
import math
import platform
from pathlib import Path
import subprocess
import sys
from typing import Any
import warnings

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut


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

SUBJECT3_RAW_DIR = REPOSITORY_ROOT / "data/raw/subject_3_day2"
RUNTIME_EXTRACTOR_PATH = (
    REPOSITORY_ROOT
    / "exported_models/subject1_speed_deployment_v1/feature_extractor.py"
)
BENCHMARK_EXTRACTOR_PATH = (
    REPOSITORY_ROOT
    / "exported_models/subject1_speed_benchmark_v1/feature_extractor.py"
)
INVENTORY_PATH = (
    REPOSITORY_ROOT / "outputs/tables/subject3_speed_deployment_v1_inventory.csv"
)
DIAGNOSTICS_PATH = (
    REPOSITORY_ROOT / "outputs/tables/subject3_speed_deployment_v1_diagnostics.csv"
)
REPORT_PATH = (
    REPOSITORY_ROOT / "outputs/reports/subject3_speed_deployment_v1_audit.md"
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=REPOSITORY_ROOT,
        text=True,
    ).strip()


def _load_runtime_extractor() -> Any:
    spec = importlib.util.spec_from_file_location(
        "subject3_audit_runtime_feature_extractor",
        RUNTIME_EXTRACTOR_PATH,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Could not load runtime feature extractor: {RUNTIME_EXTRACTOR_PATH}"
        )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _as_optional_float(value: Any) -> float | None:
    if pd.isna(value) or str(value).strip() == "":
        return None
    return float(value)


def _manifest_eligibility(row: pd.Series) -> tuple[bool, str]:
    reasons: list[str] = []
    if str(row["subject_id"]) != SUBJECT_ID:
        reasons.append("not Subject 3")
    if not bool(row["include"]):
        reasons.append(
            str(row.get("exclusion_reason", "")).strip() or "manifest include=false"
        )
    if str(row["session"]) != SESSION:
        reasons.append("not Subject 3 Day 2")
    if str(row["condition"]).strip().lower() != CONDITION:
        reasons.append("not natural-cadence condition=normal")
    if str(row["file_type"]).strip().lower() != "csv":
        reasons.append("unsupported file type for this deployment plan")
    if pd.isna(row["speed_mph"]):
        reasons.append("missing target speed")
    if str(row["trim_review_status"]).strip().lower() != "approved":
        reasons.append("trim review status is not approved")
    if str(row["trim_method"]).strip() != "manual_review_of_auto_proposal":
        reasons.append("trim method is not manual_review_of_auto_proposal")
    if _as_optional_float(row["approved_trim_start_sec"]) is None:
        reasons.append("missing approved trim start")
    if _as_optional_float(row["approved_trim_end_sec"]) is None:
        reasons.append("missing approved trim end")
    path = Path(row["resolved_path"])
    if not path.is_file():
        reasons.append("raw path does not exist")
    if reasons:
        return False, "; ".join(reasons)
    return True, ""


def _raw_sampling_audit(path: Path) -> dict[str, Any]:
    raw = pd.read_csv(path, low_memory=False)
    required = {*CANONICAL_SIGNAL_COLUMNS, "parse_ok", "packet_type"}
    missing = sorted(required - set(raw.columns))
    if missing:
        raise RuntimeError(
            f"{path} is missing required raw columns: {', '.join(missing)}"
        )

    parse_ok = (
        raw["parse_ok"].astype("string").str.strip().str.lower().isin(
            {"true", "1", "yes"}
        )
    )
    packet_ok = pd.to_numeric(raw["packet_type"], errors="coerce").eq(61)
    signals = raw.loc[:, CANONICAL_SIGNAL_COLUMNS].apply(
        pd.to_numeric, errors="coerce"
    )
    finite = np.isfinite(signals.to_numpy(dtype=float)).all(axis=1)
    valid = parse_ok.to_numpy() & packet_ok.to_numpy() & finite
    valid_raw = raw.loc[valid].copy()

    time_column = "host_time" if "host_time" in valid_raw.columns else None
    observed_fs = math.nan
    duplicate_timestamps = 0
    nonpositive_time_steps = 0
    if time_column is not None and len(valid_raw) > 1:
        timestamps = pd.to_numeric(valid_raw[time_column], errors="coerce")
        diffs = timestamps.diff().dropna().to_numpy(dtype=float)
        duplicate_timestamps = int(np.count_nonzero(diffs == 0))
        nonpositive_time_steps = int(np.count_nonzero(diffs <= 0))
        positive = diffs[np.isfinite(diffs) & (diffs > 0)]
        if positive.size:
            observed_fs = float(1.0 / np.median(positive))

    duplicate_full_rows = int(valid_raw.duplicated().sum())
    return {
        "raw_row_count": int(len(raw)),
        "valid_imu_row_count": int(valid.sum()),
        "dropped_non_imu_or_invalid_rows": int((~valid).sum()),
        "observed_fs_hz": observed_fs,
        "duplicate_timestamps": duplicate_timestamps,
        "nonpositive_time_steps": nonpositive_time_steps,
        "duplicate_full_rows": duplicate_full_rows,
    }


def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    result = {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "bias_mph": float(np.mean(predicted - actual)),
    }
    result["R2"] = (
        float(r2_score(actual, predicted))
        if np.unique(actual).size > 1
        else math.nan
    )
    return result


def _fit_model(frame: pd.DataFrame) -> RandomForestRegressor:
    model = RandomForestRegressor(**ESTIMATOR_PARAMS)
    model.fit(frame.loc[:, FEATURES], frame["speed_mph"])
    return model


def _cross_validated_predictions(
    frame: pd.DataFrame,
    *,
    groups: pd.Series,
    splitter: Any,
) -> np.ndarray:
    predictions = np.full(len(frame), np.nan, dtype=float)
    features = frame.loc[:, FEATURES]
    target = frame["speed_mph"]
    for train_index, test_index in splitter.split(features, target, groups):
        model = clone(RandomForestRegressor(**ESTIMATOR_PARAMS))
        model.fit(features.iloc[train_index], target.iloc[train_index])
        predictions[test_index] = model.predict(features.iloc[test_index])
    if not np.isfinite(predictions).all():
        raise RuntimeError("Internal grouped diagnostic produced non-finite predictions.")
    return predictions


def _diagnostic_rows(
    frame: pd.DataFrame,
    *,
    evaluation: str,
    predictions: np.ndarray,
) -> list[dict[str, Any]]:
    actual = frame["speed_mph"].to_numpy(dtype=float)
    rows: list[dict[str, Any]] = [
        {
            "evaluation": evaluation,
            "scope": "overall",
            "speed_mph": math.nan,
            "recordings": int(frame["recording_id"].nunique()),
            "windows": int(len(frame)),
            **_metrics(actual, predictions),
        }
    ]
    for speed, indexes in frame.groupby("speed_mph", sort=True).groups.items():
        position = frame.index.get_indexer(indexes)
        actual_speed = actual[position]
        predicted_speed = predictions[position]
        rows.append(
            {
                "evaluation": evaluation,
                "scope": "by_speed",
                "speed_mph": float(speed),
                "recordings": int(frame.loc[indexes, "recording_id"].nunique()),
                "windows": int(len(indexes)),
                **_metrics(actual_speed, predicted_speed),
            }
        )
    return rows


def _markdown_table(
    frame: pd.DataFrame,
    columns: list[str],
    *,
    float_digits: int = 3,
) -> str:
    lines = [
        "| " + " | ".join(columns) + " |",
        "|" + "|".join("---" for _ in columns) + "|",
    ]
    for record in frame.loc[:, columns].to_dict(orient="records"):
        cells: list[str] = []
        for column in columns:
            value = record[column]
            if pd.isna(value):
                cells.append("")
            elif isinstance(value, float):
                cells.append(f"{value:.{float_digits}f}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _audit_recordings() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    manifest = load_manifest(include_excluded=True)
    subject3 = manifest.loc[manifest["subject_id"] == SUBJECT_ID].copy()
    if subject3.empty:
        raise RuntimeError("No Subject 3 manifest rows were found.")

    duplicate_ids = subject3["recording_id"].duplicated(keep=False)
    duplicate_paths = subject3["relative_path"].duplicated(keep=False)
    if duplicate_ids.any():
        raise RuntimeError(
            "Duplicate Subject 3 recording IDs: "
            + ", ".join(subject3.loc[duplicate_ids, "recording_id"].astype(str))
        )
    if duplicate_paths.any():
        raise RuntimeError(
            "Duplicate Subject 3 raw paths: "
            + ", ".join(subject3.loc[duplicate_paths, "relative_path"].astype(str))
        )

    raw_files = {
        path.resolve()
        for path in SUBJECT3_RAW_DIR.iterdir()
        if path.is_file()
        and path.name != ".DS_Store"
        and not path.name.startswith("._")
    }
    manifest_paths = {Path(path).resolve() for path in subject3["resolved_path"]}
    unmanifested = sorted(str(path.relative_to(REPOSITORY_ROOT)) for path in raw_files - manifest_paths)
    missing_from_disk = sorted(
        str(path.relative_to(REPOSITORY_ROOT))
        for path in manifest_paths - raw_files
        if path.is_relative_to(REPOSITORY_ROOT)
    )

    runtime_extractor = _load_runtime_extractor()
    if tuple(runtime_extractor.FEATURE_NAMES) != FEATURES:
        raise RuntimeError(
            "Frozen runtime feature order is incompatible with the required "
            "Subject 3 deployment order."
        )
    runtime_hash = _sha256(RUNTIME_EXTRACTOR_PATH)
    benchmark_hash = _sha256(BENCHMARK_EXTRACTOR_PATH)
    if runtime_hash != benchmark_hash:
        raise RuntimeError(
            "Subject 1 benchmark and deployment runtime feature extractors differ."
        )

    inventory_rows: list[dict[str, Any]] = []
    feature_rows: list[dict[str, Any]] = []
    max_feature_abs_diff = 0.0
    fixture_candidates: dict[str, dict[str, Any]] = {}

    for _, row in subject3.sort_values(["speed_mph", "recording_id"]).iterrows():
        eligible, exclusion_reason = _manifest_eligibility(row)
        path = Path(row["resolved_path"])
        base = {
            "recording_id": str(row["recording_id"]),
            "relative_path": str(row["relative_path"]),
            "subject_id": str(row["subject_id"]),
            "session": str(row["session"]),
            "speed_mph": (
                float(row["speed_mph"]) if not pd.isna(row["speed_mph"]) else math.nan
            ),
            "file_type": str(row["file_type"]),
            "condition": str(row["condition"]),
            "manifest_include": bool(row["include"]),
            "manifest_exclusion_reason": str(row["exclusion_reason"]),
            "trim_method": str(row["trim_method"]),
            "trim_review_status": str(row["trim_review_status"]),
            "steady_state_approved": (
                str(row["trim_review_status"]).strip().lower() == "approved"
                and _as_optional_float(row["approved_trim_start_sec"]) is not None
                and _as_optional_float(row["approved_trim_end_sec"]) is not None
            ),
            "approved_trim_start_sec": _as_optional_float(
                row["approved_trim_start_sec"]
            ),
            "approved_trim_end_sec": _as_optional_float(
                row["approved_trim_end_sec"]
            ),
            "eligible_for_subject3_deployment": eligible,
            "audit_exclusion_reason": exclusion_reason,
            "raw_path_exists": path.is_file(),
            "notes": str(row["notes"]),
        }
        if not path.is_file():
            inventory_rows.append(base)
            continue

        raw_audit = _raw_sampling_audit(path)
        if not eligible:
            inventory_rows.append({**base, **raw_audit})
            continue

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DataQualityWarning)
            recording = load_recording(
                str(row["recording_id"]),
                include_excluded=True,
            )
        if len(recording) != raw_audit["valid_imu_row_count"]:
            raise RuntimeError(
                f"{row['recording_id']} loader returned {len(recording)} rows, "
                f"but raw audit identified {raw_audit['valid_imu_row_count']} valid IMU rows."
            )

        trim_start_sec, trim_end_sec = _selected_trim_values(row.to_dict())
        if trim_start_sec != float(row["approved_trim_start_sec"]):
            raise RuntimeError(
                f"{row['recording_id']} loader-selected start trim does not match approved trim."
            )
        if trim_end_sec != float(row["approved_trim_end_sec"]):
            raise RuntimeError(
                f"{row['recording_id']} loader-selected end trim does not match approved trim."
            )

        trimmed = apply_trim(recording, trim_start_sec, trim_end_sec, fs=FS_HZ)
        windows = make_windows(
            trimmed,
            recording_id=str(row["recording_id"]),
            window_sec=WINDOW_SEC,
            step_sec=STEP_SEC,
            fs=FS_HZ,
        )
        if not windows:
            raise RuntimeError(f"{row['recording_id']} has no complete approved windows.")

        raw_duration_sec = len(recording) / FS_HZ
        steady_state_end_timestamp_sec = raw_duration_sec - trim_end_sec
        last_window_end_timestamp_sec = trim_start_sec + windows[-1].window_end_sec
        boundary_check = (
            trim_start_sec >= 0
            and last_window_end_timestamp_sec <= steady_state_end_timestamp_sec + 1e-9
        )
        if not boundary_check:
            raise RuntimeError(
                f"{row['recording_id']} generated a window outside approved boundaries."
            )

        for window in windows:
            research = extract_window_features(window, fs=FS_HZ)
            runtime = runtime_extractor.extract_feature_dict(
                {
                    column: window.signal[column].to_numpy(dtype=float)
                    for column in CANONICAL_SIGNAL_COLUMNS
                },
                fs=FS_HZ,
            )
            feature_diff = max(
                abs(float(research[name]) - float(runtime[name]))
                for name in FEATURES
            )
            max_feature_abs_diff = max(max_feature_abs_diff, feature_diff)
            feature_record = {
                "recording_id": str(row["recording_id"]),
                "speed_mph": float(row["speed_mph"]),
                "window_index": int(window.window_index),
                "window_start_sec": float(window.window_start_sec),
                "window_end_sec": float(window.window_end_sec),
                **{name: float(research[name]) for name in FEATURES},
            }
            feature_rows.append(feature_record)

        speed = float(row["speed_mph"])
        fixture_name = (
            "low_speed"
            if speed == 2.0
            else "mid_speed"
            if speed == 5.0
            else "high_speed"
            if speed == 8.0
            else None
        )
        if fixture_name is not None:
            fixture_candidates[fixture_name] = {
                "recording_id": str(row["recording_id"]),
                "speed_mph": speed,
                "window_index": int(len(windows) // 2),
            }

        inventory_rows.append(
            {
                **base,
                **raw_audit,
                "raw_duration_sec": raw_duration_sec,
                "steady_state_end_timestamp_sec": steady_state_end_timestamp_sec,
                "usable_steady_state_duration_sec": len(trimmed) / FS_HZ,
                "included_window_count": len(windows),
                "first_window_start_timestamp_sec": trim_start_sec,
                "last_window_end_timestamp_sec": last_window_end_timestamp_sec,
                "boundary_window_check_passed": boundary_check,
            }
        )

    inventory = pd.DataFrame(inventory_rows)
    features = pd.DataFrame(feature_rows)
    if features.empty:
        raise RuntimeError("No eligible Subject 3 feature windows were generated.")
    numeric = features.loc[:, [*FEATURES, "speed_mph"]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise RuntimeError("Subject 3 training candidates contain non-finite features.")
    if max_feature_abs_diff > 1e-10:
        raise RuntimeError(
            "Research and frozen runtime feature extraction differ materially: "
            f"maximum absolute difference {max_feature_abs_diff:.3e}."
        )
    if set(fixture_candidates) != {"low_speed", "mid_speed", "high_speed"}:
        raise RuntimeError("Could not select all three proposed golden fixture sources.")

    audit = {
        "runtime_extractor_sha256": runtime_hash,
        "benchmark_extractor_sha256": benchmark_hash,
        "max_feature_abs_diff": max_feature_abs_diff,
        "unmanifested_raw_files": unmanifested,
        "manifest_paths_missing_from_disk": missing_from_disk,
        "fixture_candidates": fixture_candidates,
    }
    return inventory, features.reset_index(drop=True), audit


def _build_diagnostics(features: pd.DataFrame) -> pd.DataFrame:
    train_model = _fit_model(features)
    training_predictions = train_model.predict(features.loc[:, FEATURES])

    recording_groups = features["recording_id"].astype(str)
    group_count = recording_groups.nunique()
    grouped_splitter = GroupKFold(n_splits=min(5, group_count))
    grouped_predictions = _cross_validated_predictions(
        features,
        groups=recording_groups,
        splitter=grouped_splitter,
    )

    speed_groups = features["speed_mph"].astype(float)
    loso_predictions = _cross_validated_predictions(
        features,
        groups=speed_groups,
        splitter=LeaveOneGroupOut(),
    )

    rows: list[dict[str, Any]] = []
    rows.extend(
        _diagnostic_rows(
            features,
            evaluation="training fit",
            predictions=training_predictions,
        )
    )
    rows.extend(
        _diagnostic_rows(
            features,
            evaluation="internal grouped diagnostic (5-fold by recording)",
            predictions=grouped_predictions,
        )
    )
    rows.extend(
        _diagnostic_rows(
            features,
            evaluation="internal grouped diagnostic (leave-one-speed-out)",
            predictions=loso_predictions,
        )
    )
    diagnostics = pd.DataFrame(rows)
    diagnostics["independent_validation"] = False
    diagnostics["limitation"] = "not an independent validation result"
    return diagnostics


def _write_report(
    inventory: pd.DataFrame,
    features: pd.DataFrame,
    diagnostics: pd.DataFrame,
    audit: dict[str, Any],
) -> None:
    eligible = inventory.loc[inventory["eligible_for_subject3_deployment"]].copy()
    excluded = inventory.loc[~inventory["eligible_for_subject3_deployment"]].copy()
    overall = diagnostics.loc[diagnostics["scope"] == "overall"].copy()
    by_speed = diagnostics.loc[diagnostics["scope"] == "by_speed"].copy()

    speed_summary = (
        eligible.groupby("speed_mph", sort=True)
        .agg(
            recordings=("recording_id", "nunique"),
            windows=("included_window_count", "sum"),
        )
        .reset_index()
    )
    duplicate_timestamp_total = int(
        eligible["duplicate_timestamps"].fillna(0).sum()
    )
    duplicate_full_row_total = int(
        eligible["duplicate_full_rows"].fillna(0).sum()
    )
    known_filename_notes = eligible.loc[
        eligible["notes"].astype(str).str.contains("filename", case=False, na=False),
        ["recording_id", "relative_path", "notes"],
    ]
    filename_note_text = (
        "None."
        if known_filename_notes.empty
        else "; ".join(
            f"`{row.recording_id}` retains `{row.relative_path}` ({row.notes})"
            for row in known_filename_notes.itertuples(index=False)
        )
    )
    speed_metrics = speed_summary.copy()
    for evaluation, label in (
        ("training fit", "training_fit_MAE"),
        (
            "internal grouped diagnostic (5-fold by recording)",
            "grouped_recording_MAE",
        ),
        (
            "internal grouped diagnostic (leave-one-speed-out)",
            "leave_one_speed_out_MAE",
        ),
    ):
        metric = by_speed.loc[
            by_speed["evaluation"] == evaluation,
            ["speed_mph", "MAE"],
        ].rename(columns={"MAE": label})
        speed_metrics = speed_metrics.merge(metric, on="speed_mph", how="left")

    fixture_lines = []
    for name in ("low_speed", "mid_speed", "high_speed"):
        fixture = audit["fixture_candidates"][name]
        fixture_lines.append(
            f"- `{name}`: `{fixture['recording_id']}`, "
            f"{fixture['speed_mph']:g} mph, window {fixture['window_index']}."
        )

    excluded_text = (
        "No Subject 3 manifest recording was excluded by the proposed policy."
        if excluded.empty
        else _markdown_table(
            excluded,
            [
                "recording_id",
                "relative_path",
                "manifest_include",
                "audit_exclusion_reason",
            ],
        )
    )
    unmanifested_text = (
        "None."
        if not audit["unmanifested_raw_files"]
        else ", ".join(f"`{path}`" for path in audit["unmanifested_raw_files"])
    )
    missing_text = (
        "None."
        if not audit["manifest_paths_missing_from_disk"]
        else ", ".join(
            f"`{path}`" for path in audit["manifest_paths_missing_from_disk"]
        )
    )

    versions = {
        "Python": platform.python_version(),
        "NumPy": np.__version__,
        "SciPy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
        "joblib": joblib.__version__,
    }
    version_text = ", ".join(f"{name} {version}" for name, version in versions.items())
    feature_lines = "\n".join(
        f"{index}. `{feature}`" for index, feature in enumerate(FEATURES, start=1)
    )

    report = f"""# Subject 3 speed deployment v1 audit

## Decision

**Dataset and runtime compatibility audit: PASS.**

The proposed deployment training pool contains only approved Subject 3 Day 2
natural-cadence steady-state windows. No model artifact was serialized.

> **Critical limitation:** Subject 3 has no independent test day or held-out
> validation dataset. The values below are training-fit and internal grouped
> diagnostics only. They are **not an independent validation result** and must
> not be reported as expected live deployment accuracy.

## Proposed artifact identity

- `model_version`: `{MODEL_VERSION}`
- `model_role`: `{MODEL_ROLE}`
- `model_identity`: `{MODEL_IDENTITY}`
- `subject_scope`: Subject 3 only
- `output_unit`: mph
- `window_sec`: {WINDOW_SEC:.1f}
- `step_sec`: {STEP_SEC:.1f}
- `fs_hz`: {FS_HZ:.0f}
- Proposed estimator: `RandomForestRegressor(n_estimators=200, max_depth=5, random_state=42)`

## Recording inventory

- Subject 3 manifest recordings discovered: {len(inventory)}
- Recordings proposed for deployment training: {len(eligible)}
- Approved windows: {len(features)}
- Unmanifested raw files: {unmanifested_text}
- Manifest paths missing from disk: {missing_text}

{_markdown_table(
    eligible,
    [
        "recording_id",
        "relative_path",
        "speed_mph",
        "approved_trim_start_sec",
        "approved_trim_end_sec",
        "steady_state_end_timestamp_sec",
        "usable_steady_state_duration_sec",
        "included_window_count",
        "observed_fs_hz",
        "boundary_window_check_passed",
    ],
)}

### Excluded Subject 3 recordings

{excluded_text}

### Windows by speed

{_markdown_table(speed_summary, ["speed_mph", "recordings", "windows"])}

## Trim and window safety

- Approved trim fields were selected through the same `_selected_trim_values`
  path used by the dataset builder.
- Every included row has `trim_review_status=approved`.
- Every included row has
  `trim_method=manual_review_of_auto_proposal`.
- Duplicate Subject 3 manifest IDs: 0.
- Duplicate Subject 3 manifest raw paths: 0.
- Duplicate valid-IMU timestamps: {duplicate_timestamp_total}.
- Exact duplicate valid-IMU raw rows: {duplicate_full_row_total}.
- Known filename notes: {filename_note_text}
- Window time is sample-index based at 200 Hz.
- Every window contains exactly 1,000 samples.
- Consecutive windows begin 500 samples apart.
- The first included window begins at the approved steady-state start.
- The final complete window ends no later than the approved steady-state end.
- Partial final windows are dropped.
- Ramp-up, ramp-down, dismount, and stationary sections outside the manually
  approved boundaries do not enter this proposed training pool.

## Feature and runtime compatibility

- Canonical inputs: `{", ".join(CANONICAL_SIGNAL_COLUMNS)}`
- Units: acceleration in g; angular rate in degrees per second.
- Nominal sample rate: 200 Hz.
- Frozen runtime feature extractor:
  `exported_models/subject1_speed_deployment_v1/feature_extractor.py`
- Runtime extractor SHA-256: `{audit["runtime_extractor_sha256"]}`
- Subject 1 benchmark extractor SHA-256:
  `{audit["benchmark_extractor_sha256"]}`
- Extractors match byte-for-byte: yes.
- Maximum research-versus-runtime feature difference across all Subject 3
  windows: `{audit["max_feature_abs_diff"]:.3e}`
- All 19 feature values are numeric and finite: yes.
- Required estimator input order:

{feature_lines}

## Diagnostic evaluation

All splits keep complete recordings together. No random window split was used.

{_markdown_table(
    overall,
    ["evaluation", "recordings", "windows", "MAE", "RMSE", "R2", "bias_mph"],
    float_digits=6,
)}

### Error by speed

{_markdown_table(
    speed_metrics,
    [
        "speed_mph",
        "recordings",
        "windows",
        "training_fit_MAE",
        "grouped_recording_MAE",
        "leave_one_speed_out_MAE",
    ],
    float_digits=6,
)}

Interpretation:

- `training fit` measures apparent fit on the same windows used for training.
- `internal grouped diagnostic (5-fold by recording)` keeps every recording
  wholly inside one fold.
- `internal grouped diagnostic (leave-one-speed-out)` removes all windows at
  one target speed per fold.
- Neither diagnostic is an independent validation result because all source
  recordings come from the same Subject 3 collection session.

## Proposed golden fixture sources

{chr(10).join(fixture_lines)}

Use the middle complete window from each approved recording for eventual
feature-extraction, serialization, and UI integration parity checks. These
fixtures come from the proposed training dataset and therefore are **not
independent accuracy tests**.

## Proposed final artifact contents

When the export is explicitly approved, create a separate
`exported_models/{MODEL_VERSION}/` package containing:

- `model.joblib`
- `metadata.json`
- `MODEL_CARD.md`
- `feature_extractor.py` copied byte-for-byte from the frozen Subject 1 runtime
- `inference.py` using the same streaming contract
- `requirements-lock.txt`
- low/mid/high fixture window CSVs
- expected feature JSONs
- expected prediction JSONs

Do not call this a benchmark artifact and do not attach an independently
validated MAE.

## Risks for the first live UI check

- The first live run is the only genuinely external Subject 3 deployment check
  currently available; do not tune the model to that run beforehand.
- Training data are controlled treadmill recordings from one session.
- Outdoor motion, mount movement, glasses repositioning, packet gaps, and
  sampling-rate drift may shift feature distributions.
- A personalized Subject 3 model must not be presented as cross-subject.
- Random Forest predictions cannot extrapolate reliably beyond the trained
  2.0--8.0 mph range.
- Streaming integration must preserve the six canonical columns, units,
  200 Hz nominal rate, 5-second warm-up, and 2.5-second update cadence.

## Reproducibility

- ML commit: `{_git_commit()}`
- Environment: {version_text}
- Audit script: `scripts/audit_subject3_speed_deployment_v1.py`
- Inventory: `outputs/tables/subject3_speed_deployment_v1_inventory.csv`
- Diagnostics: `outputs/tables/subject3_speed_deployment_v1_diagnostics.csv`
"""
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")


def main() -> None:
    inventory, features, audit = _audit_recordings()
    diagnostics = _build_diagnostics(features)

    INVENTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    inventory.to_csv(INVENTORY_PATH, index=False)
    diagnostics.to_csv(DIAGNOSTICS_PATH, index=False)
    _write_report(inventory, features, diagnostics, audit)

    eligible = inventory.loc[inventory["eligible_for_subject3_deployment"]]
    print(f"Subject 3 recordings discovered: {len(inventory)}")
    print(f"Recordings eligible: {len(eligible)}")
    print(f"Approved windows: {int(eligible['included_window_count'].sum())}")
    print(
        "Maximum research/runtime feature difference: "
        f"{audit['max_feature_abs_diff']:.3e}"
    )
    for record in diagnostics.loc[diagnostics["scope"] == "overall"].to_dict(
        orient="records"
    ):
        print(
            f"{record['evaluation']}: "
            f"MAE={record['MAE']:.6f}, RMSE={record['RMSE']:.6f}, "
            f"R2={record['R2']:.6f}, bias={record['bias_mph']:.6f}"
        )
    print(f"Wrote {INVENTORY_PATH.relative_to(REPOSITORY_ROOT)}")
    print(f"Wrote {DIAGNOSTICS_PATH.relative_to(REPOSITORY_ROOT)}")
    print(f"Wrote {REPORT_PATH.relative_to(REPOSITORY_ROOT)}")


if __name__ == "__main__":
    main()
