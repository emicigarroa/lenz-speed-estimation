"""Focused tests for the frozen Subject 3 deployment export package."""

from __future__ import annotations

import ast
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
DEPLOYMENT_DIR = REPOSITORY_ROOT / "exported_models/subject3_speed_deployment_v1"
SUBJECT1_DIRS = (
    REPOSITORY_ROOT / "exported_models/subject1_speed_benchmark_v1",
    REPOSITORY_ROOT / "exported_models/subject1_speed_deployment_v1",
)
RAW_DIR = REPOSITORY_ROOT / "data/raw"
FIXTURE_DIR = DEPLOYMENT_DIR / "fixtures"

EXPECTED_FEATURES = (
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
EXPECTED_CANONICAL_COLUMNS = (
    "ax_g",
    "ay_g",
    "az_g",
    "gx_dps",
    "gy_dps",
    "gz_dps",
)
EXPECTED_PACKAGE_FILES = {
    "MODEL_CARD.md",
    "feature_extractor.py",
    "inference.py",
    "metadata.json",
    "model.joblib",
    "requirements-lock.txt",
    "fixtures/low_speed_window.csv",
    "fixtures/low_speed_features.json",
    "fixtures/low_speed_prediction.json",
    "fixtures/mid_speed_window.csv",
    "fixtures/mid_speed_features.json",
    "fixtures/mid_speed_prediction.json",
    "fixtures/high_speed_window.csv",
    "fixtures/high_speed_features.json",
    "fixtures/high_speed_prediction.json",
}
EXPECTED_SUBJECT1_TREE_SHA256 = (
    "1dbf0f832d67e1eac6a807ac10aa5d2e2cdd691b590afe4a290e399f2e22bf3b"
)
EXPECTED_RAW_TREE_SHA256 = (
    "c93df685bd5e5d379edb71f467fd81b7c021f201bb1d1c58af6d79158f87b1e0"
)


def _load_export_modules():
    sys.modules.pop("feature_extractor", None)
    sys.modules.pop("inference", None)
    sys.path.insert(0, str(DEPLOYMENT_DIR))
    try:
        feature_spec = importlib.util.spec_from_file_location(
            "feature_extractor",
            DEPLOYMENT_DIR / "feature_extractor.py",
        )
        inference_spec = importlib.util.spec_from_file_location(
            "inference",
            DEPLOYMENT_DIR / "inference.py",
        )
        assert feature_spec is not None and feature_spec.loader is not None
        assert inference_spec is not None and inference_spec.loader is not None
        feature_module = importlib.util.module_from_spec(feature_spec)
        sys.modules["feature_extractor"] = feature_module
        feature_spec.loader.exec_module(feature_module)
        inference_module = importlib.util.module_from_spec(inference_spec)
        sys.modules["inference"] = inference_module
        inference_spec.loader.exec_module(inference_module)
        return feature_module, inference_module
    finally:
        sys.path.remove(str(DEPLOYMENT_DIR))


feature_extractor, inference = _load_export_modules()


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_window(name: str) -> list[dict[str, float]]:
    with (FIXTURE_DIR / f"{name}_window.csv").open(
        newline="",
        encoding="utf-8",
    ) as handle:
        return [
            {key: float(value) for key, value in row.items()}
            for row in csv.DictReader(handle)
        ]


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tree_sha256(paths: tuple[Path, ...], *, exclude_pycache: bool) -> str:
    digest = hashlib.sha256()
    files: list[Path] = []
    for root in paths:
        for path in root.rglob("*"):
            if not path.is_file():
                continue
            if exclude_pycache and "__pycache__" in path.parts:
                continue
            files.append(path)
    for path in sorted(files, key=lambda item: item.as_posix()):
        relative = path.relative_to(REPOSITORY_ROOT).as_posix().encode()
        data = path.read_bytes()
        digest.update(len(relative).to_bytes(8, "big"))
        digest.update(relative)
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest()


def _fixture_names() -> tuple[str, ...]:
    return ("low_speed", "mid_speed", "high_speed")


def test_package_structure_exists() -> None:
    observed = {
        path.relative_to(DEPLOYMENT_DIR).as_posix()
        for path in DEPLOYMENT_DIR.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    }
    assert EXPECTED_PACKAGE_FILES <= observed


def test_metadata_identity_feature_order_counts_and_checksum() -> None:
    metadata = inference.load_metadata()
    assert metadata["model_version"] == "subject3_speed_deployment_v1"
    assert metadata["model_role"] == "deployment"
    assert metadata["model_identity"] == "Subject 3 calibrated deployment model"
    assert metadata["subject_scope"] == "Subject 3 only"
    assert tuple(metadata["feature_names"]) == EXPECTED_FEATURES
    assert tuple(metadata["canonical_input_columns"]) == EXPECTED_CANONICAL_COLUMNS
    assert metadata["training_recording_count"] == 13
    assert metadata["training_window_count"] == 1185
    assert metadata["training_conditions"] == ["normal"]
    assert metadata["model_sha256"] == _file_sha256(
        DEPLOYMENT_DIR / "model.joblib"
    )
    assert metadata["model_file_sha256"] == metadata["model_sha256"]
    assert inference.verify_model_checksum() == metadata["model_sha256"]
    model = inference.load_model()
    assert model.n_estimators == 200
    assert model.max_depth == 5
    assert model.random_state == 42


def test_runtime_sources_import_no_research_modules() -> None:
    forbidden_roots = {
        "lenz_speed",
        "pandas",
        "matplotlib",
        "seaborn",
    }
    for filename in ("feature_extractor.py", "inference.py"):
        tree = ast.parse((DEPLOYMENT_DIR / filename).read_text(encoding="utf-8"))
        imported: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        assert imported.isdisjoint(forbidden_roots)

    code = (
        "import sys; "
        f"sys.path.insert(0, {str(DEPLOYMENT_DIR)!r}); "
        "import inference; "
        "bad=sorted(name for name in sys.modules "
        "if name=='lenz_speed' or name.startswith('lenz_speed.')); "
        "assert not bad, bad; "
        "print(inference.load_metadata()['model_version'])"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPOSITORY_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert completed.stdout.strip() == "subject3_speed_deployment_v1"


@pytest.mark.parametrize("fixture_name", _fixture_names())
def test_golden_feature_parity(fixture_name: str) -> None:
    expected = _load_json(FIXTURE_DIR / f"{fixture_name}_features.json")
    observed = feature_extractor.extract_feature_dict(_load_window(fixture_name))
    assert len(_load_window(fixture_name)) == 1000
    differences = {
        name: abs(observed[name] - expected["features"][name])
        for name in EXPECTED_FEATURES
    }
    assert max(differences.values()) == 0.0
    assert expected["max_research_vs_runtime_feature_abs_diff"] == 0.0
    assert "training-data parity fixture" in expected["note"].lower()


@pytest.mark.parametrize("fixture_name", _fixture_names())
def test_golden_prediction_parity(fixture_name: str) -> None:
    expected = _load_json(FIXTURE_DIR / f"{fixture_name}_prediction.json")
    observed = inference.predict_window_mph(_load_window(fixture_name))
    assert abs(observed - expected["prediction_mph"]) <= 1e-6
    assert expected["serialization_prediction_abs_diff"] <= 1e-6
    assert math.isfinite(observed)


def test_streaming_requires_full_window_then_predicts() -> None:
    estimator = inference.SpeedEstimator()
    samples = _load_window("mid_speed")
    for index, sample in enumerate(samples[:-1]):
        assert estimator.add_sample({**sample, "timestamp_sec": index / 200})
        assert not estimator.ready
    with pytest.raises(inference.InferenceError):
        estimator.predict_mph()
    assert estimator.add_sample({**samples[-1], "timestamp_sec": 999 / 200})
    assert estimator.ready
    assert math.isfinite(estimator.predict_mph())


def test_streaming_update_interval_is_500_samples() -> None:
    estimator = inference.SpeedEstimator()
    samples = _load_window("mid_speed")
    for index, sample in enumerate(samples):
        assert estimator.add_sample({**sample, "t_sec": index / 200})
    assert math.isfinite(estimator.predict_mph())
    for offset, sample in enumerate(samples[:499], start=1000):
        assert estimator.add_sample({**sample, "t_sec": offset / 200})
        assert not estimator.ready
    assert estimator.add_sample({**samples[499], "t_sec": 1499 / 200})
    assert estimator.ready
    assert math.isfinite(estimator.predict_mph())


def test_invalid_and_nonfinite_samples_are_rejected() -> None:
    estimator = inference.SpeedEstimator()
    sample = _load_window("low_speed")[0]
    malformed = dict(sample)
    malformed.pop("az_g")
    assert not estimator.add_sample(malformed)
    assert estimator.status()["state"] == "invalid_sample"
    nonfinite = dict(sample)
    nonfinite["az_g"] = np.nan
    assert not estimator.add_sample(nonfinite)
    assert estimator.status()["state"] == "invalid_sample"


def test_timestamp_reversal_resets() -> None:
    estimator = inference.SpeedEstimator()
    sample = _load_window("low_speed")[0]
    assert estimator.add_sample({**sample, "timestamp_sec": 1.0})
    assert estimator.add_sample({**sample, "timestamp_sec": 1.005})
    assert not estimator.add_sample({**sample, "timestamp_sec": 1.002})
    assert estimator.status()["state"] == "timestamp_reversal_reset"
    assert estimator.status()["buffered_samples"] == 0


def test_large_timestamp_gap_resets() -> None:
    estimator = inference.SpeedEstimator()
    sample = _load_window("low_speed")[0]
    assert estimator.add_sample({**sample, "timestamp_sec": 1.0})
    assert not estimator.add_sample({**sample, "timestamp_sec": 1.2})
    assert estimator.status()["state"] == "large_gap_reset"
    assert estimator.status()["buffered_samples"] == 0


def test_subject1_artifact_tree_unchanged() -> None:
    assert (
        _tree_sha256(SUBJECT1_DIRS, exclude_pycache=True)
        == EXPECTED_SUBJECT1_TREE_SHA256
    )


def test_raw_data_tree_unchanged() -> None:
    assert (
        _tree_sha256((RAW_DIR,), exclude_pycache=False)
        == EXPECTED_RAW_TREE_SHA256
    )
