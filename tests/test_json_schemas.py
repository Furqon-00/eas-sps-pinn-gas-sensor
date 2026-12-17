"""Validasi skema berkas hasil JSON terhadap Lampiran A outline EAS SPS."""

from __future__ import annotations

import json
import math
from pathlib import Path

from src.config import RESULTS_DIR, SEEDS_PART3, UCI270_CLASS_MAP


def _load_json(filename: str) -> dict:
    path: Path = RESULTS_DIR / filename
    assert path.exists(), f"{filename} belum dihasilkan di {RESULTS_DIR}."
    return json.loads(path.read_text(encoding="utf-8"))


def _all_finite(vals: list[float]) -> bool:
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals)


def test_part1_metrics_schema() -> None:
    data = _load_json("part1_metrics.json")
    required = {
        "uci322_co",
        "uci322_methane",
        "part1_2_welch_100hz",
        "part1_3_antialiasing",
        "part1_4_derivative",
        "part1_5_step_response",
        "part1_6_uci308",
    }
    assert required.issubset(data.keys())
    assert data["uci322_co"]["n_rows"] == 4208261
    assert data["uci322_co"]["dt_stats"]["dt_zero"] == 122672
    assert data["uci322_co"]["bad_channels_1idx"] == [2]
    assert data["part1_2_welch_100hz"]["max_rel_err_vs_scipy"] < 1e-8
    assert data["part1_3_antialiasing"]["stage1_attenuation_at_5hz_db"] < -70.0
    assert data["part1_4_derivative"]["savgol_w21_max_abs_err_vs_scipy"] < 1e-10
    assert data["part1_6_uci308"]["butterworth_filtfilt_max_abs_err_vs_scipy"] < 1e-6


def test_part2_metrics_schema() -> None:
    data = _load_json("part2_metrics.json")
    required_keys = {"channels", "r2_train", "r2_test", "tau_up", "tau_down", "beta", "ablation"}
    assert required_keys.issubset(data.keys())

    n = len(data["channels"])
    assert n == 15
    for key in ("r2_train", "r2_test", "tau_up", "tau_down", "beta"):
        assert len(data[key]) == n
        assert _all_finite(data[key]), f"Ada nilai non-finit pada {key}"

    ablation = data["ablation"]
    assert {"symmetric", "no_chamber", "W"}.issubset(ablation.keys())


def test_part3_results_schema() -> None:
    data = _load_json("part3_results.json")
    assert "physics_only" in data
    for field in ("rmse_ppm", "r2", "lag_s"):
        assert field in data["physics_only"] and len(data["physics_only"][field]) == 2
        assert _all_finite(data["physics_only"][field])

    grid_entries = {k: v for k, v in data.items() if k != "physics_only"}
    assert len(grid_entries) == 15

    for key, entry in grid_entries.items():
        for field in ("rmse_ppm", "r2", "lag_s"):
            assert field in entry and len(entry[field]) == 2
            assert _all_finite(entry[field]), f"Nilai non-finit pada {key}.{field}"
        assert entry.get("seeds") == SEEDS_PART3


def test_part4_results_schema() -> None:
    data = _load_json("part4_results.json")
    assert len(data) >= 3

    for sample_label, entry in data.items():
        assert {"tau", "K", "fb", "ratio_measured", "ratio_theory"}.issubset(entry.keys())
        assert math.isfinite(entry["fb"])
        for k in ("tau", "K", "ratio_measured", "ratio_theory"):
            assert len(entry[k]) == 16, f"{sample_label}.{k} harus 16 sensor"
            assert _all_finite(entry[k]), f"Nilai non-finit pada {sample_label}.{k}"


def test_bonus_metrics_schema() -> None:
    data = _load_json("bonus_metrics.json")
    assert {"metadata_verification", "bonus_b1_ema", "bonus_b2_b3_gas_summary"}.issubset(data.keys())
    assert data["metadata_verification"]["total_samples"] == 13910
    assert set(UCI270_CLASS_MAP.values()).issubset(data["bonus_b2_b3_gas_summary"].keys())
