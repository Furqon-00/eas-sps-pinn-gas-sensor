"""Validasi skema berkas hasil JSON terhadap Lampiran A outline EAS SPS."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.config import RESULTS_DIR, SEEDS_PART3


def _load_json_or_skip(filename: str) -> dict:
    path: Path = RESULTS_DIR / filename
    if not path.exists():
        pytest.skip(f"{filename} belum dihasilkan di {RESULTS_DIR}.")
    return json.loads(path.read_text(encoding="utf-8"))


def test_part1_metrics_exists_and_nonempty() -> None:
    data = _load_json_or_skip("part1_metrics.json")
    assert isinstance(data, dict) and len(data) > 0


def test_part2_metrics_schema() -> None:
    """Lampiran A:
    {"channels": [...], "r2_train": [...], "r2_test": [...],
     "tau_up": [...], "tau_down": [...], "beta": [...],
     "ablation": {"symmetric": {...}, "no_chamber": {...}, "W": {...}}}
    """
    data = _load_json_or_skip("part2_metrics.json")
    required_keys = {"channels", "r2_train", "r2_test", "tau_up", "tau_down", "beta", "ablation"}
    assert required_keys.issubset(data.keys())

    n = len(data["channels"])
    assert n > 0
    for key in ("r2_train", "r2_test", "tau_up", "tau_down", "beta"):
        assert len(data[key]) == n, f"Panjang {key} tidak cocok dengan jumlah kanal ({n})."

    ablation = data["ablation"]
    assert {"symmetric", "no_chamber", "W"}.issubset(ablation.keys())


def test_part3_results_schema() -> None:
    """Lampiran A:
    {"<frac>_<lambda>": {"rmse_ppm": [CO, C2H4], "r2": [CO, C2H4],
     "lag_s": [CO, C2H4], "seeds": [2026, 2027, 2028]}, "physics_only": {...}}
    """
    data = _load_json_or_skip("part3_results.json")
    assert "physics_only" in data

    grid_entries = {k: v for k, v in data.items() if k != "physics_only"}
    assert len(grid_entries) == 15, f"Harusnya ada 3 fraksi x 5 lambda = 15 entri, ditemukan {len(grid_entries)}."

    for key, entry in grid_entries.items():
        for field in ("rmse_ppm", "r2", "lag_s"):
            assert field in entry and len(entry[field]) == 2, f"Entri {key} kekurangan/salah panjang {field}."
        assert entry.get("seeds") == SEEDS_PART3, f"Seeds pada {key} harus {SEEDS_PART3}."


def test_part4_results_schema() -> None:
    """Lampiran A:
    {"<sample_label>": {"tau": [...16], "K": [...16], "fb": 0.075,
     "ratio_measured": [...], "ratio_theory": [...]}}
    """
    data = _load_json_or_skip("part4_results.json")
    assert len(data) >= 3, "Bagian 4.6 mewajibkan minimal 3 sampel berbeda kelas."

    for sample_label, entry in data.items():
        assert {"tau", "K", "fb", "ratio_measured", "ratio_theory"}.issubset(entry.keys())
        assert len(entry["tau"]) == 16, f"tau pada {sample_label} harus berisi 16 sensor."
        assert len(entry["K"]) == 16, f"K pada {sample_label} harus berisi 16 sensor."
        assert len(entry["ratio_measured"]) == len(entry["ratio_theory"]) == 16
