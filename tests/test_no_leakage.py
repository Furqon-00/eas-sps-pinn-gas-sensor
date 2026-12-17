"""Pengujian kepatuhan anti-kebocoran data uji, seed, dan batas split waktu."""

from __future__ import annotations

import json

from src.config import (
    PART3_LABEL_BLOCK_S,
    RESULTS_DIR,
    SEED,
    SEEDS_PART3,
    UCI270_TEST_BATCHES,
    UCI270_TRAIN_BATCHES,
    UCI322_TRAIN_END_S,
    UCI322_VAL_START_S,
    UCI322_WARMUP_END_S,
)


def test_seed_and_split_constants() -> None:
    assert SEED == 2026
    assert SEEDS_PART3 == [2026, 2027, 2028]
    assert UCI322_WARMUP_END_S == 1200
    assert UCI322_VAL_START_S == 19440
    assert UCI322_TRAIN_END_S == 24000
    assert UCI270_TRAIN_BATCHES == [1, 2]
    assert UCI270_TEST_BATCHES == [3, 4, 5, 6, 7, 8, 9, 10]


def test_part3_no_test_leakage_in_blocks_and_residual() -> None:
    path = RESULTS_DIR / "part3_results.json"
    assert path.exists()
    data = json.loads(path.read_text(encoding="utf-8"))
    n_pure_train = UCI322_VAL_START_S - UCI322_WARMUP_END_S  # 18240
    max_block_id = (n_pure_train // PART3_LABEL_BLOCK_S) - 1  # 90

    for key, entry in data.items():
        if key == "physics_only":
            continue
        assert entry.get("residual_evaluated_on_test") is False
        for seed_str, blocks in entry.get("block_indices", {}).items():
            assert int(seed_str) in SEEDS_PART3
            assert all(0 <= b <= max_block_id for b in blocks)
