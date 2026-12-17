"""Konstanta bersama, kontrol seed, dan definisi split anti-kebocoran data uji.

Seluruh modul (Bagian 1-4 dan Bonus) mengimpor konstanta dari sini agar
parameter fisika, laju cuplik, dan batas waktu latih/validasi/uji konsisten.
"""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Path proyek & direktori data
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def get_data_dir() -> Path:
    """Ambil direktori root dataset UCI dari EAS_DATA atau default `data/`."""
    env_path = os.environ.get("EAS_DATA")
    if env_path:
        return Path(env_path)
    return PROJECT_ROOT / "data"


DATA_DIR = get_data_dir()
CACHE_DIR = DATA_DIR / "cache"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"

# ---------------------------------------------------------------------------
# Seed & reproduksibilitas
# ---------------------------------------------------------------------------
SEED = 2026
SEEDS_PART3 = [2026, 2027, 2028]


def set_seed(seed: int = SEED) -> None:
    """Atur seed deterministik untuk Python, NumPy, dan PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# UCI 322: Gas Sensor Array Under Dynamic Gas Mixtures (Bagian 1, 2, 3)
# ---------------------------------------------------------------------------
UCI322_FS_RAW = 100.0
UCI322_FS_STAGE1 = 10.0
UCI322_FS_FINAL = 1.0
UCI322_NUM_SENSORS = 16
UCI322_FAULTY_CHANNELS_1IDX = [2]  # ch2 (0-indexed: 1) rusak pada ethylene_CO

# Split waktu (detik) — anti-kebocoran label uji:
#   [0, 1200)      : transien pemanasan awal (dibuang)
#   [1200, 19440)  : latih murni (80% pertama rentang latih 22.800 s)
#   [19440, 24000) : validasi (20% terakhir rentang latih)
#   [24000, akhir] : UJI MURNI (dilarang keras dipakai saat latih/tuning/early-stopping)
UCI322_WARMUP_END_S = 1200
UCI322_TRAIN_END_S = 24000
UCI322_VAL_FRACTION = 0.20
UCI322_VAL_START_S = int(
    UCI322_WARMUP_END_S + (1.0 - UCI322_VAL_FRACTION) * (UCI322_TRAIN_END_S - UCI322_WARMUP_END_S)
)  # 19440 s

GAS_SCALES = {
    "CO": 600.0,
    "CH4": 300.0,
    "C2H4": 20.0,
}

# Model fisika chamber pencampur (Persamaan 2)
CHAMBER_FLOW_ML_PER_MIN = 300.0
CHAMBER_VOLUME_ML = 60.0
CHAMBER_TAU_C_S = CHAMBER_VOLUME_ML / (CHAMBER_FLOW_ML_PER_MIN / 60.0)  # 12.0 s

# Konfigurasi Bagian 3 (P2: Masalah balik)
PART3_LABEL_BLOCK_S = 200
PART3_LABEL_FRACTIONS = [1.0, 0.1, 0.03]
PART3_LAMBDAS = [0.0, 1e-3, 1e-2, 1e-1, 1.0]

# ---------------------------------------------------------------------------
# UCI 308: Flow Modulation (Bagian 1.6 & 4)
# ---------------------------------------------------------------------------
UCI308_FS_RAW = 25.0
UCI308_FS_PINN = 5.0
UCI308_FB_APPROX_HZ = 0.075
UCI308_LP_CUTOFF_HZ = 0.01
UCI308_HP_CUTOFF_HZ = 0.07
UCI308_BUTTER_ORDER = 3
UCI308_DURATION_S = 300.0

# ---------------------------------------------------------------------------
# UCI 270: Gas Sensor Array Drift (Bagian Bonus)
# ---------------------------------------------------------------------------
UCI270_EMA_ALPHAS = [0.001, 0.01, 0.1]
UCI270_FS_HZ = 100.0
UCI270_TRAIN_BATCHES = [1, 2]
UCI270_TEST_BATCHES = [3, 4, 5, 6, 7, 8, 9, 10]
UCI270_CLASS_MAP = {
    1: "ethanol",
    2: "ethylene",
    3: "ammonia",
    4: "acetaldehyde",
    5: "acetone",
    6: "toluene",
}
