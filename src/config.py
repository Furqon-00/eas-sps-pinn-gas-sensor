"""Konstanta bersama & kontrol reproduksibilitas untuk seluruh anggota tim.

Semua bagian (Bagian 1–4 dan Bonus) wajib mengimpor konstanta split waktu,
seed, dan parameter fisika dari modul ini agar tidak terjadi perbedaan definisi
maupun kebocoran data uji (test leakage).
"""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Path proyek & data
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"


def get_data_dir() -> Path:
    """Ambil direktori dataset UCI dari variabel lingkungan EAS_DATA."""
    env_path = os.environ.get("EAS_DATA")
    if env_path:
        return Path(env_path)
    return PROJECT_ROOT / "data"


# ---------------------------------------------------------------------------
# Seed & Reproduksibilitas (Bab 6)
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
# UCI 322: Campuran Gas Dinamis (Bagian 1, 2, 3)
# ---------------------------------------------------------------------------
UCI322_FS_RAW = 100.0        # Hz
UCI322_FS_STAGE1 = 10.0      # Hz (desimasi tahap 1: 100 -> 10 Hz)
UCI322_FS_FINAL = 1.0        # Hz (desimasi tahap 2: 10 -> 1 Hz)
UCI322_NUM_SENSORS = 16

# Kanal 2 (1-indexed: ch2 -> 0-indexed: 1) rusak pada berkas etilena-CO.
# Verifikasi indeks pasti melalui eas_data.py setelah kit starter terpasang.
UCI322_FAULTY_CHANNELS_1IDX = [2]

# Split waktu (detik) — WAJIB dipatuhi untuk mencegah kebocoran label uji:
#   [0, 1200)      : transien pemanasan awal (dibuang)
#   [1200, 19440)  : latih murni (80% pertama dari rentang latih 22.800 s)
#   [19440, 24000) : validasi (20% terakhir rentang latih: pemilihan lambda & early stopping)
#   [24000, akhir] : UJI MURNI (dilarang keras dipakai saat latih / tuning)
UCI322_WARMUP_END_S = 1200
UCI322_TRAIN_END_S = 24000
UCI322_VAL_FRACTION = 0.20
UCI322_VAL_START_S = int(
    UCI322_WARMUP_END_S + (1.0 - UCI322_VAL_FRACTION) * (UCI322_TRAIN_END_S - UCI322_WARMUP_END_S)
)  # 19440 s

# Model fisika chamber pencampur (Persamaan 2)
CHAMBER_FLOW_ML_PER_MIN = 300.0
CHAMBER_VOLUME_ML = 60.0
CHAMBER_TAU_C_S = CHAMBER_VOLUME_ML / (CHAMBER_FLOW_ML_PER_MIN / 60.0)  # 12.0 s

# Konfigurasi Bagian 3 (P2: Masalah balik)
PART3_LABEL_BLOCK_S = 200
PART3_LABEL_FRACTIONS = [1.0, 0.1, 0.03]
PART3_LAMBDAS = [0.0, 1e-3, 1e-2, 1e-1, 1.0]

# ---------------------------------------------------------------------------
# UCI 308: Modulasi Aliran Seperti Bernapas (Bagian 1.6 & 4)
# ---------------------------------------------------------------------------
UCI308_FS_RAW = 25.0         # Hz
UCI308_FS_PINN = 5.0         # Hz (Bagian 4.1)
UCI308_FB_APPROX_HZ = 0.075  # Frekuensi napas ~5 kali/menit
UCI308_LP_CUTOFF_HZ = 0.01   # Butterworth orde 3 lolos-rendah
UCI308_HP_CUTOFF_HZ = 0.07   # Butterworth orde 3 lolos-tinggi
UCI308_BUTTER_ORDER = 3

# ---------------------------------------------------------------------------
# UCI 270: Drift 36 Bulan (Bagian Bonus)
# ---------------------------------------------------------------------------
UCI270_EMA_ALPHAS = [0.001, 0.01, 0.1]
UCI270_TRAIN_BATCHES = [1, 2]
UCI270_TEST_BATCHES = [3, 4, 5, 6, 7, 8, 9, 10]
# Pemetaan kelas Vergara dkk. [5] (wajib diverifikasi terhadap berkas asli)
UCI270_CLASS_MAP = {
    1: "ethanol",
    2: "ethylene",
    3: "ammonia",
    4: "acetaldehyde",
    5: "acetone",
    6: "toluene",
}
