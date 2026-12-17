"""Skrip reproduksi menyeluruh Bagian 1 -> 2 -> 3 -> 4 (+ opsional --include-bonus)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import RESULTS_DIR
from src.parts.bonus_drift import run_bonus
from src.parts.part1_preprocessing import run_part1
from src.parts.part2_sysid import run_part2
from src.parts.part3_inverse import run_part3
from src.parts.part4_continuous_pinn import run_part4

REQUIRED_JSON_FILES = [
    "part1_metrics.json",
    "part2_metrics.json",
    "part3_results.json",
    "part4_results.json",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduksi end-to-end seluruh bagian EAS SPS.")
    parser.add_argument("--include-bonus", action="store_true", help="Jalankan juga Bagian Bonus (UCI 270).")
    args = parser.parse_args()

    print("[1/4] Menjalankan Bagian 1 (Prapemrosesan & Analisis Sinyal)...", flush=True)
    run_part1()
    print("[2/4] Menjalankan Bagian 2 (P1: Identifikasi Sistem)...", flush=True)
    run_part2()
    print("[3/4] Menjalankan Bagian 3 (P2: Masalah Balik)...", flush=True)
    run_part3()
    print("[4/4] Menjalankan Bagian 4 (P3: PINN Waktu-Kontinu)...", flush=True)
    run_part4()

    if args.include_bonus:
        print("[Bonus] Menjalankan Bagian Bonus (Drift UCI 270)...", flush=True)
        run_bonus()

    missing = [name for name in REQUIRED_JSON_FILES if not (RESULTS_DIR / name).exists()]
    if missing:
        raise FileNotFoundError(f"Berkas JSON wajib belum terbentuk di {RESULTS_DIR}: {missing}")
    print("SELESAI: Semua bagian berhasil dijalankan dan seluruh berkas JSON wajib tersedia.", flush=True)


if __name__ == "__main__":
    main()
