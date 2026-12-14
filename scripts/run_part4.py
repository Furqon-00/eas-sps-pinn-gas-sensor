"""Satu perintah untuk mereproduksi seluruh hasil Bagian 4 (P3: PINN Waktu-Kontinu UCI 308)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.parts.part4_continuous_pinn import run_part4

if __name__ == "__main__":
    run_part4()
