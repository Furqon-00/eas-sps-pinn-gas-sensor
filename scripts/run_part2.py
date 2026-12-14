"""Satu perintah untuk mereproduksi seluruh hasil Bagian 2 (P1: Identifikasi Sistem)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.parts.part2_sysid import run_part2

if __name__ == "__main__":
    run_part2()
