"""Satu perintah untuk mereproduksi seluruh hasil Bagian 3 (P2: Masalah Balik & Grid)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.parts.part3_inverse import run_part3

if __name__ == "__main__":
    run_part3()
