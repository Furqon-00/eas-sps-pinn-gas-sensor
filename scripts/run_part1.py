"""Satu perintah untuk mereproduksi seluruh hasil Bagian 1 (Prapemrosesan & Analisis Sinyal)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.parts.part1_preprocessing import run_part1

if __name__ == "__main__":
    run_part1()
