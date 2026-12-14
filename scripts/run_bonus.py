"""Satu perintah untuk mereproduksi seluruh hasil Bagian Bonus (Drift UCI 270)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.parts.bonus_drift import run_bonus

if __name__ == "__main__":
    run_bonus()
