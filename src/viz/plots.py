"""Helper visualisasi konsisten beresolusi tinggi untuk seluruh figur EAS."""

from __future__ import annotations

import os
from pathlib import Path

from src.config import PROJECT_ROOT

_mpl_dir = PROJECT_ROOT / ".mplconfig"
_mpl_dir.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_mpl_dir))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def setup_style() -> None:
    """Atur gaya grafik yang bersih dan terbaca untuk laporan IEEE dua kolom."""
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def save_figure(fig: plt.Figure, path: Path) -> Path:
    """Simpan figur ke `path` lalu tutup untuk membebaskan memori."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return path
