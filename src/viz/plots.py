"""Pengaturan gaya Matplotlib konsisten untuk laporan IEEE dua kolom.

Ukuran acuan IEEE:
- 1 kolom : lebar ~3.5 inci
- 2 kolom : lebar ~7.16 inci
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

IEEE_SINGLE_COL_IN = 3.5
IEEE_DOUBLE_COL_IN = 7.16


def apply_ieee_style() -> None:
    """Terapkan rcParams yang bersih, terbaca, dan siap cetak untuk format IEEE."""
    plt.rcParams.update(
        {
            "font.size": 8.5,
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.5,
            "lines.linewidth": 1.2,
            "axes.grid": True,
            "grid.alpha": 0.3,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def save_figure(fig: plt.Figure, output_path: Path) -> None:
    """Simpan figur ke PNG (300 dpi) dan PDF vektor untuk laporan LaTeX/Word."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)
