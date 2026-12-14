"""Materi 1 — Operasi berbasis konvolusi.

Penanggung jawab utama: Orang A (Ahli Sinyal)
Dipakai oleh: Bagian 1.4, Bagian 1.5, Bagian 3 (turunan y_dot & tunda efektif).

TODO implementasi mandiri (atau bungkus dari enose_sps):
- konvolusi 1D (convolve_1d)
- koefisien & filter penghalusan / turunan Savitzky-Golay (savgol_coeffs, savgol_filter)
- korelasi silang & estimasi waktu tunda (cross_correlation, estimate_lag)
"""

from __future__ import annotations

import numpy as np


def savgol_coeffs(window_length: int, polyorder: int, deriv: int = 0, delta: float = 1.0) -> np.ndarray:
    """Hitung koefisien filter Savitzky-Golay secara mandiri (least squares polinomial)."""
    raise NotImplementedError("TODO (Orang A): implementasi koefisien Savitzky-Golay [7].")


def savgol_derivative(x: np.ndarray, window_length: int, polyorder: int, dt: float = 1.0) -> np.ndarray:
    """Hitung turunan pertama dx/dt memakai filter Savitzky-Golay."""
    raise NotImplementedError("TODO (Orang A): implementasi turunan Savitzky-Golay.")


def cross_correlation(x: np.ndarray, y: np.ndarray, normalize: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Hitung korelasi silang antara sinyal x dan y beserta vektor lag (sampel)."""
    raise NotImplementedError("TODO (Orang A): implementasi korelasi silang.")


def estimate_lag(reference: np.ndarray, response: np.ndarray, fs: float = 1.0) -> float:
    """Taksir waktu tunda (detik) dari puncak korelasi silang."""
    raise NotImplementedError("TODO (Orang A): estimasi waktu tunda dari puncak xcorr.")
