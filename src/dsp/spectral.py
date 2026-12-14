"""Materi 2 — Analisis spektrum (DFT / PSD Welch).

Penanggung jawab utama: Orang A (UCI 322 PSD) & Orang C (UCI 308 spektrum f_b)
Dipakai oleh: Bagian 1.2, Bagian 1.6, Bagian 4.5 (validasi frekuensi).

TODO implementasi mandiri (atau bungkus dari enose_sps):
- jendela (hann_window, hamming_window, blackman_window)
- DFT / FFT (dft_spectrum)
- PSD Welch (welch_psd)
- estimasi frekuensi daya kumulatif (mis. 99% daya) & deteksi harmonik f_b
"""

from __future__ import annotations

import numpy as np


def hann_window(n: int) -> np.ndarray:
    """Bangkitkan jendela Hann sepanjang n sampel."""
    raise NotImplementedError("TODO (Orang A/C): implementasi jendela Hann.")


def welch_psd(
    x: np.ndarray,
    fs: float,
    nperseg: int = 1024,
    noverlap: int | None = None,
    window: str = "hann",
) -> tuple[np.ndarray, np.ndarray]:
    """Hitung Power Spectral Density (PSD) dengan metode Welch secara mandiri."""
    raise NotImplementedError("TODO (Orang A): implementasi PSD Welch.")


def cumulative_power_freq(freqs: np.ndarray, psd: np.ndarray, threshold: float = 0.99) -> float:
    """Tentukan frekuensi di bawahnya `threshold` (mis. 99%) total daya sinyal berada."""
    raise NotImplementedError("TODO (Orang A): hitung frekuensi batas daya kumulatif.")


def estimate_breathing_harmonics(
    x: np.ndarray,
    fs: float,
    n_harmonics: int = 3,
) -> dict[str, object]:
    """Taksir frekuensi napas f_b (~0,075 Hz) dan harmoniknya dari DFT UCI 308."""
    raise NotImplementedError("TODO (Orang C): estimasi f_b dan harmonik dengan DFT.")
