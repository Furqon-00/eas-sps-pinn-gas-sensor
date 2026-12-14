"""Materi 3 — Perancangan & implementasi filter digital FIR/IIR.

Penanggung jawab utama: Orang A (FIR anti-aliasing & desimasi) & Orang C (Butterworth & filtfilt)
Dipakai oleh: Bagian 1.3, Bagian 1.6, Bagian 4.1.

TODO implementasi mandiri (atau bungkus dari enose_sps):
- perancangan FIR lolos-rendah metode jendela (design_fir_lowpass)
- respons frekuensi magnitudo/fasa (freq_response)
- desimasi dua tahap 100 -> 10 -> 1 Hz dengan anti-aliasing (decimate_two_stage)
- perancangan filter Butterworth IIR (design_butterworth)
- penerapan filter IIR kausal & fasa nol / Gustafsson filtfilt (iir_filter, zero_phase_filtfilt)
"""

from __future__ import annotations

import numpy as np


def design_fir_lowpass(numtaps: int, cutoff_hz: float, fs: float, window: str = "hamming") -> np.ndarray:
    """Rancang koefisien filter FIR lolos-rendah dengan metode jendela."""
    raise NotImplementedError("TODO (Orang A): implementasi desain FIR metode jendela.")


def decimate_two_stage(x: np.ndarray, fs_in: float = 100.0) -> np.ndarray:
    """Lakukan desimasi dua tahap 100 -> 10 -> 1 Hz dengan filter anti-aliasing."""
    raise NotImplementedError("TODO (Orang A): implementasi desimasi 2 tahap 100->10->1 Hz.")


def design_butterworth(order: int, cutoff_hz: float, fs: float, btype: str = "low") -> tuple[np.ndarray, np.ndarray]:
    """Rancang koefisien (b, a) filter Butterworth digital (transformasi bilinear)."""
    raise NotImplementedError("TODO (Orang C): implementasi desain Butterworth orde N.")


def zero_phase_filtfilt(b: np.ndarray, a: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Terapkan filter fasa nol (forward-backward filtering ala Gustafsson [8])."""
    raise NotImplementedError("TODO (Orang C): implementasi filtfilt fasa nol.")
