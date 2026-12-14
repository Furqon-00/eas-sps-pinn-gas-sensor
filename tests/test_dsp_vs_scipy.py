"""Verifikasi implementasi DSP mandiri (src/dsp/) terhadap scipy.signal.

Sesuai Bab 6 & Bagian 1.3:
SciPy hanya boleh digunakan sebagai pembanding/verifikasi, dan galat maksimum
antara implementasi mandiri dan SciPy wajib dilaporkan.
"""

from __future__ import annotations

import pytest


@pytest.mark.skip(reason="Aktifkan setelah Orang A mengimplementasikan src/dsp/convolution.py")
def test_savgol_derivative_matches_scipy() -> None:
    """Bandingkan turunan Savitzky-Golay mandiri vs scipy.signal.savgol_filter."""
    raise NotImplementedError


@pytest.mark.skip(reason="Aktifkan setelah Orang A mengimplementasikan src/dsp/spectral.py")
def test_welch_psd_matches_scipy() -> None:
    """Bandingkan PSD Welch mandiri vs scipy.signal.welch."""
    raise NotImplementedError


@pytest.mark.skip(reason="Aktifkan setelah Orang A mengimplementasikan src/dsp/filters.py")
def test_decimate_two_stage_matches_scipy() -> None:
    """Bandingkan desimasi 100->10->1 Hz mandiri vs scipy.signal.decimate (galat maksimum)."""
    raise NotImplementedError


@pytest.mark.skip(reason="Aktifkan setelah Orang C mengimplementasikan src/dsp/filters.py")
def test_butterworth_filtfilt_matches_scipy() -> None:
    """Bandingkan Butterworth orde 3 + filtfilt fasa nol mandiri vs scipy.signal.butter & filtfilt."""
    raise NotImplementedError
