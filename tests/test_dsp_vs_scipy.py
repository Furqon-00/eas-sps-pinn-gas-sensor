"""Verifikasi implementasi DSP mandiri (`src/dsp/`) terhadap `scipy.signal`."""

from __future__ import annotations

import numpy as np
from scipy import signal

from src.dsp.convolution import estimate_lag, savgol_derivative
from src.dsp.filters import (
    decimate_two_stage,
    design_butterworth,
    design_fir_lowpass,
    freq_response,
    zero_phase_filtfilt,
)
from src.dsp.spectral import cumulative_power_freq, dft_spectrum, welch_psd


def test_savgol_derivative_matches_scipy() -> None:
    rng = np.random.default_rng(2026)
    t = np.linspace(0.0, 200.0, 201)
    x = np.sin(0.08 * t) + 0.3 * np.cos(0.03 * t) + 0.01 * rng.normal(size=len(t))

    for w in (11, 21):
        ours = savgol_derivative(x, window_length=w, polyorder=2, dt=1.0, mode="interp")
        ref = signal.savgol_filter(x, window_length=w, polyorder=2, deriv=1, delta=1.0, mode="interp")
        max_err = float(np.max(np.abs(ours - ref)))
        assert max_err < 1e-10, f"Galat maks SavGol w={w} terlalu besar: {max_err}"


def test_welch_psd_matches_scipy() -> None:
    rng = np.random.default_rng(2026)
    fs = 100.0
    t = np.arange(0, 12000) / fs
    x = 2.0 * np.sin(2.0 * np.pi * 0.04 * t) + 0.2 * np.sin(2.0 * np.pi * 40.0 * t) + 0.05 * rng.normal(size=len(t))

    f_ours, p_ours = welch_psd(x, fs=fs, nperseg=2048, noverlap=1024, window_name="hann")
    f_ref, p_ref = signal.welch(x, fs=fs, nperseg=2048, noverlap=1024, window="hann", detrend="constant")
    assert np.allclose(f_ours, f_ref, atol=1e-12)
    rel_err = float(np.max(np.abs(p_ours - p_ref) / np.maximum(p_ref, 1e-15)))
    assert rel_err < 1e-9, f"Galat relatif Welch PSD terlalu besar: {rel_err}"

    f99 = cumulative_power_freq(f_ours, p_ours, threshold=0.99)
    assert 0.01 < f99 < 45.0


def test_fir_lowpass_and_decimate_matches_scipy() -> None:
    b_ours = design_fir_lowpass(numtaps=151, cutoff_hz=3.0, fs=100.0, window_name="blackman")
    b_ref = signal.firwin(151, 3.0, fs=100.0, window="blackman")
    assert np.max(np.abs(b_ours - b_ref)) < 1e-12

    freqs, h_resp = freq_response(b_ours, n=2048, fs=100.0)
    mag_db = 20.0 * np.log10(np.maximum(np.abs(h_resp), 1e-12))
    stop_att_db = float(np.max(mag_db[freqs >= 5.0]))
    assert stop_att_db < -70.0, f"Redaman stopband stage 1 kurang: {stop_att_db:.2f} dB"

    # Uji desimasi 100 -> 1 Hz pada sinyal lambat + interferensi 40 Hz
    fs = 100.0
    t = np.arange(0, 60000) / fs
    slow = np.sin(2.0 * np.pi * 0.02 * t) + 0.5 * np.cos(2.0 * np.pi * 0.01 * t)
    x = slow + 0.8 * np.sin(2.0 * np.pi * 40.0 * t)
    y_ours = decimate_two_stage(x, fs_in=100.0)
    # Bandingkan terhadap sinyal lambat sejati di interior (bebas transien tepi)
    err_vs_slow = float(np.max(np.abs(y_ours[50:-50] - slow[::100][50:-50])))
    assert err_vs_slow < 1e-3, f"Sisa aliasing/distorsi desimasi terlalu besar: {err_vs_slow}"

    # Bandingkan terhadap scipy.signal.decimate dua tahap
    y10_ref = signal.decimate(x, 10, n=150, ftype="fir", zero_phase=True)
    y1_ref = signal.decimate(y10_ref, 10, n=150, ftype="fir", zero_phase=True)
    diff_scipy = float(np.max(np.abs(y_ours[50:-50] - y1_ref[50:-50])))
    assert diff_scipy < 1e-2, f"Beda desimasi terhadap scipy terlalu besar: {diff_scipy}"


def test_butterworth_filtfilt_matches_scipy() -> None:
    rng = np.random.default_rng(2026)
    fs = 25.0
    t = np.arange(0, 7500) / fs
    x = (1.0 - np.exp(-t / 40.0)) + 0.15 * np.sin(2.0 * np.pi * 0.075 * t) + 0.01 * rng.normal(size=len(t))

    for btype, fc in (("low", 0.01), ("high", 0.07)):
        b_ours, a_ours = design_butterworth(order=3, cutoff_hz=fc, fs=fs, btype=btype)
        b_ref, a_ref = signal.butter(3, fc, btype=btype, fs=fs)
        assert np.max(np.abs(b_ours - b_ref)) < 1e-11
        assert np.max(np.abs(a_ours - a_ref)) < 1e-11

        y_ours = zero_phase_filtfilt(b_ours, a_ours, x)
        y_ref = signal.filtfilt(b_ref, a_ref, x)
        max_err = float(np.max(np.abs(y_ours - y_ref)))
        assert max_err < 1e-7, f"Galat maks filtfilt {btype} ({fc} Hz): {max_err}"


def test_cross_correlation_and_dft_spectrum() -> None:
    fs = 1.0
    t = np.arange(0, 1000, dtype=np.float64)
    ref = ((t >= 200) & (t < 400)).astype(np.float64)
    lag_true = 14.0
    resp = np.interp(t - lag_true, t, ref, left=0.0, right=0.0)
    lag_est = estimate_lag(ref, resp, fs=fs, max_lag_s=100.0)
    assert abs(lag_est - lag_true) <= 1.0

    # Uji puncak DFT
    t2 = np.arange(0, 3250) / 25.0
    sig = np.sin(2.0 * np.pi * 0.075 * t2) + 0.3 * np.sin(2.0 * np.pi * 0.15 * t2)
    freqs, mag, _ = dft_spectrum(sig, fs=25.0, window_name="hann", nfft=16384, detrend="linear")
    f_peak = float(freqs[np.argmax(mag)])
    assert abs(f_peak - 0.075) < 0.002
