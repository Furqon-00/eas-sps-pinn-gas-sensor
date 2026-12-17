"""Materi 1 — Operasi berbasis konvolusi: Savitzky-Golay, beda hingga, dan korelasi silang."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from src.dsp.spectral import fft, ifft


def odd_extend(x: np.ndarray, pad: int) -> np.ndarray:
    """Perluasan sinyal ganjil-simetris di kedua tepi: x[-k] = 2*x[0] - x[k]."""
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    if pad <= 0:
        return arr.copy()
    if n < 2:
        return np.pad(arr, (pad, pad), mode="edge")
    if pad >= n:
        raise ValueError(f"pad ({pad}) harus lebih kecil dari panjang sinyal ({n})")
    left = 2.0 * arr[0] - arr[pad:0:-1]
    right = 2.0 * arr[-1] - arr[-2 : -pad - 2 : -1]
    return np.concatenate([left, arr, right])


def convolve_1d(x: Sequence[float] | np.ndarray, h: Sequence[float] | np.ndarray, mode: str = "full") -> np.ndarray:
    """Konvolusi linear 1D mandiri (shift-and-add atau konvolusi FFT radix-2 untuk sinyal panjang)."""
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    h_arr = np.asarray(h, dtype=np.float64).ravel()
    n, m = len(x_arr), len(h_arr)
    if n == 0 or m == 0:
        raise ValueError("Masukan convolve_1d tidak boleh kosong")

    if n > 512 and m > 64:
        full_len = n + m - 1
        nfft = 1 << (full_len - 1).bit_length()
        X = fft(x_arr, nfft=nfft)
        H = fft(h_arr, nfft=nfft)
        y = np.real(ifft(X * H))[:full_len]
    else:
        y = np.zeros(n + m - 1, dtype=np.float64)
        for k in range(m):
            y[k : k + n] += h_arr[k] * x_arr

    if mode == "full":
        return y
    if mode == "same":
        if n >= m:
            s = (m - 1) // 2
            return y[s : s + n]
        s = (n - 1) // 2
        return y[s : s + m]
    if mode == "valid":
        if n >= m:
            return y[m - 1 : n]
        return y[n - 1 : m]
    raise ValueError(f"Mode konvolusi tidak dikenal: {mode!r}")


def savgol_coeffs(window_length: int, polyorder: int, deriv: int = 0, delta: float = 1.0) -> np.ndarray:
    """Hitung koefisien FIR Savitzky-Golay secara mandiri (Vandermonde least squares [7]).

    Mengembalikan koefisien dalam urutan konvolusi y[n] = sum_k h[k] * x[n - k].
    """
    if window_length < 1 or window_length % 2 == 0:
        raise ValueError("window_length harus bilangan bulat ganjil positif")
    if polyorder < 0 or polyorder >= window_length:
        raise ValueError("polyorder harus memenuhi 0 <= polyorder < window_length")
    if deriv < 0 or deriv > polyorder:
        raise ValueError("deriv harus memenuhi 0 <= deriv <= polyorder")
    if delta <= 0.0:
        raise ValueError("delta harus > 0")

    half = window_length // 2
    k = np.arange(-half, half + 1, dtype=np.float64)
    A = np.vander(k, N=polyorder + 1, increasing=True)
    ata = A.T @ A
    e_d = np.zeros(polyorder + 1, dtype=np.float64)
    e_d[deriv] = 1.0
    v = np.linalg.solve(ata, e_d)
    coeffs_dot = A @ v
    scale = math.factorial(deriv) / (delta ** deriv)
    return (coeffs_dot * scale)[::-1].copy()


def _fit_edge_polys_savgol(x: np.ndarray, window_length: int, polyorder: int, deriv: int, delta: float, out: np.ndarray) -> None:
    """Cocokkan polinomial lokal pada tepi kiri & kanan (mode='interp' ala Savitzky-Golay)."""
    half = window_length // 2
    n = len(x)
    # Tepi kiri: fit polinomial pada window_length titik pertama, evaluasi di idx 0..half-1
    t_win = np.arange(window_length, dtype=np.float64)
    coeffs_l = np.polyfit(t_win, x[:window_length], polyorder)
    p_l = np.poly1d(coeffs_l)
    for _ in range(deriv):
        p_l = np.polyder(p_l)
    out[:half] = p_l(np.arange(half, dtype=np.float64)) / (delta ** deriv)

    # Tepi kanan: fit polinomial pada window_length titik terakhir, evaluasi di half titik terakhir
    coeffs_r = np.polyfit(t_win, x[n - window_length :], polyorder)
    p_r = np.poly1d(coeffs_r)
    for _ in range(deriv):
        p_r = np.polyder(p_r)
    out[n - half :] = p_r(np.arange(window_length - half, window_length, dtype=np.float64)) / (delta ** deriv)


def savgol_filter(
    x: Sequence[float] | np.ndarray,
    window_length: int,
    polyorder: int,
    deriv: int = 0,
    delta: float = 1.0,
    mode: str = "interp",
) -> np.ndarray:
    """Filter Savitzky-Golay mandiri untuk penghalusan (deriv=0) maupun turunan (deriv>=1).

    Mendukung array 1D (N,) maupun 2D (N, C) sepanjang sumbu waktu 0.
    """
    arr = np.asarray(x, dtype=np.float64)
    is_1d = arr.ndim == 1
    if is_1d:
        arr = arr[:, None]
    n, n_ch = arr.shape
    if n == 0:
        return arr[:, 0].copy() if is_1d else arr.copy()
    if window_length > n:
        raise ValueError(f"window_length ({window_length}) melebihi panjang sinyal ({n})")

    h = savgol_coeffs(window_length, polyorder, deriv=deriv, delta=delta)
    half = window_length // 2
    out = np.empty_like(arr, dtype=np.float64)

    for c in range(n_ch):
        col = arr[:, c]
        if mode == "odd":
            ext = odd_extend(col, half)
            out[:, c] = convolve_1d(ext, h, mode="valid")
        elif mode == "interp":
            interior = convolve_1d(col, h, mode="valid")
            out[half : n - half, c] = interior
            if half > 0:
                _fit_edge_polys_savgol(col, window_length, polyorder, deriv, delta, out[:, c])
        else:
            raise ValueError(f"Mode tepi Savitzky-Golay tidak dikenal: {mode!r}")

    return out[:, 0] if is_1d else out


def savgol_derivative(
    x: Sequence[float] | np.ndarray,
    window_length: int,
    polyorder: int = 2,
    dt: float = 1.0,
    mode: str = "interp",
) -> np.ndarray:
    """Hitung turunan pertama dx/dt memakai filter Savitzky-Golay."""
    return savgol_filter(x, window_length=window_length, polyorder=polyorder, deriv=1, delta=dt, mode=mode)


def finite_difference(x: Sequence[float] | np.ndarray, dt: float = 1.0) -> np.ndarray:
    """Turunan beda hingga (beda pusat di interior, satu-sisi di tepi)."""
    arr = np.asarray(x, dtype=np.float64)
    is_1d = arr.ndim == 1
    if is_1d:
        arr = arr[:, None]
    n = arr.shape[0]
    out = np.empty_like(arr, dtype=np.float64)
    if n < 2:
        out[:] = 0.0
    else:
        out[0] = (arr[1] - arr[0]) / dt
        if n > 2:
            out[1:-1] = (arr[2:] - arr[:-2]) / (2.0 * dt)
        out[-1] = (arr[-1] - arr[-2]) / dt
    return out[:, 0] if is_1d else out


def cross_correlation(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    normalize: bool = True,
    demean: bool = True,
    max_lag: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Hitung korelasi silang r_xy[l] = sum_n x[n+l] * y[n] (beserta vektor lag sampel).

    Jika x = response dan y = reference, puncak pada l > 0 berarti `response`
    terlambat `l` sampel di belakang `reference`.
    """
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    if len(x_arr) == 0 or len(y_arr) == 0:
        raise ValueError("Masukan cross_correlation tidak boleh kosong")
    if len(x_arr) != len(y_arr) and max_lag is not None:
        raise ValueError("max_lag hanya didukung jika len(x) == len(y)")

    if demean:
        x_arr = x_arr - np.mean(x_arr)
        y_arr = y_arr - np.mean(y_arr)

    if max_lag is not None and max_lag < len(x_arr):
        n = len(x_arr)
        lags = np.arange(-max_lag, max_lag + 1, dtype=np.int64)
        vals = np.empty(len(lags), dtype=np.float64)
        for idx, l in enumerate(lags):
            if l >= 0:
                xs = x_arr[l:]
                ys = y_arr[: n - l]
            else:
                xs = x_arr[: n + l]
                ys = y_arr[-l:]
            if normalize:
                denom = float(np.linalg.norm(xs) * np.linalg.norm(ys))
                vals[idx] = float(np.dot(xs, ys) / denom) if denom > 0.0 else 0.0
            else:
                vals[idx] = float(np.dot(xs, ys))
        return lags, vals

    raw = convolve_1d(x_arr, y_arr[::-1], mode="full")
    lags = np.arange(-(len(y_arr) - 1), len(x_arr), dtype=np.int64)
    if normalize:
        denom = float(np.linalg.norm(x_arr) * np.linalg.norm(y_arr))
        r = raw / denom if denom > 0.0 else raw
    else:
        r = raw
    return lags, r


def estimate_lag(
    reference: Sequence[float] | np.ndarray,
    response: Sequence[float] | np.ndarray,
    fs: float = 1.0,
    max_lag_s: float = 200.0,
    demean: bool = True,
    nonnegative_only: bool = True,
) -> float:
    """Taksir waktu tunda (detik) dari puncak korelasi silang.

    Nilai positif berarti `response` tertinggal di belakang `reference`.
    """
    max_lag_samples = min(int(round(max_lag_s * fs)), len(reference) - 1)
    lags, r = cross_correlation(
        response,
        reference,
        normalize=True,
        demean=demean,
        max_lag=max_lag_samples,
    )
    if nonnegative_only:
        mask = lags >= 0
        lags = lags[mask]
        r = r[mask]
    best_idx = int(np.argmax(r))
    return float(lags[best_idx]) / fs
