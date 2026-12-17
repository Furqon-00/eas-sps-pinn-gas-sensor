"""Materi 2 — Analisis spektrum mandiri: jendela, DFT/FFT radix-2, Welch PSD, dan harmonik UCI 308."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def window(name: str, n: int, periodic: bool = False) -> np.ndarray:
    """Bangkitkan jendela analisis: rect, hann, hamming, atau blackman.

    Parameter `periodic=True` memakai pembagi N (untuk analisis spektrum/Welch),
    sedangkan `periodic=False` menghasilkan jendela simetris dengan pembagi N-1
    (untuk desain filter FIR metode jendela).
    """
    if n < 1:
        raise ValueError("Panjang jendela n harus >= 1")
    key = name.strip().lower()
    if key in ("rect", "rectangular", "boxcar", "none"):
        return np.ones(n, dtype=np.float64)
    if n == 1:
        return np.ones(1, dtype=np.float64)

    idx = np.arange(n, dtype=np.float64)
    denom = float(n) if periodic else float(n - 1)
    if key in ("hann", "hanning"):
        return 0.5 - 0.5 * np.cos(2.0 * np.pi * idx / denom)
    if key == "hamming":
        return 0.54 - 0.46 * np.cos(2.0 * np.pi * idx / denom)
    if key == "blackman":
        return (
            0.42
            - 0.5 * np.cos(2.0 * np.pi * idx / denom)
            + 0.08 * np.cos(4.0 * np.pi * idx / denom)
        )
    raise ValueError(f"Nama jendela tidak dikenal: {name!r}")


def hann_window(n: int, periodic: bool = True) -> np.ndarray:
    """Bangkitkan jendela Hann sepanjang `n` sampel."""
    return window("hann", n, periodic=periodic)


def dft(x: Sequence[complex] | np.ndarray) -> np.ndarray:
    """Discrete Fourier Transform langsung O(N^2) dari definisi."""
    x_arr = np.asarray(x, dtype=np.complex128).ravel()
    n = len(x_arr)
    if n == 0:
        return np.array([], dtype=np.complex128)
    idx = np.arange(n, dtype=np.int64)
    kn = (idx[:, None] * idx[None, :]) % n
    angle = -2.0 * np.pi * kn / n
    mat = np.cos(angle) + 1j * np.sin(angle)
    return mat @ x_arr


def _fft_radix2_inplace(a: np.ndarray, inverse: bool = False) -> np.ndarray:
    n = len(a)
    if n <= 1:
        return a
    bits = (n - 1).bit_length()
    idx = np.arange(n, dtype=np.int64)
    rev = np.zeros(n, dtype=np.int64)
    for b in range(bits):
        rev = (rev << 1) | ((idx >> b) & 1)
    a[:] = a[rev]

    sign = 1.0 if inverse else -1.0
    size = 2
    while size <= n:
        half = size // 2
        angle_step = sign * 2.0 * np.pi / size
        k = np.arange(half, dtype=np.float64)
        twiddle = np.cos(angle_step * k) + 1j * np.sin(angle_step * k)
        view = a.reshape(-1, size)
        top = view[:, :half].copy()
        bot = view[:, half:] * twiddle[None, :]
        view[:, :half] = top + bot
        view[:, half:] = top - bot
        size *= 2

    if inverse:
        a /= n
    return a


def fft(x: Sequence[complex] | np.ndarray, nfft: int | None = None) -> np.ndarray:
    """Cooley-Tukey radix-2 FFT iteratif (zero-pad ke pangkat 2)."""
    x_arr = np.asarray(x, dtype=np.complex128).ravel()
    if len(x_arr) == 0:
        return np.array([], dtype=np.complex128)
    n = _next_pow2(len(x_arr)) if nfft is None else _next_pow2(int(nfft))
    if n < 1:
        raise ValueError("nfft harus >= 1")
    buf = np.zeros(n, dtype=np.complex128)
    m = min(len(x_arr), n)
    buf[:m] = x_arr[:m]
    return _fft_radix2_inplace(buf, inverse=False)


def ifft(spec: Sequence[complex] | np.ndarray) -> np.ndarray:
    """Inverse FFT radix-2 (atau IDFT langsung bila panjang bukan pangkat 2)."""
    arr = np.asarray(spec, dtype=np.complex128).ravel()
    n = len(arr)
    if n == 0:
        return np.array([], dtype=np.complex128)
    if (n & (n - 1)) == 0:
        return _fft_radix2_inplace(arr.copy(), inverse=True)
    idx = np.arange(n, dtype=np.int64)
    kn = (idx[:, None] * idx[None, :]) % n
    angle = 2.0 * np.pi * kn / n
    return ((np.cos(angle) + 1j * np.sin(angle)) @ arr) / n


def _spectrum_exact(seg: np.ndarray, nfft: int) -> np.ndarray:
    if (nfft & (nfft - 1)) == 0:
        return fft(seg, nfft=nfft)
    buf = np.zeros(nfft, dtype=np.complex128)
    m = min(len(seg), nfft)
    buf[:m] = seg[:m]
    return dft(buf)


def _detrend_linear(x: np.ndarray) -> np.ndarray:
    n = len(x)
    if n <= 1:
        return x - np.mean(x)
    t = np.arange(n, dtype=np.float64)
    t_mean = 0.5 * (n - 1)
    dt = t - t_mean
    slope = float(np.dot(dt, x - np.mean(x)) / np.dot(dt, dt))
    intercept = float(np.mean(x)) - slope * t_mean
    return x - (slope * t + intercept)


def dft_spectrum(
    x: Sequence[float] | np.ndarray,
    fs: float = 1.0,
    window_name: str = "hann",
    nfft: int | None = None,
    detrend: str = "linear",
    periodic: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hitung spektrum magnitudo satu-sisi |X(f)| dengan jendela & zero-padding."""
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    n = len(x_arr)
    if n == 0:
        raise ValueError("Sinyal masukan dft_spectrum tidak boleh kosong")
    if detrend == "linear":
        xd = _detrend_linear(x_arr)
    elif detrend == "constant":
        xd = x_arr - np.mean(x_arr)
    elif detrend == "none":
        xd = x_arr
    else:
        raise ValueError(f"Mode detrend tidak dikenal: {detrend!r}")

    w = window(window_name, n, periodic=periodic)
    xw = xd * w
    nf = _next_pow2(n) if nfft is None else _next_pow2(int(nfft))
    spec = fft(xw, nfft=nf)
    k_max = nf // 2 + 1
    freqs = np.arange(k_max, dtype=np.float64) * (fs / nf)
    mag = np.abs(spec[:k_max])
    return freqs, mag, spec[:k_max]


def welch_psd(
    x: Sequence[float] | np.ndarray,
    fs: float = 1.0,
    nperseg: int = 1024,
    noverlap: int | None = None,
    window_name: str = "hann",
    detrend: str = "constant",
) -> tuple[np.ndarray, np.ndarray]:
    """Hitung Power Spectral Density (PSD) dengan metode Welch secara mandiri."""
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    n = len(x_arr)
    if n == 0:
        raise ValueError("Sinyal masukan welch_psd tidak boleh kosong")

    seg_len = min(int(nperseg), n)
    ov = seg_len // 2 if noverlap is None else int(noverlap)
    if ov < 0 or ov >= seg_len:
        raise ValueError("noverlap harus memenuhi 0 <= noverlap < nperseg")

    step = seg_len - ov
    w = window(window_name, seg_len, periodic=True)
    scale = 1.0 / (fs * float(np.sum(w ** 2)))
    k_max = seg_len // 2 + 1
    acc = np.zeros(k_max, dtype=np.float64)
    count = 0

    for start in range(0, n - seg_len + 1, step):
        seg = x_arr[start : start + seg_len]
        if detrend == "constant":
            seg = seg - np.mean(seg)
        elif detrend == "linear":
            seg = _detrend_linear(seg)
        elif detrend != "none":
            raise ValueError(f"Mode detrend tidak dikenal: {detrend!r}")
        seg_w = seg * w
        spec = _spectrum_exact(seg_w, seg_len)
        acc += np.abs(spec[:k_max]) ** 2
        count += 1

    psd = (acc / max(count, 1)) * scale
    if seg_len % 2 == 0:
        if k_max > 2:
            psd[1:-1] *= 2.0
    elif k_max > 1:
        psd[1:] *= 2.0
    freqs = np.arange(k_max, dtype=np.float64) * (fs / seg_len)
    return freqs, psd


def cumulative_power_freq(
    freqs: np.ndarray,
    psd: np.ndarray,
    threshold: float = 0.99,
    exclude_dc: bool = True,
) -> float:
    """Tentukan frekuensi f di bawahnya proporsi `threshold` daya total berada."""
    f = np.asarray(freqs, dtype=np.float64)
    p = np.asarray(psd, dtype=np.float64)
    if exclude_dc and len(f) > 1:
        f = f[1:]
        p = p[1:]
    total = float(np.sum(p))
    if total <= 0.0:
        return 0.0
    cum = np.cumsum(p) / total
    idx = int(np.searchsorted(cum, threshold, side="left"))
    idx = min(idx, len(f) - 1)
    return float(f[idx])


def power_fraction_below(
    freqs: np.ndarray,
    psd: np.ndarray,
    f_cut: float,
    exclude_dc: bool = True,
) -> float:
    """Hitung fraksi daya total pada frekuensi <= `f_cut`."""
    f = np.asarray(freqs, dtype=np.float64)
    p = np.asarray(psd, dtype=np.float64)
    if exclude_dc and len(f) > 1:
        f = f[1:]
        p = p[1:]
    total = float(np.sum(p))
    if total <= 0.0:
        return 0.0
    return float(np.sum(p[f <= f_cut]) / total)


def estimate_breathing_harmonics(
    x: np.ndarray,
    fs: float = 25.0,
    f_search: tuple[float, float] = (0.05, 0.11),
    n_harmonics: int = 3,
    nfft: int = 16384,
) -> dict[str, Any]:
    """Taksir frekuensi napas f_b (~0,075 Hz) dan harmoniknya dari DFT UCI 308."""
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    n_sensors, n_samples = arr.shape
    df_true = fs / n_samples
    df_grid = fs / _next_pow2(max(nfft, n_samples))

    mags = []
    freqs = None
    for i in range(n_sensors):
        f_i, m_i, _ = dft_spectrum(arr[i], fs=fs, window_name="hann", nfft=nfft, detrend="linear")
        freqs = f_i
        m_max = float(np.max(m_i))
        mags.append(m_i / m_max if m_max > 0 else m_i)
    assert freqs is not None
    mean_mag = np.mean(np.stack(mags, axis=0), axis=0)
    mean_norm = mean_mag / float(np.max(mean_mag)) if np.max(mean_mag) > 0 else mean_mag

    mask = (freqs >= f_search[0]) & (freqs <= f_search[1])
    sub_f = freqs[mask]
    sub_m = mean_norm[mask]
    idx_fb = int(np.argmax(sub_m))
    fb_hz = float(sub_f[idx_fb])

    harmonics_hz: list[float] = []
    harmonics_amp: list[float] = []
    for k in range(1, n_harmonics + 1):
        target = k * fb_hz
        win_mask = (freqs >= target - 0.015) & (freqs <= target + 0.015)
        if np.any(win_mask):
            wf = freqs[win_mask]
            wm = mean_norm[win_mask]
            j = int(np.argmax(wm))
            harmonics_hz.append(float(wf[j]))
            harmonics_amp.append(float(wm[j]))
        else:
            harmonics_hz.append(float(target))
            harmonics_amp.append(0.0)

    return {
        "fb_hz": fb_hz,
        "harmonics_hz": harmonics_hz,
        "harmonics_amp": harmonics_amp,
        "df_true_hz": float(df_true),
        "df_grid_hz": float(df_grid),
        "n_samples": int(n_samples),
        "freqs": freqs,
        "mean_norm_mag": mean_norm,
    }
