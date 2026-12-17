"""Materi 3 — Perancangan & implementasi filter digital FIR/IIR dan desimasi."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from src.dsp.convolution import odd_extend
from src.dsp.spectral import window


def design_fir_lowpass(
    numtaps: int,
    cutoff_hz: float,
    fs: float,
    window_name: str = "blackman",
) -> np.ndarray:
    """Rancang koefisien FIR lolos-rendah metode jendela (windowed-sinc, gain DC = 1)."""
    if numtaps < 1:
        raise ValueError("numtaps harus >= 1")
    if fs <= 0.0:
        raise ValueError("fs harus > 0")
    nyq = 0.5 * fs
    if not (0.0 < cutoff_hz < nyq):
        raise ValueError(f"cutoff_hz ({cutoff_hz}) harus di dalam (0, fs/2={nyq})")

    alpha = 0.5 * (numtaps - 1)
    n = np.arange(numtaps, dtype=np.float64) - alpha
    fc_norm = 2.0 * cutoff_hz / fs
    hd = fc_norm * np.sinc(fc_norm * n)
    h = hd * window(window_name, numtaps, periodic=False)
    h /= float(np.sum(h))
    return h


def freq_response(
    b: Sequence[float] | np.ndarray,
    a: Sequence[float] | np.ndarray | None = None,
    n: int = 2048,
    fs: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluasi respons frekuensi H(e^{j*omega}) pada `n` titik di [0, fs/2)."""
    b_arr = np.asarray(b, dtype=np.float64).ravel()
    a_arr = np.array([1.0], dtype=np.float64) if a is None else np.asarray(a, dtype=np.float64).ravel()
    w = np.linspace(0.0, np.pi, int(n), endpoint=False)
    kb = np.arange(len(b_arr), dtype=np.float64)
    ka = np.arange(len(a_arr), dtype=np.float64)
    num = np.exp(-1j * np.outer(w, kb)) @ b_arr
    den = np.exp(-1j * np.outer(w, ka)) @ a_arr
    h_resp = num / den
    freqs = w * fs / (2.0 * np.pi)
    return freqs, h_resp


def fir_decimate_stage(
    x: np.ndarray,
    factor: int,
    numtaps: int,
    cutoff_hz: float,
    fs: float,
    window_name: str = "blackman",
) -> tuple[np.ndarray, np.ndarray]:
    """Filter anti-aliasing FIR simetris fasa-nol + desimasi faktor bulat (polifase vektor).

    Mendukung array 1D (N,) dan 2D (N, C) sepanjang sumbu 0.
    """
    if numtaps % 2 == 0:
        raise ValueError("numtaps harus ganjil agar tunda grup bulat (fasa nol)")
    arr = np.asarray(x, dtype=np.float64)
    is_1d = arr.ndim == 1
    if is_1d:
        arr = arr[:, None]
    n_in, n_ch = arr.shape
    h = design_fir_lowpass(numtaps=numtaps, cutoff_hz=cutoff_hz, fs=fs, window_name=window_name)
    half = (numtaps - 1) // 2
    n_out = (n_in + factor - 1) // factor
    out = np.zeros((n_out, n_ch), dtype=np.float64)

    for c in range(n_ch):
        x_ext = odd_extend(arr[:, c], half)
        acc = np.zeros(n_out, dtype=np.float64)
        for k in range(numtaps):
            acc += h[k] * x_ext[k : k + n_out * factor : factor]
        out[:, c] = acc

    return (out[:, 0], h) if is_1d else (out, h)


def decimate_two_stage(
    x: np.ndarray,
    fs_in: float = 100.0,
    numtaps1: int = 151,
    fc1: float = 3.0,
    numtaps2: int = 151,
    fc2: float = 0.30,
    window_name: str = "blackman",
    return_details: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, np.ndarray]]:
    """Desimasi dua tahap 100 -> 10 -> 1 Hz dengan filter FIR anti-aliasing fasa-nol."""
    y10, h1 = fir_decimate_stage(
        x, factor=10, numtaps=numtaps1, cutoff_hz=fc1, fs=fs_in, window_name=window_name
    )
    y1, h2 = fir_decimate_stage(
        y10, factor=10, numtaps=numtaps2, cutoff_hz=fc2, fs=fs_in / 10.0, window_name=window_name
    )
    if return_details:
        return y1, {"h_stage1": h1, "h_stage2": h2, "y_stage1": y10}
    return y1


def _poly_from_roots(roots: Sequence[complex]) -> np.ndarray:
    p = np.array([1.0 + 0.0j], dtype=np.complex128)
    for r in roots:
        p = np.convolve(p, np.array([1.0 + 0.0j, -complex(r)], dtype=np.complex128))
    return p


def design_butterworth(
    order: int,
    cutoff_hz: float,
    fs: float,
    btype: str = "low",
) -> tuple[np.ndarray, np.ndarray]:
    """Rancang koefisien (b, a) filter Butterworth digital via transformasi bilinear berprewarp."""
    if order < 1:
        raise ValueError("Orde Butterworth harus >= 1")
    if fs <= 0.0:
        raise ValueError("fs harus > 0")
    nyq = 0.5 * fs
    if not (0.0 < cutoff_hz < nyq):
        raise ValueError(f"cutoff_hz ({cutoff_hz}) harus di dalam (0, fs/2={nyq})")

    wn = cutoff_hz / nyq
    fs2 = 2.0
    wc = fs2 * math.tan(math.pi * wn / 2.0)

    proto = [
        complex(
            math.cos(math.pi * (2 * k + order - 1) / (2 * order)),
            math.sin(math.pi * (2 * k + order - 1) / (2 * order)),
        )
        for k in range(1, order + 1)
    ]

    kind = btype.strip().lower()
    if kind in ("low", "lowpass"):
        p = [q * wc for q in proto]
        pd = [(fs2 + pp) / (fs2 - pp) for pp in p]
        zd = [-1.0 + 0.0j] * order
        den = 1.0 + 0.0j
        for pp in p:
            den *= fs2 - pp
        kd = (wc ** order) * (1.0 / den).real
    elif kind in ("high", "highpass"):
        p = [wc / q for q in proto]
        pd = [(fs2 + pp) / (fs2 - pp) for pp in p]
        zd = [1.0 + 0.0j] * order
        den = 1.0 + 0.0j
        for pp in p:
            den *= fs2 - pp
        kd = (fs2 ** order) * (1.0 / den).real
    else:
        raise ValueError(f"Tipe Butterworth tidak dikenal: {btype!r} (harapkan 'low' atau 'high')")

    b = _poly_from_roots(zd).real * kd
    a = _poly_from_roots(pd).real
    return b, a


def _normalize_ba(b: Sequence[float] | np.ndarray, a: Sequence[float] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    b_arr = np.asarray(b, dtype=np.float64).ravel()
    a_arr = np.asarray(a, dtype=np.float64).ravel()
    if len(a_arr) == 0 or a_arr[0] == 0.0:
        raise ValueError("a[0] tidak boleh nol")
    a0 = a_arr[0]
    b_arr = b_arr / a0
    a_arr = a_arr / a0
    n = max(len(b_arr), len(a_arr))
    if len(b_arr) < n:
        b_arr = np.pad(b_arr, (0, n - len(b_arr)))
    if len(a_arr) < n:
        a_arr = np.pad(a_arr, (0, n - len(a_arr)))
    return b_arr, a_arr


def lfilter_zi(b: Sequence[float] | np.ndarray, a: Sequence[float] | np.ndarray) -> np.ndarray:
    """Keadaan awal tunak DF-II-T untuk langkah satuan (Gustafsson [8])."""
    b_arr, a_arr = _normalize_ba(b, a)
    n = len(b_arr)
    if n <= 1:
        return np.array([], dtype=np.float64)
    m = n - 1
    mat = np.eye(m, dtype=np.float64)
    for i in range(m):
        mat[i, 0] += a_arr[i + 1]
    for i in range(m - 1):
        mat[i, i + 1] -= 1.0
    rhs = b_arr[1:] - a_arr[1:] * b_arr[0]
    return np.linalg.solve(mat, rhs)


def lfilter(
    b: Sequence[float] | np.ndarray,
    a: Sequence[float] | np.ndarray,
    x: Sequence[float] | np.ndarray,
    zi: Sequence[float] | np.ndarray | None = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Filter kausal Direct Form II Transposed."""
    b_arr, a_arr = _normalize_ba(b, a)
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    n = len(b_arr)
    if n == 1:
        y = b_arr[0] * x_arr
        return (y, np.array([], dtype=np.float64)) if zi is not None else y

    z = np.zeros(n - 1, dtype=np.float64) if zi is None else np.asarray(zi, dtype=np.float64).ravel().copy()
    if len(z) != n - 1:
        raise ValueError(f"Panjang zi ({len(z)}) harus sama dengan {n - 1}")

    y = np.empty(len(x_arr), dtype=np.float64)
    b0 = float(b_arr[0])
    for i, xi in enumerate(x_arr):
        xf = float(xi)
        yi = b0 * xf + z[0]
        for k in range(1, n - 1):
            z[k - 1] = b_arr[k] * xf + z[k] - a_arr[k] * yi
        z[n - 2] = b_arr[n - 1] * xf - a_arr[n - 1] * yi
        y[i] = yi

    return (y, z) if zi is not None else y


def zero_phase_filtfilt(
    b: Sequence[float] | np.ndarray,
    a: Sequence[float] | np.ndarray,
    x: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """Filter IIR fasa-nol maju-mundur dengan kondisi awal Gustafsson [8]."""
    b_arr, a_arr = _normalize_ba(b, a)
    arr = np.asarray(x, dtype=np.float64)
    is_1d = arr.ndim == 1
    if is_1d:
        arr = arr[:, None]
    n, n_ch = arr.shape
    if n == 0:
        return arr[:, 0].copy() if is_1d else arr.copy()
    ntaps = max(len(b_arr), len(a_arr))
    if ntaps == 1:
        out = (b_arr[0] ** 2) * arr
        return out[:, 0] if is_1d else out

    edge = min(3 * ntaps, n - 1)
    if edge <= 0:
        return arr[:, 0].copy() if is_1d else arr.copy()

    zi = lfilter_zi(b_arr, a_arr)
    out = np.empty_like(arr, dtype=np.float64)
    for c in range(n_ch):
        x_ext = odd_extend(arr[:, c], edge)
        y_fwd, _ = lfilter(b_arr, a_arr, x_ext, zi * x_ext[0])
        y_rev = y_fwd[::-1]
        y_bwd, _ = lfilter(b_arr, a_arr, y_rev, zi * y_rev[0])
        out[:, c] = y_bwd[::-1][edge : edge + n]
    return out[:, 0] if is_1d else out


def median_filter(x: Sequence[float] | np.ndarray, k: int = 5) -> np.ndarray:
    """Filter median geser 1D dengan penjepitan tepi (vektorisasi sliding_window_view)."""
    if k < 1 or k % 2 == 0:
        raise ValueError("Ukuran jendela median k harus bilangan bulat ganjil positif")
    arr = np.asarray(x, dtype=np.float64)
    is_1d = arr.ndim == 1
    if is_1d:
        arr = arr[:, None]
    n, n_ch = arr.shape
    if n == 0 or k == 1:
        return arr[:, 0].copy() if is_1d else arr.copy()

    half = k // 2
    padded = np.pad(arr, ((half, half), (0, 0)), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(padded, k, axis=0)
    out = np.median(win, axis=-1)
    return out[:, 0] if is_1d else out
