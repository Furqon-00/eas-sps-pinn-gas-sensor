"""Bagian 1 — Prapemrosesan dan Analisis Sinyal (Bobot 20%).

Menjalankan seluruh sub-bagian 1.1–1.6 memakai algoritma DSP mandiri (`src/dsp/`),
membandingkannya dengan `scipy.signal` untuk verifikasi, membangun cache 1 Hz
UCI 322 dan versi bersih 5 Hz UCI 308, serta menyimpan JSON, figur, dan tabel.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, signal

from eas_data import (
    cache_322,
    export_uci308_processed,
    interpolate_uniform_100hz,
    load_uci308,
    load_uci322_raw,
)
from src.config import (
    CHAMBER_TAU_C_S,
    FIGURES_DIR,
    RESULTS_DIR,
    TABLES_DIR,
    UCI308_BUTTER_ORDER,
    UCI308_FS_RAW,
    UCI308_HP_CUTOFF_HZ,
    UCI308_LP_CUTOFF_HZ,
    UCI322_FS_RAW,
    UCI322_NUM_SENSORS,
    UCI322_WARMUP_END_S,
    set_seed,
)
from src.dsp.convolution import estimate_lag, finite_difference, savgol_derivative
from src.dsp.filters import (
    decimate_two_stage,
    design_butterworth,
    design_fir_lowpass,
    freq_response,
    median_filter,
    zero_phase_filtfilt,
)
from src.dsp.spectral import (
    cumulative_power_freq,
    estimate_breathing_harmonics,
    power_fraction_below,
    welch_psd,
)
from src.viz.plots import save_figure, setup_style
import matplotlib.pyplot as plt


def _fit_fopdt(t_rel: np.ndarray, y_seg: np.ndarray, y0: float) -> tuple[float, float, float, float] | None:
    """Cocokkan model orde-1 dengan tunda: y(t) = y0 + dy * (1 - exp(-max(0, t - td)/tau))."""
    dy_init = float(np.mean(y_seg[-10:]) - y0)
    if abs(dy_init) < 0.05:
        return None

    def model(t: np.ndarray, dy: float, tau: float, td: float) -> np.ndarray:
        arg = np.maximum(0.0, t - td) / tau
        return y0 + dy * (1.0 - np.exp(-arg))

    lo_dy, hi_dy = (0.01, 5.0) if dy_init > 0 else (-5.0, -0.01)
    p0 = [float(np.clip(dy_init, lo_dy + 1e-3, hi_dy - 1e-3)), 25.0, 5.0]
    try:
        popt, _ = optimize.curve_fit(
            model,
            t_rel,
            y_seg,
            p0=p0,
            bounds=([lo_dy, 1.5, 0.0], [hi_dy, 300.0, 40.0]),
            maxfev=2000,
        )
    except Exception:
        return None

    pred = model(t_rel, *popt)
    ss_res = float(np.sum((y_seg - pred) ** 2))
    ss_tot = float(np.sum((y_seg - np.mean(y_seg)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
    return float(popt[0]), float(popt[1]), float(popt[2]), r2


def run_part1() -> dict[str, Any]:
    """Jalankan seluruh pipeline Bagian 1 (1.1–1.6) dan simpan seluruh luaran."""
    set_seed()
    setup_style()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1.1 Grid seragam & reproduksi temuan kualitas data (UCI 322)
    # ------------------------------------------------------------------
    print("[Part 1.1] Memuat & menginterpolasi UCI 322 ke grid 100 Hz...")
    raw_co = load_uci322_raw("CO")
    t_u_co, c1_u_co, c2_u_co, S_u_co, grid_co = interpolate_uniform_100hz(
        raw_co["t"], raw_co["c_gas1"], raw_co["c_c2h4"], raw_co["S"], fs=UCI322_FS_RAW
    )

    # Bangun cache 1 Hz + CSV bersih untuk kedua campuran
    print("[Part 1.3] Membangun cache 1 Hz via eas_data.cache_322 (CO & methane)...")
    cache_co = cache_322("CO")
    cache_ch4 = cache_322("methane")
    raw_ch4 = load_uci322_raw("methane")

    # ------------------------------------------------------------------
    # 1.2 Spektrum Welch 100 Hz (minimal 3 kanal + semua kanal valid)
    # ------------------------------------------------------------------
    print("[Part 1.2] Menghitung PSD Welch 100 Hz & verifikasi SciPy...")
    seg_mask = (t_u_co >= UCI322_WARMUP_END_S) & (t_u_co < UCI322_WARMUP_END_S + 1200.0)
    S_seg = S_u_co[seg_mask]
    good_1idx = [int(x) for x in cache_co["good_channels_1idx"]]
    bad_1idx = [int(x) for x in cache_co["bad_channels_1idx"]]

    psd_summary: dict[str, Any] = {}
    max_welch_rel_err = 0.0
    psd_plot_data: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    for ch1 in good_1idx:
        sig_ch = S_seg[:, ch1 - 1]
        f_ours, p_ours = welch_psd(sig_ch, fs=UCI322_FS_RAW, nperseg=16384, noverlap=8192, window_name="hann")
        f_ref, p_ref = signal.welch(sig_ch, fs=UCI322_FS_RAW, nperseg=16384, noverlap=8192, window="hann")
        rel_err = float(np.max(np.abs(p_ours - p_ref) / np.maximum(p_ref, 1e-18)))
        max_welch_rel_err = max(max_welch_rel_err, rel_err)

        f99 = cumulative_power_freq(f_ours, p_ours, threshold=0.99, exclude_dc=True)
        pct_005 = 100.0 * power_fraction_below(f_ours, p_ours, f_cut=0.05, exclude_dc=True)

        band_40 = (f_ours >= 35.0) & (f_ours <= 45.0)
        idx_40 = int(np.argmax(p_ours[band_40]))
        f_interf = float(f_ours[band_40][idx_40])
        p_interf = float(p_ours[band_40][idx_40])
        bg_med = float(np.median(p_ours[(f_ours >= 10.0) & (f_ours <= 35.0)]))

        psd_summary[f"ch{ch1}"] = {
            "f99_hz": f99,
            "pct_power_below_0_05hz": pct_005,
            "interference_freq_hz": f_interf,
            "interference_psd": p_interf,
            "interference_snr_db": 10.0 * np.log10(max(p_interf, 1e-18) / max(bg_med, 1e-18)),
        }
        if ch1 in (4, 5, 9):
            psd_plot_data[ch1] = (f_ours, p_ours)

    # Figur PSD 100 Hz
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    for ch1 in (4, 5, 9):
        f_p, p_p = psd_plot_data[ch1]
        ax.loglog(f_p[1:], p_p[1:], label=f"ch{ch1} (99% < {psd_summary[f'ch{ch1}']['f99_hz']:.3f} Hz)", linewidth=1.1)
    ax.axvline(0.5, color="k", linestyle="--", linewidth=1.0, label="Nyquist pasca-desimasi 1 Hz (0.5 Hz)")
    ax.axvline(40.0, color="crimson", linestyle=":", linewidth=1.0, label="Garis interferensi (~40 Hz)")
    ax.set_xlabel("Frekuensi (Hz)")
    ax.set_ylabel("PSD Welch (unit$^2$/Hz)")
    ax.set_title("UCI 322 (etilena-CO): PSD Welch Sinyal 100 Hz (t = 1200-2400 s)")
    ax.set_xlim(5e-3, 50.0)
    ax.legend(loc="best")
    save_figure(fig, FIGURES_DIR / "part1_psd_100hz.png")

    # ------------------------------------------------------------------
    # 1.3 Respons FIR anti-aliasing & perbandingan vs scipy.signal.decimate
    # ------------------------------------------------------------------
    h1 = design_fir_lowpass(numtaps=151, cutoff_hz=3.0, fs=100.0, window_name="blackman")
    h2 = design_fir_lowpass(numtaps=151, cutoff_hz=0.30, fs=10.0, window_name="blackman")
    h1_ref = signal.firwin(151, 3.0, fs=100.0, window="blackman")
    h2_ref = signal.firwin(151, 0.30, fs=10.0, window="blackman")
    fir_coeff_err = float(max(np.max(np.abs(h1 - h1_ref)), np.max(np.abs(h2 - h2_ref))))

    f1_resp, H1 = freq_response(h1, n=4096, fs=100.0)
    f2_resp, H2 = freq_response(h2, n=4096, fs=10.0)
    mag1_db = 20.0 * np.log10(np.maximum(np.abs(H1), 1e-12))
    mag2_db = 20.0 * np.log10(np.maximum(np.abs(H2), 1e-12))
    att1_nyq = float(np.max(mag1_db[f1_resp >= 5.0]))
    att1_40hz = float(mag1_db[np.argmin(np.abs(f1_resp - 40.0))])
    att2_nyq = float(np.max(mag2_db[f2_resp >= 0.5]))

    # Bandingkan hasil desimasi 2 tahap terhadap scipy.signal.decimate pada segmen 1200 s
    test_dec_in = S_seg[:, [3, 4, 8]]  # ch4, ch5, ch9
    dec_ours = decimate_two_stage(test_dec_in, fs_in=100.0)
    dec_ref = np.column_stack(
        [
            signal.decimate(
                signal.decimate(test_dec_in[:, k], 10, n=150, ftype="fir", zero_phase=True),
                10,
                n=150,
                ftype="fir",
                zero_phase=True,
            )
            for k in range(3)
        ]
    )
    # Evaluasi pada interior bebas transien tepi (indeks 30..-30 dari 1200 titik)
    dec_max_abs_err = float(np.max(np.abs(dec_ours[30:-30] - dec_ref[30:-30])))
    dec_max_rel_err = float(
        np.max(np.abs(dec_ours[30:-30] - dec_ref[30:-30]) / np.maximum(np.abs(dec_ref[30:-30]), 1e-9))
    )

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    axes[0].plot(f1_resp, mag1_db, label="FIR Tahap 1 (151 tap, Blackman, fc=3.0 Hz)")
    axes[0].axvline(5.0, color="crimson", linestyle="--", label=f"Nyquist baru 10 Hz (redaman <= {att1_nyq:.1f} dB)")
    axes[0].axvline(40.0, color="darkorange", linestyle=":", label=f"40 Hz ({att1_40hz:.1f} dB)")
    axes[0].set_xlabel("Frekuensi (Hz)")
    axes[0].set_ylabel("Magnitudo (dB)")
    axes[0].set_title("Tahap 1: 100 -> 10 Hz")
    axes[0].set_ylim(-120, 5)
    axes[0].legend(fontsize=7.5)

    axes[1].plot(f2_resp, mag2_db, color="tab:green", label="FIR Tahap 2 (151 tap, Blackman, fc=0.30 Hz)")
    axes[1].axvline(0.5, color="crimson", linestyle="--", label=f"Nyquist baru 1 Hz (redaman <= {att2_nyq:.1f} dB)")
    axes[1].axvline(0.05, color="navy", linestyle=":", label="Lebar pita sinyal (0.05 Hz)")
    axes[1].set_xlabel("Frekuensi (Hz)")
    axes[1].set_ylabel("Magnitudo (dB)")
    axes[1].set_title("Tahap 2: 10 -> 1 Hz")
    axes[1].set_ylim(-120, 5)
    axes[1].legend(fontsize=7.5)
    fig.suptitle("Respons Magnitudo Filter FIR Anti-Aliasing Dua Tahap")
    save_figure(fig, FIGURES_DIR / "part1_fir_antialiasing.png")

    # Figur ikhtisar UCI 322 (reproduksi Gambar 1-3)
    t_1hz = cache_co["t"]
    S_1hz = cache_co["S"]
    c1_1hz = cache_co["c_gas1"]
    c2_1hz = cache_co["c_c2h4"]

    fig, axes = plt.subplots(3, 1, figsize=(8.5, 7.6))
    axes[0].plot(t_1hz / 3600.0, S_1hz[:, 0], label="ch1", linewidth=0.8)
    axes[0].plot(t_1hz / 3600.0, S_1hz[:, 1], label="ch2 (rusak)", color="crimson", alpha=0.65, linewidth=0.7)
    axes[0].plot(t_1hz / 3600.0, S_1hz[:, 4], label="ch5", linewidth=0.8)
    axes[0].axvline(UCI322_WARMUP_END_S / 3600.0, color="k", linestyle="--", label="Akhir warm-up (1200 s)")
    axes[0].set_xlabel("Waktu (jam)")
    axes[0].set_ylabel("Konduktansi")
    axes[0].set_title("UCI 322 (etilena-CO) 1 Hz: Kanal Normal vs Kanal 2 Rusak")
    axes[0].legend(ncol=4, fontsize=8)

    warm_mask = raw_co["t"] <= 900.0
    for ch1 in (1, 5, 9, 13):
        axes[1].plot(raw_co["t"][warm_mask], raw_co["S"][warm_mask, ch1 - 1], label=f"ch{ch1}", linewidth=0.7)
    axes[1].set_yscale("symlog", linthresh=10.0)
    axes[1].set_xlabel("Waktu (s)")
    axes[1].set_ylabel("Konduktansi (symlog)")
    axes[1].set_title("15 Menit Pertama: Transien Pemanasan dengan Nilai Negatif dan Jenuh")
    axes[1].legend(ncol=4, fontsize=8)

    dt2k = raw_co["dt_stats"]["first_2000s"]
    cats = ["0.00 s\n(duplikat)", "0.01 s\n(nominal)", "0.02 s\n(terlewat)"]
    cnts = [dt2k["dt_zero"], dt2k["dt_001"], dt2k["dt_002"]]
    tot2k = max(1, dt2k["total_intervals"])
    bars = axes[2].bar(cats, [100.0 * c / tot2k for c in cnts], color=["tab:orange", "tab:blue", "tab:red"])
    for b_bar, c_val in zip(bars, cnts):
        axes[2].text(b_bar.get_x() + b_bar.get_width() / 2.0, b_bar.get_height() + 1.5, f"{c_val:,}", ha="center", fontsize=8.5)
    axes[2].set_ylim(0, 105)
    axes[2].set_ylabel("% interval (2000 s pertama)")
    axes[2].set_title("Jitter Cap Waktu pada 2000 s Pertama (Total duplikat penuh: 122,672)")
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR / "part1_uci322_overview.png")

    # ------------------------------------------------------------------
    # 1.4 Turunan Savitzky-Golay vs Beda Hingga
    # ------------------------------------------------------------------
    print("[Part 1.4] Menghitung turunan Savitzky-Golay vs beda hingga...")
    post_mask = t_1hz >= UCI322_WARMUP_END_S
    t_post = t_1hz[post_mask]
    c1_post = c1_1hz[post_mask]
    c2_post = c2_1hz[post_mask]
    good_idx0 = np.asarray([c - 1 for c in good_1idx], dtype=np.int64)
    y_post = np.log(S_1hz[post_mask][:, good_idx0])

    dy_fd = finite_difference(y_post, dt=1.0)
    dy_sg11 = savgol_derivative(y_post, window_length=11, polyorder=2, dt=1.0, mode="interp")
    dy_sg21 = savgol_derivative(y_post, window_length=21, polyorder=2, dt=1.0, mode="interp")
    dy_sg21_ref = signal.savgol_filter(y_post, window_length=21, polyorder=2, deriv=1, delta=1.0, axis=0, mode="interp")
    savgol_err_vs_scipy = float(np.max(np.abs(dy_sg21 - dy_sg21_ref)))

    # Ukur derau turunan pada wilayah kuasi-tunak (>= 60 s setelah perubahan set point terakhir)
    step_pos = np.where((np.abs(np.diff(c1_post)) > 1e-6) | (np.abs(np.diff(c2_post)) > 1e-6))[0] + 1
    quiet_mask = np.zeros(len(t_post), dtype=bool)
    boundaries = np.concatenate([[0], step_pos, [len(t_post)]])
    for a, b in zip(boundaries[:-1], boundaries[1:]):
        if b - a >= 90:
            quiet_mask[a + 60 : b - 5] = True

    fd_noise = float(np.std(dy_fd[quiet_mask]))
    sg11_noise = float(np.std(dy_sg11[quiet_mask]))
    sg21_noise = float(np.std(dy_sg21[quiet_mask]))
    # Derau frekuensi tinggi (first-difference estimator & daya di atas 0.1 Hz)
    hf_fd = float(np.std(np.diff(dy_fd, axis=0)) / np.sqrt(2.0))
    hf_sg11 = float(np.std(np.diff(dy_sg11, axis=0)) / np.sqrt(2.0))
    hf_sg21 = float(np.std(np.diff(dy_sg21, axis=0)) / np.sqrt(2.0))
    f_d, p_fd = welch_psd(dy_fd[:, 0], fs=1.0, nperseg=1024, noverlap=512, window_name="hann")
    _, p_sg11 = welch_psd(dy_sg11[:, 0], fs=1.0, nperseg=1024, noverlap=512, window_name="hann")
    _, p_sg21 = welch_psd(dy_sg21[:, 0], fs=1.0, nperseg=1024, noverlap=512, window_name="hann")
    hf_band = f_d > 0.1
    hf_pwr_fd = float(np.sum(p_fd[hf_band]))
    hf_pwr_sg11 = float(np.sum(p_sg11[hf_band]))
    hf_pwr_sg21 = float(np.sum(p_sg21[hf_band]))

    # Plot perbandingan turunan pada jendela 400 s
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    win_sl = slice(3000, 3400)
    ax.plot(t_post[win_sl], dy_fd[win_sl, 0], color="silver", linewidth=0.9, label=f"Beda hingga (std tenang={fd_noise:.2e})")
    ax.plot(t_post[win_sl], dy_sg11[win_sl, 0], color="tab:blue", linewidth=1.1, label=f"SavGol W=11 s (std={sg11_noise:.2e})")
    ax.plot(t_post[win_sl], dy_sg21[win_sl, 0], color="crimson", linewidth=1.3, label=f"SavGol W=21 s (std={sg21_noise:.2e})")
    ax.set_xlabel("Waktu (s)")
    ax.set_ylabel("dy_1 / dt (1/s)")
    ax.set_title("Perbandingan Derau Turunan: Beda Hingga vs Savitzky-Golay (ch1)")
    ax.legend(loc="best")
    save_figure(fig, FIGURES_DIR / "part1_savgol_derivative.png")

    # ------------------------------------------------------------------
    # 1.5 Respons Tangga & Korelasi Silang
    # ------------------------------------------------------------------
    print("[Part 1.5] Menaksir tau+, tau-, dan tunda dari transisi terisolasi (>=75 s)...")
    isolated_steps = []
    for k in range(len(step_pos)):
        i_start = int(step_pos[k])
        i_prev = int(step_pos[k - 1]) if k > 0 else 0
        i_next = int(step_pos[k + 1]) if k + 1 < len(step_pos) else len(t_post)
        if (i_next - i_start) >= 75 and (i_start - i_prev) >= 30 and i_start >= 15:
            isolated_steps.append((i_start, min(i_next, i_start + 120)))

    step_rows: list[dict[str, Any]] = []
    example_plot_info = None
    c_comb = c1_post / 600.0 + c2_post / 20.0
    dc_abs = np.abs(finite_difference(c_comb, dt=1.0))

    for col_idx, ch1 in enumerate(good_1idx):
        tau_up_list: list[float] = []
        tau_dn_list: list[float] = []
        td_list: list[float] = []
        y_ch = y_post[:, col_idx]

        for i_s, i_e in isolated_steps:
            y0 = float(np.mean(y_ch[i_s - 10 : i_s]))
            y_seg = y_ch[i_s:i_e]
            t_rel = np.arange(len(y_seg), dtype=np.float64)
            fit = _fit_fopdt(t_rel, y_seg, y0)
            if fit is None:
                continue
            dy_val, tau_val, td_val, r2_val = fit
            if r2_val >= 0.85 and 1.6 < tau_val < 280.0 and td_val < 39.0:
                td_list.append(td_val)
                if dy_val > 0:
                    tau_up_list.append(tau_val)
                    if ch1 == 1 and example_plot_info is None and r2_val >= 0.96:
                        example_plot_info = {
                            "t": t_post[i_s - 10 : i_e],
                            "y": y_ch[i_s - 10 : i_e],
                            "t_fit": t_post[i_s:i_e],
                            "y_fit": y0 + dy_val * (1.0 - np.exp(-np.maximum(0.0, t_rel - td_val) / tau_val)),
                            "tau": tau_val,
                            "td": td_val,
                            "r2": r2_val,
                            "c_co": c1_post[i_s - 10 : i_e],
                            "c_e": c2_post[i_s - 10 : i_e],
                        }
                else:
                    tau_dn_list.append(tau_val)

        lag_level_s = estimate_lag(c_comb, y_ch, fs=1.0, max_lag_s=150.0)
        lag_deriv_s = estimate_lag(dc_abs, np.abs(dy_sg21[:, col_idx]), fs=1.0, max_lag_s=80.0)
        step_rows.append(
            {
                "channel": f"ch{ch1}",
                "tau_up_median_s": float(np.median(tau_up_list)) if tau_up_list else np.nan,
                "tau_down_median_s": float(np.median(tau_dn_list)) if tau_dn_list else np.nan,
                "td_step_median_s": float(np.median(td_list)) if td_list else np.nan,
                "n_up_fits": len(tau_up_list),
                "n_down_fits": len(tau_dn_list),
                "xcorr_lag_level_s": lag_level_s,
                "xcorr_lag_deriv_s": lag_deriv_s,
            }
        )

    step_df = pd.DataFrame(step_rows)
    step_df.to_csv(TABLES_DIR / "part1_step_response_table.csv", index=False)

    if example_plot_info is not None:
        fig, ax1 = plt.subplots(figsize=(6.8, 3.6))
        ax1.plot(example_plot_info["t"], example_plot_info["y"], "k.", markersize=3.5, label="Terukur ln(G_1)")
        ax1.plot(
            example_plot_info["t_fit"],
            example_plot_info["y_fit"],
            "r-",
            linewidth=1.8,
            label=f"Fit Orde-1 + Tunda (tau={example_plot_info['tau']:.1f} s, td={example_plot_info['td']:.1f} s, R2={example_plot_info['r2']:.3f})",
        )
        ax1.set_xlabel("Waktu (s)")
        ax1.set_ylabel("ln(G_1)")
        ax2 = ax1.twinx()
        ax2.step(example_plot_info["t"], example_plot_info["c_co"], where="post", linestyle="--", color="tab:blue", alpha=0.6, label="CO (ppm)")
        ax2.step(example_plot_info["t"], example_plot_info["c_e"] * 25.0, where="post", linestyle=":", color="tab:green", alpha=0.7, label="C2H4 x25 (ppm)")
        ax2.set_ylabel("Set point (ppm)")
        h1_l, l1_l = ax1.get_legend_handles_labels()
        h2_l, l2_l = ax2.get_legend_handles_labels()
        ax1.legend(h1_l + h2_l, l1_l + l2_l, loc="lower right", fontsize=8)
        ax1.set_title("Bagian 1.5: Contoh Respons Tangga Terisolasi & Fit FOPDT (ch1)")
        save_figure(fig, FIGURES_DIR / "part1_step_response.png")

    # ------------------------------------------------------------------
    # 1.6 UCI 308: DFT f_b & harmonik, Butterworth fasa nol, fitur Alf/Ahf
    # ------------------------------------------------------------------
    print("[Part 1.6] Analisis spektrum & pemisahan Butterworth fasa nol UCI 308...")
    export_uci308_processed()
    d308 = load_uci308()
    idx_102 = int(np.where(d308["meta"]["exp"].to_numpy(dtype=int) == 102)[0][0])
    X_102 = d308["X"][idx_102]  # (16, 7500) @ 25 Hz
    t_308 = d308["t"]

    exp_win = (t_308 >= 40.0) & (t_308 <= 170.0)
    harm = estimate_breathing_harmonics(X_102[:, exp_win], fs=UCI308_FS_RAW, n_harmonics=3, nfft=16384)

    # Bandingkan filter Butterworth & filtfilt mandiri vs SciPy
    b_lp, a_lp = design_butterworth(UCI308_BUTTER_ORDER, UCI308_LP_CUTOFF_HZ, UCI308_FS_RAW, "low")
    b_hp, a_hp = design_butterworth(UCI308_BUTTER_ORDER, UCI308_HP_CUTOFF_HZ, UCI308_FS_RAW, "high")
    b_lp_ref, a_lp_ref = signal.butter(UCI308_BUTTER_ORDER, UCI308_LP_CUTOFF_HZ, btype="low", fs=UCI308_FS_RAW)
    b_hp_ref, a_hp_ref = signal.butter(UCI308_BUTTER_ORDER, UCI308_HP_CUTOFF_HZ, btype="high", fs=UCI308_FS_RAW)

    X_med = median_filter(X_102.T, k=5).T
    s_lf = zero_phase_filtfilt(b_lp, a_lp, X_med.T).T
    s_hf = zero_phase_filtfilt(b_hp, a_hp, X_med.T).T
    s_lf_ref = signal.filtfilt(b_lp_ref, a_lp_ref, X_med, axis=1)
    s_hf_ref = signal.filtfilt(b_hp_ref, a_hp_ref, X_med, axis=1)
    butter_max_err = float(max(np.max(np.abs(s_lf - s_lf_ref)), np.max(np.abs(s_hf - s_hf_ref))))

    # Rekonstruksi 13 siklus Alf / Ahf
    row_102 = d308["features"].iloc[idx_102]
    alf_true = np.array([[float(row_102[f"S{s}_r{k}_Alf"]) for k in range(1, 14)] for s in range(1, 17)])
    ahf_true = np.array([[float(row_102[f"S{s}_r{k}_Ahf"]) for k in range(1, 14)] for s in range(1, 17)])

    tb = 1.0 / harm["fb_hz"]
    alf_rec = np.zeros((16, 13), dtype=np.float64)
    ahf_rec = np.zeros((16, 13), dtype=np.float64)
    for k in range(13):
        i0 = int(round(k * tb * UCI308_FS_RAW))
        i1 = int(round((k + 1) * tb * UCI308_FS_RAW))
        alf_rec[:, k] = np.mean(s_lf[:, i0:i1], axis=1)
        ahf_rec[:, k] = 0.5 * (np.max(s_hf[:, i0:i1], axis=1) - np.min(s_hf[:, i0:i1], axis=1))

    alf_corr = float(np.corrcoef(alf_true.ravel(), alf_rec.ravel())[0, 1])
    alf_mae = float(np.mean(np.abs(alf_true - alf_rec)))
    ahf_corr = float(np.corrcoef(ahf_true.ravel(), ahf_rec.ravel())[0, 1])
    ahf_mae = float(np.mean(np.abs(ahf_true - ahf_rec)))

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6))
    for s in range(16):
        axes[0].plot(t_308, X_102[s], linewidth=0.8, alpha=0.85)
    axes[0].axvspan(40.0, 170.0, color="wheat", alpha=0.35, label="Jendela spektrum (40-170 s)")
    axes[0].set_xlabel("Waktu (s)")
    axes[0].set_ylabel("dR / R0")
    axes[0].set_title("UCI 308 (eth-1, exp=102): 16 Sensor")
    axes[0].legend(fontsize=8)

    f_308 = harm["freqs"]
    m_308 = harm["mean_norm_mag"]
    f_mask = f_308 <= 0.6
    axes[1].semilogy(f_308[f_mask], np.maximum(m_308[f_mask], 1e-5), color="tab:blue")
    for idx_h, fh in enumerate(harm["harmonics_hz"], start=1):
        axes[1].axvline(fh, color="crimson", linestyle="--", linewidth=0.9, label=f"{idx_h}*fb={fh:.4f} Hz" if idx_h <= 3 else None)
    axes[1].set_xlabel("Frekuensi (Hz)")
    axes[1].set_ylabel("|X(f)| ternormalisasi")
    axes[1].set_title(f"Spektrum DFT (fb={harm['fb_hz']:.4f} Hz)")
    axes[1].legend(fontsize=8)

    cyc = np.arange(1, 14)
    axes[2].plot(cyc, alf_true[2], "ko-", markersize=4, label="S3 Alf (features.csv)")
    axes[2].plot(cyc, alf_rec[2], "b^--", markersize=4, label=f"S3 Alf rekonstr. (r={alf_corr:.3f})")
    ax2_r = axes[2].twinx()
    ax2_r.plot(cyc, ahf_true[2], "rs-", markersize=3.5, alpha=0.75, label="S3 Ahf (features.csv)")
    ax2_r.plot(cyc, ahf_rec[2], "g*--", markersize=5, alpha=0.85, label=f"S3 Ahf rekonstr. (r={ahf_corr:.3f})")
    axes[2].set_xlabel("Siklus napas (1-13)")
    axes[2].set_ylabel("Alf")
    ax2_r.set_ylabel("Ahf")
    axes[2].set_title("Rekonstruksi 13 Siklus (S3)")
    h1_l, l1_l = axes[2].get_legend_handles_labels()
    h2_l, l2_l = ax2_r.get_legend_handles_labels()
    axes[2].legend(h1_l + h2_l, l1_l + l2_l, loc="center right", fontsize=7)
    fig.tight_layout()
    save_figure(fig, FIGURES_DIR / "part1_uci308_spectrum.png")

    metrics: dict[str, Any] = {
        "uci322_co": {
            "n_rows": raw_co["n_rows"],
            "duration_s": raw_co["duration_s"],
            "dt_stats": raw_co["dt_stats"],
            "grid_stats": grid_co,
            "bad_channels_1idx": bad_1idx,
            "faulty_ch2_stats": raw_co["channel_quality"][1],
        },
        "uci322_methane": {
            "n_rows": raw_ch4["n_rows"],
            "duration_s": raw_ch4["duration_s"],
            "dt_stats": raw_ch4["dt_stats"],
            "bad_channels_1idx": raw_ch4["bad_channels_1idx"],
        },
        "part1_2_welch_100hz": {
            "max_rel_err_vs_scipy": max_welch_rel_err,
            "channels": psd_summary,
        },
        "part1_3_antialiasing": {
            "stage1_attenuation_at_5hz_db": att1_nyq,
            "stage1_attenuation_at_40hz_db": att1_40hz,
            "stage2_attenuation_at_0_5hz_db": att2_nyq,
            "fir_coeff_max_abs_err_vs_scipy": fir_coeff_err,
            "decimate_max_abs_err_vs_scipy": dec_max_abs_err,
            "decimate_max_rel_err_vs_scipy": dec_max_rel_err,
        },
        "part1_4_derivative": {
            "savgol_w21_max_abs_err_vs_scipy": savgol_err_vs_scipy,
            "quiet_std_finite_diff": fd_noise,
            "quiet_std_savgol_11s": sg11_noise,
            "quiet_std_savgol_21s": sg21_noise,
            "noise_reduction_11s": fd_noise / max(sg11_noise, 1e-18),
            "noise_reduction_21s": fd_noise / max(sg21_noise, 1e-18),
            "hf_noise_finite_diff": hf_fd,
            "hf_noise_savgol_11s": hf_sg11,
            "hf_noise_savgol_21s": hf_sg21,
            "hf_noise_reduction_11s": hf_fd / max(hf_sg11, 1e-18),
            "hf_noise_reduction_21s": hf_fd / max(hf_sg21, 1e-18),
            "hf_power_gt0_1hz_finite_diff": hf_pwr_fd,
            "hf_power_gt0_1hz_savgol_11s": hf_pwr_sg11,
            "hf_power_gt0_1hz_savgol_21s": hf_pwr_sg21,
        },
        "part1_5_step_response": {
            "n_isolated_steps": len(isolated_steps),
            "chamber_tau_c_s": CHAMBER_TAU_C_S,
            "median_tau_up_across_sensors_s": float(np.nanmedian(step_df["tau_up_median_s"])),
            "median_tau_down_across_sensors_s": float(np.nanmedian(step_df["tau_down_median_s"])),
            "median_td_step_across_sensors_s": float(np.nanmedian(step_df["td_step_median_s"])),
            "median_xcorr_lag_level_s": float(np.nanmedian(step_df["xcorr_lag_level_s"])),
            "median_xcorr_lag_deriv_s": float(np.nanmedian(step_df["xcorr_lag_deriv_s"])),
            "per_sensor": step_rows,
        },
        "part1_6_uci308": {
            "sample_exp": 102,
            "sample_lab": "eth-1",
            "fb_hz": harm["fb_hz"],
            "harmonics_hz": harm["harmonics_hz"],
            "harmonics_amp": harm["harmonics_amp"],
            "df_true_hz": harm["df_true_hz"],
            "df_grid_hz": harm["df_grid_hz"],
            "butterworth_filtfilt_max_abs_err_vs_scipy": butter_max_err,
            "alf_corr": alf_corr,
            "alf_mae": alf_mae,
            "ahf_corr": ahf_corr,
            "ahf_mae": ahf_mae,
        },
    }

    (RESULTS_DIR / "part1_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print("[Part 1] Selesai! Tersimpan ke results/part1_metrics.json.")
    return metrics
